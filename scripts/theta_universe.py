"""theta_universe: ThetaData EOD option history for every optionable US name, before the subscription ends (2026-12-09).

User 2026-12-01: OptionMetrics (WRDS) ends 2025 -> ThetaData for the rest; window 2025-10-01 (3-month overlap with
OptionMetrics for stitching checks) .. last completed session. Options Standard plan (tested 2026-12-01): history from
2016, `expiration="*"` needs one request per symbol per day, 4 concurrent requests on the single login.

Raw, vendor-shaped (normalized later into alpha-lab's own schema):
  s3://qr-data-2026/data/option/thetadata/universe_eod/<table>/date=YYYY-MM-DD/tier=N.parquet
  s3://qr-data-2026/data/option/thetadata/universe_eod/_manifests/<table>/date=YYYY-MM-DD/tier=N.json
  tables: greeks_eod (EOD OHLC, volume, closing NBBO, IV, all greeks, underlying price), open_interest
Columns added: available_at (session date 18:00 New York, in UTC), captured_at_utc.

Order: tier 1 (most liquid ~1,000 names) for every day (2026 first, then the 2025 overlap), then tier 2, tier 3.
A unit (tier, day, table) is done when its manifest exists: reruns skip it. SIGUSR1 = finish the unit in progress,
exit 76 (the host wrapper gives the login to a high-priority ThetaData job and resumes).

Runs in the datalake image under ~/alphalab-theta/theta_wrapper.py (host-side login guard), never directly.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import io
import json
import logging
import os
import signal
import sys
import time

sys.path.insert(0, os.getcwd())

import polars as pl  # noqa: E402

from dl import common as c  # noqa: E402
from dl.jobs.thetadata import SessionLost, Theta, login  # noqa: E402

log = logging.getLogger("theta_universe")
ROOT = "data/option/thetadata/universe_eod"
UNIVERSE_KEY = f"{ROOT}/_universe/universe.parquet"
START = dt.date(2025, 10, 1)
OVERLAP_END = dt.date(2025, 12, 31)
TIERS = [(1, 1000), (2, 2500)]  # (tier, cumulative rank cutoff); the rest is tier 3
TABLES = {"greeks_eod": "option_history_greeks_eod", "open_interest": "option_history_open_interest"}
WORKERS = 4
PREEMPTED = 76
# NYSE full-day holidays in the window (requests on these would only return NoData)
HOLIDAYS = {dt.date(2025, 11, 27), dt.date(2025, 12, 25), dt.date(2026, 1, 1), dt.date(2026, 1, 19),
            dt.date(2026, 2, 16), dt.date(2026, 4, 3), dt.date(2026, 5, 25), dt.date(2026, 6, 19),
            dt.date(2026, 7, 3), dt.date(2026, 9, 7), dt.date(2026, 11, 26), dt.date(2026, 12, 25)}

STOP = False


def _ask_stop(signum, frame) -> None:
    global STOP
    STOP = True
    log.warning("asked to give the login way: stopping after the unit in progress")


def last_completed_session(now: dt.datetime) -> dt.date:
    ny = now.astimezone(c.NY)
    d = ny.date() if ny.time() >= dt.time(19, 0) else ny.date() - dt.timedelta(days=1)
    while d.weekday() >= 5 or d in HOLIDAYS:
        d -= dt.timedelta(days=1)
    return d


def day_order(last: dt.date) -> list[dt.date]:
    days, d = [], START
    while d <= last:
        if d.weekday() < 5 and d not in HOLIDAYS:
            days.append(d)
        d += dt.timedelta(days=1)
    gap = [x for x in days if x > OVERLAP_END]
    overlap = [x for x in days if x <= OVERLAP_END]
    return gap + overlap  # the 2026 gap first: it has no other source


def master_tickers() -> set[str]:
    listings = pl.read_parquet(io.BytesIO(c.get_bytes("reference/equity/master/listings.parquet")))
    secs = pl.read_parquet(io.BytesIO(c.get_bytes("reference/equity/master/securities.parquet")))
    keep_types = ["common_stock", "adr", "etf", "reit", "closed_end_fund", "ny_registry_share"]
    live = listings.filter(pl.col("valid_to").is_null() | (pl.col("valid_to") > START))
    live = live.join(secs.select("sec_id", "security_type"), on="sec_id", how="left").filter(
        pl.col("security_type").is_in(keep_types))
    out = set(live["alpaca_symbol"].drop_nulls().to_list())
    out |= {t.replace(" ", ".") for t in live["ticker"].drop_nulls().to_list()}
    return out


def build_universe(theta: Theta) -> pl.DataFrame:
    """Optionable names in the lake master, ranked by expirations listed in the window (weeklies = liquid)."""
    raw = c.get_bytes(UNIVERSE_KEY)
    if raw is not None:
        return pl.read_parquet(io.BytesIO(raw))
    syms = theta.call("option_list_symbols")
    col = syms.columns[0]
    tick = master_tickers()
    cand = sorted(s for s in syms[col].to_list() if s in tick)
    log.info("universe: %d ThetaData option roots, %d match the lake master", syms.height, len(cand))

    def expirations(sym: str):
        e = theta.call("option_list_expirations", symbol=sym)
        if e.height == 0:
            return sym, 0, None, None
        v = e[e.columns[-1]].cast(pl.Utf8).str.slice(0, 10)
        w = v.filter(v >= START.isoformat())
        return sym, w.len(), v.min(), v.max()

    with cf.ThreadPoolExecutor(WORKERS) as p:
        rows = list(p.map(expirations, cand))
    u = pl.DataFrame(rows, schema=["symbol", "n_exp_window", "first_exp", "last_exp"], orient="row")
    u = u.filter(pl.col("n_exp_window") > 0).sort(["n_exp_window", "symbol"], descending=[True, False])
    u = u.with_columns(pl.int_range(1, pl.len() + 1).alias("rank"))
    u = u.with_columns(pl.when(pl.col("rank") <= TIERS[0][1]).then(1)
                       .when(pl.col("rank") <= TIERS[1][1]).then(2).otherwise(3).alias("tier"))
    buf = io.BytesIO()
    u.write_parquet(buf, compression="zstd")
    c.put_bytes(UNIVERSE_KEY, buf.getvalue())
    log.info("universe: %d optionable names (tiers: %s)", u.height,
             dict(u.group_by("tier").len().sort("tier").iter_rows()))
    return u


def keys(table: str, day: dt.date, tier: int) -> tuple[str, str]:
    return (f"{ROOT}/{table}/date={day}/tier={tier}.parquet",
            f"{ROOT}/_manifests/{table}/date={day}/tier={tier}.json")


def pull_unit(theta: Theta, table: str, day: dt.date, tier: int, symbols: list[str]) -> dict:
    method = TABLES[table]

    def one(sym: str):
        try:
            if table == "greeks_eod":
                f = theta.call(method, symbol=sym, expiration="*", start_date=day, end_date=day)
            else:
                f = theta.call(method, symbol=sym, expiration="*", date=day)
            return sym, f, None
        except SessionLost:
            raise
        except Exception as e:  # noqa: BLE001 - recorded; the unit is retried on the next run
            return sym, None, f"{type(e).__name__}: {str(e)[:160]}"

    t0 = time.monotonic()
    frames, empty, failed = [], [], []
    with cf.ThreadPoolExecutor(WORKERS) as p:
        for sym, f, err in p.map(one, symbols):
            if err:
                failed.append({"symbol": sym, "error": err})
            elif f is None or f.height == 0:
                empty.append(sym)
            else:
                if "symbol" not in f.columns:
                    f = f.with_columns(pl.lit(sym).alias("symbol"))
                frames.append(f)
    secs = time.monotonic() - t0
    data_key, man_key = keys(table, day, tier)
    rows = 0
    if frames:
        df = pl.concat(frames, how="diagonal_relaxed")
        avail = dt.datetime.combine(day, dt.time(18, 0), c.NY).astimezone(dt.timezone.utc)
        df = df.with_columns(pl.lit(avail).alias("available_at"), pl.lit(c.now_utc()).alias("captured_at_utc"))
        buf = io.BytesIO()
        df.write_parquet(buf, compression="zstd")
        c.put_bytes(data_key, buf.getvalue())
        rows = df.height
    man = {"table": table, "date": str(day), "tier": tier, "requested": len(symbols), "with_data": len(frames),
           "empty": empty, "failed": failed, "rows": rows, "seconds": round(secs, 1), "data_key": data_key if rows else None,
           "completed_at": c.now_utc().isoformat(), "source": f"ThetaData {method} (Options Standard)"}
    if not failed:  # a unit with failures has no manifest: the next run pulls it again
        c.put_json(man_key, man)
    log.info("%s %s tier %d: %d/%d symbols with data, %s rows, %d empty, %d failed, %.0f s (%.1f req/s)", table, day,
             tier, len(frames), len(symbols), f"{rows:,}", len(empty), len(failed), secs, len(symbols) / max(secs, 1e-9))
    return man


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for n in ("botocore", "urllib3", "thetadata.client", "httpx", "httpcore"):
        logging.getLogger(n).setLevel(logging.WARNING)
    signal.signal(signal.SIGUSR1, _ask_stop)
    client, pool = login(int(os.environ.get("THETA_DECODERS", "2")))
    theta = Theta(client, concurrency=WORKERS)
    try:
        u = build_universe(theta)
        last = last_completed_session(c.now_utc())
        days = day_order(last)
        done = {k["Key"] for k in c.list_keys(f"{ROOT}/_manifests/")}
        log.info("window %s..%s: %d sessions, %d names, %d unit manifests already done", START, last, len(days),
                 u.height, len(done))
        for tier in (1, 2, 3):
            tu = u.filter(pl.col("tier") == tier)
            for day in days:
                # a root is requested on days inside [first listed expiration - 3 years, last expiration]
                act = tu.filter((pl.col("last_exp") >= day.isoformat())
                                & (pl.col("first_exp") <= (day + dt.timedelta(days=3 * 366)).isoformat()))
                symbols = act["symbol"].to_list()
                for table in TABLES:
                    if keys(table, day, tier)[1] in done or not symbols:
                        continue
                    pull_unit(theta, table, day, tier, symbols)
                    if STOP:
                        return PREEMPTED
        log.info("all units done through %s", last)
        return 0
    except SessionLost as e:
        log.error("ThetaData session lost: %s", e)
        return 1
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    sys.exit(main())
