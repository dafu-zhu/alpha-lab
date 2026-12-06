"""theta_recover_day: re-pull one ThetaData EOD session that theta_universe recorded as empty (ENG-93: 2026-12-03).

theta_universe pulled 2026-12-03 at 05:29 UTC the next morning, right after a lost session, and every request
answered NoData: six zero-row manifests (greeks_eod and open_interest, tiers 1-3) and no Parquet. It skips any unit
that has a manifest, so it never retries that session. This job leaves those raw objects untouched and writes the
recovery as an alpha-lab overlay:

  s3://qr-data-2026/alphalab/backfills/thetadata/universe_eod/<table>/date=YYYY-MM-DD/tier=N.parquet
  s3://qr-data-2026/alphalab/backfills/thetadata/universe_eod/_manifests/<table>/date=YYYY-MM-DD/tier=N.json
  s3://qr-data-2026/alphalab/backfills/thetadata/universe_eod/_runs/date=YYYY-MM-DD/{spot_check,validation}.json

Same columns as the raw files (vendor columns + available_at + captured_at_utc), so a reader takes the overlay
file in place of the missing raw unit.

Steps: preflight with no login (each raw manifest still zero-row with no data object; its symbol list, which is
exactly what was requested; the next session's columns and row counts as the reference). Then one login: spot-check
AAPL and MSFT per table. A table where both are empty is recorded unavailable and not pulled. Otherwise tiers 1-3
are pulled with theta_universe's request shape and its 4-request cap. Each unit is checked before it is written:
no request failures, the reference columns, one row per (symbol, expiration, strike, right), no null keys, every
timestamp on the session date. A unit with request failures gets no manifest, so a rerun pulls it again (as in
theta_universe). A unit that fails a data check gets a manifest marked rejected and its rows go to _rejected/, not to
the overlay: a re-pull would not change them, a person decides. Units with a manifest are skipped.

  --check   preflight only (no ThetaData login, nothing written)
  SIGUSR1   give the login way: abandon the unit in progress (no manifest), exit 76
  THETA_RECOVER_DEADLINE (UTC ISO time, set by the host wrapper): the login budget. No unit starts after it and a
            unit in progress is abandoned when it passes; exit 77.

Runs in the datalake image under ~/alphalab-theta/theta_recover_wrapper.py (host-side login guard), never directly.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import logging
import os
import signal
import sys
import threading
import time

sys.path.insert(0, os.getcwd())

import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import theta_universe as tu  # noqa: E402  (same directory: tables, raw keys, worker cap, holidays)
from dl import common as c  # noqa: E402
from dl.jobs.thetadata import SessionLost, Theta, login  # noqa: E402

log = logging.getLogger("theta_recover_day")
OUT = "alphalab/backfills/thetadata/universe_eod"
SPOT = ("AAPL", "MSFT")
TIERS = (1, 2, 3)
KEY_COLS = ["symbol", "expiration", "strike", "right"]
ROWS_BAND = (0.8, 1.25)  # recovered rows / reference-session rows outside this band is flagged (not rejected)
DONE, FAILED, PREFLIGHT_FAILED, PREEMPTED, OVER_BUDGET = 0, 1, 2, 76, 77

STOP = threading.Event()


def _ask_stop(signum, frame) -> None:
    STOP.set()
    log.warning("asked to give the login way: abandoning the unit in progress")


def keys(table: str, day: dt.date, tier: int) -> tuple[str, str]:
    return (f"{OUT}/{table}/date={day}/tier={tier}.parquet",
            f"{OUT}/_manifests/{table}/date={day}/tier={tier}.json")


def run_key(day: dt.date, name: str) -> str:
    return f"{OUT}/_runs/date={day}/{name}.json"


def next_session(day: dt.date) -> dt.date:
    d = day + dt.timedelta(days=1)
    while d.weekday() >= 5 or d in tu.HOLIDAYS:
        d += dt.timedelta(days=1)
    return d


def get_json(key: str) -> dict | None:
    raw = c.get_bytes(key)
    return json.loads(raw) if raw is not None else None


class Ranged(io.RawIOBase):
    """Seekable reader over S3 range requests: reading a Parquet schema fetches the footer, not the file."""

    def __init__(self, key: str):
        self.key, self.pos = key, 0
        self.size = c.s3().head_object(Bucket=c.BUCKET, Key=key)["ContentLength"]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        b = c.s3().get_object(Bucket=c.BUCKET, Key=self.key, Range=f"bytes={self.pos}-{self.pos + n - 1}")["Body"].read()
        buf[:len(b)] = b
        self.pos += len(b)
        return len(b)


def preflight(day: dt.date) -> dict:
    """No login. Per table: the raw units still to recover (symbols = what theta_universe requested) and the
    reference columns / rows from the next session. Raises SystemExit(PREFLIGHT_FAILED) on an unexpected state."""
    ref_day = next_session(day)
    out: dict = {"date": str(day), "reference_date": str(ref_day), "tables": {}}
    problems = []
    for table in tu.TABLES:
        t: dict = {"units": {}}
        raw_objects = [k["Key"] for k in c.list_keys(f"{tu.ROOT}/{table}/date={day}/")]
        if raw_objects:  # someone already filled the raw unit: nothing to overlay for this table
            t["status"], t["raw_objects"] = "raw_present", raw_objects
            out["tables"][table] = t
            continue
        for tier in TIERS:
            raw_data_key, raw_man_key = tu.keys(table, day, tier)
            man = get_json(raw_man_key)
            if man is None:
                problems.append(f"{table} tier {tier}: no raw manifest {raw_man_key}")
                continue
            if man.get("rows") or man.get("data_key") or man.get("with_data"):
                problems.append(f"{table} tier {tier}: raw manifest is not empty ({man.get('rows')} rows)")
                continue
            symbols = sorted(set(man.get("empty", [])) | {f["symbol"] for f in man.get("failed", [])})
            if len(symbols) != man.get("requested"):
                problems.append(f"{table} tier {tier}: {len(symbols)} symbols listed, {man.get('requested')} requested")
            ref = get_json(tu.keys(table, ref_day, tier)[1]) or {}
            t["units"][tier] = {"raw_manifest": raw_man_key, "symbols": symbols, "reference_rows": ref.get("rows")}
        ref_key = tu.keys(table, ref_day, TIERS[-1])[0]
        try:
            t["reference_columns"] = pq.ParquetFile(Ranged(ref_key)).schema_arrow.names
        except Exception as e:  # noqa: BLE001 - reported as a preflight problem
            problems.append(f"{table}: reference schema {ref_key}: {type(e).__name__}: {str(e)[:160]}")
        t["status"] = "to_recover"
        out["tables"][table] = t
    out["problems"] = problems
    for table, t in out["tables"].items():
        if t["status"] == "raw_present":
            log.info("preflight %s: raw objects already exist for %s (%s): skipped", table, day, t["raw_objects"])
        else:
            log.info("preflight %s: %s; %d reference columns", table,
                     ", ".join(f"tier {k} {len(u['symbols'])} symbols (ref {u['reference_rows']} rows)"
                               for k, u in t["units"].items()), len(t.get("reference_columns", [])))
    if problems:
        for p in problems:
            log.error("preflight: %s", p)
        raise SystemExit(PREFLIGHT_FAILED)
    return out


def fetch(theta: Theta, table: str, sym: str, day: dt.date) -> pl.DataFrame:
    """theta_universe.pull_unit's request, one symbol, every expiration."""
    method = tu.TABLES[table]
    if table == "greeks_eod":
        return theta.call(method, symbol=sym, expiration="*", start_date=day, end_date=day)
    return theta.call(method, symbol=sym, expiration="*", date=day)


def on_day(df: pl.DataFrame, day: dt.date) -> pl.Series:
    ts = df["timestamp"]
    if isinstance(ts.dtype, pl.Datetime) and ts.dtype.time_zone not in (None, "America/New_York"):
        ts = ts.dt.convert_time_zone("America/New_York")
    return ts.dt.date() == day


def spot_check(theta: Theta, day: dt.date, tables: list[str]) -> dict:
    out = {}
    for table in tables:
        names = {}
        for sym in SPOT:
            try:
                f = fetch(theta, table, sym, day)
                rows = f.height
                good = int(on_day(f, day).sum()) if rows and "timestamp" in f.columns else 0
                names[sym] = {"rows": rows, "rows_on_date": good,
                              "expirations": f["expiration"].n_unique() if rows and "expiration" in f.columns else 0}
            except SessionLost:
                raise
            except Exception as e:  # noqa: BLE001 - recorded; a table with no answer at all is not pulled
                names[sym] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
        if any(n.get("rows_on_date") for n in names.values()):
            status = "recoverable"
        elif all("error" in n for n in names.values()):
            status = "error"
        else:
            status = "unavailable"
        out[table] = {"status": status, "symbols": names}
        log.info("spot check %s %s: %s (%s)", table, day, status,
                 "; ".join(f"{s} {n.get('rows_on_date', n.get('error'))}" for s, n in names.items()))
    return out


def validate(df: pl.DataFrame | None, day: dt.date, ref_cols: list[str], failed: int, ref_rows: int | None) -> dict:
    v: dict = {"failed_requests": failed}
    if df is None or df.height == 0:
        v.update(rows=0, passed=False, reason="no rows")
        return v
    cols = df.columns
    v["rows"] = df.height
    v["missing_columns"] = [x for x in ref_cols if x not in cols]
    v["extra_columns"] = [x for x in cols if x not in ref_cols]
    have_keys = all(k in cols for k in KEY_COLS)
    v["null_keys"] = int(df.select(pl.any_horizontal(pl.col(KEY_COLS).is_null()).sum()).item()) if have_keys else None
    v["duplicate_keys"] = int(df.select(KEY_COLS).is_duplicated().sum()) if have_keys else None
    v["off_date_rows"] = int((~on_day(df, day)).sum()) if "timestamp" in cols else None
    v["rows_vs_reference"] = round(df.height / ref_rows, 3) if ref_rows else None
    v["rows_flag"] = (v["rows_vs_reference"] is not None
                      and not ROWS_BAND[0] <= v["rows_vs_reference"] <= ROWS_BAND[1])
    v["passed"] = (failed == 0 and not v["missing_columns"] and have_keys and v["null_keys"] == 0
                   and v["duplicate_keys"] == 0 and v["off_date_rows"] == 0)
    return v


def problems(v: dict) -> str:
    return ", ".join(f"{k}={v[k]}" for k in ("reason", "failed_requests", "missing_columns", "null_keys",
                                              "duplicate_keys", "off_date_rows") if v.get(k))


def pull_unit(theta: Theta, table: str, day: dt.date, tier: int, unit: dict, ref_cols: list[str],
              deadline: dt.datetime | None) -> tuple[dict | None, int]:
    """(manifest or None, DONE / FAILED / PREEMPTED / OVER_BUDGET). Mirrors theta_universe.pull_unit; DONE means a
    manifest was written (data passed, or rejected after a complete pull)."""
    symbols = unit["symbols"]
    abandon = threading.Event()

    def one(sym: str):
        if abandon.is_set():
            return sym, None, "abandoned"
        try:
            return sym, fetch(theta, table, sym, day), None
        except SessionLost:
            abandon.set()  # the queued requests return at once instead of hitting a dead session
            raise
        except Exception as e:  # noqa: BLE001 - recorded; the unit is pulled again on the next run
            return sym, None, f"{type(e).__name__}: {str(e)[:160]}"

    t0 = time.monotonic()
    frames, empty, failed = [], [], []
    stop_code = None
    with cf.ThreadPoolExecutor(tu.WORKERS) as p:
        for sym, f, err in p.map(one, symbols):
            if stop_code is None and STOP.is_set():
                stop_code = PREEMPTED
            if stop_code is None and deadline is not None and c.now_utc() >= deadline:
                stop_code = OVER_BUDGET
            if stop_code is not None:
                abandon.set()
                continue
            if err:
                failed.append({"symbol": sym, "error": err})
            elif f is None or f.height == 0:
                empty.append(sym)
            else:
                if "symbol" not in f.columns:
                    f = f.with_columns(pl.lit(sym).alias("symbol"))
                frames.append(f)
    secs = time.monotonic() - t0
    if stop_code is not None:
        log.warning("%s %s tier %d: abandoned after %.0f s (%s); pulled again on the next run", table, day, tier,
                    secs, "gave the login way" if stop_code == PREEMPTED else "login budget used up")
        return None, stop_code
    df = None
    if frames:
        df = pl.concat(frames, how="diagonal_relaxed")
        avail = dt.datetime.combine(day, dt.time(18, 0), c.NY).astimezone(dt.timezone.utc)
        df = df.with_columns(pl.lit(avail).alias("available_at"), pl.lit(c.now_utc()).alias("captured_at_utc"))
    v = validate(df, day, ref_cols, len(failed), unit.get("reference_rows"))
    data_key, man_key = keys(table, day, tier)
    log.info("%s %s tier %d: %d/%d symbols with data, %s rows, %d empty, %d failed, %.0f s; checks %s%s", table, day,
             tier, len(frames), len(symbols), f"{v['rows']:,}", len(empty), len(failed), secs,
             "passed" if v["passed"] else f"FAILED ({problems(v)})",
             f"; rows {v['rows_vs_reference']}x the reference session" if v.get("rows_flag") else "")
    if failed:  # as theta_universe: no manifest, the next run pulls the unit again
        return None, FAILED
    written = None
    if df is not None:
        written = data_key if v["passed"] else f"{OUT}/_rejected/{table}/date={day}/tier={tier}.parquet"
        buf = io.BytesIO()
        df.write_parquet(buf, compression="zstd")
        c.put_bytes(written, buf.getvalue())
    man = {"table": table, "date": str(day), "tier": tier, "requested": len(symbols), "with_data": len(frames),
           "empty": empty, "failed": failed, "rows": v["rows"], "seconds": round(secs, 1),
           "data_key": written if v["passed"] else None, "rejected_key": None if v["passed"] else written,
           "validation": v, "recovers": unit["raw_manifest"], "completed_at": c.now_utc().isoformat(),
           "source": f"ThetaData {tu.TABLES[table]} (Options Standard), recovery re-pull (ENG-93)"}
    c.put_json(man_key, man)
    return man, DONE


def report(day: dt.date, pre: dict, spot: dict | None) -> dict:
    """validation.json: state of every unit from the manifests in the bucket, and the overlay a reader uses."""
    tables = {}
    for table, t in pre["tables"].items():
        if t["status"] == "raw_present":
            tables[table] = {"status": "raw_present", "overlay": None}
            continue
        s = (spot or {}).get(table, {}).get("status", "not_checked")
        units = {}
        for tier in TIERS:
            man = get_json(keys(table, day, tier)[1])
            if man is None:
                units[tier] = {"state": "pending"}
                continue
            units[tier] = {"state": "ok" if man["data_key"] else "rejected", "data_key": man["data_key"],
                           "rejected_key": man.get("rejected_key"), "rows": man["rows"], "with_data": man["with_data"],
                           "requested": man["requested"], "empty": len(man["empty"]), "validation": man["validation"]}
        states = {u["state"] for u in units.values()}
        if s != "recoverable":
            status = s
        elif "pending" in states:
            status = "partial"
        else:
            status = "recovered" if states == {"ok"} else "recovered_with_rejected_units"
        tables[table] = {"status": status, "spot_check": (spot or {}).get(table), "units": units,
                         "overlay": {str(k): u["data_key"] for k, u in units.items() if u.get("data_key")} or None}
    doc = {"date": str(day), "reference_date": pre["reference_date"], "tables": tables,
           "raw_left_unchanged": f"{tu.ROOT}/_manifests/<table>/date={day}/tier=N.json (zero-row, no data object)",
           "written_at": c.now_utc().isoformat()}
    c.put_json(run_key(day, "validation"), doc)
    log.info("validation: %s", {k: v["status"] for k, v in tables.items()})
    return doc


def pull_all(theta: Theta, day: dt.date, pre: dict, todo: list[str], spot: dict,
             deadline: dt.datetime | None) -> int:
    """Every unit still to do, in theta_universe's order (tier 1 both tables, then tier 2, tier 3)."""
    code = DONE
    for tier in TIERS:
        for table in todo:
            if spot[table]["status"] != "recoverable" or c.exists(keys(table, day, tier)[1]):
                continue
            if STOP.is_set():
                return PREEMPTED
            if deadline is not None and c.now_utc() >= deadline:
                log.warning("login budget used up before %s tier %d", table, tier)
                return OVER_BUDGET
            t = pre["tables"][table]
            _, rc = pull_unit(theta, table, day, tier, t["units"][tier], t["reference_columns"], deadline)
            if rc in (PREEMPTED, OVER_BUDGET):
                return rc
            code = max(code, rc)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2026-12-03")
    ap.add_argument("--check", action="store_true", help="preflight only: no login, nothing written")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for n in ("botocore", "urllib3", "thetadata.client", "httpx", "httpcore"):
        logging.getLogger(n).setLevel(logging.WARNING)
    day = dt.date.fromisoformat(a.day)
    try:
        pre = preflight(day)
    except SystemExit as e:
        return int(e.code)
    todo = [t for t, v in pre["tables"].items() if v["status"] == "to_recover"]
    if a.check:
        log.info("--check: preflight passed; tables to recover: %s", todo or "none")
        return DONE
    if not todo:
        report(day, pre, None)
        return DONE
    deadline = os.environ.get("THETA_RECOVER_DEADLINE")
    deadline = dt.datetime.fromisoformat(deadline) if deadline else None
    log.info("login budget until %s", deadline or "unbounded")
    signal.signal(signal.SIGUSR1, _ask_stop)

    client, pool = login(int(os.environ.get("THETA_DECODERS", "2")))
    theta = Theta(client, concurrency=tu.WORKERS)
    try:
        saved = get_json(run_key(day, "spot_check"))
        spot = (saved or {}).get("tables", {})
        if any(t not in spot for t in todo):  # one spot check per session, kept across resumes
            spot = spot_check(theta, day, todo)
            if any(v["status"] == "error" for v in spot.values()):
                log.error("spot check could not reach ThetaData for %s", [t for t, v in spot.items()
                                                                           if v["status"] == "error"])
                return FAILED
            c.put_json(run_key(day, "spot_check"), {"date": str(day), "checked_at": c.now_utc().isoformat(),
                                                     "tables": spot})
        else:
            log.info("spot check from the earlier run: %s", {k: v["status"] for k, v in spot.items()})
        code = FAILED
        try:
            code = pull_all(theta, day, pre, todo, spot, deadline)
        finally:  # the state of every unit, also after giving way, the budget or a lost session
            doc = report(day, pre, spot)
        if code:
            return code
        return DONE if all(v["status"] != "partial" for v in doc["tables"].values()) else FAILED
    except SessionLost as e:
        log.error("ThetaData session lost: %s", e)
        return FAILED
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    sys.exit(main())
