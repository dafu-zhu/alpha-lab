"""BRAIN option9 (Quantcha "Option Analytics") per-tenor fields as wide date x sec_id matrices, from OptionMetrics
per-expiry aggregates (``data/wrds_us/optionm_all/opprcd_agg<YYYY>``: per secid, date, expiry and call/put the
contract count, open interest, volume and open-interest-weighted strike +- mid; built server-side by
``scripts/wrds_us_archive.py`` group ``extra3``) and the standardized-option forward (``stdopd``).

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``).

Rules (Quantcha QOA methodology)
-----
* Per expiry (days to expiry ``dte`` = expiry - date, at least 1):
  * ``pcr_oi`` / ``pcr_vol`` = put / call open interest (volume): null without calls (none or a total of 0), 0 with
    calls and no puts;
  * ``call_breakeven`` = open-interest-weighted mean of strike + mid over the quoted calls (best bid > 0),
    ``put_breakeven`` = the same of strike - mid over the quoted puts, ``option_breakeven`` = both pooled.
* ``<metric>_<N>``: linear interpolation in ``dte`` between the latest expiry with dte <= N and the earliest with
  dte >= N; with only one side, that expiry's value (Quantcha: the closest expiry outside the range). A side whose
  metric is null leaves the other side's value.
* ``forward_price_<N>``: ``stdopd.forward_price`` of the call at the standardized tenor (the option8 tenor map: 20 =
  linear between 10 and 30, 1080 = 730). A stand-in: Quantcha's synthetic forward needs per-contract quotes.
* Every field carries its last value forward up to ``CARRY_SESSIONS`` sessions over days without one (expiries with
  no quotes or open interest that day), across year boundaries (batch 12: carrying 60 sessions matches BRAIN's
  coverage and fits best; 5 and 20 fit less, 250 no better).
* The all-expiry ratios ``pcr_oi_all`` / ``pcr_vol_all`` are built by ``features_option8`` from ``opvold``.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import polars as pl

from alphalab.build.features_option8 import ID_MAP_KEY, IV_TENORS, OM_PREFIX, STD_DAYS, map_secid
from alphalab.build.features_pv1 import UPLOAD_PREFIX, _to_wide, _write
from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

DATASET = "option9"
DEFAULT_YEARS = range(2009, 2026)
TENORS = IV_TENORS
METRICS = ("pcr_oi", "pcr_vol", "call_breakeven", "put_breakeven", "option_breakeven")
FIELDS = tuple(f"{m}_{n}" for m in METRICS for n in TENORS) + tuple(f"forward_price_{n}" for n in TENORS)
CARRY_SESSIONS = 60
CALENDAR_KEY = "alphalab/master/calendar.parquet"


def carry(long: pl.DataFrame, field: str, sessions: list[dt.date], prior: pl.DataFrame | None = None,
          limit: int = CARRY_SESSIONS) -> pl.DataFrame:
    """Wide ``date`` + ``str(sec_id)`` on exactly ``sessions``, each column forward-filled up to ``limit`` sessions;
    ``prior`` (the previous year's wide file) warms the fill up across the year boundary. All-null columns dropped."""
    cols = sorted(set(long["sec_id"].to_list()) | {int(c) for c in (prior.columns[1:] if prior is not None else [])})
    frame = pl.DataFrame({"date": pl.Series(sessions, dtype=pl.Date)})
    wide = frame.join(_to_wide(long, field, cols), on="date", how="left") if not long.is_empty() else frame.with_columns(
        [pl.lit(None, dtype=pl.Float64).alias(str(c)) for c in cols])
    if prior is not None and prior.height:
        wide = pl.concat([prior.tail(limit).with_columns(pl.exclude("date").cast(pl.Float64)), wide], how="diagonal")
    wide = wide.with_columns(pl.exclude("date").forward_fill(limit=limit)).filter(pl.col("date") >= sessions[0])
    keep = [c for c in wide.columns[1:] if wide[c].null_count() < wide.height]
    return wide.select("date", *keep)


def per_expiry(agg: pl.DataFrame) -> pl.DataFrame:
    """``agg``: rows ``sec_id, date, exdate, cp_flag, oi, vol, oi_quoted, oi_x_strike_plus_mid,
    oi_x_strike_minus_mid``. Returns ``sec_id, date, dte`` + METRICS, one row per expiry (dte >= 1)."""
    a = agg.with_columns((pl.col("exdate") - pl.col("date")).dt.total_days().alias("dte")).filter(pl.col("dte") >= 1)
    side = a.group_by("sec_id", "date", "dte", "cp_flag").agg(
        pl.col("oi").sum(), pl.col("vol").sum(), pl.col("oi_quoted").sum(),
        pl.col("oi_x_strike_plus_mid").sum(), pl.col("oi_x_strike_minus_mid").sum())
    c = side.filter(pl.col("cp_flag") == "C").drop("cp_flag")
    p = side.filter(pl.col("cp_flag") == "P").drop("cp_flag")
    e = c.join(p, on=["sec_id", "date", "dte"], how="full", coalesce=True, suffix="_p")

    def ratio(m: str) -> pl.Expr:
        calls, puts = pl.col(m), pl.col(f"{m}_p").fill_null(0.0)
        return pl.when(calls.is_not_null() & (calls > 0)).then(puts / calls)

    def mean(num: pl.Expr, den: pl.Expr) -> pl.Expr:
        return pl.when(den > 0).then(num / den)

    return e.select(
        "sec_id", "date", "dte",
        ratio("oi").alias("pcr_oi"), ratio("vol").alias("pcr_vol"),
        mean(pl.col("oi_x_strike_plus_mid"), pl.col("oi_quoted")).alias("call_breakeven"),
        mean(pl.col("oi_x_strike_minus_mid_p"), pl.col("oi_quoted_p")).alias("put_breakeven"),
        mean(pl.col("oi_x_strike_plus_mid").fill_null(0.0) + pl.col("oi_x_strike_minus_mid_p").fill_null(0.0),
             pl.col("oi_quoted").fill_null(0.0) + pl.col("oi_quoted_p").fill_null(0.0)).alias("option_breakeven"),
    )


def at_tenor(e: pl.DataFrame, n: int, metrics: tuple[str, ...] = METRICS) -> pl.DataFrame:
    """Each metric at ``n`` days: linear in dte between the bracketing expiries, else the one side present."""
    e = e.sort("sec_id", "date", "dte")
    lo = e.filter(pl.col("dte") <= n).group_by("sec_id", "date").last()
    hi = e.filter(pl.col("dte") >= n).group_by("sec_id", "date").first()
    j = lo.join(hi, on=["sec_id", "date"], how="full", coalesce=True, suffix="_hi")
    w = pl.when(pl.col("dte_hi") > pl.col("dte")).then((n - pl.col("dte")) / (pl.col("dte_hi") - pl.col("dte"))).otherwise(0.0)
    out = []
    for m in metrics:
        a, b = pl.col(m), pl.col(f"{m}_hi")
        out.append(pl.when(a.is_not_null() & b.is_not_null()).then(a + (b - a) * w)
                   .otherwise(pl.coalesce(a, b)).alias(f"{m}_{n}"))
    return j.select("date", "sec_id", *out)


def forward_fields(std: pl.DataFrame) -> pl.DataFrame:
    """``std``: ``sec_id, date, days, cp_flag, forward_price``. Returns ``date, sec_id`` + forward_price_<N>."""
    x = std.filter((pl.col("cp_flag") == "C") & pl.col("forward_price").is_not_null()).with_columns(
        pl.col("days").cast(pl.Int64))
    w = x.pivot(on="days", index=["sec_id", "date"], values="forward_price", aggregate_function="first")
    for d in (10, 30, 730, *STD_DAYS.values()):
        if str(d) not in w.columns:
            w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(str(d)))
    cols = [pl.col(str(STD_DAYS[n])).alias(f"forward_price_{n}") for n in STD_DAYS]
    cols.append(((pl.col("10") + pl.col("30")) / 2).alias("forward_price_20"))
    cols.append(pl.col("730").alias("forward_price_1080"))
    return w.select("date", "sec_id", *cols)


def build_features_option9(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build option9 into the local mirror year by year, uploading every file written to the same key."""
    want = [f for f in FIELDS if fields is None or f in fields]
    unknown = sorted(set(fields or ()) - set(FIELDS))
    if unknown:
        raise ValueError(f"not option9 per-tenor fields: {', '.join(unknown)}")
    client.mirror(ID_MAP_KEY)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY))
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    meta0 = {"kind": "MATRIX", "dataset": DATASET, "git_commit": _git_commit(),
             "built_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    written: dict[str, None] = {}

    client.mirror(CALENDAR_KEY)
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()

    def emit(long: pl.DataFrame, f: str, year: int, source: str) -> None:
        long = long.select("date", "sec_id", f).filter(pl.col(f).is_not_null() & pl.col(f).is_finite())
        sessions = [d for d in calendar if d.year == year]
        if not sessions:
            return
        prev = out_root / f / f"year={year - 1}.parquet"
        if not prev.exists():
            client.mirror(f"{UPLOAD_PREFIX}{f}/year={year - 1}.")
        prior = pl.read_parquet(prev) if prev.exists() else None
        wide = carry(long, f, sessions, prior)
        if wide.width <= 1:
            return
        _write(wide, f, out_root, year, {**meta0, "rule": {"source": source, "recipe": "see module doc",
                                                           "carry_sessions": CARRY_SESSIONS}})
        for suffix in ("parquet", "meta.json"):
            path = out_root / f / f"year={year}.{suffix}"
            client.put_file(path, f"{UPLOAD_PREFIX}{f}/{path.name}")
        written[f] = None

    for year in years:
        tenor_want = [f for f in want if not f.startswith("forward_price_")]
        src = f"{OM_PREFIX}opprcd_agg{year}/"
        if tenor_want and client.list_keys(src):
            d = Path(client.mirror(src))
            agg = map_secid(pl.read_parquet(sorted(d.glob("*.parquet")), columns=[
                "secid", "date", "exdate", "cp_flag", "oi", "vol", "oi_quoted", "oi_x_strike_plus_mid",
                "oi_x_strike_minus_mid"]), id_map)
            e = per_expiry(agg)
            del agg
            for n in TENORS:
                fs = [f for f in tenor_want if f.endswith(f"_{n}")]
                if fs:
                    t = at_tenor(e, n)
                    for f in fs:
                        emit(t, f, year, src)
            del e
        fwd_want = [f for f in want if f.startswith("forward_price_")]
        std_src = f"{OM_PREFIX}stdopd{year}/"
        if fwd_want and client.list_keys(std_src):
            d = Path(client.mirror(std_src))
            std = map_secid(pl.read_parquet(sorted(d.glob("*.parquet")),
                                            columns=["secid", "date", "days", "cp_flag", "forward_price"]), id_map)
            fwd = forward_fields(std)
            del std
            for f in fwd_want:
                emit(fwd, f, year, std_src)
        log.info("%d: %d fields written so far", year, len(written))
    return [f for f in want if f in written]
