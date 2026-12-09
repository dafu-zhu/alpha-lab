"""BRAIN option8 (Quantcha "US Equity Volatilities") fields as wide date x sec_id matrices, from OptionMetrics IvyDB US
(the WRDS archive ``data/wrds_us/optionm_all/``, 2009 to 2025-08-29) and our own daily prices.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``), column ``date`` then one Float64
column per security, named ``str(sec_id)``, ascending.

Rules (Quantcha VOL methodology; the ATM implied vols come from OptionMetrics' standardized options)
-----
* ``implied_volatility_{call,put}_<N>``: ``stdopd.impl_volatility`` of the standardized option with ``days`` =
  ``STD_DAYS[N]`` (OptionMetrics interpolates to an at-the-money-forward strike and a constant maturity). N = 20 is
  the total-variance interpolation of 10 and 30; N = 1080 is the 730-day value. A tenor a name lacks (no LEAPS)
  takes the longest shorter tenor present, flat (Quantcha falls back to the closest expiry).
  ``implied_volatility_mean_<N>`` = (call + put) / 2, null unless both exist.
* ``historical_volatility_<N>`` = sample std (ddof 1) of log1p(returns) over the sessions in (d - N calendar days, d],
  times sqrt(252); ``parkinson_volatility_<N>`` = sqrt(mean(ln(high / low)^2) / (4 ln 2) * 252) over the same
  sessions. Null with fewer valid sessions than half the window's sessions (at least 2), and while the window reaches
  before the first input row. Both are shown only for optionable names: an ``opvold`` row within the last 30
  calendar days (after the last ``opvold`` date the last known state is carried).
* ``pcr_oi_all`` / ``pcr_vol_all`` = put / call totals of ``opvold`` open interest / volume per name-day: null
  without calls (no call row, or a call total of 0), 0 with calls and no puts.
* ``implied_volatility_mean_skew_<N>`` = mean IV at 90% of spot minus mean IV at 110% of spot, from per-contract quotes
  (``opprcd_slim<YYYY>``, 2009 to 2025-08-29) and the ``secprd`` close (|close|: a negative close is OptionMetrics'
  bid/ask midpoint). Quantcha VOL methodology, step by step: per expiry and side (calls only for the call IV, puts only
  for the put IV), linear interpolation in strike between the two strikes straddling the target, or the strike nearest
  the target when all strikes lie on one side; then linear interpolation in days to expiry (``dte`` >= 1) between the
  two expiries straddling N, or the nearest expiry when all lie on one side; then mean = (call + put) / 2, null unless
  both exist. Contracts without a finite positive IV and strike, or with a non-standard settlement (``ss_flag`` != "0"),
  are dropped; several quotes at one strike are averaged. Per-file bracket partials (``skew_brackets``) carry that quote
  count, so they combine exactly (``combine_brackets``) however the archive splits a strike's quotes across files or
  across the row slices a part is cut into. Memory, for the server's 3 GB cap: ``workers`` parts are read at a time
  (the next part's in parallel ranged GETs while the current one computes), each part goes through
  ``skew_brackets`` in slices of ``skew_chunk_rows`` rows, and the year's partials are combined in ``skew_buckets``
  secid buckets (``build_features_option8`` arguments and CLI flags). The three settings change memory, not values.
  The cap also needs polars' allocator to hand freed memory back: ``alab`` sets ``_RJEM_MALLOC_CONF`` for that (see
  ``alphalab.cli``); set it yourself before importing polars when calling the builder from Python. Speed (ENG-516):
  the bracket pick, the combine and the tenor step sort once and count, rather than group per target; the published
  2009-2025 values came from the group_by formulation, which ``tests/unit/builders/test_features_option8_fast.py``
  keeps as the reference the fast path must match bit for bit.
* OptionMetrics ``secid`` -> ``sec_id`` through ``id_map`` rows ``id_type == "om_secid"`` valid on the date; a
  name-day reached from two secids keeps the lower secid.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from alphalab.build.features_pv1 import UPLOAD_PREFIX, _write, write_wide
from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient
from alphalab.utils.private import private_temp_base

log = logging.getLogger(__name__)

DATASET = "option8"
OM_PREFIX = "data/wrds_us/optionm_all/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
PRICE_FIELDS = ("returns", "high", "low")
DEFAULT_YEARS = range(2009, 2027)
SEC_CHUNK = 1000
OPTIONABLE_DAYS = 30

STD_DAYS = {10: 10, 30: 30, 60: 60, 90: 91, 120: 122, 150: 152, 180: 182, 270: 273, 360: 365, 720: 730}
STD_ORDER = (10, 30, 60, 91, 122, 152, 182, 273, 365, 547, 730)  # stdopd tenors, for the flat fill
IV_TENORS = (10, 20, 30, 60, 90, 120, 150, 180, 270, 360, 720, 1080)
HV_WINDOWS = (10, 20, 30, 60, 90, 120, 150, 180)
IV_FIELDS = tuple(f"implied_volatility_{s}_{n}" for s in ("call", "put", "mean") for n in IV_TENORS)
HV_FIELDS = tuple(f"{k}_volatility_{n}" for k in ("historical", "parkinson") for n in HV_WINDOWS)
PCR_FIELDS = ("pcr_oi_all", "pcr_vol_all")
SKEW_FIELDS = tuple(f"implied_volatility_mean_skew_{n}" for n in IV_TENORS)
FIELDS = IV_FIELDS + HV_FIELDS + PCR_FIELDS + SKEW_FIELDS
SKEW_MONEYNESS = (0.9, 1.1)  # strike / spot: skew = mean IV(0.9) - mean IV(1.1)
SLIM_COLUMNS = ["secid", "date", "exdate", "cp_flag", "strike_price", "impl_volatility", "ss_flag"]
_BKEYS = ["secid", "date", "exdate", "cp_flag", "m", "side"]
# Memory settings of the skew build (values do not depend on them), for the server's MemoryMax=3G. One part at a time:
# polars already uses every core inside a slice, so a second worker barely speeds up a year but adds about 0.6 GB.
SKEW_WORKERS = 1  # archive parts in memory at once
SKEW_CHUNK_ROWS = 1_000_000  # rows of a part per skew_brackets call
SKEW_THREADS = 3  # slices of a part, and buckets, computed at once: polars keeps only about 2 of the server's 4 cores
# busy on one slice; each extra thread holds one more slice or bucket (2022 on the server: 2 threads 92 s and 1.58 GB
# peak, 3 threads 84 s and 1.67 GB)
SKEW_BUCKETS = 64  # secid buckets when combining a year's bracket partials: skew_fields briefly needs about
# 0.45 GB per million bracket rows, and a 2022 bucket holds 3.5M of them at 16 buckets, 0.9M at 64


def map_secid(df: pl.DataFrame, id_map: pl.DataFrame) -> pl.DataFrame:
    """Replace ``secid`` by ``sec_id`` (point-in-time ``om_secid`` links); rows without a link are dropped."""
    link = id_map.filter(pl.col("id_type") == "om_secid").select(
        pl.col("id_value").cast(pl.Float64).cast(pl.Int64).alias("secid"), "sec_id", "valid_from", "valid_to")
    pairs = df.select(pl.col("secid").cast(pl.Int64), "date").unique()
    hit = (pairs.join(link, on="secid", how="inner")
           .filter((pl.col("valid_from") <= pl.col("date"))
                   & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= pl.col("date"))))
           .sort("secid")
           .unique(["sec_id", "date"], keep="first", maintain_order=True)  # two secids on one name-day: lower secid
           .select("secid", "date", "sec_id"))
    return df.with_columns(pl.col("secid").cast(pl.Int64)).join(hit, on=["secid", "date"], how="inner").drop("secid")


def iv_fields(std: pl.DataFrame) -> pl.DataFrame:
    """``std``: long rows ``sec_id, date, days, cp_flag, impl_volatility``. Returns ``date, sec_id`` + IV_FIELDS."""
    out = None
    for cp, side in (("C", "call"), ("P", "put")):
        x = std.filter((pl.col("cp_flag") == cp) & pl.col("impl_volatility").is_not_null()
                       & pl.col("days").cast(pl.Int64).is_in(list(STD_ORDER)))
        if x.is_empty():
            continue
        w = x.with_columns(pl.col("days").cast(pl.Int64)).pivot(
            on="days", index=["sec_id", "date"], values="impl_volatility", aggregate_function="first")
        for d in STD_ORDER:
            if str(d) not in w.columns:
                w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(str(d)))
        for prev, d in zip(STD_ORDER, STD_ORDER[1:]):  # flat fill from the longest shorter tenor present
            w = w.with_columns(pl.col(str(d)).fill_null(pl.col(str(prev))))
        cols = [pl.col(str(STD_DAYS[n])).alias(f"implied_volatility_{side}_{n}") for n in STD_DAYS]
        cols.append(((pl.col("10") ** 2 * 10 + pl.col("30") ** 2 * 30) / 40).sqrt().alias(f"implied_volatility_{side}_20"))
        cols.append(pl.col("730").alias(f"implied_volatility_{side}_1080"))
        w = w.select("sec_id", "date", *cols)
        out = w if out is None else out.join(w, on=["sec_id", "date"], how="full", coalesce=True)
    if out is None:
        return pl.DataFrame(schema={"date": pl.Date, "sec_id": pl.Int64, **{f: pl.Float64 for f in IV_FIELDS}})
    for side in ("call", "put"):
        for n in IV_TENORS:
            if f"implied_volatility_{side}_{n}" not in out.columns:
                out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"implied_volatility_{side}_{n}"))
    out = out.with_columns([((pl.col(f"implied_volatility_call_{n}") + pl.col(f"implied_volatility_put_{n}")) / 2)
                            .alias(f"implied_volatility_mean_{n}") for n in IV_TENORS])
    return out.select("date", "sec_id", *IV_FIELDS).sort("date", "sec_id")


def pcr_fields(opv: pl.DataFrame) -> pl.DataFrame:
    """``opv``: long rows ``sec_id, date, cp_flag, volume, open_interest``. Returns ``date, sec_id, pcr_oi_all,
    pcr_vol_all``."""
    t = opv.group_by("sec_id", "date", "cp_flag").agg(pl.col("open_interest").sum(), pl.col("volume").sum())
    t = t.pivot(on="cp_flag", index=["sec_id", "date"], values=["open_interest", "volume"], aggregate_function="first")
    for m in ("open_interest", "volume"):
        for cp in ("C", "P"):
            if f"{m}_{cp}" not in t.columns:
                t = t.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"{m}_{cp}"))

    def ratio(m: str) -> pl.Expr:
        calls, puts = pl.col(f"{m}_C"), pl.col(f"{m}_P").fill_null(0.0)
        return pl.when(calls.is_not_null() & (calls > 0)).then(puts / calls)

    return t.select("date", "sec_id", ratio("open_interest").alias("pcr_oi_all"),
                    ratio("volume").alias("pcr_vol_all")).sort("date", "sec_id")


def spot_prices(secprd: pl.DataFrame) -> pl.DataFrame:
    """``secprd`` rows -> ``secid, date, spot`` (|close| finite and > 0)."""
    return (secprd.select(pl.col("secid").cast(pl.Int64), "date", pl.col("close").abs().alias("spot"))
            .filter(pl.col("spot").is_finite() & (pl.col("spot") > 0)).unique(["secid", "date"], keep="first"))


def _run_starts(sorted_lazy: pl.LazyFrame, keys: list[str]) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Collect a frame sorted by ``keys`` (+ more); return it with the first row of each ``keys`` run and the run
    index of every row."""
    df = sorted_lazy.with_columns(pl.struct(keys).rle_id().alias("_run")).collect()
    run = df["_run"].to_numpy().astype(np.int64)
    starts = np.flatnonzero(np.diff(run, prepend=-1))
    return df.drop("_run"), starts, run


def _run_counts(flag: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Number of True ``flag`` rows in each run."""
    return np.add.reduceat(flag.astype(np.int64), starts) if len(starts) else np.zeros(0, np.int64)


def _pooled(rows: pl.DataFrame) -> pl.DataFrame:
    """``iv`` = sum(iv * n) / sum(n): the mean of the strike's quotes, in the float steps of a one-row pool."""
    return rows.with_columns(((pl.col("iv") * pl.col("n")) / pl.col("n")).alias("iv"))


def _strike_rows(opt: pl.DataFrame, spot: pl.DataFrame, gkeys: list[str]) -> tuple[pl.DataFrame, np.ndarray]:
    """The slice's usable quotes as one row per ``gkeys`` + strike (``iv`` = mean of its quotes, ``n`` = their count)
    with the spot price, sorted by ``gkeys`` run then strike, and the first row of each run.

    Fast path: the four keys packed into one integer (when they fit) sort as one column, and when no strike has a
    second quote (the usual case) the quote mean is the quote itself, so the group_by is skipped."""
    iv, k = pl.col("impl_volatility"), pl.col("strike_price")
    base = (opt.lazy()
            .filter(iv.is_finite() & (iv > 0) & k.is_finite() & (k > 0) & (pl.col("ss_flag") == "0")
                    & ((pl.col("exdate") - pl.col("date")).dt.total_days() >= 1))
            .select(pl.col("secid").cast(pl.Int64), "date", "exdate", "cp_flag",
                    (k / 1000).alias("strike"), "impl_volatility"))
    x = base.join(spot.lazy(), on=["secid", "date"], how="inner").collect()
    day, dte = pl.col("date").cast(pl.Int64), (pl.col("exdate") - pl.col("date")).dt.total_days()
    # every key non-null and in range (a null would make the packed column float64 and merge keys above 2^53)
    fits = x.select(((pl.col("secid") >= 0) & (pl.col("secid") < 2 ** 33) & (day >= 0) & (day < 2 ** 16)
                     & (dte < 2 ** 12) & pl.col("cp_flag").is_in(["C", "P"])).all(ignore_nulls=False)).item()
    if fits is True:
        packed = ((pl.col("secid") * 2 ** 16 + day) * 2 ** 12 + dte) * 2 + (pl.col("cp_flag") == "P").cast(pl.Int64)
        x = x.with_columns(packed.alias("_g")).sort("_g", "strike")
        g, kk = x["_g"].to_numpy(), x["strike"].to_numpy()
        if not ((g[1:] == g[:-1]) & (kk[1:] == kk[:-1])).any():
            starts = np.flatnonzero(np.diff(g, prepend=g[:1] - 1)) if len(g) else np.zeros(0, np.int64)
            return x.drop("_g").rename({"impl_volatility": "iv"}).with_columns(pl.lit(1, dtype=pl.UInt32).alias("n")), starts
    x, starts, _ = _run_starts(
        base.group_by("secid", "date", "exdate", "cp_flag", "strike")
        .agg(pl.col("impl_volatility").mean().alias("iv"), pl.len().alias("n"))
        .join(spot.lazy(), on=["secid", "date"], how="inner")
        .sort(*gkeys, "strike"), gkeys)
    return x, starts


def skew_brackets(opt: pl.DataFrame, spot: pl.DataFrame, moneyness: tuple[float, ...] = SKEW_MONEYNESS) -> pl.DataFrame:
    """Bracketing strikes of one ``opprcd`` slice: per secid, date, expiry, side, target ``m`` (strike / spot) and
    ``side`` ("lo": strike <= m * spot, "hi": strike >= m * spot) the nearest strike, the mean IV of its quotes and
    their count ``n`` (``combine_brackets`` needs the count to pool slices).

    One sort, no per-target group_by: within a (secid, date, expiry, call or put) run sorted by strike, the strikes at
    or below a target are a prefix and those at or above it a suffix, so the nearest ones sit at the prefix's end and
    the suffix's start (each strike is one row after the quote mean)."""
    gkeys = ["secid", "date", "exdate", "cp_flag"]
    x, starts = _strike_rows(opt, spot, gkeys)
    ends = np.append(starts[1:], x.height) if len(starts) else starts
    strike, s = x["strike"].to_numpy(), x["spot"].to_numpy()
    x = x.select(*gkeys, "strike", "iv", "n")
    parts = []
    for m in moneyness:
        target = s * m
        n_le, n_ge = _run_counts(strike <= target, starts), _run_counts(strike >= target, starts)
        for side, idx in (("lo", (starts + n_le - 1)[n_le > 0]), ("hi", (ends - n_ge)[n_ge > 0])):
            parts.append(x[idx].select(*gkeys, pl.lit(m).alias("m"), pl.lit(side).alias("side"), "strike", "iv", "n"))
    return _pooled(pl.concat(parts))


def _pick(lazy: pl.LazyFrame) -> pl.LazyFrame:
    """The original pooled pick (main before ENG-516): per bracket key the nearest strike, ``iv`` = sum(iv * n) /
    sum(n) over the rows with that strike. Kept for the keys whose strike sits in several slices: the published
    values were summed this way, and polars' float sum depends on how the reduction runs, not only on the values."""
    order = pl.when(pl.col("side") == "lo").then(-pl.col("strike")).otherwise(pl.col("strike"))
    hit = pl.col("_ord") == pl.col("_ord").min()
    return (lazy.with_columns(order.alias("_ord")).group_by(_BKEYS)
            .agg(pl.col("strike").filter(hit).first(),
                 (pl.col("iv").filter(hit) * pl.col("n").filter(hit)).sum().alias("_sum"),
                 pl.col("n").filter(hit).sum())
            .select(*_BKEYS, "strike", (pl.col("_sum") / pl.col("n")).alias("iv"), "n"))


def combine_brackets(parts: pl.DataFrame) -> pl.DataFrame:
    """Merge ``skew_brackets`` outputs of several slices (a contract set split across files) into one: per bracket key
    the strike nearest the target (the highest ``lo`` strike, the lowest ``hi`` strike), its quotes pooled by count
    over every slice that has that strike, so a strike's quotes split across slices weigh by count, not by which
    slice won.

    Fast path: a stable sort puts each key's nearest strike first; a key whose nearest strike comes from one slice
    takes that row. The few keys whose nearest strike sits in several slices go through ``_pick`` with all their
    rows, in their original order, so their pooled sums are the original ones bit for bit."""
    order = pl.when(pl.col("side") == "lo").then(-pl.col("strike")).otherwise(pl.col("strike"))
    x, starts, run = _run_starts(parts.lazy().with_row_index("_i").with_columns(order.alias("_ord"))
                                 .sort(*_BKEYS, "_ord", maintain_order=True), _BKEYS)
    ordv = x["_ord"].to_numpy()
    hit = ordv == ordv[starts][run] if len(starts) else np.zeros(0, bool)  # the nearest strike, in every slice
    several = np.bincount(run[hit], minlength=len(starts))[run] > 1  # every row of a key that needs pooling
    one = _pooled(x.filter(pl.Series(hit & ~several)).drop("_i", "_ord"))
    if not several.any():
        return one
    rows = parts[np.sort(x["_i"].to_numpy()[several])]  # those keys' rows, in the input order
    return pl.concat([one, _pick(rows.lazy()).collect()])


def skew_fields(brackets: pl.DataFrame, spot: pl.DataFrame, tenors: tuple[int, ...] = IV_TENORS,
                moneyness: tuple[float, ...] = SKEW_MONEYNESS) -> pl.DataFrame:
    """``brackets`` (complete for every secid-date) -> ``secid, date`` + ``iv_<m>_<N>`` (mean IV at moneyness m,
    tenor N) and ``implied_volatility_mean_skew_<N>`` = iv(moneyness[0]) - iv(moneyness[-1])."""
    keys = ["secid", "date", "exdate", "cp_flag", "m"]
    w = (brackets.join(spot, on=["secid", "date"], how="inner")
         .pivot(on="side", index=[*keys, "spot"], values=["strike", "iv"], aggregate_function="first"))
    for c in ("strike_lo", "strike_hi", "iv_lo", "iv_hi"):
        if c not in w.columns:
            w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    k_lo, k_hi, v_lo, v_hi = pl.col("strike_lo"), pl.col("strike_hi"), pl.col("iv_lo"), pl.col("iv_hi")
    target = pl.col("spot") * pl.col("m")
    per_exp = w.select(
        "secid", "date", "cp_flag", "m", (pl.col("exdate") - pl.col("date")).dt.total_days().alias("dte"),
        pl.when(v_lo.is_null()).then(v_hi).when(v_hi.is_null()).then(v_lo).when(k_hi == k_lo).then(v_lo)
        .otherwise(v_lo + (v_hi - v_lo) * (target - k_lo) / (k_hi - k_lo)).alias("iv")).lazy()
    g = ["secid", "date", "cp_flag", "m"]
    # per (secid, date, side, m) run sorted by days to expiry (one row per expiry): the expiries at or below a tenor
    # are a prefix and those at or above it a suffix, as for the strikes in skew_brackets
    per_exp, starts, _ = _run_starts(per_exp.sort(*g, "dte"), g)
    ends = np.append(starts[1:], per_exp.height) if len(starts) else starts
    dte = per_exp["dte"].to_numpy()
    ivs = per_exp["iv"]
    iv_ok = ivs.is_not_null().to_numpy()
    ivv = ivs.fill_null(np.nan).to_numpy()
    out = per_exp[starts].select(g)
    for n in tenors:
        n_le, n_ge = _run_counts(dte <= n, starts), _run_counts(dte >= n, starts)
        lo, hi = np.maximum(starts + n_le - 1, 0), np.minimum(ends - n_ge, max(per_exp.height - 1, 0))
        has_a, has_b = (n_le > 0) & iv_ok[lo], (n_ge > 0) & iv_ok[hi]
        a, b, d_lo, d_hi = ivv[lo], ivv[hi], dte[lo], dte[hi]
        with np.errstate(divide="ignore", invalid="ignore"):
            mid = a + (b - a) * (n - d_lo) / (d_hi - d_lo)
        val = np.where(~has_a, b, np.where(~has_b, a, np.where(d_hi == d_lo, a, mid)))
        out = out.with_columns(pl.Series(f"t{n}", val, dtype=pl.Float64).set(pl.Series(~(has_a | has_b)), None))
    side = out.pivot(on="cp_flag", index=["secid", "date", "m"], values=[f"t{n}" for n in tenors],
                     aggregate_function="first")
    cols = []
    for n in tenors:
        c, p = (f"t{n}_C", f"t{n}_P") if len(tenors) > 1 else ("C", "P")
        for name in (c, p):
            if name not in side.columns:
                side = side.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
        cols.append(((pl.col(c) + pl.col(p)) / 2).alias(f"t{n}"))
    mean = side.select("secid", "date", "m", *cols)
    res = None
    for m in moneyness:
        part = mean.filter(pl.col("m") == m).select(
            "secid", "date", *[pl.col(f"t{n}").alias(f"iv_{m:g}_{n}") for n in tenors])
        res = part if res is None else res.join(part, on=["secid", "date"], how="full", coalesce=True)
    lo_m, hi_m = f"{moneyness[0]:g}", f"{moneyness[-1]:g}"
    return res.with_columns([(pl.col(f"iv_{lo_m}_{n}") - pl.col(f"iv_{hi_m}_{n}")).alias(f"implied_volatility_mean_skew_{n}")
                             for n in tenors]).sort("date", "secid")


def _window_rows(d64: np.ndarray, rows: np.ndarray, days: int) -> tuple[np.ndarray, np.ndarray]:
    """For the session rows ``rows``: first row of (d - days, d] and whether the history covers the window."""
    lo = np.searchsorted(d64, d64[rows] - np.timedelta64(days, "D"), side="right")
    return lo, d64[0] <= d64[rows] - np.timedelta64(days, "D")


def optionable(dates: list[dt.date], names: list[int], seen: pl.DataFrame) -> np.ndarray:
    """Boolean (sessions x names): an ``opvold`` row (``seen``: sec_id, date) within the last OPTIONABLE_DAYS
    calendar days; sessions after the last ``opvold`` date carry the state of that date."""
    d64 = np.array(dates, dtype="datetime64[D]")
    col = {n: j for j, n in enumerate(names)}
    hit = np.zeros((len(dates), len(names)), dtype=np.float64)
    pos = {d: i for i, d in enumerate(dates)}
    s = seen.filter(pl.col("sec_id").is_in(names))
    ii = np.array([pos.get(d, -1) for d in s["date"].to_list()], dtype=np.int64)
    jj = np.array([col[n] for n in s["sec_id"].to_list()], dtype=np.int64)
    ok = ii >= 0
    hit[ii[ok], jj[ok]] = 1.0
    cum = np.vstack([np.zeros((1, len(names))), np.cumsum(hit, axis=0)])
    rows = np.arange(len(dates))
    lo, _ = _window_rows(d64, rows, OPTIONABLE_DAYS)
    mask = (cum[rows + 1] - cum[lo]) > 0
    if not seen.is_empty():
        last = np.datetime64(max(seen["date"].to_list()), "D")
        after = np.where(d64 > last)[0]
        if after.size and after[0] > 0:
            mask[after] = mask[after[0] - 1]
    return mask


def hv_fields(dates: list[dt.date], ret: np.ndarray, high: np.ndarray, low: np.ndarray, rows: np.ndarray,
              windows: tuple[int, ...] = HV_WINDOWS) -> dict[str, np.ndarray]:
    """Historical and Parkinson volatility on the session ``rows`` (arrays: sessions x names, NaN = missing)."""
    d64 = np.array(dates, dtype="datetime64[D]")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log1p(ret)
        hl = np.log(high / low) ** 2
    out: dict[str, np.ndarray] = {}
    for kind, x in (("historical", r), ("parkinson", hl)):
        valid = np.isfinite(x)
        xv = np.where(valid, x, 0.0)
        pad = np.zeros((1, x.shape[1]))
        n = np.vstack([pad, np.cumsum(valid, axis=0)])
        s1 = np.vstack([pad, np.cumsum(xv, axis=0)])
        s2 = np.vstack([pad, np.cumsum(xv * xv, axis=0)]) if kind == "historical" else None
        for w in windows:
            lo, full = _window_rows(d64, rows, w)
            hi = rows + 1
            cnt = n[hi] - n[lo]
            need = np.maximum((hi - lo) // 2, 2)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                if kind == "historical":
                    m = (s1[hi] - s1[lo]) / cnt
                    val = np.sqrt(np.maximum(((s2[hi] - s2[lo]) - cnt * m * m) / (cnt - 1), 0.0) * 252)
                else:
                    val = np.sqrt((s1[hi] - s1[lo]) / cnt / (4 * np.log(2)) * 252)
            out[f"{kind}_volatility_{w}"] = np.where((cnt >= need) & full[:, None] & np.isfinite(val), val, np.nan)
    return out


_FETCH_STREAMS = 4  # ranged GETs per part at once: one S3 stream gives the server about 155 MB/s, four about 400


def fetch_parallel(client: LakeClient, key: str, size: int, etag: str, streams: int = _FETCH_STREAMS) -> bytes:
    """The ``size`` bytes of the version of ``key`` listed with ``etag``, as ``streams`` contiguous ranged GETs in
    parallel, joined in order. Every GET is pinned to that ETag, so an object replaced mid-read raises
    ``InputChanged`` instead of joining ranges of two versions (even two of the same size)."""
    edges = [size * i // streams for i in range(streams + 1)]
    spans = [(a, b) for a, b in zip(edges, edges[1:]) if b > a]
    if not spans:  # an empty object: nothing to read
        return b""
    with ThreadPoolExecutor(len(spans)) as ex:
        chunks = list(ex.map(lambda ab: client.get_range(key, *ab, etag), spans))
    data = b"".join(chunks)
    if len(data) != size:
        raise ValueError(f"{key}: read {len(data)} bytes, listed {size} (changed during the read?)")
    return data


def _check_memory_settings(workers: int, chunk_rows: int, buckets: int) -> None:
    if workers < 1 or chunk_rows < 1 or buckets < 1:
        raise ValueError(f"workers, skew chunk rows and skew buckets must be >= 1 "
                         f"(got {workers}, {chunk_rows}, {buckets})")


def skew_year(client: LakeClient, year: int, id_map: pl.DataFrame, tenors: tuple[int, ...] = IV_TENORS,
              moneyness: tuple[float, ...] = SKEW_MONEYNESS, workers: int = SKEW_WORKERS,
              chunk_rows: int = SKEW_CHUNK_ROWS, buckets: int = SKEW_BUCKETS) -> pl.DataFrame | None:
    """One year of skew fields (``date, sec_id`` + ``iv_<m>_<N>`` + skew) from ``opprcd_slim<year>``, or None
    without that archive. ``workers`` parts stream through memory at a time (no mirror copy), each in ``chunk_rows``
    row slices; the slices' bracket partials go to a temporary directory and are combined in ``buckets`` secid
    buckets."""
    _check_memory_settings(workers, chunk_rows, buckets)
    parts = [k for k in client.list_keys(f"{OM_PREFIX}opprcd_slim{year}/") if k.key.endswith(".parquet")]
    spot_keys = [k.key for k in client.list_keys(f"{OM_PREFIX}secprd{year}/") if k.key.endswith(".parquet")]
    if not parts or not spot_keys:
        return None
    base = private_temp_base("the options skew staging files")
    spot = pl.concat([spot_prices(pl.read_parquet(io.BytesIO(client.get_bytes(k)), columns=["secid", "date", "close"]))
                      for k in spot_keys]).unique(["secid", "date"], keep="first")  # a name-day split across parts
    with tempfile.TemporaryDirectory(prefix="option8_skew_", dir=base) as tmp, ThreadPoolExecutor(1) as fetch:
        def one(i: int, opts: list[pl.DataFrame]) -> None:
            opt = opts.pop()
            # only this part's names: the per-slice spot join then hashes thousands of rows, not the year's 2.5M
            pspot = spot.join(opt.select(pl.col("secid").cast(pl.Int64).unique()), on="secid", how="semi")
            # the slices' partials carry quote counts and pool exactly in the bucket combine; each part writes one
            # file per secid bucket (numbered, so two parts sharing a basename cannot overwrite), so a bucket reads
            # only its own rows
            with ThreadPoolExecutor(SKEW_THREADS) as px:  # slice order kept, so pooling sums in a fixed order
                b = pl.concat(list(px.map(lambda r0: skew_brackets(opt.slice(r0, chunk_rows), pspot, moneyness),
                                          range(0, max(opt.height, 1), chunk_rows))))
            del opt
            b = b.with_columns((pl.col("secid") % buckets).alias("_b"))
            for (k,), part in b.partition_by("_b", include_key=False, as_dict=True).items():
                (Path(tmp) / f"b{k:04d}").mkdir(exist_ok=True)
                part.write_parquet(Path(tmp) / f"b{k:04d}" / f"{i:05d}.parquet")

        # the next ``workers`` parts download while the current ones compute
        def read(k) -> pl.DataFrame:
            return pl.read_parquet(io.BytesIO(fetch_parallel(client, k.key, k.size, k.etag)), columns=SLIM_COLUMNS)

        ahead = [fetch.submit(read, k) for k in parts[:workers]]
        with ThreadPoolExecutor(workers) as ex:
            for i0 in range(0, len(parts), workers):
                opts = [[f.result()] for f in ahead]  # one-item lists: ``one`` drops its part once sliced
                ahead = [fetch.submit(read, k) for k in parts[i0 + workers:i0 + 2 * workers]]
                list(ex.map(one, range(i0, i0 + len(opts)), opts))
        def bucket(k: int) -> pl.DataFrame | None:
            files = sorted((Path(tmp) / f"b{k:04d}").glob("*.parquet"))
            if files and (b := combine_brackets(pl.read_parquet(files))).height:
                return skew_fields(b, spot.filter(pl.col("secid") % buckets == k), tenors, moneyness)
            return None

        with ThreadPoolExecutor(SKEW_THREADS) as px:
            out = [r for r in px.map(bucket, range(buckets)) if r is not None]
    return map_secid(pl.concat(out), id_map).sort("date", "sec_id") if out else None


def _wide_year(paths: dict[int, Path], years: list[int]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(paths[y]) for y in years if y in paths], how="diagonal").sort("date")


def build_features_option8(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None,
                           workers: int = SKEW_WORKERS, skew_buckets: int = SKEW_BUCKETS,
                           skew_chunk_rows: int = SKEW_CHUNK_ROWS) -> list[str]:
    """Build option8 into the local mirror year by year, uploading every file written to the same key. ``workers``,
    ``skew_buckets`` and ``skew_chunk_rows`` bound the skew build's memory (see ``skew_year``); they are checked
    before anything is read, even when no skew field is built."""
    want = [f for f in FIELDS if fields is None or f in fields]
    unknown = sorted(set(fields or ()) - set(FIELDS))
    if unknown:
        raise ValueError(f"not option8 fields: {', '.join(unknown)}")
    _check_memory_settings(workers, skew_chunk_rows, skew_buckets)
    client.mirror(ID_MAP_KEY)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY))
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    meta0 = {"kind": "MATRIX", "dataset": DATASET, "git_commit": commit, "built_at": built_at}
    written: dict[str, None] = {}

    def upload(field: str, year: int) -> None:
        for suffix in ("parquet", "meta.json"):
            path = out_root / field / f"year={year}.{suffix}"
            if path.exists():
                client.put_file(path, f"{UPLOAD_PREFIX}{field}/{path.name}")
        written[field] = None

    opv_scan = None
    if any(f in want for f in HV_FIELDS + PCR_FIELDS):
        opv_dir = Path(client.mirror(f"{OM_PREFIX}opvold/"))
        opv_scan = pl.scan_parquet(sorted(opv_dir.glob("*.parquet"))).select(
            "secid", "date", "cp_flag", "volume", "open_interest")

    def opv_years(ys: list[int]) -> pl.DataFrame | None:
        if opv_scan is None:
            return None
        return map_secid(opv_scan.filter(pl.col("date").dt.year().is_in(ys)).collect(), id_map)
    price_paths = {f: {int(p.stem.split("=")[1]): p for p in Path(client.mirror(f"{UPLOAD_PREFIX}{f}/")).glob("year=*.parquet")}
                   for f in PRICE_FIELDS} if any(f in want for f in HV_FIELDS) else {}
    for year in years:
        iv_want = [f for f in want if f in IV_FIELDS]
        if iv_want:
            keys = client.list_keys(f"{OM_PREFIX}stdopd{year}/")
            if keys:
                d = Path(client.mirror(f"{OM_PREFIX}stdopd{year}/"))
                std = map_secid(pl.read_parquet(sorted(d.glob("*.parquet")),
                                                columns=["secid", "date", "days", "cp_flag", "impl_volatility"]), id_map)
                iv = iv_fields(std)
                del std
                for f in iv_want:
                    long = iv.select("date", "sec_id", f).filter(pl.col(f).is_not_null())
                    if long.is_empty():
                        continue
                    rule = {"source": f"{OM_PREFIX}stdopd{year}", "recipe": "stdopd ATM-forward IV, see module doc"}
                    write_wide(long, f, out_root, meta={**meta0, "rule": rule})
                    upload(f, year)
                del iv
        skew_want = [f for f in want if f in SKEW_FIELDS]
        if skew_want and (sk := skew_year(client, year, id_map, workers=workers, chunk_rows=skew_chunk_rows,
                                          buckets=skew_buckets)) is not None:
            rule = {"source": f"{OM_PREFIX}opprcd_slim{year} + secprd{year}", "recipe": "Quantcha 90%-110% skew"}
            def write_skew(f: str) -> None:
                long = sk.select("date", "sec_id", f).filter(pl.col(f).is_finite())
                if not long.is_empty():
                    write_wide(long, f, out_root, meta={**meta0, "rule": rule})
                    upload(f, year)

            with ThreadPoolExecutor(4) as px:  # a ~6000-column file takes about 1 s to pivot and write
                list(px.map(write_skew, skew_want))
            del sk
        pcr_want = [f for f in want if f in PCR_FIELDS]
        opv = opv_years([year - 1, year])
        if pcr_want and opv is not None and not opv.filter(pl.col("date").dt.year() == year).is_empty():
            pcr = pcr_fields(opv.filter(pl.col("date").dt.year() == year))
            for f in pcr_want:
                long = pcr.select("date", "sec_id", f).filter(pl.col(f).is_not_null())
                if not long.is_empty():
                    write_wide(long, f, out_root, meta={**meta0, "rule": {"source": f"{OM_PREFIX}opvold"}})
                    upload(f, year)
        hv_want = [f for f in want if f in HV_FIELDS]
        if hv_want and year in price_paths.get("returns", {}):
            ys = [y for y in (year - 1, year)]
            ret = _wide_year(price_paths["returns"], ys)
            dates = ret["date"].to_list()
            rows = np.array([i for i, x in enumerate(dates) if x.year == year])
            names = [c for c in ret.columns if c != "date" and ret[c][int(rows[0]):].null_count() < len(rows)]
            hi_w = _wide_year(price_paths["high"], ys)
            lo_w = _wide_year(price_paths["low"], ys)
            seen = opv.select("sec_id", "date").unique() if opv is not None else pl.DataFrame()
            parts: dict[str, list[np.ndarray]] = {f: [] for f in hv_want}
            for c0 in range(0, len(names), SEC_CHUNK):
                cols = names[c0:c0 + SEC_CHUNK]

                def arr(w: pl.DataFrame) -> np.ndarray:
                    w = w.join(pl.DataFrame({"date": dates}), on="date", how="right").sort("date")
                    return np.column_stack([w[c].cast(pl.Float64).fill_null(np.nan).to_numpy() if c in w.columns
                                            else np.full(len(dates), np.nan) for c in cols])

                vals = hv_fields(dates, arr(ret), arr(hi_w), arr(lo_w), rows)
                mask = optionable(dates, [int(c) for c in cols], seen)[rows] if seen.height else np.ones((len(rows), len(cols)), bool)
                for f in hv_want:
                    parts[f].append(np.where(mask, vals[f], np.nan))
            for f in hv_want:
                mat = np.hstack(parts[f])
                wide = pl.DataFrame(mat, schema=names, orient="row", nan_to_null=True).with_columns(
                    pl.Series("date", [dates[i] for i in rows], dtype=pl.Date)).select("date", *names)
                _write(wide, f, out_root, year, {**meta0, "rule": {"inputs": list(PRICE_FIELDS), "mask": "opvold 30d"}})
                upload(f, year)
        log.info("%d: %d fields written so far", year, len(written))
    return [f for f in want if f in written]
