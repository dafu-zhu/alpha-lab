"""BRAIN model51 (systematic risk) fields as wide date x sec_id matrices: rolling beta / correlation / systematic and
unsystematic risk of each stock against SPY, from our own daily returns.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``), column ``date`` then one Float64
column per security, named ``str(sec_id)``, ascending. A year file holds every sec_id with a non-null return in that
year.

Rules
-----
* x = log1p(SPY return), y = log1p(stock return), per session of the ``returns`` feature (the master calendar).
* Window on d = the sessions in the last ``window`` CALENDAR days through d: (d - window days, d] (BRAIN's "last 90
  calendar days"; calibrated in batch 6). Only pairs where both returns are non-null count; the value is null with
  fewer pairs than half the window's sessions (at least 2), and null while the window reaches back before the first
  row of ``returns`` (an incomplete window is never filled from the few rows present). Moments use the sample (ddof=1) convention over those
  pairs (ratio forms do not depend on it).
* beta = cov(x, y) / var(x); correlation = Pearson r.
* systematic: share = r^2, variance = beta^2 * var(x). BRAIN's ``systematic_risk_*`` ranks as the variance form
  (batch 6), although its description says R^2; the field map says which form a field uses.
* unsystematic: share = 1 - r^2, variance = var(y) - beta^2 * var(x).
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import polars as pl

from alphalab.build.features_pv1 import UPLOAD_PREFIX, _write
from alphalab.build.master import _git_commit
from alphalab.fields.field_map import FieldSpec
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

DATASET = "model51"
FAMILY = "risk"
RETURNS_PREFIX = "alphalab/features/returns/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
SEC_CHUNK = 1000
DEFAULT_YEARS = range(2009, 2027)


def _window_stats(cums: list[np.ndarray], lo: np.ndarray, hi: np.ndarray, full: np.ndarray) -> dict[str, np.ndarray]:
    """Sums over rows [lo, hi) of the cumulative arrays, then moments; NaN with fewer pairs than half the window's
    rows (``(hi - lo) // 2``, at least 2) and on rows whose window is not ``full`` (starts before the history)."""
    n, sx, sy, sxx, syy, sxy = (c[hi] - c[lo] for c in cums)
    need = np.where(full, np.maximum((hi - lo) // 2, 2), np.inf)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        n_ = np.where(n >= need, n, np.nan)
        vx = (sxx - sx * sx / n_) / (n_ - 1)
        vy = (syy - sy * sy / n_) / (n_ - 1)
        cov = (sxy - sx * sy / n_) / (n_ - 1)
        beta = cov / vx
        corr = cov / np.sqrt(vx * vy)
    return {"vx": vx, "vy": vy, "beta": beta, "corr": corr}


def _field(kind: str, form: str, s: dict[str, np.ndarray]) -> np.ndarray:
    beta, corr = s["beta"], s["corr"]
    if kind == "beta":
        out = beta
    elif kind == "correlation":
        out = corr
    elif kind == "systematic":
        out = corr**2 if form == "share" else beta**2 * s["vx"]
    else:
        out = 1 - corr**2 if form == "share" else s["vy"] - beta**2 * s["vx"]
    return np.where(np.isfinite(out), out, np.nan)


def build_model51(
    returns: pl.DataFrame, spy_sec_id: int, specs: list[FieldSpec], out_root: Path, years: range
) -> list[str]:
    """Write the model51 fields of ``specs`` for ``years``. ``returns`` is the wide returns feature over all years
    (prior years warm up the windows); its rows are the sessions. Returns the ids written."""
    for s in specs:
        if s.family != FAMILY:
            raise ValueError(f"{s.id}: family {s.family!r} is not built by model51 features")
    spy_col = str(spy_sec_id)
    if spy_col not in returns.columns:
        raise ValueError(f"SPY sec_id {spy_sec_id} is not a column of returns")
    if not returns["date"].is_sorted():
        returns = returns.sort("date")
    dates = returns["date"].to_list()
    d64 = np.array(dates, dtype="datetime64[D]")
    names = [c for c in returns.columns if c != "date"]
    x_all = np.log1p(returns[spy_col].cast(pl.Float64).fill_null(np.nan).to_numpy())
    x_all = np.where(np.isfinite(x_all), x_all, np.nan)  # a -100% return (log1p = -inf) is missing
    windows = sorted({s.params["window"] for s in specs})
    max_w = windows[-1] if windows else 1
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"returns": RETURNS_PREFIX, "benchmark_sec_id": spy_sec_id}
    written: dict[str, None] = {}
    for year in years:
        idx = [i for i, d in enumerate(dates) if d.year == year]
        if not idx or not specs:
            log.info("%d: no sessions, skipped", year)
            continue
        i0, i1 = idx[0], idx[-1] + 1
        # window rows (d - w days, d]: first row after d - w; cumulative arrays start at the earliest such row
        los = {w: np.searchsorted(d64, d64[i0:i1] - np.timedelta64(w, "D"), side="right") for w in windows}
        full = {w: d64[0] <= d64[i0:i1] - np.timedelta64(w, "D") for w in windows}  # history covers the window
        start = int(los[max_w][0]) if windows else i0
        hi = np.arange(i0, i1) - start + 1  # exclusive row ends into the cumulative arrays
        year_cols = [n for n in names if returns[n][i0:i1].null_count() < i1 - i0]
        x = x_all[start:i1]
        parts: dict[str, list[np.ndarray]] = {s.id: [] for s in specs}
        for c0 in range(0, len(year_cols), SEC_CHUNK):
            cols = year_cols[c0:c0 + SEC_CHUNK]
            y = np.log1p(returns.select(cols)[start:i1].to_numpy().astype(np.float64))  # nulls -> NaN
            valid = np.isfinite(y) & np.isfinite(x)[:, None]  # NaN and +-inf (return -1.0) are missing
            xv = np.where(valid, x[:, None], 0.0)
            yv = np.where(valid, y, 0.0)
            pad = np.zeros((1, y.shape[1]))
            cums = [
                np.vstack([pad, np.cumsum(a, axis=0)])
                for a in (valid.astype(np.float64), xv, yv, xv * xv, yv * yv, xv * yv)
            ]
            stats = {w: _window_stats(cums, los[w] - start, hi, full[w]) for w in windows}
            del cums
            for s in specs:
                p = s.params
                parts[s.id].append(_field(p["kind"], p["form"], stats[p["window"]]))
        for s in specs:
            mat = np.hstack(parts[s.id]) if parts[s.id] else np.empty((i1 - i0, 0))
            wide = pl.DataFrame(mat, schema=year_cols, orient="row", nan_to_null=True).with_columns(
                pl.Series("date", dates[i0:i1], dtype=pl.Date)
            ).select("date", *year_cols)
            meta = {
                "rule": {"family": s.family, "params": s.params}, "kind": "MATRIX", "dataset": DATASET,
                "inputs": inputs, "git_commit": commit, "built_at": built_at,
            }
            _write(wide, s.id, Path(out_root), year, meta)
            written[s.id] = None
        log.info("%d: %d fields written so far", year, len(written))
    return [s.id for s in specs if s.id in written]


def _spy_sec_id(id_map: pl.DataFrame, on: dt.date) -> int:
    hit = id_map.filter(
        (pl.col("id_type") == "ticker") & (pl.col("id_value") == "SPY")
        & (pl.col("valid_from") <= on) & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= on))
    )
    if hit.is_empty():
        raise ValueError(f"no SPY row open on {on} in id_map")
    return int(hit["sec_id"][0])


def build_features_model51(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build model51 into the local mirror year by year, uploading every file written to the same key."""
    from alphalab.fields.field_map import load_field_map

    specs = [
        s for s in load_field_map().values()
        if s.dataset == DATASET and s.family == FAMILY and (fields is None or s.id in fields)
    ]
    ret_dir = Path(client.mirror(RETURNS_PREFIX))
    client.mirror(ID_MAP_KEY)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY))
    spy = _spy_sec_id(id_map, dt.date.today())
    files = {int(p.stem.split("=")[1]): p for p in ret_dir.glob("year=*.parquet")}
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names: dict[str, None] = {}
    for year in years:
        # the 360-calendar-day window reaches into the prior year only
        ys = [y for y in (year - 1, year) if y in files]
        if year not in ys:
            continue
        returns = pl.concat([pl.read_parquet(files[y]) for y in ys], how="diagonal").sort("date")
        for field in build_model51(returns, spy, specs, out_root, range(year, year + 1)):
            names[field] = None
            for suffix in ("parquet", "meta.json"):
                path = out_root / field / f"year={year}.{suffix}"
                if path.exists():
                    client.put_file(path, f"{UPLOAD_PREFIX}{field}/{path.name}")
    return list(names)
