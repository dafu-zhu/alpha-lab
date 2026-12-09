"""The 101 Formulaic Alphas (Kakushadze 2016) in BRAIN FASTEXPR, and a baseline simulation of all of them.

Library (``load_library``): ``configs/alpha101_brain.yaml``, ids ``A001``..``A101`` -> expression; the file's header
documents the translation from the paper.

Baseline (``run_baseline``): every id simulated under one ``SimSettings`` (default ``baseline_settings``: BRAIN
defaults over 2010-01-04 -> the last calendar session) and ``Conventions``, one row per id:

    id, ok, error, sharpe, turnover, fitness, returns, drawdown, seconds, pnl_sha1

``ok`` is False when the simulation raised; ``error`` is then the exception and the metrics and hash are null. The
metrics are ``metrics(result)`` (fractions, as in ``Metrics``); ``seconds`` is the wall time of simulation plus
metrics; ``pnl_sha1`` is the SHA-1 of the in-window daily PnL as little-endian float64 bytes, so equal hashes across
runs mean a deterministic simulation. The table is written to the mirror path of
``alphalab/reports/alpha101_baseline_<today>[_<tag>].parquet`` and uploaded to that key unless ``upload=False``.

``run`` is ``alab sim alpha101``: the full baseline (uploaded) or, with ``smoke``, A001, A012 and A101 over 2019
into ``..._smoke.parquet`` (not uploaded). Exit code 0 when every alpha ran and held a position (turnover > 0).
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from alphalab.lake.client import check_mirror_destinations, clear_etag
from alphalab.sim.engine import SimResult, simulate
from alphalab.sim.metrics import metrics
from alphalab.sim.settings import CONFIG_DIR, Conventions, SimSettings
from alphalab.sim.store import FeatureStore

LIBRARY_PATH = CONFIG_DIR / "alpha101_brain.yaml"
BASELINE_START = "2010-01-04"
REPORT_PREFIX = "alphalab/reports/"
SMOKE_IDS = ("A001", "A012", "A101")
SMOKE_SETTINGS = SimSettings(startDate="2019-01-01", endDate="2019-12-31")
METRICS = ("sharpe", "turnover", "fitness", "returns", "drawdown")
SCHEMA = {"id": pl.String, "ok": pl.Boolean, "error": pl.String, **dict.fromkeys(METRICS, pl.Float64),
          "seconds": pl.Float64, "pnl_sha1": pl.String}

log = logging.getLogger(__name__)


def load_library(path: str | Path = LIBRARY_PATH) -> dict[str, str]:
    """Alpha101 id (``A001``..``A101``, file order) -> BRAIN FASTEXPR expression."""
    return {str(k): str(v) for k, v in yaml.safe_load(Path(path).read_text(encoding="utf-8")).items()}


def baseline_settings(store: FeatureStore) -> SimSettings:
    """BRAIN default settings over 2010-01-04 -> the store calendar's last session."""
    last = store.sessions(date.min, date.max)[-1].item()
    return SimSettings(startDate=BASELINE_START, endDate=last.isoformat())


def pnl_sha1(result: SimResult) -> str:
    """SHA-1 of the in-window daily PnL as little-endian float64 bytes."""
    return hashlib.sha1(np.ascontiguousarray(result.pnl["pnl"].to_numpy(), dtype="<f8").tobytes()).hexdigest()


def report_key(day: date, tag: str | None = None) -> str:
    return f"{REPORT_PREFIX}alpha101_baseline_{day.isoformat()}{f'_{tag}' if tag else ''}.parquet"


def _row(aid: str, expr: str, settings: SimSettings, store: FeatureStore, conv: Conventions) -> dict:
    row = {**dict.fromkeys(SCHEMA), "id": aid}
    t0 = time.perf_counter()
    try:
        res = simulate(expr, settings, store, conv)
        m = metrics(res)
        row.update(ok=True, pnl_sha1=pnl_sha1(res), **{k: getattr(m, k) for k in METRICS})
    except Exception as e:  # one failing alpha must not stop the baseline: it is reported in its row
        row.update(ok=False, error=f"{type(e).__name__}: {e}")
    row["seconds"] = time.perf_counter() - t0
    return row


def run_baseline(
    store: FeatureStore,
    conv: Conventions,
    settings: SimSettings | None = None,
    ids: Sequence[str] | None = None,
    *,
    client=None,
    tag: str | None = None,
    upload: bool = True,
) -> pl.DataFrame:
    """Simulate ``ids`` (default: the whole library, in order) and write/upload the table; see the module docstring.

    ``client`` (default ``LakeClient.from_env()``) gives the mirror path and the upload; ``tag`` suffixes the file name.
    """
    if client is None:
        from alphalab.lake.client import LakeClient

        client = LakeClient.from_env()
    key = report_key(date.today(), tag)
    path = Path(client.local_path(key))
    check_mirror_destinations(path)
    settings = baseline_settings(store) if settings is None else settings
    lib = load_library()
    rows = []
    for aid in (lib if ids is None else ids):
        r = _row(aid, lib[aid], settings, store, conv)
        rows.append(r)
        log.info("%s %s %.1fs%s", aid, "ok" if r["ok"] else "ERROR", r["seconds"],
                 f" sharpe {r['sharpe']:.2f}" if r["ok"] else f" {r['error'].splitlines()[0]}")
    df = pl.DataFrame(rows, schema=SCHEMA)
    path.parent.mkdir(parents=True, exist_ok=True)
    clear_etag(path)
    df.write_parquet(path)
    if upload:
        client.put_file(path, key)
    return df


def run(smoke: bool = False, *, client=None, store: FeatureStore | None = None, conv: Conventions | None = None) -> int:
    """``alab sim alpha101``: run the baseline (``smoke``: SMOKE_IDS over SMOKE_SETTINGS, not uploaded) and print a
    summary. Exit code 0 when every alpha ran and held a position, else 1."""
    if client is None:
        from alphalab.lake.client import LakeClient

        client = LakeClient.from_env()
    store = FeatureStore(client.local_path("alphalab")) if store is None else store
    conv = Conventions.load() if conv is None else conv
    t0 = time.monotonic()
    tag = "smoke" if smoke else None
    key = report_key(date.today(), tag)
    if smoke:
        df = run_baseline(store, conv, SMOKE_SETTINGS, SMOKE_IDS, client=client, tag=tag, upload=False)
    else:
        df = run_baseline(store, conv, client=client)
    ok = df.filter(pl.col("ok"))
    flat = ok.filter(pl.col("turnover") == 0)["id"].to_list()
    print(f"{df.height} alphas: {ok.height}/{df.height} ok; no position (turnover 0): {len(flat)} {flat}; "
          f"seconds median {df['seconds'].median():.2f}, max {df['seconds'].max():.2f}; "
          f"total {time.monotonic() - t0:.0f} s")
    for r in df.filter(~pl.col("ok")).iter_rows(named=True):
        print(f"  {r['id']}: {r['error'].splitlines()[0]}")
    print(f"table {client.local_path(key)}" + (" (not uploaded)" if smoke else f" (uploaded to {key})"))
    return 0 if ok.height == df.height and not flat else 1
