"""Grid search of the simulator's ``Conventions`` against the 20 BRAIN calibration alphas (2019-2023).

Inputs (local only, git-ignored): ``configs/brain_calibration/`` with ``summary.csv`` (id, expression, sharpe,
turnover_pct, fitness), ``yearly.csv`` (id, year, sharpe), ``matched.csv`` (id, ``settings.*`` = BRAIN settings) and
``pnl/<id>.csv`` (BRAIN's cumulative dollars; differenced to daily, March 2020 absent).

Per alpha and convention (``evaluate``): simulate under the alpha's BRAIN settings and compare with ``metrics`` and
``yearly``. Errors are ours minus BRAIN; turnover's is relative (ours / BRAIN - 1); ``pnl_corr`` is the Pearson
correlation of daily PnL on the dates both series have; ``yearly_sign_match`` counts years whose Sharpe signs agree.
An alpha referencing a field with no value in [startDate, endDate] (vwap until TAQ is aggregated) is not evaluable:
its numbers are nan, its ``missing`` names the fields, and acceptance ignores it.

Grid (``grid``): pnl_lag × price_adjustment × vwap_source × truncation_mode × universe rebalance ×
pasteurize_inputs = 64 combinations ("smoke": pnl_lag × price_adjustment = 4); every other convention stays at its
default. Universe variants are built in memory with ``build_universes`` from the equity_daily panel and served to
the simulator through ``FeatureStore.with_universes`` (the default monthly rule reproduces the TOP3000 files).
Ranking (``rank``): median ``pnl_corr`` over evaluable alphas with |BRAIN Sharpe| >= 0.5 (a nan correlation counts
as -1); ties keep grid order. Acceptance (``accept``, spec §6.2) on the best combination; ``finish`` writes it to
``configs/sim_conventions.yaml`` (not with ``--dry-run``) and a report to the mirror + S3
``alphalab/reports/calibration/<date>.md`` (``<date>-smoke.md`` for the smoke grid). The report carries BRAIN
numbers and is never committed.

Parallel run: one task = one convention × a share of the alphas, in a ``ProcessPoolExecutor``; the universes are
built first in a short-lived process. Each worker keeps one FeatureStore (year cache plus one view's window caches):
measured on the smoke run (2017-10 → 2024-01 window), ~5.0 GB peak RSS and ~6.2 GB peak commit per worker. The
default worker count (``default_workers``) keeps the pool under 20 GB and under the memory available now;
polars/numba threads per worker = cores // workers.
"""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.build.universe import UniverseRule, build_universes
from alphalab.sim.engine import WARMUP_SESSIONS, simulate
from alphalab.sim.expr import referenced_fields
from alphalab.sim.metrics import metrics, yearly
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore

CALIB_DIR = Path("configs/brain_calibration")
CONVENTIONS_PATH = Path("configs/sim_conventions.yaml")
REPORT_PREFIX = "alphalab/reports/calibration/"
DEFAULT_WORKERS = 2  # without psutil; see default_workers()
WORKER_GB = 6.5  # peak committed memory per worker (smoke run: ~6.2 GB commit, ~5.0 GB RSS)
POOL_BUDGET_GB = 20.0  # the pool's peak stays under this
RESERVE_GB = 1.5  # of the machine's available memory, left for the parent and everything else
THREAD_VARS = ("POLARS_MAX_THREADS", "NUMBA_NUM_THREADS")

# acceptance (spec §6.2)
MIN_ABS_SHARPE = 0.5  # the correlation checks cover alphas with |BRAIN Sharpe| >= this
MIN_CORR_MEDIAN = 0.85
MIN_CORR_EACH = 0.70
MAX_SHARPE_ERR = 0.2
MAX_TURNOVER_REL_ERR = 0.15
MAX_FITNESS_ERR = 0.2
MIN_YEARLY_SIGN = 4  # of the 5 calibration years

FULL_GRID = {
    "pnl_lag": (0, 1),
    "price_adjustment": ("raw", "backadjusted"),
    "vwap_source": ("rth", "all"),
    "truncation_mode": ("clip_rescale_iter", "clip_once"),
    "rebalance": ("monthly", "quarterly"),  # universe_rule.rebalance
    "pasteurize_inputs": (True, False),
}
SMOKE_GRID = {"pnl_lag": (0, 1), "price_adjustment": ("raw", "backadjusted")}
_KNOBS = tuple(FULL_GRID)


@dataclass(frozen=True)
class AlphaFit:
    """Ours vs BRAIN for one alpha under one convention (see module docstring); nan numbers when ``missing``."""

    id: str
    pnl_corr: float
    sharpe_err: float
    turnover_rel_err: float
    fitness_err: float
    yearly_sign_match: int
    missing: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class BrainAlpha:
    id: str
    expression: str
    settings: SimSettings
    sharpe: float
    turnover: float  # fraction
    fitness: float
    yearly_sharpe: dict[int, float]
    pnl: pl.DataFrame  # date, pnl: daily dollars


def grid(size: Literal["full", "smoke"] = "full") -> list[Conventions]:
    knobs = {"full": FULL_GRID, "smoke": SMOKE_GRID}.get(size)
    if knobs is None:
        raise ValueError(f"grid size must be 'full' or 'smoke', got {size!r}")
    base, out = Conventions(), []
    for values in itertools.product(*knobs.values()):
        kw = dict(zip(knobs, values, strict=True))
        rule = replace(base.universe_rule, rebalance=kw.pop("rebalance", base.universe_rule.rebalance))
        out.append(replace(base, universe_rule=rule, **kw))
    return out


def _knobs(c: Conventions) -> dict:
    """The grid knobs of ``c`` in ``_KNOBS`` order."""
    return {k: c.universe_rule.rebalance if k == "rebalance" else getattr(c, k) for k in _KNOBS}


def load_brain(calib_dir: Path = CALIB_DIR) -> dict[str, BrainAlpha]:
    """The calibration alphas by id (sorted): expression, BRAIN settings, overall/yearly stats and daily PnL."""
    calib_dir = Path(calib_dir)
    summary = pl.read_csv(calib_dir / "summary.csv")
    by_year = pl.read_csv(calib_dir / "yearly.csv")
    matched = pl.read_csv(calib_dir / "matched.csv")
    out: dict[str, BrainAlpha] = {}
    for s in summary.sort("id").iter_rows(named=True):
        aid = s["id"]
        m = matched.filter(pl.col("id") == aid)
        if m.height != 1:
            raise ValueError(f"{aid}: {m.height} rows in matched.csv, expected 1")
        brain_settings = {k.removeprefix("settings."): v for k, v in m.row(0, named=True).items()
                          if k.startswith("settings.")}
        cum = pl.read_csv(calib_dir / "pnl" / f"{aid}.csv", try_parse_dates=True)
        cum = cum.select(pl.col("date").cast(pl.Date), pl.col("pnl").cast(pl.Float64)).sort("date")
        daily = cum.select("date", pnl=pl.col("pnl").diff().fill_null(pl.col("pnl")))  # gap step = one day's PnL
        y = by_year.filter(pl.col("id") == aid)
        out[aid] = BrainAlpha(
            id=aid, expression=s["expression"], settings=SimSettings.from_brain(brain_settings),
            sharpe=float(s["sharpe"]), turnover=float(s["turnover_pct"]) / 100, fitness=float(s["fitness"]),
            yearly_sharpe=dict(zip(y["year"].to_list(), y["sharpe"].cast(pl.Float64).to_list(), strict=True)),
            pnl=daily,
        )
    return out


def _sim_window(store: FeatureStore, s: SimSettings) -> tuple[date, date]:
    """The engine's store window for ``s``: warm-up start, and the first session after endDate (else endDate)."""
    start, end = date.fromisoformat(s.startDate), date.fromisoformat(s.endDate)
    cal = store.sessions(date.min, end)
    i0 = int(np.searchsorted(cal, np.datetime64(start, "D")))
    lo = cal[max(0, min(i0, len(cal) - 1) - WARMUP_SESSIONS)].item() if len(cal) else start
    nxt = store.sessions(end + timedelta(days=1), date.max)[:1]
    return lo, nxt[0].item() if len(nxt) else end


def _missing_fields(b: BrainAlpha, conv: Conventions, store: FeatureStore) -> tuple[str, ...]:
    """Referenced fields with no value in [startDate, endDate], read as the engine reads them (cache-friendly)."""
    lo, _ = _sim_window(store, b.settings)
    start, end = date.fromisoformat(b.settings.startDate), date.fromisoformat(b.settings.endDate)
    out = []
    for f in sorted(referenced_fields(b.expression, store.fields())):
        src = "_vwap_all" if f == "vwap" and conv.vwap_source == "all" else f
        body = store.load(src, lo, end, adjust=conv.price_adjustment).filter(pl.col("date") >= start).drop("date")
        if body.width == 0 or not any(body.select(pl.all().is_not_null().any()).row(0)):
            out.append(f)
    return tuple(out)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def _fit(b: BrainAlpha, conv: Conventions, store: FeatureStore) -> AlphaFit:
    missing = _missing_fields(b, conv, store)
    if missing:
        return AlphaFit(b.id, math.nan, math.nan, math.nan, math.nan, 0, missing)
    res = simulate(b.expression, b.settings, store, conv)
    m, y = metrics(res), yearly(res)
    both = res.pnl.join(b.pnl, on="date", how="inner", suffix="_brain")
    signs = sum(int(np.sign(s) == np.sign(b.yearly_sharpe[yr]))
                for yr, s in zip(y["year"], y["sharpe"], strict=True) if yr in b.yearly_sharpe)
    return AlphaFit(
        id=b.id,
        pnl_corr=_pearson(both["pnl"].to_numpy(), both["pnl_brain"].to_numpy()),
        sharpe_err=m.sharpe - b.sharpe,
        turnover_rel_err=m.turnover / b.turnover - 1 if b.turnover else math.nan,
        fitness_err=m.fitness - b.fitness,
        yearly_sign_match=signs,
    )


def evaluate(conv: Conventions, store: FeatureStore, calib_dir: Path = CALIB_DIR,
             ids: Sequence[str] | None = None) -> list[AlphaFit]:
    """Fits of the calibration alphas (all, sorted by id, or ``ids`` in order) under ``conv``."""
    brain = load_brain(calib_dir)
    return [_fit(brain[aid], conv, store) for aid in (sorted(brain) if ids is None else ids)]


def _corrs(fits: Iterable[AlphaFit], brain_sharpes: dict[str, float]) -> list[float]:
    """Correlations of the evaluable alphas with |BRAIN Sharpe| >= MIN_ABS_SHARPE; nan -> -1."""
    return [-1.0 if math.isnan(f.pnl_corr) else f.pnl_corr for f in fits
            if not f.missing and abs(brain_sharpes[f.id]) >= MIN_ABS_SHARPE]


def _not_evaluable(fits: Iterable[AlphaFit]) -> list[str]:
    return [f"{f.id}: not evaluable (missing data: {', '.join(f.missing)})" for f in fits if f.missing]


def _failures(fits: list[AlphaFit], brain_sharpes: dict[str, float]) -> list[str]:
    """Each failed spec §6.2 check on the evaluable fits, by alpha with its numbers."""
    fails: list[str] = []
    corrs = _corrs(fits, brain_sharpes)
    if not corrs:
        fails.append(f"no evaluable alphas with |BRAIN Sharpe| >= {MIN_ABS_SHARPE}")
    elif not (med := float(np.median(corrs))) >= MIN_CORR_MEDIAN:
        fails.append(f"median pnl_corr {med:.3f} < {MIN_CORR_MEDIAN:.2f} over {len(corrs)} alphas with "
                     f"|BRAIN Sharpe| >= {MIN_ABS_SHARPE}")
    for f in fits:
        if f.missing:
            continue
        s = brain_sharpes[f.id]
        if abs(s) >= MIN_ABS_SHARPE and not f.pnl_corr >= MIN_CORR_EACH:
            fails.append(f"{f.id}: pnl_corr {f.pnl_corr:.3f} < {MIN_CORR_EACH:.2f} (BRAIN Sharpe {s:+.2f})")
        if not abs(f.sharpe_err) <= MAX_SHARPE_ERR:
            fails.append(f"{f.id}: sharpe_err {f.sharpe_err:+.3f} (|err| > {MAX_SHARPE_ERR})")
        if not abs(f.turnover_rel_err) <= MAX_TURNOVER_REL_ERR:
            fails.append(f"{f.id}: turnover_rel_err {f.turnover_rel_err:+.1%} (|err| > {MAX_TURNOVER_REL_ERR:.0%})")
        if not abs(f.fitness_err) <= MAX_FITNESS_ERR:
            fails.append(f"{f.id}: fitness_err {f.fitness_err:+.3f} (|err| > {MAX_FITNESS_ERR})")
        if f.yearly_sign_match < MIN_YEARLY_SIGN:
            fails.append(f"{f.id}: yearly Sharpe sign matches {f.yearly_sign_match} < {MIN_YEARLY_SIGN} years")
    return fails


def accept(fits: list[AlphaFit], brain_sharpes: dict[str, float]) -> tuple[bool, list[str]]:
    """Spec §6.2 on the evaluable fits: (passed, messages). Messages list each not-evaluable alpha (no effect on
    the verdict), then each failed check by alpha with its numbers."""
    fails = _failures(fits, brain_sharpes)
    return not fails, _not_evaluable(fits) + fails


def _score(fits: list[AlphaFit], brain_sharpes: dict[str, float]) -> float:
    corrs = _corrs(fits, brain_sharpes)
    return float(np.median(corrs)) if corrs else math.nan


def rank(results: list[tuple[Conventions, list[AlphaFit]]],
         brain_sharpes: dict[str, float]) -> list[tuple[Conventions, list[AlphaFit], float]]:
    """(conventions, fits, score) best first; score = median correlation (module docstring), nan last."""
    scored = [(c, fits, _score(fits, brain_sharpes)) for c, fits in results]
    return sorted(scored, key=lambda r: math.inf if math.isnan(r[2]) else -r[2])


# --- report ---


def _f(x: float, spec: str) -> str:
    return "n/a" if math.isnan(x) else format(x, spec)


def render_report(ranked: list[tuple[Conventions, list[AlphaFit], float]], brain: dict[str, BrainAlpha],
                  best_yaml: str, *, dry_run: bool, conventions_path: Path, meta: dict[str, str]) -> str:
    """Markdown report: verdict, not-evaluable alphas, failures, best conventions, per-alpha fits, grid ranking."""
    best, fits, score = ranked[0]
    sharpes = {k: v.sharpe for k, v in brain.items()}
    fails = _failures(fits, sharpes)
    evaluable, missing = [f for f in fits if not f.missing], [f for f in fits if f.missing]
    gaps = ", ".join(f"{f.id} ({'/'.join(f.missing)})" for f in missing)
    lines = [
        f"# Simulator calibration against BRAIN ({date.today().isoformat()})",
        "",
        f"- verdict: **{'FAIL' if fails else 'PASS'}** on {len(evaluable)} evaluable of {len(fits)} alphas"
        + (f"; not evaluable (missing data): {gaps}" if missing else ""),
        f"- best: {', '.join(f'{k}={v}' for k, v in _knobs(best).items())} (median pnl_corr {_f(score, '.3f')})",
        f"- conventions: {'dry run, ' + str(conventions_path) + ' not written' if dry_run else 'written to ' + str(conventions_path)}",
        *[f"- {k}: {v}" for k, v in meta.items()],
        "",
        "## Not evaluable (missing data)",
        "",
    ]
    if missing:
        lines += ["| id | missing fields |", "|---|---|", *[f"| {f.id} | {', '.join(f.missing)} |" for f in missing],
                  "", "Acceptance is judged on the other alphas; rerun when the data exists.", ""]
    else:
        lines += ["None.", ""]
    lines += [
        "## Acceptance (spec §6.2)",
        "",
        f"- pnl_corr: median >= {MIN_CORR_MEDIAN} and each >= {MIN_CORR_EACH} (|BRAIN Sharpe| >= {MIN_ABS_SHARPE})",
        f"- |Sharpe error| <= {MAX_SHARPE_ERR}; |turnover relative error| <= {MAX_TURNOVER_REL_ERR:.0%}; "
        f"|fitness error| <= {MAX_FITNESS_ERR}; yearly Sharpe sign matches >= {MIN_YEARLY_SIGN} of 5 years",
        "",
        *([f"- {m}" for m in fails] or ["All checks pass."]),
        "",
        "## Best conventions",
        "",
        "```yaml",
        best_yaml.rstrip(),
        "```",
        "",
        "## Per-alpha fit (best conventions)",
        "",
        "| id | BRAIN Sharpe | our Sharpe | pnl_corr | Sharpe err | BRAIN turnover % | our turnover % "
        "| turnover rel err | BRAIN fitness | our fitness | fitness err | yearly sign match |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in fits:
        b = brain[f.id]
        if f.missing:
            lines.append(f"| {f.id} | {b.sharpe:.2f} | not evaluable (missing data: {', '.join(f.missing)}) "
                         "| | | | | | | | | |")
            continue
        lines.append(
            f"| {f.id} | {b.sharpe:.2f} | {b.sharpe + f.sharpe_err:.2f} | {_f(f.pnl_corr, '.3f')} "
            f"| {f.sharpe_err:+.2f} | {100 * b.turnover:.2f} | {100 * b.turnover * (1 + f.turnover_rel_err):.2f} "
            f"| {f.turnover_rel_err:+.1%} | {b.fitness:.2f} | {b.fitness + f.fitness_err:.2f} "
            f"| {f.fitness_err:+.2f} | {f.yearly_sign_match}/{len(b.yearly_sharpe)} |"
        )
    lines += [
        "",
        f"## Grid ranking (median pnl_corr over evaluable alphas with |BRAIN Sharpe| >= {MIN_ABS_SHARPE})",
        "",
        f"| rank | {' | '.join(_KNOBS)} | median corr | min corr | failed checks |",
        "|---|" + "---|" * (len(_KNOBS) + 3),
    ]
    for i, (c, cfits, sc) in enumerate(ranked, 1):
        corrs = _corrs(cfits, sharpes)
        lines.append(f"| {i} | {' | '.join(str(v) for v in _knobs(c).values())} | {_f(sc, '.3f')} "
                     f"| {_f(min(corrs) if corrs else math.nan, '.3f')} | {len(_failures(cfits, sharpes))} |")
    return "\n".join(lines) + "\n"


def finish(results: list[tuple[Conventions, list[AlphaFit]]], brain: dict[str, BrainAlpha], *, dry_run: bool,
           conventions_path: Path, client, report_key: str, meta: dict[str, str]) -> int:
    """Rank, accept the best, write its conventions (unless ``dry_run``) and the report (mirror path, then
    ``put_file`` to ``report_key``). Returns the exit code: 0 when acceptance passes, else 1."""
    sharpes = {k: v.sharpe for k, v in brain.items()}
    ranked = rank(results, sharpes)
    best, fits, _ = ranked[0]
    ok, _ = accept(fits, sharpes)
    with tempfile.TemporaryDirectory() as tmp:
        best.dump(Path(tmp) / "best.yaml")
        best_yaml = (Path(tmp) / "best.yaml").read_text(encoding="utf-8")
    if not dry_run:
        best.dump(conventions_path)
    path = Path(client.local_path(report_key))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(ranked, brain, best_yaml, dry_run=dry_run, conventions_path=conventions_path,
                                  meta=meta), encoding="utf-8")
    client.put_file(path, report_key)
    return 0 if ok else 1


# --- parallel grid run ---


def write_rule_universes(root: Path, convs: list[Conventions], settings: Iterable[SimSettings],
                         out_dir: Path) -> dict[UniverseRule, dict[str, str]]:
    """Build each grid universe rule's universes (the sizes ``settings`` use) in memory with ``build_universes``,
    over the simulation windows of the store at ``root``, and park them as parquet in ``out_dir`` for the workers:
    {rule: {"TOP3000": path}}."""
    store, settings = FeatureStore(Path(root)), list(settings)
    sizes = tuple(sorted({int(s.universe.upper().removeprefix("TOP")) for s in settings}, reverse=True))
    windows = [_sim_window(store, s) for s in settings]
    lo, hi = min(w[0] for w in windows), max(w[1] for w in windows)
    calendar = store.sessions(lo - timedelta(days=400), hi + timedelta(days=40)).tolist()  # ranking look-back
    panel = (
        pl.scan_parquet(str(store.root / "panel" / "equity_daily" / "year=*.parquet"))
        .select("date", "sec_id", "close", "volume", "cap", "security_subtype")
        .filter(pl.col("date").is_between(calendar[0], calendar[-1]))
    )
    files: dict[UniverseRule, dict[str, str]] = {}
    for k, rule in enumerate(dict.fromkeys(c.universe_rule for c in convs)):
        files[rule] = {}
        for n, df in build_universes(panel, calendar, sizes, rule).items():
            path = Path(out_dir) / f"rule{k}_top{n}.parquet"
            df.filter(pl.col("date").is_between(lo, hi)).write_parquet(path)
            files[rule][f"TOP{n}"] = str(path)
    return files


_WORKER: dict = {}


def _init_worker(root: str, files: dict[UniverseRule, dict[str, str]], calib_dir: str) -> None:
    _WORKER.clear()
    _WORKER.update(store=FeatureStore(Path(root)), files=files, calib=Path(calib_dir), view=(None, None))


def _peak_memory_mb() -> tuple[float | None, float | None]:
    """This process's (peak RSS, peak committed private memory) in MiB, None where the platform does not say."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, None  # Linux: KiB
    except ImportError:
        pass
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return mi.peak_wset / 2**20, mi.peak_pagefile / 2**20  # Windows
    except (ImportError, AttributeError):
        return None, None


def _evaluate_task(i: int, conv: Conventions, ids: list[str]):
    """Worker: fits of ``ids`` under grid entry ``i``, on the store view serving ``conv``'s universe rule."""
    t0 = time.monotonic()
    rule, view = _WORKER["view"]
    if rule != conv.universe_rule:  # one view at a time: its window caches go with it
        rule = conv.universe_rule
        view = _WORKER["store"].with_universes({n: pl.read_parquet(p) for n, p in _WORKER["files"][rule].items()})
        _WORKER["view"] = (rule, view)
    fits = evaluate(conv, view, _WORKER["calib"], ids)
    return i, list(ids), fits, _peak_memory_mb(), time.monotonic() - t0, os.getpid()


def default_workers() -> int:
    """Workers whose peaks fit both POOL_BUDGET_GB and the memory available now (psutil), at least 1."""
    try:
        import psutil
    except ImportError:
        return DEFAULT_WORKERS
    budget = min(POOL_BUDGET_GB, psutil.virtual_memory().available / 2**30 - RESERVE_GB)
    return max(1, min(os.cpu_count() or 1, int(budget // WORKER_GB)))


def run_grid(convs: list[Conventions], ids: list[str], root: Path, files: dict[UniverseRule, dict[str, str]],
             calib_dir: Path, workers: int) -> tuple[list[tuple[Conventions, list[AlphaFit]]], dict[int, tuple]]:
    """Evaluate every convention on every alpha in a process pool: (results in grid order,
    {worker pid: (peak RSS, peak commit) MiB})."""
    chunks = max(1, min(len(ids), math.ceil(2 * workers / len(convs))))  # keep every worker busy on small grids
    parts = [ids[j::chunks] for j in range(chunks)]
    rules = list(files)
    # lag 0 (~2.5x the cost) first; then by universe rule so a worker's consecutive tasks share its view
    tasks = sorted(((i, c, p) for i, c in enumerate(convs) for p in parts),
                   key=lambda t: (t[1].pnl_lag != 0, rules.index(t[1].universe_rule)))
    by_conv: dict[int, dict[str, AlphaFit]] = {i: {} for i in range(len(convs))}
    peaks: dict[int, tuple] = {}
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: str(max(1, (os.cpu_count() or 1) // workers)) for k in THREAD_VARS})  # read by workers
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(str(root), files, str(calib_dir))) as ex:
            futures = [ex.submit(_evaluate_task, i, c, p) for i, c, p in tasks]
            for n, fut in enumerate(as_completed(futures), 1):
                i, part, fits, peak, secs, pid = fut.result()
                by_conv[i].update({f.id: f for f in fits})
                peaks[pid] = tuple(max(a or 0.0, b or 0.0) for a, b in zip(peaks.get(pid, (0.0, 0.0)), peak))
                knobs = ", ".join(f"{k}={v}" for k, v in _knobs(convs[i]).items())
                print(f"[{n}/{len(futures)}] #{i} {knobs}: {len(part)} alphas in {secs:.0f} s", flush=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return [(c, [by_conv[i][a] for a in ids]) for i, c in enumerate(convs)], peaks


def run(grid_size: Literal["full", "smoke"] = "full", dry_run: bool = False, workers: int | None = None,
        calib_dir: Path = CALIB_DIR, conventions_path: Path = CONVENTIONS_PATH) -> int:
    """``alab sim calibrate``: grid search, acceptance, outputs. Exit code 0 when acceptance passes, else 1."""
    from alphalab.build.master import _git_commit
    from alphalab.lake.client import LakeClient

    t0 = time.monotonic()
    workers = workers or default_workers()
    calib_dir = Path(calib_dir)
    if not (calib_dir / "summary.csv").exists():
        raise FileNotFoundError(f"{calib_dir}/summary.csv not found (local BRAIN calibration data)")
    brain = load_brain(calib_dir)
    convs = grid(grid_size)
    client = LakeClient.from_env()
    root = client.local_path("alphalab")
    print(f"calibrating {len(convs)} conventions x {len(brain)} alphas on {workers} workers", flush=True)
    with tempfile.TemporaryDirectory(prefix="alab-calibrate-") as tmp:
        with ProcessPoolExecutor(max_workers=1) as ex:  # short-lived: the panel scan's memory leaves with it
            files = ex.submit(write_rule_universes, root, convs, [a.settings for a in brain.values()],
                              Path(tmp)).result()
        results, peaks = run_grid(convs, list(brain), root, files, calib_dir, workers)
    elapsed = time.monotonic() - t0
    parent = [v or 0.0 for v in _peak_memory_mb()]
    meta = {
        "grid": f"{grid_size} ({len(convs)} combinations)",
        "runtime": f"{elapsed:.0f} s ({elapsed / 60:.1f} min)",
        "workers": f"{workers} ({max(1, (os.cpu_count() or 1) // workers)} polars/numba threads each)",
        "peak RSS / commit per worker (MiB)": ", ".join(f"{a:.0f}/{b:.0f}" for a, b in sorted(peaks.values())),
        "peak RSS / commit bound (sum of worker peaks + parent, MiB)":
            "/".join(f"{sum(v[k] for v in peaks.values()) + parent[k]:.0f}" for k in (0, 1)),
        "git commit": _git_commit(),
    }
    suffix = "" if grid_size == "full" else f"-{grid_size}"
    key = f"{REPORT_PREFIX}{date.today().isoformat()}{suffix}.md"
    code = finish(results, brain, dry_run=dry_run, conventions_path=Path(conventions_path), client=client,
                  report_key=key, meta=meta)
    print(f"{'PASS' if code == 0 else 'FAIL'}; report {client.local_path(key)} (uploaded to {key}); "
          f"{'dry run: conventions not written' if dry_run else f'conventions written to {conventions_path}'}; "
          f"{elapsed:.0f} s")
    return code
