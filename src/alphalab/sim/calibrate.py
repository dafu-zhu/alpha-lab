"""Grid search of the simulator's ``Conventions`` against the 20 BRAIN calibration alphas (2019-2023).

Inputs (local only, git-ignored): ``configs/brain_calibration/`` with ``summary.csv`` (id, expression, sharpe,
turnover_pct, fitness), ``yearly.csv`` (id, year, sharpe), ``matched.csv`` (id, ``settings.*`` = BRAIN settings) and
``pnl/<id>.csv`` (BRAIN's cumulative dollars; differenced to daily, March 2020 absent).

Per alpha and convention (``evaluate``): simulate under the alpha's BRAIN settings and compare with ``metrics`` and
``yearly``. Errors are ours minus BRAIN; turnover's is relative (ours / BRAIN - 1); ``pnl_corr`` is the Pearson
correlation of daily PnL on the dates both series have; ``yearly_sign_match`` counts years whose Sharpe signs agree.
An alpha referencing a field with no value in [startDate, endDate] (vwap until TAQ is aggregated) is not evaluable:
its numbers are nan, its ``missing`` names the fields, and acceptance ignores it.

Grid (``grid``), after BRAIN batch 2: ``GRID_BASE`` fixes what the probes settled (pnl_lag 1, truncation
``clip_once_pre_neutralize``, execution ``vwap``, pasteurize_inputs on); the knobs are vwap_source × price_adjustment
× universe rule (``UNIVERSE_RULES``) = 12 combinations ("smoke": price_adjustment = 2); every other convention stays
at its ``GRID_BASE`` value. Universe variants are built in memory with ``build_universes`` from the equity_daily panel and served to
the simulator through ``FeatureStore.with_universes`` (the default monthly rule reproduces the TOP3000 files).
Ranking (``rank``): median ``pnl_corr`` over evaluable alphas with |BRAIN Sharpe| >= 0.5 (a nan correlation counts
as -1); ties keep grid order. Acceptance (``accept``, spec §6.2) on the best combination; ``finish`` writes it to
``configs/sim_conventions.yaml`` (not with ``--dry-run``) and a report to the mirror + S3
``alphalab/reports/calibration/<date>.md`` (``<date>-smoke.md`` for the smoke grid). The report carries BRAIN
numbers and is never committed.

Parallel run: one task = one convention × a share of the alphas, in a ``spawn`` process pool; the universes are
built first in a short-lived process. Each worker keeps one FeatureStore (year cache plus one view's window caches):
measured on the smoke run (2017-10 → 2024-01 window), ~5.0 GB peak RSS and ~6.2 GB peak commit per worker. The
default worker count (``default_workers``) keeps the pool under 20 GB and under the memory available now;
polars/numba threads per worker = cores // workers. Every finished (conventions, alpha) pair is appended to a local
run file (``<date>-<grid>.jsonl`` next to the reports; ``--resume`` continues the latest one); a failed task is
retried once in a fresh worker, a second failure stops the run.

BRAIN's PnL omits 2020-03 (dropped, not accumulated): ``load_brain`` raises if a step after missing sessions exceeds
5 x the alpha's daily std.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import multiprocessing
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.build.universe import UniverseRule, build_universes, rule_meta
from alphalab.lake.client import check_mirror_destinations, clear_etag
from alphalab.sim.engine import WARMUP_SESSIONS, simulate
from alphalab.sim.expr import referenced_fields, variable_names
from alphalab.sim.metrics import metrics, yearly
from alphalab.sim.settings import CONFIG_DIR, CONVENTIONS_PATH, Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from alphalab.utils.private import private_temp_base, refuse_inside_git

log = logging.getLogger(__name__)

CALIB_DIR = CONFIG_DIR / "brain_calibration"
REPORT_PREFIX = "alphalab/reports/calibration/"
WORKER_GB = 6.5  # peak committed memory per worker (smoke run: ~6.2 GB commit, ~5.0 GB RSS)
POOL_BUDGET_GB = 20.0  # the pool's peak stays under this
RESERVE_GB = 1.5  # of the machine's available memory, left for the parent and everything else
THREAD_VARS = ("POLARS_MAX_THREADS", "NUMBA_NUM_THREADS")
GAP_STEP_SIGMAS = 5.0  # a BRAIN daily step after missing sessions larger than this x the daily std is an error

# acceptance (spec §6.2)
MIN_ABS_SHARPE = 0.5  # the correlation checks cover alphas with |BRAIN Sharpe| >= this
MIN_CORR_MEDIAN = 0.85
MIN_CORR_EACH = 0.70
MAX_SHARPE_ERR = 0.2
MAX_TURNOVER_REL_ERR = 0.15
MAX_FITNESS_ERR = 0.2
MIN_YEARLY_SIGN = 4  # of the 5 calibration years

# Batch 2 settled these (B10/B04/B05 truncation fingerprints; the vwap-execution fit on high-turnover alphas)
GRID_BASE = Conventions(pnl_lag=1, truncation_mode="clip_once_pre_neutralize", execution="vwap",
                        pasteurize_inputs=True)
# name -> rule. BRAIN re-ranks daily, holds ~4-5% more than N, and its probe counts sit between a liquidity and a
# size ranking (batch-2 probes); of the in-memory candidates scored on the full fit, these two cap_adv rules led
UNIVERSE_RULES = {
    "adv20_monthly": UniverseRule(),
    "capadv20_daily_b10": UniverseRule(metric="cap_adv", rebalance="daily", buffer=0.1),
    "capadv60_daily_b05": UniverseRule(metric="cap_adv", lookback=60, rebalance="daily", buffer=0.05),
}
FULL_GRID = {
    "vwap_source": ("rth", "all"),
    "price_adjustment": ("raw", "backadjusted"),
    "universe": tuple(UNIVERSE_RULES),  # -> universe_rule
}
SMOKE_GRID = {"price_adjustment": ("raw", "backadjusted")}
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
    out = []
    for values in itertools.product(*knobs.values()):
        kw = dict(zip(knobs, values, strict=True))
        rule = UNIVERSE_RULES[kw.pop("universe")] if "universe" in kw else GRID_BASE.universe_rule
        out.append(replace(GRID_BASE, universe_rule=rule, **kw))
    return out


def _universe_name(rule: UniverseRule) -> str:
    return next((k for k, v in UNIVERSE_RULES.items() if v == rule), str(rule_meta(rule)))


def _knobs(c: Conventions) -> dict:
    """The grid knobs of ``c`` in ``_KNOBS`` order."""
    return {k: _universe_name(c.universe_rule) if k == "universe" else getattr(c, k) for k in _KNOBS}


def _check_gap_steps(aid: str, daily: pl.DataFrame, sessions: np.ndarray) -> None:
    """Raise unless every daily step that follows missing calendar sessions is at most GAP_STEP_SIGMAS x the daily
    std of the other rows. BRAIN drops omitted days (2020-03) instead of accumulating them, so the step across the
    gap is one day's PnL (measured on the 20 calibration alphas: |step / std| <= 3.2 on 2020-04-01); this guards
    that assumption."""
    days = daily["date"].to_numpy().astype("datetime64[D]")
    pnl = daily["pnl"].to_numpy()
    skipped = np.zeros(len(days), dtype=np.int64)  # calendar sessions strictly between a row and the previous row
    skipped[1:] = np.searchsorted(sessions, days[1:], "left") - np.searchsorted(sessions, days[:-1], "right")
    after = skipped > 0
    if not after.any() or (~after).sum() < 2:
        return
    sd = float(np.std(pnl[~after], ddof=1))
    for k in np.flatnonzero(after):
        if abs(pnl[k]) > GAP_STEP_SIGMAS * sd:
            raise ValueError(
                f"{aid}: BRAIN daily PnL {pnl[k]:.0f} on {days[k]} after {skipped[k]} missing sessions is "
                f"{abs(pnl[k]) / sd:.1f} x the daily std ({sd:.0f}) > {GAP_STEP_SIGMAS:g}: the cumulative series "
                "seems to carry the omitted days' PnL; check configs/brain_calibration/pnl before calibrating"
            )


def _daily(aid: str, cum: pl.DataFrame, sessions: Sequence[date] | np.ndarray | None) -> pl.DataFrame:
    """BRAIN's cumulative PnL recordset -> daily dollars, after the post-gap check."""
    cum = cum.select(pl.col("date").cast(pl.Date), pl.col("pnl").cast(pl.Float64)).sort("date")
    daily = cum.select("date", pnl=pl.col("pnl").diff().fill_null(pl.col("pnl")))  # gap step = one day's PnL
    if daily.is_empty():  # an empty BRAIN result (no positions): nothing to check
        return daily
    if sessions is None:
        span = np.arange(np.datetime64(daily["date"].min(), "D"), np.datetime64(daily["date"].max(), "D") + 1)
        cal = span[np.is_busday(span)]
    else:
        cal = np.sort(np.asarray(sessions, dtype="datetime64[D]"))
    _check_gap_steps(aid, daily, cal)
    return daily


# the manifest batches that count for acceptance (batch 1 = summary.csv always does); later batches (3-5: universe,
# history, field and group probes) are diagnostics, many of them near-empty indicator probes
ACCEPTANCE_BATCHES = ("batch2",)


def load_brain(calib_dir: Path = CALIB_DIR, sessions: Sequence[date] | np.ndarray | None = None,
               batches: Sequence[str] | None = None, strict: bool = True,
               dropped: list[str] | None = None) -> dict[str, BrainAlpha]:
    """The calibration alphas by id (sorted): expression, BRAIN settings, overall/yearly stats and daily PnL.

    Batch 1 is ``summary.csv`` + ``yearly.csv`` + ``matched.csv`` + ``pnl/``. Every later batch is a manifest
    ``<name>.csv`` (id, expression, ...) next to a directory ``<name>/`` written by ``scripts/brain_pnl.py
    --manifest``: ``matched.csv`` (``is.*`` stats, ``settings.*``), ``pnl/<id>.csv`` (cumulative) and
    ``yearly-stats/<id>.csv``; only the manifest rows found in ``matched.csv`` are loaded.

    ``sessions``: the trading calendar for the post-gap check (``_check_gap_steps``); default weekdays, so rows
    after a holiday are checked too. ``batches``: the manifest batch names to load (``None`` = every one found);
    calibration runs pass ``ACCEPTANCE_BATCHES``. ``strict=False``: an alpha whose series fails the gap check is
    logged (one warning) and left out instead of raising; its id is appended to ``dropped`` when given. Sparse
    probe alphas have naturally spiky PnL; calibration and acceptance keep ``strict=True``.
    """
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
        try:
            daily = _daily(aid, pl.read_csv(calib_dir / "pnl" / f"{aid}.csv", try_parse_dates=True), sessions)
        except ValueError as e:
            if strict:
                raise
            log.warning("dropping %s: %s", aid, e)
            if dropped is not None:
                dropped.append(aid)
            continue
        y = by_year.filter(pl.col("id") == aid)
        out[aid] = BrainAlpha(
            id=aid, expression=s["expression"], settings=SimSettings.from_brain(brain_settings),
            sharpe=float(s["sharpe"]), turnover=float(s["turnover_pct"]) / 100, fitness=float(s["fitness"]),
            yearly_sharpe=dict(zip(y["year"].to_list(), y["sharpe"].cast(pl.Float64).to_list(), strict=True)),
            pnl=daily,
        )
    for d in sorted(x for x in calib_dir.iterdir() if x.is_dir() and (x / "matched.csv").exists()):
        manifest = calib_dir / f"{d.name}.csv"
        if not manifest.exists() or (batches is not None and d.name not in batches):
            continue
        exprs = dict(pl.read_csv(manifest, infer_schema_length=0).select("id", "expression").iter_rows())
        for r in pl.read_csv(d / "matched.csv", infer_schema_length=0).sort("id").iter_rows(named=True):
            aid = r["id"]
            if aid not in exprs or aid in out:
                continue
            settings = SimSettings.from_brain(_typed_settings(
                {k.removeprefix("settings."): v for k, v in r.items() if k.startswith("settings.") and v is not None}))
            y = pl.read_csv(d / "yearly-stats" / f"{aid}.csv")
            try:
                daily = _daily(aid, pl.read_csv(d / "pnl" / f"{aid}.csv", try_parse_dates=True), sessions)
            except ValueError as e:
                if strict:
                    raise
                log.warning("dropping %s: %s", aid, e)
                if dropped is not None:
                    dropped.append(aid)
                continue
            out[aid] = BrainAlpha(
                id=aid, expression=exprs[aid], settings=settings, sharpe=float(r["is.sharpe"]),
                turnover=float(r["is.turnover"]), fitness=float(r["is.fitness"]),
                yearly_sharpe=dict(zip(y["year"].to_list(), y["sharpe"].cast(pl.Float64).to_list(), strict=True)),
                pnl=daily,
            )
    return dict(sorted(out.items()))


def _typed_settings(d: dict) -> dict:
    """String-typed settings (a csv read with infer_schema_length=0) back to SimSettings' field types."""
    out = dict(d)
    for k in ("delay", "decay"):
        if k in out:
            out[k] = int(float(out[k]))
    if "truncation" in out:
        out["truncation"] = float(out["truncation"])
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
    """Referenced fields the store lacks (e.g. fundamentals before M3), then fields with no value in
    [startDate, endDate], read as the engine reads them (cache-friendly). A VECTOR field is read with
    ``load_vector`` and has no value when every list is null."""
    lo, _ = _sim_window(store, b.settings)
    start, end = date.fromisoformat(b.settings.startDate), date.fromisoformat(b.settings.endDate)
    out = sorted(variable_names(b.expression) - store.fields())
    for f in sorted(referenced_fields(b.expression, store.fields())):
        if store.kind(f, lo, end) == "VECTOR":
            body = store.load_vector(f, lo, end).filter(pl.col("date") >= start).drop("date")
        else:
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
    brain = load_brain(calib_dir, store.sessions(date.min, date.max), ACCEPTANCE_BATCHES)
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
    path = Path(client.local_path(report_key))
    check_mirror_destinations(path)
    sharpes = {k: v.sharpe for k, v in brain.items()}
    ranked = rank(results, sharpes)
    best, fits, _ = ranked[0]
    ok, _ = accept(fits, sharpes)
    best_yaml = best.to_yaml()
    if not dry_run:
        best.dump(conventions_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clear_etag(path)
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
    refuse_inside_git([out_dir], "the calibration universe copy")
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
            refuse_inside_git([path], "the calibration universe copy")
            df.filter(pl.col("date").is_between(lo, hi)).write_parquet(path)
            files[rule][f"TOP{n}"] = str(path)
    return files


_WORKER: dict = {}


def _spawn_pool(**kw) -> ProcessPoolExecutor:
    """A process pool whose workers start with ``spawn`` on every platform: Linux's default ``fork`` of a parent
    that already runs polars' thread pool can deadlock the child."""
    return ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), **kw)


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
    except ImportError:  # a declared dependency; without it, play safe
        return 1
    budget = min(POOL_BUDGET_GB, psutil.virtual_memory().available / 2**30 - RESERVE_GB)
    return max(1, min(os.cpu_count() or 1, int(budget // WORKER_GB)))


def conv_key(c: Conventions) -> str:
    """Stable id of a Conventions value (sha1 of its sorted JSON; equal values give equal keys in any process)."""
    d = asdict(c)
    d["universe_rule"]["eligible_subtypes"] = sorted(c.universe_rule.eligible_subtypes)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def open_run_file(run_dir: Path, grid_size: str, resume: bool) -> Path:
    """The checkpoint file of a run: with ``resume``, the latest ``<date>-<grid>.jsonl`` in ``run_dir`` (a partial
    last line from a crash is dropped); otherwise, or when there is none, today's, emptied. A non-empty file of
    today's is first kept as ``<date>-<grid>.<HHMMSS>.jsonl`` (never picked by ``resume``), not truncated."""
    run_dir = Path(run_dir)
    found = sorted(run_dir.glob(f"????-??-??-{grid_size}.jsonl")) if resume else []
    path = found[-1] if found else run_dir / f"{date.today().isoformat()}-{grid_size}.jsonl"
    refuse_inside_git([run_dir, path], "the calibration checkpoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    if not found:
        if path.exists() and path.stat().st_size > 0:
            stamp = datetime.now().strftime("%H%M%S")
            keep = path.with_name(f"{path.stem}.{stamp}.jsonl")
            n = 1
            while keep.exists():
                keep, n = path.with_name(f"{path.stem}.{stamp}_{n}.jsonl"), n + 1
            refuse_inside_git([keep], "the calibration checkpoint backup")
            path.rename(keep)
            print(f"{path.name} kept as {keep.name} (not resumed)", flush=True)
        path.write_text("", encoding="utf-8")
        return path
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        print(f"{path}: dropping a partial last line (interrupted write)", flush=True)
        path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8")
    return path


def load_checkpoint(path: Path) -> dict[tuple[str, str], AlphaFit]:
    """{(conv_key, alpha id): fit} from a run file (one JSON line per finished pair)."""
    out: dict[tuple[str, str], AlphaFit] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            fit = rec["fit"]
            out[(rec["key"], rec["id"])] = AlphaFit(**{**fit, "missing": tuple(fit["missing"])})
    return out


def _checkpoint(path: Path | None, conv: Conventions, fits: list[AlphaFit]) -> None:
    if path is None:
        return
    refuse_inside_git([path], "the calibration checkpoint")
    with open(path, "a", encoding="utf-8") as f:
        for fit in fits:
            f.write(json.dumps({"key": conv_key(conv), "id": fit.id, "conventions": _knobs(conv),
                                "fit": asdict(fit)}) + "\n")


def run_grid(convs: list[Conventions], ids: list[str], root: Path, files: dict[UniverseRule, dict[str, str]],
             calib_dir: Path, workers: int, *, done: dict[tuple[str, str], AlphaFit] | None = None,
             checkpoint: Path | None = None, task: Callable = _evaluate_task,
             executor: Callable = _spawn_pool,
             ) -> tuple[list[tuple[Conventions, list[AlphaFit]]], dict[int, tuple]]:
    """Evaluate every convention on every alpha in a process pool: (results in grid order,
    {worker pid: (peak RSS, peak commit) MiB}).

    Pairs in ``done`` (a loaded run file) are not recomputed; each finished pair is appended to ``checkpoint``. A
    failed task is retried once, in a fresh pool after the round; a second failure stops the run (RuntimeError,
    after the running tasks finish and are checkpointed; pending ones are cancelled).
    """
    done = done or {}
    keys = [conv_key(c) for c in convs]
    by_conv = {i: {a: done[(keys[i], a)] for a in ids if (keys[i], a) in done} for i in range(len(convs))}
    chunks = max(1, min(len(ids), math.ceil(2 * workers / len(convs))))  # keep every worker busy on small grids
    tasks = []
    for i, c in enumerate(convs):
        todo = [a for a in ids if a not in by_conv[i]]
        tasks += [(i, c, todo[j::chunks]) for j in range(chunks) if todo[j::chunks]]
    order = {r: k for k, r in enumerate(files)}
    # lag 0 (~2.5x the cost) first; then by universe rule so a worker's consecutive tasks share its view
    tasks.sort(key=lambda t: (t[1].pnl_lag != 0, order.get(t[1].universe_rule, 0)))
    peaks: dict[int, tuple] = {}
    failures: dict[int, int] = {}
    fatal: tuple[str, BaseException] | None = None
    pending, n_done = list(range(len(tasks))), 0
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: str(max(1, (os.cpu_count() or 1) // workers)) for k in THREAD_VARS})  # read by workers
    try:
        while pending and fatal is None:
            retry = []
            with executor(max_workers=min(workers, len(pending)), initializer=_init_worker,
                          initargs=(str(root), files, str(calib_dir))) as ex:
                futures = {ex.submit(task, *tasks[t]): t for t in pending}
                for fut in as_completed(futures):
                    if fut.cancelled():
                        continue
                    t = futures[fut]
                    i, conv, part = tasks[t]
                    what = f"#{i} {', '.join(f'{k}={v}' for k, v in _knobs(conv).items())} [{', '.join(part)}]"
                    try:
                        _, _, fits, peak, secs, pid = fut.result()
                    except Exception as e:  # noqa: BLE001 - any task failure (incl. a broken pool) gets one retry
                        failures[t] = failures.get(t, 0) + 1
                        if failures[t] > 1:
                            fatal = (what, e)
                            for f in futures:
                                f.cancel()
                        else:
                            print(f"{what} failed ({e!r}); retrying once in a fresh worker", flush=True)
                            retry.append(t)
                        continue
                    by_conv[i].update({f.id: f for f in fits})
                    _checkpoint(checkpoint, conv, fits)
                    peaks[pid] = tuple(max(a or 0.0, b or 0.0) for a, b in zip(peaks.get(pid, (0.0, 0.0)), peak))
                    n_done += 1
                    print(f"[{n_done}/{len(tasks)}] {what}: {len(part)} alphas in {secs:.0f} s", flush=True)
            pending = retry
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if fatal is not None:
        raise RuntimeError(f"task {fatal[0]} failed twice; finished pairs are in {checkpoint} "
                           "(rerun with --resume)") from fatal[1]
    return [(c, [by_conv[i][a] for a in ids]) for i, c in enumerate(convs)], peaks


def calibration_dir() -> Path:
    configured = os.getenv("ALPHALAB_CALIB_DIR")
    return Path(configured).expanduser() if configured else CALIB_DIR


def run(grid_size: Literal["full", "smoke"] = "full", dry_run: bool = False, workers: int | None = None,
        calib_dir: Path | None = None, conventions_path: Path = CONVENTIONS_PATH, resume: bool = False) -> int:
    """``alab sim calibrate``: grid search, acceptance, outputs. Exit code 0 when acceptance passes, else 1.

    Finished (conventions, alpha) pairs go to the run file ``alphalab/reports/calibration/<date>-<grid>.jsonl``
    (local only); ``resume`` continues the latest one instead of starting a new one.
    """
    from alphalab.build.master import _git_commit
    from alphalab.lake.client import LakeClient

    t0 = time.monotonic()
    workers = workers or default_workers()
    calib_dir = calibration_dir() if calib_dir is None else Path(calib_dir)
    if not (calib_dir / "summary.csv").exists():
        raise FileNotFoundError(f"{calib_dir}/summary.csv not found (local BRAIN calibration data)")
    base = private_temp_base("the calibration universe copies")
    client = LakeClient.from_env()
    root = client.local_path("alphalab")
    brain = load_brain(calib_dir, FeatureStore(root).sessions(date.min, date.max), ACCEPTANCE_BATCHES)
    convs = grid(grid_size)
    run_file = open_run_file(client.local_path(REPORT_PREFIX.rstrip("/")), grid_size, resume)
    done = load_checkpoint(run_file)
    print(f"calibrating {len(convs)} conventions x {len(brain)} alphas on {workers} workers; run file {run_file}"
          f" ({len(done)} finished pairs reused)", flush=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="alab-calibrate-") as tmp:
        with _spawn_pool(max_workers=1) as ex:  # short-lived: the panel scan's memory leaves with it
            files = ex.submit(write_rule_universes, root, convs, [a.settings for a in brain.values()],
                              Path(tmp)).result()
        results, peaks = run_grid(convs, list(brain), root, files, calib_dir, workers, done=done,
                                  checkpoint=run_file)
    elapsed = time.monotonic() - t0
    parent = [v or 0.0 for v in _peak_memory_mb()]
    meta = {
        "grid": f"{grid_size} ({len(convs)} combinations)",
        "runtime": f"{elapsed:.0f} s ({elapsed / 60:.1f} min)",
        "workers": f"{workers} ({max(1, (os.cpu_count() or 1) // workers)} polars/numba threads each)",
        "resumed pairs": f"{len(done)} from {run_file.name}" if done else "none",
        "peak RSS / commit per worker (MiB)":
            ", ".join(f"{a:.0f}/{b:.0f}" for a, b in sorted(peaks.values())) or "n/a",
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
