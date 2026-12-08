"""Pool scoring, local evaluation and the daily copy-paste export for the WorldQuant BRAIN UI.

``evaluate_and_add`` runs the BRAIN-style local evaluation (IS 2014-01-01..2023-12-31 with TOP1000/TOP500
sub-universes, OS 2024-01-01..latest session), the consultant checks with correlation against the pool, then stores
the candidate and runs admission. ``today`` ranks pooled entries; OS is never part of the score. Every pool metric
is in-window (``metrics(..., extended=False)``): unlike BRAIN's IS totals, the IS numbers do not include the first
OS session. ``format_entry`` writes a number that is not finite as ``n/a``, and an OS without sessions (an entry whose
held-out run did not run, ``alphalab.search.holdout``) as ``no held-out run``.
"""
from __future__ import annotations

import math
from dataclasses import replace
from datetime import date

from alphalab.brain.checks import CheckReport, CorrResult, load_config, run_checks
from alphalab.brain.pool.admission import DEFAULT_AGAINST, admit, correlation_check, pool_pnls
from alphalab.brain.pool.registry import Pool, PoolEntry
from alphalab.sim.engine import simulate
from alphalab.sim.expr import referenced_fields
from alphalab.sim.metrics import Metrics, metrics, pct
from alphalab.sim.settings import SimSettings

IS_START, IS_END, OS_START = "2014-01-01", "2023-12-31", "2024-01-01"
SUB_UNIVERSES = ("TOP1000", "TOP500")
SEPARATOR = "-" * 60


def score_of(sharpe: float, fitness: float, trial_count: int, max_corr_submitted: float | None) -> float:
    """The pool score of IS ``sharpe`` and ``fitness``, penalized by the trials made and by the max correlation to
    submitted alphas (None: nothing to compare with, no penalty)."""
    return ((sharpe - 1.58) / 1.58 + (fitness - 1.0) - 0.05 * math.log(1 + trial_count)
            - max(0.0, (max_corr_submitted or 0.0) - 0.3))


def score(e: PoolEntry, max_corr_submitted: float | None) -> float:
    return score_of(e.is_metrics.sharpe, e.is_metrics.fitness, e.trial_count, max_corr_submitted)


def max_corr_to_submitted(pool: Pool, e: PoolEntry) -> float | None:
    """Max IS-PnL correlation of ``e`` with the submitted alphas (None when there are none to compare with)."""
    return correlation_check(pool.pnl(e.pool_id, "IS"), e.is_metrics.sharpe,
                             pool_pnls(pool, {"submitted"}, e.pool_id)).max_corr


def today(pool: Pool, n: int = 5) -> list[PoolEntry]:
    """Top ``n`` ``pooled`` entries by score (ties by pool_id)."""
    ranked = [(score(e, max_corr_to_submitted(pool, e)), e) for e in pool.members({"pooled"})]
    ranked.sort(key=lambda t: (-t[0], t[1].pool_id))
    return [e for _, e in ranked[:n]]


def fmt(x: float | None, spec: str = ".2f") -> str:
    """``x`` formatted with ``spec``; ``n/a`` when it is None or not finite."""
    return format(x, spec) if x is not None and math.isfinite(x) else "n/a"


def fmt_pct(x: float | None) -> str:
    """A fraction as a percentage with one decimal; ``n/a`` when it is None or not finite."""
    return "n/a" if x is None or not math.isfinite(pct(x)) else f"{pct(x):.1f}%"


def os_line(o: Metrics) -> str:
    """The OS line of ``format_entry``: Sharpe, turnover and returns, or ``no held-out run`` without sessions."""
    if o.days <= 0:
        return "Local OS 2024–: no held-out run"
    return f"Local OS 2024–: Sharpe {fmt(o.sharpe)} | Turnover {fmt_pct(o.turnover)} | Returns {fmt_pct(o.returns)}"


def format_entry(e: PoolEntry, max_corr_submitted: float | None = None) -> str:
    i = e.is_metrics
    corr = f"{fmt(e.max_corr)} ({e.max_corr_id})" if e.max_corr is not None else "n/a"
    return "\n".join([
        f"{e.pool_id}  score {fmt(score(e, max_corr_submitted))}",
        "Expression:",
        e.expression,
        "Settings:",
        e.settings.ui_block(),
        f"Why: {e.rationale}",
        f"Local IS 2014–2023: Sharpe {fmt(i.sharpe)} | Fitness {fmt(i.fitness)} | Turnover {fmt_pct(i.turnover)} | "
        f"Returns {fmt_pct(i.returns)} | Drawdown {fmt_pct(i.drawdown)} | Max corr {corr}",
        os_line(e.os_metrics),
    ])


def evaluate_and_add(
    expr: str, settings: SimSettings, rationale: str, store, conv, pool: Pool,
    card_id: str | None = None, trial_count: int = 1, against: set[str] = DEFAULT_AGAINST,
) -> tuple[str, CheckReport, CorrResult]:
    is_s = replace(settings, startDate=IS_START, endDate=IS_END)
    last: date = store.sessions(date.min, date.max)[-1].item()
    os_s = replace(settings, startDate=OS_START, endDate=last.isoformat())

    is_res = simulate(expr, is_s, store, conv)
    is_m = metrics(is_res, extended=False)  # selection never sees an OS day
    sub = {u: metrics(simulate(expr, is_s, store, conv, universe_override=u), extended=False)
           for u in SUB_UNIVERSES}
    os_res = simulate(expr, os_s, store, conv)
    os_m = metrics(os_res, extended=False)

    corr = correlation_check(is_res.pnl, is_m.sharpe, pool_pnls(pool, against))
    report = run_checks(is_res, is_m, sub, corr, load_config())

    fields = sorted(referenced_fields(expr, store.fields()))
    pid = pool.add_candidate(expr, is_s, rationale, fields, card_id, is_res.pnl, os_res.pnl, is_m, os_m,
                             report, trial_count)  # stored settings = the IS settings simulated
    if pool.get(pid).status == "candidate":  # an existing duplicate keeps its earlier outcome
        corr = admit(pool, pid, against=set(against))
    return pid, report, corr
