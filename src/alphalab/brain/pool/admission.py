"""Pool admission: WorldQuant BRAIN's self-correlation rule applied to the local factor pool.

A candidate enters the pool when its stored consultant checks (other than the correlation line) passed and its daily
PnL is not too correlated with the pool: per other member, corr < ``threshold`` or the new Sharpe >= (1 + improvement)
x the other's. PnL is aligned by date (inner join), over the last ``window_years`` calendar years of the new alpha's
series; others with fewer than ``MIN_OVERLAP`` overlapping days are skipped.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import timedelta

import numpy as np
import polars as pl

from alphalab.brain.checks import CorrResult
from alphalab.brain.pool.registry import Pool, PoolStateError

MIN_OVERLAP = 250
DEFAULT_AGAINST = frozenset({"pooled", "handed_off", "brain_checked", "submitted"})
CORR_LINE = "correlation"


def _window_start(last, years: int):
    try:
        anchor = last.replace(year=last.year - years)
    except ValueError:  # Feb 29
        anchor = last.replace(year=last.year - years, day=28)
    return anchor + timedelta(days=1)


def _beats(new: float, other: float, improvement: float) -> bool:
    """Improvement rule: new >= other + improvement * |other| (1.1x for other >= 0; strictly higher when negative).
    Non-finite Sharpes never satisfy it."""
    if not (math.isfinite(new) and math.isfinite(other)):
        return False
    return new >= other + improvement * abs(other) - 1e-12


def correlation_check(
    new_pnl: pl.DataFrame, new_sharpe: float, others: dict[str, tuple[pl.DataFrame, float]],
    window_years: int = 4, threshold: float = 0.7, improvement: float = 0.10,
) -> CorrResult:
    new = new_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("new")).sort("date")
    if new.height:
        new = new.filter(pl.col("date") >= _window_start(new["date"].max(), window_years))
    best: tuple[float, str] | None = None
    blocking: list[str] = []
    for oid, (o_pnl, o_sharpe) in others.items():
        j = new.join(o_pnl.select("date", pl.col("pnl").cast(pl.Float64).alias("other")), on="date", how="inner")
        j = j.drop_nulls().filter(pl.col("new").is_finite() & pl.col("other").is_finite())
        if j.height < MIN_OVERLAP:
            continue
        x, y = j["new"].to_numpy(), j["other"].to_numpy()
        c = 0.0 if x.std() == 0 or y.std() == 0 else float(np.corrcoef(x, y)[0, 1])
        if best is None or c > best[0]:
            best = (c, oid)
        if c >= threshold and not _beats(new_sharpe, o_sharpe, improvement):
            blocking.append(oid)
    blocking.sort()
    return CorrResult(passed=not blocking, max_corr=best[0] if best else None,
                      max_corr_id=best[1] if best else None, blocking=blocking)


def pool_pnls(pool: Pool, statuses: Iterable[str],
              exclude: str | None = None) -> dict[str, tuple[pl.DataFrame, float]]:
    """The ``others`` of ``correlation_check``: pool id -> (IS daily PnL, IS Sharpe) of every member with one of
    ``statuses``, less ``exclude`` (the entry being compared)."""
    return {m.pool_id: (pool.pnl(m.pool_id, "IS"), m.is_metrics.sharpe)
            for m in pool.members(set(statuses)) if m.pool_id != exclude}


def admit(pool: Pool, pool_id: str, against: set[str] = DEFAULT_AGAINST) -> CorrResult:
    """Admit (status ``pooled``) or reject a candidate; stores ``max_corr`` / ``max_corr_id`` either way."""
    entry = pool.get(pool_id)
    if entry.status != "candidate":
        raise PoolStateError(f"{pool_id}: admit requires status candidate, got {entry.status}")
    res = correlation_check(pool.pnl(pool_id, "IS"), entry.is_metrics.sharpe, pool_pnls(pool, against, pool_id))
    pool.set_correlation(pool_id, res.max_corr, res.max_corr_id)
    checks_ok = all(ln.passed for ln in entry.checks.lines if ln.name != CORR_LINE)
    pool.set_status(pool_id, "pooled" if checks_ok and res.passed else "rejected")
    return res
