"""WorldQuant BRAIN's metric set from daily PnL, traded dollars and position counts.

Over the n daily rows (A = ``annualization``, B = ``booksize``; returns and drawdown are measured on B/2):

    sharpe     = √A · mean(pnl) / std(pnl, ddof 1)          (0 when std is 0)
    returns    = mean(pnl) · A / (B/2)
    turnover   = mean(traded) / B
    fitness    = sharpe · √(|returns| / max(turnover, 0.125))
    drawdown   = max_t(running max of cum pnl − cum pnl_t) / (B/2)   (running max starts at day 1, no zero anchor)
    margin_bps = Σpnl / Σtraded · 1e4                      (0 when nothing is traded)
    long_count, short_count = daily means; days = n

``yearly`` applies the same formulas to each calendar year's rows (cumulative PnL restarts each year).

Calibration (local BRAIN data, ``tests/unit/sim/test_metrics.py::test_brain_series_reproduced``): of the candidates
tried in order, (a) A = 250 is the first that reproduces BRAIN on all 20 calibration alphas, overall and per year;
(b) counting the 22 omitted March-2020 sessions as zero-PnL days breaks the 2020 yearly row and overall returns, and
(c) averaging the yearly values misses overall Sharpe and returns by far.
Sharpe, returns and drawdown then agree with BRAIN to its display rounding (half a unit in the last shown digit);
fitness and margin agree within the propagated rounding of BRAIN's displayed turnover. BRAIN's overall IS numbers
cover the recordset's sessions plus one more, the session after endDate (its PnL is BRAIN's IS total minus the
recordset's last cumulative value); the yearly table and the PnL recordset leave it out. On the recordset alone, A = 250
still meets the Sharpe and drawdown tolerances, but overall returns miss the 0.10pp one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from alphalab.sim.engine import SimResult

FITNESS_TURNOVER_FLOOR = 0.125
YEARLY_SCHEMA = {
    "year": pl.Int64, "sharpe": pl.Float64, "turnover_pct": pl.Float64, "fitness": pl.Float64,
    "returns_pct": pl.Float64, "drawdown_pct": pl.Float64, "margin_bps": pl.Float64,
    "long_count": pl.Float64, "short_count": pl.Float64,
}


@dataclass(frozen=True)
class Metrics:
    """Returns, turnover and drawdown are fractions (``pct`` converts); margin is in basis points."""

    sharpe: float
    returns: float
    turnover: float
    fitness: float
    drawdown: float
    margin_bps: float
    long_count: float
    short_count: float
    days: int


def pct(x: float) -> float:
    return 100.0 * x


def compute_metrics(
    pnl: pl.DataFrame,
    traded: pl.Series,
    long_count: pl.Series,
    short_count: pl.Series,
    booksize: float,
    annualization: int,
) -> Metrics:
    """BRAIN metrics of the aligned daily series; ``pnl`` has a ``pnl`` column of daily (not cumulative) dollars."""
    x = pnl["pnl"].cast(pl.Float64).to_numpy()
    t = traded.cast(pl.Float64).to_numpy()
    n = len(x)
    if n == 0:
        raise ValueError("empty pnl series")
    if not len(t) == len(long_count) == len(short_count) == n:
        raise ValueError(
            f"series lengths differ: pnl {n}, traded {len(t)}, counts {len(long_count)}/{len(short_count)}"
        )
    half = booksize / 2
    mean = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    sharpe = math.sqrt(annualization) * mean / sd if sd > 0 else 0.0
    returns = mean * annualization / half
    turnover = float(t.mean()) / booksize
    cum = np.cumsum(x)
    total_traded = float(t.sum())
    return Metrics(
        sharpe=sharpe,
        returns=returns,
        turnover=turnover,
        fitness=sharpe * math.sqrt(abs(returns) / max(turnover, FITNESS_TURNOVER_FLOOR)),
        drawdown=float((np.maximum.accumulate(cum) - cum).max()) / half,
        margin_bps=float(x.sum()) / total_traded * 1e4 if total_traded > 0 else 0.0,
        long_count=float(long_count.cast(pl.Float64).mean()),
        short_count=float(short_count.cast(pl.Float64).mean()),
        days=n,
    )


def yearly(result: SimResult) -> pl.DataFrame:
    """One row per calendar year of ``result``; columns as BRAIN's yearly table (``YEARLY_SCHEMA``)."""
    conv = result.conventions
    years = result.pnl["date"].dt.year()
    rows = []
    for y in years.unique().sort().to_list():
        m = years == y
        mt = compute_metrics(result.pnl.filter(m), result.traded.filter(m), result.long_count.filter(m),
                             result.short_count.filter(m), conv.booksize, conv.annualization)
        rows.append({
            "year": y, "sharpe": mt.sharpe, "turnover_pct": pct(mt.turnover), "fitness": mt.fitness,
            "returns_pct": pct(mt.returns), "drawdown_pct": pct(mt.drawdown), "margin_bps": mt.margin_bps,
            "long_count": mt.long_count, "short_count": mt.short_count,
        })
    return pl.DataFrame(rows, schema=YEARLY_SCHEMA)
