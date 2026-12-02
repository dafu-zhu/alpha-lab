"""WorldQuant BRAIN's metric set from daily PnL, traded dollars and position counts.

Over the n in-window daily rows and the ``pnl_extended`` rows (= in-window plus the first session after endDate,
``SimResult.pnl_extended``; the in-window series when not given). A = ``annualization``, B = ``booksize``; returns
and drawdown are measured on B/2:

    sharpe     = √A · mean(ext) / std(ext, ddof 1)          (0 when std is 0)
    returns    = mean(ext) · A / (B/2)
    fitness    = sharpe · √(|returns| / max(turnover, 0.125))
    drawdown   = max_t(running max of cum ext − cum ext_t) / (B/2)   (running max starts at day 1, no zero anchor)
    turnover   = mean(traded) / B                         (in-window)
    margin_bps = Σext / Σtraded · 1e4                      (in-window traded; 0 when nothing is traded)
    long_count, short_count = in-window daily means; days = n

``yearly`` applies the same formulas to each calendar year's in-window rows (cumulative PnL restarts each year); no
year gets the extra session.

Calibration (local BRAIN data, ``tests/unit/sim/test_metrics.py::test_brain_series_reproduced``): of the candidates
tried in order, (a) A = 250 is the first that reproduces BRAIN on all 20 calibration alphas, overall and per year;
(b) counting the 22 omitted March-2020 sessions as zero-PnL days breaks the 2020 yearly row and overall returns, and
(c) averaging the yearly values misses overall Sharpe and returns by far. BRAIN's overall IS numbers cover one session
more than its PnL recordset and yearly table: the session after endDate. With it, Sharpe, returns and drawdown agree
with BRAIN to its display rounding (half a unit in the last shown digit), and fitness and margin within the
propagated rounding of BRAIN's displayed turnover; without it, overall returns and margin miss their tolerances.

Drawdown: the extra session moves the overall drawdown on none of the 20 alphas, so both series reproduce BRAIN;
it uses ``pnl_extended``, the series BRAIN's IS totals cover. The no-zero-anchor running max reproduces all 20 overall
and 100 yearly drawdowns; anchoring at zero at the year start misses yearly ones. Margin's numerator is the
extended PnL (given BRAIN's displayed turnover, an in-window numerator misses BRAIN's margin); its denominator and
turnover stay on in-window traded (an extended-length denominator fits BRAIN's margin marginally better; both are
within the 0.01 bps check).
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
    pnl_extended: pl.DataFrame | None = None,
) -> Metrics:
    """BRAIN metrics of the aligned in-window daily series; ``pnl`` and ``pnl_extended`` (sharpe, returns, fitness,
    drawdown and margin's numerator; defaults to ``pnl``) have a ``pnl`` column of daily (not cumulative) dollars."""
    x = pnl["pnl"].cast(pl.Float64).to_numpy()
    e = x if pnl_extended is None else pnl_extended["pnl"].cast(pl.Float64).to_numpy()
    t = traded.cast(pl.Float64).to_numpy()
    n = len(x)
    if n == 0:
        raise ValueError("empty pnl series")
    if not len(t) == len(long_count) == len(short_count) == n:
        raise ValueError(
            f"series lengths differ: pnl {n}, traded {len(t)}, counts {len(long_count)}/{len(short_count)}"
        )
    if len(e) < n:
        raise ValueError(f"pnl_extended ({len(e)} rows) is shorter than pnl ({n} rows)")
    half = booksize / 2
    mean = float(e.mean())
    sd = float(e.std(ddof=1)) if len(e) > 1 else 0.0
    sharpe = math.sqrt(annualization) * mean / sd if sd > 0 else 0.0
    returns = mean * annualization / half
    turnover = float(t.mean()) / booksize
    cum = np.cumsum(e)
    total_traded = float(t.sum())
    return Metrics(
        sharpe=sharpe,
        returns=returns,
        turnover=turnover,
        fitness=sharpe * math.sqrt(abs(returns) / max(turnover, FITNESS_TURNOVER_FLOOR)),
        drawdown=float((np.maximum.accumulate(cum) - cum).max()) / half,
        margin_bps=float(e.sum()) / total_traded * 1e4 if total_traded > 0 else 0.0,
        long_count=float(long_count.cast(pl.Float64).mean()),
        short_count=float(short_count.cast(pl.Float64).mean()),
        days=n,
    )


def metrics(result: SimResult, extended: bool = True) -> Metrics:
    """Overall metrics of a simulation: ``compute_metrics`` with its conventions.

    ``extended`` (default, BRAIN's IS totals; calibration): with ``pnl_extended``, i.e. including the first session
    after endDate. ``extended=False``: in-window rows only, so nothing after endDate (the OS) can enter; the pool
    selects on these.
    """
    c = result.conventions
    return compute_metrics(result.pnl, result.traded, result.long_count, result.short_count, c.booksize,
                           c.annualization, pnl_extended=result.pnl_extended if extended else None)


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
