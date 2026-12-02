"""WorldQuant BRAIN research-consultant submission tests (USA, delay 1) on a local simulation.

Thresholds come from ``configs/brain_consultant_tests.yaml``. Every line is evaluated; ``CheckReport.status`` is the
message of the first failing group in BRAIN's order: weight, correlation, IS ladder bands, fitness, turnover,
sub-universe. Comparisons are strict as BRAIN words them (Sharpe > 1.58, fitness > 1.0, 1% < turnover < 70%, max
weight < 10%), except the sub-universe test (>=).

IS ladder (``is_ladder``): fail when the full-IS Sharpe < FAIL; then N = 2, 3, ...: fail when Sharpe[N] < FAIL, pass
when Sharpe[N] > PASS[N], else go on to N + 1. Sharpe[N] covers the most recent N whole calendar years ending at
``is_end``. PASS is multiplied by ``scale`` (the 0.75x / 0.85x status bands) and by the low-turnover factor; FAIL
never is. N only walks up to the whole calendar years of data (a first year starting by Jan 15 counts); if the
history is shorter than 10 years and no rung passed, the ladder fails. With a full 10 years, reaching N = 10 without
a verdict passes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "brain_consultant_tests.yaml"
ANNUALIZATION = 250  # BRAIN (calibrated: sim/metrics.py)
MSG_WEIGHT = "Max weight above 10%, or weight too concentrated or too few instruments assigned."
MSG_CORR = "Reduce max correlation."
MSG_SHARPE = "Improve Sharpe."
MSG_SHARPE_TURNOVER = "Improve Sharpe or reduce turnover."
MSG_SHARPE_TURNOVER_CORR = "Improve Sharpe, reduce turnover, or reduce correlation."
MSG_FITNESS = "Improve fitness."
MSG_TURNOVER = "Turnover out of range."
MSG_SUB = "Improve Sharpe in the sub-universe."


@dataclass(frozen=True)
class CheckLine:
    name: str
    passed: bool
    value: float | None
    cutoff: float | None
    message: str


@dataclass(frozen=True)
class CheckReport:
    lines: list[CheckLine]
    passed: bool
    status: str  # first failing message in BRAIN's order; "" when everything passes


@dataclass(frozen=True)
class CorrResult:
    """Pool-correlation outcome (filled by the pool, Task 16); ``blocking`` = ids of the correlated pool alphas."""

    passed: bool
    max_corr: float | None
    max_corr_id: str | None
    blocking: list[str]


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _sharpe(x: np.ndarray, annualization: int) -> float:
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return math.sqrt(annualization) * float(x.mean()) / sd if sd > 0 else 0.0


def _window_start(is_end: date, years: int) -> date:
    """First day of the most recent ``years`` whole calendar years ending at ``is_end``."""
    try:
        anchor = is_end.replace(year=is_end.year - years)
    except ValueError:  # Feb 29
        anchor = is_end.replace(year=is_end.year - years, day=28)
    return anchor + timedelta(days=1)


def is_ladder(
    daily_pnl: pl.DataFrame, is_end: date, turnover: float, delay: int,
    *, scale: float = 1.0, cfg: dict | None = None, annualization: int = ANNUALIZATION,
) -> CheckLine:
    """The IS Sharpe ladder on in-window daily PnL (``date``, ``pnl``). ``value`` is the Sharpe that decided it and
    ``cutoff`` the threshold it was compared with."""
    if delay != 1:
        raise ValueError(f"IS ladder thresholds are delay 1 only, got delay {delay}")
    lad = (cfg or load_config())["ladder"]
    fail = float(lad["fail"])
    factor = float(lad["low_turnover_factor"]) if turnover < lad["low_turnover_below"] else 1.0
    passes = {int(n): float(v) * scale * factor for n, v in lad["pass"].items()}
    top = max(passes)
    df = daily_pnl.filter(pl.col("date") <= is_end).sort("date")

    def sharpe_last(n: int) -> float:
        return _sharpe(df.filter(pl.col("date") >= _window_start(is_end, n))["pnl"].cast(pl.Float64).to_numpy(),
                       annualization)

    full = _sharpe(df["pnl"].cast(pl.Float64).to_numpy(), annualization)
    if full < fail:
        return CheckLine("ladder", False, full, fail, f"IS ladder: full-IS Sharpe {full:.3f} < {fail}")
    first = df["date"].min()
    avail = is_end.year - first.year + (1 if first <= date(first.year, 1, 15) else 0)  # whole years of data
    for n in range(2, min(top, avail) + 1):
        s = sharpe_last(n)
        if s < fail:
            return CheckLine("ladder", False, s, fail, f"IS ladder: fail at N={n}, Sharpe {s:.3f} < {fail}")
        if s > passes[n]:
            return CheckLine("ladder", True, s, passes[n],
                             f"IS ladder: pass at N={n}, Sharpe {s:.3f} > {passes[n]:.3f}")
    if avail < top:
        return CheckLine("ladder", False, full, fail,
                         f"IS ladder: insufficient history ({avail} whole years) to pass the ladder")
    return CheckLine("ladder", True, sharpe_last(top), passes[top], f"IS ladder: no fail through N={top}")


def _weight_lines(result: SimResult, cfg: dict) -> list[CheckLine]:
    w, book = cfg["weight"], result.conventions.booksize
    wt = result.weights.sort("date")
    arr = np.nan_to_num(wt.drop("date").to_numpy().astype(float))
    max_w = float(np.abs(arr).max()) / book if arr.size else 0.0
    counts = (arr != 0).sum(axis=1)
    held = np.flatnonzero(counts > 0)
    if len(held) == 0:
        share = 0.0
    else:
        keep = slice(int(held[0]), None)  # zero weights before the first position are ignored
        years = np.array([d.year for d in wt["date"].to_list()])[keep]
        ok = counts[keep] >= w["min_instruments"]
        share = min(float(ok[years == y].mean()) for y in np.unique(years))
    return [
        CheckLine("max_weight", max_w < w["max_weight"], max_w, w["max_weight"],
                  f"Max weight {max_w:.2%} (must be < {w['max_weight']:.0%})"),
        CheckLine("weight_count", share >= w["min_day_share"], share, w["min_day_share"],
                  f"Worst year: {share:.1%} of days with >= {w['min_instruments']} instruments "
                  f"(need >= {w['min_day_share']:.0%})"),
    ]


def _ladder_status(result: SimResult, m: Metrics, corr: CorrResult | None, cfg: dict) -> str:
    """Status message of a failing IS ladder (the 1.0x ladder fails)."""
    delay, band = result.settings.delay, cfg["status_bands"]
    pnl = result.pnl
    end = date.fromisoformat(result.settings.endDate)
    s75, s85 = band["scales"]
    if not is_ladder(pnl, end, m.turnover, delay, scale=s75, cfg=cfg).passed:
        return MSG_SHARPE
    clears85 = is_ladder(pnl, end, m.turnover, delay, scale=s85, cfg=cfg).passed
    if not clears85 and m.turnover > band["turnover_improve"]:
        return MSG_SHARPE_TURNOVER
    max_corr = corr.max_corr if corr is not None and corr.max_corr is not None else 0.0
    if clears85 and m.turnover > band["turnover_corr"] and max_corr > band["corr"]:
        return MSG_SHARPE_TURNOVER_CORR
    return MSG_SHARPE


def run_checks(result: SimResult, m: Metrics, sub: dict[str, Metrics], corr: CorrResult | None,
               cfg: dict) -> CheckReport:
    """All consultant lines for ``result`` (metrics ``m``), the sub-universe runs ``sub`` and pool correlation
    ``corr`` (None = no pool yet: the line passes with value None)."""
    if result.settings.delay != 1:
        raise ValueError("consultant thresholds are delay 1 only")
    lines = _weight_lines(result, cfg)
    weight_ok = all(ln.passed for ln in lines)

    cc = cfg["correlation"]
    if corr is None:
        corr_line = CheckLine("correlation", True, None, cc["max_corr"], "No pool yet: correlation not checked")
    else:
        blocking = f"; correlated with {', '.join(corr.blocking)}" if corr.blocking else ""
        corr_line = CheckLine("correlation", corr.passed, corr.max_corr, cc["max_corr"],
                              f"Max correlation {corr.max_corr}{blocking}")
    lines.append(corr_line)

    lines.append(CheckLine("sharpe", m.sharpe > cfg["sharpe_min"], m.sharpe, cfg["sharpe_min"],
                           f"Sharpe {m.sharpe:.3f} (must be > {cfg['sharpe_min']})"))
    ladder = is_ladder(result.pnl, date.fromisoformat(result.settings.endDate), m.turnover,
                       result.settings.delay, cfg=cfg, annualization=result.conventions.annualization)
    lines.append(ladder)
    lines.append(CheckLine("fitness", m.fitness > cfg["fitness_min"], m.fitness, cfg["fitness_min"],
                           f"Fitness {m.fitness:.3f} (must be > {cfg['fitness_min']})"))
    t = cfg["turnover"]
    lines.append(CheckLine("turnover", t["min"] < m.turnover < t["max"], m.turnover, t["max"],
                           f"Turnover {m.turnover:.2%} (must be within {t['min']:.0%} and {t['max']:.0%})"))
    sub_ok = True
    for name, size in cfg["sub_universes"].items():
        if name not in sub:
            raise ValueError(f"sub-universe {name} was not simulated")
        cutoff = cfg["sub_universe_factor"] * math.sqrt(size / cfg["universe_size"]) * m.sharpe
        s = sub[name].sharpe
        ok = s >= cutoff
        sub_ok &= ok
        lines.append(CheckLine(f"sub_{name}", ok, s, cutoff, f"{name} Sharpe {s:.3f} (must be >= {cutoff:.3f})"))

    if not weight_ok:
        status = MSG_WEIGHT
    elif not corr_line.passed:
        status = MSG_CORR
    elif not ladder.passed or not line_passed(lines, "sharpe"):
        status = _ladder_status(result, m, corr, cfg)
    elif not line_passed(lines, "fitness"):
        status = MSG_FITNESS
    elif not line_passed(lines, "turnover"):
        status = MSG_TURNOVER
    elif not sub_ok:
        status = MSG_SUB
    else:
        status = ""
    return CheckReport(lines, all(ln.passed for ln in lines), status)


def line_passed(lines: list[CheckLine], name: str) -> bool:
    return next(ln.passed for ln in lines if ln.name == name)
