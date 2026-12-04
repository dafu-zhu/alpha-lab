from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.brain.checks import CheckReport, CorrResult, is_ladder, load_config, run_checks
from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings

CFG = load_config()
IS_END = date(2023, 12, 31)
N = 250  # days per synthetic year
YEARS = list(range(2014, 2024))


def year_days(y: int) -> list[date]:
    d, out = date(y, 1, 1), []
    while len(out) < N:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def year_pnl(sharpe: float) -> list[float]:
    """250 values with mean sharpe/sqrt(250) and ddof-1 std exactly 1, so the year's BRAIN Sharpe is `sharpe`."""
    z = math.sqrt((N - 1) / N)
    return [sharpe / math.sqrt(250) + (z if i % 2 else -z) for i in range(N)]


def daily(sharpes: dict[int, float] | float) -> pl.DataFrame:
    s = sharpes if isinstance(sharpes, dict) else dict.fromkeys(YEARS, sharpes)
    dates, vals = [], []
    for y in sorted(s):
        dates += year_days(y)
        vals += year_pnl(s[y])
    return pl.DataFrame({"date": dates, "pnl": vals})


def weights_for(dates, n_names=150, size=100_000.0) -> pl.DataFrame:
    sign = np.where(np.arange(n_names) % 2 == 0, 1.0, -1.0)
    arr = np.tile(sign * size, (len(dates), 1))
    return pl.DataFrame({"date": dates, **{str(i + 1): arr[:, i] for i in range(n_names)}})


def make_result(sharpes=3.0, weights: pl.DataFrame | None = None) -> SimResult:
    pnl = daily(sharpes)
    w = weights if weights is not None else weights_for(pnl["date"].to_list())
    n = pnl.height
    return SimResult(
        dates=pnl["date"].to_list(), weights=w, pnl=pnl, pnl_extended=pnl,
        traded=pl.Series("traded", [1.0] * n), long_count=pl.Series("l", [75] * n),
        short_count=pl.Series("s", [75] * n), settings=SimSettings(), conventions=Conventions(),
    )


GOOD = Metrics(sharpe=3.0, returns=0.2, turnover=0.5, fitness=2.0, drawdown=0.05, margin_bps=10.0,
               long_count=75.0, short_count=75.0, days=2500)
SUB_OK = {"TOP1000": replace(GOOD, sharpe=2.0), "TOP500": replace(GOOD, sharpe=2.0)}


def line(report: CheckReport, name: str):
    return next(ln for ln in report.lines if ln.name == name)


def run(m=GOOD, sub=SUB_OK, corr=None, **kw) -> CheckReport:
    return run_checks(make_result(**kw), m, sub, corr, CFG)


def zero_on(weights: pl.DataFrame, days: list[date]) -> pl.DataFrame:
    return weights.with_columns(
        [pl.when(pl.col("date").is_in(days)).then(0.0).otherwise(pl.col(c)).alias(c) for c in weights.columns[1:]])


def test_all_pass():
    r = run()
    assert r.passed and r.status == "" and all(ln.passed for ln in r.lines)
    assert line(r, "correlation").value is None and line(r, "correlation").passed


def test_sharpe_strict_boundary():
    assert not line(run(m=replace(GOOD, sharpe=1.58)), "sharpe").passed
    assert line(run(m=replace(GOOD, sharpe=1.5801)), "sharpe").passed


def test_turnover_band():
    for t, ok in [(0.01, False), (0.0101, True), (0.6999, True), (0.70, False)]:
        assert line(run(m=replace(GOOD, turnover=t)), "turnover").passed is ok
    assert run(m=replace(GOOD, turnover=0.8)).status == "Turnover out of range."


def test_fitness():
    assert not line(run(m=replace(GOOD, fitness=1.0)), "fitness").passed
    assert line(run(m=replace(GOOD, fitness=1.0001)), "fitness").passed
    assert run(m=replace(GOOD, fitness=0.9)).status == "Improve fitness."


def test_sub_universe_formula():
    # sharpe 2.0: cutoff 0.75*sqrt(1000/3000)*2.0 = 0.866 (TOP1000), 0.75*sqrt(500/3000)*2.0 = 0.612 (TOP500)
    m = replace(GOOD, sharpe=2.0)
    for s, ok in [(0.86, False), (0.87, True)]:
        r = run(m=m, sub={"TOP1000": replace(GOOD, sharpe=s), "TOP500": replace(GOOD, sharpe=2.0)})
        ln = line(r, "sub_TOP1000")
        assert ln.passed is ok and ln.cutoff == pytest.approx(0.8660254)
        assert r.status == ("" if ok else "Improve Sharpe in the sub-universe.")
    r = run(m=m, sub={"TOP1000": replace(GOOD, sharpe=2.0), "TOP500": replace(GOOD, sharpe=0.6)})
    assert line(r, "sub_TOP500").cutoff == pytest.approx(0.6123724) and not line(r, "sub_TOP500").passed
    cut = 0.75 * math.sqrt(1000 / 3000) * 2.0  # >=: exactly the cutoff passes
    assert line(run(m=m, sub={"TOP1000": replace(GOOD, sharpe=cut), "TOP500": SUB_OK["TOP500"]}),
                "sub_TOP1000").passed


def test_sub_universe_missing_run_raises():
    with pytest.raises(ValueError, match="TOP500"):
        run(sub={"TOP1000": SUB_OK["TOP1000"]})


def test_ladder_pass_year2():
    ln = is_ladder(daily(3.0), IS_END, 0.5, 1)
    assert ln.passed and ln.cutoff == 2.38 and ln.value == pytest.approx(3.0, abs=0.01)
    assert "N=2" in ln.message


def test_ladder_fail_threshold():
    ln = is_ladder(daily(1.5), IS_END, 0.5, 1)  # full-IS Sharpe < 1.59
    assert not ln.passed and ln.cutoff == 1.59 and ln.value == pytest.approx(1.5, abs=0.01)
    # full-IS fine (~3.4) but the last two years are 1.0 < 1.59: fail at N=2
    ln = is_ladder(daily({y: (1.0 if y >= 2022 else 4.0) for y in YEARS}), IS_END, 0.5, 1)
    assert not ln.passed and ln.cutoff == 1.59 and ln.value == pytest.approx(1.0, abs=0.01)
    assert "N=2" in ln.message


def test_ladder_low_turnover_factor():
    s = daily(2.2)
    hi = is_ladder(s, IS_END, 0.5, 1)  # PASS[2..5] = 2.38, PASS[6] = 2.22, PASS[7] = 2.06 -> passes at N=7
    assert hi.passed and hi.cutoff == 2.06 and "N=7" in hi.message
    lo = is_ladder(s, IS_END, 0.25, 1)  # PASS[2] = 2.38 * 0.85 = 2.023
    assert lo.passed and lo.cutoff == pytest.approx(2.023) and "N=2" in lo.message
    assert is_ladder(s, IS_END, 0.30, 1).cutoff == 2.06  # factor only below 30%


def test_ladder_walks_years():
    # last 2 years 2.0, earlier 3.0: Sharpe[2]=2.0, Sharpe[3]~2.33 (both <= 2.38), Sharpe[4]~2.5 > 2.38
    s = daily({y: (2.0 if y >= 2022 else 3.0) for y in YEARS})
    ln = is_ladder(s, IS_END, 0.5, 1)
    assert ln.passed and "N=4" in ln.message and ln.cutoff == 2.38 and ln.value == pytest.approx(2.5, abs=0.02)


def test_ladder_window_ends_at_is_end():
    s = daily({**dict.fromkeys(YEARS, 3.0), 2023: -5.0})  # 2023 lies after is_end below: ignored
    ln = is_ladder(s, date(2022, 12, 31), 0.5, 1)
    assert ln.passed and ln.value == pytest.approx(3.0, abs=0.01) and "N=2" in ln.message


def test_ladder_scale_multiplies_pass_only():
    s = daily(2.0)
    lo = is_ladder(s, IS_END, 0.5, 1, scale=0.75)  # PASS[2] = 2.38 * 0.75 = 1.785 < 2.0
    assert lo.passed and lo.cutoff == pytest.approx(2.38 * 0.75)
    f = is_ladder(daily(1.5), IS_END, 0.5, 1, scale=0.75)
    assert not f.passed and f.cutoff == 1.59  # FAIL threshold is never scaled


def test_ladder_rejects_other_delay():
    with pytest.raises(ValueError):
        is_ladder(daily(3.0), IS_END, 0.5, 0)


def test_max_weight_fail():
    base = make_result()

    def with_big(v: float) -> SimResult:
        w = base.weights.with_columns(
            pl.when(pl.col("date") == date(2020, 6, 1)).then(v).otherwise(pl.col("1")).alias("1"))
        return replace(base, weights=w)

    r = run_checks(with_big(0.15 * 20_000_000.0), GOOD, SUB_OK, None, CFG)
    ln = line(r, "max_weight")
    assert not ln.passed and ln.value == pytest.approx(0.15) and ln.cutoff == 0.10
    assert r.status.startswith("Max weight above 10%") and not r.passed
    at = run_checks(with_big(2_000_000.0), GOOD, SUB_OK, None, CFG)  # exactly 10% fails (strict)
    assert not line(at, "max_weight").passed
    assert line(run(), "max_weight").value == pytest.approx(0.005)  # 100k / 20M


def test_weight_count_rule():
    few = make_result(weights=weights_for(daily(3.0)["date"].to_list(), n_names=50))
    r = run_checks(few, GOOD, SUB_OK, None, CFG)
    assert not line(r, "weight_count").passed and r.status.startswith("Max weight above 10%")
    base = make_result()
    # 50 of 250 days of 2018 with no positions -> that year's share is 0.8 < 0.9
    thin = run_checks(replace(base, weights=zero_on(base.weights, year_days(2018)[100:150])), GOOD, SUB_OK, None, CFG)
    ln = line(thin, "weight_count")
    assert not ln.passed and ln.value == pytest.approx(0.8) and ln.cutoff == 0.9
    # leading zero-weight days (before the first position) are ignored
    lead = run_checks(replace(base, weights=zero_on(base.weights, year_days(2014)[:100])), GOOD, SUB_OK, None, CFG)
    assert line(lead, "weight_count").passed and line(lead, "weight_count").value == 1.0


def test_correlation_line():
    r = run(corr=CorrResult(False, 0.82, "p7", ["p7"]))
    ln = line(r, "correlation")
    assert not ln.passed and ln.value == 0.82 and ln.cutoff == 0.7
    assert r.status == "Reduce max correlation."
    assert line(run(corr=CorrResult(True, 0.4, "p1", [])), "correlation").passed


def test_status_message_order():
    base = make_result()
    big_w = base.weights.with_columns(pl.col("1") * 0 + 5_000_000.0)
    corr_bad = CorrResult(False, 0.9, "p1", ["p1"])
    worst_m = replace(GOOD, fitness=0.1, turnover=0.9)
    sub_bad = {"TOP1000": replace(GOOD, sharpe=0.1), "TOP500": replace(GOOD, sharpe=0.1)}
    low = daily(1.0)
    weak = replace(base, pnl=low, pnl_extended=low)
    # 1 weight beats everything
    assert run_checks(replace(weak, weights=big_w), worst_m, sub_bad, corr_bad, CFG).status.startswith("Max weight")
    # 2 correlation beats ladder/fitness/turnover/sub
    assert run_checks(weak, worst_m, sub_bad, corr_bad, CFG).status == "Reduce max correlation."
    # 3 ladder beats fitness/turnover/sub
    assert run_checks(weak, worst_m, sub_bad, None, CFG).status == "Improve Sharpe."
    # 6 fitness beats turnover/sub; 7 turnover beats sub; 8 sub
    assert run(m=worst_m, sub=sub_bad).status == "Improve fitness."
    assert run(m=replace(GOOD, turnover=0.9), sub=sub_bad).status == "Turnover out of range."
    assert run(sub=sub_bad).status == "Improve Sharpe in the sub-universe."


def _band(last2: float, mid: float, turnover: float, corr: CorrResult | None) -> str:
    """2022-23 at ``last2``, 2020-21 at ``mid``, 2014-19 at 2.5 (full-IS Sharpe ~2, above the 1.59 FAIL)."""
    s = {y: (last2 if y >= 2022 else mid if y >= 2020 else 2.5) for y in YEARS}
    return run(m=replace(GOOD, turnover=turnover), sharpes=s, corr=corr).status


def test_ladder_band_messages():
    ok = CorrResult(True, 0.5, "p", [])
    low_corr = CorrResult(True, 0.2, "p", [])
    # last 2 years 2.0, 2020-21 at 0.5: clears 0.75x (2.0 > 1.785 at N=2); fails 0.85x (2.0 < 2.023, N=3 ~1.5 < 1.59)
    assert _band(2.0, 0.5, 0.5, ok) == "Improve Sharpe or reduce turnover."
    assert _band(2.0, 0.5, 0.08, ok) == "Improve Sharpe."  # turnover <= 10%
    # last 2 years 2.1: clears 0.85x (2.1 > 2.023) but fails 1.0x (N=3 ~1.57 < 1.59)
    assert _band(2.1, 0.5, 0.5, ok) == "Improve Sharpe, reduce turnover, or reduce correlation."
    assert _band(2.1, 0.5, 0.5, low_corr) == "Improve Sharpe."
    assert _band(2.1, 0.5, 0.5, None) == "Improve Sharpe."
    assert _band(2.1, 0.5, 0.25, ok) == ""  # turnover < 30%: PASS[2] = 2.023 and 2.1 clears the full ladder
    assert _band(1.0, 0.5, 0.5, ok) == "Improve Sharpe."  # fails even 0.75x


def test_ladder_short_history_fails_without_a_rung():
    # 3 years at a constant 1.65: Sharpe[2] = Sharpe[3] = 1.65 < PASS (2.38 ... 2.38); N would reach 10 on 1.59
    short = daily({y: 1.65 for y in (2021, 2022, 2023)})
    ln = is_ladder(short, IS_END, 0.5, 1)
    assert not ln.passed and "insufficient history" in ln.message
    r = run_checks(replace(make_result(), pnl=short, pnl_extended=short), GOOD, SUB_OK, None, CFG)
    assert r.status == "Improve Sharpe." and not r.passed


def test_ladder_short_history_can_pass_within_available_years():
    short = daily({2021: 1.0, 2022: 2.6, 2023: 2.6})  # Sharpe[2] ~2.6 > 2.38
    ln = is_ladder(short, IS_END, 0.5, 1)
    assert ln.passed and "N=2" in ln.message and ln.value == pytest.approx(2.6, abs=0.02)


def test_ladder_ten_year_history_unchanged():
    # constant 1.7 over 10 years: walks to N=9 (PASS 1.74 no), passes at N=10 (1.7 > 1.59)
    ln = is_ladder(daily(1.7), IS_END, 0.5, 1)
    assert ln.passed and "N=10" in ln.message and ln.cutoff == 1.59
