from __future__ import annotations

import math
import re
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool import export
from alphalab.brain.pool.registry import Pool, PoolEntry
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

_PATH = {"candidate": [], "pooled": ["pooled"],
         "submitted": ["pooled", "handed_off", "brain_checked", "submitted"]}


def _m(sharpe=2.0, fitness=1.5, returns=0.1, turnover=0.3, drawdown=0.05) -> Metrics:
    return Metrics(sharpe=sharpe, returns=returns, turnover=turnover, fitness=fitness, drawdown=drawdown,
                   margin_bps=12.0, long_count=900.0, short_count=880.0, days=2500)


def _pnl(seed: int, n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"date": [date(2022, 1, 1) + timedelta(days=i) for i in range(n)],
                         "pnl": rng.normal(size=n).tolist()})


def _add(pool: Pool, expr: str, sharpe=2.0, fitness=1.5, trials=1, status="pooled", seed=1) -> str:
    rep = CheckReport([CheckLine("sharpe", True, sharpe, 1.58, "ok")], True, "")
    pid = pool.add_candidate(expr, SimSettings(), "why", ["close"], None, _pnl(seed), _pnl(seed + 100),
                             _m(sharpe, fitness), _m(1.0), rep, trials)
    for s in _PATH[status]:
        pool.set_status(pid, s)
    return pid


def test_score_formula(tmp_path):
    pool = Pool(tmp_path)
    e = pool.get(_add(pool, "a", sharpe=2.0, fitness=1.5, trials=3))
    base = (2.0 - 1.58) / 1.58 + 0.5 - 0.05 * math.log(4)
    assert export.score(e, None) == pytest.approx(base)
    assert export.score(e, 0.2) == pytest.approx(base)  # below 0.3: no penalty
    assert export.score(e, 0.5) == pytest.approx(base - 0.2)


def test_today_ranks_ties_and_filters(tmp_path):
    pool = Pool(tmp_path)
    lo = _add(pool, "lo", sharpe=1.7, seed=1)
    hi = _add(pool, "hi", sharpe=2.5, seed=2)
    tie1 = _add(pool, "tie1", sharpe=2.0, seed=3)
    tie2 = _add(pool, "tie2", sharpe=2.0, seed=4)
    _add(pool, "cand", sharpe=9.0, status="candidate", seed=5)
    assert [e.pool_id for e in export.today(pool, 10)] == [hi, tie1, tie2, lo]
    assert [e.pool_id for e in export.today(pool, 2)] == [hi, tie1]
    assert all(e.status == "pooled" for e in export.today(pool))  # today() itself does not mark; the CLI does


def test_today_penalizes_correlation_with_submitted(tmp_path):
    pool = Pool(tmp_path)
    sub = _add(pool, "sub", seed=1, status="submitted")
    twin = _add(pool, "twin", sharpe=2.5, seed=1)  # identical PnL to the submitted alpha: corr 1.0
    other = _add(pool, "other", sharpe=2.2, seed=2)
    assert export.max_corr_to_submitted(pool, pool.get(twin)) == pytest.approx(1.0)
    assert [e.pool_id for e in export.today(pool)] == [other, twin]
    assert sub not in [e.pool_id for e in export.today(pool)]


def test_format_entry_exact(tmp_path):
    pool = Pool(tmp_path)
    rep = CheckReport([], True, "")
    pid = pool.add_candidate("rank(close)", SimSettings(decay=4), "reversal", ["close"], None, _pnl(1), _pnl(2),
                             _m(2.0, 1.5, returns=0.123, turnover=0.456, drawdown=0.0789),
                             _m(1.0, returns=0.05), rep, 1)
    pool.set_correlation(pid, 0.42, "P000007")
    head = [
        "P000001  score 0.73",
        "Expression:",
        "rank(close)",
        "Settings:",
        "Region: USA",
        "Universe: TOP3000",
        "Delay: 1",
        "Decay: 4",
        "Neutralization: Market",
        "Truncation: 0.08",
        "Pasteurization: On",
        "NaN Handling: Off",
        "Unit Handling: Verify",
        "Why: reversal",
    ]
    is_line = "Local IS 2014–2023: Sharpe 2.00 | Fitness 1.50 | Turnover 45.6% | Returns 12.3% | Drawdown 7.9% | "
    os_line = "Local OS 2024–: Sharpe 1.00 | Turnover 30.0% | Returns 5.0%"
    assert export.format_entry(pool.get(pid)) == "\n".join(head + [is_line + "Max corr 0.42 (P000007)", os_line])
    pool.set_correlation(pid, None, None)
    assert export.format_entry(pool.get(pid)) == "\n".join(head + [is_line + "Max corr n/a", os_line])


# -- numbers that are not finite (ENG-259) --------------------------------------------------------------------------
# A shortlist entry whose held-out run did not run (``search.holdout.measure``) is pooled with NaN OS metrics and no
# OS sessions; ``format_entry`` printed "Sharpe nan | Returns nan%" for it. The property covers the whole class: no
# metric, score or correlation, finite or not, ever prints as nan or inf, and an OS without sessions says so.

ANY = st.floats(allow_nan=True, allow_infinity=True)
NAN = Metrics(*([math.nan] * 8), days=0)  # what measure pools for an entry without a held-out run


def _entry(is_m: Metrics, os_m: Metrics, trials: int = 1, corr: float | None = None) -> PoolEntry:
    return PoolEntry("P000001", "rank(close)", SimSettings(), "why", ["close"], None, "pooled", trials, is_m, os_m,
                     CheckReport([], True, ""), corr, None if corr is None else "P000002", None,
                     "2026-12-08T00:00:00+00:00")


@st.composite
def entries(draw) -> PoolEntry:
    def m(days):
        return Metrics(*(draw(ANY) for _ in range(8)), days=draw(days))

    return _entry(m(st.integers(1, 5000)), m(st.integers(0, 5000)), draw(st.integers(0, 10 ** 6)),
                  draw(st.one_of(st.none(), ANY)))


@example(e=_entry(_m(), NAN), to_submitted=None)
@given(e=entries(), to_submitted=st.one_of(st.none(), ANY))
@hyp_settings(max_examples=200, deadline=None)
def test_format_entry_never_prints_a_number_that_is_not_finite(e, to_submitted):
    head, *_, is_line, os_line = export.format_entry(e, to_submitted).splitlines()
    numbers = " ".join((head, is_line, os_line)).lower()  # the settings block says "NaN Handling"
    assert not set(re.findall(r"[a-z]+", numbers)) & {"nan", "inf", "infinity"}
    o, i = e.os_metrics, e.is_metrics
    if o.days == 0:
        assert os_line == "Local OS 2024–: no held-out run"
    else:
        assert os_line.startswith("Local OS 2024–: Sharpe ") and " | Turnover " in os_line
        assert ("Sharpe n/a" in os_line) == (not math.isfinite(o.sharpe))
        assert ("Turnover n/a" in os_line) == (not math.isfinite(100 * o.turnover))
    assert ("Sharpe n/a" in is_line) == (not math.isfinite(i.sharpe))
    if math.isfinite(i.sharpe):
        assert f"Sharpe {i.sharpe:.2f} |" in is_line


@pytest.fixture
def store(tmp_path):
    d = [x for x in pl.date_range(date(2013, 1, 1), date(2024, 6, 28), "1d", eager=True).to_list()
         if x.weekday() < 5]
    secs = tuple(range(1, 7))
    rng = np.random.default_rng(0)
    root = tmp_path / "lake"
    write_calendar(root, d)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(d), 6)), axis=0))
    for name, mat in {"close": px, "open": px * (1 + rng.normal(0, 0.003, px.shape)),
                      "returns": rng.normal(0, 0.01, px.shape)}.items():
        put_matrix(root, name, d, mat.tolist(), secs)
    for u in ("top3000", "top1000", "top500"):
        put_universe(root, u, [(x, s) for x in d for s in secs])
    return FeatureStore(root)


def test_evaluate_and_add_end_to_end(store, tmp_path):
    pool = Pool(tmp_path / "pool")
    conv = Conventions(booksize=1e6, excluded_windows=())
    pid, report, corr = export.evaluate_and_add("rank(close - open)", SimSettings(), "smoke", store, conv, pool,
                                                trial_count=4)
    e = pool.get(pid)
    assert e.settings == SimSettings() and e.trial_count == 4 and e.fields == ["close", "open"]
    assert e.checks == report and e.status in ("pooled", "rejected")
    assert {ln.name for ln in report.lines} >= {"sub_TOP1000", "sub_TOP500", "correlation", "ladder"}
    is_pnl, os_pnl = pool.pnl(pid, "IS"), pool.pnl(pid, "OS")
    assert (is_pnl["date"].min(), is_pnl["date"].max()) == (date(2014, 1, 1), date(2023, 12, 29))
    assert os_pnl["date"].min() == date(2024, 1, 1) and os_pnl["date"].max() == date(2024, 6, 28)
    assert e.is_metrics.days == is_pnl.height and e.os_metrics.days == os_pnl.height
    assert corr.max_corr is None and e.max_corr is None  # empty pool
    # IS selection never sees the OS: the IS metrics cover in-window days only (not BRAIN's next session, 2024-01-01)
    from alphalab.sim.engine import simulate
    from alphalab.sim.metrics import metrics

    is_res = simulate("rank(close - open)", SimSettings(), store, conv)
    assert is_res.pnl_extended.height == is_res.pnl.height + 1  # the store has the next session
    assert e.is_metrics == metrics(is_res, extended=False) != metrics(is_res)
    sub = next(ln for ln in report.lines if ln.name == "sub_TOP1000")
    assert sub.value == metrics(simulate("rank(close - open)", SimSettings(), store, conv,
                                         universe_override="TOP1000"), extended=False).sharpe
    # re-adding the same expression+settings returns the existing id without re-admitting
    again, _, _ = export.evaluate_and_add("rank(close - open)", SimSettings(), "again", store, conv, pool)
    assert again == pid and pool.get(pid).status == e.status
    # the dates given are not part of the identity: the stored settings are the IS settings simulated
    other, _, _ = export.evaluate_and_add("rank(close - open)", SimSettings(startDate="2019-01-01",
                                          endDate="2020-06-30"), "dates", store, conv, pool)
    assert other == pid


def test_evaluate_and_add_stores_is_settings(store, tmp_path):
    pool = Pool(tmp_path / "pool")
    conv = Conventions(booksize=1e6, excluded_windows=())
    given = SimSettings(decay=2, startDate="2019-01-01", endDate="2020-06-30")
    pid, _, _ = export.evaluate_and_add("rank(close - open)", given, "why", store, conv, pool)
    assert pool.get(pid).settings == SimSettings(decay=2, startDate="2014-01-01", endDate="2023-12-31")
