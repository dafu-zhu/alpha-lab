from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest
import polars as pl

from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool.admission import admit, correlation_check, pool_pnls
from alphalab.brain.pool.registry import Pool, PoolStateError
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings


def _days(n: int, start: date = date(2020, 1, 1)) -> list[date]:
    return [start + timedelta(days=i) for i in range(n)]


def _series(vals, start: date = date(2020, 1, 1)) -> pl.DataFrame:
    return pl.DataFrame({"date": _days(len(vals), start), "pnl": [float(v) for v in vals]})


def _rand(seed: int, n: int = 300) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=n)


def test_uncorrelated_passes():
    a, b = _rand(1), _rand(2)
    r = correlation_check(_series(a), 2.0, {"P000001": (_series(b), 2.0)})
    assert r.passed and r.blocking == []
    assert r.max_corr_id == "P000001"
    assert abs(r.max_corr - np.corrcoef(a, b)[0, 1]) < 1e-12 and r.max_corr < 0.7


def test_correlated_blocks():
    a = _rand(1)
    noise = _rand(3)
    near = a + 0.5 * noise  # corr = 1/sqrt(1.25) ~ 0.89
    others = {"P000002": (_series(near), 2.0), "P000001": (_series(a), 2.0), "P000003": (_series(_rand(9)), 2.0)}
    r = correlation_check(_series(a), 2.0, others)
    assert not r.passed
    assert r.blocking == ["P000001", "P000002"]
    assert r.max_corr_id == "P000001" and abs(r.max_corr - 1.0) < 1e-12


def test_improvement_exception():
    a = _rand(1)
    others = {"P000001": (_series(a), 2.0)}
    assert correlation_check(_series(a), 2.2, others).passed  # 1.10x
    r = correlation_check(_series(a), 2.18, others)  # 1.09x
    assert not r.passed and r.blocking == ["P000001"]
    assert abs(r.max_corr - 1.0) < 1e-12  # max_corr reported even when beaten
    r2 = correlation_check(_series(a), 2.3, others)
    assert r2.passed and r2.blocking == [] and r2.max_corr_id == "P000001"


def test_date_alignment_not_positional():
    a = _rand(1, 400)
    new = _series(a)
    keep = [i for i in range(400) if i % 7 != 3]  # other misses days; positional alignment would misalign
    other = pl.DataFrame({"date": [_days(400)[i] for i in keep], "pnl": [float(a[i]) for i in keep]})
    r = correlation_check(new, 2.0, {"P000001": (other, 2.0)})
    assert abs(r.max_corr - 1.0) < 1e-12 and not r.passed


def test_short_overlap_skipped():
    a = _rand(1, 400)
    short = _series(a[:249], date(2020, 1, 1))  # 249 overlapping days
    r = correlation_check(_series(a), 2.0, {"P000001": (short, 1.0)})
    assert r.passed and r.max_corr is None and r.max_corr_id is None and r.blocking == []
    ok = _series(a[:250], date(2020, 1, 1))  # exactly 250 -> counted
    r = correlation_check(_series(a), 2.0, {"P000001": (ok, 2.0)})
    assert r.max_corr_id == "P000001" and not r.passed


def test_window_is_last_years_of_new_series():
    n = 1500
    a = _rand(1, n)
    start = date(2020, 1, 1)
    last = _days(n, start)[-1]
    cut = date(last.year - 4, last.month, last.day) + timedelta(days=1)
    b = a.copy()
    old = [i for i, d in enumerate(_days(n, start)) if d < cut]
    b[old] = _rand(5, len(old))  # differs only before the window
    r = correlation_check(_series(a, start), 2.0, {"P000001": (_series(b, start), 2.0)})
    assert abs(r.max_corr - 1.0) < 1e-12
    r2 = correlation_check(_series(a, start), 2.0, {"P000001": (_series(b, start), 2.0)}, window_years=10)
    assert r2.max_corr < 0.99


def _m(sharpe: float) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.1, turnover=0.3, fitness=1.5, drawdown=0.05, margin_bps=12.0,
                   long_count=900.0, short_count=880.0, days=2500)


def _checks(corr_passed: bool = True, other_passed: bool = True) -> CheckReport:
    lines = [CheckLine("sharpe", other_passed, 2.0, 1.58, "s"), CheckLine("correlation", corr_passed, None, 0.7, "c")]
    return CheckReport(lines, corr_passed and other_passed, "")


def _add(pool: Pool, expr: str, pnl: np.ndarray, sharpe: float = 2.0, checks: CheckReport | None = None) -> str:
    p = _series(pnl)
    return pool.add_candidate(expr, SimSettings(), "r", ["close"], None, p, p.head(3), _m(sharpe), _m(1.0),
                              checks or _checks(), 1)


def test_admit_pooled_and_stores_corr(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    m = _add(pool, "a", a)
    pool.set_status(m, "pooled")
    new = _add(pool, "b", _rand(2))
    r = admit(pool, new)
    e = pool.get(new)
    assert r.passed and e.status == "pooled"
    assert e.max_corr_id == m and abs(e.max_corr - r.max_corr) < 1e-12


def test_admit_rejects_on_correlation_and_ignores_stored_corr_line(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    m = _add(pool, "a", a)
    pool.set_status(m, "pooled")
    new = _add(pool, "b", a, checks=_checks(corr_passed=True))
    r = admit(pool, new)
    e = pool.get(new)
    assert not r.passed and r.blocking == [m] and e.status == "rejected" and e.max_corr_id == m


def test_admit_stored_correlation_line_failure_ignored_when_fresh_passes(tmp_path):
    pool = Pool(tmp_path)
    new = _add(pool, "b", _rand(2), checks=_checks(corr_passed=False))
    r = admit(pool, new)  # empty pool
    assert r.passed and r.max_corr is None and pool.get(new).status == "pooled"


def test_admit_rejects_on_other_failed_check_but_stores_corr(tmp_path):
    pool = Pool(tmp_path)
    m = _add(pool, "a", _rand(1))
    pool.set_status(m, "pooled")
    new = _add(pool, "b", _rand(2), checks=_checks(other_passed=False))
    r = admit(pool, new)
    e = pool.get(new)
    assert r.passed and e.status == "rejected" and e.max_corr_id == m


def test_admit_against_excludes_self_and_unlisted_statuses(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    cand = _add(pool, "a", a)  # stays candidate: not in default `against`
    new = _add(pool, "b", a)
    assert admit(pool, new).passed
    assert pool.get(new).status == "pooled"
    # self in against must be excluded
    new2 = _add(pool, "c", _rand(4))
    r = admit(pool, new2, against={"candidate", "pooled"})
    assert r.max_corr_id in {cand, new}
    assert new2 not in r.blocking and r.max_corr_id != new2


def test_admit_improvement_uses_stored_sharpes(tmp_path):
    pool = Pool(tmp_path)
    a = _rand(1)
    m = _add(pool, "a", a, sharpe=2.0)
    pool.set_status(m, "pooled")
    new = _add(pool, "b", a, sharpe=2.3)
    assert admit(pool, new).passed


def test_improvement_negative_other_sharpe():
    a = _rand(1)
    others = {"P000001": (_series(a), -1.0)}
    assert not correlation_check(_series(a), -1.05, others).passed  # weaker than other: blocked
    assert not correlation_check(_series(a), -1.1, others).passed
    assert correlation_check(_series(a), -0.9, others).passed  # needs >= -1.0 + 0.1 = -0.9
    assert correlation_check(_series(a), -0.89, others).passed
    zero = {"P000001": (_series(a), 0.0)}
    assert correlation_check(_series(a), 0.0, zero).passed
    assert not correlation_check(_series(a), -0.01, zero).passed


@pytest.mark.parametrize("new,other", [(float("nan"), 2.0), (2.0, float("nan")), (float("inf"), float("nan"))])
def test_nan_sharpe_never_beats(new, other):
    a = _rand(1)
    r = correlation_check(_series(a), new, {"P000001": (_series(a), other)})
    assert not r.passed and r.blocking == ["P000001"]


def test_admit_non_candidate_raises_without_writing(tmp_path):
    pool = Pool(tmp_path)
    m = _add(pool, "a", _rand(1))
    pool.set_status(m, "pooled")
    pool.set_correlation(m, 0.33, "P000099")
    other = _add(pool, "b", _rand(2))
    pool.set_status(other, "pooled")
    with pytest.raises(PoolStateError):
        admit(pool, m)
    e = pool.get(m)
    assert (e.max_corr, e.max_corr_id, e.status) == (0.33, "P000099", "pooled")


def test_pool_pnls_lists_members_by_status_less_the_excluded(tmp_path):
    pool = Pool(tmp_path)
    a, b, c = _rand(1), _rand(2), _rand(3)
    pa, pb = _add(pool, "a", a, sharpe=2.0), _add(pool, "b", b, sharpe=2.5)
    pc = _add(pool, "c", c)  # stays candidate
    pool.set_status(pa, "pooled")
    pool.set_status(pb, "pooled")
    pool.set_status(pb, "handed_off")
    got = pool_pnls(pool, {"pooled", "handed_off"})
    assert sorted(got) == [pa, pb]
    assert got[pb][1] == 2.5 and got[pb][0].equals(pool.pnl(pb, "IS"))
    assert sorted(pool_pnls(pool, iter(["pooled", "candidate"]), exclude=pc)) == [pa]  # any iterable of statuses
    assert pool_pnls(pool, set()) == {}
