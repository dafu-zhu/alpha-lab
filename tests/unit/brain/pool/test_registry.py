from __future__ import annotations

import sqlite3
import tempfile
from dataclasses import replace
from datetime import date

import polars as pl
import pytest
from hypothesis import example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool.registry import Pool, PoolEntry, PoolStateError
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings


def _m(sharpe: float = 2.0) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.1, turnover=0.3, fitness=1.5, drawdown=0.05, margin_bps=12.0,
                   long_count=900.0, short_count=880.0, days=2500)


def _pnl(n: int = 5) -> pl.DataFrame:
    return pl.DataFrame({"date": [date(2020, 1, d + 1) for d in range(n)], "pnl": [float(i) * 1.5 for i in range(n)]})


def _checks() -> CheckReport:
    return CheckReport(lines=[CheckLine("sharpe", True, 2.0, 1.58, "ok"), CheckLine("ladder", False, None, None, "bad")],
                       passed=False, status="bad")


def _add(pool: Pool, expr: str = "rank(close)", settings: SimSettings | None = None) -> str:
    return pool.add_candidate(expr, settings or SimSettings(), "why", ["close"], "card1", _pnl(), _pnl(3),
                              _m(2.0), _m(1.0), _checks(), 17)


def test_add_and_get_roundtrip(tmp_path):
    pool = Pool(tmp_path)
    s = SimSettings(decay=4, neutralization="SECTOR")
    pid = _add(pool, "rank(close)", s)
    assert pid == "P000001"
    e = pool.get(pid)
    assert isinstance(e, PoolEntry)
    assert (e.expression, e.rationale, e.fields, e.card_id) == ("rank(close)", "why", ["close"], "card1")
    assert e.settings == s and isinstance(e.settings, SimSettings)
    assert e.status == "candidate" and e.trial_count == 17
    assert e.is_metrics == _m(2.0) and e.os_metrics == _m(1.0)
    assert e.checks == _checks()
    assert e.max_corr is None and e.max_corr_id is None and e.feedback is None
    assert e.created_at
    assert _add(pool, "rank(open)") == "P000002"
    with pytest.raises(KeyError):
        pool.get("P999999")


def test_persists_across_instances(tmp_path):
    pid = _add(Pool(tmp_path))
    assert Pool(tmp_path).get(pid).expression == "rank(close)"


def test_dedup_same_expr_settings(tmp_path):
    pool = Pool(tmp_path)
    a = _add(pool, "rank(close)")
    assert _add(pool, " rank( close )\n") == a
    assert _add(pool, "rank(close)", SimSettings(decay=3)) != a
    assert len(pool.members({"candidate"})) == 2


def test_dedup_ignores_start_and_end_dates(tmp_path):
    pool = Pool(tmp_path)
    a = _add(pool, "rank(close)", SimSettings())
    assert _add(pool, "rank(close)", SimSettings(startDate="2019-01-01", endDate="2020-12-31")) == a
    assert _add(pool, "rank(close)", SimSettings(decay=2, startDate="2019-01-01")) != a


def test_illegal_transition_raises(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    with pytest.raises(PoolStateError):
        pool.set_status(pid, "handed_off")
    with pytest.raises(PoolStateError):
        pool.set_status(pid, "bogus")
    for st in ("pooled", "handed_off", "brain_checked", "submitted"):
        pool.set_status(pid, st)
        assert pool.get(pid).status == st
    pool.set_status(pid, "rejected")  # any -> rejected
    with pytest.raises(PoolStateError):
        pool.set_status(pid, "pooled")


def test_pnl_roundtrip(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    assert pool.pnl(pid, "IS").equals(_pnl())
    assert pool.pnl(pid, "OS").equals(_pnl(3))
    assert (tmp_path / "pnl" / f"{pid}_IS.parquet").exists()


def test_an_entry_without_held_out_data_roundtrips(tmp_path):
    """A shortlisted alpha whose holdout could not run (``alphalab.search.holdout``): no OS rows, NaN OS metrics."""
    pool = Pool(tmp_path)
    nan = Metrics(*([float("nan")] * 8), days=0)
    no_rows = pl.DataFrame(schema={"date": pl.Date, "pnl": pl.Float64})
    pid = pool.add_candidate("rank(close)", SimSettings(), "why", ["close"], "run/H1", _pnl(), no_rows, _m(2.0), nan,
                             _checks(), 3)
    e = Pool(tmp_path).get(pid)
    assert e.is_metrics == _m(2.0) and e.os_metrics.days == 0
    assert all(v != v for k, v in vars(e.os_metrics).items() if k != "days")  # every float NaN
    assert pool.pnl(pid, "OS").equals(no_rows) and pool.pnl(pid, "IS").equals(_pnl())


def test_members_filter(tmp_path):
    pool = Pool(tmp_path)
    a, b, c = _add(pool, "a"), _add(pool, "b"), _add(pool, "c")
    pool.set_status(a, "pooled")
    pool.set_status(b, "rejected")
    assert [e.pool_id for e in pool.members({"pooled"})] == [a]
    assert [e.pool_id for e in pool.members({"pooled", "candidate"})] == [a, c]
    assert pool.members(set()) == []


def test_record_feedback(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    pool.record_feedback(pid, "abc", 1.7, 1.1, 0.3, {"X": "PASS"}, True, "manual")
    fb = pool.get(pid).feedback
    assert fb["brain_alpha_id"] == "abc" and fb["sharpe"] == 1.7 and fb["source"] == "manual"
    assert fb["checks"] == {"X": "PASS"} and fb["prod_corr_passed"] is True
    with pytest.raises(KeyError):
        pool.record_feedback("P999999", None, None, None, None, None, None, "api")


def test_default_root_and_backup(tmp_path):
    class FakeLake:
        def __init__(self):
            self.puts: dict[str, bytes] = {}

        def local_path(self, key):
            return tmp_path / "store" / "lake" / key

        def put_file(self, local, key):
            self.puts[key] = local.read_bytes()

    lake = FakeLake()
    pool = Pool(client=lake)
    assert pool.root == tmp_path / "store" / "lake" / "alphalab" / "pool"
    pid = _add(pool)
    pool.backup(lake)
    assert set(lake.puts) == {"alphalab/pool/pool.db", f"alphalab/pool/pnl/{pid}_IS.parquet",
                              f"alphalab/pool/pnl/{pid}_OS.parquet"}
    # uploaded DB is a consistent, openable copy
    copy = tmp_path / "copy.db"
    copy.write_bytes(lake.puts["alphalab/pool/pool.db"])
    assert sqlite3.connect(copy).execute("select count(*) from alphas").fetchone()[0] == 1


def test_set_correlation_roundtrip(tmp_path):
    pool = Pool(tmp_path)
    pid = _add(pool)
    pool.set_correlation(pid, 0.42, "P000007")
    e = pool.get(pid)
    assert (e.max_corr, e.max_corr_id) == (0.42, "P000007")
    pool.set_correlation(pid, None, None)
    e = pool.get(pid)
    assert e.max_corr is None and e.max_corr_id is None
    with pytest.raises(KeyError):
        pool.set_correlation("P999999", 0.1, None)


EVIDENCE = ("expr", "dates", "decay", "rationale", "fields", "card_id", "is_pnl", "os_pnl", "is_m", "os_m", "checks",
            "trial_count")


def _other(args: tuple, what: str) -> tuple:
    """``add_candidate``'s arguments with one piece of evidence changed."""
    expr, s, why, fields, card, is_pnl, os_pnl, is_m, os_m, checks, n = args
    line = checks.lines[0]
    return {
        "expr": (" rank( close )", s, why, fields, card, is_pnl, os_pnl, is_m, os_m, checks, n),  # same dedup key
        "dates": (expr, replace(s, startDate="2019-01-01"), why, fields, card, is_pnl, os_pnl, is_m, os_m, checks, n),
        "decay": (expr, replace(s, decay=s.decay + 1), why, fields, card, is_pnl, os_pnl, is_m, os_m, checks, n),
        "rationale": (expr, s, why + ".", fields, card, is_pnl, os_pnl, is_m, os_m, checks, n),
        "fields": (expr, s, why, [*fields, "open"], card, is_pnl, os_pnl, is_m, os_m, checks, n),
        "card_id": (expr, s, why, fields, None, is_pnl, os_pnl, is_m, os_m, checks, n),
        "is_pnl": (expr, s, why, fields, card, is_pnl.with_columns(pl.col("pnl") * 1.0000001), os_pnl, is_m, os_m,
                   checks, n),
        "os_pnl": (expr, s, why, fields, card, is_pnl, _pnl(4), is_m, os_m, checks, n),
        "is_m": (expr, s, why, fields, card, is_pnl, os_pnl, replace(is_m, sharpe=is_m.sharpe + 1e-9), os_m, checks,
                 n),
        "os_m": (expr, s, why, fields, card, is_pnl, os_pnl, is_m, replace(os_m, days=os_m.days + 1), checks, n),
        "checks": (expr, s, why, fields, card, is_pnl, os_pnl, is_m, os_m,
                   CheckReport([replace(line, passed=not line.passed), *checks.lines[1:]], checks.passed,
                               checks.status), n),
        "trial_count": (expr, s, why, fields, card, is_pnl, os_pnl, is_m, os_m, checks, n + 1),
    }[what]


@hyp_settings(max_examples=40, deadline=None)
@given(what=st.sampled_from(EVIDENCE), no_os=st.booleans())
@example(what="dates", no_os=False)  # ENG-257 review 2: the dedup key ignores dates, the evidence does not
def test_holds_is_true_only_for_the_exact_evidence_an_entry_was_written_with(what, no_os):
    """An entry holds the evidence it was written with (NaN metrics equal NaN), and nothing that differs in one
    piece, even when ``add_candidate`` returns that same entry for it (the expression's whitespace, other dates)."""
    nan = Metrics(*([float("nan")] * 8), days=0)
    os_pnl = pl.DataFrame(schema={"date": pl.Date, "pnl": pl.Float64}) if no_os else _pnl(3)
    args = ("rank(close)", SimSettings(decay=4), "why", ["close"], "run/H1", _pnl(), os_pnl, _m(2.0),
            nan if no_os else _m(1.0), _checks(), 17)
    with tempfile.TemporaryDirectory() as tmp:
        pool = Pool(tmp)
        pid = pool.add_candidate(*args)
        assert pool.holds(pid, *args) and Pool(tmp).holds(pid, *args)
        other = _other(args, what)
        assert not pool.holds(pid, *other)
        if what != "decay":  # the same dedup key: returned as it is, so only ``holds`` tells them apart
            assert pool.add_candidate(*other) == pid
        assert pool.holds(pid, *args)
