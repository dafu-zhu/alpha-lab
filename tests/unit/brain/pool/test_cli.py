from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np
import polars as pl

from alphalab import cli
from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.brain.pool.registry import Pool
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings


def _m(sharpe=2.0) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.1, turnover=0.3, fitness=1.5, drawdown=0.05, margin_bps=12.0,
                   long_count=900.0, short_count=880.0, days=2500)


def _pnl(seed: int, n: int = 300) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"date": [date(2022, 1, 1) + timedelta(days=i) for i in range(n)],
                         "pnl": rng.normal(size=n).tolist()})


def _pooled(pool: Pool, expr: str, sharpe: float, seed: int) -> str:
    rep = CheckReport([CheckLine("sharpe", True, sharpe, 1.58, "ok")], True, "")
    pid = pool.add_candidate(expr, SimSettings(), "why", ["close"], None, _pnl(seed), _pnl(seed + 50), _m(sharpe),
                             _m(1.0), rep, 1)
    pool.set_status(pid, "pooled")
    return pid


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["alab", "pool", *argv])
    return cli.main()


def test_pool_commands_registered():
    assert set(cli.SUBCOMMANDS["pool"]) == {"add", "today", "show", "record"}


def test_today_prints_blocks_and_marks_handed_off(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    lo = _pooled(pool, "lo", 1.7, 1)
    hi = _pooled(pool, "hi", 2.5, 2)
    third = _pooled(pool, "third", 2.0, 3)
    assert run(monkeypatch, "today", "--pool-root", str(tmp_path), "--n", "2") == 0
    out = capsys.readouterr().out
    blocks = out.strip().split("\n" + "-" * 60 + "\n")
    assert len(blocks) == 2 and blocks[0].startswith(hi) and blocks[1].startswith(third)
    assert [pool.get(p).status for p in (lo, hi, third)] == ["pooled", "handed_off", "handed_off"]
    assert run(monkeypatch, "today", "--pool-root", str(tmp_path)) == 0  # only lo is left
    assert capsys.readouterr().out.startswith(lo)
    assert run(monkeypatch, "today", "--pool-root", str(tmp_path)) == 0
    assert "No pooled alphas" in capsys.readouterr().out


def test_show(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)
    assert run(monkeypatch, "show", pid, "--pool-root", str(tmp_path)) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{pid}  score ") and "Status: pooled" in out and "[PASS] sharpe: ok" in out
    assert run(monkeypatch, "show", "P999999", "--pool-root", str(tmp_path)) == 1


def test_record_feedback_cli(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)
    pool.set_status(pid, "handed_off")
    assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--brain-alpha-id", "abc123",
               "--sharpe", "1.7", "--fitness", "1.2", "--turnover", "0.25", "--prod-corr", "pass",
               "--status", "brain_checked") == 0
    e = pool.get(pid)
    assert e.status == "brain_checked"
    assert e.feedback["brain_alpha_id"] == "abc123" and e.feedback["sharpe"] == 1.7
    assert e.feedback["fitness"] == 1.2 and e.feedback["turnover"] == 0.25
    assert e.feedback["prod_corr_passed"] is True and e.feedback["source"] == "manual"
    # handed_off -> submitted passes through brain_checked automatically
    p2 = _pooled(pool, "rank(open)", 2.0, 2)
    pool.set_status(p2, "handed_off")
    assert run(monkeypatch, "record", p2, "--pool-root", str(tmp_path), "--prod-corr", "fail",
               "--status", "submitted") == 0
    assert pool.get(p2).status == "submitted" and pool.get(p2).feedback["prod_corr_passed"] is False
    capsys.readouterr()


def test_record_rejects_illegal_transition_without_writing(tmp_path, monkeypatch, capsys):
    pool = Pool(tmp_path)
    pid = _pooled(pool, "rank(close)", 2.0, 1)  # pooled: cannot be brain_checked before hand-off
    assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--sharpe", "1.0",
               "--status", "brain_checked") == 1
    assert "cannot move pooled -> brain_checked" in capsys.readouterr().out
    e = pool.get(pid)
    assert e.status == "pooled" and e.feedback is None
    assert run(monkeypatch, "record", pid, "--pool-root", str(tmp_path), "--status", "rejected") == 0
    assert pool.get(pid).status == "rejected"


def test_add_invalid_settings_json(tmp_path, monkeypatch, capsys):
    assert run(monkeypatch, "add", "--pool-root", str(tmp_path), "--expr", "rank(close)", "--settings", "{bad",
               "--rationale", "r") == 1
    assert capsys.readouterr().out.startswith("error: ")
    assert Pool(tmp_path).members({"candidate", "pooled", "rejected"}) == []


def test_add_invalid_expression(tmp_path, monkeypatch, capsys):
    from unittest import mock

    from alphalab.dsl import AlphaParseError

    class Stub:
        def sessions(self, a, b):
            return np.array(["2024-06-28"], dtype="datetime64[D]")

    with mock.patch("alphalab.sim.store.FeatureStore.from_env", return_value=Stub()),          mock.patch("alphalab.sim.settings.Conventions.load", return_value=object()),          mock.patch("alphalab.brain.pool.export.simulate", side_effect=AlphaParseError("Invalid expression syntax")):
        assert run(monkeypatch, "add", "--pool-root", str(tmp_path), "--expr", "rank((", "--rationale", "r") == 1
    assert capsys.readouterr().out.startswith("error: Invalid expression syntax")
    assert Pool(tmp_path).members({"candidate", "pooled", "rejected"}) == []
