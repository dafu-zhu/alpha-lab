"""Run and hypothesis records: resume after a stop, one result per duplicate, no reuse under another config.

Synthetic fixture only: made-up fields, expressions and citations."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from alphalab.search.run_state import (
    HypothesisCapReached,
    Hypothesis,
    IncompatibleCheckpoint,
    RunBudgetExhausted,
    RunClosed,
    RunConfig,
    RunState,
    RunStateError,
    SnapshotRef,
    conventions_key,
    trial_key,
)
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings

BASE = SimSettings(decay=0, neutralization="MARKET", startDate="2014-01-01", endDate="2023-12-31")
GRID = [(w, d, n) for w in (5, 20) for d in (0, 4) for n in ("MARKET", "INDUSTRY")]  # 8 variants


def _snapshot(fp_a: str = "etag-a1") -> SnapshotRef:
    return SnapshotRef("synthetic-2026-12", {"syn_a": fp_a, "syn_b": "etag-b1", "syn_c": "etag-c1"})


def _hyp(hid: str = "H1", **kw) -> Hypothesis:
    d = dict(hypothesis_id=hid, statement="Synthetic reversal over short horizons.",
             source="Doe and Roe (2001), Journal of Synthetic Finance 1(1)",
             rationale="Liquidity providers are paid to absorb temporary order imbalances.",
             expected_sign=-1, horizon_days=5, fields=("syn_a",), family="reversal", trial_cap=24)
    d.update(kw)
    return Hypothesis(**d)


def _config(run_id: str = "run-001", **kw) -> RunConfig:
    d = dict(run_id=run_id, snapshot=_snapshot(),
             hypotheses=(_hyp("H1"), _hyp("H2", expected_sign=1, horizon_days=20, fields=("syn_b", "syn_c"),
                                         family="momentum")),
             settings=BASE, budget=40, conventions="conv-1")
    d.update(kw)
    return RunConfig(**d)


def _variants(hid: str) -> list[tuple[str, str, SimSettings]]:
    field = "syn_a" if hid == "H1" else "syn_b"
    return [(hid, f"rank(ts_delta({field}, {w}))", replace(BASE, decay=d, neutralization=n)) for w, d, n in GRID]


def _fake_eval(expr: str, s: SimSettings) -> dict:
    """Deterministic stand-in for the simulator: a result that depends only on the trial."""
    return {"sharpe": round((len(expr) % 7) / 3 + s.decay / 10, 6), "neut": s.neutralization}


class _Stop(BaseException):
    """Stands in for Ctrl-C / a killed process in the middle of a trial."""


def _drive(state: RunState, calls: list[str], stop_at: int | None = None) -> None:
    """A minimal search driver: every variant of every hypothesis, in config order."""
    for h in state.config.hypotheses:
        for hid, expr, s in _variants(h.hypothesis_id):
            def evaluate(expr=expr, s=s):
                calls.append(trial_key(expr, s, state.config.snapshot))
                if stop_at is not None and len(calls) == stop_at:
                    raise _Stop()
                return _fake_eval(expr, s)
            state.run_trial(hid, expr, s, evaluate)


def _records(state: RunState) -> list[tuple]:
    return [(t.seq, t.key, t.hypothesis_id, t.expression, t.settings, t.status, t.result, t.error)
            for t in state.trials()]


# -- records ----------------------------------------------------------------------------------------------------


def test_run_records_hypotheses_snapshot_settings_and_budget(tmp_path):
    cfg = _config()
    state = RunState.open(cfg, tmp_path)
    assert state.path == tmp_path / "run-001" / "run.db" and state.path.exists()
    with sqlite3.connect(state.path) as c:
        stored = json.loads(c.execute("SELECT config FROM run").fetchone()[0])
    assert RunConfig.from_dict(stored) == cfg
    h1 = stored["hypotheses"][0]
    assert h1["source"].startswith("Doe and Roe") and h1["rationale"].startswith("Liquidity")
    assert (h1["expected_sign"], h1["horizon_days"], h1["fields"], h1["trial_cap"]) == (-1, 5, ["syn_a"], 24)
    assert stored["snapshot"] == {"snapshot_id": "synthetic-2026-12",
                                  "inputs": {"syn_a": "etag-a1", "syn_b": "etag-b1", "syn_c": "etag-c1"}}
    assert stored["settings"]["startDate"] == "2014-01-01" and stored["budget"] == 40
    assert state.summary() == {
        "run_id": "run-001", "status": "running", "resumes": 0, "snapshot_id": "synthetic-2026-12", "budget": 40,
        "spent": 0, "remaining": 40, "trials": {},
        "hypotheses": {"H1": {"charged": 0, "cap": 24}, "H2": {"charged": 0, "cap": 24}}, "providers": {}}


def test_trial_keeps_the_settings_and_snapshot_that_produced_it(tmp_path):
    state = RunState.open(_config(), tmp_path)
    s = replace(BASE, decay=4, neutralization="INDUSTRY")
    t = state.run_trial("H1", "rank(syn_a)", s, lambda: {"sharpe": 1.5})
    again = RunState.open(_config(), tmp_path).get(t.key)
    assert again == t
    assert (again.status, again.result, again.hypothesis_id) == ("done", {"sharpe": 1.5}, "H1")
    assert again.settings == s and again.settings_key == s.key()
    assert again.snapshot_id == "synthetic-2026-12" and again.snapshot_key == _snapshot().key()


def test_result_may_hold_metrics_dataclass(tmp_path):
    state = RunState.open(_config(), tmp_path)
    m = Metrics(sharpe=1.2, returns=0.1, turnover=0.3, fitness=1.1, drawdown=0.05, margin_bps=9.0,
                long_count=10.0, short_count=9.0, days=250)
    t = state.run_trial("H1", "rank(syn_a)", BASE, lambda: {"is": m})
    assert Metrics(**state.get(t.key).result["is"]) == m


# -- resume -----------------------------------------------------------------------------------------------------


def test_stopped_run_resumes_to_the_same_records(tmp_path):
    whole = RunState.open(_config(), tmp_path / "a")
    whole_calls: list[str] = []
    _drive(whole, whole_calls)
    assert whole.spent == 16 and len(whole_calls) == 16

    first = RunState.open(_config(), tmp_path / "b")
    calls: list[str] = []
    with pytest.raises(_Stop):
        _drive(first, calls, stop_at=11)
    first.stop()
    interrupted = calls[-1]
    assert first.status == "stopped" and first.spent == 11  # the interrupted trial is already charged
    assert first.get(interrupted).status == "running"

    resumed = RunState.open(_config(), tmp_path / "b")
    assert resumed.status == "running" and resumed.resumes == 1
    resumed_calls: list[str] = []
    _drive(resumed, resumed_calls)
    assert resumed_calls[0] == interrupted  # the interrupted trial runs again, nothing done before it does
    assert len(calls) + len(resumed_calls) == 16 + 1
    assert resumed.spent == 16 and resumed.remaining == 40 - 16
    assert _records(resumed) == _records(whole)


def test_completed_trials_are_not_evaluated_again(tmp_path):
    state = RunState.open(_config(), tmp_path)
    _drive(state, [])
    again: list[str] = []
    _drive(RunState.open(_config(), tmp_path), again)
    assert again == [] and state.spent == 16


def test_failed_trial_keeps_its_error_and_is_not_retried(tmp_path):
    state = RunState.open(_config(), tmp_path)
    t = state.claim("H1", "rank(syn_a)", BASE)
    state.fail(t.key, "parse error: unknown operator")
    out = state.run_trial("H1", "rank(syn_a)", BASE, lambda: pytest.fail("evaluated a failed trial"))
    assert (out.status, out.error, out.result) == ("failed", "parse error: unknown operator", None)
    with pytest.raises(RunStateError, match="already failed"):
        state.complete(t.key, {"sharpe": 1.0})


# -- duplicates and budget --------------------------------------------------------------------------------------


def test_duplicates_have_one_result_and_one_charge(tmp_path):
    state = RunState.open(_config(), tmp_path)
    calls: list[int] = []
    a = state.run_trial("H1", "rank(ts_delta(syn_a, 5))", BASE, lambda: calls.append(1) or {"sharpe": 1.0})
    b = state.run_trial("H1", " rank( ts_delta(syn_a,5) ) ", BASE, lambda: calls.append(2) or {"sharpe": 9.0})
    c = state.run_trial("H2", "rank(ts_delta(syn_a,5))", BASE, lambda: calls.append(3) or {"sharpe": 9.0})
    assert a == b == c and a.result == {"sharpe": 1.0} and a.hypothesis_id == "H1"
    assert calls == [1] and state.spent == 1 and len(state.trials()) == 1
    assert state.summary()["hypotheses"] == {"H1": {"charged": 1, "cap": 24}, "H2": {"charged": 0, "cap": 24}}


def test_other_settings_are_another_trial(tmp_path):
    state = RunState.open(_config(), tmp_path)
    a = state.run_trial("H1", "rank(syn_a)", BASE, lambda: {"sharpe": 1.0})
    b = state.run_trial("H1", "rank(syn_a)", replace(BASE, decay=4), lambda: {"sharpe": 2.0})
    assert a.key != b.key and state.spent == 2


def test_trial_may_not_leave_the_run_window_or_universe(tmp_path):
    state = RunState.open(_config(), tmp_path)
    with pytest.raises(ValueError, match="endDate"):
        state.claim("H1", "rank(syn_a)", replace(BASE, endDate="2025-12-31"))
    with pytest.raises(ValueError, match="universe"):
        state.claim("H1", "rank(syn_a)", replace(BASE, universe="TOP1000"))
    with pytest.raises(KeyError, match="H9"):
        state.claim("H9", "rank(syn_a)", BASE)
    assert state.spent == 0


def test_run_budget_is_a_hard_stop_but_duplicates_still_answer(tmp_path):
    state = RunState.open(_config(budget=3), tmp_path)
    for d in (0, 4, 8):
        state.run_trial("H1", "rank(syn_a)", replace(BASE, decay=d), lambda: {"ok": True})
    with pytest.raises(RunBudgetExhausted):
        state.claim("H2", "rank(syn_b)", BASE)
    assert state.claim("H2", "rank(syn_a)", replace(BASE, decay=4)).status == "done"
    assert state.spent == 3 and state.remaining == 0


def test_hypothesis_cap_stops_only_that_hypothesis(tmp_path):
    cfg = _config(hypotheses=(_hyp("H1", trial_cap=2), _hyp("H2", fields=("syn_b",))))
    state = RunState.open(cfg, tmp_path)
    state.claim("H1", "rank(syn_a)", BASE)
    state.claim("H1", "rank(syn_a)", replace(BASE, decay=4))
    with pytest.raises(HypothesisCapReached, match="H1"):
        state.claim("H1", "rank(syn_a)", replace(BASE, decay=8))
    assert state.claim("H2", "rank(syn_b)", BASE).status == "running"


def test_finished_run_takes_no_new_trials(tmp_path):
    state = RunState.open(_config(), tmp_path)
    t = state.claim("H1", "rank(syn_a)", BASE)
    with pytest.raises(RunStateError, match="running trials"):
        state.finish()
    state.complete(t.key, {"sharpe": 1.0})
    state.finish()
    reopened = RunState.open(_config(), tmp_path)
    assert reopened.status == "finished" and reopened.resumes == 0
    assert reopened.claim("H1", "rank(syn_a)", BASE).result == {"sharpe": 1.0}
    with pytest.raises(RunClosed):
        reopened.claim("H1", "rank(syn_b)", BASE)


# -- incompatible configurations --------------------------------------------------------------------------------


@pytest.mark.parametrize("change, part", [
    (dict(snapshot=_snapshot(fp_a="etag-a2")), "snapshot"),
    (dict(settings=replace(BASE, truncation=0.05)), "settings"),
    (dict(budget=41), "budget"),
    (dict(conventions="conv-2"), "conventions"),
    (dict(hypotheses=(_hyp("H1", rationale="Another story."), _hyp("H2", fields=("syn_b", "syn_c")))),
     "hypotheses (H1, H2)"),
])
def test_incompatible_config_cannot_reuse_the_checkpoint(tmp_path, change, part):
    state = RunState.open(_config(), tmp_path)
    state.run_trial("H1", "rank(syn_a)", BASE, lambda: {"sharpe": 1.0})
    with pytest.raises(IncompatibleCheckpoint, match=part.replace("(", r"\(").replace(")", r"\)")):
        RunState.open(_config(**change), tmp_path)
    kept = RunState.open(_config(), tmp_path)  # the recorded run is untouched
    assert kept.spent == 1 and kept.trials()[0].result == {"sharpe": 1.0} and kept.resumes == 1


def test_trial_row_from_another_snapshot_is_refused(tmp_path):
    state = RunState.open(_config(), tmp_path)
    state.run_trial("H1", "rank(syn_a)", BASE, lambda: {"sharpe": 1.0})
    with sqlite3.connect(state.path) as c:
        c.execute("UPDATE trials SET snapshot_key='0123456789abcdef'")
    with pytest.raises(IncompatibleCheckpoint, match="trial 1 was computed on snapshot"):
        RunState.open(_config(), tmp_path)


def test_trial_row_with_edited_settings_is_refused(tmp_path):
    state = RunState.open(_config(), tmp_path)
    state.run_trial("H1", "rank(syn_a)", BASE, lambda: {"sharpe": 1.0})
    with sqlite3.connect(state.path) as c:
        c.execute("UPDATE trials SET settings=?", (json.dumps(replace(BASE, decay=8).to_brain()),))
    with pytest.raises(IncompatibleCheckpoint, match="no longer match"):
        RunState.open(_config(), tmp_path)


def test_conventions_key_follows_the_conventions():
    assert conventions_key(Conventions()) == conventions_key(Conventions())
    assert conventions_key(Conventions()) != conventions_key(Conventions(pnl_lag=0))


# -- validation and storage -------------------------------------------------------------------------------------


@pytest.mark.parametrize("kw, match", [
    (dict(expected_sign=0), "expected_sign"),
    (dict(expected_sign=True), "expected_sign"),
    (dict(horizon_days=0), "horizon_days"),
    (dict(source=" "), "source"),
    (dict(rationale=""), "rationale"),
    (dict(fields=()), "fields"),
    (dict(trial_cap=0), "trial_cap"),
    (dict(hypothesis_id="../x"), "hypothesis_id"),
])
def test_hypothesis_validation(kw, match):
    with pytest.raises(ValueError, match=match):
        _hyp(**kw)


def test_config_validation():
    with pytest.raises(ValueError, match="does not have"):
        _config(hypotheses=(_hyp("H1", fields=("syn_z",)),))
    with pytest.raises(ValueError, match="repeated hypothesis"):
        _config(hypotheses=(_hyp("H1"), _hyp("H1")))
    with pytest.raises(ValueError, match="budget"):
        _config(budget=0)
    with pytest.raises(ValueError, match="run_id"):
        _config(run_id="a/b")
    with pytest.raises(ValueError, match="fingerprint"):
        SnapshotRef("s1", {"syn_a": ""})


def test_snapshot_inputs_order_does_not_matter():
    a = SnapshotRef("s1", {"syn_a": "1", "syn_b": "2"})
    b = SnapshotRef("s1", (("syn_b", "2"), ("syn_a", "1")))
    assert a == b and a.key() == b.key()


def test_refuses_a_folder_inside_a_git_checkout(tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="private"):
        RunState.open(_config(), tmp_path / "repo" / "runs")
    assert not (tmp_path / "repo" / "runs").exists()


class _FakeLake:
    def __init__(self, mirror: Path):
        self.mirror = mirror
        self.puts: dict[str, bytes] = {}

    def local_path(self, key: str) -> Path:
        return self.mirror / key

    def put_file(self, local: Path, key: str) -> None:
        self.puts[key] = Path(local).read_bytes()


def test_default_root_is_the_private_lake_mirror_and_backup_goes_to_the_bucket(tmp_path):
    lake = _FakeLake(tmp_path / "lake")
    state = RunState.open(_config(), client=lake)
    assert state.path == tmp_path / "lake" / "alphalab" / "search" / "runs" / "run-001" / "run.db"
    state.run_trial("H1", "rank(syn_a)", BASE, lambda: {"sharpe": 1.0})
    key = state.backup(lake)
    assert key == "alphalab/search/runs/run-001/run.db"
    copy = tmp_path / "copy.db"
    copy.write_bytes(lake.puts[key])
    with sqlite3.connect(copy) as c:
        assert c.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 1
