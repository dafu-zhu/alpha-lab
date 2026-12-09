"""The frozen shortlist on the holdout: freezing, held-out coverage and metrics, pool entries, retries.

Synthetic fixtures only: made-up expressions, citations and PnL. A run is screened once (module fixture) with a fake
simulator whose selection-window PnL is fixed per expression: the neutralization variants of one window share it,
so admission rejects the later-ranked one of each pair as a copy. Each test works on its own copy of that run, and a
"long" holdout (2024-01-01 -> 2025-06-30) lets the fake give a candidate full or short held-out coverage. The
property tests show that held-out outcomes cannot change the selected IDs, their order or admission, and that a
measure interrupted anywhere resumes to the records and pool entries of one never stopped. Review 1 on PR #91 added:
a resume on another holdout before any outcome was saved, a pool entry under the same dedup key written from other
evidence, and the pool statuses given as a one-shot iterable."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.brain.checks import MSG_SHARPE, CheckLine, CheckReport
from alphalab.brain.pool import admission as pool_admission
from alphalab.brain.pool.admission import DEFAULT_AGAINST
from alphalab.brain.pool.registry import Pool
from alphalab.search import holdout as ho
from alphalab.search.generation import Candidate, Generation
from alphalab.search.holdout import (
    MIN_SESSIONS,
    HeldOut,
    HoldoutResult,
    freeze,
    measure,
    results,
    run_holdout,
    shortlist,
)
from alphalab.search.run_state import (
    IncompatibleCheckpoint,
    RunConfig,
    RunState,
    RunStateError,
)
from alphalab.search.screening import rank, screen_generation
from alphalab.search.snapshot import HOLDOUT_START, SearchSnapshot
from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import metrics
from alphalab.sim.settings import Conventions, SimSettings
from tests.unit.search.test_screening import BOOK, _hyp, _metrics, _pnl, gen, sim
from tests.unit.search.test_snapshot import build, load

RUN_ID = "holdout-test"
HOLD_DAYS = [d for d in (HOLDOUT_START + timedelta(days=i) for i in range(547)) if d.weekday() < 5]  # to 2025-06-30
PROPERTY = hyp_settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow,
                                                                               HealthCheck.function_scoped_fixture])


# -- a fake simulator ----------------------------------------------------------------------------------------------


def _seed(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def selection_sharpe(expr: str, universe: str | None) -> float:
    """The selection-window Sharpe of the fake: fixed per expression and universe, between 2.6 and 3.4."""
    return 2.6 + _seed(expr, universe) % 9 / 10


def held_sim(sharpe: float, days: list[date], idle: int, seed: int, settings: SimSettings, names: int = 120,
             turnover: float = 0.2) -> SimResult:
    """A held-out result over ``days``: no position, PnL or trade on the first ``idle`` sessions, then ``names``
    equal positions with ``turnover`` of the book traded each session."""
    n = len(days)
    on = np.arange(n) >= idle
    dates = pl.Series("date", days, dtype=pl.Date)
    book = np.where(np.arange(names) % 2 == 0, 1.0, -1.0) * BOOK / names
    w = np.where(on[:, None], np.tile(book, (n, 1)), 0.0)
    pnl = pl.DataFrame({"date": dates, "pnl": np.where(on, _pnl(sharpe, seed, days), 0.0)})
    return SimResult(
        dates=list(days),
        weights=pl.DataFrame(w, schema=[str(i) for i in range(names)], orient="row").insert_column(0, dates),
        pnl=pnl, pnl_extended=pnl, traded=pl.Series("traded", np.where(on, turnover * BOOK, 0.0)),
        long_count=pl.Series("long_count", np.where(on, (names + 1) // 2, 0)),
        short_count=pl.Series("short_count", np.where(on, names // 2, 0)), settings=settings,
        conventions=Conventions())


def fake(outcome=lambda expr, s: (1.0, 0), *, sharpe=selection_sharpe, calls: list | None = None,
         fail_at: int | None = None, past: int = 0):
    """``SearchSnapshot.simulate``: on the selection window, PnL fixed by the expression and universe (so the
    neutralization variants of one window share it); on the holdout, ``outcome(expr, settings)`` -> (Sharpe, idle
    sessions at its start) over ``HOLD_DAYS`` through endDate, plus ``past`` sessions after it. The ``fail_at``-th
    call raises; ``calls`` collects (expression, settings) of each call."""
    log = [] if calls is None else calls

    def simulate(self, expr, settings=None, universe_override=None, keep_weights=True):
        s = settings if settings is not None else self.settings()
        log.append((expr, s))
        if len(log) == fail_at:
            raise RuntimeError("interrupted")
        if date.fromisoformat(s.startDate) >= HOLDOUT_START:
            end = date.fromisoformat(s.endDate)
            days = [d for d in HOLD_DAYS if d <= end]
            days += [end + timedelta(days=i) for i in range(1, past + 1)]
            h_sharpe, idle = outcome(expr, s)
            return held_sim(h_sharpe, days, idle, _seed(expr, s.key(), "holdout"), s)
        k = _seed(expr, universe_override)
        return sim(sharpe(expr, universe_override), seed=k, settings=s)

    return simulate


def no_sim(*a, **k):
    raise AssertionError("simulated")


# -- a screened run -------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    build(root)
    return load(root)


def long_holdout(snap: SearchSnapshot) -> SearchSnapshot:
    """``snap`` with a holdout through 2025-06-30 (``HOLD_DAYS``)."""
    n = len(HOLD_DAYS)
    return replace(snap, holdout=replace(snap.holdout, first_session=HOLD_DAYS[0], last_session=HOLD_DAYS[-1],
                                         sessions=n, scored_sessions=n))


def _config(snap: SearchSnapshot) -> RunConfig:
    return RunConfig(RUN_ID, snap.ref(), (_hyp("H1", fields=("returns",)),), snap.settings(), 10)


def _generation(snap: SearchSnapshot) -> Generation:
    return gen(template="rank(ts_mean(returns, WINDOW))", snap=snap.ref(), settings=snap.settings())


def every_eligible(state: RunState) -> dict:
    """A frozen shortlist of every eligible candidate, in rank order. The search freezes one per hypothesis
    (``holdout.select``); this run has one hypothesis with six eligible variants, so the fixture freezes all six to
    measure several entries (copies among them)."""
    return ho.frozen_record(state, [r for r in ho.ranked(state) if r.rank is not None])


def search(snap: SearchSnapshot, root: Path, sharpe=selection_sharpe, finish: bool = True,
           shortlist: bool = True) -> RunState:
    """A run under ``root/runs`` that saved the generation and screened its six candidates with the fake; closed
    with ``every_eligible`` as its frozen shortlist, or (``shortlist=False``) with none."""
    state = RunState.open(_config(snap), root=root / "runs")
    g = _generation(snap)
    state.save_generation("H1", 0, g.provider, g.to_dict())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SearchSnapshot, "simulate", fake(sharpe=sharpe))
        out = screen_generation(state, g, snap)
    assert out.stopped == "" and len(out.results) == len(g.candidates)
    if finish:
        state.finish(shortlist=every_eligible(state) if shortlist else None)
    return state


@pytest.fixture(scope="module")
def screened(snap, tmp_path_factory) -> Path:
    """The records of a finished, screened run (not frozen), copied by ``copy_run``."""
    root = tmp_path_factory.mktemp("screened")
    search(snap, root)
    return root / "runs"


def copy_run(snap, screened: Path, dst: Path) -> RunState:
    shutil.copytree(screened, dst / "runs")
    return RunState.open(_config(snap), root=dst / "runs")


def expected(state: RunState) -> list:
    """The eligible ranked rows of the run, from its records."""
    gens = [Generation.from_dict(g["record"]) for g in state.generations()]
    return [x for x in rank(gens, state.trials()) if x.eligible]


# -- freezing -------------------------------------------------------------------------------------------------------


def test_freeze_returns_the_saved_shortlist_with_its_screen_evidence(snap, screened, tmp_path):
    state = copy_run(snap, screened, tmp_path)
    want = expected(state)
    assert len(want) == 6  # every variant clears its checks, gates and neighbours
    sl = freeze(state)
    assert sl.run_id == RUN_ID and sl.snapshot_key == snap.ref().key()
    assert sl.keys == tuple(x.candidate.trial_key for x in want)  # the six the fixture froze, as saved
    assert [e.rank for e in sl.entries] == list(range(1, 7))
    for e, x in zip(sl.entries, want):
        assert e.candidate == x.candidate and e.candidate.settings == x.candidate.settings
        assert e.screen == x.result and e.score == x.score and e.trial_count == x.trial_count == 6
        assert e.evidence == json.loads(json.dumps({**x.to_dict(), "pool_rank": x.rank}))  # lines, gates, ...
    assert freeze(state) == sl == shortlist(state)  # freezing again: the saved shortlist


def test_a_run_finished_without_a_shortlist_freezes_the_best_candidate_per_hypothesis(snap, tmp_path):
    """The rule the search freezes with (``holdout.select``), applied by ``freeze`` to a run finished without one:
    each hypothesis's best-ranked eligible candidate, saved once."""
    state = search(snap, tmp_path, shortlist=False)
    want = expected(state)
    sl = freeze(state)
    assert sl.keys == (want[0].candidate.trial_key,) and [e.rank for e in sl.entries] == [1]
    assert sl.entries[0].evidence["pool_rank"] == want[0].rank == 1
    assert state.shortlist() is not None and freeze(state) == sl == shortlist(state)
    with pytest.raises(RunStateError, match="another shortlist"):
        state.save_shortlist({**state.shortlist(), "candidates": []})  # written once: another one is refused


def test_freeze_needs_a_finished_run_and_measure_a_frozen_shortlist(snap, tmp_path, monkeypatch):
    state = search(snap, tmp_path, finish=False)
    with pytest.raises(RunStateError, match="not finished"):
        freeze(state)
    with pytest.raises(RunStateError, match="not finished"):
        state.save_shortlist({"format": 1})
    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)
    pool = Pool(tmp_path / "pool")
    with pytest.raises(RunStateError, match="no frozen shortlist"):
        measure(state, snap, pool)
    with pytest.raises(RunStateError, match="no frozen shortlist"):
        state.save_holdout(state.trials()[0].key, {"rank": 1})
    with pytest.raises(RunStateError, match="no frozen shortlist"):
        state.bind_holdout({"holdout_key": "k"})
    state.finish()
    freeze(state)
    with pytest.raises(RunStateError, match="not bound to a holdout"):
        state.save_holdout(state.trials()[0].key, {"rank": 1})
    assert state.bind_holdout({"holdout_key": "k"}) == state.bind_holdout({"holdout_key": "k"}) == \
        state.holdout_binding() == {"holdout_key": "k"}
    with pytest.raises(RunStateError, match="already bound to another holdout"):
        state.bind_holdout({"holdout_key": "other"})
    with pytest.raises(KeyError):
        state.save_holdout("0" * 40, {"rank": 1})
    assert pool.members({"candidate", "pooled", "rejected"}) == [] and state.holdout() == {}


def test_a_candidate_that_no_longer_matches_its_trial_key_is_refused(snap, tmp_path):
    state = search(snap, tmp_path, shortlist=False)
    with closing(sqlite3.connect(state.path)) as c, c:  # a saved generation edited: another expression, same key
        rec = json.loads(c.execute("SELECT record FROM generations").fetchone()[0])
        rec["candidates"][0]["expression"] = "rank(ts_mean(returns, 21))"
        c.execute("UPDATE generations SET record=?", (json.dumps(rec),))
    with pytest.raises(IncompatibleCheckpoint, match="no longer matches its trial key"):
        freeze(state)
    assert state.shortlist() is None


def test_an_empty_shortlist_is_frozen_and_measured_as_empty(snap, tmp_path, monkeypatch):
    state = search(snap, tmp_path, sharpe=lambda expr, u: 0.5)  # every candidate fails the ladder
    assert expected(state) == []
    assert freeze(state).entries == ()
    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)
    pool = Pool(tmp_path / "pool")
    assert measure(state, long_holdout(snap), pool) == [] and results(state) == []
    assert pool.members({"candidate", "pooled", "rejected"}) == []


# -- one candidate on the holdout ---------------------------------------------------------------------------------


def _candidate(snap) -> Candidate:
    return _generation(snap).candidates[0]


def test_run_holdout_uses_the_snapshots_actual_coverage_and_the_simulators_metrics(snap):
    """On the synthetic snapshot (four held-out sessions), the real simulator: the coverage is the snapshot's and
    too short for a held-out Sharpe."""
    c = _candidate(snap)
    held, pnl = run_holdout(c, snap)
    s = replace(c.settings, startDate="2024-01-01", endDate="2024-02-16")  # the holdout's last session with returns
    want = snap.simulate(c.expression, s)
    assert held.metrics == metrics(want, extended=False)
    assert (held.first_session, held.last_session) == (date(2024, 1, 2), date(2024, 2, 16))
    assert held.sessions == want.pnl.height == 4 and 0 < held.active_sessions <= 4
    assert HOLDOUT_START <= held.start <= held.end <= date(2024, 2, 16)
    assert not held.sufficient and "insufficient coverage" in held.coverage and f"fewer than {MIN_SESSIONS}" in \
        held.coverage
    assert pnl["date"].to_list() == want.pnl["date"].to_list()
    assert HeldOut.from_dict(json.loads(json.dumps(held.to_dict()))) == held


@pytest.mark.parametrize("change, why", [
    ("gap", "no held-out run: the holdout lacks returns (no year file for 2024)"),
    ("none", "no held-out run: the calendar ends 2023-12-29: no session from 2024-01-01"),
    ("problem", "no held-out run: universe TOP1000 has no member file for 2024"),
])
def test_a_holdout_that_cannot_be_run_is_recorded_as_insufficient_coverage(snap, monkeypatch, change, why):
    edited = {"gap": replace(snap, holdout_gaps={"returns": "no year file for 2024"}),
              "none": replace(snap, holdout=None, holdout_problems=(why.removeprefix("no held-out run: "),)),
              "problem": replace(snap, holdout_problems=(why.removeprefix("no held-out run: "),))}[change]
    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)
    held, pnl = run_holdout(_candidate(snap), edited)
    assert held.coverage == why and not held.sufficient
    assert (held.start, held.end, held.sessions, held.active_sessions, held.metrics) == (None, None, 0, 0, None)
    assert held.sharpe is None and held.turnover is None and pnl.height == 0
    assert held.first_session == (None if change == "none" else date(2024, 1, 2))


def test_a_held_out_run_outside_the_holdout_is_refused(snap, monkeypatch):
    monkeypatch.setattr(SearchSnapshot, "simulate", fake(past=3))
    with pytest.raises(ValueError, match="outside the holdout"):
        run_holdout(_candidate(snap), long_holdout(snap))


# -- measuring the shortlist ----------------------------------------------------------------------------------------


def _outcomes(state: RunState, draws: list[tuple[float, int]]):
    """``fake``'s holdout outcome per candidate of the run's generation: ``draws[variant]``."""
    g = Generation.from_dict(state.generations()[0]["record"])
    by = {(c.expression, c.settings.decay, c.settings.neutralization): c.variant for c in g.candidates}
    return lambda expr, s: draws[by[(expr, s.decay, s.neutralization)]]


ALL = {"candidate", "pooled", "handed_off", "brain_checked", "submitted", "rejected"}


def test_measure_records_coverage_sharpe_turnover_and_the_pool_entries(snap, screened, tmp_path, monkeypatch):
    state = copy_run(snap, screened, tmp_path)
    sl = freeze(state)
    short = len(HOLD_DAYS) - MIN_SESSIONS + 1  # idle sessions that leave one session too few
    draws = [(1.5, 0), (-0.5, short), (0.8, 10), (2.0, 0), (1.0, 0), (0.3, 0)]
    calls = []
    monkeypatch.setattr(SearchSnapshot, "simulate", fake(_outcomes(state, draws), calls=calls))
    pool = Pool(tmp_path / "pool")
    hold = long_holdout(snap)
    out = measure(state, hold, pool)
    assert [r.trial_key for r in out] == list(sl.keys) and [r.rank for r in out] == list(range(1, 7))
    assert len(calls) == 12 and results(state) == out
    for r, e in zip(out, sl.entries):
        c, h = e.candidate, r.held_out
        sharpe, idle = draws[c.variant]
        s = replace(c.settings, startDate="2024-01-01", endDate="2025-06-30")
        want = held_sim(sharpe, HOLD_DAYS, idle, _seed(c.expression, s.key(), "holdout"), s)
        assert (h.first_session, h.last_session) == (HOLD_DAYS[0], HOLD_DAYS[-1])
        assert (h.start, h.end) == (HOLD_DAYS[idle], HOLD_DAYS[-1])
        assert (h.sessions, h.active_sessions) == (len(HOLD_DAYS), len(HOLD_DAYS) - idle)
        assert h.metrics == metrics(want, extended=False) and h.sharpe == h.metrics.sharpe
        assert h.turnover == pytest.approx(0.2 * (len(HOLD_DAYS) - idle) / len(HOLD_DAYS))
        assert h.sufficient == (idle < short) and r.holdout_key == hold.holdout_key()
        if not h.sufficient:
            assert h.coverage == (f"insufficient coverage: positions on {MIN_SESSIONS - 1} of {len(HOLD_DAYS)} "
                                  f"held-out sessions ({HOLD_DAYS[idle]} -> {HOLD_DAYS[-1]}), fewer than "
                                  f"{MIN_SESSIONS}")
        p = pool.get(r.pool_id)  # the selection-period evidence, the held-out run beside it
        assert (p.expression, p.settings, p.card_id, p.trial_count) == (c.expression, c.settings, f"{RUN_ID}/H1",
                                                                        e.trial_count)
        assert p.is_metrics == e.screen.metrics and p.checks.lines == list(e.screen.lines)
        assert p.checks.status == e.screen.status == "" and p.checks.passed
        assert p.os_metrics == h.metrics and p.fields == ["returns"] and c.rationale in p.rationale
        assert pool.pnl(r.pool_id, "OS").equals(want.pnl)
        selection = sim(selection_sharpe(c.expression, None), seed=_seed(c.expression, None), settings=c.settings)
        assert pool.pnl(r.pool_id, "IS").equals(selection.pnl)  # the PnL the frozen screen was made on
        assert (p.status, p.max_corr, p.max_corr_id) == (r.admission, r.max_corr, r.max_corr_id)
        assert not r.existing and state.holdout_binding() == {"holdout_key": hold.holdout_key(), "pool": pool.uid}
    # the neutralization variants of one window share their PnL: the later-ranked of each pair is a copy
    first: dict[str, HoldoutResult] = {}
    for r, e in zip(out, sl.entries):
        twin = first.setdefault(e.candidate.expression, r)
        if twin is r:
            assert r.admission == "pooled"
        else:
            assert r.admission == "rejected" and r.max_corr == pytest.approx(1.0) and r.max_corr_id == twin.pool_id
    assert len(pool.members(ALL)) == 6


def test_a_candidate_without_a_held_out_run_still_gets_its_pool_entry(snap, screened, tmp_path, monkeypatch):
    state = copy_run(snap, screened, tmp_path)
    sl = freeze(state)
    monkeypatch.setattr(SearchSnapshot, "simulate", fake())
    pool = Pool(tmp_path / "pool")
    out = measure(state, replace(snap, holdout_gaps={"returns": "no year file for 2024"}), pool)
    assert [r.trial_key for r in out] == list(sl.keys)
    for r in out:
        assert r.held_out.coverage.startswith("no held-out run: the holdout lacks returns") and r.held_out.metrics is None
        p = pool.get(r.pool_id)
        assert math.isnan(p.os_metrics.sharpe) and p.os_metrics.days == 0 and pool.pnl(r.pool_id, "OS").height == 0
        assert p.status == r.admission in ("pooled", "rejected")


def test_another_snapshot_or_holdout_is_refused_before_anything_runs(snap, screened, tmp_path, monkeypatch):
    state = copy_run(snap, screened, tmp_path)
    freeze(state)
    pool = Pool(tmp_path / "pool")
    hold = long_holdout(snap)
    monkeypatch.setattr(SearchSnapshot, "simulate", fake())
    measure(state, hold, pool)
    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)
    assert measure(state, hold, pool) == results(state)  # recorded: nothing runs again
    other_hold = replace(hold, holdout_inputs={**hold.holdout_inputs, "returns": "a later 2025 file"})
    with pytest.raises(IncompatibleCheckpoint, match="another holdout"):
        measure(state, other_hold, pool)
    other_snap = replace(hold, inputs={**hold.inputs, "returns": "changed"})
    with pytest.raises(IncompatibleCheckpoint, match="reads snapshot"):
        measure(state, other_snap, pool)


def test_a_selection_rerun_that_does_not_reproduce_the_frozen_screen_is_refused(snap, screened, tmp_path,
                                                                                 monkeypatch):
    state = copy_run(snap, screened, tmp_path)
    freeze(state)
    monkeypatch.setattr(SearchSnapshot, "simulate", fake(sharpe=lambda expr, u: selection_sharpe(expr, u) + 1e-6))
    pool = Pool(tmp_path / "pool")
    with pytest.raises(ValueError, match="does not reproduce the frozen in-sample metrics"):
        measure(state, long_holdout(snap), pool)
    assert state.holdout() == {} and pool.members(ALL) == []


def test_a_pool_inside_a_git_checkout_is_refused(snap, screened, tmp_path, monkeypatch):
    state = copy_run(snap, screened, tmp_path)
    freeze(state)
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)
    with pytest.raises(ValueError, match="the pool is private"):
        measure(state, long_holdout(snap), Pool(tmp_path / "repo" / "pool"))
    assert state.holdout() == {}


# -- properties -----------------------------------------------------------------------------------------------------

OUTCOME = st.tuples(st.floats(-4.0, 4.0, allow_nan=False), st.integers(0, len(HOLD_DAYS) - 1))
OUTCOMES = st.lists(OUTCOME, min_size=6, max_size=6)


def _pool_rows(pool: Pool) -> list[tuple]:
    return [(e.pool_id, e.expression, e.settings.key(), e.status, e.max_corr, e.max_corr_id, asdict(e.is_metrics),
             json.dumps(asdict(e.os_metrics)), e.trial_count) for e in pool.members(ALL)]


@PROPERTY
@given(first=OUTCOMES, second=OUTCOMES, gap=st.booleans())
@example(first=[(4.0, 0)] * 6, second=[(-4.0, len(HOLD_DAYS) - 1)] * 6, gap=False)  # best against worst
def test_held_out_outcomes_cannot_change_the_selected_ids_their_order_or_admission(snap, screened, first, second,
                                                                                    gap):
    """Two copies of one run measured on different held-out outcomes (or on a holdout lacking the field): the same
    frozen IDs in the same order, the same pool entries and admissions, and the ranking of the run's records is
    what it was before anything held-out was read."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        got = []
        for i, draws in enumerate((first, second)):
            root = Path(tmp) / str(i)
            state = copy_run(snap, screened, root)
            before = [x.to_dict() for x in expected(state)]
            sl = freeze(state)
            hold = long_holdout(snap)
            if gap and i == 1:
                hold = replace(hold, holdout_gaps={"returns": "no year file for 2024"})
            mp.setattr(SearchSnapshot, "simulate", fake(_outcomes(state, draws)))
            pool = Pool(root / "pool")
            out = measure(state, hold, pool)
            assert [r.trial_key for r in out] == list(sl.keys) == [x["candidate"]["trial_key"] for x in before]
            assert [r.rank for r in out] == [e.rank for e in sl.entries] == list(range(1, len(before) + 1))
            assert [x.to_dict() for x in expected(state)] == before  # nothing held-out reaches the ranking
            assert freeze(state) == sl == shortlist(state)
            got.append((sl, [(r.trial_key, r.rank, r.pool_id, r.admission, r.max_corr, r.max_corr_id) for r in out],
                        [row[:7] for row in _pool_rows(pool)]))
        (sl_a, adm_a, pool_a), (sl_b, adm_b, pool_b) = got
        assert sl_a == sl_b and adm_a == adm_b and pool_a == pool_b


WHERE = ("simulate", "add", "admit", "save")


@PROPERTY
@given(where=st.sampled_from(WHERE), fail_at=st.integers(1, 12), draws=OUTCOMES, change=st.booleans())
@example(where="add", fail_at=3, draws=[(1.0, 0)] * 6, change=False)  # the pool kept the entry, before admission
@example(where="admit", fail_at=2, draws=[(1.0, 0)] * 6, change=False)  # after admission, before the run recorded it
@example(where="save", fail_at=6, draws=[(1.0, 0)] * 6, change=False)  # the last entry admitted, not recorded
@example(where="save", fail_at=1, draws=[(1.0, 0)] * 6, change=True)  # review 1: no outcome saved, holdout changed
@example(where="add", fail_at=1, draws=[(1.0, 0)] * 6, change=True)
def test_an_interrupted_measure_resumes_to_the_records_of_an_uninterrupted_one(snap, screened, where, fail_at, draws,
                                                                              change):
    """Interrupted at any simulation, just after the pool add or the admission of an entry, or just before the run
    records an outcome, then measured again: the outcomes and pool entries of a measure never stopped, each entry
    once, and a third measure runs nothing. With ``change``, a resume on another holdout comes first and is refused
    before anything runs, even when no outcome was saved yet: the run was bound to its holdout before any pool
    write."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        hold = long_holdout(snap)
        ref = copy_run(snap, screened, Path(tmp) / "ref")
        freeze(ref)
        mp.setattr(SearchSnapshot, "simulate", fake(_outcomes(ref, draws)))
        ref_pool = Pool(Path(tmp) / "ref" / "pool")
        want = [r.to_dict() for r in measure(ref, hold, ref_pool)]

        root = Path(tmp) / "run"
        state = copy_run(snap, screened, root)
        freeze(state)
        pool = Pool(root / "pool")
        count = [0]

        def after(real):  # the real call, then the interruption
            def wrapped(*a, **k):
                out = real(*a, **k)
                count[0] += 1
                if count[0] == fail_at:
                    raise RuntimeError("interrupted")
                return out
            return wrapped

        def before(real):
            def wrapped(*a, **k):
                count[0] += 1
                if count[0] == fail_at:
                    raise RuntimeError("interrupted")
                return real(*a, **k)
            return wrapped

        with pytest.MonkeyPatch.context() as cut:
            if where == "simulate":
                cut.setattr(SearchSnapshot, "simulate", fake(_outcomes(state, draws), fail_at=fail_at))
            elif where == "add":
                cut.setattr(Pool, "add_candidate", after(Pool.add_candidate))
            elif where == "admit":
                cut.setattr(ho, "admit", after(pool_admission.admit))
            else:
                cut.setattr(RunState, "save_holdout", before(RunState.save_holdout))
            try:
                measure(state, hold, pool)
            except RuntimeError:
                pass
        resumed = RunState.open(_config(snap), root=root / "runs")
        if change:
            rows, saved = _pool_rows(pool), resumed.holdout()
            other = replace(hold, holdout_inputs={**hold.holdout_inputs, "returns": "a rewritten 2024 file"})
            with pytest.MonkeyPatch.context() as cut:
                cut.setattr(SearchSnapshot, "simulate", no_sim)
                with pytest.raises(IncompatibleCheckpoint, match="another holdout"):
                    measure(resumed, other, pool)
            assert _pool_rows(pool) == rows and resumed.holdout() == saved
        assert [r.to_dict() for r in measure(resumed, hold, pool)] == want
        assert [r.to_dict() for r in results(resumed)] == want
        assert _pool_rows(pool) == _pool_rows(ref_pool) and len(pool.members(ALL)) == 6
        mp.setattr(SearchSnapshot, "simulate", no_sim)
        assert [r.to_dict() for r in measure(resumed, hold, pool)] == want


FOREIGN = ("candidate", "pooled", "rejected", "submitted")


def _foreign(pool: Pool, c: Candidate, status: str, dates: str, failing: bool) -> str:
    """A pool entry under ``c``'s expression and settings (the pool's dedup key ignores dates) written from other
    evidence: another run's card, another window's PnL and metrics, maybe a failing check; moved to ``status``."""
    s = c.settings if dates == "same" else replace(c.settings, startDate="2016-01-01", endDate="2021-12-31")
    days = pl.Series("date", [date(2016, 1, 4) + timedelta(days=i) for i in range(300)], dtype=pl.Date)
    pnl = pl.DataFrame({"date": days, "pnl": np.linspace(-1.0, 1.0, 300)})
    m = _metrics(1.0)
    report = CheckReport([CheckLine("sharpe", not failing, 1.0, 1.58, "Sharpe 1.000")], not failing,
                         MSG_SHARPE if failing else "")
    pid = pool.add_candidate(c.expression, s, "other evidence", ["returns"], "another-run/H1", pnl, pnl.head(3), m, m,
                             report, 2)
    path = {"candidate": (), "pooled": ("pooled",), "rejected": ("rejected",),
            "submitted": ("pooled", "handed_off", "brain_checked", "submitted")}[status]
    for st_ in path:
        pool.set_status(pid, st_)
    return pid


@PROPERTY
@given(at=st.integers(0, 5), status=st.sampled_from(FOREIGN), dates=st.sampled_from(("same", "other")),
       failing=st.booleans())
@example(at=0, status="candidate", dates="other", failing=True)  # review 2: a pending entry, earlier window, failing
def test_a_pool_entry_written_from_other_evidence_is_left_as_it_is(snap, screened, at, status, dates, failing):
    """The pool already holds a shortlisted alpha (same expression and settings, any dates) from other evidence, in
    any status: measuring leaves that entry exactly as it was and never admits it on its evidence, records it as
    existing, and every entry it does write holds the frozen evidence."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        state = copy_run(snap, screened, Path(tmp))
        sl = freeze(state)
        pool = Pool(Path(tmp) / "pool")
        foreign = _foreign(pool, sl.entries[at].candidate, status, dates, failing)
        kept = (pool.get(foreign), pool.pnl(foreign, "IS"), pool.pnl(foreign, "OS"))
        mp.setattr(SearchSnapshot, "simulate", fake())
        out = measure(state, long_holdout(snap), pool)
        assert [r.trial_key for r in out] == list(sl.keys)
        assert (out[at].existing, out[at].pool_id, out[at].admission) == (True, foreign, status)
        assert pool.get(foreign) == kept[0]  # status, correlation, metrics and checks untouched
        assert pool.pnl(foreign, "IS").equals(kept[1]) and pool.pnl(foreign, "OS").equals(kept[2])
        for r, e in zip(out, sl.entries):
            if r is out[at]:
                continue
            p = pool.get(r.pool_id)
            assert not r.existing and p.card_id == f"{RUN_ID}/H1" and p.status == r.admission
            assert p.is_metrics == e.screen.metrics and p.checks.lines == list(e.screen.lines)
        assert len(pool.members(ALL)) == 6
        mp.setattr(SearchSnapshot, "simulate", no_sim)
        assert measure(state, long_holdout(snap), pool) == out and pool.get(foreign) == kept[0]


KINDS = {"frozenset": frozenset, "set": set, "list": list, "tuple": tuple, "iterator": iter,
         "generator": lambda xs: (x for x in xs), "dict_keys": lambda xs: dict.fromkeys(xs).keys()}


@PROPERTY
@given(statuses=st.sets(st.sampled_from(sorted(DEFAULT_AGAINST))), kind=st.sampled_from(sorted(KINDS)))
@example(statuses=set(DEFAULT_AGAINST), kind="iterator")  # review 3: a one-shot iterator of the default statuses
def test_admission_is_the_same_for_any_collection_of_statuses(snap, screened, statuses, kind):
    """The statuses admission compares with, given as any collection or a one-shot iterable: the same outcomes and
    pool entries as a frozenset of them. With ``pooled`` among them, each window's later neutralization twin (the
    same selection PnL) is rejected as a copy."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setattr(SearchSnapshot, "simulate", fake())
        got = []
        for i, against in enumerate((frozenset(statuses), KINDS[kind](sorted(statuses)))):
            root = Path(tmp) / str(i)
            state = copy_run(snap, screened, root)
            freeze(state)
            pool = Pool(root / "pool")
            got.append(([r.to_dict() for r in measure(state, long_holdout(snap), pool, against=against)],
                        _pool_rows(pool)))
        assert got[0] == got[1]
        assert [r["admission"] for r in got[0][0]].count("rejected") == (3 if "pooled" in statuses else 0)
