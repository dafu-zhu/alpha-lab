"""One budgeted search run: the crowding prior, the plan, revisions within the trial cap and the run budget, stops and
resumes, the frozen shortlist (empty when nothing qualifies), and ``alab search run``.

Synthetic fixtures only: made-up citations, expressions and catalog counts, fake providers, and the four-security
synthetic snapshot of ``test_snapshot``. Most tests replace ``SearchSnapshot.simulate`` with a 120-name result whose
Sharpe depends only on the expression (``SHARPE``), so a candidate can qualify; the zero-survivor tests also run the
real simulator, where four securities fail BRAIN's weight test. No real CLI, provider or BRAIN call is made."""
from __future__ import annotations

import functools
import json
import re
import shlex
import shutil
import signal
import sqlite3
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab import cli as alab
from alphalab.search import cli as search_cli
from alphalab.brain.checks import load_config
from alphalab.brain.pool.registry import Pool
from alphalab.search import holdout as ho
from alphalab.search import run as search_run
from alphalab.search.generation import VariantGrid
from alphalab.search.providers import ProviderError, ProviderLimit, SubscriptionRouter
from alphalab.search.run import (
    BUDGET,
    CAP,
    CROWDING_BAND,
    MAX_REVISIONS,
    PLAN,
    QUALIFIED,
    REVISIONS_USED,
    REPORT,
    SearchPlan,
    crowding_prior,
    field_penalty,
    load_alpha_counts,
    prod_corr_failures,
    prod_corr_feedback,
    run_search,
    setup_records,
)
from alphalab.search.run_state import (
    Hypothesis,
    IncompatibleCheckpoint,
    RunClosed,
    RunConfig,
    RunState,
    RunStateError,
)
from alphalab.search.snapshot import SearchSnapshot
from alphalab.sim.settings import SimSettings
from tests.unit.search.test_screening import add_member, sim
from tests.unit.search.test_snapshot import DATA, SECS, build, load
from tests.unit.sim.conftest import put_field

SMALL = VariantGrid(windows=(5, 20, 60), decays=(0,), neutralizations=("MARKET", "INDUSTRY"))  # short dry runs
# Sharpe of the fake simulation by what the expression contains (first match), else WEAK
SHARPE = (("ts_mean(returns", 3.0), ("ts_rank(close", 3.0), ("ts_std_dev(returns", 2.6))
WEAK = 0.4
PROPERTY = hyp_settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow,
                                                                              HealthCheck.function_scoped_fixture])


def sharpe_of(expr: str) -> float:
    return next((s for key, s in SHARPE if key in expr), WEAK)


def answer(expression: str, window: int | None = 20, sign: int = 1) -> dict:
    return {"expression": expression, "window": window, "rationale": "Synthetic rationale.", "expected_sign": sign}


GOOD = answer("rank(ts_mean(returns, WINDOW))")
GOOD_2 = answer("rank(ts_rank(close, WINDOW))")
BAD = answer("rank(ts_delta(close, WINDOW))")
BAD_2 = answer("rank(ts_sum(close, WINDOW))")
BAD_3 = answer("rank(ts_max(close, WINDOW))")
BAD_4 = answer("rank(ts_min(close, WINDOW))")
BAD_5 = answer("rank(ts_av_diff(close, WINDOW))")
STD = answer("rank(ts_std_dev(returns, WINDOW))")
INVALID = answer("rank(ts_mean(nope, WINDOW))")  # reads a field outside the request: refused by the checks


def card(hid: str, fields=("returns",), **kw) -> Hypothesis:
    d = dict(hypothesis_id=hid, statement=f"Synthetic idea {hid}.", source=f"Doe and Roe (2001), card {hid}",
             rationale="Investors underreact to synthetic news.", expected_sign=1, horizon_days=20, fields=fields,
             family="price:synthetic", trial_cap=12)
    d.update(kw)
    return Hypothesis(**d)


CARDS = (card("H1"), card("H2", fields=("close",)), card("H3", fields=("close",)))
# H1 qualifies at once, H2 at its first revision, H3 never (four attempts, then no revisions left)
ANSWERS = {"H1": [GOOD], "H2": [BAD, GOOD_2], "H3": [BAD_2, BAD_3, BAD_4, BAD_5]}
BAD_R = answer("rank(ts_delta(returns, WINDOW))")
LATE = {**ANSWERS, "H1": [BAD_R, GOOD]}  # H1 needs a revision too, so its cap and the run budget can compete


class FakeProvider:
    """Answers each hypothesis from ``answers[hid][k]`` for revision k (read from the request's feedback, so a new
    instance after a resume answers the same); an exception in the list is raised. ``fail_from``: from that call on
    (counted per instance), raise ``ProviderLimit`` (a closed subscription) instead. ``error_at``: that call raises
    ``ProviderError`` (no answer from a provider still open, e.g. a timeout)."""

    def __init__(self, answers=None, name: str = "fake", fail_from: int | None = None, error_at: int | None = None):
        self.answers, self.name, self.fail_from, self.error_at = answers or ANSWERS, name, fail_from, error_at
        self.requests: list = []

    def generate(self, request):
        self.requests.append(request)
        if self.fail_from is not None and len(self.requests) >= self.fail_from:
            raise ProviderLimit(self.name, "reported its usage limit")
        if len(self.requests) == self.error_at:
            raise ProviderError(self.name, "gave no answer within 1 s")
        m = re.search(r"This is revision (\d+)", request.feedback)
        k = int(m.group(1)) if m else 0
        options = self.answers[request.hypothesis.hypothesis_id]
        a = options[min(k, len(options) - 1)]
        if isinstance(a, BaseException):
            raise a
        return a


def router(*providers) -> SubscriptionRouter:
    return SubscriptionRouter(providers or (FakeProvider(),))


@pytest.fixture(scope="module")
def snap(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    build(root)
    return load(root)


class Sim:
    """``SearchSnapshot.simulate`` standing in for the simulator: Sharpe from ``SHARPE``; the ``stop_at``-th call
    raises ``KeyboardInterrupt`` (Ctrl-C) and ``fail`` makes expressions containing it raise ``ValueError``."""

    def __init__(self, stop_at: int | None = None, fail: str | None = None, sharpe=sharpe_of):
        self.calls, self.stop_at, self.fail, self.sharpe = 0, stop_at, fail, sharpe

    def __call__(self, snapshot, expr, settings=None, universe_override=None, keep_weights=True):
        self.calls += 1
        if self.calls == self.stop_at:
            raise KeyboardInterrupt("synthetic interruption")
        if self.fail and self.fail in expr:
            raise ValueError("synthetic simulation failure")
        return _sim(self.sharpe(expr), settings or SimSettings(), len(expr))


@functools.lru_cache(maxsize=256)
def _sim(sharpe: float, settings: SimSettings, seed: int):
    return sim(sharpe, settings=settings, seed=seed)  # screening only reads it


@pytest.fixture
def fake_sim(monkeypatch):
    s = Sim()
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
    return s


def config(snap, run_id: str = "search-test", cards=CARDS, budget: int = 60) -> RunConfig:
    return RunConfig(run_id, snap.ref(), tuple(cards), snap.settings(), budget)


def plan_for(cards=CARDS, *, revisions: int = MAX_REVISIONS, variants: int = 3, **kw) -> SearchPlan:
    order, prior = crowding_prior(cards)
    return SearchPlan(order=order, revisions=revisions, variants=variants, grid=SMALL, prior=prior, **kw)


def run(snap, root: Path, provider=None, *, cards=CARDS, budget: int = 60, plan: SearchPlan | None = None, **kw):
    state = RunState.open(config(snap, cards=cards, budget=budget), root)
    out = run_search(state, snap, router(provider or FakeProvider()), plan or plan_for(cards), **kw)
    return state, out


# provider log outcomes a stop adds: the limit a provider reported, the router's stop, a call that got no answer
STOPS = ("limit", "stopped", "error")


def same_run(shortlist: dict) -> dict:
    """A frozen shortlist without what differs between a run stopped on the providers and one never stopped: its
    name and the provider log's count of limits, stops and unanswered calls."""
    out = {k: v for k, v in shortlist.items() if k not in ("run_id", "providers")}
    out["providers"] = {p: {o: n for o, n in c.items() if o not in STOPS} for p, c in shortlist["providers"].items()}
    out["providers"] = {p: c for p, c in out["providers"].items() if c}
    return out


def records(state: RunState) -> dict:
    """What a run recorded, without timestamps, limits and stops."""
    trials = [(t.seq, t.key, t.hypothesis_id, t.status, t.result, t.error) for t in state.trials()]
    gens = [(g["hypothesis_id"], g["attempt"], g["provider"], g["record"]) for g in state.generations()]
    calls = [(c["hypothesis_id"], c["attempt"], c["provider"], c["outcome"]) for c in state.provider_calls()
             if c["outcome"] not in STOPS]
    return {"trials": trials, "generations": gens, "calls": calls, "report": same_run(state.record(REPORT)),
            "shortlist": state.shortlist()}


# -- the crowding prior ---------------------------------------------------------------------------------------------


@PROPERTY
@given(n=st.integers(1, 8), seed=st.integers(0, 10_000))
def test_an_empty_history_keeps_the_given_order(n, seed):
    """No catalog counts and no BRAIN feedback (an empty history): every penalty is zero and the order is the
    order the hypotheses were given in, whatever they are."""
    import random
    ids = [f"H{i}" for i in random.Random(seed).sample(range(100), n)]
    cards = [card(h, fields=("returns", "close")[: 1 + i % 2]) for i, h in enumerate(ids)]
    for counts, failures in (({}, []), (None, ())):
        order, prior = crowding_prior(cards, counts, failures)
        assert order == tuple(ids)
        assert all(p["penalty"] == 0 and p["prod_corr_failures"] == 0 for p in prior.values())
        assert all(set(p["alpha_counts"].values()) == {None} for p in prior.values())


def test_the_prior_prefers_fields_in_the_band_and_down_weights_production_correlation_failures():
    cards = [card("crowded", fields=("close",)), card("unproven", fields=("open",)), card("fine", fields=("returns",)),
             card("unknown", fields=("vwap",)), card("failed", fields=("volume",))]
    counts = {"close": 7300, "open": 5, "returns": 600, "volume": 300}
    order, prior = crowding_prior(cards, counts, [("other-card", ("volume",))])
    assert prior["fine"]["penalty"] == prior["unknown"]["penalty"] == 0  # in the band, and no count at all
    assert prior["crowded"]["field_penalty"] == pytest.approx(round(3.863323 - 3.0, 6))  # log10(7300) - log10(1000)
    assert prior["unproven"]["field_penalty"] == pytest.approx(round(1.698970 - 0.698970, 6))  # log10(50) - log10(5)
    assert prior["failed"]["prod_corr_failures"] == 1 and prior["failed"]["penalty"] == 1.0
    assert order == ("fine", "unknown", "crowded", "unproven", "failed")
    by_card, _ = crowding_prior(cards, {}, [("fine", ("anything",))])  # the card id matches too
    assert by_card[-1] == "fine"


@PROPERTY
@given(counts=st.lists(st.one_of(st.none(), st.integers(0, 100_000)), min_size=1, max_size=6),
       failures=st.lists(st.integers(0, 5), min_size=1, max_size=6))
def test_the_prior_is_a_stable_sort_by_penalty(counts, failures):
    """The order is every hypothesis once, by penalty then given position; a field's cost is zero exactly inside
    the band; one more failure never moves a hypothesis earlier."""
    n = min(len(counts), len(failures))
    cards = [card(f"H{i}", fields=(f"f{i}",)) for i in range(n)]
    alpha = {f"f{i}": c for i, c in enumerate(counts[:n]) if c is not None}
    failed = [(f"H{i}", ("x",)) for i in range(n) for _ in range(failures[i])]
    order, prior = crowding_prior(cards, alpha, failed)
    assert sorted(order) == sorted(p for p in prior) and len(order) == n
    keys = [(prior[h]["penalty"], prior[h]["position"]) for h in order]
    assert keys == sorted(keys)
    for i in range(n):
        c = alpha.get(f"f{i}")
        assert (field_penalty(c) == 0) == (c is None or CROWDING_BAND[0] <= c <= CROWDING_BAND[1])
    worse, _ = crowding_prior(cards, alpha, [*failed, ("H0", ("x",))])
    assert worse.index("H0") >= order.index("H0")


def test_alpha_counts_and_production_correlation_failures_are_read_from_private_artifacts(tmp_path, snap):
    catalog = tmp_path / "fields.csv"
    catalog.write_text("id,description,type,alphaCount\nreturns,Daily returns,MATRIX,600\nclose,Close,MATRIX,\n"
                       "open,Open,MATRIX,12.0\n", encoding="utf-8")
    assert load_alpha_counts(catalog) == {"returns": 600, "open": 12}
    (tmp_path / "bad.csv").write_text("id,description\nreturns,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="alphaCount"):
        load_alpha_counts(tmp_path / "bad.csv")
    pool = Pool(tmp_path / "pool")
    pnl = sim(2.0).pnl
    failed, passed = add_member(pool, pnl, status="submitted"), add_member(pool, pnl.head(300), status="submitted")
    pool.record_feedback(failed, "A1", 1.5, 1.1, 0.2, None, False, "manual")
    pool.record_feedback(passed, "A2", 1.5, 1.1, 0.2, None, True, "manual")
    assert prod_corr_failures(pool) == [(None, ("syn_a",))]
    # each failure is kept with when its feedback was recorded: BRAIN's correlation period ends no later
    [fb] = prod_corr_feedback(pool)
    assert (fb["pool_id"], fb["card_id"], fb["fields"]) == (failed, None, ["syn_a"])
    assert fb["recorded_at"] == pool.get(failed).feedback["recorded_at"]


# -- the plan and the records --------------------------------------------------------------------------------------


def test_a_plan_round_trips_and_refuses_what_the_spec_does_not_allow():
    plan = plan_for(operators=("rank", "ts_mean"), extra_fields=("industry",), pool=True)
    assert SearchPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    for bad in (dict(revisions=4), dict(revisions=-1), dict(variants=0), dict(variants=25), dict(order=("H1", "H1"))):
        with pytest.raises(ValueError):
            replace(plan, **bad)
    with pytest.raises(ValueError, match="the plan orders"):
        replace(plan, order=("H1", "H2")).check(RunConfig("x", config_ref(), CARDS, SimSettings(), 5))


def config_ref():
    from alphalab.search.run_state import SnapshotRef
    return SnapshotRef("synthetic", {"returns": "a", "close": "b"})


def test_records_are_written_once_and_the_shortlist_only_with_the_close(tmp_path):
    state = RunState.open(RunConfig("records-test", config_ref(), CARDS, SimSettings(), 5), tmp_path)
    assert state.save_record("plan", {"a": 1}) and not state.save_record("plan", {"a": 1})
    with pytest.raises(RunStateError, match="other contents"):
        state.save_record("plan", {"a": 2})
    t = state.claim("H1", "rank(returns)", SimSettings())
    with pytest.raises(RunStateError, match="running trials"):
        state.finish(records={"report": {"selected": []}}, shortlist={"candidates": []})
    # neither the record, the shortlist nor the close
    assert state.record("report") is None and state.shortlist() is None and state.status == "running"
    state.complete(t.key, {"sharpe": 1.0})
    state.finish(records={"report": {"selected": []}}, shortlist={"candidates": []})
    assert state.status == "finished" and state.record("report") == {"selected": []}
    assert state.shortlist() == {"candidates": []}
    with pytest.raises(RunClosed):
        state.save_record("late", {})
    again = RunState.resume("records-test", tmp_path)
    assert again.config == state.config and again.record("plan") == {"a": 1}
    with pytest.raises(FileNotFoundError):
        RunState.resume("no-such-run", tmp_path)


def test_a_run_is_created_with_its_setup_records_or_not_at_all(tmp_path, monkeypatch):
    """``RunState.open(..., records=...)``: the run and its records land in one transaction. An interruption while
    they are written leaves no run to resume (and a fresh start works); a reopened run must hold the same records."""
    cfg = RunConfig("setup-test", config_ref(), CARDS, SimSettings(), 5)
    put = RunState._put_record

    def interrupted(*a):
        raise KeyboardInterrupt("synthetic interruption")

    monkeypatch.setattr(RunState, "_put_record", staticmethod(interrupted))
    with pytest.raises(KeyboardInterrupt):
        RunState.open(cfg, tmp_path, records={"plan": {"a": 1}, "screening": {"b": 2}})
    with pytest.raises(FileNotFoundError, match="no configuration"):
        RunState.resume("setup-test", tmp_path)  # no run without its plan
    monkeypatch.setattr(RunState, "_put_record", staticmethod(put))
    state = RunState.open(cfg, tmp_path, records={"plan": {"a": 1}, "screening": {"b": 2}})
    assert (state.record("plan"), state.record("screening")) == ({"a": 1}, {"b": 2})
    assert RunState.open(cfg, tmp_path, records={"plan": {"a": 1}}).resumes == 1  # the same records: reopened
    with pytest.raises(IncompatibleCheckpoint, match="set up with another plan"):
        RunState.open(cfg, tmp_path, records={"plan": {"a": 2}})
    assert state.save_records({"x": {"c": 3}, "y": {"d": 4}}) and not state.save_records({"x": {"c": 3}})
    with pytest.raises(RunStateError, match="other contents"):  # all of them or none
        state.save_records({"z": {"e": 5}, "x": {"c": 4}})
    assert state.record("z") is None


# -- the loop --------------------------------------------------------------------------------------------------------


def test_a_run_screens_revises_from_the_local_failure_and_freezes_one_candidate_per_qualified_hypothesis(
        snap, tmp_path, fake_sim):
    provider = FakeProvider()
    state, out = run(snap, tmp_path, provider)
    assert out.status == "finished" and state.status == "finished"
    r = out.report
    hyps = r["hypotheses"]
    assert {h: (v["outcome"], v["attempts"], v["revisions"]) for h, v in hyps.items()} == {
        "H1": (QUALIFIED, 1, 0), "H2": (QUALIFIED, 2, 1), "H3": (REVISIONS_USED, 4, 3)}
    assert [s["hypothesis_id"] for s in out.shortlist] == ["H1", "H2"] and not r["empty"] and r["reason"] == ""
    for s in out.shortlist:  # attribution travels with each selected candidate
        c = next(x for x in CARDS if x.hypothesis_id == s["hypothesis_id"])
        assert s["attribution"] == c.source and s["provider"] == "fake" and s["rationale"] == "Synthetic rationale."
        assert s["metrics"]["sharpe"] > 2 and s["eligible_variants"] == 3  # base and both windows clear
    assert out.shortlist[1]["attempt"] == 1  # H2's revision
    # rounds: every base first, then the revisions; each revision carries the last attempt's local failure
    asked = [(q.hypothesis.hypothesis_id, q.feedback) for q in provider.requests]
    assert [h for h, _ in asked] == ["H1", "H2", "H3", "H2", "H3", "H3", "H3"]
    h2_revision = asked[3][1]
    assert h2_revision.startswith("This is revision 1 of at most 3")
    assert BAD["expression"] in h2_revision and "Improve Sharpe." in h2_revision and "ladder" in h2_revision
    assert "Suggested change: The Sharpe is too low" in h2_revision
    h3_last = asked[-1][1]
    assert all(a["expression"] in h3_last for a in (BAD_2, BAD_3, BAD_4))  # every template tried so far
    # attempts and outcomes are counted; budgets hold
    assert r["spent"] == state.spent == 3 * 7 and r["trials"] == {"done": 21}
    assert [a["first_failures"] for a in hyps["H3"]["detail"]] == [{"ladder": 3}] * 4
    assert r["providers"] == {"fake": {"accepted": 7}}
    assert state.record(REPORT) == r and SearchPlan.from_dict(state.record(PLAN)) == plan_for()


def test_a_template_another_hypothesis_screened_costs_nothing_and_still_prompts_a_revision(snap, tmp_path,
                                                                                          fake_sim):
    provider = FakeProvider({**ANSWERS, "H3": [BAD, BAD_2, BAD_3, BAD_4]})  # H3's base is H2's
    state, out = run(snap, tmp_path, provider)
    first = out.report["hypotheses"]["H3"]["detail"][0]
    assert (first["screened"], first["shared"], first["eligible"], first["first_failures"]) == (3, 3, 0, {"ladder": 3})
    assert out.report["hypotheses"]["H3"]["charged"] == 9  # three revisions of 3; the base was H2's trials
    h3_revision = next(q.feedback for q in provider.requests if q.hypothesis.hypothesis_id == "H3" and q.feedback)
    assert "in 3 variant(s); none qualified" in h3_revision and "Improve Sharpe." in h3_revision


def test_a_finished_run_returns_its_frozen_shortlist_without_asking_or_simulating(snap, tmp_path, fake_sim,
                                                                                   monkeypatch):
    state, out = run(snap, tmp_path)
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda *a, **k: pytest.fail("simulated again"))
    nobody = FakeProvider(answers={})
    again = run_search(RunState.open(state.config, tmp_path), snap, router(nobody), plan_for())
    assert again.report == out.report and not nobody.requests


def test_a_refused_answer_uses_up_its_attempt_and_the_next_request_carries_the_refusal(snap, tmp_path, fake_sim):
    provider = FakeProvider({"H1": [INVALID, GOOD]})
    state, out = run(snap, tmp_path, provider, cards=(card("H1"),))
    h = out.report["hypotheses"]["H1"]
    assert (h["outcome"], h["attempts"], h["refused"]) == (QUALIFIED, 2, 1)
    assert [a["status"] for a in h["detail"]] == ["refused", "screened"]
    feedback = provider.requests[1].feedback
    assert "refused by the local checks" in feedback and "nope" in feedback  # the checks' message, from the log
    assert [g["attempt"] for g in state.generations()] == [1] and out.shortlist[0]["attempt"] == 1


def test_the_run_budget_stops_every_hypothesis_and_still_freezes(snap, tmp_path, fake_sim):
    provider = FakeProvider()
    state, out = run(snap, tmp_path, provider, budget=5)
    assert state.spent == 5 and out.status == "finished"
    hyps = out.report["hypotheses"]
    assert hyps["H1"]["outcome"] == QUALIFIED and hyps["H2"]["outcome"] == hyps["H3"]["outcome"] == BUDGET
    assert [q.hypothesis.hypothesis_id for q in provider.requests] == ["H1", "H2"]  # H3 is never asked
    assert hyps["H2"]["detail"][0]["screened"] == 2  # its third candidate found the budget spent


def test_the_trial_cap_ends_a_hypothesis_before_its_revisions(snap, tmp_path, fake_sim):
    cards = (card("H3", fields=("close",), trial_cap=5),)
    provider = FakeProvider()
    state, out = run(snap, tmp_path, provider, cards=cards)
    h = out.report["hypotheses"]["H3"]
    assert (h["outcome"], h["charged"], h["cap"], h["attempts"]) == (CAP, 5, 5, 2)
    assert [len(g["record"]["candidates"]) for g in state.generations()] == [3, 2]  # the second fits the cap


def test_a_candidate_whose_simulation_fails_is_recorded_and_the_run_goes_on(snap, tmp_path, monkeypatch):
    s = Sim(fail="ts_delta")
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
    state, out = run(snap, tmp_path, cards=CARDS[:2])
    failed = [t for t in state.trials() if t.status == "failed"]
    assert len(failed) == 3 and all("synthetic simulation failure" in t.error for t in failed)
    assert out.status == "finished" and out.report["hypotheses"]["H2"]["outcome"] == QUALIFIED
    assert out.report["hypotheses"]["H2"]["detail"][0]["first_failures"] == {"screen_failed": 3}


def test_an_error_outside_the_simulation_propagates_and_fails_no_trial(snap, tmp_path, monkeypatch, fake_sim):
    """Only the candidate's own simulation can fail its trial: an error in the checks around it (here the screen's
    evaluation) propagates, and the trial an interruption left running stays running for the next resume."""
    fake_sim.stop_at = 2
    with pytest.raises(KeyboardInterrupt):
        run(snap, tmp_path, cards=CARDS[:1])
    fake_sim.stop_at = None
    import alphalab.search.screening as screening
    monkeypatch.setattr(screening, "evaluate", lambda *a, **k: (_ for _ in ()).throw(ValueError("synthetic check")))
    state = RunState.open(config(snap, cards=CARDS[:1]), tmp_path)
    with pytest.raises(ValueError, match="synthetic check"):
        run_search(state, snap, router(), plan_for(CARDS[:1]))
    assert [t.status for t in state.trials()] == ["running"]


def test_an_open_provider_that_failed_stops_the_run_at_that_attempt_and_a_resume_asks_it_first(snap, tmp_path,
                                                                                                 fake_sim):
    """No answer while a provider is still open (a timeout): the run stops there, so no later hypothesis spends
    the budget in its place, and a resume asks for that attempt before anything else."""
    flaky = FakeProvider({**ANSWERS, "H2": [ProviderError("fake", "gave no answer")]})
    state, out = run(snap, tmp_path, flaky, budget=6)
    assert out.status == "stopped" and "H2 (attempt 0)" in out.reason and state.status == "stopped"
    assert [q.hypothesis.hypothesis_id for q in flaky.requests] == ["H1", "H2"]  # H3 is not asked in its place
    assert state.record(REPORT) is None and state.shortlist() is None and state.spent == 3  # H1's; 3 left
    again = FakeProvider()
    out = run_search(RunState.open(state.config, tmp_path), snap, router(again), plan_for())
    assert again.requests[0].hypothesis.hypothesis_id == "H2" and out.status == "finished"
    assert out.report["hypotheses"]["H2"]["charged"] == 3 and out.report["hypotheses"]["H3"]["outcome"] == BUDGET


def test_a_run_reopened_with_another_plan_or_pool_setup_is_refused(snap, tmp_path, fake_sim):
    state, _ = run(snap, tmp_path, cards=CARDS[:1])
    with pytest.raises(IncompatibleCheckpoint, match="planned differently"):
        run_search(RunState.open(state.config, tmp_path), snap, router(), plan_for(CARDS[:1], revisions=1))
    with pytest.raises(ValueError, match="without the factor pool"):
        run_search(RunState.open(state.config, tmp_path), snap, router(), plan_for(CARDS[:1]), pool=object())


def test_an_empty_shortlist_says_why_on_the_real_simulator(snap, tmp_path):
    """Zero survivors on the synthetic snapshot as it is: four securities fail BRAIN's weight test everywhere."""
    state, out = run(snap, tmp_path, FakeProvider({"H1": [GOOD, STD], "H2": [BAD, BAD_2]}), cards=CARDS[:2],
                     plan=plan_for(CARDS[:2], revisions=1, variants=2))
    r = out.report
    assert out.status == "finished" and r["empty"] and out.shortlist == [] and r["selected"] == []
    assert r["reason"] == "no candidate passed every check and gate: 8 of 8 declared candidate(s) screened; " \
                          "first failures: weight 8"
    assert {h["outcome"] for h in r["hypotheses"].values()} == {REVISIONS_USED}
    assert state.record(REPORT)["empty"] is True and state.shortlist()["candidates"] == []


@pytest.mark.parametrize("survivors", [True, False])
def test_the_held_out_step_measures_exactly_the_shortlist_the_search_froze(snap, tmp_path, fake_sim, monkeypatch,
                                                                         survivors):
    """One shortlist: the search freezes it with the run's close, in the format ``holdout`` reads, and the held-out
    step measures those trial keys in that order (none when nothing qualified); ``holdout.freeze`` returns it as
    saved instead of freezing a ranking of its own."""
    if not survivors:
        fake_sim.sharpe = lambda expr: WEAK
    state, out = run(snap, tmp_path)
    frozen = ho.shortlist(state)
    assert frozen.run_id == state.config.run_id and frozen.snapshot_key == snap.ref().key()
    assert frozen.keys == tuple(s["trial_key"] for s in out.shortlist)
    assert [e.candidate.hypothesis_id for e in frozen.entries] == [s["hypothesis_id"] for s in out.shortlist]
    assert [e.rank for e in frozen.entries] == [s["rank"] for s in out.shortlist] ==         list(range(1, len(out.shortlist) + 1))
    assert [e.evidence["pool_rank"] for e in frozen.entries] == [s["pool_rank"] for s in out.shortlist]
    assert (frozen.entries == ()) == (not survivors) and (out.report["empty"] == (not survivors))
    assert ho.freeze(state) == frozen and ho.shortlist(state) == frozen  # nothing frozen of its own
    seen = []

    def measured(state, entry, snapshot, pool, against, key):
        seen.append(entry.trial_key)
        return ho.HoldoutResult(entry.rank, entry.trial_key, ho.HeldOut(None, None, None, None, 0, 0, None,
                                                                         "synthetic: not run"),
                                "P000001", "pooled", None, None, False, key)

    monkeypatch.setattr(ho, "_measure", measured)
    got = ho.measure(state, snap, Pool(tmp_path / "pool"))
    assert seen == list(frozen.keys) == [r.trial_key for r in got] == [s["trial_key"] for s in out.shortlist]


# -- stops and resumes: the same records as a run never stopped -----------------------------------------------------


def _searched(snap, root: Path, *, cards=CARDS, budget: int = 60, answers=None, stop_at: int | None = None,
              limit_at: int | None = None, error_at: int | None = None, pool=None, plan: SearchPlan | None = None,
              resume_pool=None) -> tuple[RunState, int]:
    """Run a search until it finishes: Ctrl-C on the ``stop_at``-th simulation, the providers closing from call
    ``limit_at`` or failing call ``error_at`` (of the first session's provider); each stop is followed by a resume
    (on ``resume_pool`` when given) with a provider that answers. Returns the finished run and how often it stopped."""
    s = Sim(stop_at=stop_at)
    plan = plan or plan_for(cards, pool=pool is not None)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
        provider = FakeProvider(answers, fail_from=limit_at, error_at=error_at)
        stops = 0
        for _ in range(8):
            state = RunState.open(config(snap, cards=cards, budget=budget), root)
            try:
                out = run_search(state, snap, router(provider), plan, pool=pool)
            except KeyboardInterrupt:
                assert state.status == "stopped"
            else:
                if out.status == "finished":
                    return state, stops
                assert out.status == "stopped" and state.status == "stopped" and state.record(REPORT) is None
                assert state.shortlist() is None
            stops += 1
            provider, pool = FakeProvider(answers), resume_pool or pool  # the subscription reopened
    raise AssertionError("the run did not finish")


@hyp_settings(PROPERTY, max_examples=25)
@given(budget=st.integers(1, 63), caps=st.tuples(*[st.integers(1, 12)] * 3), late=st.booleans(),
       stop_at=st.one_of(st.none(), st.integers(1, 63)), limit_at=st.one_of(st.none(), st.integers(1, 7)),
       error_at=st.one_of(st.none(), st.integers(1, 7)))
@example(budget=60, caps=(12, 12, 12), late=False, stop_at=7, limit_at=None, error_at=None)  # Ctrl-C in H2's base
@example(budget=60, caps=(12, 12, 12), late=False, stop_at=63, limit_at=4, error_at=None)  # limits, then Ctrl-C
# no answer for H1 while the provider is open: H2 must not spend the three trials in its place
@example(budget=3, caps=(12, 12, 12), late=False, stop_at=None, limit_at=None, error_at=1)
# H1 reaches its cap of two with one trial left: Ctrl-C on H2's first trial (simulations 7 to 9; each trial
# simulates three times) must not turn that into budget_spent on resume
@example(budget=3, caps=(2, 12, 12), late=True, stop_at=7, limit_at=None, error_at=None)
def test_a_run_stopped_anywhere_and_resumed_ends_with_the_records_of_one_never_stopped(snap, budget, caps, late,
                                                                                       stop_at, limit_at, error_at):
    """Ctrl-C on any simulation, the providers reaching their limits, and a provider still open giving no answer,
    under any run budget and trial caps (so they compete): each stop checkpoints the run, and resuming until it
    finishes gives the same trials (order, owners, results), generations, provider calls and frozen shortlist
    (every hypothesis's outcome included) as the run never stopped. Budgets hold throughout."""
    cards = tuple(replace(c, trial_cap=cap) for c, cap in zip(CARDS, caps))
    answers = LATE if late else ANSWERS
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        whole, _ = _searched(snap, Path(tmp) / "whole", cards=cards, budget=budget, answers=answers)
        state, _ = _searched(snap, Path(tmp) / "stopped", cards=cards, budget=budget, answers=answers,
                             stop_at=stop_at, limit_at=limit_at, error_at=error_at)
        got = records(state)
        assert got == records(whole)
        assert state.spent <= budget
        assert all(v["charged"] <= v["cap"] for v in got["report"]["hypotheses"].values())
        assert all(v["attempts"] <= MAX_REVISIONS + 1 for v in got["report"]["hypotheses"].values())


def _pool(root: Path, extra: int = 0, base_seed: int = 101):
    """A synthetic factor pool: one member whose IS PnL is unlike any candidate's, then ``extra`` members that copy
    the fake simulation of H1's base variants (window 20 and 60, the same length) with a far higher Sharpe, so a
    screen that compares with them fails H1's correlation line."""
    pool = Pool(root)
    add_member(pool, sim(2.0, seed=base_seed).pnl, sharpe=2.0)
    for i in range(extra):
        expr = GOOD["expression"].replace("WINDOW", ("20", "5")[i % 2])
        add_member(pool, _sim(sharpe_of(expr), SimSettings(), len(expr)).pnl, sharpe=50.0)
    return pool


CHANGED = ("other", "config", "config-no-pool")  # what a resume may not change: pool data, config (with or without)


@hyp_settings(PROPERTY, max_examples=12)
@given(stop_at=st.integers(1, 63), other=st.sampled_from(["grown", *CHANGED]))
@example(stop_at=1, other="grown")  # a stop before any completed screen, resumed on a pool that gained members
@example(stop_at=1, other="other")  # ... on a pool without the data the run was set up with
@example(stop_at=1, other="config")  # ... with another consultant-test config, with a pool
@example(stop_at=1, other="config-no-pool")  # ... and without one
def test_a_run_compares_with_the_screening_inputs_it_was_set_up_with_whenever_it_was_stopped(snap, stop_at, other):
    """The pool view and the consultant-test config are fixed when the run is set up, not at its first screen: a run
    stopped anywhere (before its first completed screen too) and resumed on a pool that only gained members since
    ends with the records of the run never stopped; one resumed on a pool without the data it was set up with, or
    with another config (with a pool or without), is refused before anything is asked or charged."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        if other == "grown":
            whole, _ = _searched(snap, root / "whole", pool=_pool(root / "pool-whole"))
            state, stops = _searched(snap, root / "stopped", pool=_pool(root / "pool"), stop_at=stop_at,
                                     resume_pool=_pool(root / "pool-grown", extra=2))
            assert stops == 1 and records(state) == records(whole)
            return
        with_pool = other != "config-no-pool"
        pool = _pool(root / "pool") if with_pool else None
        s = Sim(stop_at=stop_at)
        with pytest.MonkeyPatch.context() as mp, pytest.raises(KeyboardInterrupt):
            mp.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
            run(snap, root / "stopped", plan=plan_for(pool=with_pool), pool=pool)
        state = RunState.open(config(snap), root / "stopped")
        spent, asked = state.spent, FakeProvider()
        if other == "other":
            pool, cfg, match = _pool(root / "pool-other", base_seed=7), None, "set up against other pool data"
        else:
            cfg, match = {**load_config(), "synthetic_change": 1}, "config differs from the one run"
        with pytest.raises(IncompatibleCheckpoint, match=match):
            run_search(state, snap, router(asked), plan_for(pool=with_pool), pool=pool, cfg=cfg)
        assert state.spent == spent and not asked.requests and state.status == "stopped"


def test_the_pool_members_a_run_is_set_up_with_decide_its_screens(snap, tmp_path, fake_sim):
    """The members ``_pool`` adds do change the run when it is set up with them (so the property above bites)."""
    _, plain = run(snap, tmp_path / "plain", plan=plan_for(pool=True), pool=_pool(tmp_path / "p1"))
    _, crowded = run(snap, tmp_path / "crowded", plan=plan_for(pool=True), pool=_pool(tmp_path / "p2", extra=2))
    assert plain.report["hypotheses"]["H1"]["outcome"] == QUALIFIED
    assert crowded.report["hypotheses"]["H1"]["outcome"] != QUALIFIED
    assert crowded.report["hypotheses"]["H1"]["detail"][0]["first_failures"].get("correlation")


@hyp_settings(PROPERTY, max_examples=15)
@given(budget=st.integers(1, 30), cap=st.integers(1, 12), revisions=st.integers(0, MAX_REVISIONS),
       variants=st.integers(1, 6))
def test_no_run_charges_past_its_budget_a_hypothesis_past_its_cap_or_makes_more_attempts_than_allowed(
        snap, budget, cap, revisions, variants):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, pytest.MonkeyPatch.context() as mp:
        s = Sim()
        mp.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
        cards = tuple(replace(c, trial_cap=cap) for c in CARDS)
        provider = FakeProvider()
        state, out = run(snap, Path(tmp), provider, cards=cards, budget=budget,
                         plan=plan_for(cards, revisions=revisions, variants=variants))
        assert out.status == "finished" and state.spent <= budget
        for hid, h in out.report["hypotheses"].items():
            assert h["charged"] <= cap and 1 <= h["attempts"] or h["outcome"] == BUDGET
            assert h["attempts"] <= revisions + 1
            assert h["outcome"] in (QUALIFIED, BUDGET, CAP, REVISIONS_USED)
            assert sum(q.hypothesis.hypothesis_id == hid for q in provider.requests) == h["attempts"]
        assert all(len(g["record"]["candidates"]) <= variants for g in state.generations())
        assert [s["rank"] for s in out.shortlist] == list(range(1, len(out.shortlist) + 1))
        assert len({s["hypothesis_id"] for s in out.shortlist}) == len(out.shortlist)


# -- alab search run ---------------------------------------------------------------------------------------------------


@pytest.fixture
def cli_env(snap, tmp_path, monkeypatch, fake_sim):
    """``alab search run`` on the synthetic snapshot with a fake provider; returns a runner."""
    cards_file = tmp_path / "cards.yaml"
    cards_file.write_text(json.dumps([{k: v for k, v in c.to_dict().items() if k != "trial_cap"} for c in CARDS]),
                          encoding="utf-8")
    catalog = tmp_path / "fields.csv"  # synthetic counts: close is crowded, so the close cards go last
    catalog.write_text("id,description,type,alphaCount\nreturns,Daily returns,MATRIX,600\n"
                       "close,Daily close,MATRIX,9000\n", encoding="utf-8")
    seen = []
    monkeypatch.setattr(search_cli, "open_snapshot", lambda sid, expect=None: seen.append((sid, expect)) or snap)
    state = {"provider": FakeProvider()}
    monkeypatch.setattr(search_cli, "make_router", lambda names: router(state["provider"]))

    def cli(*argv, provider=None):
        if provider is not None:
            state["provider"] = provider
        return alab._run_subcommand(["search", "run", "--runs-root", str(tmp_path / "runs"), *argv])

    new = ("--snapshot", snap.snapshot_id, "--hypotheses", str(cards_file), "--catalog", str(catalog),
           "--budget", "60", "--trial-cap", "12", "--variants", "3", "--no-pool")
    return cli, new, seen


def _frozen(root: Path, run_id: str) -> dict:
    return json.loads(_row(root, run_id, "SELECT record FROM records WHERE name='report'"))


def _status(root: Path, run_id: str) -> str:
    """The run's status as recorded (reopening it would mark it running)."""
    return _row(root, run_id, "SELECT status FROM run")


def _row(root: Path, run_id: str, query: str):
    with sqlite3.connect(root / run_id / "run.db") as c:
        return c.execute(query).fetchone()[0]


def test_the_cli_runs_a_search_and_prints_the_frozen_shortlist(cli_env, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    cli, new, seen = cli_env
    assert cli("--run-id", "cli-normal", *new) == 0
    out = capsys.readouterr().out
    assert "cli-normal (snapshot hist-test" in out and ": finished; 21 of 60 trials charged (done 21)" in out
    assert "shortlist (frozen): 2 candidate(s), best first" in out
    assert re.search(r"1\. H1 attempt 0 variant \d \[fake\]", out) and "source: Doe and Roe (2001), card H1" in out
    assert out.index("  H1: qualified") < out.index("  H2: qualified") < out.index("  H3: revisions_used")
    frozen = _frozen(tmp_path / "runs", "cli-normal")
    assert frozen["order"] == ["H1", "H2", "H3"]  # returns in the band first; the crowded close cards keep order
    plan = SearchPlan.from_dict(RunState.resume("cli-normal", tmp_path / "runs").record(PLAN))
    assert plan.prior["H2"]["alpha_counts"] == {"close": 9000} and plan.inputs["alpha_counts"] == 2
    assert {f.field_id: f.description for f in plan.fields} == {"returns": "Daily returns", "close": "Daily close"}
    assert seen == [("hist-test", None)]
    # the same command again finds the run finished and prints the same shortlist
    assert cli("--run-id", "cli-normal", *new) == 0
    assert "shortlist (frozen): 2 candidate(s)" in capsys.readouterr().out


def test_the_cli_stops_and_resumes_to_the_same_shortlist(cli_env, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    cli, new, seen = cli_env
    assert cli("--run-id", "cli-whole", *new) == 0
    capsys.readouterr()
    assert cli("--run-id", "cli-stop", *new, provider=FakeProvider(fail_from=3)) == search_cli.EXIT_STOPPED
    out = capsys.readouterr().out
    assert "stopped: run cli-stop stopped: no provider can answer (fake)" in out
    assert "Resume with: alab search run --run-id cli-stop --resume" in out
    assert _status(tmp_path / "runs", "cli-stop") == "stopped"
    assert cli("--run-id", "cli-stop", "--resume", provider=FakeProvider()) == 0
    assert "shortlist (frozen): 2 candidate(s)" in capsys.readouterr().out
    snap_ref = RunState.resume("cli-stop", tmp_path / "runs").config.snapshot
    assert seen[-1] == ("hist-test", dict(snap_ref.inputs))  # a resume checks the snapshot did not change
    whole, stopped = _frozen(tmp_path / "runs", "cli-whole"), _frozen(tmp_path / "runs", "cli-stop")
    assert same_run(whole) == same_run(stopped)
    assert stopped["providers"] == {"fake": {"accepted": 7, "limit": 1}, "router": {"stopped": 1}}


def test_the_cli_checkpoints_an_interruption_and_resumes(cli_env, tmp_path, capsys, monkeypatch, fake_sim):
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    cli, new, _ = cli_env
    fake_sim.stop_at = 10
    assert cli("--run-id", "cli-ctrl-c", *new) == search_cli.EXIT_INTERRUPTED
    out = capsys.readouterr().out
    assert "interrupted: run cli-ctrl-c is checkpointed (4 of 60 trials charged; stopped)" in out
    assert _status(tmp_path / "runs", "cli-ctrl-c") == "stopped"
    assert _row(tmp_path / "runs", "cli-ctrl-c", "SELECT status FROM trials ORDER BY seq DESC") == "running"
    assert cli("--run-id", "cli-ctrl-c", "--resume") == 0
    assert _frozen(tmp_path / "runs", "cli-ctrl-c")["spent"] == 21


def _sigterm(*a, **k):
    """What SIGTERM does at this point: call the handler installed for it (only ``alab search run``'s raises)."""
    handler = signal.getsignal(signal.SIGTERM)
    assert callable(handler), "SIGTERM is not handled here"
    handler(signal.SIGTERM, None)


def _once(original, before: bool = True):
    """``original``, except that its first call is interrupted (Ctrl-C) before it runs, or after it returned."""
    calls = []

    def wrapper(*a, **k):
        calls.append(1)
        if len(calls) == 1 and before:
            raise KeyboardInterrupt("synthetic interruption")
        out = original(*a, **k)
        if len(calls) == 1:
            raise KeyboardInterrupt("synthetic interruption")
        return out
    return wrapper


NOTHING_SAVED = ("snapshot", "pool", "plan")  # interrupted before the run and its plan were committed
REOPEN = ("reopen-snapshot", "reopen-router")  # interrupted while a checkpointed run is reopened


@pytest.mark.parametrize("stage", [*NOTHING_SAVED, "opened", "router", "finish", "finished", *REOPEN])
def test_the_cli_interrupted_anywhere_says_what_to_do_and_that_works(cli_env, tmp_path, capsys, fake_sim, stage):
    """Ctrl-C or SIGTERM anywhere from the start of setup to the shortlist's freeze, on a new run or a resume: the
    CLI exits 130 and says what the records hold. Before the run and its plan are committed nothing is saved (start
    it again); from the commit on, the run is checkpointed and marked stopped, and the message gives the resume
    command with the run and pool folders. Following what it says, after the pool gained a member, ends with the
    shortlist of a run never interrupted."""
    cli, new, _ = cli_env
    pool_root = tmp_path / "pool"
    _pool(pool_root)
    new = (*new[:-1], "--pool-root", str(pool_root))  # with a factor pool, in a folder of its own
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(search_cli, "VariantGrid", lambda: SMALL)
        assert cli("--run-id", "cli-whole", *new) == 0
        argv = ("--run-id", "cli-stage", *new)
        if stage in REOPEN:  # a checkpoint to reopen: Ctrl-C on the tenth simulation of this run
            fake_sim.calls, fake_sim.stop_at = 0, 10
            assert cli(*argv) == search_cli.EXIT_INTERRUPTED
            fake_sim.stop_at, argv = None, ("--run-id", "cli-stage", "--resume", "--pool-root", str(pool_root))
        capsys.readouterr()
        if stage in ("snapshot", "reopen-snapshot"):  # SIGTERM while the snapshot loads
            mp.setattr(search_cli, "open_snapshot", _sigterm)
        elif stage == "pool":
            mp.setattr(search_cli, "open_pool", _once(search_cli.open_pool))
        elif stage == "plan":  # inside the transaction that creates the run with its plan
            mp.setattr(RunState, "_put_record", staticmethod(_once(RunState._put_record)))
        elif stage == "opened":  # right after that transaction committed
            mp.setattr(RunState, "open", _once(RunState.open, before=False))
        elif stage in ("router", "reopen-router"):
            mp.setattr(search_cli, "make_router", _once(search_cli.make_router))
        else:  # before the shortlist is frozen with the close, or right after
            mp.setattr(RunState, "finish", _once(RunState.finish, before=stage == "finish"))
        assert cli(*argv) == search_cli.EXIT_INTERRUPTED
    out = capsys.readouterr().out
    add_member(Pool(pool_root), sim(2.0, seed=202).pnl, sharpe=2.0)  # the pool gains a member meanwhile
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(search_cli, "VariantGrid", lambda: SMALL)
        if stage in NOTHING_SAVED:
            assert "interrupted while setting up run cli-stage: nothing was saved. Start it again with the same "                    "options." in out and "checkpointed" not in out
            assert cli("--run-id", "cli-stage", "--resume") == search_cli.EXIT_REFUSED  # nothing to resume
            capsys.readouterr()
            assert cli("--run-id", "cli-stage", *new) == 0
        else:
            status = "finished" if stage == "finished" else "stopped"
            assert f"interrupted: run cli-stage is checkpointed (" in out and f"; {status}); resume with: " in out
            assert _status(tmp_path / "runs", "cli-stage") == status
            command = shlex.split(out.split("resume with: ")[1].strip())
            assert command[:6] == ["alab", "search", "run", "--run-id", "cli-stage", "--resume"]
            assert command[command.index("--runs-root") + 1] == str(tmp_path / "runs")
            assert command[command.index("--pool-root") + 1] == str(pool_root)
            assert alab._run_subcommand(command[1:]) == 0  # the printed command, as printed
    assert same_run(_frozen(tmp_path / "runs", "cli-stage")) == same_run(_frozen(tmp_path / "runs", "cli-whole"))


def test_the_cli_refuses_to_resume_a_run_on_other_pool_data(cli_env, tmp_path, capsys, monkeypatch, fake_sim):
    """A run set up with one pool and stopped before its first screen cannot be resumed on another."""
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    cli, new, _ = cli_env
    _pool(tmp_path / "pool")
    _pool(tmp_path / "other", base_seed=7)
    new = (*new[:-1], "--pool-root", str(tmp_path / "pool"))
    fake_sim.stop_at = 1
    assert cli("--run-id", "cli-pool", *new) == search_cli.EXIT_INTERRUPTED
    fake_sim.stop_at = None
    capsys.readouterr()
    assert cli("--run-id", "cli-pool", "--resume", "--pool-root", str(tmp_path / "other")) == search_cli.EXIT_REFUSED
    assert "was set up against other pool data" in capsys.readouterr().out
    assert cli("--run-id", "cli-pool", "--resume", "--pool-root", str(tmp_path / "pool")) == 0


@pytest.fixture(scope="module")
def lakes(tmp_path_factory):
    """The synthetic lake as ``open_snapshot`` reads it for real: as built, with a selection-window input rebuilt
    (``changed``: a run recorded on the first no longer matches), and with an input gone (``unavailable``)."""
    base = tmp_path_factory.mktemp("lake")
    build(base)
    changed = shutil.copytree(base, base.parent / f"{base.name}-changed")
    put_field(changed, "returns", [(d, s, 0.002 * s) for d in DATA if d.year == 2023 for s in SECS])
    gone = shutil.copytree(base, base.parent / f"{base.name}-gone")
    for p in (gone / "features" / "split").glob("year=2015.*"):
        p.unlink()
    return {"base": base, "changed": changed, "unavailable": gone}


# how one ``alab search run`` ends: it finishes, Ctrl-C on a simulation, the providers close, a snapshot input changed
# or gone, other pool data, another consultant-test config, no router, an unexpected error loading the snapshot, or
# SIGTERM while it loads
ENDINGS = ("finish", "ctrl-c", "limit", "changed", "unavailable", "other-pool", "config", "router", "error",
           "sigterm")
_RUN_IDS = iter(range(10 ** 6))


@hyp_settings(PROPERTY, max_examples=15)
@given(steps=st.lists(st.tuples(st.sampled_from(ENDINGS), st.booleans(), st.integers(1, 63)), min_size=1,
                      max_size=3))
# Ctrl-C before the first screen completed, then a resume refused: a selection-window input rebuilt, or one gone
@example(steps=[("ctrl-c", False, 1), ("changed", True, 1)])
@example(steps=[("ctrl-c", False, 1), ("unavailable", True, 1)])
@example(steps=[("router", False, 1)])  # a new run whose router cannot be built: refused after the run was created
@example(steps=[("ctrl-c", False, 30), ("error", True, 1)])  # a resume failing while it loads the snapshot
def test_however_the_cli_ends_it_never_leaves_a_run_marked_running(lakes, tmp_path, steps):
    """Whatever ends a ``alab search run`` (new or ``--resume``), the run it opened is recorded ``finished`` (exactly
    when it exits 0 with the run done) or ``stopped``: never ``running``, which only a process at work may claim. A
    refused or failed command asks no provider and charges nothing, and the run resumes to the end afterwards."""
    runs, rid = tmp_path / "runs", f"cli-ends-{next(_RUN_IDS)}"
    pools = {"base": tmp_path / "pool", "other": tmp_path / "pool-other"}
    if not pools["base"].exists():
        _pool(pools["base"])
        _pool(pools["other"], base_seed=7)
    cards_file, catalog = tmp_path / "cards.json", tmp_path / "fields.csv"
    cards_file.write_text(json.dumps([{k: v for k, v in c.to_dict().items() if k != "trial_cap"} for c in CARDS]),
                          encoding="utf-8")
    catalog.write_text("id,description,type,alphaCount\nreturns,Daily returns,MATRIX,600\n", encoding="utf-8")
    db, setup = runs / rid / "run.db", None
    changed_cfg = {**load_config(), "synthetic_change": 1}

    def cli(ending: str, resume: bool, at: int) -> tuple[int | None, FakeProvider]:
        lake, pool, cfg = setup_of(ending)
        provider = FakeProvider(fail_from=1 + at % 7 if ending == "limit" else None)
        sim_ = Sim(stop_at=at if ending == "ctrl-c" else None)
        argv = ["search", "run", "--runs-root", str(runs), "--run-id", rid, "--pool-root", str(pool)]
        argv += ["--resume"] if resume else ["--snapshot", "hist-test", "--hypotheses", str(cards_file), "--catalog",
                                             str(catalog), "--budget", "60", "--trial-cap", "12", "--variants", "3"]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: sim_(self, *a, **k))
            mp.setattr(search_cli, "VariantGrid", lambda: SMALL)
            mp.setattr(search_run, "load_config", lambda: cfg if cfg is not None else load_config())
            if ending == "router":
                def no_router(names):
                    raise ValueError("synthetic: the provider CLIs cannot be started")
                mp.setattr(search_cli, "make_router", no_router)
            else:
                mp.setattr(search_cli, "make_router", lambda names: router(provider))
            if ending in ("error", "sigterm"):
                def failing(sid, expect=None):
                    if ending == "sigterm":
                        _sigterm()
                    raise OSError("synthetic: the lake mirror cannot be read")
                mp.setattr(search_cli, "open_snapshot", failing)
            else:
                mp.setattr(search_cli, "open_snapshot", lambda sid, expect=None: load(lake, sid, expect=expect))
            try:
                return alab._run_subcommand(argv), provider
            except OSError:
                if ending != "error":
                    raise
                return None, provider

    def setup_of(ending: str):
        lake = lakes[ending] if ending in ("changed", "unavailable") else lakes["base"]
        return lake, pools["other" if ending == "other-pool" else "base"], changed_cfg if ending == "config" else None

    for ending, resume, at in steps:
        existed = db.is_file()
        before = _status(runs, rid) if existed else None
        spent = _row(runs, rid, "SELECT COUNT(*) FROM trials") if existed else 0
        code, provider = cli(ending, resume, at)
        if not db.is_file():
            assert code != 0
            continue
        if not existed:
            setup = ending  # the run was created here, with this step's snapshot, pool and config
        after = _status(runs, rid)
        assert after != "running", f"{ending} (resume={resume}) left the run running"
        if code == 0 or before == "finished":
            assert after == "finished"
        else:
            assert after == "stopped"
        if code in (None, search_cli.EXIT_REFUSED):
            assert not provider.requests and _row(runs, rid, "SELECT COUNT(*) FROM trials") == spent
    # following up with the run's own inputs ends it
    end = setup or "finish"
    assert cli("finish" if end in ("ctrl-c", "limit", "router", "error", "sigterm") else end, db.is_file(), 1)[0] == 0
    assert _status(runs, rid) == "finished" and _frozen(runs, rid)["spent"] <= 60


def test_the_cli_reports_zero_survivors_clearly(cli_env, tmp_path, capsys, monkeypatch, fake_sim):
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    cli, new, _ = cli_env
    fake_sim.sharpe = lambda expr: WEAK
    assert cli("--run-id", "cli-none", *new) == 0
    out = capsys.readouterr().out
    assert "shortlist (frozen): empty. No candidate passed every check and gate: 21 of 21 declared candidate(s) " \
           "screened; first failures: ladder 21." in out
    assert _frozen(tmp_path / "runs", "cli-none")["selected"] == []


def test_the_cli_refuses_a_run_without_explicit_budgets_or_with_unknown_fields(cli_env, tmp_path, capsys):
    cli, new, _ = cli_env
    i = new.index("--budget")
    assert cli("--run-id", "cli-bad", *new[:i], *new[i + 4:]) == search_cli.EXIT_REFUSED
    assert "a new run needs --budget, --trial-cap" in capsys.readouterr().out
    assert cli("--run-id", "cli-bad", *new, "--extra-fields", "nope") == search_cli.EXIT_REFUSED
    assert "--extra-fields reads fields that are not search fields" in capsys.readouterr().out
    assert cli("--run-id", "cli-bad", *new[:-1], "--trial-cap", "30") == search_cli.EXIT_REFUSED
    assert cli("--run-id", "no-such-run", "--resume") == search_cli.EXIT_REFUSED
    assert "no run no-such-run" in capsys.readouterr().out
    assert not (tmp_path / "runs" / "cli-bad").exists()


def test_seed_ideas_bound_by_a_private_file_make_the_cards(cli_env, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    cli, new, _ = cli_env
    binding = tmp_path / "binding.yaml"
    binding.write_text("returns: returns\nclose: close\nvolume: volume\n", encoding="utf-8")
    i = new.index("--hypotheses")
    args = [*new[:i], "--binding", str(binding), *new[i + 2:]]
    provider = FakeProvider(answers={i: [GOOD] for i in ("jegadeesh1990-reversal", "jegadeesh-titman1993-momentum",
                                                         "ang2006-volatility", "amihud2002-illiquidity")})
    assert cli("--run-id", "cli-seeds", *args, "--revisions", "0", provider=provider) == 0
    out = capsys.readouterr().out
    assert "seed idea datar1998-turnover skipped: no snapshot field bound to shares_outstanding" in out
    frozen = _frozen(tmp_path / "runs", "cli-seeds")
    assert len(frozen["hypotheses"]) == 4 and frozen["order"][-1] == "amihud2002-illiquidity"  # it reads close
    assert all(s["attribution"].startswith(("Jegadeesh", "Ang", "Amihud")) for s in frozen["selected"])


def test_sigterm_is_turned_into_a_checkpointed_interruption():
    import signal
    with search_cli._sigterm_as_interrupt():
        handler = signal.getsignal(signal.SIGTERM)
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGTERM, None)
    assert signal.getsignal(signal.SIGTERM) is not handler
