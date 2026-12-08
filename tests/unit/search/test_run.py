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
    SHORTLIST,
    SearchPlan,
    crowding_prior,
    field_penalty,
    load_alpha_counts,
    prod_corr_failures,
    run_search,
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
from tests.unit.search.test_snapshot import build, load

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


class FakeProvider:
    """Answers each hypothesis from ``answers[hid][k]`` for revision k (read from the request's feedback, so a new
    instance after a resume answers the same); an exception in the list is raised. ``fail_from``: from that call on
    (counted per instance), raise ``ProviderLimit`` (a closed subscription) instead."""

    def __init__(self, answers=None, name: str = "fake", fail_from: int | None = None):
        self.answers, self.name, self.fail_from = answers or ANSWERS, name, fail_from
        self.requests: list = []

    def generate(self, request):
        self.requests.append(request)
        if self.fail_from is not None and len(self.requests) >= self.fail_from:
            raise ProviderLimit(self.name, "reported its usage limit")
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

    def __call__(self, snapshot, expr, settings=None, universe_override=None):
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


STOPS = ("limit", "stopped")  # provider log outcomes a stop adds: the limit a provider reported, the router's stop


def same_run(shortlist: dict) -> dict:
    """A frozen shortlist without what differs between a run stopped on a provider limit and one never stopped:
    its name and the provider log's count of limits and stops."""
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
    return {"trials": trials, "generations": gens, "calls": calls, "shortlist": same_run(state.record(SHORTLIST))}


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
    from alphalab.brain.pool.registry import Pool
    pool = Pool(tmp_path / "pool")
    pnl = sim(2.0).pnl
    failed, passed = add_member(pool, pnl, status="submitted"), add_member(pool, pnl.head(300), status="submitted")
    pool.record_feedback(failed, "A1", 1.5, 1.1, 0.2, None, False, "manual")
    pool.record_feedback(passed, "A2", 1.5, 1.1, 0.2, None, True, "manual")
    assert prod_corr_failures(pool) == [(None, ("syn_a",))]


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
        state.finish(records={"shortlist": {"selected": []}})
    assert state.record("shortlist") is None and state.status == "running"  # neither the record nor the close
    state.complete(t.key, {"sharpe": 1.0})
    state.finish(records={"shortlist": {"selected": []}})
    assert state.status == "finished" and state.record("shortlist") == {"selected": []}
    with pytest.raises(RunClosed):
        state.save_record("late", {})
    again = RunState.resume("records-test", tmp_path)
    assert again.config == state.config and again.record("plan") == {"a": 1}
    with pytest.raises(FileNotFoundError):
        RunState.resume("no-such-run", tmp_path)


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
    assert state.record(SHORTLIST) == r and SearchPlan.from_dict(state.record(PLAN)) == plan_for()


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


def test_an_open_provider_that_failed_leaves_the_run_stopped_and_a_resume_asks_again(snap, tmp_path, fake_sim):
    flaky = FakeProvider({**ANSWERS, "H2": [ProviderError("fake", "gave no answer")]})
    state, out = run(snap, tmp_path, flaky)
    assert out.status == "stopped" and "H2" in out.reason and state.status == "stopped"
    assert state.record(SHORTLIST) is None
    again = run_search(RunState.open(state.config, tmp_path), snap, router(FakeProvider()), plan_for())
    assert again.status == "finished" and [s["hypothesis_id"] for s in again.shortlist] == ["H1", "H2"]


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
    assert state.record(SHORTLIST)["empty"] is True


# -- stops and resumes: the same records as a run never stopped -----------------------------------------------------


def _reference(snap) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, pytest.MonkeyPatch.context() as mp:
        s = Sim()
        mp.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
        state, _ = run(snap, Path(tmp))
        return records(state)


@pytest.fixture(scope="module")
def reference(snap):
    return _reference(snap)


@hyp_settings(PROPERTY, max_examples=12)
@given(stop_at=st.integers(1, 3 * 21), limit_at=st.one_of(st.none(), st.integers(1, 7)))
@example(stop_at=7, limit_at=None)  # Ctrl-C in H2's base screen
@example(stop_at=63, limit_at=4)  # the providers close before H2's revision, then Ctrl-C on the last simulation
def test_a_run_stopped_anywhere_and_resumed_ends_with_the_records_of_one_never_stopped(snap, reference, stop_at,
                                                                                       limit_at):
    """Ctrl-C on any simulation, and the providers reaching their limits before any call: each stop checkpoints the
    run, and resuming until it finishes gives the same trials (order, owners, results), generations, provider calls
    and frozen shortlist as the uninterrupted run. Budgets hold throughout."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, pytest.MonkeyPatch.context() as mp:
        root, s = Path(tmp), Sim(stop_at=stop_at)
        mp.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: s(self, *a, **k))
        provider = FakeProvider(fail_from=limit_at)
        stops = 0
        for _ in range(6):
            state = RunState.open(config(snap), root)
            try:
                out = run_search(state, snap, router(provider), plan_for())
            except KeyboardInterrupt:
                assert state.status == "stopped"
                stops += 1
                continue
            if out.status == "finished":
                break
            assert out.status == "stopped" and state.status == "stopped" and state.record(SHORTLIST) is None
            stops += 1
            provider = FakeProvider()  # the subscription reopened
        assert out.status == "finished" and stops >= 1
        got = records(state)
        assert got == reference
        assert state.spent <= state.config.budget
        assert all(v["charged"] <= v["cap"] for v in got["shortlist"]["hypotheses"].values())
        assert all(v["attempts"] <= MAX_REVISIONS + 1 for v in got["shortlist"]["hypotheses"].values())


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
    return json.loads(_row(root, run_id, "SELECT record FROM records WHERE name='shortlist'"))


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
    assert "interrupted: run cli-ctrl-c is checkpointed (4 of 60 trials charged)" in out
    assert _status(tmp_path / "runs", "cli-ctrl-c") == "stopped"
    assert _row(tmp_path / "runs", "cli-ctrl-c", "SELECT status FROM trials ORDER BY seq DESC") == "running"
    assert cli("--run-id", "cli-ctrl-c", "--resume") == 0
    assert _frozen(tmp_path / "runs", "cli-ctrl-c")["spent"] == 21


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
