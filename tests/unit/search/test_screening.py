"""Screening on the selection window: check lines and first failure, robustness gates, ranking, run records.

Synthetic fixtures only: made-up fields, expressions, citations and PnL. Three kinds of fixture the task asks for:
a failed check (``test_a_failed_check_*``, and every candidate of the four-security snapshot fails the weight test),
an unstable variant (``test_an_unstable_variant_*``) and an absent comparison (no pool, a pool too short to overlap,
no submitted alphas, a neighbour declared but not screened, no neighbour declared)."""
from __future__ import annotations

import json
import math
import random
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.brain.checks import (
    MSG_CORR,
    MSG_FITNESS,
    MSG_SHARPE,
    MSG_SHARPE_TURNOVER,
    MSG_SHARPE_TURNOVER_CORR,
    MSG_SUB,
    MSG_TURNOVER,
    MSG_WEIGHT,
    CheckLine,
    CheckReport,
    load_config,
)
from alphalab.brain.pool.export import score_of
from alphalab.brain.pool.registry import Pool
from alphalab.search.generation import Candidate, Generation, VariantGrid, expand
from alphalab.search.run_state import Hypothesis, IncompatibleCheckpoint, RunConfig, RunState, SnapshotRef
from alphalab.search.snapshot import SearchSnapshot
from alphalab.search.screening import (
    PLATEAU_SCALE,
    STAGES,
    Gate,
    ScreenResult,
    charged_trials,
    evaluate,
    neighbours,
    rank,
    screen,
    screen_generation,
    stage_of,
    years_gate,
)
from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings
from tests.unit.search.test_snapshot import build, load

CFG = load_config()
BOOK = Conventions().booksize
DAYS = [d for d in (date(2014, 1, 1) + timedelta(days=i) for i in range(3652)) if d.weekday() < 5]
YEARS = np.array([d.year for d in DAYS])
DAILY_SD = BOOK / 2 * 0.01
STATUS_OF = {None: {""}, "weight": {MSG_WEIGHT}, "correlation": {MSG_CORR},
             "ladder": {MSG_SHARPE, MSG_SHARPE_TURNOVER, MSG_SHARPE_TURNOVER_CORR}, "fitness": {MSG_FITNESS},
             "turnover": {MSG_TURNOVER}, "sub_universe": {MSG_SUB}}
PROPERTY = hyp_settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# -- synthetic selection-window simulations ---------------------------------------------------------------------


def _pnl(sharpe: float | dict[int, float], seed: int = 0) -> np.ndarray:
    """Daily PnL over 2014-2023 whose Sharpe in each calendar year is exactly ``sharpe`` (or ``sharpe[year]``)."""
    rng = np.random.default_rng(seed)
    out = np.empty(len(DAYS))
    for y in np.unique(YEARS):
        idx = YEARS == y
        z = rng.normal(size=int(idx.sum()))
        z = (z - z.mean()) / z.std(ddof=1)
        s = sharpe if not isinstance(sharpe, dict) else sharpe.get(int(y), 3.0)
        out[idx] = s * DAILY_SD / math.sqrt(250) + DAILY_SD * z
    return out


def sim(sharpe: float | dict[int, float] = 3.0, *, names: int = 120, turnover: float = 0.3, seed: int = 0,
        pnl: np.ndarray | None = None) -> SimResult:
    """A selection-window result: ``names`` equal-size positions, long and short, every day; ``turnover`` of the
    book traded each day."""
    p = _pnl(sharpe, seed) if pnl is None else pnl
    days = pl.Series("date", DAYS, dtype=pl.Date)
    w = np.tile(np.where(np.arange(names) % 2 == 0, 1.0, -1.0) * BOOK / names, (len(DAYS), 1))
    pnl_df = pl.DataFrame({"date": days, "pnl": p})
    return SimResult(
        dates=DAYS, weights=pl.DataFrame(w, schema=[str(i) for i in range(names)], orient="row").insert_column(0, days),
        pnl=pnl_df, pnl_extended=pnl_df, traded=pl.Series("traded", np.full(len(DAYS), turnover * BOOK)),
        long_count=pl.Series("long_count", np.full(len(DAYS), (names + 1) // 2)),
        short_count=pl.Series("short_count", np.full(len(DAYS), names // 2)),
        settings=SimSettings(), conventions=Conventions())


def _metrics(sharpe: float, fitness: float = 2.0) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.2, turnover=0.3, fitness=fitness, drawdown=0.05, margin_bps=10.0,
                   long_count=60.0, short_count=60.0, days=len(DAYS))


def subs(sharpe: float) -> dict[str, Metrics]:
    return {u: _metrics(sharpe) for u in CFG["sub_universes"]}


def _series(p: np.ndarray, n: int | None = None) -> pl.DataFrame:
    return pl.DataFrame({"date": pl.Series("date", DAYS[: n or len(DAYS)], dtype=pl.Date), "pnl": p[: n or len(p)]})


# -- one candidate --------------------------------------------------------------------------------------------------


def test_stages_cover_every_check_line_in_brains_status_order():
    lines = [ln.name for ln in evaluate(sim(), subs(3.0), 1, cfg=CFG).lines]
    assert lines == ["max_weight", "weight_count", "correlation", "sharpe", "ladder", "fitness", "turnover",
                     "sub_TOP1000", "sub_TOP500"]
    assert [stage_of(n) for n in lines] == ["weight", "weight", "correlation", "ladder", "ladder", "fitness",
                                            "turnover", "sub_universe", "sub_universe"]
    assert STAGES == ("weight", "correlation", "ladder", "fitness", "turnover", "sub_universe")
    with pytest.raises(ValueError, match="unknown check line"):
        stage_of("self_correlation")


def test_a_clean_candidate_passes_every_check_and_gate():
    r = evaluate(sim(3.0), subs(3.0), 1, cfg=CFG)
    assert r.checks_passed and r.first_failure is None and r.status == ""
    assert all(r.stages.values()) and r.sign.passed and r.years.passed and r.plateau.passed
    assert r.metrics.sharpe == pytest.approx(3.0, abs=0.01)
    assert [y for y, _ in r.yearly_sharpe] == list(range(2014, 2024))
    assert all(s == pytest.approx(3.0) for _, s in r.yearly_sharpe)


def test_a_failed_check_is_recorded_with_every_line_and_the_first_failure():
    r = evaluate(sim(3.0, turnover=0.8), subs(0.0), 1, cfg=CFG)  # turnover 80% and weak sub-universes
    assert r.first_failure == "turnover" and r.status == MSG_TURNOVER and not r.checks_passed
    assert r.stages == {"weight": True, "correlation": True, "ladder": True, "fitness": True, "turnover": False,
                        "sub_universe": False}
    failed = [ln.name for ln in r.lines if not ln.passed]
    assert failed == ["turnover", "sub_TOP1000", "sub_TOP500"]
    turnover = next(ln for ln in r.lines if ln.name == "turnover")
    assert turnover.value == pytest.approx(0.8) and "Turnover 80.00%" in turnover.message

    concentrated = evaluate(sim(3.0, names=6), subs(3.0), 1, cfg=CFG)  # 6 names: ~17% each
    assert concentrated.first_failure == "weight" and concentrated.status == MSG_WEIGHT
    assert concentrated.stages["ladder"] and concentrated.stages["fitness"]


def test_the_sign_gate_follows_the_expected_sign():
    up = evaluate(sim(3.0), subs(3.0), -1, cfg=CFG)  # the provider expected the expression to lose
    assert not up.sign.passed and up.checks_passed and "expected negative" in up.sign.message
    down = evaluate(sim(-3.0), subs(-3.0), -1, cfg=CFG)  # as expected: the sign holds, the ladder fails
    assert down.sign.passed and down.first_failure == "ladder" and down.status == MSG_SHARPE
    assert not evaluate(sim(-3.0), subs(-3.0), 1, cfg=CFG).sign.passed
    with pytest.raises(ValueError, match="expected_sign"):
        evaluate(sim(), subs(3.0), 0, cfg=CFG)


def test_the_years_gate_allows_one_weak_year_among_the_last_five():
    assert evaluate(sim({2021: -1.0}), subs(3.0), 1, cfg=CFG).years.passed
    assert evaluate(sim({2014: -1.0, 2015: -1.0, 2016: -1.0}), subs(3.0), 1, cfg=CFG).years.passed  # older years
    two = evaluate(sim({2019: -1.0, 2021: 0.0}), subs(3.0), 1, cfg=CFG).years
    assert not two.passed and "2 of 2019-2023" in two.message and "2019 -1.000" in two.message
    gap = years_gate([(2019, 1.0), (2020, 1.0), (2021, 1.0), (2023, -0.5)], 2023)  # 2022 has no sessions
    assert not gap.passed and "2022 no sessions" in gap.message
    assert years_gate([(2019, 1.0), (2020, 1.0), (2021, 1.0), (2022, float("nan")), (2023, 1.0)], 2023).passed


def test_the_plateau_bar_is_the_ladder_at_its_scale():
    near = evaluate(sim(2.1, turnover=0.35), subs(2.1), 1, cfg=CFG)  # 2.1 < 2.38 but > 0.85 x 2.38
    ladder = next(ln for ln in near.lines if ln.name == "ladder")
    assert ladder.passed and "pass at N=7" in ladder.message  # the full ladder passes later, at 2.06
    assert near.plateau.passed and "pass at N=2" in near.plateau.message
    assert near.plateau.cutoff == pytest.approx(PLATEAU_SCALE * 2.38)
    assert not evaluate(sim(1.5), subs(1.5), 1, cfg=CFG).plateau.passed  # below the unscaled FAIL bar 1.59


def test_pool_correlation_applies_only_with_an_overlapping_pool():
    p = _pnl(3.0)
    alone = evaluate(sim(pnl=p), subs(3.0), 1, cfg=CFG)  # absent comparison: no pool
    corr_line = next(ln for ln in alone.lines if ln.name == "correlation")
    assert alone.correlation is None and not alone.correlation_applies and alone.max_corr_submitted is None
    assert corr_line.passed and corr_line.value is None and "No pool yet" in corr_line.message

    short = evaluate(sim(pnl=p), subs(3.0), 1, others={"P000001": (_series(p, 200), 3.0)}, cfg=CFG)
    assert short.correlation is not None and short.correlation.max_corr is None  # 200 < 250 overlapping days
    assert not short.correlation_applies and short.checks_passed

    copy = evaluate(sim(pnl=p), subs(3.0), 1, others={"P000001": (_series(p), 3.0)},
                    submitted={"P000001": (_series(p), 3.0)}, cfg=CFG)
    assert copy.correlation_applies and copy.correlation.blocking == ["P000001"]
    assert copy.first_failure == "correlation" and copy.status == MSG_CORR
    assert copy.max_corr_submitted == pytest.approx(1.0)
    other = evaluate(sim(pnl=p), subs(3.0), 1, others={}, submitted={}, cfg=CFG)  # an empty pool
    assert other.correlation.max_corr is None and other.max_corr_submitted is None and other.checks_passed


def test_a_screen_round_trips_through_json():
    p = _pnl(3.0)
    for r in (evaluate(sim(pnl=p), subs(3.0), 1, cfg=CFG),
              evaluate(sim(pnl=p), subs(0.0), -1, others={"P000001": (_series(p), 3.0)}, cfg=CFG)):
        d = json.loads(json.dumps(r.to_dict()))
        assert ScreenResult.from_dict(d) == r
        assert d["first_failure"] == r.first_failure and d["stages"] == r.stages


@PROPERTY
@given(names=st.sampled_from((6, 120)), sharpe=st.floats(-1.0, 4.0), turnover=st.sampled_from((0.005, 0.2, 0.5, 0.8)),
       sub_factor=st.sampled_from((0.0, 0.5, 1.0)), pooled=st.sampled_from(("none", "copy", "unrelated")),
       seed=st.integers(0, 2**16))
@example(names=120, sharpe=3.0, turnover=0.8, sub_factor=0.0, pooled="none", seed=0)  # turnover before sub-universe
@example(names=120, sharpe=3.0, turnover=0.005, sub_factor=0.0, pooled="none", seed=0)
@example(names=120, sharpe=3.0, turnover=0.8, sub_factor=0.0, pooled="copy", seed=0)  # correlation first
@example(names=6, sharpe=3.0, turnover=0.8, sub_factor=0.0, pooled="copy", seed=0)  # weight first
@example(names=120, sharpe=1.0, turnover=0.8, sub_factor=0.0, pooled="none", seed=0)  # ladder first
def test_the_first_failure_names_the_check_brains_status_message_is_about(names, sharpe, turnover, sub_factor,
                                                                           pooled, seed):
    """Whatever passes or fails, ``first_failure`` is the stage BRAIN's status message speaks of, every stage
    holds exactly when its lines pass, and the checks pass exactly when nothing failed."""
    p = _pnl(sharpe, seed)
    others = {"none": None, "copy": {"P000001": (_series(p), sharpe)},
              "unrelated": {"P000001": (_series(_pnl(2.0, seed + 1)), 2.0)}}[pooled]
    r = evaluate(sim(pnl=p, names=names, turnover=turnover), subs(sub_factor * sharpe), 1, others=others, cfg=CFG)
    assert r.status in STATUS_OF[r.first_failure]
    assert (r.first_failure is None) == r.checks_passed == (r.status == "")
    for stage in STAGES:
        assert r.stages[stage] == all(ln.passed for ln in r.lines if stage_of(ln.name) == stage)


# -- ranking ---------------------------------------------------------------------------------------------------------


SNAP = SnapshotRef("synthetic-2026-12", {"syn_a": "etag-a", "syn_b": "etag-b"})
BASE = SimSettings(decay=0, neutralization="MARKET")
SMALL = VariantGrid(windows=(5, 20, 60), decays=(0,), neutralizations=("MARKET", "INDUSTRY"))


def _hyp(hid: str = "H1", **kw) -> Hypothesis:
    d = dict(hypothesis_id=hid, statement="Synthetic drift after large moves.",
             source="Doe and Roe (2001), Journal of Synthetic Finance 1(1)",
             rationale="Investors underreact to synthetic news.", expected_sign=1, horizon_days=20, fields=("syn_a",))
    d.update(kw)
    return Hypothesis(**d)


def gen(hid: str = "H1", attempt: int = 0, *, grid: VariantGrid = SMALL, template: str = "rank(ts_mean(syn_a, WINDOW))",
        window: int | None = 20, limit: int | None = None, snap: SnapshotRef = SNAP,
        settings: SimSettings = BASE) -> Generation:
    """A generation of ``template`` (nearest-first from window 20, decay 0, MARKET on the small grid: variants
    0 (20, MARKET), 1 (5, MARKET), 2 (60, MARKET), 3 (20, INDUSTRY), 4 (5, INDUSTRY), 5 (60, INDUSTRY))."""
    h = _hyp(hid)
    cands = tuple(Candidate(hid, attempt, i, e, w, s, k, "Synthetic rationale.", 1, 1, h.source, "fake")
                  for i, (e, w, s, k) in enumerate(expand(template, window, h, settings, snap, grid, limit)))
    return Generation(hid, attempt, "fake", template, window, "Synthetic rationale.", 1, grid, cands)


def res(sharpe: float = 3.0, fitness: float = 2.0, *, checks: bool = True, plateau: bool = True, sign: bool = True,
        years: bool = True, to_submitted: float | None = None) -> ScreenResult:
    """A recorded screen without a simulation."""
    lines = (CheckLine("sharpe", checks, sharpe, 1.58, f"Sharpe {sharpe:.3f}"),
             CheckLine("ladder", checks, sharpe, 2.38, "IS ladder"),
             CheckLine("fitness", True, fitness, 1.0, f"Fitness {fitness:.3f}"))
    return ScreenResult(_metrics(sharpe, fitness), subs(sharpe), lines, "" if checks else MSG_SHARPE, None,
                        to_submitted, CheckLine("ladder", plateau, sharpe, 0.85 * 2.38, "IS ladder at 0.85"),
                        tuple((y, sharpe) for y in range(2014, 2024)), Gate("sign", sign, "sign"),
                        Gate("years", years, "years"))


def _by_variant(ranked, hid="H1"):
    return {x.candidate.variant: x for x in ranked if x.candidate.hypothesis_id == hid}


def test_neighbours_are_the_adjacent_declared_window_and_neutralization_variants():
    g = gen()
    assert [(c.window, c.settings.neutralization) for c in g.candidates] == [
        (20, "MARKET"), (5, "MARKET"), (60, "MARKET"), (20, "INDUSTRY"), (5, "INDUSTRY"), (60, "INDUSTRY")]
    near = {c.variant: sorted((a, o.variant) for a, o in neighbours(c, g)) for c in g.candidates}
    assert near[0] == [("neutralization", 3), ("window", 1), ("window", 2)]
    assert near[1] == [("neutralization", 4), ("window", 0)]  # 5 and 60 are not adjacent
    assert near[5] == [("neutralization", 2), ("window", 3)]
    no_window = gen(template="rank(syn_a)", window=None)  # one candidate per neutralization: no window axis
    assert [(a, o.settings.neutralization) for a, o in neighbours(no_window.candidates[0], no_window)] == [
        ("neutralization", "INDUSTRY")]


def test_stable_candidates_rank_by_score_then_nearest_the_base():
    g = gen()
    ranked = rank([g], {c.trial_key: res() for c in g.candidates})
    assert [x.rank for x in ranked] == [1, 2, 3, 4, 5, 6]
    assert [x.candidate.variant for x in ranked] == [0, 1, 2, 3, 4, 5]  # equal scores: nearest the base first
    assert all(x.eligible and x.stability.passed and x.trial_count == 6 for x in ranked)
    assert ranked[0].score == pytest.approx(score_of(3.0, 2.0, 6, None))
    better = {c.trial_key: res(3.5 if c.variant == 4 else 3.0) for c in g.candidates}
    assert rank([g], better)[0].candidate.variant == 4


def test_an_unstable_variant_is_not_eligible():
    g = gen()
    results = {c.trial_key: res() for c in g.candidates}
    results[g.candidates[2].trial_key] = res(1.2, checks=False, plateau=False)  # window 60 is a cliff
    by = _by_variant(rank([g], results))
    assert not by[0].eligible and by[0].rank is None
    assert by[0].reasons == ("stability: window 60 below 0.85 x the IS ladder (Sharpe 1.200)",)
    assert [n.state for n in by[0].stability.neighbours if n.value == 60] == ["below"]
    assert not by[2].eligible and "sharpe: Sharpe 1.200" in by[2].reasons
    assert by[5].reasons == ("stability: neutralization MARKET below 0.85 x the IS ladder (Sharpe 1.200)",)
    assert by[1].eligible and by[3].eligible  # the variants not next to the cliff keep their place


def test_an_absent_neighbour_fails_stability():
    g = gen()
    results = {c.trial_key: res() for c in g.candidates if c.variant != 1}  # window 5 declared, never screened
    by = _by_variant(rank([g], results))
    assert by[1].reasons == ("not screened",) and by[1].result is None and by[1].score is None
    assert not by[0].eligible and by[0].reasons == ("stability: window 5 not screened",)
    assert by[4].reasons == ("stability: neutralization MARKET not screened",)  # variant 4 is window 5, INDUSTRY
    assert by[2].eligible and by[2].trial_count == 5


def test_a_candidate_without_a_declared_neighbour_is_not_eligible():
    g = gen(limit=1)  # only the base was declared: no comparison exists
    ranked = rank([g], {g.candidates[0].trial_key: res()})
    assert ranked[0].reasons == ("stability: no adjacent window or neutralization variant was declared",)


def test_failed_gates_and_checks_are_all_listed():
    g = gen()
    results = {c.trial_key: res() for c in g.candidates}
    results[g.candidates[0].trial_key] = res(sign=False, years=False)
    assert _by_variant(rank([g], results))[0].reasons == ("sign: sign", "years: years")


def test_trials_and_submitted_correlation_lower_the_score():
    g1, g2 = gen("H1"), gen("H2", template="rank(ts_mean(syn_b, WINDOW))")
    results = {c.trial_key: res() for g in (g1, g2) for c in g.candidates}
    ranked = rank([g2, g1], results, trial_counts={"H1": 6, "H2": 20})
    assert [x.candidate.hypothesis_id for x in ranked[:6]] == ["H1"] * 6
    assert ranked[6].score == pytest.approx(score_of(3.0, 2.0, 20, None))
    tied = rank([g2, g1], results)  # default: 6 screened trials each, ties by variant, then hypothesis
    assert [(x.candidate.variant, x.candidate.hypothesis_id) for x in tied[:4]] == [
        (0, "H1"), (0, "H2"), (1, "H1"), (1, "H2")]
    results[g2.candidates[0].trial_key] = res(to_submitted=0.9)
    assert _by_variant(rank([g1, g2], results), "H2")[0].score == pytest.approx(score_of(3.0, 2.0, 6, None) - 0.6)
    with pytest.raises(ValueError, match="H2 has a screened candidate but trial count None"):
        rank([g1, g2], results, trial_counts={"H1": 6})


def test_a_trial_declared_again_is_ranked_once():
    g0, g1 = gen(attempt=0), gen(attempt=1, limit=2)  # a revision that repeats the first two variants
    ranked = rank([g1, g0], {c.trial_key: res() for c in g0.candidates})
    assert len(ranked) == 6 and all(x.candidate.attempt == 0 for x in ranked)
    with pytest.raises(ValueError, match="repeated generation"):
        rank([g0, g0], {})


LIKELY = st.sampled_from((True, True, True, True, True, False))  # mostly eligible, so ties are common


@PROPERTY
@given(data=st.data(), seed=st.integers(0, 2**16), counts=st.sampled_from(("same", "screened")))
def test_ranking_ignores_input_order_and_breaks_ties_the_same_way(data, seed, counts):
    """Any subset of screened variants with tied scores, gates and plateaus: shuffling the generations and the
    results gives the same list; the eligible come first, in non-increasing score, ranked 1..k, with no reasons, and
    equal scores go to the variant nearest its base, then by hypothesis and attempt."""
    gens = [gen("H1"), gen("H2", template="rank(ts_mean(syn_b, WINDOW))"),
            gen("H1", 1, template="-rank(syn_a)", window=None)]
    results = {}
    for g in gens:
        for c in g.candidates:
            if data.draw(LIKELY):
                results[c.trial_key] = res(data.draw(st.sampled_from((2.0, 3.0))), checks=data.draw(LIKELY),
                                           plateau=data.draw(LIKELY),
                                           to_submitted=data.draw(st.sampled_from((None, 0.2, 0.8))))
    trials = {"H1": 8, "H2": 8} if counts == "same" else None  # same: ties across hypotheses
    want = [x.to_dict() for x in rank(gens, results, trials)]
    rng = random.Random(seed)
    shuffled = gens[:]
    rng.shuffle(shuffled)
    items = list(results.items())
    rng.shuffle(items)
    assert [x.to_dict() for x in rank(shuffled, dict(items), trials)] == want
    eligible = [x for x in want if x["rank"] is not None]
    assert [x["rank"] for x in eligible] == list(range(1, len(eligible) + 1))
    assert all(not x["reasons"] for x in eligible) and all(x["reasons"] for x in want[len(eligible):])
    order = [(-x["score"], x["candidate"]["variant"], x["candidate"]["hypothesis_id"], x["candidate"]["attempt"])
             for x in eligible]
    assert order == sorted(order)


# -- on a snapshot, as trials of a run -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    build(root)
    return root


@pytest.fixture(scope="module")
def snap(lake):
    return load(lake)


def _run(snap, tmp_path, budget: int = 10, ref: SnapshotRef | None = None) -> RunState:
    cfg = RunConfig("screen-test", ref or snap.ref(), (_hyp("H1", fields=("returns",)),), snap.settings(), budget)
    return RunState.open(cfg, root=tmp_path / "runs")


def _snap_gen(snap, limit: int = 2) -> Generation:
    return gen(template="-rank(ts_mean(returns, WINDOW))", snap=snap.ref(), settings=snap.settings(), limit=limit)


def _pool_with_member(snap, tmp_path) -> Pool:
    pool = Pool(tmp_path / "pool")
    r = snap.simulate("rank(close)")
    m = _metrics(2.0)
    pid = pool.add_candidate("rank(close)", snap.settings(), "synthetic", ["close"], None, r.pnl, r.pnl.head(2), m, m,
                             CheckReport([], True, ""), 1)
    pool.set_status(pid, "pooled")
    return pool


def test_screen_generation_records_each_trial_and_reads_no_holdout(lake, snap, tmp_path, monkeypatch):
    pool = _pool_with_member(snap, tmp_path)
    snap = load(lake)  # its own store, nothing read yet: screening opens every file it reads
    opened, real = [], snap.store._file
    monkeypatch.setattr(snap.store, "_file", lambda field, name: opened.append(name) or real(field, name))
    state, g = _run(snap, tmp_path), _snap_gen(snap)
    out = screen_generation(state, g, snap, pool)
    assert out.stopped == "" and out.failed == {} and list(out.results) == [c.trial_key for c in g.candidates]
    assert "year=2023.parquet" in opened and not [n for n in opened if n.startswith("year=2024")]
    for r in out.results.values():
        assert r.first_failure == "weight" and r.status == MSG_WEIGHT  # four securities: a failed check
        assert r.correlation is not None and not r.correlation_applies  # 238 sessions < 250: absent comparison
        assert set(r.sub_metrics) == {"TOP1000", "TOP500"}
    assert state.spent == 2 and [t.status for t in state.trials()] == ["done", "done"]
    assert charged_trials(state) == {"H1": 2}

    def no_sim(*a, **k):
        raise AssertionError("a recorded trial was simulated again")

    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)  # frozen: patched on the class
    again = screen_generation(_run(snap, tmp_path), g, snap, pool)
    assert again.results == out.results and state.spent == 2


def test_screen_generation_stops_at_the_budget(snap, tmp_path):
    state, g = _run(snap, tmp_path, budget=1), _snap_gen(snap)
    out = screen_generation(state, g, snap)
    assert list(out.results) == [g.candidates[0].trial_key] and "budget of 1" in out.stopped
    ranked = rank([g], out.results, charged_trials(state))
    assert [x.reasons for x in ranked if x.candidate.variant == 1] == [("not screened",)]


def test_another_snapshot_is_refused(snap, tmp_path):
    other = SnapshotRef(snap.snapshot_id, {**snap.inputs, "returns": "changed"})
    with pytest.raises(IncompatibleCheckpoint, match="reads snapshot"):
        screen_generation(_run(snap, tmp_path, ref=other), _snap_gen(snap), snap)
    state, g = _run(snap, tmp_path / "second"), _snap_gen(snap)
    stale = replace(g, candidates=(replace(g.candidates[0], trial_key="0" * 40),))  # recorded under other settings
    with pytest.raises(IncompatibleCheckpoint, match="does not match its trial key"):
        screen_generation(state, stale, snap)
    assert state.spent == 0  # refused before anything was charged


def test_a_holdout_candidate_is_refused_before_anything_is_read(snap, monkeypatch):
    c = _snap_gen(snap, limit=1).candidates[0]
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda *a, **k: pytest.fail("simulated"))
    for start, end in (("2024-01-01", "2024-02-16"), ("2014-01-01", "2024-02-16"), ("2013-06-01", "2014-06-30")):
        with pytest.raises(ValueError, match="screening reads only the selection window"):
            screen(replace(c, settings=replace(c.settings, startDate=start, endDate=end)), snap)
