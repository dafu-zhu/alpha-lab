"""Screening on the selection window: check lines and first failure, robustness gates, ranking, run records.

Synthetic fixtures only: made-up fields, expressions, citations and PnL. Three kinds of fixture the task asks for:
a failed check (``test_a_failed_check_*``, and every candidate of the four-security snapshot fails the weight test),
an unstable variant (``test_an_unstable_variant_*``) and an absent comparison (no pool, a pool too short to overlap,
no submitted alphas, a neighbour declared but not screened, no neighbour declared). The property tests at the end of
each part cover the review's findings on PR #87: holdout data reaching a screen or the ranking, a shared trial's sign,
trial ownership and charges, pool changes across a resumed run, and ties between variants at different distances.
Review 2 added: a selection window widened by the caller, pool members' IS PnL past the window, another pool's data
under the same ids on resume, and the configured correlation cutoff and Sharpe margin."""
from __future__ import annotations

import json
import math
import random
import tempfile
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, assume, example, given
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
from alphalab.search.generation import (
    APPROVED_DECAYS,
    APPROVED_NEUTRALIZATIONS,
    APPROVED_WINDOWS,
    Candidate,
    Generation,
    VariantGrid,
    expand,
)
from alphalab.search.run_state import Hypothesis, IncompatibleCheckpoint, RunConfig, RunState, SnapshotRef, Trial
from alphalab.search.screening import (
    PLATEAU_SCALE,
    STAGES,
    Gate,
    PoolMismatch,
    PoolView,
    ScreenResult,
    config_key,
    evaluate,
    grid_distance,
    neighbours,
    rank,
    screen,
    screen_generation,
    sign_gate,
    stage_of,
    years_gate,
)
from alphalab.search.snapshot import SearchSnapshot
from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import Conventions, SimSettings
from tests.unit.search.test_snapshot import build, load

CFG = load_config()
BOOK = Conventions().booksize
DAYS = [d for d in (date(2014, 1, 1) + timedelta(days=i) for i in range(3652)) if d.weekday() < 5]
DAILY_SD = BOOK / 2 * 0.01
STATUS_OF = {None: {""}, "weight": {MSG_WEIGHT}, "correlation": {MSG_CORR},
             "ladder": {MSG_SHARPE, MSG_SHARPE_TURNOVER, MSG_SHARPE_TURNOVER_CORR}, "fitness": {MSG_FITNESS},
             "turnover": {MSG_TURNOVER}, "sub_universe": {MSG_SUB}}
PROPERTY = hyp_settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])


# -- synthetic selection-window simulations ---------------------------------------------------------------------


def _pnl(sharpe: float | dict[int, float], seed: int = 0, days: list[date] = DAYS) -> np.ndarray:
    """Daily PnL over ``days`` whose Sharpe in each calendar year is exactly ``sharpe`` (or ``sharpe[year]``)."""
    rng = np.random.default_rng(seed)
    years = np.array([d.year for d in days])
    out = np.empty(len(days))
    for y in np.unique(years):
        idx = years == y
        z = rng.normal(size=int(idx.sum()))
        z = (z - z.mean()) / z.std(ddof=1)
        s = sharpe if not isinstance(sharpe, dict) else sharpe.get(int(y), 3.0)
        out[idx] = s * DAILY_SD / math.sqrt(250) + DAILY_SD * z
    return out


def sim(sharpe: float | dict[int, float] = 3.0, *, names: int = 120, turnover: float = 0.3, seed: int = 0,
        pnl: np.ndarray | None = None, days: list[date] = DAYS, settings: SimSettings = SimSettings()) -> SimResult:
    """A selection-window result: ``names`` equal-size positions, long and short, every day; ``turnover`` of the
    book traded each day."""
    p = _pnl(sharpe, seed, days) if pnl is None else pnl
    dates = pl.Series("date", days, dtype=pl.Date)
    w = np.tile(np.where(np.arange(names) % 2 == 0, 1.0, -1.0) * BOOK / names, (len(days), 1))
    pnl_df = pl.DataFrame({"date": dates, "pnl": p})
    return SimResult(
        dates=list(days), weights=pl.DataFrame(w, schema=[str(i) for i in range(names)], orient="row").insert_column(
            0, dates),
        pnl=pnl_df, pnl_extended=pnl_df, traded=pl.Series("traded", np.full(len(days), turnover * BOOK)),
        long_count=pl.Series("long_count", np.full(len(days), (names + 1) // 2)),
        short_count=pl.Series("short_count", np.full(len(days), names // 2)), settings=settings,
        conventions=Conventions())


def subs(sharpe: float, seed: int = 7) -> dict[str, SimResult]:
    return {u: sim(sharpe, seed=seed + i) for i, u in enumerate(CFG["sub_universes"])}


def _metrics(sharpe: float, fitness: float = 2.0) -> Metrics:
    return Metrics(sharpe=sharpe, returns=0.2, turnover=0.3, fitness=fitness, drawdown=0.05, margin_bps=10.0,
                   long_count=60.0, short_count=60.0, days=len(DAYS))


def _series(p: np.ndarray, n: int | None = None) -> pl.DataFrame:
    return pl.DataFrame({"date": pl.Series("date", DAYS[: n or len(DAYS)], dtype=pl.Date), "pnl": p[: n or len(p)]})


SUBMIT = ("pooled", "handed_off", "brain_checked", "submitted")


def add_member(pool: Pool, pnl: pl.DataFrame, sharpe: float = 3.0, status: str = "pooled") -> str:
    """A pool member with this IS PnL and Sharpe, moved along the lifecycle to ``status``."""
    m = _metrics(sharpe)
    pid = pool.add_candidate(f"syn_member_{len(pool.members(set(SUBMIT) | {'candidate', 'rejected'}))}", SimSettings(),
                             "synthetic", ["syn_a"], None, pnl, pnl.head(2), m, m, CheckReport([], True, ""), 1)
    for s in (SUBMIT[: SUBMIT.index(status) + 1] if status in SUBMIT else (status,)):
        pool.set_status(pid, s)
    return pid


# -- one candidate --------------------------------------------------------------------------------------------------


def test_stages_cover_every_check_line_in_brains_status_order():
    lines = [ln.name for ln in evaluate(sim(), subs(3.0), cfg=CFG).lines]
    assert lines == ["max_weight", "weight_count", "correlation", "sharpe", "ladder", "fitness", "turnover",
                     "sub_TOP1000", "sub_TOP500"]
    assert [stage_of(n) for n in lines] == ["weight", "weight", "correlation", "ladder", "ladder", "fitness",
                                            "turnover", "sub_universe", "sub_universe"]
    assert STAGES == ("weight", "correlation", "ladder", "fitness", "turnover", "sub_universe")
    with pytest.raises(ValueError, match="unknown check line"):
        stage_of("self_correlation")


def test_a_clean_candidate_passes_every_check_and_gate():
    r = evaluate(sim(3.0), subs(3.0), cfg=CFG)
    assert r.checks_passed and r.first_failure is None and r.status == ""
    assert all(r.stages.values()) and r.sign(1).passed and r.years.passed and r.plateau.passed
    assert r.metrics.sharpe == pytest.approx(3.0, abs=0.01)
    assert [y for y, _ in r.yearly_sharpe] == list(range(2014, 2024))
    assert all(s == pytest.approx(3.0) for _, s in r.yearly_sharpe)
    assert (r.first_day, r.last_day) == (date(2014, 1, 1), date(2023, 12, 31))
    assert r.pool_view is None and r.config_key == config_key(CFG)


def test_a_failed_check_is_recorded_with_every_line_and_the_first_failure():
    r = evaluate(sim(3.0, turnover=0.8), subs(0.0), cfg=CFG)  # turnover 80% and weak sub-universes
    assert r.first_failure == "turnover" and r.status == MSG_TURNOVER and not r.checks_passed
    assert r.stages == {"weight": True, "correlation": True, "ladder": True, "fitness": True, "turnover": False,
                        "sub_universe": False}
    failed = [ln.name for ln in r.lines if not ln.passed]
    assert failed == ["turnover", "sub_TOP1000", "sub_TOP500"]
    turnover = next(ln for ln in r.lines if ln.name == "turnover")
    assert turnover.value == pytest.approx(0.8) and "Turnover 80.00%" in turnover.message

    concentrated = evaluate(sim(3.0, names=6), subs(3.0), cfg=CFG)  # 6 names: ~17% each
    assert concentrated.first_failure == "weight" and concentrated.status == MSG_WEIGHT
    assert concentrated.stages["ladder"] and concentrated.stages["fitness"]


def test_the_sign_gate_follows_the_expected_sign():
    up = evaluate(sim(3.0), subs(3.0), cfg=CFG)
    assert up.sign(1).passed and not up.sign(-1).passed and "expected negative" in up.sign(-1).message
    down = evaluate(sim(-3.0), subs(-3.0), cfg=CFG)  # as a -1 candidate expects: the ladder fails
    assert down.sign(-1).passed and not down.sign(1).passed
    assert down.first_failure == "ladder" and down.status == MSG_SHARPE
    with pytest.raises(ValueError, match="expected_sign"):
        up.sign(0)


def test_the_years_gate_allows_one_weak_year_among_the_last_five():
    assert evaluate(sim({2021: -1.0}), subs(3.0), cfg=CFG).years.passed
    assert evaluate(sim({2014: -1.0, 2015: -1.0, 2016: -1.0}), subs(3.0), cfg=CFG).years.passed  # older years
    two = evaluate(sim({2019: -1.0, 2021: 0.0}), subs(3.0), cfg=CFG).years
    assert not two.passed and "2 of 2019-2023" in two.message and "2019 -1.000" in two.message
    gap = years_gate([(2019, 1.0), (2020, 1.0), (2021, 1.0), (2023, -0.5)], 2023)  # 2022 has no sessions
    assert not gap.passed and "2022 no sessions" in gap.message
    assert years_gate([(2019, 1.0), (2020, 1.0), (2021, 1.0), (2022, float("nan")), (2023, 1.0)], 2023).passed


def test_the_plateau_bar_is_the_ladder_at_its_scale():
    near = evaluate(sim(2.1, turnover=0.35), subs(2.1), cfg=CFG)  # 2.1 < 2.38 but > 0.85 x 2.38
    ladder = next(ln for ln in near.lines if ln.name == "ladder")
    assert ladder.passed and "pass at N=7" in ladder.message  # the full ladder passes later, at 2.06
    assert near.plateau.passed and "pass at N=2" in near.plateau.message
    assert near.plateau.cutoff == pytest.approx(PLATEAU_SCALE * 2.38)
    assert not evaluate(sim(1.5), subs(1.5), cfg=CFG).plateau.passed  # below the unscaled FAIL bar 1.59


def test_pool_correlation_applies_only_with_an_overlapping_pool(tmp_path):
    p = _pnl(3.0)
    alone = evaluate(sim(pnl=p), subs(3.0), cfg=CFG)  # absent comparison: no pool
    corr_line = next(ln for ln in alone.lines if ln.name == "correlation")
    assert alone.correlation is None and not alone.correlation_applies and alone.max_corr_submitted is None
    assert corr_line.passed and corr_line.value is None and "No pool yet" in corr_line.message

    empty = evaluate(sim(pnl=p), subs(3.0), pool=Pool(tmp_path / "empty"), cfg=CFG)  # an empty pool
    assert empty.correlation.max_corr is None and empty.max_corr_submitted is None and empty.checks_passed
    assert empty.pool_view.statuses == tuple(sorted({"pooled", "handed_off", "brain_checked", "submitted"}))
    assert empty.pool_view.against == empty.pool_view.submitted == ()

    short_pool = Pool(tmp_path / "short")
    add_member(short_pool, _series(p, 200))  # 200 < 250 overlapping days
    short = evaluate(sim(pnl=p), subs(3.0), pool=short_pool, cfg=CFG)
    assert short.correlation is not None and short.correlation.max_corr is None
    assert not short.correlation_applies and short.checks_passed

    pool = Pool(tmp_path / "copy")
    pid = add_member(pool, _series(p), status="submitted")
    copy = evaluate(sim(pnl=p), subs(3.0), pool=pool, cfg=CFG)
    assert copy.correlation_applies and copy.correlation.blocking == [pid]
    assert copy.first_failure == "correlation" and copy.status == MSG_CORR
    assert copy.max_corr_submitted == pytest.approx(1.0) and copy.pool_view.submitted == (pid,)
    with pytest.raises(ValueError, match="needs its pool"):
        evaluate(sim(pnl=p), subs(3.0), view=copy.pool_view, cfg=CFG)


LAST4 = [d for d in DAYS if d > DAYS[-1].replace(year=DAYS[-1].year - 4)]  # correlation_check's window


def _correlated(c: float, seed: int) -> tuple[np.ndarray, pl.DataFrame]:
    """A candidate PnL over ``DAYS`` and a member's IS PnL over ``LAST4`` whose sample correlation there is ``c``."""
    rng = np.random.default_rng(seed)
    n = len(LAST4)
    x, z = rng.normal(size=n), rng.normal(size=n)
    x = (x - x.mean()) / x.std()
    z -= z.mean()
    z -= (z @ x) / (x @ x) * x
    z /= z.std()
    p = _pnl(3.0, seed)
    p[-n:] = 3.0 * DAILY_SD / math.sqrt(250) + DAILY_SD * (c * x + math.sqrt(1 - c * c) * z)
    return p, pl.DataFrame({"date": pl.Series("date", LAST4, dtype=pl.Date), "pnl": DAILY_SD * x})


@PROPERTY
@given(c=st.floats(0.0, 0.99), cut=st.floats(0.3, 0.95), margin=st.floats(1.0, 1.5), other=st.floats(-2.0, 8.0),
       seed=st.integers(0, 2**16))
@example(c=0.801, cut=0.90, margin=1.10, other=100.0, seed=0)  # review 2: 0.801 failed under a 0.90 cutoff
@example(c=0.801, cut=0.70, margin=1.10, other=100.0, seed=0)
@example(c=0.95, cut=0.70, margin=1.30, other=2.5, seed=0)  # above the cutoff, saved by Sharpe only at margin 1.10
def test_the_correlation_decision_uses_the_configured_cutoff_and_sharpe_margin(c, cut, margin, other, seed):
    """Under any configured cutoff and Sharpe margin, the correlation line passes exactly when the correlation is
    below the cutoff or the candidate's Sharpe clears the margin over the member's, and it shows that cutoff."""
    assume(abs(c - cut) > 1e-6)
    p, member = _correlated(c, seed)
    cfg = {**CFG, "correlation": {**CFG["correlation"], "max_corr": cut, "sharpe_margin": margin}}
    with tempfile.TemporaryDirectory() as tmp:
        pool = Pool(Path(tmp))
        add_member(pool, member, sharpe=other)
        r = evaluate(sim(pnl=p), subs(3.0), pool=pool, cfg=cfg)
    bar = other + (margin - 1.0) * abs(other)
    assume(abs(r.metrics.sharpe - bar) > 1e-6)
    line = next(ln for ln in r.lines if ln.name == "correlation")
    assert r.correlation.max_corr == pytest.approx(c, abs=1e-9)
    assert line.passed == r.correlation.passed == (c < cut or r.metrics.sharpe > bar)
    assert line.cutoff == cut


def test_a_screen_round_trips_through_json(tmp_path):
    p = _pnl(3.0)
    pool = Pool(tmp_path)
    add_member(pool, _series(p), status="submitted")
    for r in (evaluate(sim(pnl=p), subs(3.0), cfg=CFG), evaluate(sim(pnl=p), subs(0.0), pool=pool, cfg=CFG)):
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
    with tempfile.TemporaryDirectory() as tmp:
        pool = None if pooled == "none" else Pool(Path(tmp))
        if pool is not None:
            add_member(pool, _series(p if pooled == "copy" else _pnl(2.0, seed + 1)), sharpe=sharpe)
        r = evaluate(sim(pnl=p, names=names, turnover=turnover), subs(sub_factor * sharpe), pool=pool, cfg=CFG)
    assert r.status in STATUS_OF[r.first_failure]
    assert (r.first_failure is None) == r.checks_passed == (r.status == "")
    for stage in STAGES:
        assert r.stages[stage] == all(ln.passed for ln in r.lines if stage_of(ln.name) == stage)


def _shifted(days_out: int, side: str) -> list[date]:
    """The selection days plus one ``days_out`` days after its last day or before its first."""
    if side == "after":
        return [*DAYS, date(2023, 12, 31) + timedelta(days=days_out)]
    return [date(2014, 1, 1) - timedelta(days=days_out), *DAYS]


@PROPERTY
@given(part=st.sampled_from(("none", "main_settings", "main_data", "sub_settings", "sub_data", "pooled_member",
                             "submitted_member")),
       days_out=st.integers(1, 800), side=st.sampled_from(("before", "after")))
@example(part="main_data", days_out=365, side="after")  # the review's case: a simulation spanning 2015-2024
@example(part="submitted_member", days_out=30, side="after")  # review 2: a member's IS PnL with 2024 days appended
def test_a_simulation_or_pool_member_leaving_the_selection_window_is_refused(part, days_out, side):
    """Settings or data of the main or a sub-universe simulation, or the IS PnL of a pool member it is compared
    with, outside the selection window raise; inside it, the candidate is screened."""
    shift = timedelta(days=days_out if side == "after" else -days_out)
    out = SimSettings(startDate=str(date(2014, 1, 1) + shift), endDate=str(date(2023, 12, 31) + shift))
    main = sim(days=_shifted(days_out, side) if part == "main_data" else DAYS,
               settings=out if part == "main_settings" else SimSettings())
    sub = {u: sim(seed=i, settings=main.settings) for i, u in enumerate(CFG["sub_universes"])}
    if part == "sub_settings":
        sub["TOP500"] = sim(settings=out)
    if part == "sub_data":
        sub["TOP1000"] = sim(days=_shifted(days_out, side))
    with tempfile.TemporaryDirectory() as tmp:
        pool = Pool(Path(tmp))
        add_member(pool, _series(_pnl(2.0, 3)), status="submitted")  # always inside the window
        member = _series(_pnl(2.0, 4))
        if part.endswith("_member"):
            days = _shifted(days_out, side)
            member = pl.DataFrame({"date": pl.Series("date", days, dtype=pl.Date), "pnl": _pnl(2.0, 4, days)})
        add_member(pool, member, status=part.split("_")[0] if part.endswith("_member") else "pooled")
        if part == "none":
            r = evaluate(main, sub, pool=pool, cfg=CFG)
            assert date(2014, 1, 1) <= r.first_day <= r.last_day <= date(2023, 12, 31)
            assert len(r.pool_view.against) == 2
        else:
            with pytest.raises(ValueError, match="outside the selection window|other settings"):
                evaluate(main, sub, pool=pool, cfg=CFG)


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
        window: int | None = 20, limit: int | None = None, snap: SnapshotRef = SNAP, settings: SimSettings = BASE,
        sign: int = 1) -> Generation:
    """A generation of ``template`` (nearest-first from window 20, decay 0, MARKET on the small grid: variants
    0 (20, MARKET), 1 (5, MARKET), 2 (60, MARKET), 3 (20, INDUSTRY), 4 (5, INDUSTRY), 5 (60, INDUSTRY))."""
    h = _hyp(hid)
    cands = tuple(Candidate(hid, attempt, i, e, w, s, k, "Synthetic rationale.", sign, 1, h.source, "fake")
                  for i, (e, w, s, k) in enumerate(expand(template, window, h, settings, snap, grid, limit)))
    return Generation(hid, attempt, "fake", template, window, "Synthetic rationale.", sign, grid, cands)


def res(sharpe: float = 3.0, fitness: float = 2.0, *, checks: bool = True, plateau: bool = True, years: bool = True,
        to_submitted: float | None = None, last_day: date = date(2023, 12, 31)) -> ScreenResult:
    """A recorded screen without a simulation."""
    lines = (CheckLine("sharpe", checks, sharpe, 1.58, f"Sharpe {sharpe:.3f}"),
             CheckLine("ladder", checks, sharpe, 2.38, "IS ladder"),
             CheckLine("fitness", True, fitness, 1.0, f"Fitness {fitness:.3f}"))
    return ScreenResult(_metrics(sharpe, fitness), {u: _metrics(sharpe) for u in CFG["sub_universes"]}, lines,
                        "" if checks else MSG_SHARPE, None, to_submitted,
                        CheckLine("ladder", plateau, sharpe, 0.85 * 2.38, "IS ladder at 0.85"),
                        tuple((y, sharpe) for y in range(2014, 2024)), Gate("years", years, "years"),
                        date(2014, 1, 1), last_day, None, "cfg")


def trial(c: Candidate, r: ScreenResult | None = None, *, hid: str | None = None, status: str | None = None,
          seq: int = 1) -> Trial:
    """The run's record of ``c``'s trial, charged to ``hid`` (default ``c``'s hypothesis)."""
    st_ = status or ("done" if r is not None else "running")
    return Trial(seq, c.trial_key, hid or c.hypothesis_id, c.expression, c.settings, c.settings.key(), SNAP.snapshot_id,
                 SNAP.key(), st_, None if r is None else json.loads(json.dumps(r.to_dict())),
                 "synthetic failure" if st_ == "failed" else None, "2026-12-07T00:00:00+00:00", None)


def trials(gens, results: dict[str, ScreenResult]) -> list[Trial]:
    """A done trial per screened trial key, charged to the first generation declaring it."""
    out, seen = [], set()
    for g in gens:
        for c in g.candidates:
            if c.trial_key in results and c.trial_key not in seen:
                seen.add(c.trial_key)
                out.append(trial(c, results[c.trial_key], seq=len(out) + 1))
    return out


def ranked(gens, results: dict[str, ScreenResult], extra: list[Trial] = ()):
    return rank(gens, [*trials(gens, results), *extra])


def _by_variant(rows, hid="H1"):
    return {x.candidate.variant: x for x in rows if x.candidate.hypothesis_id == hid}


def test_neighbours_are_the_adjacent_declared_window_and_neutralization_variants():
    g = gen()
    assert [(c.window, c.settings.neutralization) for c in g.candidates] == [
        (20, "MARKET"), (5, "MARKET"), (60, "MARKET"), (20, "INDUSTRY"), (5, "INDUSTRY"), (60, "INDUSTRY")]
    near = {c.variant: sorted((a, o.variant) for a, o in neighbours(c, g)) for c in g.candidates}
    assert near[0] == [("neutralization", 3), ("window", 1), ("window", 2)]
    assert near[1] == [("neutralization", 4), ("window", 0)]  # 5 and 60 are not adjacent
    assert near[5] == [("neutralization", 2), ("window", 3)]
    assert [grid_distance(c, g) for c in g.candidates] == [0, 1, 1, 1, 2, 2]
    no_window = gen(template="rank(syn_a)", window=None)  # one candidate per neutralization: no window axis
    assert [(a, o.settings.neutralization) for a, o in neighbours(no_window.candidates[0], no_window)] == [
        ("neutralization", "INDUSTRY")]


def test_stable_candidates_rank_by_score_then_nearest_the_base():
    g = gen()
    rows = ranked([g], {c.trial_key: res() for c in g.candidates})
    assert [x.rank for x in rows] == [1, 2, 3, 4, 5, 6]
    assert [x.candidate.variant for x in rows] == [0, 1, 2, 3, 4, 5]  # equal scores: nearest the base first
    assert all(x.eligible and x.stability.passed and x.trial_count == 6 for x in rows)
    assert rows[0].score == pytest.approx(score_of(3.0, 2.0, 6, None))
    better = {c.trial_key: res(3.5 if c.variant == 4 else 3.0) for c in g.candidates}
    assert ranked([g], better)[0].candidate.variant == 4


def test_an_unstable_variant_is_not_eligible():
    g = gen()
    results = {c.trial_key: res() for c in g.candidates}
    results[g.candidates[2].trial_key] = res(1.2, checks=False, plateau=False)  # window 60 is a cliff
    by = _by_variant(ranked([g], results))
    assert not by[0].eligible and by[0].rank is None
    assert by[0].reasons == ("stability: window 60 below 0.85 x the IS ladder (Sharpe 1.200)",)
    assert [n.state for n in by[0].stability.neighbours if n.value == 60] == ["below"]
    assert not by[2].eligible and "sharpe: Sharpe 1.200" in by[2].reasons
    assert by[5].reasons == ("stability: neutralization MARKET below 0.85 x the IS ladder (Sharpe 1.200)",)
    assert by[1].eligible and by[3].eligible  # the variants not next to the cliff keep their place


def test_an_absent_neighbour_fails_stability():
    g = gen()
    results = {c.trial_key: res() for c in g.candidates if c.variant != 1}  # window 5 declared, never screened
    by = _by_variant(ranked([g], results))
    assert by[1].reasons == ("not screened",) and by[1].result is None and by[1].score is None
    assert not by[0].eligible and by[0].reasons == ("stability: window 5 not screened",)
    assert by[4].reasons == ("stability: neutralization MARKET not screened",)  # variant 4 is window 5, INDUSTRY
    assert by[2].eligible and by[2].trial_count == 5


def test_a_candidate_without_a_declared_neighbour_is_not_eligible():
    g = gen(limit=1)  # only the base was declared: no comparison exists
    rows = ranked([g], {g.candidates[0].trial_key: res()})
    assert rows[0].reasons == ("stability: no adjacent window or neutralization variant was declared",)


def test_failed_gates_checks_and_trials_are_all_listed():
    g = gen()
    results = {c.trial_key: res() for c in g.candidates}
    results[g.candidates[0].trial_key] = res(-3.0, years=False)
    by = _by_variant(ranked([g], results))
    assert by[0].reasons == ("sign: in-sample Sharpe -3.000, expected positive", "years: years")
    rows = rank([g], [*trials([g], {k: v for k, v in results.items() if k != g.candidates[1].trial_key}),
                      trial(g.candidates[1], status="failed", seq=9)])
    assert _by_variant(rows)[1].reasons == ("screen failed: synthetic failure",)
    assert _by_variant(rows)[1].trial_count == 6  # a failed trial is charged


def test_trials_and_submitted_correlation_lower_the_score():
    g1, g2 = gen("H1"), gen("H2", template="rank(ts_mean(syn_b, WINDOW))")
    results = {c.trial_key: res() for g in (g1, g2) for c in g.candidates}
    failed_h2 = [replace(trial(g2.candidates[0], seq=100 + i), key=f"{i:040d}", status="failed") for i in range(14)]
    rows = ranked([g2, g1], results, failed_h2)  # H2 also charged 14 failed trials of other generations
    assert [x.candidate.hypothesis_id for x in rows[:6]] == ["H1"] * 6
    assert rows[6].trial_count == 20 and rows[6].score == pytest.approx(score_of(3.0, 2.0, 20, None))
    tied = ranked([g2, g1], results)  # 6 trials each: ties by distance, variant, then hypothesis
    assert [(x.candidate.variant, x.candidate.hypothesis_id) for x in tied[:4]] == [
        (0, "H1"), (0, "H2"), (1, "H1"), (1, "H2")]
    results[g2.candidates[0].trial_key] = res(to_submitted=0.9)
    assert _by_variant(ranked([g1, g2], results), "H2")[0].score == pytest.approx(score_of(3.0, 2.0, 6, None) - 0.6)


def test_a_trial_declared_again_is_ranked_once():
    g0, g1 = gen(attempt=0), gen(attempt=1, limit=2)  # a revision that repeats the first two variants
    rows = ranked([g1, g0], {c.trial_key: res() for c in g0.candidates})
    assert len(rows) == 6 and all(x.candidate.attempt == 0 for x in rows)
    with pytest.raises(ValueError, match="repeated generation"):
        rank([g0, g0], [])


@PROPERTY
@given(where=st.sampled_from(("none", "trial_settings", "result_span", "both")), days_out=st.integers(1, 800))
@example(where="result_span", days_out=366)  # the review's case: a screen reaching into 2024 ranked first
@example(where="both", days_out=366)  # review 2: 2024-inclusive trials and screens, under a widened window
def test_the_ranking_refuses_anything_outside_the_selection_window(where, days_out):
    """The ranking has no window to widen: a trial or a recorded screen reaching past the snapshot's selection
    window, by any number of days, is refused."""
    g = gen()
    results = {c.trial_key: res() for c in g.candidates}
    rows = trials([g], results)
    late = date(2023, 12, 31) + timedelta(days=days_out)
    if where in ("trial_settings", "both"):
        rows[0] = replace(rows[0], settings=replace(rows[0].settings, endDate=str(late)))
    if where in ("result_span", "both"):
        rows[1] = replace(rows[1], result=res(9.0, last_day=late).to_dict())
    if where == "none":
        assert rank([g], rows)[0].rank == 1
    else:
        with pytest.raises(ValueError, match="outside the selection window"):
            rank([g], rows)


@PROPERTY
@given(data=st.data())
def test_a_shared_trial_is_ranked_for_its_owner_with_its_own_sign_and_charges(data):
    """Hypotheses declare the same trials (one template) with any expected signs; each trial is claimed by any
    declaring hypothesis, or none, and is done, failed or still running; hypotheses also carry charges for
    undeclared trials. Every ranked row is the candidate of the hypothesis charged for its trial, its sign gate is
    that candidate's, and its trial count is every trial charged to that hypothesis, whatever their status."""
    hids = ("H1", "H2", "H3")
    signs = {h: data.draw(st.sampled_from((1, -1)), label=f"sign {h}") for h in hids}
    gens = [gen(h, sign=signs[h], limit=data.draw(st.integers(1, 6), label=f"limit {h}")) for h in hids]
    owners, recs = {}, []
    for c in max(gens, key=lambda g: len(g.candidates)).candidates:
        declaring = [h for h, g in zip(hids, gens) if c.trial_key in {x.trial_key for x in g.candidates}]
        owner = data.draw(st.sampled_from([None, *declaring]))
        if owner is None:
            continue
        status = data.draw(st.sampled_from(("done", "failed", "running")))
        sharpe = data.draw(st.sampled_from((3.0, -3.0)))
        owners[c.trial_key] = owner
        recs.append(trial(c, res(sharpe) if status == "done" else None, hid=owner, status=status, seq=len(recs) + 1))
    for i, h in enumerate(data.draw(st.lists(st.sampled_from(hids), max_size=4))):
        recs.append(replace(trial(gens[0].candidates[0], hid=h, status="failed", seq=100 + i), key=f"{i:040d}"))
    rng = random.Random(data.draw(st.integers(0, 2**16)))
    rng.shuffle(recs)
    rows = rank(gens, recs)
    charged = {h: sum(t.hypothesis_id == h for t in recs) for h in hids}
    assert len({x.candidate.trial_key for x in rows}) == len(rows)
    for x in rows:
        c = x.candidate
        if c.trial_key in owners:
            assert c.hypothesis_id == owners[c.trial_key]
        assert x.trial_count == charged[c.hypothesis_id]
        if x.result is not None:
            assert x.result.sign(c.expected_sign) == sign_gate(x.result.metrics.sharpe, signs[c.hypothesis_id])
            assert x.score == score_of(x.result.metrics.sharpe, x.result.metrics.fitness, x.trial_count, None)
            assert x.eligible == (x.result.metrics.sharpe * c.expected_sign > 0 and x.stability.passed)


GRIDS = st.builds(
    VariantGrid,
    windows=st.lists(st.sampled_from(APPROVED_WINDOWS), min_size=1, unique=True).map(
        lambda v: tuple(sorted(v, key=APPROVED_WINDOWS.index))),
    decays=st.lists(st.sampled_from(APPROVED_DECAYS), min_size=1, unique=True).map(
        lambda v: tuple(sorted(v, key=APPROVED_DECAYS.index))),
    neutralizations=st.lists(st.sampled_from(APPROVED_NEUTRALIZATIONS), min_size=1, unique=True).map(
        lambda v: tuple(sorted(v, key=APPROVED_NEUTRALIZATIONS.index))),
)


def _pad_charges(gens, recs: list[Trial]) -> list[Trial]:
    """Failed trials of undeclared keys, so that H1 and H2 are charged equally (their scores then tie)."""
    have = {h: sum(t.hypothesis_id == h for t in recs) for h in ("H1", "H2")}
    return recs + [replace(trial(gens[0].candidates[0], hid=h, status="failed", seq=500 + i), key=f"{h}{i:038d}")
                   for h in have for i in range(max(have.values()) - have[h])]


def test_ties_go_to_the_variant_nearer_its_base():
    """The review's case: two equal scores at variant 3, one grid step from its base in one generation and two in
    the other; the nearer one ranks first, whatever the hypothesis ids."""
    narrow = gen("H1", grid=VariantGrid(windows=APPROVED_WINDOWS, decays=(0,), neutralizations=("MARKET",)))
    wide = gen("H2", grid=VariantGrid(), template="rank(ts_mean(syn_b, WINDOW))",
               settings=replace(BASE, decay=4, neutralization="INDUSTRY"))
    gens = [narrow, wide]  # variant 3: window 120, two steps, in H1's; decay 0, one step, in H2's
    recs = _pad_charges(gens, trials(gens, {c.trial_key: res() for g in gens for c in g.candidates}))
    rows = [x for x in rank(gens, recs) if x.eligible]
    three = [(x.candidate.hypothesis_id, x.distance) for x in rows if x.candidate.variant == 3]
    assert three == [("H2", 1), ("H1", 2)]
    assert [x.distance for x in rows] == sorted(x.distance for x in rows)


@PROPERTY
@given(data=st.data(), seed=st.integers(0, 2**16), counts=st.sampled_from(("same", "screened")))
def test_ranking_ignores_input_order_and_breaks_ties_by_distance(data, seed, counts):
    """Generations on any grids from any base points, any subset of variants screened with tied scores, plateaus
    and checks: shuffling the generations and the trials gives the same list; the eligible come first, ranked
    1..k with no reasons, in non-increasing score, and equal scores go to the smaller grid distance from the base,
    then the smaller variant, hypothesis and attempt."""
    gens = []
    for hid, attempt in (("H1", 0), ("H2", 0), ("H1", 1)):
        grid = data.draw(GRIDS)
        base = (data.draw(st.sampled_from(grid.windows)), data.draw(st.sampled_from(grid.decays)),
                data.draw(st.sampled_from(grid.neutralizations)))
        tmpl = "rank(ts_mean(syn_a, WINDOW))" if hid == "H1" else "rank(ts_mean(syn_b, WINDOW))"
        gens.append(gen(hid, attempt, grid=grid, template=f"{tmpl} * {attempt + 1}", window=base[0],
                        settings=replace(BASE, decay=base[1], neutralization=base[2]),
                        limit=data.draw(st.integers(1, 24))))
    likely = st.sampled_from((True, True, True, True, True, False))
    results = {}
    for g in gens:
        for c in g.candidates:
            if data.draw(likely):
                results[c.trial_key] = res(data.draw(st.sampled_from((2.0, 3.0))), checks=data.draw(likely),
                                           plateau=data.draw(likely),
                                           to_submitted=data.draw(st.sampled_from((None, 0.2, 0.8))))
    recs = trials(gens, results)
    if counts == "same":  # equal charges for both hypotheses: ties across hypotheses
        recs = _pad_charges(gens, recs)
    want = [x.to_dict() for x in rank(gens, recs)]
    rng = random.Random(seed)
    shuffled, shuffled_recs = gens[:], recs[:]
    rng.shuffle(shuffled)
    rng.shuffle(shuffled_recs)
    assert [x.to_dict() for x in rank(shuffled, shuffled_recs)] == want
    eligible = [x for x in want if x["rank"] is not None]
    assert [x["rank"] for x in eligible] == list(range(1, len(eligible) + 1))
    assert all(not x["reasons"] for x in eligible) and all(x["reasons"] for x in want[len(eligible):])
    order = [(-x["score"], x["distance"], x["candidate"]["variant"], x["candidate"]["hypothesis_id"],
              x["candidate"]["attempt"]) for x in eligible]
    assert order == sorted(order)
    by_key = {c.trial_key: (c, g) for g in gens for c in g.candidates}
    assert all(x["distance"] == grid_distance(*by_key[x["candidate"]["trial_key"]]) for x in want)


# -- on a snapshot, as trials of a run -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    build(root)
    return root


@pytest.fixture(scope="module")
def snap(lake):
    return load(lake)


def _run(snap, root: Path, budget: int = 10, ref: SnapshotRef | None = None) -> RunState:
    cfg = RunConfig("screen-test", ref or snap.ref(), (_hyp("H1", fields=("returns",)),), snap.settings(), budget)
    return RunState.open(cfg, root=root / "runs")


def _snap_gen(snap, limit: int = 2) -> Generation:
    return gen(template="-rank(ts_mean(returns, WINDOW))", snap=snap.ref(), settings=snap.settings(), limit=limit)


def _pool_with_member(snap, root: Path) -> Pool:
    pool = Pool(root / "pool")
    add_member(pool, snap.simulate("rank(close)").pnl, sharpe=2.0)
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
        assert set(r.sub_metrics) == {"TOP1000", "TOP500"} and r.last_day <= date(2023, 12, 31)
    assert state.spent == 2 and [t.status for t in state.trials()] == ["done", "done"]
    rows = rank([g], state.trials())
    first_failed = [next(ln for ln in out.results[x.candidate.trial_key].lines if not ln.passed) for x in rows]
    assert [x.reasons[0] for x in rows] == [f"{ln.name}: {ln.message}" for ln in first_failed]
    assert all(ln.name == "weight_count" for ln in first_failed)  # truncation keeps each weight at 8%

    def no_sim(*a, **k):
        raise AssertionError("a recorded trial was simulated again")

    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)  # frozen: patched on the class
    again = screen_generation(_run(snap, tmp_path), g, snap, pool)
    assert again.results == out.results and state.spent == 2


def test_screen_generation_stops_at_the_budget(snap, tmp_path):
    state, g = _run(snap, tmp_path, budget=1), _snap_gen(snap)
    out = screen_generation(state, g, snap)
    assert list(out.results) == [g.candidates[0].trial_key] and "budget of 1" in out.stopped
    rows = rank([g], state.trials())
    assert [x.reasons for x in rows if x.candidate.variant == 1] == [("not screened",)]
    assert all(x.trial_count == 1 for x in rows)


def test_another_snapshot_or_a_stale_candidate_is_refused(snap, tmp_path):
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


@hyp_settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(edit=st.sampled_from(("end", "start", "name")), days=st.integers(1, 800))
@example(edit="end", days=366)  # review 2: the selection window widened through December 2024
def test_screen_refuses_a_snapshot_whose_selection_window_is_not_the_fixed_one(snap, edit, days):
    """A snapshot whose selection window was widened, moved or renamed is refused before anything is simulated."""
    c = _snap_gen(snap, limit=1).candidates[0]
    sel = snap.selection
    other = {"end": replace(sel, end=sel.end + timedelta(days=days)),
             "start": replace(sel, start=sel.start - timedelta(days=days)),
             "name": replace(sel, name="holdout")}[edit]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SearchSnapshot, "simulate", lambda *a, **k: pytest.fail("simulated"))
        with pytest.raises(ValueError, match="selection window only"):
            screen(c, replace(snap, selection=other))


P = _pnl(3.0, 11)  # every candidate's PnL in the pool tests below: identical screens must agree


def _fake_simulate(fail_at: int | None = None):
    """``SearchSnapshot.simulate`` returning ``P`` on the selection window; the ``fail_at``-th call raises (a run
    interrupted while screening)."""
    calls = [0]

    def simulate(self, expr, settings=None, universe_override=None, keep_weights=True):
        calls[0] += 1
        if calls[0] == fail_at:
            raise RuntimeError("interrupted")
        return sim(pnl=P, seed=calls[0])

    return simulate


@hyp_settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(fail_at=st.integers(1, 9), changes=st.lists(st.sampled_from(("add_pooled", "add_submitted", "submit",
                                                                    "reject")), min_size=1, max_size=3))
@example(fail_at=4, changes=["add_submitted"])  # the review's case: interrupted after one checkpoint
def test_a_resumed_run_compares_every_screen_with_the_pool_it_started_with(snap, fail_at, changes):
    """A run interrupted anywhere, then resumed after the pool changed (a correlated member added as pooled or
    submitted, the existing member submitted or rejected): every screen of the run, before and after, used the
    pool view of its first screen, so identical PnL gives identical comparisons."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root = Path(tmp)
        pool = Pool(root / "pool")
        first = add_member(pool, _series(_pnl(2.0, 5)), sharpe=2.0)  # unrelated to P
        view = PoolView.of(pool)
        g = _snap_gen(snap, limit=3)
        mp.setattr(SearchSnapshot, "simulate", _fake_simulate(fail_at))
        try:
            screen_generation(_run(snap, root), g, snap, pool)
        except RuntimeError:
            pass
        for ch in changes:
            if ch in ("add_pooled", "add_submitted"):
                add_member(pool, _series(P), status="pooled" if ch == "add_pooled" else "submitted")
            elif ch == "submit" and pool.get(first).status == "pooled":
                for s in SUBMIT[1:]:
                    pool.set_status(first, s)
            elif ch == "reject" and pool.get(first).status != "rejected":
                pool.set_status(first, "rejected")
        mp.setattr(SearchSnapshot, "simulate", _fake_simulate())
        state = _run(snap, root)
        out = screen_generation(state, g, snap, pool)
        results = list(out.results.values())
        assert len(results) == 3 and out.stopped == ""
        assert len({r.pool_view for r in results}) == 1  # one view for the whole run
        assert len({(json.dumps(asdict(r.correlation), sort_keys=True), r.max_corr_submitted, r.status)
                    for r in results}) == 1
        if fail_at > 3:  # the first screen was recorded before the pool changed: its view holds
            assert results[0].pool_view == view
            assert results[0].correlation.passed  # the members added later are not in the run's view
        ranked_rows = rank([g], state.trials())
        assert len(ranked_rows) == 3


@hyp_settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(change=st.sampled_from(("identical", "correlated", "one_value", "sharpe", "one_day_less", "moved_date")),
       status=st.sampled_from(("pooled", "submitted")), day=st.integers(0, len(DAYS) - 1))
@example(change="correlated", status="submitted", day=0)  # review 2: another pool's P000001, correlated with P
@example(change="sharpe", status="pooled", day=0)  # the same PnL, a Sharpe 1e-9 higher
@example(change="moved_date", status="submitted", day=0)  # review 3: one date moved, rows, values and Sharpe kept
def test_a_resumed_run_refuses_another_pools_data_under_the_same_ids(snap, change, status, day):
    """A run screened against one pool, resumed against another whose member has the same id: refused before
    anything is charged unless the member holds the same IS PnL (dates and values) and Sharpe, however small the
    difference; a screen given that pool with the run's view is refused too."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root = Path(tmp)
        mp.setattr(SearchSnapshot, "simulate", _fake_simulate())
        base = _series(_pnl(2.0, 5))  # unrelated to P
        first = Pool(root / "first")
        pid = add_member(first, base, status=status)
        screen_generation(_run(snap, root), _snap_gen(snap, limit=1), snap, first)
        member, sharpe = base, 3.0
        if change == "correlated":
            member = _series(P)
        elif change == "one_value":
            values = base["pnl"].to_numpy().copy()
            values[day] += 1.0
            member = base.with_columns(pl.Series("pnl", values))
        elif change == "sharpe":
            sharpe = 3.0 + (day + 1) * 1e-9
        elif change == "one_day_less":
            member = base.filter(pl.col("date") != DAYS[day])
        elif change == "moved_date":  # that week's Friday to the Saturday: inside the window, no session, order kept
            friday = DAYS[day] + timedelta(days=4 - DAYS[day].weekday())
            moved = friday + timedelta(days=1)
            member = base.with_columns(pl.when(pl.col("date") == friday).then(pl.lit(moved, dtype=pl.Date))
                                       .otherwise(pl.col("date")).alias("date"))
            assert member["pnl"].equals(base["pnl"]) and member["date"].is_sorted()
            assert date(2014, 1, 1) <= moved <= date(2023, 12, 31) and moved not in DAYS
        second = Pool(root / "second")
        assert add_member(second, member, sharpe=sharpe, status=status) == pid
        state = _run(snap, root)
        if change == "identical":
            out = screen_generation(state, _snap_gen(snap, limit=2), snap, second)
            assert len(out.results) == 2 and len({r.pool_view for r in out.results.values()}) == 1
            assert state.spent == 2
        else:
            with pytest.raises(IncompatibleCheckpoint, match="other pool data"):
                screen_generation(state, _snap_gen(snap, limit=2), snap, second)
            assert state.spent == 1  # nothing more was charged
            with pytest.raises(PoolMismatch):
                evaluate(sim(pnl=P), subs(3.0), pool=second, view=PoolView.of(first), cfg=CFG)


def test_a_resumed_run_refuses_another_config_or_pool_setup(snap, tmp_path, monkeypatch):
    monkeypatch.setattr(SearchSnapshot, "simulate", _fake_simulate())
    pool = Pool(tmp_path / "pool")
    g = _snap_gen(snap, limit=1)
    screen_generation(_run(snap, tmp_path), g, snap, pool)
    g2 = _snap_gen(snap, limit=2)
    with pytest.raises(IncompatibleCheckpoint, match="screened with a pool"):
        screen_generation(_run(snap, tmp_path), g2, snap)
    with pytest.raises(IncompatibleCheckpoint, match="consultant-test config differs"):
        screen_generation(_run(snap, tmp_path), g2, snap, pool, cfg={**CFG, "fitness_min": 1.1})
    with pytest.raises(IncompatibleCheckpoint, match="pool statuses"):
        screen_generation(_run(snap, tmp_path), g2, snap, pool, against={"pooled"})
    assert _run(snap, tmp_path).spent == 1  # nothing more was charged
