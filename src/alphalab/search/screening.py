"""Screening for the alpha search: each candidate on the selection window through the local simulator and the
consultant checks, the robustness gates, and a ranking of the eligible candidates (design spec section 6.4, steps 5,
6 and 9).

**One candidate.** The selection window is the snapshot module's ``SELECTION_START`` -> ``SELECTION_END``
(2014-2023), fixed, so no caller can widen it. ``screen`` refuses settings outside it (and a snapshot whose selection
window is another), so it never reads the holdout. It simulates the candidate on the search universe and on each
sub-universe of the consultant tests and hands the simulations to ``evaluate``, which refuses any simulation whose
settings or data leave the window, and any pool member whose IS PnL does (its stored Sharpe would carry those days).
The ``ScreenResult`` holds only what does not depend on which candidate asked for the simulation, since the run shares
one trial between identical candidates:

- every line of ``alphalab.brain.checks.run_checks`` and BRAIN's status message. The lines group into ``STAGES`` in
  the order of that message: weight, pool correlation, IS ladder (with the Sharpe line), fitness, turnover,
  sub-universe. ``first_failure`` is the first stage that fails, so it always names the check the message is about.
  The pool correlation applies when a pool is given and one of its members overlaps the candidate's PnL by
  ``MIN_OVERLAP`` days; otherwise its line passes with no value, as BRAIN's does before any submission. Its decision
  uses the config's cutoff and Sharpe margin, the ones its line shows.
- ``years``: of the last ``YEARS`` calendar years of the window, at most ``MAX_WEAK_YEARS`` have a non-positive
  Sharpe; a year without sessions counts as non-positive.
- ``plateau``: whether it clears ``PLATEAU_SCALE`` x the IS ladder, the bar its neighbours are held to. It is
  ``is_ladder`` at that scale, as in BRAIN's status bands: the PASS bars are scaled and the FAIL bar is not.
- ``max_corr_submitted``: the max PnL correlation with the pool's submitted alphas (None: nothing to compare with).
- where it came from: the first and last day its simulations cover, the ``PoolView`` it was compared with and the
  key of the consultant-test config.

The sign gate is per candidate: ``ScreenResult.sign(expected_sign)``. The in-sample Sharpe (the expression as
written, long its higher values) must have the candidate's expected sign. A candidate whose expected sign is -1
earns a negative Sharpe when its hypothesis holds: it passes this gate and fails the ladder; negating it is a
revision.

**A run.** ``screen_generation`` screens a generation's candidates in order as trials of the run
(``RunState.run_trial``): each is charged once and a resumed run reuses a recorded result instead of simulating
again. The run's first screen fixes its ``PoolView`` (the pool members it compares with and a digest of their IS
PnL and Sharpe) and its check config; every later screen of the run, resumed or new, uses the same members, whatever
was added to the pool since. A different config, a pool where the run had none (or none where it had one), or a pool
that does not hold the view's data (another pool reusing the ids) raises ``IncompatibleCheckpoint`` before anything
is charged. It stops when the run's budget or the hypothesis's trial cap is spent, leaving the remaining candidates
unscreened.

**Ranking.** ``rank`` takes the generations (their candidates are the predeclared variants) and the run's trial
records, what is known at selection time. Every trial and result must lie inside the selection window (else
``ValueError``), and all results must come from one pool view and config. A trial declared by several candidates is ranked once, as the candidate of the hypothesis charged
for it; a hypothesis's trial count is every trial charged to it, failed and interrupted ones included. A candidate
is eligible when every check line, its sign gate and the years gate pass and it is stable: it has at least one
adjacent variant in its generation (the next grid window up or down at the same decay and neutralization, or the
next grid neutralization at the same window and decay) and every such variant was screened and clears
``PLATEAU_SCALE`` x the ladder. A neighbour declared but not screened fails the gate, since without it a spike cannot
be told from a plateau. Eligible candidates are ordered by the pool score (``score_of``: in-sample Sharpe and
fitness, less a penalty for the trials of the hypothesis and for correlation with submitted alphas), best first.
Ties go to the smaller grid distance from the candidate's base, then by variant, hypothesis id, attempt and trial
key, so the order never depends on the order of the inputs.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from typing import Any

import polars as pl

from alphalab.brain.checks import CheckLine, CorrResult, is_ladder, load_config, run_checks
from alphalab.brain.pool.admission import DEFAULT_AGAINST, correlation_check
from alphalab.brain.pool.export import score_of
from alphalab.brain.pool.registry import Pool
from alphalab.search.generation import Candidate, Generation
from alphalab.search.run_state import BudgetExhausted, IncompatibleCheckpoint, RunClosed, RunState, Trial, trial_key
from alphalab.search.snapshot import SELECTION_END, SELECTION_START, SearchSnapshot, Window
from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics, metrics, yearly

STAGES = ("weight", "correlation", "ladder", "fitness", "turnover", "sub_universe")  # BRAIN's status order
_LINE_STAGE = {"max_weight": "weight", "weight_count": "weight", "correlation": "correlation", "sharpe": "ladder",
               "ladder": "ladder", "fitness": "fitness", "turnover": "turnover"}
PLATEAU_SCALE = 0.85  # the share of the IS ladder a chosen variant's neighbours must clear
YEARS = 5  # the last in-sample years the years gate looks at
MAX_WEAK_YEARS = 1  # of those, how many may have a non-positive Sharpe
NOT_SCREENED = "not screened"


def stage_of(line: str) -> str:
    """The stage of a ``run_checks`` line name."""
    if line.startswith("sub_"):
        return "sub_universe"
    if line not in _LINE_STAGE:
        raise ValueError(f"unknown check line {line!r}")
    return _LINE_STAGE[line]


def config_key(cfg: Mapping[str, Any]) -> str:
    """Identifies a consultant-test config."""
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool
    message: str


def sign_gate(sharpe: float, expected_sign: int) -> Gate:
    """Passes when the in-sample Sharpe is finite and has ``expected_sign`` (+1 or -1); zero has no sign."""
    if isinstance(expected_sign, bool) or expected_sign not in (1, -1):
        raise ValueError(f"expected_sign must be +1 or -1, got {expected_sign!r}")
    ok = math.isfinite(sharpe) and sharpe * expected_sign > 0
    want = "positive" if expected_sign > 0 else "negative"
    return Gate("sign", ok, f"in-sample Sharpe {sharpe:.3f}, expected {want}")


def years_gate(yearly_sharpe: Iterable[tuple[int, float]], last_year: int) -> Gate:
    """Passes when at most ``MAX_WEAK_YEARS`` of the ``YEARS`` calendar years through ``last_year`` have no
    positive Sharpe (a year without sessions, or a non-finite Sharpe, counts as such)."""
    have = dict(yearly_sharpe)
    years = range(last_year - YEARS + 1, last_year + 1)
    weak = [y for y in years if not (y in have and math.isfinite(have[y]) and have[y] > 0)]
    detail = ", ".join(f"{y} {'no sessions' if y not in have else format(have[y], '.3f')}" for y in weak)
    return Gate("years", len(weak) <= MAX_WEAK_YEARS,
                f"{len(weak)} of {years[0]}-{years[-1]} with a non-positive Sharpe (at most {MAX_WEAK_YEARS})"
                + (f": {detail}" if weak else ""))


Others = Mapping[str, tuple[pl.DataFrame, float]]  # id -> (IS daily PnL, IS Sharpe), as correlation_check takes


def _corr_rule(cfg: Mapping[str, Any]) -> dict[str, float]:
    """``correlation_check``'s cutoff and Sharpe improvement from the consultant-test config, so the decision is the
    one the correlation line shows."""
    cc = cfg["correlation"]
    return {"threshold": float(cc["max_corr"]), "improvement": float(cc["sharpe_margin"]) - 1.0}


class PoolMismatch(ValueError):
    """The pool does not hold the data a pool view was taken on (another pool, or a member gone or changed)."""


def _member_inputs(pool: Pool, ids: Iterable[str]) -> Others:
    """id -> (IS daily PnL, IS Sharpe) of pool members. A member whose IS PnL leaves the selection window raises
    ``ValueError``: its stored Sharpe would carry those days into the comparison."""
    out = {}
    for i in ids:
        sharpe = float(pool.get(i).is_metrics.sharpe)
        pnl = pool.pnl(i, "IS").select(pl.col("date").cast(pl.Date), "pnl").sort("date")
        if pnl.height:
            _inside(pnl["date"].min(), pnl["date"].max(), f"pool member {i}'s IS PnL")
        out[i] = (pnl, sharpe)
    return out


def _digest(against: Others, submitted: Others) -> str:
    """Identifies the comparison inputs: each member's id, IS Sharpe and IS daily PnL."""
    h = hashlib.sha1()
    for part, members in (("against", against), ("submitted", submitted)):
        for i in sorted(members):
            pnl, sharpe = members[i]
            h.update(f"{part}|{i}|{sharpe!r}|{pnl.height}|".encode())
            h.update(pnl["date"].cast(pl.Int32).to_numpy().tobytes())
            h.update(pnl["pnl"].cast(pl.Float64).to_numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class PoolView:
    """The pool members a run's screens compare with, fixed when the run first screens: ``against``, the members
    whose status was one of ``statuses`` (the correlation check), ``submitted`` (the ranking's penalty), and
    ``digest``, which identifies their IS PnL and Sharpe. ``inputs`` reads them back and refuses a pool that does not
    hold that data (``PoolMismatch``), so a view gives the same comparison whatever was added to the pool since, and
    never another pool's members under the same ids. Every member's IS PnL must lie inside the selection window."""

    statuses: tuple[str, ...]
    against: tuple[str, ...]
    submitted: tuple[str, ...]
    digest: str

    @classmethod
    def of(cls, pool: Pool, statuses: Iterable[str] = DEFAULT_AGAINST) -> PoolView:
        st = tuple(sorted(set(statuses)))
        against = tuple(sorted(m.pool_id for m in pool.members(set(st))))
        submitted = tuple(sorted(m.pool_id for m in pool.members({"submitted"})))
        return cls(st, against, submitted, _digest(_member_inputs(pool, against), _member_inputs(pool, submitted)))

    def inputs(self, pool: Pool) -> tuple[Others, Others]:
        """The ``against`` and ``submitted`` comparison inputs, read from ``pool``."""
        try:
            a, s = _member_inputs(pool, self.against), _member_inputs(pool, self.submitted)
        except (KeyError, FileNotFoundError) as e:
            raise PoolMismatch(f"the pool has no member {e} of this pool view") from e
        if _digest(a, s) != self.digest:
            raise PoolMismatch("the pool's members do not hold the IS PnL and Sharpe this pool view was taken on")
        return a, s

    def to_dict(self) -> dict:
        return {"statuses": list(self.statuses), "against": list(self.against), "submitted": list(self.submitted),
                "digest": self.digest}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PoolView:
        return cls(tuple(d["statuses"]), tuple(d["against"]), tuple(d["submitted"]), d["digest"])


def _line(d: Mapping[str, Any]) -> CheckLine:
    return CheckLine(d["name"], d["passed"], d["value"], d["cutoff"], d["message"])


@dataclass(frozen=True)
class ScreenResult:
    """One simulation's screen on the selection window (see the module docstring); it does not depend on which
    candidate asked for it. JSON round trip: ``to_dict`` / ``from_dict``; ``to_dict`` also writes ``stages`` and
    ``first_failure`` for readers of the run records."""

    metrics: Metrics  # in-window, on the search universe
    sub_metrics: Mapping[str, Metrics]  # per sub-universe of the consultant tests
    lines: tuple[CheckLine, ...]  # every run_checks line, in its order
    status: str  # BRAIN's status message of the first failing check; "" when every line passes
    correlation: CorrResult | None  # with the pool; None: no pool was given
    max_corr_submitted: float | None  # with the pool's submitted alphas; None: nothing to compare with
    plateau: CheckLine  # the IS ladder at PLATEAU_SCALE
    yearly_sharpe: tuple[tuple[int, float], ...]  # (year, Sharpe) of every calendar year of the window
    years: Gate
    first_day: date  # the first and last day the simulations' settings and data cover
    last_day: date
    pool_view: PoolView | None  # what the pool comparisons used; None: no pool
    config_key: str  # the consultant-test config's key

    @property
    def stages(self) -> dict[str, bool]:
        """Each of ``STAGES`` -> whether all its lines pass (a stage without lines passes)."""
        out = dict.fromkeys(STAGES, True)
        for ln in self.lines:
            out[stage_of(ln.name)] &= ln.passed
        return out

    @property
    def first_failure(self) -> str | None:
        st = self.stages
        return next((s for s in STAGES if not st[s]), None)

    @property
    def checks_passed(self) -> bool:
        return all(ln.passed for ln in self.lines)

    @property
    def correlation_applies(self) -> bool:
        """A pool member overlapped the candidate's PnL enough to be compared with it."""
        return self.correlation is not None and self.correlation.max_corr is not None

    def sign(self, expected_sign: int) -> Gate:
        """The sign gate for a candidate expecting ``expected_sign``."""
        return sign_gate(self.metrics.sharpe, expected_sign)

    def gates(self, expected_sign: int) -> tuple[Gate, Gate]:
        return self.sign(expected_sign), self.years

    def to_dict(self) -> dict:
        return {"metrics": asdict(self.metrics),
                "sub_metrics": {k: asdict(v) for k, v in sorted(self.sub_metrics.items())},
                "lines": [asdict(ln) for ln in self.lines], "status": self.status,
                "stages": self.stages, "first_failure": self.first_failure,
                "correlation": None if self.correlation is None else asdict(self.correlation),
                "max_corr_submitted": self.max_corr_submitted, "plateau": asdict(self.plateau),
                "yearly_sharpe": [[y, s] for y, s in self.yearly_sharpe], "years": asdict(self.years),
                "first_day": self.first_day.isoformat(), "last_day": self.last_day.isoformat(),
                "pool_view": None if self.pool_view is None else self.pool_view.to_dict(),
                "config_key": self.config_key}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ScreenResult:
        c, v = d["correlation"], d["pool_view"]
        return cls(metrics=Metrics(**d["metrics"]),
                   sub_metrics={k: Metrics(**m) for k, m in d["sub_metrics"].items()},
                   lines=tuple(_line(ln) for ln in d["lines"]), status=d["status"],
                   correlation=None if c is None else CorrResult(c["passed"], c["max_corr"], c["max_corr_id"],
                                                                 list(c["blocking"])),
                   max_corr_submitted=d["max_corr_submitted"], plateau=_line(d["plateau"]),
                   yearly_sharpe=tuple((int(y), float(s)) for y, s in d["yearly_sharpe"]), years=Gate(**d["years"]),
                   first_day=date.fromisoformat(d["first_day"]), last_day=date.fromisoformat(d["last_day"]),
                   pool_view=None if v is None else PoolView.from_dict(v), config_key=d["config_key"])


# -- the selection window ---------------------------------------------------------------------------------------


def _check_selection(window: Window) -> None:
    """``window`` must be the snapshot's selection window, ``SELECTION_START`` -> ``SELECTION_END``."""
    if (window.name, window.start, window.bound) != ("selection", SELECTION_START, SELECTION_END):
        raise ValueError(f"screening uses the snapshot's selection window only ({SELECTION_START} -> "
                         f"{SELECTION_END}), got the {window.name!r} window {window.start} -> {window.bound}")


def _inside(first: date, last: date, what: str) -> None:
    if not SELECTION_START <= first <= last <= SELECTION_END:
        raise ValueError(f"{what} covers {first} -> {last}, outside the selection window "
                         f"({SELECTION_START} -> {SELECTION_END})")


def _span(result: SimResult) -> tuple[date, date]:
    """The first and last day a simulation's settings and data cover."""
    s = result.settings
    days = [date.fromisoformat(s.startDate), date.fromisoformat(s.endDate), *result.dates[:1], *result.dates[-1:]]
    for frame in (result.pnl, result.pnl_extended, result.weights):
        if frame.height:
            days += [frame["date"].min(), frame["date"].max()]
    return min(days), max(days)


# -- one candidate -------------------------------------------------------------------------------------------------


def evaluate(result: SimResult, sub: Mapping[str, SimResult], *, pool: Pool | None = None,
             view: PoolView | None = None, cfg: Mapping[str, Any] | None = None) -> ScreenResult:
    """The screen of a selection-window simulation ``result`` and its sub-universe simulations ``sub`` (same
    settings). Every setting and day of them must lie inside the snapshot's selection window (``SELECTION_START``
    -> ``SELECTION_END``), else ``ValueError``.

    ``pool``: compare with the members of ``view`` (default ``PoolView.of(pool)``: its members now), whose IS PnL must
    lie inside the selection window too (``PoolMismatch`` when the pool does not hold the view's data); None: no
    pool, the correlation line passes unchecked. ``cfg``: the consultant-test config (default ``load_config()``);
    its correlation cutoff and Sharpe margin decide the correlation line."""
    if view is not None and pool is None:
        raise ValueError("a pool view needs its pool")
    cfg = load_config() if cfg is None else cfg
    spans = [_span(result)]
    _inside(*spans[0], "the simulation")
    for name, r in sorted(sub.items()):
        if r.settings != result.settings:
            raise ValueError(f"the {name} simulation ran under other settings than the main one")
        spans.append(_span(r))
        _inside(*spans[-1], f"the {name} simulation")
    m = metrics(result, extended=False)  # nothing after endDate
    sub_m = {name: metrics(r, extended=False) for name, r in sorted(sub.items())}
    corr = to_submitted = None
    if pool is not None:
        view = PoolView.of(pool) if view is None else view
        against, submitted = view.inputs(pool)
        rule = _corr_rule(cfg)
        corr = correlation_check(result.pnl, m.sharpe, against, **rule)
        if submitted:
            to_submitted = correlation_check(result.pnl, m.sharpe, submitted, **rule).max_corr
    report = run_checks(result, m, sub_m, corr, dict(cfg))
    end = date.fromisoformat(result.settings.endDate)
    plateau = is_ladder(result.pnl, end, m.turnover, result.settings.delay, scale=PLATEAU_SCALE, cfg=dict(cfg),
                        annualization=result.conventions.annualization)
    per_year = tuple((int(r["year"]), float(r["sharpe"])) for r in yearly(result).iter_rows(named=True))
    return ScreenResult(m, sub_m, tuple(report.lines), report.status, corr, to_submitted, plateau, per_year,
                        years_gate(per_year, end.year), min(a for a, _ in spans), max(b for _, b in spans), view,
                        config_key(cfg))


def screen(candidate: Candidate, snapshot: SearchSnapshot, pool: Pool | None = None, *, view: PoolView | None = None,
           cfg: Mapping[str, Any] | None = None) -> ScreenResult:
    """Simulate ``candidate`` on the selection window of ``snapshot`` (search universe and sub-universes) and screen
    it (``evaluate``). Settings outside the selection window, or a snapshot whose selection window is not
    ``SELECTION_START`` -> ``SELECTION_END``, raise ``ValueError`` before anything is read."""
    _check_selection(snapshot.selection)
    s = candidate.settings
    start, end = date.fromisoformat(s.startDate), date.fromisoformat(s.endDate)
    if not SELECTION_START <= start <= end <= SELECTION_END:
        raise ValueError(f"candidate {candidate.hypothesis_id}/{candidate.attempt}/{candidate.variant} runs {start} -> "
                         f"{end}: screening reads only the selection window ({SELECTION_START} -> {SELECTION_END})")
    cfg = load_config() if cfg is None else cfg
    result = snapshot.simulate(candidate.expression, s)
    # the sub-universe runs are read for their PnL, turnover and counts only: no weights frame is built for them
    sub = {u: snapshot.simulate(candidate.expression, s, universe_override=u, keep_weights=False)
           for u in cfg["sub_universes"]}
    return evaluate(result, sub, pool=pool, view=view, cfg=cfg)


# -- a run -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Screening:
    """What ``screen_generation`` recorded: results by trial key in candidate order, the trials recorded as failed
    (trial key -> error), and why it stopped early ("" when it reached every candidate)."""

    results: dict[str, ScreenResult]
    failed: dict[str, str]
    stopped: str


def _recorded(trials: Iterable[Trial]) -> dict[str, ScreenResult]:
    return {t.key: ScreenResult.from_dict(t.result) for t in trials if t.status == "done"}


def run_inputs(state: RunState) -> tuple[PoolView | None, str] | None:
    """The pool view and check-config key the run's screens used; None before its first screen. Raises
    ``IncompatibleCheckpoint`` when its screens used more than one."""
    seen = {(r.pool_view, r.config_key) for r in _recorded(state.trials()).values()}
    if len(seen) > 1:
        raise IncompatibleCheckpoint(f"run {state.config.run_id}'s screens used {len(seen)} different pool views or "
                                     f"check configs")
    return next(iter(seen), None)


def screen_generation(state: RunState, generation: Generation, snapshot: SearchSnapshot, pool: Pool | None = None, *,
                      cfg: Mapping[str, Any] | None = None, against: Iterable[str] = DEFAULT_AGAINST,
                      view: PoolView | None = None) -> Screening:
    """Screen ``generation``'s candidates in order as trials of the run ``state`` (charged once each; a recorded
    result is reused). ``snapshot`` must be the run's. The run's first screen takes the pool view (members with a
    status in ``against``, and the submitted ones, with a digest of their data) and the config; later screens reuse
    that view and must have the same config, the same pool-or-none and a pool holding the view's data, else
    ``IncompatibleCheckpoint``, raised before anything is charged. ``view``: the pool view the run was set up with
    (``alphalab.search.run`` fixes it when the run starts); the first screen uses it instead of the pool's members
    now, the pool must hold its data, and a run whose screens used another view is refused, all before anything is
    charged. Stops at the run's budget, the hypothesis's cap or a finished run."""
    run_id, run_snap, ref = state.config.run_id, state.config.snapshot, snapshot.ref()
    if ref.key() != run_snap.key():
        raise IncompatibleCheckpoint(f"run {run_id} reads snapshot {run_snap.snapshot_id} ({run_snap.key()[:12]}), "
                                     f"not {ref.snapshot_id} ({ref.key()[:12]})")
    cfg = load_config() if cfg is None else cfg
    fixed = run_inputs(state)
    if view is not None:
        if pool is None:
            raise ValueError("a pool view needs its pool")
        if view.statuses != tuple(sorted(set(against))):
            raise IncompatibleCheckpoint(f"run {run_id}'s pool view compares with statuses {list(view.statuses)}, "
                                         f"not {sorted(set(against))}")
        if fixed is not None and fixed[0] != view:
            raise IncompatibleCheckpoint(f"run {run_id} was screened with another pool view than the one given")
        if fixed is None:
            try:
                view.inputs(pool)
            except PoolMismatch as e:
                raise IncompatibleCheckpoint(f"run {run_id} was set up against other pool data: {e}") from e
    if fixed is None:
        view = view if view is not None else None if pool is None else PoolView.of(pool, against)
    else:
        view, key = fixed
        if key != config_key(cfg):
            raise IncompatibleCheckpoint(f"the consultant-test config differs from the one run {run_id} screened with")
        if (view is None) != (pool is None):
            raise IncompatibleCheckpoint(f"run {run_id} was screened {'without' if view is None else 'with'} a pool; "
                                         f"resume it the same way")
        if view is not None and view.statuses != tuple(sorted(set(against))):
            raise IncompatibleCheckpoint(f"run {run_id} compares with pool statuses {list(view.statuses)}, not "
                                         f"{sorted(set(against))}")
        if view is not None:
            try:
                view.inputs(pool)
            except PoolMismatch as e:
                raise IncompatibleCheckpoint(f"run {run_id} was screened against other pool data: {e}") from e
    results: dict[str, ScreenResult] = {}
    failed: dict[str, str] = {}
    for c in generation.candidates:
        if trial_key(c.expression, c.settings, run_snap) != c.trial_key:  # checked before anything is charged
            raise IncompatibleCheckpoint(f"candidate {c.variant} of hypothesis {c.hypothesis_id} (attempt "
                                         f"{c.attempt}) does not match its trial key in run {run_id}")
        try:
            t = state.run_trial(c.hypothesis_id, c.expression, c.settings,
                                lambda c=c: screen(c, snapshot, pool, view=view, cfg=cfg).to_dict())
        except (BudgetExhausted, RunClosed) as e:
            return Screening(results, failed, str(e))
        if t.status == "failed":
            failed[t.key] = t.error or ""
        else:
            results[t.key] = ScreenResult.from_dict(t.result)
    return Screening(results, failed, "")


# -- ranking ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Neighbour:
    """An adjacent declared variant: its trial key, the axis it moves on and its value there, and its state:
    "clears" (PLATEAU_SCALE x the ladder), "below", or "absent" (declared, not screened)."""

    trial_key: str
    axis: str  # "window" or "neutralization"
    value: int | str
    state: str
    sharpe: float | None  # its in-sample Sharpe; None when absent


@dataclass(frozen=True)
class Stability:
    neighbours: tuple[Neighbour, ...]

    @property
    def passed(self) -> bool:
        return bool(self.neighbours) and all(n.state == "clears" for n in self.neighbours)

    @property
    def message(self) -> str:
        if not self.neighbours:
            return "no adjacent window or neutralization variant was declared"
        bad = [n for n in self.neighbours if n.state != "clears"]
        if not bad:
            return f"{len(self.neighbours)} adjacent variant(s) clear {PLATEAU_SCALE} x the IS ladder"
        return "; ".join(f"{n.axis} {n.value} " + (NOT_SCREENED if n.state == "absent" else
                                                     f"below {PLATEAU_SCALE} x the IS ladder (Sharpe {n.sharpe:.3f})")
                         for n in bad)


@dataclass(frozen=True)
class Ranked:
    """A declared trial after ranking, as the candidate of the hypothesis charged for it: its screen (None when not
    screened), its grid distance from its base, stability, the trials charged to its hypothesis, its pool score (None
    when not screened), why it is not eligible (empty when it is) and its rank among the eligible (1 = best; None
    when not eligible)."""

    candidate: Candidate
    result: ScreenResult | None
    distance: int
    stability: Stability
    trial_count: int
    score: float | None
    reasons: tuple[str, ...]
    rank: int | None = None

    @property
    def eligible(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict:
        gates = [] if self.result is None else [asdict(g) for g in self.result.gates(self.candidate.expected_sign)]
        return {"candidate": self.candidate.to_dict(),
                "result": None if self.result is None else self.result.to_dict(), "gates": gates,
                "distance": self.distance, "neighbours": [asdict(n) for n in self.stability.neighbours],
                "stable": self.stability.passed, "trial_count": self.trial_count, "score": self.score,
                "reasons": list(self.reasons), "rank": self.rank}


def _adjacent(values: Sequence, a, b) -> bool:
    return a in values and b in values and abs(values.index(a) - values.index(b)) == 1


def neighbours(candidate: Candidate, generation: Generation) -> list[tuple[str, Candidate]]:
    """(axis, candidate) for each declared variant of ``generation`` adjacent to ``candidate``: the next grid window
    either way at the same decay and neutralization, the next grid neutralization at the same window and decay."""
    grid, s = generation.grid, candidate.settings
    out = []
    for o in generation.candidates:
        os_ = o.settings
        if o.trial_key == candidate.trial_key or (os_.decay, os_.truncation) != (s.decay, s.truncation):
            continue
        if (os_.neutralization == s.neutralization and candidate.window is not None and o.window is not None
                and _adjacent(grid.windows, candidate.window, o.window)):
            out.append(("window", o))
        elif o.window == candidate.window and _adjacent(grid.neutralizations, s.neutralization, os_.neutralization):
            out.append(("neutralization", o))
    return out


def grid_distance(candidate: Candidate, generation: Generation) -> int:
    """Grid steps (window, decay, neutralization) from ``generation``'s base, the distance generation orders by."""
    grid, s, b = generation.grid, candidate.settings, generation.base.settings
    d = (abs(grid.decays.index(s.decay) - grid.decays.index(b.decay))
         + abs(grid.neutralizations.index(s.neutralization) - grid.neutralizations.index(b.neutralization)))
    if candidate.window is not None and generation.base.window is not None:
        d += abs(grid.windows.index(candidate.window) - grid.windows.index(generation.base.window))
    return d


def _stability(candidate: Candidate, generation: Generation, results: Mapping[str, ScreenResult]) -> Stability:
    out = []
    for axis, o in neighbours(candidate, generation):
        value = o.window if axis == "window" else o.settings.neutralization
        r = results.get(o.trial_key)
        if r is None:
            out.append(Neighbour(o.trial_key, axis, value, "absent", None))
        else:
            out.append(Neighbour(o.trial_key, axis, value, "clears" if r.plateau.passed else "below",
                                 r.metrics.sharpe))
    return Stability(tuple(out))


def _reasons(candidate: Candidate, trial: Trial | None, result: ScreenResult | None, stability: Stability,
             score: float | None) -> tuple[str, ...]:
    if result is None:
        return (f"screen failed: {trial.error}",) if trial is not None and trial.status == "failed" else (NOT_SCREENED,)
    out = [f"{ln.name}: {ln.message}" for ln in result.lines if not ln.passed]
    out += [f"{g.name}: {g.message}" for g in result.gates(candidate.expected_sign) if not g.passed]
    if not stability.passed:
        out.append(f"stability: {stability.message}")
    if not math.isfinite(score):
        out.append(f"score: not finite ({score})")
    return tuple(out)


def rank(generations: Iterable[Generation], trials: Iterable[Trial]) -> list[Ranked]:
    """Every declared trial, the eligible first in rank order, then the others in declaration order (hypothesis,
    attempt, variant). ``trials``: the run's trial records (``RunState.trials()``), what is known at selection time;
    every one, and every screen recorded in them, must lie inside the snapshot's selection window
    (``SELECTION_START`` -> ``SELECTION_END``), else ``ValueError``."""
    gens = sorted(generations, key=lambda g: (g.hypothesis_id, g.attempt))
    ids = [(g.hypothesis_id, g.attempt) for g in gens]
    if len(set(ids)) != len(ids):
        raise ValueError(f"repeated generation in {ids}")
    trials = list(trials)
    for t in trials:
        _inside(date.fromisoformat(t.settings.startDate), date.fromisoformat(t.settings.endDate),
                f"trial {t.seq} ({t.hypothesis_id})")
    results = _recorded(trials)
    for key, r in results.items():
        _inside(r.first_day, r.last_day, f"the screen of trial {key[:12]}")
    if len({(r.pool_view, r.config_key) for r in results.values()}) > 1:
        raise ValueError("the screens were made against different pool views or check configs")
    by_key = {t.key: t for t in trials}
    charged = Counter(t.hypothesis_id for t in trials)
    declared: dict[str, list[tuple[Candidate, Generation]]] = {}
    for g in gens:
        for c in g.candidates:
            declared.setdefault(c.trial_key, []).append((c, g))

    rows: list[Ranked] = []
    for key, decl in declared.items():
        t = by_key.get(key)
        if t is None:
            c, g = decl[0]
        else:  # the candidate of the hypothesis charged for the trial
            mine = [(c, g) for c, g in decl if c.hypothesis_id == t.hypothesis_id]
            if not mine:
                raise ValueError(f"trial {t.seq} was charged to hypothesis {t.hypothesis_id}, whose generations do "
                                 f"not declare it")
            c, g = mine[0]
        r = results.get(key)
        n = charged.get(c.hypothesis_id, 0)
        stab = _stability(c, g, results)
        sc = None if r is None else score_of(r.metrics.sharpe, r.metrics.fitness, n, r.max_corr_submitted)
        rows.append(Ranked(c, r, grid_distance(c, g), stab, n, sc, _reasons(c, t, r, stab, sc)))
    eligible = sorted((x for x in rows if x.eligible),
                      key=lambda x: (-x.score, x.distance, x.candidate.variant, x.candidate.hypothesis_id,
                                     x.candidate.attempt, x.candidate.trial_key))
    return [replace(x, rank=i) for i, x in enumerate(eligible, 1)] + [x for x in rows if not x.eligible]
