"""Screening for the alpha search: each candidate on the selection window through the local simulator and the
consultant checks, the robustness gates, and a ranking of the eligible candidates (design spec section 6.4, steps 5,
6 and 9).

``screen`` (one candidate) refuses settings outside the snapshot's selection window, so it never reads the holdout.
It simulates the candidate on the search universe and on each sub-universe of the consultant tests, compares its
daily PnL with the pool when one is given (``evaluate`` does the same from a simulation already made), and returns a
``ScreenResult``:

- every line of ``alphalab.brain.checks.run_checks`` and BRAIN's status message. The lines group into ``STAGES`` in
  the order of that message: weight, pool correlation, IS ladder (with the Sharpe line), fitness, turnover,
  sub-universe. ``first_failure`` is the first stage that fails, so it always names the check the message is about.
  The pool correlation applies when a pool is given and one of its members overlaps the candidate's PnL by
  ``MIN_OVERLAP`` days; otherwise its line passes with no value, as BRAIN's does before any submission.
- ``sign``: the in-sample Sharpe (the expression as written, long its higher values) has the candidate's expected
  sign. A candidate whose expected sign is -1 earns a negative Sharpe when its hypothesis holds: it passes this gate
  and fails the ladder; negating it is a revision.
- ``years``: of the last ``YEARS`` calendar years of the window, at most ``MAX_WEAK_YEARS`` have a non-positive
  Sharpe; a year without sessions counts as non-positive.
- ``plateau``: whether it clears ``PLATEAU_SCALE`` x the IS ladder, the bar its neighbours are held to. It is
  ``is_ladder`` at that scale, as in BRAIN's status bands: the PASS bars are scaled and the FAIL bar is not.
- ``max_corr_submitted``: the max PnL correlation with the pool's submitted alphas (None: nothing to compare with).

``screen_generation`` screens a generation's candidates in order as trials of the run (``RunState.run_trial``): each
is charged once and a resumed run reuses a recorded result instead of simulating again. It stops when the run's
budget or the hypothesis's trial cap is spent, leaving the remaining candidates unscreened.

``rank`` takes generations (their candidates are the predeclared variants) and the results available at selection
time, keyed by trial key. A candidate is eligible when every check line and both gates pass and it is stable: it has
at least one adjacent variant in its generation (the next grid window up or down at the same decay and
neutralization, or the next grid neutralization at the same window and decay) and every such variant was screened
and clears ``PLATEAU_SCALE`` x the ladder. A neighbour declared but not screened fails the gate, since without it a
spike cannot be told from a plateau. Eligible candidates are ordered by the pool score (``score_of``: in-sample
Sharpe and fitness, less a penalty for the trials of the hypothesis and for correlation with submitted alphas), best
first. Ties go to the variant nearest its base, then by hypothesis id, attempt and trial key, so the order never
depends on the order of the inputs. A ``ScreenResult`` holds nothing from the holdout, so neither does the ranking.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from typing import Any

import polars as pl

from alphalab.brain.checks import CheckLine, CorrResult, is_ladder, load_config, run_checks
from alphalab.brain.pool.admission import DEFAULT_AGAINST, correlation_check, pool_pnls
from alphalab.brain.pool.export import score_of
from alphalab.brain.pool.registry import Pool
from alphalab.search.generation import Candidate, Generation
from alphalab.search.run_state import BudgetExhausted, IncompatibleCheckpoint, RunClosed, RunState, trial_key
from alphalab.search.snapshot import SearchSnapshot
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


def _line(d: Mapping[str, Any]) -> CheckLine:
    return CheckLine(d["name"], d["passed"], d["value"], d["cutoff"], d["message"])


@dataclass(frozen=True)
class ScreenResult:
    """One candidate's screen on the selection window (see the module docstring). JSON round trip: ``to_dict`` /
    ``from_dict``; ``to_dict`` also writes ``stages`` and ``first_failure`` for readers of the run records."""

    metrics: Metrics  # in-window, on the search universe
    sub_metrics: Mapping[str, Metrics]  # per sub-universe of the consultant tests
    lines: tuple[CheckLine, ...]  # every run_checks line, in its order
    status: str  # BRAIN's status message of the first failing check; "" when every line passes
    correlation: CorrResult | None  # with the pool; None: no pool was given
    max_corr_submitted: float | None  # with the pool's submitted alphas; None: nothing to compare with
    plateau: CheckLine  # the IS ladder at PLATEAU_SCALE
    yearly_sharpe: tuple[tuple[int, float], ...]  # (year, Sharpe) of every calendar year of the window
    sign: Gate
    years: Gate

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

    @property
    def gates(self) -> tuple[Gate, Gate]:
        return self.sign, self.years

    def to_dict(self) -> dict:
        return {"metrics": asdict(self.metrics),
                "sub_metrics": {k: asdict(v) for k, v in sorted(self.sub_metrics.items())},
                "lines": [asdict(ln) for ln in self.lines], "status": self.status,
                "stages": self.stages, "first_failure": self.first_failure,
                "correlation": None if self.correlation is None else asdict(self.correlation),
                "max_corr_submitted": self.max_corr_submitted, "plateau": asdict(self.plateau),
                "yearly_sharpe": [[y, s] for y, s in self.yearly_sharpe],
                "sign": asdict(self.sign), "years": asdict(self.years)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ScreenResult:
        c = d["correlation"]
        return cls(metrics=Metrics(**d["metrics"]),
                   sub_metrics={k: Metrics(**v) for k, v in d["sub_metrics"].items()},
                   lines=tuple(_line(ln) for ln in d["lines"]), status=d["status"],
                   correlation=None if c is None else CorrResult(c["passed"], c["max_corr"], c["max_corr_id"],
                                                                 list(c["blocking"])),
                   max_corr_submitted=d["max_corr_submitted"], plateau=_line(d["plateau"]),
                   yearly_sharpe=tuple((int(y), float(s)) for y, s in d["yearly_sharpe"]),
                   sign=Gate(**d["sign"]), years=Gate(**d["years"]))


Others = Mapping[str, tuple[pl.DataFrame, float]]  # id -> (IS daily PnL, IS Sharpe), as correlation_check takes


def evaluate(result: SimResult, sub: Mapping[str, Metrics], expected_sign: int, *, others: Others | None = None,
             submitted: Others | None = None, cfg: Mapping[str, Any] | None = None) -> ScreenResult:
    """The screen of a selection-window simulation ``result`` and its sub-universe metrics ``sub``.

    ``others``: the alphas the pool-correlation check compares with (None: no pool, the line passes unchecked);
    ``submitted``: the submitted alphas for ``max_corr_submitted`` (None or empty: nothing to compare with).
    ``cfg``: the consultant-test config (default ``load_config()``)."""
    cfg = load_config() if cfg is None else cfg
    m = metrics(result, extended=False)  # nothing after endDate
    corr = None if others is None else correlation_check(result.pnl, m.sharpe, others)
    to_submitted = correlation_check(result.pnl, m.sharpe, submitted).max_corr if submitted else None
    report = run_checks(result, m, dict(sub), corr, dict(cfg))
    end = date.fromisoformat(result.settings.endDate)
    plateau = is_ladder(result.pnl, end, m.turnover, result.settings.delay, scale=PLATEAU_SCALE, cfg=dict(cfg),
                        annualization=result.conventions.annualization)
    per_year = tuple((int(r["year"]), float(r["sharpe"])) for r in yearly(result).iter_rows(named=True))
    return ScreenResult(m, dict(sorted(sub.items())), tuple(report.lines), report.status, corr, to_submitted, plateau,
                        per_year, sign_gate(m.sharpe, expected_sign), years_gate(per_year, end.year))


def screen(candidate: Candidate, snapshot: SearchSnapshot, pool: Pool | None = None, *,
           cfg: Mapping[str, Any] | None = None, against: Iterable[str] = DEFAULT_AGAINST) -> ScreenResult:
    """Simulate ``candidate`` on the selection window of ``snapshot`` (search universe and sub-universes) and screen
    it; ``pool``: compare with its members of status ``against`` and its submitted alphas. Settings outside the
    selection window raise ``ValueError`` before anything is read."""
    s = candidate.settings
    start, end = date.fromisoformat(s.startDate), date.fromisoformat(s.endDate)
    sel = snapshot.selection
    if not sel.contains(start, end):
        raise ValueError(f"candidate {candidate.hypothesis_id}/{candidate.attempt}/{candidate.variant} runs {start} -> "
                         f"{end}: screening reads only the selection window ({sel.start} -> {sel.bound})")
    cfg = load_config() if cfg is None else cfg
    result = snapshot.simulate(candidate.expression, s)
    sub = {u: metrics(snapshot.simulate(candidate.expression, s, universe_override=u), extended=False)
           for u in cfg["sub_universes"]}
    others = None if pool is None else pool_pnls(pool, against)
    submitted = None if pool is None else pool_pnls(pool, {"submitted"})
    return evaluate(result, sub, candidate.expected_sign, others=others, submitted=submitted, cfg=cfg)


@dataclass(frozen=True)
class Screening:
    """What ``screen_generation`` recorded: results by trial key in candidate order, the trials recorded as failed
    (trial key -> error), and why it stopped early ("" when it reached every candidate)."""

    results: dict[str, ScreenResult]
    failed: dict[str, str]
    stopped: str


def screen_generation(state: RunState, generation: Generation, snapshot: SearchSnapshot, pool: Pool | None = None, *,
                      cfg: Mapping[str, Any] | None = None, against: Iterable[str] = DEFAULT_AGAINST) -> Screening:
    """Screen ``generation``'s candidates in order as trials of the run ``state`` (charged once each; a recorded
    result is reused). ``snapshot`` must be the run's (``IncompatibleCheckpoint`` otherwise). Stops at the run's
    budget, the hypothesis's cap or a finished run."""
    run_snap, ref = state.config.snapshot, snapshot.ref()
    if ref.key() != run_snap.key():
        raise IncompatibleCheckpoint(f"run {state.config.run_id} reads snapshot {run_snap.snapshot_id} "
                                     f"({run_snap.key()[:12]}), not {ref.snapshot_id} ({ref.key()[:12]})")
    against = frozenset(against)
    results: dict[str, ScreenResult] = {}
    failed: dict[str, str] = {}
    for c in generation.candidates:
        if trial_key(c.expression, c.settings, run_snap) != c.trial_key:  # checked before anything is charged
            raise IncompatibleCheckpoint(f"candidate {c.variant} of hypothesis {c.hypothesis_id} (attempt "
                                         f"{c.attempt}) does not match its trial key in run {state.config.run_id}")
        try:
            t = state.run_trial(c.hypothesis_id, c.expression, c.settings,
                                lambda c=c: screen(c, snapshot, pool, cfg=cfg, against=against).to_dict())
        except (BudgetExhausted, RunClosed) as e:
            return Screening(results, failed, str(e))
        if t.status == "failed":
            failed[t.key] = t.error or ""
        else:
            results[t.key] = ScreenResult.from_dict(t.result)
    return Screening(results, failed, "")


# -- ranking -------------------------------------------------------------------------------------------------------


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
    """A declared candidate after ranking: its screen (None when not screened), stability, the trials counted for
    its hypothesis, its pool score (None when not screened), why it is not eligible (empty when it is) and its
    rank among the eligible (1 = best; None when not eligible)."""

    candidate: Candidate
    result: ScreenResult | None
    stability: Stability
    trial_count: int
    score: float | None
    reasons: tuple[str, ...]
    rank: int | None = None

    @property
    def eligible(self) -> bool:
        return not self.reasons

    def to_dict(self) -> dict:
        return {"candidate": self.candidate.to_dict(),
                "result": None if self.result is None else self.result.to_dict(),
                "neighbours": [asdict(n) for n in self.stability.neighbours], "stable": self.stability.passed,
                "trial_count": self.trial_count, "score": self.score, "reasons": list(self.reasons),
                "rank": self.rank}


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


def _reasons(result: ScreenResult | None, stability: Stability, score: float | None) -> tuple[str, ...]:
    if result is None:
        return (NOT_SCREENED,)
    out = [f"{ln.name}: {ln.message}" for ln in result.lines if not ln.passed]
    out += [f"{g.name}: {g.message}" for g in result.gates if not g.passed]
    if not stability.passed:
        out.append(f"stability: {stability.message}")
    if not math.isfinite(score):
        out.append(f"score: not finite ({score})")
    return tuple(out)


def charged_trials(state: RunState) -> dict[str, int]:
    """Hypothesis id -> the trials the run charged to it, for ``rank``'s ``trial_counts``."""
    return dict(Counter(t.hypothesis_id for t in state.trials()))


def rank(generations: Iterable[Generation], results: Mapping[str, ScreenResult],
         trial_counts: Mapping[str, int] | None = None) -> list[Ranked]:
    """Every declared candidate, the eligible first in rank order, then the others by hypothesis, attempt and
    variant. ``results``: trial key -> screen, what is known at selection time. ``trial_counts``: hypothesis id ->
    trials made for it (e.g. ``charged_trials``); default, the distinct trials of its candidates in ``results``.
    A trial declared again by a later generation is ranked once, where first declared."""
    gens = sorted(generations, key=lambda g: (g.hypothesis_id, g.attempt))
    ids = [(g.hypothesis_id, g.attempt) for g in gens]
    if len(set(ids)) != len(ids):
        raise ValueError(f"repeated generation in {ids}")
    if trial_counts is None:
        screened = {(c.hypothesis_id, c.trial_key) for g in gens for c in g.candidates if c.trial_key in results}
        trial_counts = Counter(h for h, _ in screened)
    rows: list[Ranked] = []
    seen: set[str] = set()
    for g in gens:
        for c in g.candidates:
            if c.trial_key in seen:
                continue
            seen.add(c.trial_key)
            r = results.get(c.trial_key)
            n = trial_counts.get(c.hypothesis_id)
            if r is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
                raise ValueError(f"hypothesis {c.hypothesis_id} has a screened candidate but trial count {n!r}")
            stab = _stability(c, g, results)
            sc = None if r is None else score_of(r.metrics.sharpe, r.metrics.fitness, n, r.max_corr_submitted)
            rows.append(Ranked(c, r, stab, n or 0, sc, _reasons(r, stab, sc)))
    eligible = sorted((x for x in rows if x.eligible),
                      key=lambda x: (-x.score, x.candidate.variant, x.candidate.hypothesis_id, x.candidate.attempt,
                                     x.candidate.trial_key))
    return [replace(x, rank=i) for i, x in enumerate(eligible, 1)] + [x for x in rows if not x.eligible]
