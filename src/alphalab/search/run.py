"""One budgeted search run (design spec section 6.4): generation, screening, up to three targeted revisions per
hypothesis, the crowding prior, and a frozen shortlist. ``alab search run`` (``alphalab.search.cli``) drives it.

**The plan.** What the loop decides beyond the ``RunConfig`` is fixed when the run starts and saved with its records
(``setup_records``, written with the run's creation: ``RunState.open(..., records=...)``), so a resumed run follows it
whatever changed since: the order in which the hypotheses get the budget, how many revisions each may have (at most
``MAX_REVISIONS``), how many candidates each attempt declares, the variant grid, the field descriptions and operators
the requests use, and whether screens compare with the factor pool. A run reopened with another plan raises
``IncompatibleCheckpoint``. With the plan, in the same transaction, go the screening inputs: the pool view (the pool
members the screens compare with, and a digest of their data; ``screening.PoolView``) and the consultant-test config
key. Every screen of the run uses that view, the first one included, and a run resumed with a pool that does not
hold the view's data or with another config is refused before anything is asked or charged; a pool that has only
gained members since compares the same.

**The crowding prior** (spec 6.4 step 8) orders the hypotheses; it never makes one ineligible. Its inputs are
approved private local artifacts, read when the run starts: the BRAIN field catalog export (``alphaCount`` per field:
a field with ``CROWDING_BAND`` (50 to 1,000) alphas costs nothing, one below or above costs the decades it lies
outside the band; a field without a count costs nothing) and the factor pool's BRAIN feedback (each entry that failed
the production correlation and has the hypothesis's id as its card id, or the same fields, costs
``FEEDBACK_WEIGHT``). A hypothesis's penalty is the mean field cost plus the feedback cost; lower goes first, and
ties keep the order the hypotheses were given in. With no catalog and no feedback (an empty history) every penalty
is zero, so the order is the given order: the deterministic fallback. BRAIN measures the production correlation on
its own recent period, which can overlap the snapshot's holdout, so the plan records each feedback entry it used
with the date it was recorded (``prod_corr_feedback``): a held-out claim can check what the prior may have seen.

**The loop** runs in rounds: round 0 is each hypothesis's base generation in plan order, round r its revision r for
each hypothesis still open. An attempt is a generation (``SubscriptionRouter.generate_for_run``, the saved one when
the run has it) whose candidates are screened as trials of the run (``screening.screen_generation``), then ranked
with every trial of the run (``screening.rank``). After each attempt the hypothesis is:

- ``qualified``: one of its candidates is eligible (every check line, the sign, years and stability gates pass);
- ``revisions_used``: its last allowed attempt failed too;
- ``cap_reached``: the hypothesis has charged its trial cap;
- otherwise revised: the next attempt's request carries feedback built from the local failure of this one (its
  strongest variant's BRAIN-style status, metrics, failed lines and gates, a targeted hint) and the templates
  already tried. An answer the router refused (``InvalidResponse``, ``InvalidCandidate``) uses up its attempt; the
  next request carries the refusal from the run's provider log.

These depend only on the hypothesis's own records, which later attempts of other hypotheses never change. The run
budget is checked when an attempt is about to be asked for: with nothing left the hypothesis ends ``budget_spent``
(the cap is checked first, so a hypothesis at its cap ends ``cap_reached`` whatever the budget). So the outcome
recorded for a hypothesis does not depend on when the run was stopped and resumed.

Each attempt declares ``min(variants, the hypothesis's remaining cap)`` candidates. A candidate whose trial another
hypothesis already charged costs nothing; the attempt is still described (and its revision prompted) from that
trial's screen, but only the hypothesis charged for a trial can qualify with it (``screening.rank``). A candidate
whose simulation raises an ordinary error (``SearchSnapshot.simulate`` itself, not the checks around it) is recorded
as a failed trial (it is never simulated again) and the screen goes on; an ``OSError``, ``MemoryError``, a changed
lake input (``InputChanged``) or a snapshot error from the simulation propagates, as does any error outside it.

**Stops and resumes.** Everything the loop decides is rebuilt from the run's records, so a resumed run makes the
same claims in the same order as one never stopped, and ends with the same records and shortlist: an attempt the
records already hold (a saved generation, a logged refusal) is followed as made, so only the newest attempt of each
hypothesis is decided from the run's state. When no provider can answer the router stops the run
(``status == "stopped"``, ``reopens_at``). When the providers gave no answer while one was still open (a timeout, a
failed call), the run stops at that attempt too, so no later hypothesis spends the budget in its place; a resume asks
for it again first. An interruption (``KeyboardInterrupt``; the CLI turns SIGTERM into one), from the setup checks
to the shortlist's freeze, stops the run and propagates; a trial it cut off is evaluated again on resume without
being charged again.

**The shortlist.** When every hypothesis is settled, or the budget is spent, the run closes in one transaction
(``RunState.finish``) with its frozen shortlist and its report. The shortlist is the run's one shortlist, the one
held-out measurement reads (``alphalab.search.holdout``: ``select``, each hypothesis's best-ranked eligible candidate
in rank order, frozen as ``frozen_record``). The report (record ``report``) lists the same candidates in the same
order, each with its attribution (citation, provider, rationale, signs, attempt), metrics and score; per hypothesis,
its outcome, attempts, refusals, charges and first failures; the run's trial and provider-call counts. ``empty`` is
True with a ``reason`` when nothing qualified. The user runs any BRAIN simulation: nothing here calls BRAIN.

PRIVATE: the plan, the feedback, the report and the shortlist hold expressions, field ids and catalog counts; they
live only in the run's records (``alphalab/search/runs/<run_id>/run.db``), never in git.
"""
from __future__ import annotations

import contextlib
import csv
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from alphalab.brain.checks import load_config
from alphalab.brain.pool.admission import DEFAULT_AGAINST
from alphalab.lake.client import InputChanged
from alphalab.search.generation import (
    MAX_CANDIDATES,
    FieldInfo,
    Generation,
    InvalidCandidate,
    InvalidResponse,
    VariantGrid,
)
from alphalab.search.holdout import frozen_record, ranked, select
from alphalab.search.providers import ProviderError, ProvidersExhausted
from alphalab.search.run_state import Hypothesis, IncompatibleCheckpoint, RunConfig, RunState, RunStateError
from alphalab.search.screening import (
    PoolMismatch,
    PoolView,
    Ranked,
    Screening,
    config_key,
    rank,
    screen_generation,
)
from alphalab.search.snapshot import SELECTION_END, SELECTION_START, SnapshotError

MAX_REVISIONS = 3  # targeted revisions per hypothesis (design spec 6.4 step 7)
DEFAULT_VARIANTS = 5  # candidates per attempt: the base and its four nearest variants on the default grid
CROWDING_BAND = (50, 1000)  # BRAIN alpha counts the crowding prior prefers (design spec 6.4 step 8)
FEEDBACK_WEIGHT = 1.0  # penalty per pool entry like the hypothesis that failed BRAIN's production correlation
PLAN, SCREENING, REPORT = "plan", "screening", "report"  # the run records this module writes (and the shortlist)
POOL_STATUSES = ("candidate", "pooled", "handed_off", "brain_checked", "submitted", "rejected")
REFUSALS = ("invalid_response", "invalid_candidate")  # provider log outcomes of a refused answer
QUALIFIED, BUDGET, CAP, REVISIONS_USED = "qualified", "budget_spent", "cap_reached", "revisions_used"
ERROR_CHARS = 500  # what a failed trial keeps of its error

HINTS = {
    "weight": "Too much weight sits on a few stocks: make the signal cross-sectional (rank it) or damp extreme "
              "values so the book spreads across many names.",
    "correlation": "It is too close to alphas already in the pool: change the construction (another transformation "
                   "of the inputs, or neutralize it within groups), not only the lookback.",
    "ladder": "The Sharpe is too low: capture the mechanism more cleanly (a better-scaled measure, a cross-sectional "
              "rank, another lookback structure).",
    "fitness": "Fitness is low: the returns are small for the turnover; make the signal stronger or steadier.",
    "turnover": "Turnover is out of range: smooth the signal over time (an average or decayed sum over the lookback) "
                "if it trades too much, or let it react faster if it trades too little.",
    "sub_universe": "It does not hold in the larger-cap sub-universes (TOP1000, TOP500): do not rely on the "
                    "smallest stocks.",
    "sign": "The Sharpe has the opposite sign to the one you expected: check the expression's direction against the "
            "mechanism.",
    "years": "It lost money in more than one of the last five in-sample years: look for a steadier construction.",
    "stability": "Its neighbouring variants (the adjacent lookback or neutralization) are much weaker, so this is a "
                 "spike, not a plateau: prefer a construction that holds across lookbacks.",
    "negate": "Its Sharpe is negative, as you expected, but an alpha must earn a positive Sharpe as written: negate "
              "the expression and answer with expected_sign +1.",
    "screen_failed": "No variant could be simulated: write an expression that runs on every session of real data.",
    "score": "Its score is not finite: avoid expressions whose values can be infinite.",
}


# -- the crowding prior ------------------------------------------------------------------------------------------


def load_alpha_counts(path: str | Path) -> dict[str, int]:
    """field id -> BRAIN alpha count from the field catalog export (PRIVATE, local): a CSV with ``id`` and
    ``alphaCount`` columns. Rows without a readable count are left out."""
    out: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "alphaCount"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: expected the columns id and alphaCount")
        for row in reader:
            fid = (row.get("id") or "").strip()
            try:
                n = float((row.get("alphaCount") or "").strip())
            except ValueError:
                continue
            if fid and math.isfinite(n) and n >= 0:
                out[fid] = int(n)
    return out


def prod_corr_feedback(pool: Any) -> list[dict]:
    """Each factor pool entry whose recorded BRAIN feedback failed the production correlation, in pool order: its
    pool id, card id, sorted fields and when the feedback was recorded (BRAIN's correlation period ends no later)."""
    out = []
    for m in pool.members(set(POOL_STATUSES)):
        fb = m.feedback or {}
        if fb.get("prod_corr_passed") is False:
            out.append({"pool_id": m.pool_id, "card_id": m.card_id, "fields": sorted(m.fields),
                        "recorded_at": fb.get("recorded_at")})
    return out


def prod_corr_failures(pool: Any) -> list[tuple[str | None, tuple[str, ...]]]:
    """(card id, sorted fields) of each factor pool entry whose recorded BRAIN feedback failed the production
    correlation, in pool order: the crowding prior's ``failures``."""
    return [(f["card_id"], tuple(f["fields"])) for f in prod_corr_feedback(pool)]


def field_penalty(count: int | None, band: tuple[int, int] = CROWDING_BAND) -> float:
    """How far a field's BRAIN alpha count lies outside ``band``, in decades (0 inside it, or without a count)."""
    if count is None:
        return 0.0
    lo, hi = band
    if count < lo:
        return math.log10(lo) - math.log10(max(count, 1))
    if count > hi:
        return math.log10(count) - math.log10(hi)
    return 0.0


def crowding_prior(
    hypotheses: Sequence[Hypothesis],
    alpha_counts: Mapping[str, int] | None = None,
    failures: Iterable[tuple[str | None, Sequence[str]]] = (),
) -> tuple[tuple[str, ...], dict[str, dict]]:
    """The order the hypotheses get the budget (lowest penalty first, ties in the given order) and, per hypothesis,
    what decided it: its position as given, its fields' alpha counts (None: unknown), the mean field penalty, the
    production-correlation failures like it and the total penalty. Empty inputs give the given order."""
    counts = alpha_counts or {}
    failed = [(card, tuple(sorted(fields))) for card, fields in failures]
    prior: dict[str, dict] = {}
    for i, h in enumerate(hypotheses):
        known = {f: counts.get(f) for f in h.fields}
        fp = sum(field_penalty(n) for n in known.values()) / len(h.fields)
        k = sum(1 for card, fields in failed if card == h.hypothesis_id or fields == tuple(sorted(h.fields)))
        prior[h.hypothesis_id] = {"position": i, "alpha_counts": known, "field_penalty": round(fp, 6),
                                  "prod_corr_failures": k, "penalty": round(fp + FEEDBACK_WEIGHT * k, 6)}
    order = tuple(sorted(prior, key=lambda hid: (prior[hid]["penalty"], prior[hid]["position"])))
    return order, prior


# -- the plan --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchPlan:
    """What the loop decides beyond the ``RunConfig``, fixed when the run starts (see the module docstring)."""

    order: tuple[str, ...]  # hypothesis ids, in the order they get the budget
    revisions: int = MAX_REVISIONS
    variants: int = DEFAULT_VARIANTS  # candidates declared per attempt (fewer when the hypothesis's cap is nearer)
    grid: VariantGrid = VariantGrid()
    fields: tuple[FieldInfo, ...] = ()  # catalog descriptions of the request fields (absent: MATRIX, none)
    operators: tuple[str, ...] | None = None  # the account's operators; None: every one the local DSL implements
    extra_fields: tuple[str, ...] = ()  # snapshot fields every request may also read (e.g. a group field)
    pool: bool = False  # screens compare with the factor pool
    against: tuple[str, ...] = tuple(sorted(DEFAULT_AGAINST))  # pool statuses the correlation check compares with
    prior: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # crowding_prior's detail
    inputs: Mapping[str, Any] = field(default_factory=dict)  # where the prior and the descriptions came from

    def __post_init__(self) -> None:
        object.__setattr__(self, "order", tuple(self.order))
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "extra_fields", tuple(self.extra_fields))
        object.__setattr__(self, "against", tuple(sorted(set(self.against))))
        if self.operators is not None:
            object.__setattr__(self, "operators", tuple(sorted(set(self.operators))))
        if not self.order or len(set(self.order)) != len(self.order):
            raise ValueError(f"the plan's order must name each hypothesis once, got {list(self.order)}")
        if isinstance(self.revisions, bool) or not isinstance(self.revisions, int) or \
                not 0 <= self.revisions <= MAX_REVISIONS:
            raise ValueError(f"revisions must be 0 to {MAX_REVISIONS}, got {self.revisions!r}")
        if isinstance(self.variants, bool) or not isinstance(self.variants, int) or \
                not 1 <= self.variants <= MAX_CANDIDATES:
            raise ValueError(f"variants must be 1 to {MAX_CANDIDATES}, got {self.variants!r}")

    def check(self, config: RunConfig) -> None:
        """The plan must order exactly the run's hypotheses."""
        ids = [h.hypothesis_id for h in config.hypotheses]
        if sorted(self.order) != sorted(ids):
            raise ValueError(f"the plan orders {sorted(self.order)}, the run has {sorted(ids)}")

    def catalog(self) -> dict[str, FieldInfo]:
        return {f.field_id: f for f in self.fields}

    def to_dict(self) -> dict:
        return {"order": list(self.order), "revisions": self.revisions, "variants": self.variants,
                "grid": self.grid.to_dict(), "fields": [asdict(f) for f in self.fields],
                "operators": None if self.operators is None else list(self.operators),
                "extra_fields": list(self.extra_fields), "pool": self.pool, "against": list(self.against),
                "prior": {k: dict(v) for k, v in self.prior.items()}, "inputs": dict(self.inputs)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SearchPlan:
        return cls(order=tuple(d["order"]), revisions=d["revisions"], variants=d["variants"],
                   grid=VariantGrid.from_dict(d["grid"]), fields=tuple(FieldInfo(**f) for f in d["fields"]),
                   operators=None if d["operators"] is None else tuple(d["operators"]),
                   extra_fields=tuple(d["extra_fields"]), pool=d["pool"], against=tuple(d["against"]),
                   prior=d["prior"], inputs=d["inputs"])


# -- what happened -----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchOutcome:
    """``status``: ``finished`` (the shortlist is frozen) or ``stopped`` (resume later: ``reason`` says why,
    ``reopens_at`` when a provider is expected back). ``report``: the run's report (its ``selected`` are the frozen
    shortlist's candidates, in its order) when finished, else the same shape for the run so far."""

    status: str
    reason: str
    report: dict
    reopens_at: datetime | None = None

    @property
    def shortlist(self) -> list[dict]:
        return list(self.report.get("selected", []))


@dataclass
class _Card:
    """A hypothesis's progress in this session, rebuilt from the run's records."""

    hypothesis: Hypothesis
    attempt: int = 0  # the next attempt to make
    feedback: str = ""  # for that attempt's request
    outcome: str = ""  # "" while open, else QUALIFIED, BUDGET, CAP or REVISIONS_USED
    error: str = ""  # a provider failed this session: left open until the next one
    revised_for: str = ""  # why the next attempt is a revision
    attempts: list[dict] = field(default_factory=list)


def _failure(row: Ranked) -> str:
    """The first thing that keeps ``row`` from being eligible ("" when it is)."""
    r = row.result
    if r is None:
        return "screen_failed" if row.reasons and row.reasons[0].startswith("screen failed") else "not_screened"
    if r.first_failure:
        return r.first_failure
    sign, years = r.gates(row.candidate.expected_sign)
    if not sign.passed:
        return "sign"
    if not years.passed:
        return "years"
    if not row.stability.passed:
        return "stability"
    return "score" if row.reasons else ""


def _hint(row: Ranked) -> str:
    stage = _failure(row)
    r = row.result
    if stage == "ladder" and r is not None and r.metrics.sharpe < 0 and row.candidate.expected_sign < 0:
        return HINTS["negate"]
    return HINTS.get(stage, "")


def _strongest(rows: Sequence[Ranked]) -> Ranked | None:
    """The screened row whose Sharpe goes furthest in its expected direction (then the lowest variant)."""
    screened = [r for r in rows if r.result is not None and math.isfinite(r.result.metrics.sharpe)]
    if not screened:
        return None
    return min(screened, key=lambda r: (-r.result.metrics.sharpe * r.candidate.expected_sign, r.candidate.variant))


def _header(next_attempt: int, revisions: int, tried: Sequence[str]) -> list[str]:
    lines = [f"This is revision {next_attempt} of at most {revisions} for this hypothesis."]
    if tried:
        lines += ["Templates already tried (do not answer with any of them again):", *(f"- {t}" for t in tried)]
    return lines


def revision_feedback(next_attempt: int, revisions: int, tried: Sequence[str], generation: Generation,
                      rows: Sequence[Ranked]) -> str:
    """The feedback for revision ``next_attempt`` after ``generation`` (the last attempt), screened as ``rows`` (its
    candidates after ranking): the local failure of its strongest variant and a targeted hint."""
    lines = _header(next_attempt, revisions, tried)
    lines.append(f"Your last template, {generation.template}, was screened on the selection window "
                 f"({SELECTION_START} to {SELECTION_END}) in {len(rows)} variant(s); none qualified.")
    best = _strongest(rows)
    if best is None:
        errors = sorted({x.reasons[0] for x in rows if x.reasons})
        lines.append("No variant could be screened: " + ("; ".join(errors)[:ERROR_CHARS] or "no result"))
        lines.append(f"Suggested change: {HINTS['screen_failed']}")
        return "\n".join(lines)
    c, m = best.candidate, best.result.metrics
    window = "none" if c.window is None else c.window
    lines += [
        f"Its strongest variant (window {window}, decay {c.settings.decay}, neutralization "
        f"{c.settings.neutralization}): BRAIN-style status \"{best.result.status or 'every check passed'}\".",
        f"Metrics: Sharpe {m.sharpe:.2f}, fitness {m.fitness:.2f}, turnover {m.turnover:.1%}, returns "
        f"{m.returns:.1%}, max drawdown {m.drawdown:.1%}, margin {m.margin_bps:.1f} bps.",
        "What failed:", *(f"- {reason}" for reason in best.reasons),
    ]
    if hint := _hint(best):
        lines.append(f"Suggested change: {hint}")
    return "\n".join(lines)


def refusal_feedback(next_attempt: int, revisions: int, tried: Sequence[str], refusal: Mapping[str, Any]) -> str:
    """The feedback for revision ``next_attempt`` after an answer the local checks refused (its provider log entry)."""
    lines = _header(next_attempt, revisions, tried)
    detail = refusal.get("detail") if isinstance(refusal.get("detail"), Mapping) else {}
    why = detail.get("error") or refusal.get("outcome", "refused")
    lines += [f"Your last answer was refused by the local checks before any simulation: {why}",
              "Suggested change: answer with one expression that uses only the listed fields and operators, writes "
              "its lookback as WINDOW and reads no later session."]
    return "\n".join(lines)


# -- the loop ------------------------------------------------------------------------------------------------------


def _generations(state: RunState) -> list[Generation]:
    return [Generation.from_dict(g["record"]) for g in state.generations()]


def _refusal(state: RunState, hypothesis_id: str, attempt: int) -> dict | None:
    """The provider log entry of a refused answer for this attempt, if any."""
    return next((c for c in state.provider_calls() if c["hypothesis_id"] == hypothesis_id and c["attempt"] == attempt
                 and c["outcome"] in REFUSALS), None)


class _SimulationFailed(Exception):
    """A candidate's simulation raised ``error``."""

    def __init__(self, error: Exception):
        self.error = error
        super().__init__(f"{type(error).__name__}: {error}")


class _Simulating:
    """The run's snapshot, with an ordinary error from a candidate's simulation raised as ``_SimulationFailed``, so
    only that error fails the candidate's trial."""

    def __init__(self, snapshot: Any):
        self._snapshot = snapshot

    def __getattr__(self, name: str) -> Any:
        return getattr(self._snapshot, name)

    def simulate(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return self._snapshot.simulate(*args, **kwargs)
        except (OSError, MemoryError, InputChanged, SnapshotError):
            raise
        except Exception as e:
            raise _SimulationFailed(e) from e


def _raised(state: RunState, generation: Generation) -> str | None:
    """The trial ``screen_generation`` was evaluating when it raised: the first of the generation's candidates, in
    order, that is not completed, when it is running (None when that candidate was never claimed)."""
    for c in generation.candidates:
        t = state.get(c.trial_key)
        if t is None:
            return None
        if not t.completed:
            return t.key
    return None


class _Unanswered(Exception):
    """The providers gave no answer for an attempt while one was still open: the run stops there."""


class _Search:
    def __init__(self, state: RunState, snapshot: Any, router: Any, plan: SearchPlan, pool: Any,
                 view: PoolView | None, cfg: Mapping[str, Any], progress: Callable[[str], None]):
        self.state, self.snapshot, self.router, self.plan = state, _Simulating(snapshot), router, plan
        self.pool, self.view, self.cfg, self.progress = pool, view, cfg, progress
        self.cards = {hid: _Card(state.config.hypothesis(hid)) for hid in plan.order}

    def charged(self, hid: str) -> int:
        return len(self.state.trials(hid))

    def tried(self, hid: str, upto: int) -> list[str]:
        return [g.template for g in _generations(self.state) if g.hypothesis_id == hid and g.attempt <= upto]

    def screen(self, gen: Generation) -> Screening:
        while True:
            try:
                return screen_generation(self.state, gen, self.snapshot, self.pool, cfg=self.cfg,
                                         against=self.plan.against, view=self.view)
            except _SimulationFailed as e:  # the candidate's simulation failed: record it, never simulate it again
                key = _raised(self.state, gen)
                if key is None:
                    raise e.error from None
                self.state.fail(key, str(e)[:ERROR_CHARS])

    def made(self, hid: str, k: int) -> bool:
        """The run's records hold attempt ``k`` of ``hid``: a saved generation or a logged refusal."""
        return self.state.generation(hid, k) is not None or _refusal(self.state, hid, k) is not None

    def advance(self, card: _Card, k: int, feedback: str, why: str) -> None:
        h = card.hypothesis
        if self.made(h.hypothesis_id, k + 1):  # the run already revised here: follow its records
            card.attempt, card.feedback, card.revised_for = k + 1, feedback, why
        elif k >= self.plan.revisions:
            card.outcome = REVISIONS_USED
        elif self.charged(h.hypothesis_id) >= h.trial_cap:
            card.outcome = CAP
        else:
            card.attempt, card.feedback, card.revised_for = k + 1, feedback, why

    def step(self, card: _Card) -> None:
        h, k, state = card.hypothesis, card.attempt, self.state
        hid = h.hypothesis_id
        saved = state.generation(hid, k) is not None
        refusal = None if saved else _refusal(state, hid, k)
        if not saved and refusal is None:
            if self.charged(hid) >= h.trial_cap:
                card.outcome = CAP
                return
            if state.remaining <= 0:
                card.outcome = BUDGET
                return
        gen = None
        if refusal is None:
            limit = min(self.plan.variants, h.trial_cap - self.charged(hid), self.plan.grid.cap)
            try:
                gen = self.router.generate_for_run(
                    state, hid, catalog=self.plan.catalog(), operators=self.plan.operators,
                    extra_fields=self.plan.extra_fields, grid=self.plan.grid, limit=max(limit, 1), attempt=k,
                    feedback=card.feedback)
            except (InvalidResponse, InvalidCandidate) as e:
                refusal = _refusal(state, hid, k) or {"outcome": REFUSALS[isinstance(e, InvalidCandidate)],
                                                      "provider": "", "detail": {"error": str(e)}}
            except ProvidersExhausted:
                raise
            except ProviderError as e:  # stop here: a later hypothesis must not spend the budget in its place
                card.error = str(e)
                self.progress(f"{hid} attempt {k}: no provider answered ({e}); the run stops here")
                raise _Unanswered(f"no provider answered for {hid} (attempt {k}): {e}; resume the run to ask "
                                  f"again") from None
        if refusal is not None:
            card.attempts.append({"attempt": k, "status": "refused", "provider": refusal.get("provider", ""),
                                  "outcome": refusal["outcome"], "revised_for": card.revised_for})
            self.progress(f"{hid} attempt {k}: answer refused ({refusal['outcome']})")
            self.advance(card, k, refusal_feedback(k + 1, self.plan.revisions, self.tried(hid, k), refusal),
                         "refused")
            return
        screening = self.screen(gen)
        rows = rank(_generations(state), state.trials())
        keys = {c.trial_key for c in gen.candidates}
        # the attempt's trials, each ranked once for the hypothesis charged for it (another one, when shared)
        mine = [r for r in rows if r.candidate.trial_key in keys]
        eligible = [r for r in rows if r.eligible and r.candidate.hypothesis_id == hid]
        failures = Counter(f for f in (_failure(r) for r in mine) if f)
        card.attempts.append({
            "attempt": k, "status": "screened", "provider": gen.provider, "template": gen.template,
            "candidates": len(gen.candidates), "screened": sum(r.result is not None for r in mine),
            "failed": len(screening.failed), "eligible": sum(r.eligible and r.candidate.hypothesis_id == hid
                                                             for r in mine),
            "shared": sum(r.candidate.hypothesis_id != hid for r in mine),
            "first_failures": dict(sorted(failures.items())), "revised_for": card.revised_for})
        best = _strongest(mine)
        self.progress(f"{hid} attempt {k}: {card.attempts[-1]['screened']} of {len(gen.candidates)} screened, "
                      f"{card.attempts[-1]['eligible']} eligible" +
                      (f" (first failures: {', '.join(f'{s} {n}' for s, n in sorted(failures.items()))})"
                       if failures else ""))
        why = _failure(best) if best is not None else "screen_failed"
        # decided from the hypothesis's own records only (the budget is checked before the next attempt is asked
        # for), so a resume decides the same whatever other hypotheses charged since
        if eligible and not self.made(hid, k + 1):
            card.outcome = QUALIFIED
        else:
            self.advance(card, k, revision_feedback(k + 1, self.plan.revisions, self.tried(hid, k), gen, mine), why)

    def run(self) -> SearchOutcome:
        try:
            for rnd in range(self.plan.revisions + 1):
                for hid in self.plan.order:
                    card = self.cards[hid]
                    if not card.outcome and card.attempt == rnd:
                        self.step(card)
        except ProvidersExhausted as e:  # the router stopped the run with its reason
            return SearchOutcome("stopped", str(e), self.report(), e.reopens_at)
        except _Unanswered as e:
            self.state.stop()
            return SearchOutcome("stopped", str(e), self.report())
        for c in self.cards.values():  # every card is settled after the last round; a guard, never reached
            c.outcome = c.outcome or BUDGET
        rows = ranked(self.state)
        report = self.report(rows)  # its selected and the frozen shortlist: the same rows, in the same order
        self.state.finish(records={REPORT: report}, shortlist=frozen_record(self.state, select(rows)))
        return SearchOutcome("finished", "", report)

    def report(self, rows: Sequence[Ranked] | None = None) -> dict:
        state, plan = self.state, self.plan
        rows = ranked(state) if rows is None else rows
        eligible = [r for r in rows if r.eligible]
        per_card = Counter(r.candidate.hypothesis_id for r in eligible)
        selected = []
        for i, r in enumerate(select(rows), 1):
            c, m = r.candidate, r.result.metrics
            selected.append({
                "rank": i, "pool_rank": r.rank, "hypothesis_id": c.hypothesis_id, "attempt": c.attempt,
                "variant": c.variant, "expression": c.expression, "settings": c.settings.to_brain(),
                "trial_key": c.trial_key, "provider": c.provider, "attribution": c.attribution,
                "rationale": c.rationale, "expected_sign": c.expected_sign, "hypothesis_sign": c.hypothesis_sign,
                "score": r.score, "trial_count": r.trial_count, "eligible_variants": per_card[c.hypothesis_id],
                "metrics": {k: getattr(m, k) for k in ("sharpe", "fitness", "turnover", "returns", "drawdown",
                                                         "margin_bps")}})
        screened = sum(r.result is not None for r in rows)
        firsts = Counter(f for f in (_failure(r) for r in rows) if f)
        reason = "" if selected else (
            f"no candidate passed every check and gate: {screened} of {len(rows)} declared candidate(s) screened"
            + (f"; first failures: {', '.join(f'{s} {n}' for s, n in sorted(firsts.items()))}" if firsts else ""))
        summary = state.summary()
        hyps = {}
        for hid in plan.order:
            card, h = self.cards[hid], state.config.hypothesis(hid)
            made = [a for a in card.attempts if a["status"] in ("screened", "refused")]
            hyps[hid] = {"outcome": card.outcome or "open", "attempts": len(made),
                         "revisions": max(len(made) - 1, 0),
                         "refused": sum(a["status"] == "refused" for a in made),
                         "charged": summary["hypotheses"][hid]["charged"], "cap": h.trial_cap,
                         "eligible": per_card[hid], "attribution": h.source, "detail": card.attempts,
                         "provider_error": card.error}
        return {"run_id": state.config.run_id, "snapshot_id": state.config.snapshot.snapshot_id,
                "snapshot_key": state.config.snapshot.key(),
                "selection_window": [SELECTION_START.isoformat(), SELECTION_END.isoformat()],
                "budget": summary["budget"], "spent": summary["spent"], "trials": summary["trials"],
                "providers": summary["providers"], "order": list(plan.order), "selected": selected,
                "empty": not selected, "reason": reason, "hypotheses": hyps}


def setup_records(plan: SearchPlan, pool: Any = None, cfg: Mapping[str, Any] | None = None) -> dict[str, dict]:
    """The records a run is set up with (``RunState.open(..., records=...)`` writes them with its creation): the
    plan, and the screening inputs, the pool view of ``pool`` (None without one) and the key of ``cfg`` (the
    consultant-test config, default ``load_config()``)."""
    if plan.pool != (pool is not None):
        raise ValueError(f"the plan screens {'with' if plan.pool else 'without'} the factor pool; "
                         f"{'give' if plan.pool else 'do not give'} one")
    cfg = load_config() if cfg is None else cfg
    view = None if pool is None else PoolView.of(pool, plan.against)
    return {PLAN: plan.to_dict(),
            SCREENING: {"pool_view": None if view is None else view.to_dict(), "config_key": config_key(cfg)}}


def _screening_view(state: RunState, saved: Mapping[str, Any], pool: Any, cfg: Mapping[str, Any]) -> PoolView | None:
    """The pool view the run was set up with, once ``pool`` and ``cfg`` are shown to match its screening inputs
    (else ``IncompatibleCheckpoint``)."""
    run_id = state.config.run_id
    if saved["config_key"] != config_key(cfg):
        raise IncompatibleCheckpoint(f"the consultant-test config differs from the one run {run_id} was set up with")
    if saved["pool_view"] is None:
        return None
    view = PoolView.from_dict(saved["pool_view"])
    try:
        view.inputs(pool)
    except PoolMismatch as e:
        raise IncompatibleCheckpoint(f"run {run_id} was set up against other pool data ({e}); resume it with the "
                                     f"pool it was set up with") from e
    return view


def run_search(state: RunState, snapshot: Any, router: Any, plan: SearchPlan, *, pool: Any = None,
               cfg: Mapping[str, Any] | None = None,
               progress: Callable[[str], None] | None = None) -> SearchOutcome:
    """Run (or resume) the search of ``state`` on ``snapshot`` (the run's: ``screen_generation`` refuses another)
    with ``router`` (a ``SubscriptionRouter``) under ``plan``. A run without setup records gets them now, in one
    transaction (``setup_records``); otherwise ``plan`` must be the one it recorded and ``pool`` and ``cfg`` must
    match its screening inputs, else ``IncompatibleCheckpoint`` before anything is asked or charged. ``pool``: the
    factor pool, given exactly when ``plan.pool``. ``cfg``: the consultant-test config (default ``load_config()``).
    ``progress`` gets one line per attempt. A finished run returns its report without doing anything. An
    interruption or a refusal anywhere marks the run stopped (it resumes from its records) and propagates."""
    try:
        plan.check(state.config)
        if plan.pool != (pool is not None):
            raise ValueError(f"the plan screens {'with' if plan.pool else 'without'} the factor pool; "
                             f"{'give' if plan.pool else 'do not give'} one")
        saved = state.record(PLAN)
        if saved is not None and saved != json.loads(json.dumps(plan.to_dict())):
            raise IncompatibleCheckpoint(f"run {state.config.run_id} was planned differently (its hypothesis order, "
                                         f"revisions, variants, grid, fields, operators or pool); resume it with the "
                                         f"plan it recorded (alab search run --resume)")
        if state.status == "finished":
            frozen = state.record(REPORT)
            if frozen is None:
                raise RunStateError(f"run {state.config.run_id} is finished but has no search report")
            return SearchOutcome("finished", "", frozen)
        cfg = load_config() if cfg is None else cfg
        if saved is None:
            state.save_records(setup_records(plan, pool, cfg))
        inputs = state.record(SCREENING)
        if inputs is None:
            raise RunStateError(f"run {state.config.run_id} has a plan but no screening inputs; start it again")
        view = _screening_view(state, inputs, pool, cfg)
        return _Search(state, snapshot, router, plan, pool, view, cfg, progress or (lambda line: None)).run()
    except BaseException:  # interrupted or refused: the run is not running any more (a no-op once finished)
        with contextlib.suppress(Exception):
            state.stop()
        raise


def saved_plan(state: RunState) -> SearchPlan:
    """The plan the run recorded (``FileNotFoundError`` when it has none)."""
    d = state.record(PLAN)
    if d is None:
        raise FileNotFoundError(f"run {state.config.run_id} has no saved plan; start it again with its options")
    return SearchPlan.from_dict(d)
