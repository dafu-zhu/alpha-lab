"""Held-out results for a search run's frozen shortlist: the candidates are chosen on the selection window
(2014-2023), frozen, and only then run on the snapshot's holdout (2024 onward) and recorded in the private pool
(design spec sections 6.4 and 6.5).

**The shortlist.** A run has one frozen shortlist, saved with it (the ``shortlist`` table of ``RunState``). The
search (``alphalab.search.run``) writes it in the same transaction as the run's close (``RunState.finish(...,
shortlist=...)``); ``freeze(state)`` returns it. Its rule is ``select``: the run is ranked from its own records, the
generations it saved and its trials (``ranked``, by ``screening.rank``: what is known at selection time; it refuses
anything dated after the selection window), and each hypothesis's best-ranked eligible candidate is kept, in rank
order (its other eligible variants sit on the same plateau, a grid step away). Each entry keeps its rank in the
shortlist (1 = best), its rank among every eligible candidate (``pool_rank``), its candidate (trial key, hypothesis,
attempt, variant, expression, settings, rationale, signs) and its in-sample screen evidence (``Ranked.to_dict``:
every check line, the gates, the neighbours, the trials charged and the pool score). A run finished without a
shortlist (not by the search) gets one from ``freeze`` by the same rule, saved once. No held-out number is an input
of the ranking, and ``measure`` reads the saved shortlist, never a caller's ranking, so held-out outcomes cannot
change the selected IDs or their order.

**Measure.** ``measure(state, snapshot, pool)`` needs the frozen shortlist (``RunStateError`` before anything is
run) and the run's snapshot. It first binds the run to the snapshot's holdout (``SearchSnapshot.holdout_key``) and
to the pool (``Pool.uid``) in one record (``RunState.bind_holdout``), before any pool write; a run bound to one
holdout or pool refuses another (``IncompatibleCheckpoint``), so an outcome's pool id always names an entry of the
pool it was recorded into (``check_pool``). Before anything is measured, every recorded outcome's entry must be in the
pool and hold its survivor's alpha, so an older backup of the same pool is refused too. Then, for each candidate, in
the frozen order:

1. It reruns the candidate on the selection window, which must reproduce the frozen in-sample metrics (else
   ``ValueError``): this is the PnL the pool keeps.
2. It runs the candidate on the snapshot's holdout (``run_holdout``) under its own settings, from ``HOLDOUT_START``
   through the holdout's last session (the snapshot's actual coverage, ``Window.bound``). It records the first and
   last held-out session the candidate held positions on, the sessions scored and those with positions, and its
   Sharpe and turnover (``sim.metrics.metrics``, in-window). Coverage is insufficient, with the reason recorded,
   when the snapshot has no holdout or cannot run one, when the holdout lacks a field the expression reads (then
   nothing runs), or when the candidate held positions on fewer than ``MIN_SESSIONS`` sessions.
3. It records the candidate in the private pool (``Pool.add_candidate``): the frozen in-sample metrics and check
   lines, the selection-window PnL, and the held-out PnL and metrics (NaN with no rows when nothing ran). The card id
   is ``<run_id>/<hypothesis_id>``. Then it admits the entry (``admission.admit``): the selection-period check lines
   (the correlation line aside) and the correlation of its selection-window PnL with the pool's members with a
   status in ``against`` at that moment, earlier shortlist entries included. Held-out numbers play no part in
   admission. The pool keeps one entry per expression and settings, whatever the dates: when it already holds one
   written from other evidence (``Pool.holds`` is false: another run, window or check result), that entry is left as
   it is, neither changed nor admitted here, and the outcome records it as ``existing``.
4. It saves the outcome with the run (``RunState.save_holdout``), written once.

Retry-safe: a saved outcome is reused without running anything again. An attempt interrupted between the pool and
the run records finds its own pool entry again (the pool's dedup key, and ``Pool.holds`` true: the same evidence,
from the same holdout since the run is bound to it) and admits it only while it is still a candidate, so a resumed
measure ends with the records and pool entries of one that was never stopped.

PRIVATE: real candidates and PnL stay in the run's records (``RunState`` refuses a folder in a git checkout) and the
pool, which ``measure`` refuses when any place it writes (``Pool.write_paths``, links followed) is inside a git
checkout.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from datetime import date
from typing import Any

import polars as pl

from alphalab.brain.checks import CheckReport
from alphalab.brain.pool.admission import DEFAULT_AGAINST, admit
from alphalab.brain.pool.registry import Pool, dedup_key
from alphalab.search.generation import Candidate, Generation
from alphalab.search.run_state import IncompatibleCheckpoint, RunState, RunStateError, trial_key
from alphalab.utils.private import refuse_inside_git
from alphalab.search.screening import Ranked, ScreenResult, rank
from alphalab.search.snapshot import SearchSnapshot, Window
from alphalab.sim.engine import SimResult
from alphalab.sim.expr import referenced_fields
from alphalab.sim.metrics import Metrics, metrics

MIN_SESSIONS = 250  # held-out sessions with positions for a sufficient coverage: one year (the annualization)
FORMAT = 1  # the shortlist record's format
_REL, _ABS = 1e-9, 1e-12  # how closely the selection rerun must reproduce the frozen in-sample metrics
_NO_PNL = pl.DataFrame(schema={"date": pl.Date, "pnl": pl.Float64})
_NO_METRICS = Metrics(*([math.nan] * 8), days=0)  # the pool's held-out metrics when nothing ran


def _day(d: str | None) -> date | None:
    return None if d is None else date.fromisoformat(d)


def _iso(d: date | None) -> str | None:
    return None if d is None else d.isoformat()


# -- the frozen shortlist ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Shortlisted:
    """A frozen shortlist entry: its rank (1 = best), candidate, in-sample screen, pool score and the trials charged
    to its hypothesis. ``evidence`` is the frozen ``Ranked.to_dict()`` (gates, neighbours, distance and the rest)."""

    rank: int
    candidate: Candidate
    screen: ScreenResult
    score: float
    trial_count: int
    evidence: Mapping[str, Any]

    @property
    def trial_key(self) -> str:
        return self.candidate.trial_key

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Shortlisted:
        return cls(int(d["rank"]), Candidate.from_dict(d["candidate"]), ScreenResult.from_dict(d["result"]),
                   float(d["score"]), int(d["trial_count"]), d)


@dataclass(frozen=True)
class Shortlist:
    """A run's frozen shortlist: its entries in shortlist order (``select``; empty when none qualified)."""

    run_id: str
    snapshot_key: str  # the run's snapshot (``SnapshotRef.key``)
    entries: tuple[Shortlisted, ...]

    @property
    def keys(self) -> tuple[str, ...]:
        """The trial keys, in rank order."""
        return tuple(e.trial_key for e in self.entries)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Shortlist:
        if d.get("format") != FORMAT:
            raise RunStateError(f"shortlist record format {d.get('format')!r}, this code reads {FORMAT}")
        return cls(d["run_id"], d["snapshot_key"], tuple(Shortlisted.from_dict(x) for x in d["candidates"]))


def ranked(state: RunState) -> list[Ranked]:
    """Every declared trial of the run, ranked from its saved generations and trials (``screening.rank``: the
    eligible first in rank order). ``IncompatibleCheckpoint`` when a saved candidate no longer matches its trial
    key."""
    run_id, snap = state.config.run_id, state.config.snapshot
    gens = [Generation.from_dict(g["record"]) for g in state.generations()]
    for g in gens:
        for c in g.candidates:
            if trial_key(c.expression, c.settings, snap) != c.trial_key:
                raise IncompatibleCheckpoint(f"run {run_id}: saved candidate {c.variant} of hypothesis "
                                             f"{c.hypothesis_id} (attempt {c.attempt}) no longer matches its trial key")
    return rank(gens, state.trials()) if gens else []


def select(rows: Iterable[Ranked]) -> list[Ranked]:
    """The shortlist rule: each hypothesis's best-ranked eligible row, in rank order."""
    best: dict[str, Ranked] = {}
    for r in sorted((r for r in rows if r.rank is not None), key=lambda r: r.rank):
        best.setdefault(r.candidate.hypothesis_id, r)
    return list(best.values())


def frozen_record(state: RunState, chosen: Sequence[Ranked]) -> dict:
    """The frozen shortlist record of ``chosen`` (rows of ``ranked``, in shortlist order), as the run saves it."""
    return {"format": FORMAT, "run_id": state.config.run_id, "snapshot_key": state.config.snapshot.key(),
            "candidates": [{**r.to_dict(), "rank": i, "pool_rank": r.rank} for i, r in enumerate(chosen, 1)]}


def freeze(state: RunState) -> Shortlist:
    """The finished run's frozen shortlist: the one the search saved with the close, else one frozen now by the
    same rule (``select``) and saved once. ``RunStateError`` when the run is not finished; ``IncompatibleCheckpoint``
    when, freezing now, a saved candidate no longer matches its trial key."""
    if state.status != "finished":
        raise RunStateError(f"run {state.config.run_id} is not finished; finish it before freezing its shortlist")
    saved = state.shortlist()
    if saved is None:
        saved = state.save_shortlist(frozen_record(state, select(ranked(state))))
    return Shortlist.from_dict(saved)


def shortlist(state: RunState) -> Shortlist:
    """The run's frozen shortlist (``RunStateError`` before ``freeze``)."""
    d = state.shortlist()
    if d is None:
        raise RunStateError(f"run {state.config.run_id} has no frozen shortlist; freeze it first")
    return Shortlist.from_dict(d)


# -- one candidate on the holdout --------------------------------------------------------------------------------


@dataclass(frozen=True)
class HeldOut:
    """A candidate on the snapshot's holdout (``run_holdout``)."""

    first_session: date | None  # the snapshot's holdout, first and last session; None: no holdout
    last_session: date | None
    start: date | None  # the first and last held-out session the candidate held positions on; None: none
    end: date | None
    sessions: int  # held-out sessions its run scored; 0: nothing ran
    active_sessions: int  # of those, the sessions with positions
    metrics: Metrics | None  # over the held-out sessions (in-window); None: nothing ran
    coverage: str  # why the coverage is insufficient; "" when it is sufficient

    @property
    def sufficient(self) -> bool:
        return not self.coverage

    @property
    def sharpe(self) -> float | None:
        return None if self.metrics is None else self.metrics.sharpe

    @property
    def turnover(self) -> float | None:
        return None if self.metrics is None else self.metrics.turnover

    def to_dict(self) -> dict:
        return {"first_session": _iso(self.first_session), "last_session": _iso(self.last_session),
                "start": _iso(self.start), "end": _iso(self.end), "sessions": self.sessions,
                "active_sessions": self.active_sessions,
                "metrics": None if self.metrics is None else asdict(self.metrics), "coverage": self.coverage}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> HeldOut:
        m = d["metrics"]
        return cls(_day(d["first_session"]), _day(d["last_session"]), _day(d["start"]), _day(d["end"]),
                   int(d["sessions"]), int(d["active_sessions"]), None if m is None else Metrics(**m), d["coverage"])


def _inside(result: SimResult, settings, window: Window) -> None:
    """A held-out run keeps its settings and stays inside the holdout."""
    if result.settings != settings:
        raise ValueError("the held-out run came back under other settings than it was given")
    for frame in (result.pnl, result.pnl_extended):
        if frame.height and not window.start <= frame["date"].min() <= frame["date"].max() <= window.bound:
            raise ValueError(f"the held-out run covers {frame['date'].min()} -> {frame['date'].max()}, outside the "
                             f"holdout ({window.start} -> {window.bound})")


def run_holdout(candidate: Candidate, snapshot: SearchSnapshot) -> tuple[HeldOut, pl.DataFrame]:
    """Run ``candidate`` on the snapshot's holdout under its own settings, from ``HOLDOUT_START`` through the
    holdout's last session, and return the outcome with its daily PnL (no rows when nothing ran). Nothing runs when
    the snapshot has no holdout, cannot run it, or lacks a field the expression reads there; the coverage says why."""
    w = snapshot.holdout
    first, last = (None, None) if w is None else (w.first_session, w.last_session)

    def not_run(why: str) -> tuple[HeldOut, pl.DataFrame]:
        return HeldOut(first, last, None, None, 0, 0, None, why), _NO_PNL

    if w is None or snapshot.holdout_problems:
        return not_run(f"no held-out run: {'; '.join(snapshot.holdout_problems) or 'the snapshot has no holdout'}")
    if missing := snapshot.missing(candidate.expression, "holdout"):
        return not_run("no held-out run: the holdout lacks " + "; ".join(f"{f} ({why})" for f, why in missing.items()))
    s = replace(candidate.settings, startDate=w.start.isoformat(), endDate=w.bound.isoformat())
    result = snapshot.simulate(candidate.expression, s)
    _inside(result, s, w)
    if not result.pnl.height:
        return not_run("no held-out session to score")
    days = result.pnl["date"].to_list()
    held = (result.long_count.cast(pl.Float64).fill_null(0.0).to_numpy()
            + result.short_count.cast(pl.Float64).fill_null(0.0).to_numpy()) > 0
    active = [d for d, h in zip(days, held) if h]
    span = f" ({active[0]} -> {active[-1]})" if active else ""
    why = "" if len(active) >= MIN_SESSIONS else (f"insufficient coverage: positions on {len(active)} of {len(days)} "
                                                  f"held-out sessions{span}, fewer than {MIN_SESSIONS}")
    out = HeldOut(first, last, active[0] if active else None, active[-1] if active else None, len(days),
                  len(active), metrics(result, extended=False), why)
    return out, result.pnl.select(pl.col("date").cast(pl.Date), pl.col("pnl").cast(pl.Float64))


# -- the shortlist on the holdout, into the pool -------------------------------------------------------------------


@dataclass(frozen=True)
class HoldoutResult:
    """A shortlist entry's recorded outcome: its rank and trial key, its held-out run, its pool entry with the
    status admission gave it (pooled or rejected) and the max correlation it found, and the holdout it was measured
    on (``SearchSnapshot.holdout_key``). ``existing``: the pool already held this alpha from other evidence, so the
    entry was left as it was and ``admission`` is its own status when recorded."""

    rank: int
    trial_key: str
    held_out: HeldOut
    pool_id: str
    admission: str
    max_corr: float | None
    max_corr_id: str | None
    existing: bool
    holdout_key: str

    def to_dict(self) -> dict:
        return {"rank": self.rank, "trial_key": self.trial_key, "held_out": self.held_out.to_dict(),
                "pool_id": self.pool_id, "admission": self.admission, "max_corr": self.max_corr,
                "max_corr_id": self.max_corr_id, "existing": self.existing, "holdout_key": self.holdout_key}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> HoldoutResult:
        return cls(int(d["rank"]), d["trial_key"], HeldOut.from_dict(d["held_out"]), d["pool_id"], d["admission"],
                   d["max_corr"], d["max_corr_id"], bool(d["existing"]), d["holdout_key"])


def _reproduces(got: Metrics, frozen: Metrics) -> bool:
    for f in fields(Metrics):
        a, b = getattr(got, f.name), getattr(frozen, f.name)
        if isinstance(a, float) and isinstance(b, float):
            if not (math.isnan(a) and math.isnan(b)) and not math.isclose(a, b, rel_tol=_REL, abs_tol=_ABS):
                return False
        elif a != b:
            return False
    return True


def _measure(state: RunState, entry: Shortlisted, snapshot: SearchSnapshot, pool: Pool, against: frozenset[str],
             holdout_key: str) -> HoldoutResult:
    c, screen = entry.candidate, entry.screen
    sel = snapshot.simulate(c.expression, c.settings)
    if not _reproduces(metrics(sel, extended=False), screen.metrics):
        raise ValueError(f"rank {entry.rank} ({c.hypothesis_id}/{c.attempt}/{c.variant}): its selection-window rerun "
                         f"does not reproduce the frozen in-sample metrics; nothing was recorded")
    held, os_pnl = run_holdout(c, snapshot)
    evidence = (c.expression, c.settings, f"{c.rationale} Source: {c.attribution}",
                sorted(referenced_fields(c.expression, set(snapshot.fields))), f"{state.config.run_id}/{c.hypothesis_id}",
                sel.pnl.select(pl.col("date").cast(pl.Date), pl.col("pnl").cast(pl.Float64)), os_pnl, screen.metrics,
                held.metrics or _NO_METRICS, CheckReport(list(screen.lines), screen.checks_passed, screen.status),
                entry.trial_count)
    pid = pool.add_candidate(*evidence)
    ours = pool.holds(pid, *evidence)  # new, or written by an interrupted attempt of this measure
    if ours and pool.get(pid).status == "candidate":
        admit(pool, pid, against=set(against))
    e = pool.get(pid)
    return HoldoutResult(entry.rank, entry.trial_key, held, pid, e.status, e.max_corr, e.max_corr_id, not ours,
                         holdout_key)


def check_pool(state: RunState, pool: Pool) -> None:
    """``IncompatibleCheckpoint`` unless ``pool`` is the pool the run is measured into: the one its holdout binding
    names (a run not bound yet accepts any), holding each recorded outcome's alpha under the outcome's pool id. Pool
    ids are pool-local, and a backup keeps its pool's identity: an older backup lacks the entries recorded since, so
    measuring into it would give their ids to other alphas. Reads only."""
    bound = state.holdout_binding()
    if bound is None:
        return
    run_id, want, got = state.config.run_id, bound.get("pool"), pool.uid
    if want is None or want != got:
        raise IncompatibleCheckpoint(
            f"run {run_id} is measured into the factor pool {(want or 'not recorded')[:12]}, not the one at "
            f"{pool.root} ({(got or 'without an identity')[:12]}); its pool ids name entries of that pool only. Use "
            f"the pool it was measured into (--pool-root)")
    done = state.holdout()
    for e in shortlist(state).entries if done else ():
        if (rec := done.get(e.trial_key)) is None:
            continue
        c, pid = e.candidate, rec["pool_id"]
        try:
            p = pool.get(pid)
        except KeyError:
            raise IncompatibleCheckpoint(
                f"run {run_id}: survivor {e.rank} ({c.hypothesis_id}) was recorded as pool entry {pid}, which the pool "
                f"at {pool.root} lacks (an older copy of the pool?)") from None
        if dedup_key(p.expression, p.settings) != dedup_key(c.expression, c.settings):
            raise IncompatibleCheckpoint(
                f"run {run_id}: pool entry {pid} at {pool.root} holds another alpha than survivor {e.rank} "
                f"({c.hypothesis_id}), which was recorded under it (an older copy of the pool?)")


def measure(state: RunState, snapshot: SearchSnapshot, pool: Pool, *,
            against: Iterable[str] = DEFAULT_AGAINST) -> list[HoldoutResult]:
    """Run each frozen shortlist entry on the holdout and record it in the pool (see the module docstring), in the
    frozen order; saved outcomes are reused. ``against``: the pool statuses admission compares with (any iterable,
    read once).

    Raises, before anything runs: ``RunStateError`` without a frozen shortlist; ``IncompatibleCheckpoint`` for a
    snapshot that is not the run's, a holdout or pool other than the ones the run is bound to, or a pool that lacks a
    recorded outcome's alpha under its pool id (``check_pool``); ``ValueError`` for a pool opened read-only or one that
    writes inside a git checkout."""
    against = frozenset(against)
    run_id, ref = state.config.run_id, snapshot.ref()
    if ref.key() != state.config.snapshot.key():
        raise IncompatibleCheckpoint(f"run {run_id} reads snapshot {state.config.snapshot.snapshot_id} "
                                     f"({state.config.snapshot.key()[:12]}), not {ref.snapshot_id} ({ref.key()[:12]})")
    refuse_inside_git(Pool.write_paths(pool.root), "the pool")
    if pool.readonly:
        raise ValueError(f"the pool at {pool.root} is open read-only; measuring records entries in it")
    frozen = shortlist(state)
    key = snapshot.holdout_key()
    # bound before any pool write: to the holdout and to this pool
    bound = state.holdout_binding() or state.bind_holdout({"holdout_key": key, "pool": pool.uid})
    done = {k: HoldoutResult.from_dict(r) for k, r in state.holdout().items()}
    if other := sorted(({bound["holdout_key"]} | {r.holdout_key for r in done.values()}) - {key}):
        raise IncompatibleCheckpoint(f"run {run_id} is measured on another holdout ({', '.join(k[:12] for k in other)}"
                                     f"), not {key[:12]}")
    check_pool(state, pool)
    out = []
    for entry in frozen.entries:
        r = done.get(entry.trial_key)
        if r is None:
            r = HoldoutResult.from_dict(state.save_holdout(
                entry.trial_key, _measure(state, entry, snapshot, pool, against, key).to_dict()))
        elif r.rank != entry.rank:
            raise RunStateError(f"run {run_id}: the outcome recorded for trial {entry.trial_key[:12]} has rank "
                                f"{r.rank}, the shortlist {entry.rank}")
        out.append(r)
    return out


def results(state: RunState) -> list[HoldoutResult]:
    """The recorded outcomes, in the frozen shortlist's order (entries not measured yet are left out)."""
    done = state.holdout()
    return [HoldoutResult.from_dict(done[k]) for k in shortlist(state).keys if k in done]
