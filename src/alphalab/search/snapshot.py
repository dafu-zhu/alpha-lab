"""The historical snapshot an alpha search reads, checked before any candidate runs.

``load_snapshot`` connects the ``FeatureStore`` (the capped lake mirror), the field map, the point-in-time universes
and the simulator for one search run, and refuses (``SnapshotError``) a snapshot it cannot run as described:

- **Windows.** Selection is ``SELECTION_START`` -> ``SELECTION_END`` (2014-01-01 -> 2023-12-31, the IS ladder's
  ten years; the ``SimSettings`` default dates). The holdout is every session from ``HOLDOUT_START`` (2024-01-01)
  through the last one with returns data (a return dated off the calendar does not count). Each ``Window`` gives
  the sessions actually covered, their count with and without the conventions' excluded windows, and the session
  where the simulator's ``WARMUP_SESSIONS`` warm-up starts. The calendar must hold the whole warm-up before the selection window.
- **Selection never sees the holdout.** What selection may use (the search fields, the selection window) is decided
  from the years through the selection window's end only, and a selection run reads no later session (the
  simulator's ``read_until``). The holdout is checked on its own: a missing one (no calendar session or no returns
  from 2024-01-01) leaves ``holdout`` None, and what keeps it from running is reported, not refused:
  ``holdout_problems`` (no holdout run at all) and ``holdout_gaps`` (search fields a holdout run cannot read).
  The files every holdout run reads (returns, the ``pv1`` fields, the universes' member files) are opened for every
  year it reads, its warm-up included, not only the first and last: one of a holdout-only year that cannot be read
  is a holdout problem (no holdout when returns cannot be read), as is an ETag sidecar there that is not text
  (``UnreadableInput`` names the file); the selection still loads, with the same identity. One of a warm-up year
  that selection runs read too refuses the snapshot, whether or not the holdout can run. "Read" means decoded as
  the simulator decodes it: a valid Parquet file whose security columns it cannot decode (lists included: the
  simulator reads its inputs as matrices) cannot be read either.
  A search field's holdout years are fingerprinted, not opened
  (that would download them all): a sidecar there that is not text is a holdout gap of the field. A sidecar that
  cannot be read never hides a change to another pinned year (``InputChanged``).
- **Fields.** The search fields are the public ``pv1`` price, volume and group fields plus the fields of the other
  ``DATASETS`` (fundamental6, fundamental2) that the field map marks replicated or approximated, less ``EXCLUDED``
  (found by hand, ENG-251; a ``pv1`` field may be one) and less any field missing a year file in a year from the
  selection warm-up through the selection window (a discontinued source item). ``excluded`` gives every other known
  field with the reason; a search field missing a holdout year is in ``holdout_gaps``. Every ``pv1`` field, the
  simulator's internal inputs and the excluded ones included, must have every year file of the selection years, else
  the snapshot is refused; one missing a holdout year is a holdout problem. A field-map entry named like a ``pv1``
  field changes nothing: the name is the same store field, decided as above.
- **Prices.** ``conventions.price_adjustment`` must be ``raw``. Back-adjusted levels are anchored at the store's
  last session, so a split or dividend in the holdout would rescale every earlier price and change selection
  results: the selection window would see holdout data.
- **Universes.** ``UNIVERSES`` (TOP3000, and the TOP1000 and TOP500 sub-universes of the consultant tests) must
  have a member file for every selection year, built under ``conventions.universe_rule``, and members on the first
  and the last session of the selection window, else the snapshot is refused; the same for the holdout is a holdout
  problem. The rule is checked only on the years a run reads (selection: its warm-up's year through its last
  session's; holdout: the same for it), so a year file before the warm-up or after the holdout never refuses it. A
  universe list must start with TOP3000 (case aside): every window takes its securities from TOP3000, so another
  list is refused before anything is read.
- **Identity.** ``snapshot_id`` is a name (1-128 letters, digits, ``.``, ``_``, ``-``). ``inputs`` maps every
  field and internal input, each universe (``universe:<NAME>``), the calendar and the conventions to a fingerprint
  of what a selection run reads: the year files of the selection years (S3 ETags; a hash of local-only files) and
  the calendar's sessions through ``SELECTION_END``, so no post-2023 change touches it. ``to_dict()`` is the id plus
  the inputs, the shape of a search run's snapshot reference; ``key()`` is its sha1. ``expect`` (inputs a run
  recorded earlier): any difference raises ``SnapshotMismatch`` naming the inputs that changed. ``holdout_inputs``
  and ``holdout_key()`` are the same for what a holdout run reads (its years and the sessions through its bound).
  Each snapshot owns its store's pins and caches. Calendar sessions are kept in memory, and later reads of other
  inputs use the fingerprinted objects or raise ``InputChanged`` (``alphalab.sim.store``).

Coverage is checked per year file, not per session: a sparse field (an as-reported footnote item) stays eligible.

Candidates: ``missing`` / ``check`` name every field an expression reads that the snapshot lacks for a window, with
the reason, before any data is loaded; ``simulate`` refuses settings whose dates are not inside one window or whose
universe is not the snapshot's, and a holdout run while the holdout has problems, checks the expression for that
window, and runs the simulator reading nothing after the window's last day. The simulator appends the first session
after endDate to ``pnl_extended`` (BRAIN's overall IS statistics include it); for the full selection window that is
the first holdout session, so it is left out.

Fields are point-in-time as stored: a fundamental appears from the session of its publication, not its period end.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np

from alphalab.build.features_pv1 import FIELDS as PV1_FIELDS
from alphalab.fields.field_map import FieldSpec, load_field_map
from alphalab.search.run_state import SnapshotRef
from alphalab.sim.engine import WARMUP_SESSIONS, SimResult, simulate
from alphalab.sim.expr import variable_names
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore, InputChanged, UnreadableInput

SELECTION_START, SELECTION_END = date(2014, 1, 1), date(2023, 12, 31)
HOLDOUT_START = date(2024, 1, 1)
DATASETS = ("pv1", "fundamental6", "fundamental2")
SEARCH_UNIVERSE = "TOP3000"  # FeatureStore takes every window's securities (its columns) from it
UNIVERSES = (SEARCH_UNIVERSE, "TOP1000", "TOP500")  # the search universe first, then the sub-universe checks
VERIFIED = frozenset({"replicated", "approximated"})
PV1_INTERNAL = frozenset(f for f in PV1_FIELDS if f.startswith("_"))  # simulator inputs, not search fields
EXCLUDED = {  # verified in the field map, but not usable as stored (ENG-251)
    "fn_def_tax_liab_a": "its 2009-2014 year files hold the Compustat recipe (USD millions) and its later ones the "
                         "XBRL recipe (USD): one series, two units",
    "fn_income_taxes_paid_a": "PR #78 (final Phase 2 field statuses) takes away its verified status",
}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_LIST = 10  # names shown per kind of difference in a SnapshotMismatch

log = logging.getLogger(__name__)


class SnapshotError(ValueError):
    """The snapshot cannot be used as described (coverage, calendar, universe or identity)."""


class SnapshotMismatch(SnapshotError):
    """The snapshot's inputs differ from the ones recorded for it."""


class MissingFields(SnapshotError):
    """An expression reads fields the snapshot does not have. ``missing``: field -> reason."""

    def __init__(self, expr: str, missing: Mapping[str, str]):
        self.missing = dict(missing)
        lines = "; ".join(f"{f}: {why}" for f, why in sorted(self.missing.items()))
        super().__init__(f"{len(self.missing)} field(s) not in the snapshot, nothing was run ({lines}) in {expr!r}")


@dataclass(frozen=True)
class Window:
    """A date window of the snapshot: its configured bounds and the sessions actually covered."""

    name: str
    start: date  # configured first day
    end: date | None  # configured last day; None: through the snapshot's last covered session
    first_session: date
    last_session: date
    sessions: int  # calendar sessions from first_session through last_session
    scored_sessions: int  # less the conventions' excluded windows: the rows a result over the window has
    warmup_start: date  # the first session the simulator loads for a run starting at first_session

    @property
    def bound(self) -> date:
        """The last day a run inside this window may reach."""
        return self.end or self.last_session

    def contains(self, start: date, end: date) -> bool:
        return self.start <= start <= end <= self.bound


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=sorted)


def _sha1(obj) -> str:
    return hashlib.sha1(_canon(obj).encode()).hexdigest()


def _digest(files: Mapping[int, str], years: Sequence[int]) -> str:
    """One fingerprint for the year files of ``years`` that a run may read."""
    return _sha1({str(y): fp for y, fp in files.items() if y in years})


def _years_text(years: Sequence[int]) -> str:
    """[2018, 2019, 2020, 2023] -> '2018-2020, 2023'."""
    runs: list[list[int]] = []
    for y in sorted(years):
        if runs and y == runs[-1][-1] + 1:
            runs[-1].append(y)
        else:
            runs.append([y])
    return ", ".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in runs)


def _scored(days: np.ndarray, windows: tuple[tuple[str, str], ...]) -> int:
    ok = np.ones(len(days), dtype=bool)
    for a, b in windows:
        ok &= ~((days >= np.datetime64(a, "D")) & (days <= np.datetime64(b, "D")))
    return int(ok.sum())


@dataclass(frozen=True, eq=False)
class SearchSnapshot:
    """A checked snapshot (``load_snapshot``): what a search run may read and the windows it may read it over."""

    snapshot_id: str
    store: FeatureStore
    conventions: Conventions
    universes: tuple[str, ...]  # the search universe first, then the sub-universes
    selection: Window
    holdout: Window | None  # None: the calendar or the returns hold no session from HOLDOUT_START
    fields: tuple[str, ...]  # the search fields, sorted: every selection year held
    excluded: Mapping[str, str]  # every other known field -> why it is not a search field
    holdout_gaps: Mapping[str, str]  # search field -> why a holdout run cannot read it
    holdout_problems: tuple[str, ...]  # why no holdout run can be made; empty: the holdout is ready
    inputs: Mapping[str, str]  # what a selection run reads: field, internal input, universe:<NAME>, calendar,
    # conventions -> fingerprint (selection years only)
    holdout_inputs: Mapping[str, str]  # the same for a holdout run (its years); empty without a holdout

    @property
    def universe(self) -> str:
        return self.universes[0]

    def to_dict(self) -> dict:
        return {"snapshot_id": self.snapshot_id, "inputs": dict(sorted(self.inputs.items()))}

    def key(self) -> str:
        """Identifies what selection runs read: the id and ``inputs`` (no post-2023 change alters it)."""
        return _sha1(self.to_dict())

    def ref(self) -> SnapshotRef:
        """The snapshot reference a search run records (``RunConfig.snapshot``): the id and ``inputs``."""
        return SnapshotRef.from_dict(self.to_dict())

    def holdout_key(self) -> str:
        """Identifies what holdout runs read: the id and ``holdout_inputs``."""
        return _sha1({"snapshot_id": self.snapshot_id, "holdout_inputs": dict(sorted(self.holdout_inputs.items()))})

    def window(self, name: str) -> Window:
        """The "selection" or the "holdout" window (``SnapshotError`` when there is no holdout)."""
        if name not in ("selection", "holdout"):
            raise ValueError(f"window must be 'selection' or 'holdout', got {name!r}")
        if name == "holdout" and self.holdout is None:
            raise SnapshotError(f"the snapshot has no holdout: {'; '.join(self.holdout_problems)}")
        return self.selection if name == "selection" else self.holdout

    def settings(self, window: str = "selection", **variant) -> SimSettings:
        """``SimSettings`` for a run over the whole ``window`` ("selection" or "holdout") on the search universe;
        ``variant`` sets the other settings (decay, neutralization, truncation, ...)."""
        w = self.window(window)
        if fixed := sorted({"startDate", "endDate", "universe"} & set(variant)):
            raise ValueError(f"{', '.join(fixed)} come from the snapshot; choose the window instead")
        return SimSettings(universe=self.universe, startDate=w.start.isoformat(), endDate=w.bound.isoformat(),
                           **variant)

    def missing(self, expr: str, window: str = "selection") -> dict[str, str]:
        """Each field ``expr`` reads that the snapshot does not have for ``window`` -> the reason; empty when it can
        run there."""
        if window not in ("selection", "holdout"):
            raise ValueError(f"window must be 'selection' or 'holdout', got {window!r}")
        names, have = sorted(variable_names(expr)), set(self.fields)
        out = {n: self.excluded.get(n, "not a known field") for n in names if n not in have}
        if window == "holdout":
            out.update({n: self.holdout_gaps[n] for n in names if n in self.holdout_gaps})
        return dict(sorted(out.items()))

    def check(self, expr: str, window: str = "selection") -> None:
        """Raise ``MissingFields`` unless every field ``expr`` reads is a search field the ``window`` holds."""
        if missing := self.missing(expr, window):
            raise MissingFields(expr, missing)

    def simulate(self, expr: str, settings: SimSettings | None = None,
                 universe_override: str | None = None, *, keep_weights: bool = True) -> SimResult:
        """Simulate ``expr`` under ``settings`` (default ``self.settings()``: the selection window).
        ``keep_weights=False``: the result's ``weights`` hold only its dates (``alphalab.sim.engine.simulate``).

        The dates must lie inside the selection window or inside the holdout (one without problems), the universe
        must be the snapshot's and ``universe_override`` one of its sub-universes; then ``check`` for that window.
        Nothing after the window's last day is read, so ``pnl_extended`` stops there.
        """
        s = settings if settings is not None else self.settings()
        start, end = date.fromisoformat(s.startDate), date.fromisoformat(s.endDate)
        window = next((w for w in (self.selection, self.holdout) if w is not None and w.contains(start, end)), None)
        if window is None:
            hold = (f"{self.holdout.start} -> {self.holdout.bound}" if self.holdout is not None
                    else f"none: {'; '.join(self.holdout_problems)}")
            raise ValueError(f"settings dates {start} -> {end} are not inside the selection window "
                             f"({self.selection.start} -> {self.selection.bound}) or the holdout ({hold})")
        if s.universe.upper() != self.universe:
            raise ValueError(f"settings universe {s.universe} is not the snapshot's ({self.universe})")
        if universe_override is not None and universe_override.upper() not in self.universes:
            raise ValueError(f"universe_override {universe_override} is not one of {', '.join(self.universes)}")
        if window is self.holdout and self.holdout_problems:
            raise SnapshotError(f"the holdout cannot be run: {'; '.join(self.holdout_problems)}")
        self.check(expr, window.name)
        return simulate(expr, s, self.store, self.conventions, universe_override, read_until=window.bound,
                        keep_weights=keep_weights)


def _windows(store: FeatureStore, conv: Conventions, returns_unreadable: str | None = None
             ) -> tuple[Window, Window | None, list[str]]:
    """The selection window (else ``SnapshotError``) and the holdout, or None with the reason. ``returns_unreadable``:
    why a holdout year's returns file could not be fingerprinted (then there is no holdout)."""
    cal = store.sessions(date.min, date.max)
    if not len(cal):
        raise SnapshotError("the calendar is empty")
    sel = np.flatnonzero((cal >= np.datetime64(SELECTION_START, "D")) & (cal <= np.datetime64(SELECTION_END, "D")))
    hold = np.flatnonzero(cal >= np.datetime64(HOLDOUT_START, "D"))
    first = cal[0].item()
    if not len(sel):
        raise SnapshotError(f"the calendar ({first} -> {cal[-1].item()}) has no session in the selection window")
    if sel[0] < WARMUP_SESSIONS:
        raise SnapshotError(
            f"the calendar starts {first}: {sel[0]} sessions before the selection window's first session "
            f"{cal[sel[0]].item()}, the simulator's warm-up needs {WARMUP_SESSIONS}")
    if "returns" not in store.fields():
        raise SnapshotError("the store has no returns field")

    def window(name: str, start: date, end: date | None, idx: np.ndarray) -> Window:
        days = cal[idx]
        return Window(name, start, end, days[0].item(), days[-1].item(), len(days),
                      _scored(days, conv.excluded_windows), cal[max(0, idx[0] - WARMUP_SESSIONS)].item())

    selection = window("selection", SELECTION_START, SELECTION_END, sel)
    if not len(hold):
        return selection, None, [f"the calendar ends {cal[-1].item()}: no session from {HOLDOUT_START}"]
    # the holdout ends on the last session with returns (the PnL input), which may be before the calendar's end;
    # whatever the universes hold, and a return dated off the calendar does not count
    if returns_unreadable is not None:
        return selection, None, [f"the returns from {HOLDOUT_START} cannot be read: {returns_unreadable}"]
    try:
        last = store.last_valued("returns", HOLDOUT_START, cal[-1].item())
        if last is not None:  # every holdout year's file, not only the latest ones last_valued opens
            store.check_years("returns", HOLDOUT_START, last)
    except InputChanged:
        raise
    except Exception as e:  # e.g. an unreadable file: a holdout problem, never a refusal of the selection
        return selection, None, [f"the returns from {HOLDOUT_START} cannot be read: {_reason(e)}"]
    if last is None:
        return selection, None, [f"no returns on a session from {HOLDOUT_START} to the calendar's end "
                                 f"{cal[-1].item()}"]
    hold = hold[: int(np.searchsorted(cal[hold], np.datetime64(last, "D"), side="right"))]
    return selection, window("holdout", HOLDOUT_START, None, hold), []


def _shared_start(store: FeatureStore) -> date | None:
    """The first session a holdout run reads, whether or not the holdout can run (its returns may not be readable):
    ``WARMUP_SESSIONS`` before the calendar's first session from ``HOLDOUT_START``, as ``_windows`` sets the holdout's
    ``warmup_start``. Selection runs read [it, selection end] too. None when the calendar has no session from
    ``HOLDOUT_START``."""
    cal = store.sessions(date.min, date.max)
    hold = np.flatnonzero(cal >= np.datetime64(HOLDOUT_START, "D"))
    return cal[max(0, hold[0] - WARMUP_SESSIONS)].item() if len(hold) else None


def _reason(e: Exception) -> str:
    """A holdout problem's text: the message of a ``ValueError`` (a rule, a coverage end) or of an ``UnreadableInput``
    (it names the file), else the error type too."""
    return str(e) if isinstance(e, (ValueError, UnreadableInput)) else f"{type(e).__name__}: {e}"


def _pin_each(pin, years: Iterable[int], sel_years: Sequence[int]) -> tuple[dict[int, str], str]:
    """After pinning ``years`` at once raised ``UnreadableInput``: ``pin`` (a list of years -> their fingerprints) each
    year alone, so every other year is still fingerprinted and compared with its earlier pin (``InputChanged``). A
    year of ``sel_years`` that cannot be fingerprinted raises; returns the fingerprints and why a holdout year could
    not be."""
    files: dict[int, str] = {}
    why: list[str] = []
    for year in sorted(years):
        try:
            files.update(pin([year]))
        except UnreadableInput as e:
            if year in sel_years:
                raise
            why.append(_reason(e))
    return files, "; ".join(why)


def _has_members(store: FeatureStore, name: str, day: date, conv: Conventions) -> bool:
    members = store.universe(name, day, day, rule=conv.universe_rule).drop("date")
    return members.width > 0 and any(members.row(0))


def _check_universes(store: FeatureStore, conv: Conventions, universes: Sequence[str], sel_years: Sequence[int],
                     selection: Window, hold_years: Sequence[int], holdout: Window | None,
                     shared_start: date | None) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Universe fingerprints for selection and holdout runs; a selection-year problem raises (``SnapshotError``, or
    the store's ``ValueError`` for a rule or coverage), a holdout one is returned (including an unreadable holdout
    file or ETag sidecar, in any holdout year: every holdout year's member file is read). A member file of the
    holdout's warm-up (from ``shared_start``) that cannot be read is a selection-year problem, whether or not the
    holdout can run: selection runs read those years too. A change to a pinned input raises InputChanged for either
    window."""
    inputs: dict[str, str] = {}
    hold_inputs: dict[str, str] = {}
    problems: list[str] = []
    fingerprint_years = set(sel_years) | set(hold_years)
    for name in universes:
        unreadable = None
        try:  # both windows' years pinned at once, before any read
            files = store.universe_files(name, rule=conv.universe_rule, years=sel_years,
                                         fingerprint_years=fingerprint_years)
        except UnreadableInput:  # each year alone: a selection one raises, a holdout one is reported
            files, unreadable = _pin_each(lambda ys: store.universe_files(name, fingerprint_years=ys),
                                          fingerprint_years, sel_years)
            store.universe_files(name, rule=conv.universe_rule, years=sel_years, fingerprint_years=sel_years)
        if gaps := [y for y in sel_years if y not in files]:
            raise SnapshotError(f"universe {name} has no member file for {_years_text(gaps)}")
        for d in (selection.first_session, selection.last_session):
            if not _has_members(store, name, d, conv):
                raise SnapshotError(f"universe {name} has no members on {d}")
        inputs[f"universe:{name}"] = _digest(files, sel_years)
        if shared_start is not None:
            try:  # the holdout's warm-up, as a holdout run reads it: years selection runs read too
                store.universe(name, shared_start, selection.last_session, rule=conv.universe_rule)
            except InputChanged:
                raise
            except Exception as e:
                raise SnapshotError(f"universe {name} from {shared_start} to {selection.last_session} (the "
                                    f"holdout's warm-up, read by selection runs too): {_reason(e)}") from e
        if holdout is None:
            continue
        if unreadable is not None:
            problems.append(f"universe {name}: {unreadable}")
            continue
        hold_inputs[f"universe:{name}"] = _digest(files, hold_years)
        if gaps := [y for y in hold_years if y not in files]:
            problems.append(f"universe {name} has no member file for {_years_text(gaps)}")
            continue
        try:
            store.universe_files(name, rule=conv.universe_rule, years=hold_years, fingerprint_years=hold_years)
        except InputChanged:
            raise
        except Exception as e:
            problems.append(_reason(e))
            continue
        known = len(problems)
        for d in (holdout.first_session, holdout.last_session):
            try:
                if not _has_members(store, name, d, conv):
                    problems.append(f"universe {name} has no members on {d}")
            except InputChanged:
                raise
            except Exception as e:  # e.g. a TOPSP500 source whose coverage ends before the holdout does
                problems.append(f"universe {name} on {d}: {_reason(e)}" if not isinstance(e, ValueError) else str(e))
        if len(problems) > known:
            continue
        try:  # every holdout year's member file, as a holdout run reads them (not only its first and last session's)
            store.universe(name, holdout.first_session, holdout.last_session, rule=conv.universe_rule)
        except InputChanged:
            raise
        except Exception as e:
            problems.append(f"universe {name} from {holdout.first_session} to {holdout.last_session}: {_reason(e)}")
    return inputs, hold_inputs, problems


def load_snapshot(
    snapshot_id: str,
    store: FeatureStore | None = None,
    conventions: Conventions | None = None,
    *,
    universes: Sequence[str] = UNIVERSES,
    datasets: Sequence[str] = DATASETS,
    exclude: Mapping[str, str] = EXCLUDED,
    field_map: Mapping[str, FieldSpec] | None = None,
    expect: Mapping[str, str] | None = None,
) -> SearchSnapshot:
    """Check the historical snapshot and return it (see the module docstring).

    ``store`` defaults to ``FeatureStore.from_env()`` (the capped lake mirror; field year files download on first
    use), ``conventions`` to ``Conventions.load()``, ``field_map`` to ``load_field_map()``. ``universes``: TOP3000
    (the search universe) first, then sub-universes. ``exclude``: field -> reason, kept out of the search fields
    whatever the field map says; an excluded ``pv1`` field stays a simulator input (coverage-checked and
    fingerprinted). ``expect``: the ``inputs`` a run recorded; any difference raises ``SnapshotMismatch``.
    """
    if not isinstance(snapshot_id, str) or not _ID.fullmatch(snapshot_id):
        raise SnapshotError(f"snapshot_id must be 1-128 letters, digits, '.', '_' or '-' (not starting with '.', "
                            f"'_' or '-'), got {snapshot_id!r}")
    names = tuple(dict.fromkeys(u.upper() for u in universes))
    if not names:
        raise SnapshotError("no universe given")
    if names[0] != SEARCH_UNIVERSE:  # before anything is synced or read
        where = (f"start with {names[0]}" if SEARCH_UNIVERSE in names else f"do not include {SEARCH_UNIVERSE}")
        raise SnapshotError(f"universes {', '.join(names)} {where}: {SEARCH_UNIVERSE} must come first, as every "
                            f"window takes its securities from it")
    store = FeatureStore.from_env() if store is None else store.snapshot_view()
    store.lean = True  # its own store, read for the same windows run after run: cache those, not their sources
    conv = Conventions.load() if conventions is None else conventions
    if conv.price_adjustment != "raw":
        raise SnapshotError(f"price_adjustment must be 'raw', got {conv.price_adjustment!r}: back-adjusted levels are "
                            f"anchored at the store's last session, so holdout splits and dividends would change "
                            f"selection prices")
    specs = load_field_map() if field_map is None else field_map
    store.sync(names)

    store.pin_calendar_sessions()
    discovery_years = set(store.session_years(HOLDOUT_START, date.max))
    returns_unreadable = None
    try:  # pinned before the windows read it; one that cannot be fingerprinted leaves no holdout
        store.year_files("returns", discovery_years)
    except UnreadableInput:
        _, returns_unreadable = _pin_each(lambda ys: store.year_files("returns", ys), discovery_years, ())
    selection, holdout, problems = _windows(store, conv, returns_unreadable)

    def calendar_digest(end: date) -> str:
        return _sha1([str(day) for day in store.sessions(date.min, end)])

    inputs = {"calendar": calendar_digest(SELECTION_END), "conventions": _sha1(asdict(conv))}
    hold_inputs = {"calendar": calendar_digest(holdout.bound), "conventions": inputs["conventions"]} if holdout else {}
    # every year a selection run reads; a holdout run's (they overlap through the holdout's warm-up)
    sel_years = store.session_years(selection.warmup_start, selection.last_session)
    hold_years = store.session_years(holdout.warmup_start, holdout.last_session) if holdout else []
    shared_start = _shared_start(store)  # whether or not the holdout can run
    found, hold_found, upro = _check_universes(store, conv, names, sel_years, selection, hold_years, holdout,
                                               shared_start)
    inputs.update(found)
    hold_inputs.update(hold_found)
    problems += upro

    window_years = set(sel_years) | set(hold_years)

    def gaps(field: str) -> tuple[list[int], list[int], dict[int, str], str | None]:
        """Selection gaps, holdout gaps, fingerprints, and why a holdout-only year could not be fingerprinted (then
        the holdout gaps are not known)."""
        years = window_years | discovery_years if field == "returns" else window_years
        try:
            files, unreadable = store.year_files(field, years), None
        except UnreadableInput:  # each year alone: a selection one raises, a holdout one is reported
            files, unreadable = _pin_each(lambda ys: store.year_files(field, ys), years, sel_years)
        hold_gaps = [y for y in hold_years if y not in files] if unreadable is None else []
        return [y for y in sel_years if y not in files], hold_gaps, files, unreadable

    pv1 = sorted(PV1_FIELDS)
    for f in pv1:  # the simulator's own inputs: no partial price panel
        sel_gaps, hold_gaps, files, unreadable = gaps(f)
        if sel_gaps:
            raise SnapshotError(f"pv1 field {f} has no year file for {_years_text(sel_gaps)}")
        inputs[f] = _digest(files, sel_years)
        if shared_start is not None:
            try:  # the holdout's warm-up, as a holdout run reads it: years selection runs read too
                store.check_years(f, shared_start, selection.last_session)
            except InputChanged:
                raise
            except Exception as e:
                raise SnapshotError(f"pv1 field {f} from {shared_start} to {selection.last_session} (the holdout's "
                                    f"warm-up, read by selection runs too): {_reason(e)}") from e
        if holdout is None:
            continue
        if unreadable is not None:
            problems.append(f"pv1 field {f}: {unreadable}")
            continue
        hold_inputs[f] = _digest(files, hold_years)
        if hold_gaps:
            problems.append(f"pv1 field {f} has no year file for {_years_text(hold_gaps)}")
            continue
        try:  # every holdout year's file opened, as holdout runs read them
            store.check_years(f, HOLDOUT_START, holdout.last_session)
        except InputChanged:
            raise
        except Exception as e:
            problems.append(f"pv1 field {f}: {_reason(e)}")

    # a public pv1 field kept out of the search stays a simulator input: checked and fingerprinted above
    excluded: dict[str, str] = {f: "a simulator input, not a search field" for f in PV1_INTERNAL}
    holdout_gaps: dict[str, str] = {}
    public = [f for f in pv1 if f not in PV1_INTERNAL]
    if "pv1" not in datasets:
        excluded.update({f: "dataset pv1 is not in this snapshot" for f in public})
    else:
        excluded.update({f: exclude[f] for f in public if f in exclude})
    fields = [f for f in public if f not in excluded]
    for fid, spec in sorted(specs.items()):
        if fid in PV1_FIELDS:  # decided above, whatever an entry of the same name says (same store field)
            continue
        if spec.dataset not in datasets:
            excluded[fid] = f"dataset {spec.dataset} is not in this snapshot"
        elif not VERIFIED & set(spec.status):
            excluded[fid] = f"field map status {'/'.join(spec.status)}"
        elif fid in exclude:
            excluded[fid] = exclude[fid]
        else:
            sel_gaps, hold_gaps, files, unreadable = gaps(fid)
            if sel_gaps:
                excluded[fid] = f"no year file for {_years_text(sel_gaps)}"
                continue
            fields.append(fid)
            inputs[fid] = _digest(files, sel_years)
            if holdout is None:
                continue
            if unreadable is not None:  # fingerprinted, not opened: opening every field's holdout years downloads them
                holdout_gaps[fid] = unreadable
                continue
            hold_inputs[fid] = _digest(files, hold_years)
            if hold_gaps:
                holdout_gaps[fid] = f"no year file for {_years_text(hold_gaps)}"
    if not fields:
        raise SnapshotError(f"no search field in datasets {', '.join(datasets)}")

    if expect is not None:
        _compare(snapshot_id, dict(expect), inputs)
    snap = SearchSnapshot(snapshot_id, store, conv, names, selection, holdout, tuple(sorted(fields)), excluded,
                          holdout_gaps, tuple(problems), dict(sorted(inputs.items())), dict(sorted(hold_inputs.items())))
    hold = ("none" if holdout is None else
            f"{holdout.first_session} -> {holdout.last_session} ({holdout.scored_sessions}), "
            f"{len(problems)} problem(s), {len(holdout_gaps)} field(s) it lacks")
    log.info("snapshot %s (%s): %d search fields, %d excluded; selection %s -> %s (%d scored sessions), warm-up "
             "from %s; holdout %s", snapshot_id, snap.key()[:12], len(snap.fields), len(excluded),
             selection.first_session, selection.last_session, selection.scored_sessions, selection.warmup_start,
             hold)
    for p in problems:
        log.warning("snapshot %s: the holdout cannot run: %s", snapshot_id, p)
    return snap


def _compare(snapshot_id: str, expect: dict[str, str], got: dict[str, str]) -> None:
    changed = sorted(k for k in expect.keys() & got.keys() if expect[k] != got[k])
    new, gone = sorted(got.keys() - expect.keys()), sorted(expect.keys() - got.keys())
    if not (changed or new or gone):
        return

    def show(kind: str, names: list[str]) -> str:
        more = f" and {len(names) - _LIST} more" if len(names) > _LIST else ""
        return f"{kind} {', '.join(names[:_LIST])}{more}"

    parts = [show(k, v) for k, v in (("changed", changed), ("new", new), ("gone", gone)) if v]
    raise SnapshotMismatch(f"snapshot {snapshot_id} differs from the recorded inputs: {'; '.join(parts)}")
