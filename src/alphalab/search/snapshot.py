"""The historical snapshot an alpha search reads, checked before any candidate runs.

``load_snapshot`` connects the ``FeatureStore`` (the capped lake mirror), the field map, the point-in-time universes
and the simulator for one search run, and refuses (``SnapshotError``) a snapshot it cannot run as described:

- **Windows.** Selection is ``SELECTION_START`` -> ``SELECTION_END`` (2014-01-01 -> 2023-12-31, the IS ladder's
  ten years; the ``SimSettings`` default dates). The holdout is every session from ``HOLDOUT_START`` (2024-01-01)
  through the last one with returns data; it is never used for selection. Each ``Window`` gives the sessions
  actually covered, their count with and without the conventions' excluded windows, and the session where the
  simulator's ``WARMUP_SESSIONS`` warm-up starts. The calendar must hold the whole warm-up before the selection
  window and at least one holdout session.
- **Fields.** The search fields are the public ``pv1`` price, volume and group fields plus the fields of the other
  ``DATASETS`` (fundamental6, fundamental2) that the field map marks replicated or approximated, less ``EXCLUDED``
  (found by hand, ENG-251) and less any field missing a year file in a year from the selection warm-up through the
  holdout (a discontinued source item). ``excluded`` gives every other known field with the reason. Every ``pv1``
  field, the simulator's internal inputs included, must have every year file, else the snapshot is refused.
- **Prices.** ``conventions.price_adjustment`` must be ``raw``. Back-adjusted levels are anchored at the store's
  last session, so a split or dividend in the holdout would rescale every earlier price and change selection
  results: the selection window would see holdout data.
- **Universes.** ``UNIVERSES`` (TOP3000, and the TOP1000 and TOP500 sub-universes of the consultant tests) must
  have a member file for every year, built under ``conventions.universe_rule``, and members on the first and the
  last session of both windows.
- **Identity.** ``snapshot_id`` is a name (1-128 letters, digits, ``.``, ``_``, ``-``). ``inputs`` maps every
  field and internal input, each universe (``universe:<NAME>``), the calendar and the conventions to a fingerprint
  of what is read (S3 ETags; a hash of local-only files). ``to_dict()`` is the id plus the inputs, the shape of a
  search run's snapshot reference; ``key()`` is its sha1. ``expect`` (inputs a run recorded earlier): any
  difference raises ``SnapshotMismatch`` naming the inputs that changed. Each input is fingerprinted before it is
  read, and every later read through the snapshot's store is of the fingerprinted object: one whose source changed
  since raises ``InputChanged`` (``alphalab.sim.store``) instead of being read.

Coverage is checked per year file, not per session: a sparse field (an as-reported footnote item) stays eligible.

Candidates: ``missing`` / ``check`` name every field an expression reads that the snapshot lacks, with the reason,
before any data is loaded; ``simulate`` checks first, refuses settings whose dates are not inside one window or
whose universe is not the snapshot's, and runs the simulator. Its result for a run inside the selection window has
``pnl_extended`` cut at ``SELECTION_END``: the simulator appends the first session after endDate (BRAIN's overall
IS statistics include it), which for the full window is the first holdout session.

Fields are point-in-time as stored: a fundamental appears from the session of its publication, not its period end.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date

import numpy as np
import polars as pl

from alphalab.build.features_pv1 import FIELDS as PV1_FIELDS
from alphalab.fields.field_map import FieldSpec, load_field_map
from alphalab.sim.engine import WARMUP_SESSIONS, SimResult, simulate
from alphalab.sim.expr import variable_names
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore

SELECTION_START, SELECTION_END = date(2014, 1, 1), date(2023, 12, 31)
HOLDOUT_START = date(2024, 1, 1)
DATASETS = ("pv1", "fundamental6", "fundamental2")
UNIVERSES = ("TOP3000", "TOP1000", "TOP500")  # the search universe first, then the sub-universe checks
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


def _digest(files: Mapping[int, str], first_year: int) -> str:
    """One fingerprint for the year files a run may read: every one from ``first_year`` on."""
    return _sha1({str(y): fp for y, fp in files.items() if y >= first_year})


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
    holdout: Window
    fields: tuple[str, ...]  # the search fields, sorted
    excluded: Mapping[str, str]  # every other known field -> why it is not a search field
    inputs: Mapping[str, str]  # field, internal input, universe:<NAME>, calendar, conventions -> fingerprint

    @property
    def universe(self) -> str:
        return self.universes[0]

    def to_dict(self) -> dict:
        return {"snapshot_id": self.snapshot_id, "inputs": dict(sorted(self.inputs.items()))}

    def key(self) -> str:
        return _sha1(self.to_dict())

    def settings(self, window: str = "selection", **variant) -> SimSettings:
        """``SimSettings`` for a run over the whole ``window`` ("selection" or "holdout") on the search universe;
        ``variant`` sets the other settings (decay, neutralization, truncation, ...)."""
        w = {"selection": self.selection, "holdout": self.holdout}.get(window)
        if w is None:
            raise ValueError(f"window must be 'selection' or 'holdout', got {window!r}")
        if fixed := sorted({"startDate", "endDate", "universe"} & set(variant)):
            raise ValueError(f"{', '.join(fixed)} come from the snapshot; choose the window instead")
        return SimSettings(universe=self.universe, startDate=w.start.isoformat(), endDate=w.bound.isoformat(),
                           **variant)

    def missing(self, expr: str) -> dict[str, str]:
        """Each field ``expr`` reads that the snapshot does not have -> the reason; empty when it can run."""
        have = set(self.fields)
        return {name: self.excluded.get(name, "not a known field")
                for name in sorted(variable_names(expr)) if name not in have}

    def check(self, expr: str) -> None:
        """Raise ``MissingFields`` unless every field ``expr`` reads is a search field of the snapshot."""
        if missing := self.missing(expr):
            raise MissingFields(expr, missing)

    def simulate(self, expr: str, settings: SimSettings | None = None,
                 universe_override: str | None = None) -> SimResult:
        """``check`` ``expr``, then simulate it under ``settings`` (default ``self.settings()``: the selection window).

        The dates must lie inside the selection window or inside the holdout, the universe must be the snapshot's
        and ``universe_override`` one of its sub-universes. ``pnl_extended`` stops at the window's last day.
        """
        self.check(expr)
        s = settings if settings is not None else self.settings()
        start, end = date.fromisoformat(s.startDate), date.fromisoformat(s.endDate)
        window = next((w for w in (self.selection, self.holdout) if w.contains(start, end)), None)
        if window is None:
            raise ValueError(
                f"settings dates {start} -> {end} are not inside the selection window ({self.selection.start} -> "
                f"{self.selection.bound}) or the holdout ({self.holdout.start} -> {self.holdout.bound})")
        if s.universe.upper() != self.universe:
            raise ValueError(f"settings universe {s.universe} is not the snapshot's ({self.universe})")
        if universe_override is not None and universe_override.upper() not in self.universes:
            raise ValueError(f"universe_override {universe_override} is not one of {', '.join(self.universes)}")
        res = simulate(expr, s, self.store, self.conventions, universe_override)
        ext = res.pnl_extended.filter(pl.col("date") <= window.bound)
        return res if ext.height == res.pnl_extended.height else replace(res, pnl_extended=ext)


def _windows(store: FeatureStore, conv: Conventions) -> tuple[Window, Window]:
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
    if not len(hold):
        raise SnapshotError(f"the calendar ends {cal[-1].item()}: no holdout session from {HOLDOUT_START}")

    # the holdout ends on the last session with returns (the PnL input), which may be before the calendar's end
    if "returns" not in store.fields():
        raise SnapshotError("the store has no returns field")
    last = None
    for year in range(cal[-1].item().year, HOLDOUT_START.year - 1, -1):  # latest year first: one year file each
        ret = store.load("returns", max(date(year, 1, 1), HOLDOUT_START), min(date(year, 12, 31), cal[-1].item()))
        if ret.width > 1 and ret.height:
            has = ret.select(pl.any_horizontal(pl.exclude("date").is_not_null()))[:, 0].to_numpy()
            if has.any():
                last = ret["date"].to_numpy()[np.flatnonzero(has)[-1]]
                break
    if last is None:
        raise SnapshotError(f"no returns from {HOLDOUT_START} to the calendar's end {cal[-1].item()}")
    hold = hold[: int(np.searchsorted(cal[hold], last, side="right"))]

    def window(name: str, start: date, end: date | None, idx: np.ndarray) -> Window:
        days = cal[idx]
        return Window(name, start, end, days[0].item(), days[-1].item(), len(days),
                      _scored(days, conv.excluded_windows), cal[max(0, idx[0] - WARMUP_SESSIONS)].item())

    return window("selection", SELECTION_START, SELECTION_END, sel), window("holdout", HOLDOUT_START, None, hold)


def _check_universes(store: FeatureStore, conv: Conventions, universes: Sequence[str], years: range,
                     windows: Sequence[Window]) -> dict[str, str]:
    out = {}
    for name in universes:
        files = store.universe_files(name, rule=conv.universe_rule)
        if gaps := [y for y in years if y not in files]:
            raise SnapshotError(f"universe {name} has no member file for {_years_text(gaps)}")
        for d in sorted({day for w in windows for day in (w.first_session, w.last_session)}):
            members = store.universe(name, d, d, rule=conv.universe_rule).drop("date")
            if members.width == 0 or not any(members.row(0)):
                raise SnapshotError(f"universe {name} has no members on {d}")
        out[f"universe:{name}"] = _digest(files, years.start)
    return out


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
    use), ``conventions`` to ``Conventions.load()``, ``field_map`` to ``load_field_map()``. ``universes``: the
    search universe first. ``exclude``: field -> reason, kept out whatever the field map says. ``expect``: the
    ``inputs`` a run recorded; any difference raises ``SnapshotMismatch``.
    """
    if not isinstance(snapshot_id, str) or not _ID.fullmatch(snapshot_id):
        raise SnapshotError(f"snapshot_id must be 1-128 letters, digits, '.', '_' or '-' (not starting with '.', "
                            f"'_' or '-'), got {snapshot_id!r}")
    store = FeatureStore.from_env() if store is None else store
    conv = Conventions.load() if conventions is None else conventions
    if conv.price_adjustment != "raw":
        raise SnapshotError(f"price_adjustment must be 'raw', got {conv.price_adjustment!r}: back-adjusted levels are "
                            f"anchored at the store's last session, so holdout splits and dividends would change "
                            f"selection prices")
    specs = load_field_map() if field_map is None else field_map
    names = tuple(dict.fromkeys(u.upper() for u in universes))
    if not names:
        raise SnapshotError("no universe given")
    store.sync(names)  # forgets earlier fingerprints and cached reads

    # fingerprint, then read: the store reads only the fingerprinted objects from here on (else InputChanged)
    inputs = {"calendar": store.calendar_fingerprint(), "conventions": _sha1(asdict(conv))}
    store.year_files("returns")  # _windows reads it; fingerprinted with the pv1 fields below
    selection, holdout = _windows(store, conv)
    years = range(selection.warmup_start.year, holdout.last_session.year + 1)  # every year a run reads
    inputs.update(_check_universes(store, conv, names, years, (selection, holdout)))

    def gaps(field: str) -> tuple[list[int], dict[int, str]]:
        files = store.year_files(field)
        return [y for y in years if y not in files], files

    pv1 = sorted(PV1_FIELDS)
    for f in pv1:  # the simulator's own inputs: no partial price panel
        missing, files = gaps(f)
        if missing:
            raise SnapshotError(f"pv1 field {f} has no year file for {_years_text(missing)}")
        inputs[f] = _digest(files, years.start)

    excluded: dict[str, str] = {f: "a simulator input, not a search field" for f in PV1_INTERNAL}
    fields = [f for f in pv1 if f not in PV1_INTERNAL] if "pv1" in datasets else []
    if "pv1" not in datasets:
        excluded.update({f: "dataset pv1 is not in this snapshot" for f in pv1 if f not in PV1_INTERNAL})
    for fid, spec in sorted(specs.items()):
        if spec.dataset not in datasets:
            excluded[fid] = f"dataset {spec.dataset} is not in this snapshot"
        elif not VERIFIED & set(spec.status):
            excluded[fid] = f"field map status {'/'.join(spec.status)}"
        elif fid in exclude:
            excluded[fid] = exclude[fid]
        else:
            missing, files = gaps(fid)
            if missing:
                excluded[fid] = f"no year file for {_years_text(missing)}"
                continue
            fields.append(fid)
            inputs[fid] = _digest(files, years.start)
    if not fields:
        raise SnapshotError(f"no search field in datasets {', '.join(datasets)}")

    if expect is not None:
        _compare(snapshot_id, dict(expect), inputs)
    snap = SearchSnapshot(snapshot_id, store, conv, names, selection, holdout, tuple(sorted(fields)), excluded,
                          dict(sorted(inputs.items())))
    log.info("snapshot %s (%s): %d search fields, %d excluded; selection %s -> %s (%d scored sessions), holdout "
             "%s -> %s (%d), warm-up from %s", snapshot_id, snap.key()[:12], len(snap.fields), len(excluded),
             selection.first_session, selection.last_session, selection.scored_sessions, holdout.first_session,
             holdout.last_session, holdout.scored_sessions, selection.warmup_start)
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
