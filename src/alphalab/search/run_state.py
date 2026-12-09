"""Run and hypothesis records for the alpha search, with a checkpoint per trial so a stopped run resumes.

PRIVATE: a real run lives under the lake mirror (``alphalab/search/runs/<run_id>/``, the default root), is backed
up to the private bucket with ``RunState.backup`` and never goes into git. Before ``run.db`` is first opened (to
create, resume or read the status of a run), the run's folder, ``run.db`` and its SQLite side files (``run_paths``)
are checked with their links followed, and any of them inside a git checkout is refused.

A run is fixed by its ``RunConfig``:

- ``snapshot`` (``SnapshotRef``): the snapshot id and a fingerprint (manifest key, ETag or hash) per input field;
- ``hypotheses`` (``Hypothesis``): each idea with its published source, economic rationale, expected sign, horizon,
  the snapshot fields it selects, its template family and its trial cap;
- ``settings`` (``SimSettings``): the base simulation settings. Their dates are the selection window; a trial may
  change only ``VARIANT_SETTINGS`` (decay, neutralization, truncation), never the dates or the universe;
- ``budget``: the most trials the run may charge;
- ``conventions``: the simulator conventions' key (``conventions_key``), empty when not given.

The config's fingerprint is the run's identity. Reopening a run folder with any other config raises
``IncompatibleCheckpoint``, naming what changed, instead of reusing trials computed under the old one.

A trial is one expression under one settings on the run's snapshot. Its key is the sha1 of the whitespace-free
expression, ``SimSettings.key()`` (dates included) and the snapshot key, so the same trial asked for twice, by the
same hypothesis or another, has one row and one result. Each row keeps the settings, settings key, snapshot id and
snapshot key that produced its result; ``open`` checks every row against the config.

Budget: a trial is charged once, when first claimed (status ``running``), to the run budget and to the cap of the
hypothesis that claimed it. A trial interrupted while running stays ``running``: a resumed run evaluates it again
without charging it again. ``done`` and ``failed`` trials are never evaluated again. Claims are numbered (``seq``)
in order, so a resumed run that makes the same claims in the same order ends with the same records as one that was
never stopped.

Generations: the candidates a provider proposed for a hypothesis (``alphalab.search.generation``) are saved once per
(hypothesis, attempt) with ``save_generation``, so a resumed run reuses them instead of asking the provider again.
A generation charges nothing; its candidates are charged when claimed as trials. Each call to a provider, answered or
not, is appended to the provider log (``record_provider_call``); it charges nothing either. A generation and the
log entry of the call that produced it are written in one transaction (``save_generation(..., call=...)``), as are a
stop and its log entry (``stop(call=...)``), so a saved generation never lacks its entry.

Records: named JSON records of the search loop (``alphalab.search.run``), each written once (``save_record``,
``save_records`` for several in one transaction): the run's plan (the order its hypotheses get the budget, and what
decided it), the screening inputs it was set up with, and its report. ``open(..., records=...)`` writes records
with the run's creation in one transaction, so a run never exists without its plan; ``finish(records=...,
shortlist=...)`` writes records and the frozen shortlist and closes the run in one transaction, so a search run that
finished always has its shortlist.
``RunState.resume`` reopens a run folder under the configuration it recorded.

Layout: ``<root>/<run_id>/run.db`` (SQLite).

- Table ``run``, one row: ``schema_version``, ``run_id``, ``fingerprint``, ``config`` (JSON), ``status``
  (running -> stopped -> running ... -> finished), ``resumes`` (times reopened), ``created_at``, ``updated_at``
  (any write to the records, the provider log of a finished run included), ``finished_at`` (the first close; a
  repeated ``finish`` keeps it). ``finished_at`` was added after format 1 shipped: opening an older folder adds the
  column, NULL for a run closed before then.
- Table ``trials``: ``seq`` INTEGER PRIMARY KEY, ``trial_key`` UNIQUE, ``hypothesis_id`` (the claimer, charged),
  ``expression`` (as first given), ``settings`` (JSON), ``settings_key``, ``snapshot_id``, ``snapshot_key``,
  ``status`` (running -> done | failed), ``result`` (JSON), ``error``, ``claimed_at``, ``finished_at``.
- Table ``generations``: (``hypothesis_id``, ``attempt``) PRIMARY KEY (attempt 0 is the base generation, then the
  revisions), ``provider``, ``record`` (JSON, the generator's), ``created_at``. Added after format 1 shipped; it
  is created on open, so a format-1 folder written before it reads as having no generations.
- Table ``provider_calls``: ``seq`` INTEGER PRIMARY KEY, ``hypothesis_id``, ``attempt``, ``provider``, ``outcome``,
  ``detail`` (JSON), ``created_at``. The log of every call to a generation provider and of a stop when no provider
  could answer (``alphalab.search.providers``): who was asked, what came of it, the usage windows the provider
  reported and the gate after the call. Added like ``generations``.
- Table ``shortlist``, at most one row: ``record`` (JSON, ``alphalab.search.holdout``'s frozen shortlist),
  ``created_at``. Written once: with the close (``finish(shortlist=...)``, as the search does), or on a finished
  run (``save_shortlist``).
- Table ``holdout_binding``, at most one row: ``record`` (JSON, the holdout the run is measured on), ``created_at``.
  Written once, after the shortlist and before anything is measured (``bind_holdout``).
- Table ``holdout``: ``trial_key`` PRIMARY KEY (a trial of the run), ``record`` (JSON, its held-out outcome),
  ``created_at``. Written once per trial, after the binding (``save_holdout``). These three tables were added after
  format 1 shipped, like ``generations``.
- Table ``records``: ``name`` PRIMARY KEY, ``record`` (JSON), ``created_at``. Added like ``generations``.

Timestamps are ISO-8601 UTC text.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from dataclasses import fields as dc_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphalab.sim.settings import Conventions, SimSettings
from alphalab.utils.private import private_temp_base, refuse_inside_git, sqlite_write_paths

SCHEMA_VERSION = 1
RUNS_PREFIX = "alphalab/search/runs"  # lake key prefix (and mirror folder) of the run records
VARIANT_SETTINGS = ("decay", "neutralization", "truncation")  # what a trial may change from the run's settings
DEFAULT_TRIAL_CAP = 24  # trials per hypothesis (design spec, search loop step 4)
DUPLICATE = "duplicate"  # provider log outcome of a call whose answer an overlapping call had already saved
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS run (
    schema_version INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    config TEXT NOT NULL,
    status TEXT NOT NULL,
    resumes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS trials (
    seq INTEGER PRIMARY KEY,
    trial_key TEXT NOT NULL UNIQUE,
    hypothesis_id TEXT NOT NULL,
    expression TEXT NOT NULL,
    settings TEXT NOT NULL,
    settings_key TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    snapshot_key TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    error TEXT,
    claimed_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE TABLE IF NOT EXISTS generations (
    hypothesis_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    provider TEXT NOT NULL,
    record TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (hypothesis_id, attempt)
);
CREATE TABLE IF NOT EXISTS provider_calls (
    seq INTEGER PRIMARY KEY,
    hypothesis_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    provider TEXT NOT NULL,
    outcome TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS records (
    name TEXT PRIMARY KEY,
    record TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shortlist (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    record TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS holdout_binding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    record TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS holdout (
    trial_key TEXT PRIMARY KEY,
    record TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class RunStateError(Exception):
    """Illegal use of a run's records."""


class IncompatibleCheckpoint(RunStateError):
    """The run folder was recorded under another configuration (or its trial rows do not match it)."""


class BudgetExhausted(RunStateError):
    """No budget left for a new trial."""


class RunBudgetExhausted(BudgetExhausted):
    """The run has charged its whole budget."""


class HypothesisCapReached(BudgetExhausted):
    """The hypothesis has charged its trial cap."""


class RunClosed(RunStateError):
    """The run is finished; it takes no new trials."""


def _jsonable(o: Any) -> Any:
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if is_dataclass(o) and not isinstance(o, type):
        return asdict(o)
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_jsonable)


def _sha1(obj: Any) -> str:
    return hashlib.sha1(_canon(obj).encode()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_id(kind: str, value: Any) -> None:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{kind} must be 1-128 letters, digits, '.', '_' or '-' (not starting with '.', '_' "
                         f"or '-'), got {value!r}")


def _positive_int(kind: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{kind} must be a positive integer, got {value!r}")


def _check_attempt(attempt: Any) -> None:
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"attempt must be a non-negative integer, got {attempt!r}")


def normalize_expression(expression: str) -> str:
    """The expression without whitespace (the same normalization as the factor pool's dedup key)."""
    return re.sub(r"\s+", "", expression)


def conventions_key(conv: Conventions) -> str:
    """sha1 of the simulator conventions, for ``RunConfig.conventions``."""
    return _sha1(asdict(conv))


@dataclass(frozen=True)
class Hypothesis:
    """One cited research idea (a hypothesis card). ``fields`` are the snapshot inputs it selects;
    ``expected_sign`` is +1 or -1; ``horizon_days`` the holding horizon in trading days."""

    hypothesis_id: str
    statement: str
    source: str  # the published source (citation)
    rationale: str  # the economic mechanism
    expected_sign: int
    horizon_days: int
    fields: tuple[str, ...]
    family: str = ""  # template family, free text
    trial_cap: int = DEFAULT_TRIAL_CAP

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(self.fields))
        _check_id("hypothesis_id", self.hypothesis_id)
        for name in ("statement", "source", "rationale"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"hypothesis {self.hypothesis_id}: {name} is empty")
        if isinstance(self.expected_sign, bool) or self.expected_sign not in (1, -1):
            raise ValueError(f"hypothesis {self.hypothesis_id}: expected_sign must be +1 or -1, "
                             f"got {self.expected_sign!r}")
        _positive_int(f"hypothesis {self.hypothesis_id}: horizon_days", self.horizon_days)
        _positive_int(f"hypothesis {self.hypothesis_id}: trial_cap", self.trial_cap)
        if not self.fields or any(not isinstance(f, str) or not f for f in self.fields):
            raise ValueError(f"hypothesis {self.hypothesis_id}: fields must be non-empty names, got {self.fields!r}")
        if len(set(self.fields)) != len(self.fields):
            raise ValueError(f"hypothesis {self.hypothesis_id}: repeated field in {self.fields!r}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fields"] = list(self.fields)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Hypothesis:
        return cls(**d)


@dataclass(frozen=True)
class SnapshotRef:
    """The snapshot a run reads: its id and, per input field, a fingerprint (manifest key, ETag or hash) of the
    data behind it. Accepts ``inputs`` as a mapping; stores it as sorted (field, fingerprint) pairs."""

    snapshot_id: str
    inputs: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _check_id("snapshot_id", self.snapshot_id)
        pairs = tuple(sorted(dict(self.inputs).items()))
        if not pairs:
            raise ValueError(f"snapshot {self.snapshot_id}: no inputs")
        for name, fp in pairs:
            if not isinstance(name, str) or not name or not isinstance(fp, str) or not fp:
                raise ValueError(f"snapshot {self.snapshot_id}: each input needs a name and a fingerprint, "
                                 f"got {name!r}: {fp!r}")
        object.__setattr__(self, "inputs", pairs)

    @property
    def fields(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.inputs)

    def key(self) -> str:
        return _sha1(self.to_dict())

    def to_dict(self) -> dict:
        return {"snapshot_id": self.snapshot_id, "inputs": dict(self.inputs)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SnapshotRef:
        return cls(d["snapshot_id"], d["inputs"])


@dataclass(frozen=True)
class RunConfig:
    """Everything that decides a run's trials and results; its fingerprint is the run's identity."""

    run_id: str
    snapshot: SnapshotRef
    hypotheses: tuple[Hypothesis, ...]
    settings: SimSettings
    budget: int
    conventions: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "hypotheses", tuple(self.hypotheses))
        _check_id("run_id", self.run_id)
        _positive_int(f"run {self.run_id}: budget", self.budget)
        if not self.hypotheses:
            raise ValueError(f"run {self.run_id}: no hypotheses")
        ids = [h.hypothesis_id for h in self.hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError(f"run {self.run_id}: repeated hypothesis id in {ids}")
        for h in self.hypotheses:
            missing = sorted(set(h.fields) - self.snapshot.fields)
            if missing:
                raise ValueError(f"hypothesis {h.hypothesis_id} selects fields that snapshot "
                                 f"{self.snapshot.snapshot_id} does not have: {missing}")

    def hypothesis(self, hypothesis_id: str) -> Hypothesis:
        for h in self.hypotheses:
            if h.hypothesis_id == hypothesis_id:
                return h
        raise KeyError(f"run {self.run_id} has no hypothesis {hypothesis_id!r}")

    def to_dict(self) -> dict:
        return {"run_id": self.run_id, "snapshot": self.snapshot.to_dict(),
                "hypotheses": [h.to_dict() for h in self.hypotheses], "settings": self.settings.to_brain(),
                "budget": self.budget, "conventions": self.conventions}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> RunConfig:
        return cls(run_id=d["run_id"], snapshot=SnapshotRef.from_dict(d["snapshot"]),
                   hypotheses=tuple(Hypothesis.from_dict(h) for h in d["hypotheses"]),
                   settings=SimSettings.from_brain(d["settings"]), budget=d["budget"],
                   conventions=d.get("conventions", ""))

    def fingerprint(self) -> str:
        return _sha1(self.to_dict())


@dataclass(frozen=True)
class ProviderCall:
    """One provider log entry: a call to a generation provider (or the router's stop) for generation ``attempt`` of
    ``hypothesis_id``, its ``outcome`` (a short word such as ``accepted`` or ``limit``) and a JSON-serializable
    ``detail``."""

    hypothesis_id: str
    attempt: int
    provider: str
    outcome: str
    detail: Mapping[str, Any] | None = None


def trial_key(expression: str, settings: SimSettings, snapshot: SnapshotRef) -> str:
    """A trial's identity: the whitespace-free expression, the full settings (dates included) and the snapshot."""
    return _sha1([normalize_expression(expression), settings.key(), snapshot.key()])


@dataclass(frozen=True)
class Trial:
    seq: int
    key: str
    hypothesis_id: str
    expression: str
    settings: SimSettings
    settings_key: str
    snapshot_id: str
    snapshot_key: str
    status: str  # running | done | failed
    result: dict | None
    error: str | None
    claimed_at: str
    finished_at: str | None

    @property
    def completed(self) -> bool:
        return self.status in ("done", "failed")


def run_paths(run_dir: Path | str) -> list[Path]:
    """Where a run's records are written: its folder, ``run.db`` and SQLite's side files beside it."""
    return sqlite_write_paths(Path(run_dir) / "run.db")


def _refuse_public(run_dir: Path) -> None:
    """``ValueError`` when a place the run's records are written (``run_paths``, links followed) is inside a git
    checkout; checked before ``run.db`` is first opened, even to read it. Writes nothing."""
    refuse_inside_git(run_paths(run_dir), "the run record",
                      f". Use the lake mirror ({RUNS_PREFIX}) or another private folder.")


class RunState:
    """The records of one search run. Create or resume with ``RunState.open``."""

    def __init__(self, path: Path, config: RunConfig):
        self.path = Path(path)
        self.config = config
        self._snapshot_key = config.snapshot.key()

    @classmethod
    def open(cls, config: RunConfig, root: Path | str | None = None, *, client: Any = None,
             records: Mapping[str, Mapping[str, Any]] | None = None) -> RunState:
        """Create the run's records under ``root/<run_id>/``, or resume them when the folder exists.

        ``root`` defaults to ``alphalab/search/runs`` in the lake mirror of ``client`` (``LakeClient.from_env()``).
        ``records`` (name -> record, as ``save_record`` takes them) are written with the run's creation in one
        transaction, so a run never exists without them; a run that exists must hold the same ones (one it lacks is
        added). Raises ``IncompatibleCheckpoint`` when the folder holds a run recorded under another config or with
        other ``records``, and ``ValueError`` when the folder, ``run.db`` or a side file of it, links followed, is
        inside a git checkout (run records are private)."""
        bodies = {}
        for name, record in (records or {}).items():
            _check_id("record name", name)
            bodies[name] = _canon(dict(record))
        if root is None:
            if client is None:
                from alphalab.lake.client import LakeClient
                client = LakeClient.from_env()
            root = client.local_path(RUNS_PREFIX)
        run_dir = Path(root) / config.run_id
        _refuse_public(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        state = cls(run_dir / "run.db", config)
        state._init(bodies)
        return state

    @staticmethod
    def folder(run_id: str, root: Path | str | None = None, *, client: Any = None) -> Path:
        """The folder of run ``run_id`` under ``root`` (default as in ``open``); resolves the path only."""
        _check_id("run_id", run_id)
        if root is None:
            if client is None:
                from alphalab.lake.client import LakeClient
                client = LakeClient.from_env()
            root = client.local_path(RUNS_PREFIX)
        return Path(root) / run_id

    @classmethod
    def _recorded(cls, run_id: str, root: Path | str | None, client: Any) -> tuple[Path, sqlite3.Row]:
        """The runs root and the ``run`` row of run ``run_id``, read without writing anything (default root as in
        ``open``). Raises ``FileNotFoundError`` when the folder holds no run records, and ``ValueError`` when a place
        its records are written is inside a git checkout (before anything is opened)."""
        run_dir = cls.folder(run_id, root, client=client)
        _refuse_public(run_dir)
        root, db = run_dir.parent, run_dir / "run.db"
        if not db.is_file():
            raise FileNotFoundError(f"no run {run_id} under {root}")
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as c:
            c.row_factory = sqlite3.Row
            row = c.execute("SELECT config, status FROM run").fetchone()
        if row is None:
            raise FileNotFoundError(f"run {run_id} under {root} has no configuration")
        return Path(root), row

    @classmethod
    def resume(cls, run_id: str, root: Path | str | None = None, *, client: Any = None) -> RunState:
        """Reopen the run ``run_id`` under ``root`` (default as in ``open``) with the configuration it recorded.
        Raises ``FileNotFoundError`` when the folder holds no run records."""
        root, row = cls._recorded(run_id, root, client)
        return cls.open(RunConfig.from_dict(json.loads(row["config"])), root)

    @classmethod
    def recorded_status(cls, run_id: str, root: Path | str | None = None, *, client: Any = None) -> str:
        """The status run ``run_id`` under ``root`` recorded, read without reopening it (``resume`` marks a run that
        is not finished running again). Raises ``FileNotFoundError`` when the folder holds no run records."""
        return cls._recorded(run_id, root, client)[1]["status"]

    @classmethod
    def peek(cls, run_id: str, root: Path | str | None = None, *, client: Any = None) -> dict:
        """What the records of run ``run_id`` under ``root`` hold, read without reopening it (a stopped run stays
        stopped): ``status``, ``config`` (``RunConfig``), ``spent`` (trials charged), ``created_at``, ``updated_at``
        and ``last_call`` (the provider log's last entry, as ``provider_calls`` gives it, or None: a router's stop is
        the last entry it writes). Raises as ``recorded_status``."""
        root, _ = cls._recorded(run_id, root, client)
        db = Path(root) / run_id / "run.db"
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as c:
            c.row_factory = sqlite3.Row
            run = c.execute("SELECT config, status, created_at, updated_at FROM run").fetchone()
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            spent = c.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
            last = (c.execute("SELECT * FROM provider_calls ORDER BY seq DESC LIMIT 1").fetchone()
                    if "provider_calls" in tables else None)  # a format-1 folder read before it was opened again
        call = None if last is None else {
            "seq": last["seq"], "hypothesis_id": last["hypothesis_id"], "attempt": last["attempt"],
            "provider": last["provider"], "outcome": last["outcome"], "detail": json.loads(last["detail"]),
            "created_at": last["created_at"]}
        return {"status": run["status"], "config": RunConfig.from_dict(json.loads(run["config"])), "spent": spent,
                "created_at": run["created_at"], "updated_at": run["updated_at"], "last_call": call}

    # -- storage -----------------------------------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        refuse_inside_git(sqlite_write_paths(self.path), "the run record")
        c = sqlite3.connect(self.path, isolation_level=None)  # transactions are explicit (_tx)
        c.row_factory = sqlite3.Row
        return c

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as c:
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
            except BaseException:
                c.execute("ROLLBACK")
                raise
            c.execute("COMMIT")

    def _init(self, records: Mapping[str, str]) -> None:
        with closing(self._connect()) as c:
            c.executescript(_SCHEMA)
            if "finished_at" not in {r[1] for r in c.execute("PRAGMA table_info(run)")}:  # an older folder
                try:
                    c.execute("ALTER TABLE run ADD COLUMN finished_at TEXT")
                except sqlite3.OperationalError:  # added meanwhile by another open
                    if "finished_at" not in {r[1] for r in c.execute("PRAGMA table_info(run)")}:
                        raise
        now = _now()
        with self._tx() as c:
            row = c.execute("SELECT * FROM run").fetchone()
            if row is None:
                c.execute("INSERT INTO run (schema_version, run_id, fingerprint, config, status, resumes, created_at,"
                          " updated_at) VALUES (?,?,?,?,?,?,?,?)",
                          (SCHEMA_VERSION, self.config.run_id, self.config.fingerprint(),
                           _canon(self.config.to_dict()), "running", 0, now, now))
                for name, body in records.items():
                    self._put_record(c, self.config.run_id, name, body, now)
                return
            if row["schema_version"] != SCHEMA_VERSION:
                raise IncompatibleCheckpoint(f"run {self.config.run_id} at {self.path} has record format "
                                             f"{row['schema_version']}, this code reads {SCHEMA_VERSION}")
            if row["fingerprint"] != self.config.fingerprint():
                raise IncompatibleCheckpoint(self._describe_change(json.loads(row["config"])))
            self._verify_trials(c)
            for name, body in records.items():
                saved = c.execute("SELECT record FROM records WHERE name=?", (name,)).fetchone()
                if saved is not None and saved["record"] != body:
                    raise IncompatibleCheckpoint(f"run {self.config.run_id} was set up with another {name}; resume it "
                                                 f"with the {name} it recorded")
                if saved is None and row["status"] == "finished":
                    raise RunClosed(f"run {self.config.run_id} is finished")
                self._put_record(c, self.config.run_id, name, body, now)
            if row["status"] != "finished":
                c.execute("UPDATE run SET status='running', resumes=resumes+1, updated_at=?", (now,))

    def _describe_change(self, old: dict) -> str:
        new = json.loads(_canon(self.config.to_dict()))
        parts = []
        for k in new:
            if old.get(k) == new[k]:
                continue
            if k == "hypotheses":
                o = {h["hypothesis_id"]: h for h in old.get(k, [])}
                n = {h["hypothesis_id"]: h for h in new[k]}
                changed = sorted(i for i in o.keys() | n.keys() if o.get(i) != n.get(i))
                parts.append(f"hypotheses ({', '.join(changed) if changed else 'order'})")
            else:
                parts.append(k)
        return (f"run {self.config.run_id} at {self.path.parent} was recorded with a different "
                f"{', '.join(parts) or 'configuration'}; its trials cannot be reused. Resume it with the recorded "
                f"configuration, or start a new run_id.")

    def _verify_trials(self, c: sqlite3.Connection) -> None:
        snap = self.config.snapshot
        for r in c.execute("SELECT seq, trial_key, expression, settings, settings_key, snapshot_id, snapshot_key"
                           " FROM trials ORDER BY seq"):
            if r["snapshot_id"] != snap.snapshot_id or r["snapshot_key"] != self._snapshot_key:
                raise IncompatibleCheckpoint(f"run {self.config.run_id}: trial {r['seq']} was computed on snapshot "
                                             f"{r['snapshot_id']} ({r['snapshot_key'][:12]}), not on "
                                             f"{snap.snapshot_id} ({self._snapshot_key[:12]})")
            s = SimSettings.from_brain(json.loads(r["settings"]))
            if s.key() != r["settings_key"] or trial_key(r["expression"], s, snap) != r["trial_key"]:
                raise IncompatibleCheckpoint(f"run {self.config.run_id}: trial {r['seq']}'s settings or expression "
                                             f"no longer match its recorded identity")

    @staticmethod
    def _row(c: sqlite3.Connection, key: str) -> sqlite3.Row | None:
        return c.execute("SELECT * FROM trials WHERE trial_key=?", (key,)).fetchone()

    @staticmethod
    def _trial(r: sqlite3.Row) -> Trial:
        return Trial(seq=r["seq"], key=r["trial_key"], hypothesis_id=r["hypothesis_id"], expression=r["expression"],
                     settings=SimSettings.from_brain(json.loads(r["settings"])), settings_key=r["settings_key"],
                     snapshot_id=r["snapshot_id"], snapshot_key=r["snapshot_key"], status=r["status"],
                     result=json.loads(r["result"]) if r["result"] is not None else None, error=r["error"],
                     claimed_at=r["claimed_at"], finished_at=r["finished_at"])

    def _check_settings(self, settings: SimSettings) -> None:
        if not isinstance(settings, SimSettings):
            raise TypeError(f"settings must be SimSettings, got {type(settings).__name__}")
        base = self.config.settings
        fixed = [f.name for f in dc_fields(SimSettings)
                 if f.name not in VARIANT_SETTINGS and getattr(settings, f.name) != getattr(base, f.name)]
        if fixed:
            raise ValueError(f"trial settings differ from run {self.config.run_id}'s on {fixed}; within a run only "
                             f"{list(VARIANT_SETTINGS)} may vary")

    # -- trials ------------------------------------------------------------------------------------------------

    def claim(self, hypothesis_id: str, expression: str, settings: SimSettings) -> Trial:
        """The trial for ``expression`` under ``settings``, charged to ``hypothesis_id`` if it is new.

        A trial already recorded (by any hypothesis, whatever its whitespace) is returned as it is, without a charge.
        A new one is recorded as ``running`` and charged once to the run budget and the hypothesis's cap; raises
        ``RunBudgetExhausted``, ``HypothesisCapReached`` or ``RunClosed`` when it cannot be."""
        hyp = self.config.hypothesis(hypothesis_id)
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("expression is empty")
        self._check_settings(settings)
        key = trial_key(expression, settings, self.config.snapshot)
        with self._tx() as c:
            row = self._row(c, key)
            if row is None:
                if c.execute("SELECT status FROM run").fetchone()["status"] == "finished":
                    raise RunClosed(f"run {self.config.run_id} is finished")
                spent = c.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
                if spent >= self.config.budget:
                    raise RunBudgetExhausted(f"run {self.config.run_id} has charged its budget of "
                                             f"{self.config.budget} trials")
                used = c.execute("SELECT COUNT(*) FROM trials WHERE hypothesis_id=?", (hypothesis_id,)).fetchone()[0]
                if used >= hyp.trial_cap:
                    raise HypothesisCapReached(f"hypothesis {hypothesis_id} has charged its cap of "
                                               f"{hyp.trial_cap} trials")
                c.execute("INSERT INTO trials (trial_key, hypothesis_id, expression, settings, settings_key, "
                          "snapshot_id, snapshot_key, status, claimed_at) VALUES (?,?,?,?,?,?,?,?,?)",
                          (key, hypothesis_id, expression, _canon(settings.to_brain()), settings.key(),
                           self.config.snapshot.snapshot_id, self._snapshot_key, "running", _now()))
                c.execute("UPDATE run SET updated_at=?", (_now(),))
                row = self._row(c, key)
        return self._trial(row)

    def _finish(self, key: str, status: str, result: str | None, error: str | None) -> Trial:
        with self._tx() as c:
            row = self._row(c, key)
            if row is None:
                raise KeyError(f"run {self.config.run_id} has no trial {key}")
            if row["status"] != "running":
                raise RunStateError(f"trial {row['seq']} of run {self.config.run_id} is already {row['status']}")
            now = _now()
            c.execute("UPDATE trials SET status=?, result=?, error=?, finished_at=? WHERE trial_key=?",
                      (status, result, error, now, key))
            c.execute("UPDATE run SET updated_at=?", (now,))
            row = self._row(c, key)
        return self._trial(row)

    def complete(self, key: str, result: Mapping[str, Any]) -> Trial:
        """Record a running trial's result (a JSON-serializable mapping; dataclasses such as ``Metrics`` are
        stored as dicts) and mark it ``done``."""
        return self._finish(key, "done", _canon(dict(result)), None)

    def fail(self, key: str, error: str) -> Trial:
        """Mark a running trial ``failed`` with ``error``; it is not evaluated again."""
        return self._finish(key, "failed", None, str(error))

    def run_trial(self, hypothesis_id: str, expression: str, settings: SimSettings,
                  evaluate: Callable[[], Mapping[str, Any]]) -> Trial:
        """Claim the trial; return it as recorded when it is already done or failed, else call ``evaluate`` once
        and record its result.

        An exception from ``evaluate`` propagates and leaves the trial ``running`` (charged): a resumed run
        evaluates it again without charging it again. Record an expected failure with ``fail`` or in the result."""
        t = self.claim(hypothesis_id, expression, settings)
        if t.completed:
            return t
        return self.complete(t.key, evaluate())

    def get(self, key: str) -> Trial | None:
        with closing(self._connect()) as c:
            row = self._row(c, key)
        return None if row is None else self._trial(row)

    def trials(self, hypothesis_id: str | None = None) -> list[Trial]:
        with closing(self._connect()) as c:
            if hypothesis_id is None:
                rows = c.execute("SELECT * FROM trials ORDER BY seq").fetchall()
            else:
                rows = c.execute("SELECT * FROM trials WHERE hypothesis_id=? ORDER BY seq",
                                 (hypothesis_id,)).fetchall()
        return [self._trial(r) for r in rows]

    # -- generations -----------------------------------------------------------------------------------------------

    def save_generation(self, hypothesis_id: str, attempt: int, provider: str, record: Mapping[str, Any], *,
                        call: ProviderCall | None = None) -> bool:
        """Save the generation ``attempt`` (0: the base, then revisions) of ``hypothesis_id``: the provider's name and
        the generator's JSON-serializable ``record``. Written once: the same record again is a no-op, a different one
        raises ``RunStateError``; a finished run raises ``RunClosed``. ``call``, the provider log entry of the call
        that produced it (same hypothesis, attempt and provider), is appended in the same transaction: both are
        written or neither. When the same record was already saved (an overlapping call gave the same answer), the
        entry is appended with outcome ``duplicate`` instead, so a generation has one entry of the call that saved
        it. Returns whether this call saved the record."""
        self.config.hypothesis(hypothesis_id)
        _check_attempt(attempt)
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("provider is empty")
        if call is not None:
            self._check_call(call)
            if (call.hypothesis_id, call.attempt, call.provider) != (hypothesis_id, attempt, provider):
                raise ValueError(f"the log entry is for {call.provider}'s generation {call.attempt} of "
                                 f"{call.hypothesis_id}, not {provider}'s generation {attempt} of {hypothesis_id}")
        body = _canon(dict(record))
        with self._tx() as c:
            row = c.execute("SELECT provider, record FROM generations WHERE hypothesis_id=? AND attempt=?",
                            (hypothesis_id, attempt)).fetchone()
            if row is not None:
                if (row["provider"], row["record"]) != (provider, body):
                    raise RunStateError(f"run {self.config.run_id} already saved generation {attempt} of "
                                        f"hypothesis {hypothesis_id} (from {row['provider']}) with another record")
            elif c.execute("SELECT status FROM run").fetchone()["status"] == "finished":
                raise RunClosed(f"run {self.config.run_id} is finished")
            now = _now()
            if row is None:
                c.execute("INSERT INTO generations (hypothesis_id, attempt, provider, record, created_at) VALUES "
                          "(?,?,?,?,?)", (hypothesis_id, attempt, provider, body, now))
            if call is not None:
                self._insert_call(c, call if row is None else replace(call, outcome=DUPLICATE), now)
            if row is None or call is not None:  # the same record again, alone, changes nothing
                c.execute("UPDATE run SET updated_at=?", (now,))
        return row is None

    def generation(self, hypothesis_id: str, attempt: int = 0) -> dict | None:
        """The saved record of generation ``attempt`` of ``hypothesis_id``, or None."""
        with closing(self._connect()) as c:
            row = c.execute("SELECT record FROM generations WHERE hypothesis_id=? AND attempt=?",
                            (hypothesis_id, attempt)).fetchone()
        return None if row is None else json.loads(row["record"])

    def generations(self, hypothesis_id: str | None = None) -> list[dict]:
        """Saved generations by hypothesis (config order) then attempt: ``hypothesis_id``, ``attempt``,
        ``provider``, ``created_at`` and ``record``."""
        with closing(self._connect()) as c:
            rows = c.execute("SELECT * FROM generations").fetchall()
        order = {h.hypothesis_id: i for i, h in enumerate(self.config.hypotheses)}
        out = [{"hypothesis_id": r["hypothesis_id"], "attempt": r["attempt"], "provider": r["provider"],
                "created_at": r["created_at"], "record": json.loads(r["record"])}
               for r in rows if hypothesis_id is None or r["hypothesis_id"] == hypothesis_id]
        return sorted(out, key=lambda g: (order.get(g["hypothesis_id"], len(order)), g["hypothesis_id"],
                                          g["attempt"]))

    # -- provider log ------------------------------------------------------------------------------------------------

    def _check_call(self, call: ProviderCall) -> None:
        """Refuse a bad log entry before any transaction starts."""
        self.config.hypothesis(call.hypothesis_id)
        _check_attempt(call.attempt)
        for kind, value in (("provider", call.provider), ("outcome", call.outcome)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{kind} is empty")
        _canon(dict(call.detail or {}))  # raises when the detail is not JSON-serializable

    @staticmethod
    def _insert_call(c: sqlite3.Connection, call: ProviderCall, now: str) -> int:
        return c.execute("INSERT INTO provider_calls (hypothesis_id, attempt, provider, outcome, detail, created_at)"
                         " VALUES (?,?,?,?,?,?)", (call.hypothesis_id, call.attempt, call.provider, call.outcome,
                                                   _canon(dict(call.detail or {})), now)).lastrowid

    def record_provider_call(self, hypothesis_id: str, attempt: int, provider: str, outcome: str,
                             detail: Mapping[str, Any] | None = None) -> int:
        """Append a call to a generation provider for generation ``attempt`` of ``hypothesis_id`` to the run's
        provider log: the provider's name, the ``outcome`` (a short word such as ``accepted`` or ``limit``) and a
        JSON-serializable ``detail``. Returns its ``seq``. Kept on a finished run too: a call that was made is
        logged."""
        call = ProviderCall(hypothesis_id, attempt, provider, outcome, detail)
        self._check_call(call)
        with self._tx() as c:
            now = _now()
            seq = self._insert_call(c, call, now)
            c.execute("UPDATE run SET updated_at=?", (now,))
        return seq

    def provider_calls(self, provider: str | None = None) -> list[dict]:
        """The provider log in order: ``seq``, ``hypothesis_id``, ``attempt``, ``provider``, ``outcome``, ``detail``,
        ``created_at``; only ``provider``'s entries when given."""
        with closing(self._connect()) as c:
            if provider is None:
                rows = c.execute("SELECT * FROM provider_calls ORDER BY seq").fetchall()
            else:
                rows = c.execute("SELECT * FROM provider_calls WHERE provider=? ORDER BY seq", (provider,)).fetchall()
        return [{"seq": r["seq"], "hypothesis_id": r["hypothesis_id"], "attempt": r["attempt"],
                 "provider": r["provider"], "outcome": r["outcome"], "detail": json.loads(r["detail"]),
                 "created_at": r["created_at"]} for r in rows]

    # -- records ---------------------------------------------------------------------------------------------------

    @staticmethod
    def _put_record(c: sqlite3.Connection, run_id: str, name: str, body: str, now: str) -> bool:
        row = c.execute("SELECT record FROM records WHERE name=?", (name,)).fetchone()
        if row is not None:
            if row["record"] != body:
                raise RunStateError(f"run {run_id} already saved record {name!r} with other contents")
            return False
        c.execute("INSERT INTO records (name, record, created_at) VALUES (?,?,?)", (name, body, now))
        return True

    def save_record(self, name: str, record: Mapping[str, Any]) -> bool:
        """Save the JSON-serializable ``record`` as ``name`` (1-128 letters, digits, '.', '_' or '-'). Written once:
        the same record again is a no-op, a different one raises ``RunStateError``; a finished run raises
        ``RunClosed`` for a new one. Returns whether this call saved it."""
        return self.save_records({name: record})

    def save_records(self, records: Mapping[str, Mapping[str, Any]]) -> bool:
        """``save_record`` for each of ``records`` (name -> record) in one transaction: all of them or none. Returns
        whether this call saved any."""
        bodies = {}
        for name, record in records.items():
            _check_id("record name", name)
            bodies[name] = _canon(dict(record))
        with self._tx() as c:
            finished = c.execute("SELECT status FROM run").fetchone()["status"] == "finished"
            now, saved = _now(), False
            for name, body in bodies.items():
                exists = c.execute("SELECT 1 FROM records WHERE name=?", (name,)).fetchone() is not None
                if not exists and finished:
                    raise RunClosed(f"run {self.config.run_id} is finished")
                saved = self._put_record(c, self.config.run_id, name, body, now) or saved
            if saved:
                c.execute("UPDATE run SET updated_at=?", (now,))
        return saved

    def record(self, name: str) -> dict | None:
        """The saved record ``name``, or None."""
        with closing(self._connect()) as c:
            row = c.execute("SELECT record FROM records WHERE name=?", (name,)).fetchone()
        return None if row is None else json.loads(row["record"])

    # -- shortlist and held-out outcomes (alphalab.search.holdout) ------------------------------------------------

    def save_shortlist(self, record: Mapping[str, Any]) -> dict:
        """Save the run's frozen shortlist, a JSON-serializable ``record``, and return it as stored. Only a finished
        run has one (else ``RunStateError``), since its trials can no longer change. Written once: the same record
        again is a no-op, a different one raises ``RunStateError``."""
        body = _canon(dict(record))
        with self._tx() as c:
            if c.execute("SELECT status FROM run").fetchone()["status"] != "finished":
                raise RunStateError(f"run {self.config.run_id} is not finished; its shortlist is frozen once it "
                                    f"takes no new trials")
            row = c.execute("SELECT record FROM shortlist").fetchone()
            if row is None:
                c.execute("INSERT INTO shortlist (id, record, created_at) VALUES (1,?,?)", (body, _now()))
            elif row["record"] != body:
                raise RunStateError(f"run {self.config.run_id} already froze another shortlist")
        return json.loads(body)

    def shortlist(self) -> dict | None:
        """The frozen shortlist's record, or None before ``save_shortlist``."""
        with closing(self._connect()) as c:
            row = c.execute("SELECT record FROM shortlist").fetchone()
        return None if row is None else json.loads(row["record"])

    def bind_holdout(self, record: Mapping[str, Any]) -> dict:
        """Bind the run to the holdout it is measured on, a JSON-serializable ``record``, and return it as stored.
        Needs the frozen shortlist (else ``RunStateError``). Written once: the same record again is a no-op, a
        different one raises ``RunStateError``."""
        body = _canon(dict(record))
        with self._tx() as c:
            if c.execute("SELECT 1 FROM shortlist").fetchone() is None:
                raise RunStateError(f"run {self.config.run_id} has no frozen shortlist; freeze it before it is "
                                    f"measured on a holdout")
            row = c.execute("SELECT record FROM holdout_binding").fetchone()
            if row is None:
                c.execute("INSERT INTO holdout_binding (id, record, created_at) VALUES (1,?,?)", (body, _now()))
            elif row["record"] != body:
                raise RunStateError(f"run {self.config.run_id} is already bound to another holdout")
        return json.loads(body)

    def holdout_binding(self) -> dict | None:
        """The record of the holdout the run is bound to, or None before ``bind_holdout``."""
        with closing(self._connect()) as c:
            row = c.execute("SELECT record FROM holdout_binding").fetchone()
        return None if row is None else json.loads(row["record"])

    def save_holdout(self, key: str, record: Mapping[str, Any]) -> dict:
        """Save the held-out outcome of the run's trial ``key``, a JSON-serializable ``record``, and return it as
        stored. Needs the frozen shortlist and the holdout binding (else ``RunStateError``) and a trial of the run
        (else ``KeyError``). Written once: the same record again is a no-op, a different one raises
        ``RunStateError``."""
        body = _canon(dict(record))
        with self._tx() as c:
            if c.execute("SELECT 1 FROM shortlist").fetchone() is None:
                raise RunStateError(f"run {self.config.run_id} has no frozen shortlist; freeze it before any "
                                    f"held-out outcome is recorded")
            if c.execute("SELECT 1 FROM holdout_binding").fetchone() is None:
                raise RunStateError(f"run {self.config.run_id} is not bound to a holdout; bind it before any "
                                    f"held-out outcome is recorded")
            if self._row(c, key) is None:
                raise KeyError(f"run {self.config.run_id} has no trial {key}")
            row = c.execute("SELECT record FROM holdout WHERE trial_key=?", (key,)).fetchone()
            if row is None:
                c.execute("INSERT INTO holdout (trial_key, record, created_at) VALUES (?,?,?)", (key, body, _now()))
            elif row["record"] != body:
                raise RunStateError(f"run {self.config.run_id} already recorded another held-out outcome for "
                                    f"trial {key[:12]}")
        return json.loads(body)

    def holdout(self) -> dict[str, dict]:
        """Trial key -> its recorded held-out outcome, in the order they were recorded."""
        with closing(self._connect()) as c:
            rows = c.execute("SELECT trial_key, record FROM holdout ORDER BY rowid").fetchall()
        return {r["trial_key"]: json.loads(r["record"]) for r in rows}

    # -- run -----------------------------------------------------------------------------------------------------

    def _run_row(self) -> sqlite3.Row:
        with closing(self._connect()) as c:
            return c.execute("SELECT * FROM run").fetchone()

    @property
    def status(self) -> str:
        return self._run_row()["status"]

    @property
    def resumes(self) -> int:
        return self._run_row()["resumes"]

    @property
    def created_at(self) -> str:
        """When the run was created (ISO-8601 UTC)."""
        return self._run_row()["created_at"]

    @property
    def updated_at(self) -> str:
        """When its records last changed (ISO-8601 UTC); a finished run still logs provider calls, so this is not
        when it finished (``finished_at``)."""
        return self._run_row()["updated_at"]

    @property
    def finished_at(self) -> str | None:
        """When the run was closed (ISO-8601 UTC): its first ``finish``, kept when the close is repeated. None before
        it is finished, and for a run closed before this time was recorded."""
        return self._run_row()["finished_at"]

    @property
    def spent(self) -> int:
        """Trials charged to the run budget (each distinct trial once, whatever its status)."""
        with closing(self._connect()) as c:
            return c.execute("SELECT COUNT(*) FROM trials").fetchone()[0]

    @property
    def remaining(self) -> int:
        return self.config.budget - self.spent

    def stop(self, call: ProviderCall | None = None) -> None:
        """Record that the run stopped before finishing (it resumes on the next ``open``); with ``call``, append that
        provider log entry (the reason) in the same transaction."""
        if call is not None:
            self._check_call(call)
        with self._tx() as c:
            now = _now()
            if call is not None:
                self._insert_call(c, call, now)
            c.execute("UPDATE run SET status='stopped', updated_at=? WHERE status != 'finished'", (now,))

    def finish(self, records: Mapping[str, Mapping[str, Any]] | None = None,
               shortlist: Mapping[str, Any] | None = None) -> None:
        """Close the run: it takes no new trials. Every claimed trial must be done or failed. ``records`` (name ->
        record, as ``save_record`` takes them) and ``shortlist`` (the frozen shortlist, as ``save_shortlist`` takes
        it) are written in the same transaction: all of them and the close, or nothing."""
        bodies = {}
        for name, record in (records or {}).items():
            _check_id("record name", name)
            bodies[name] = _canon(dict(record))
        frozen = None if shortlist is None else _canon(dict(shortlist))
        with self._tx() as c:
            running = [r[0] for r in c.execute("SELECT seq FROM trials WHERE status='running' ORDER BY seq")]
            if running:
                raise RunStateError(f"run {self.config.run_id} still has running trials {running}")
            now = _now()
            for name, body in bodies.items():
                self._put_record(c, self.config.run_id, name, body, now)
            if frozen is not None:
                row = c.execute("SELECT record FROM shortlist").fetchone()
                if row is None:
                    c.execute("INSERT INTO shortlist (id, record, created_at) VALUES (1,?,?)", (frozen, now))
                elif row["record"] != frozen:
                    raise RunStateError(f"run {self.config.run_id} already froze another shortlist")
            # the first close is when it finished: a repeated close (a retry) keeps that time, and a run closed
            # before the time was recorded keeps none rather than get this one
            c.execute("UPDATE run SET finished_at=CASE WHEN status='finished' THEN finished_at ELSE ? END, "
                      "status='finished', updated_at=?", (now, now))

    def summary(self) -> dict:
        """Counts for a progress line or report: status, budget use, trials by status, charges per hypothesis,
        provider log entries by provider and outcome."""
        run = self._run_row()
        trials = self.trials()
        by_status: dict[str, int] = {}
        charged: dict[str, int] = {h.hypothesis_id: 0 for h in self.config.hypotheses}
        for t in trials:
            by_status[t.status] = by_status.get(t.status, 0) + 1
            charged[t.hypothesis_id] += 1
        providers: dict[str, dict[str, int]] = {}
        for call in self.provider_calls():
            outcomes = providers.setdefault(call["provider"], {})
            outcomes[call["outcome"]] = outcomes.get(call["outcome"], 0) + 1
        return {"run_id": self.config.run_id, "status": run["status"], "resumes": run["resumes"],
                "snapshot_id": self.config.snapshot.snapshot_id, "budget": self.config.budget,
                "spent": len(trials), "remaining": self.config.budget - len(trials), "trials": by_status,
                "hypotheses": {h.hypothesis_id: {"charged": charged[h.hypothesis_id], "cap": h.trial_cap}
                               for h in self.config.hypotheses},
                "providers": providers}

    def backup(self, client: Any) -> str:
        """Upload a consistent copy of ``run.db`` to ``alphalab/search/runs/<run_id>/run.db`` in the private bucket
        and return that key."""
        key = f"{RUNS_PREFIX}/{self.config.run_id}/run.db"
        with tempfile.TemporaryDirectory(dir=private_temp_base("the run backup")) as td:
            snap = Path(td) / "run.db"
            with closing(self._connect()) as src, closing(sqlite3.connect(snap)) as dst:
                src.backup(dst)
            client.put_file(snap, key)
        return key
