"""Factor pool registry: every admitted alpha with its exact BRAIN expression and settings, rationale, local IS/OS
metrics, check results and daily PnL. PRIVATE: lives under the lake mirror (``alphalab/pool/``), backed up to the
private S3 bucket, never in git.

Layout under ``root`` (default ``LakeClient.from_env().local_path("alphalab/pool")``):

- ``pool.db``: SQLite, table ``alphas`` (``pool_seq`` INTEGER PRIMARY KEY AUTOINCREMENT; pool_id = ``P%06d`` of it).
  Columns: ``dedup_key`` UNIQUE (sha1 of whitespace-stripped expression + ``SimSettings.key(dates=False)``: the
  same alpha simulated over other dates is the same entry), ``expression``,
  ``settings`` / ``fields`` / ``is_metrics`` / ``os_metrics`` / ``checks`` / ``feedback`` as JSON text, ``rationale``,
  ``card_id``, ``status``, ``trial_count`` INTEGER, ``max_corr`` REAL, ``max_corr_id`` TEXT (both NULL until
  admission, Task 16, fills them), ``created_at`` ISO-8601 UTC text.
  Table ``pool_meta``, one row: ``pool_uid`` (the pool's identity, ``Pool.uid``: random, written once by the first
  open for writing, kept by backups) and ``created_at``. A pool id names an entry only within its pool; a caller
  that keeps pool ids (a search run's held-out outcomes) keeps the uid with them.
- ``pnl/<pool_id>_IS.parquet`` and ``pnl/<pool_id>_OS.parquet``: the daily PnL frames, as given.

``Pool(root)`` creates the layout and opens it for writing; ``Pool(root, readonly=True)`` opens an existing pool
(``FileNotFoundError`` without ``pool.db``) and never writes beside it: it reads a private copy of ``pool.db`` taken
when it opens, with SQLite's write-ahead log or rollback journal applied in the copy (SQLite's own read-only mode
would still create the log's side files in a pool kept in WAL mode). The copy goes to the temporary folder, refused
(``ValueError``, before anything is copied) when that is inside a git checkout or inside the pool. It does not see
later writes.
``Pool.write_paths(root)`` lists where a pool at ``root`` writes, so a caller can check those places before anything
is created.

``feedback`` holds the latest BRAIN feedback dict (a later ``record_feedback`` overwrites it).
``add_candidate`` returns an existing entry unchanged (same expression and settings, other dates or evidence);
``holds`` tells a caller whether an entry holds exactly the evidence it gave, so a retry can tell its own entry from
one written from other evidence.
Statuses: candidate -> pooled | rejected; pooled -> handed_off; handed_off -> brain_checked;
brain_checked -> submitted | rejected; any non-rejected status -> rejected. ``rejected`` is terminal.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import polars as pl

from alphalab.brain.checks import CheckLine, CheckReport
from alphalab.sim.metrics import Metrics
from alphalab.sim.settings import SimSettings
from alphalab.utils.private import private_temp_base, refuse_inside_git, sqlite_write_paths

_TRANSITIONS = {
    "candidate": {"pooled", "rejected"},
    "pooled": {"handed_off", "rejected"},
    "handed_off": {"brain_checked", "rejected"},
    "brain_checked": {"submitted", "rejected"},
    "submitted": {"rejected"},
    "rejected": set(),
}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS alphas (
    pool_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    dedup_key TEXT NOT NULL UNIQUE,
    expression TEXT NOT NULL,
    settings TEXT NOT NULL,
    rationale TEXT NOT NULL,
    fields TEXT NOT NULL,
    card_id TEXT,
    status TEXT NOT NULL,
    trial_count INTEGER NOT NULL,
    is_metrics TEXT NOT NULL,
    os_metrics TEXT NOT NULL,
    checks TEXT NOT NULL,
    max_corr REAL,
    max_corr_id TEXT,
    feedback TEXT,
    created_at TEXT NOT NULL
)"""
_META = """
CREATE TABLE IF NOT EXISTS pool_meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    pool_uid TEXT NOT NULL,
    created_at TEXT NOT NULL
)"""


class PoolStateError(Exception):
    """Illegal status transition."""


class PoolBusy(Exception):
    """The pool kept changing while a read-only copy was taken (another process writing it); try again."""


_SIDE = ("-journal", "-wal")  # what a reader needs beside the database: an interrupted write's journal, the WAL log


def _stamp(db: Path) -> tuple:
    """Size and modification time of ``db`` and each side file in ``_SIDE`` (None for one that is missing)."""
    out = []
    for p in (db, *(db.with_name(db.name + s) for s in _SIDE)):
        try:
            st = p.stat()
        except FileNotFoundError:
            out.append(None)
        else:
            out.append((st.st_size, st.st_mtime_ns))
    return tuple(out)


def _staging_base(pool_root: Path) -> Path:
    """Where a read-only pool's private copy goes: the temporary folder (``tempfile.gettempdir``), checked before
    anything is copied. ``ValueError`` when it is inside a git checkout (the copy is private) or inside the pool (the
    copy is not the pool's to keep), links followed. Writes nothing."""
    base = private_temp_base("the read-only copy of the factor pool")
    if base.resolve().is_relative_to(pool_root.resolve()):
        raise ValueError(f"the read-only copy of the factor pool would go inside the pool: the temporary folder {base} "
                         f"is inside {pool_root}. Set the temporary folder (TMPDIR or TEMP) to a folder outside it.")
    return base


def _snapshot(db: Path, folder: Path, attempts: int = 3) -> Path:
    """A copy of ``db`` in ``folder`` as a reader of ``db`` sees it: its journal and write-ahead log are copied with it
    and applied in the copy (committed log data in, an interrupted write rolled back), and the copy is left in
    rollback mode, so reading it creates nothing. Opens nothing beside ``db``. ``PoolBusy`` when ``db`` or a side file
    changes during each of ``attempts`` copies."""
    dst = folder / db.name
    for _ in range(attempts):
        before = _stamp(db)
        try:
            for suffix, st in zip(("", *_SIDE), before):
                to = dst.with_name(dst.name + suffix)
                to.unlink(missing_ok=True)
                if st is not None:
                    shutil.copyfile(db.with_name(db.name + suffix), to)
        except FileNotFoundError:  # a side file went away meanwhile
            continue
        if _stamp(db) == before:
            with closing(sqlite3.connect(dst)) as c:
                c.execute("PRAGMA journal_mode=DELETE")  # applies the log or journal, here only
            return dst
    raise PoolBusy(f"the factor pool at {db.parent} kept changing while it was read; try again")


@dataclass(frozen=True)
class PoolEntry:
    pool_id: str
    expression: str
    settings: SimSettings
    rationale: str
    fields: list[str]
    card_id: str | None
    status: str
    trial_count: int
    is_metrics: Metrics
    os_metrics: Metrics
    checks: CheckReport
    max_corr: float | None
    max_corr_id: str | None
    feedback: dict | None
    created_at: str


def _pid(seq: int) -> str:
    return f"P{seq:06d}"


def _seq(pool_id: str) -> int:
    if not re.fullmatch(r"P\d{6,}", pool_id):
        raise KeyError(pool_id)
    return int(pool_id[1:])


def dedup_key(expr: str, settings: SimSettings) -> str:
    """The pool's key of an alpha: its expression without whitespace and its settings without dates."""
    return hashlib.sha1((re.sub(r"\s+", "", expr) + settings.key(dates=False)).encode()).hexdigest()


def _checks_from_json(s: str) -> CheckReport:
    d = json.loads(s)
    return CheckReport(lines=[CheckLine(**ln) for ln in d["lines"]], passed=d["passed"], status=d["status"])


def _same(a: Any, b: Any) -> bool:
    """Equal as stored: the same JSON, so NaN equals NaN."""
    return json.dumps(asdict(a), sort_keys=True) == json.dumps(asdict(b), sort_keys=True)


class Pool:
    def __init__(self, root: Path | str | None = None, *, client: Any = None, readonly: bool = False):
        if root is None:
            if client is None:
                from alphalab.lake.client import LakeClient
                client = LakeClient.from_env()
            root = client.local_path("alphalab/pool")
        self.root = Path(root)
        self.db_path = self.root / "pool.db"
        self.readonly = readonly
        if readonly:
            if not self.db_path.is_file():
                raise FileNotFoundError(f"no factor pool at {self.root}")
            self._copy = tempfile.TemporaryDirectory(dir=_staging_base(self.root), prefix="alphalab-pool-",
                                                     ignore_cleanup_errors=True)  # removed with the Pool
            self._read_path = _snapshot(self.db_path, Path(self._copy.name))
            return
        refuse_inside_git(self.write_paths(self.root), "the pool")
        (self.root / "pnl").mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c, c:
            c.execute(_SCHEMA)
            c.execute(_META)
            c.execute("INSERT OR IGNORE INTO pool_meta (id, pool_uid, created_at) VALUES (1,?,?)",
                      (uuid.uuid4().hex, datetime.now(timezone.utc).isoformat()))

    @staticmethod
    def write_paths(root: Path | str) -> list[Path]:
        """Where a pool at ``root`` writes: the folder, ``pool.db`` with SQLite's side files, the ``pnl`` folder and
        every entry already in it (a link among them would send a write elsewhere). Reads only."""
        root = Path(root)
        pnl = root / "pnl"
        out = [*sqlite_write_paths(root / "pool.db"), pnl]
        return out + (sorted(pnl.iterdir()) if pnl.is_dir() else [])

    @staticmethod
    def copy_folder(root: Path | str) -> Path:
        """Where a read-only pool at ``root`` puts its private copy (the temporary folder), checked as the pool does
        before copying: ``ValueError`` when it is inside a git checkout or inside the pool. Writes nothing."""
        return _staging_base(Path(root))

    @property
    def uid(self) -> str | None:
        """The pool's identity (``pool_meta``); None only for a pool opened read-only that was not opened for writing
        since identities were recorded."""
        with closing(self._conn()) as c:
            try:
                row = c.execute("SELECT pool_uid FROM pool_meta").fetchone()
            except sqlite3.OperationalError:  # no pool_meta table yet
                return None
        return None if row is None else row[0]

    def _conn(self) -> sqlite3.Connection:
        if self.readonly:  # the copy taken when the pool was opened (``_snapshot``)
            return sqlite3.connect(f"{self._read_path.as_uri()}?mode=ro", uri=True)
        refuse_inside_git(sqlite_write_paths(self.db_path), "the pool")
        return sqlite3.connect(self.db_path)

    def _pnl_path(self, pool_id: str, window: str) -> Path:
        if window not in ("IS", "OS"):
            raise ValueError(f"window must be IS or OS, got {window!r}")
        return self.root / "pnl" / f"{pool_id}_{window}.parquet"

    def add_candidate(
        self, expr: str, settings: SimSettings, rationale: str, fields: list[str], card_id: str | None,
        is_pnl: pl.DataFrame, os_pnl: pl.DataFrame, is_m: Metrics, os_m: Metrics, checks: CheckReport,
        trial_count: int,
    ) -> str:
        refuse_inside_git(self.write_paths(self.root), "the pool")
        key = dedup_key(expr, settings)
        with closing(self._conn()) as c:
            row = c.execute("SELECT pool_seq FROM alphas WHERE dedup_key=?", (key,)).fetchone()
            if row:
                return _pid(row[0])
            with c:
                cur = c.execute(
                    "INSERT INTO alphas (dedup_key, expression, settings, rationale, fields, card_id, status,"
                    " trial_count, is_metrics, os_metrics, checks, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (key, expr, json.dumps(settings.to_brain()), rationale, json.dumps(fields), card_id,
                     "candidate", int(trial_count), json.dumps(asdict(is_m)), json.dumps(asdict(os_m)),
                     json.dumps(asdict(checks)), datetime.now(timezone.utc).isoformat()))
                pid = _pid(cur.lastrowid)
                is_pnl.write_parquet(self._pnl_path(pid, "IS"))
                os_pnl.write_parquet(self._pnl_path(pid, "OS"))
        return pid

    def holds(
        self, pool_id: str, expr: str, settings: SimSettings, rationale: str, fields: list[str], card_id: str | None,
        is_pnl: pl.DataFrame, os_pnl: pl.DataFrame, is_m: Metrics, os_m: Metrics, checks: CheckReport,
        trial_count: int,
    ) -> bool:
        """Whether entry ``pool_id`` holds exactly this evidence, the arguments of ``add_candidate``: the expression
        as given, the settings with their dates, rationale, fields, card id, trial count, metrics and checks (NaN
        equal to NaN) and both daily PnL frames."""
        e = self.get(pool_id)
        same = (e.expression == expr and e.settings == settings and e.rationale == rationale
                and e.fields == list(fields) and e.card_id == card_id and e.trial_count == int(trial_count)
                and _same(e.is_metrics, is_m) and _same(e.os_metrics, os_m) and _same(e.checks, checks))
        return (same and self.pnl(pool_id, "IS").equals(is_pnl, null_equal=True)
                and self.pnl(pool_id, "OS").equals(os_pnl, null_equal=True))

    @staticmethod
    def _entry(row: sqlite3.Row) -> PoolEntry:
        return PoolEntry(
            pool_id=_pid(row["pool_seq"]), expression=row["expression"],
            settings=SimSettings.from_brain(json.loads(row["settings"])), rationale=row["rationale"],
            fields=json.loads(row["fields"]), card_id=row["card_id"], status=row["status"],
            trial_count=row["trial_count"], is_metrics=Metrics(**json.loads(row["is_metrics"])),
            os_metrics=Metrics(**json.loads(row["os_metrics"])), checks=_checks_from_json(row["checks"]),
            max_corr=row["max_corr"], max_corr_id=row["max_corr_id"],
            feedback=json.loads(row["feedback"]) if row["feedback"] else None, created_at=row["created_at"])

    def _select(self, where: str = "", args: tuple = ()) -> list[PoolEntry]:
        with closing(self._conn()) as c:
            c.row_factory = sqlite3.Row
            return [self._entry(r) for r in c.execute(f"SELECT * FROM alphas {where} ORDER BY pool_seq", args)]

    def get(self, pool_id: str) -> PoolEntry:
        rows = self._select("WHERE pool_seq=?", (_seq(pool_id),))
        if not rows:
            raise KeyError(pool_id)
        return rows[0]

    def set_status(self, pool_id: str, status: str) -> None:
        cur = self.get(pool_id).status
        if status not in _TRANSITIONS[cur]:
            raise PoolStateError(f"{pool_id}: illegal transition {cur} -> {status}")
        with closing(self._conn()) as c, c:
            c.execute("UPDATE alphas SET status=? WHERE pool_seq=?", (status, _seq(pool_id)))

    def set_correlation(self, pool_id: str, max_corr: float | None, max_corr_id: str | None) -> None:
        self.get(pool_id)
        with closing(self._conn()) as c, c:
            c.execute("UPDATE alphas SET max_corr=?, max_corr_id=? WHERE pool_seq=?",
                      (max_corr, max_corr_id, _seq(pool_id)))

    def pnl(self, pool_id: str, window: Literal["IS", "OS"]) -> pl.DataFrame:
        return pl.read_parquet(self._pnl_path(pool_id, window))

    def members(self, statuses: set[str]) -> list[PoolEntry]:
        if not statuses:
            return []
        ph = ",".join("?" * len(statuses))
        return self._select(f"WHERE status IN ({ph})", tuple(sorted(statuses)))

    def record_feedback(
        self, pool_id: str, brain_alpha_id: str | None, sharpe: float | None, fitness: float | None,
        turnover: float | None, checks: dict | None, prod_corr_passed: bool | None,
        source: Literal["api", "manual"],
    ) -> None:
        self.get(pool_id)
        fb = {"brain_alpha_id": brain_alpha_id, "sharpe": sharpe, "fitness": fitness, "turnover": turnover,
              "checks": checks, "prod_corr_passed": prod_corr_passed, "source": source,
              "recorded_at": datetime.now(timezone.utc).isoformat()}
        with closing(self._conn()) as c, c:
            c.execute("UPDATE alphas SET feedback=? WHERE pool_seq=?", (json.dumps(fb), _seq(pool_id)))

    def backup(self, client: Any) -> None:
        """Upload a consistent snapshot of ``pool.db`` plus ``pnl/*`` to ``alphalab/pool/`` (same relative keys)."""
        with tempfile.TemporaryDirectory(dir=private_temp_base("the factor pool backup")) as td:
            snap = Path(td) / "pool.db"
            with closing(self._conn()) as src, closing(sqlite3.connect(snap)) as dst:
                src.backup(dst)
            client.put_file(snap, "alphalab/pool/pool.db")
        for f in sorted((self.root / "pnl").glob("*.parquet")):
            client.put_file(f, f"alphalab/pool/pnl/{f.name}")
