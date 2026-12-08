"""Synthetic FeatureStore builders shared by the sim tests (layout as read by ``FeatureStore``)."""

from contextlib import ExitStack, contextmanager
from datetime import date
from pathlib import Path
from unittest.mock import patch

import hashlib
import json
import os

import polars as pl
from hypothesis import strategies as st

from alphalab.build.features_pv1 import write_wide
from alphalab.build.universe import UniverseRule, rule_meta
from alphalab.lake.client import KeyInfo, LakeClient


def write_calendar(root: Path, dates: list[date]) -> None:
    cal = Path(root) / "master" / "calendar.parquet"
    cal.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": dates, "source": "x"}).write_parquet(cal)


def put_field(root: Path, field: str, rows, dtype=pl.Float64) -> None:
    """Write ``field`` from (date, sec_id, value) rows, one year file per calendar year."""
    df = pl.DataFrame(
        {"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows], field: [r[2] for r in rows]},
        schema={"date": pl.Date, "sec_id": pl.Int64, field: dtype},
    )
    for y in sorted(df["date"].dt.year().unique().to_list()):
        write_wide(df.filter(pl.col("date").dt.year() == y), field, Path(root) / "features")


def put_matrix(root: Path, field: str, dates: list[date], mat, sec_ids=(1, 2, 3, 4), dtype=pl.Float64) -> None:
    """Write ``field`` from a dates × sec_ids matrix; ``None`` entries are absent rows (null)."""
    rows = [(d, s, v) for d, row in zip(dates, mat, strict=True) for s, v in zip(sec_ids, row, strict=True)
            if v is not None]
    put_field(root, field, rows, dtype)


def put_universe(root: Path, name: str, rows, rule: UniverseRule | None = UniverseRule()) -> None:
    """Write universe ``name`` membership from (date, sec_id) rows, with a meta JSON recording ``rule`` (none if
    ``rule`` is None), as ``write_universes`` does."""
    df = pl.DataFrame(
        {"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows]},
        schema={"date": pl.Date, "sec_id": pl.Int64},
    )
    for y in sorted(df["date"].dt.year().unique().to_list()):
        p = Path(root) / "universe" / name.lower() / f"year={y}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.filter(pl.col("date").dt.year() == y).write_parquet(p)
        if rule is not None:
            p.with_name(f"year={y}.meta.json").write_text(json.dumps({"rule": rule_meta(rule)}))


class _Calls(list):
    """The prefixes ``LakeClient.mirror`` was called with, in order (it records them with ``add``)."""

    add = list.append


class _FakeS3:
    def __init__(self, remote):
        self.remote = remote
        self.failing: set[str] = set()  # keys whose GetObject fails, as on an S3 503

    def download_file(self, bucket, key, filename):
        """As boto3 does: into a temporary file, then renamed over ``filename`` (a hard link there is replaced, not
        written through). A key in ``failing`` raises ``ClientError`` (503 on GetObject), as boto3 does."""
        if key in self.failing:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "503", "Message": "Slow Down"}}, "GetObject")
        part = Path(f"{filename}.part")
        part.write_bytes(self.remote[key][0])
        os.replace(part, filename)


@contextmanager
def file_system(locked=(), default_encoding=None, shared=(), no_stat=(), no_stat_quiet=()):
    """The files ``locked`` behave as held open by another process, as on Windows, on any OS: reading, writing,
    deleting or replacing one raises ``PermissionError`` (WinError 32). The files ``shared`` behave as held open by a
    reader that lets others read (Windows' share-read mode): reading works; writing, deleting or replacing one
    raises. The files ``no_stat`` and ``no_stat_quiet`` cannot even be looked up, as when reading their metadata is
    denied: ``Path.stat`` raises ``PermissionError``; ``exists``, ``is_file`` and ``is_dir`` raise it too for
    ``no_stat`` (Python 3.12) and return False for ``no_stat_quiet`` (Python 3.14). With ``default_encoding``, text
    read without an explicit encoding is decoded with it, as in a locale that uses it (Windows-1252 decodes any
    byte)."""
    held = {os.path.normcase(os.path.abspath(p)) for p in locked}
    readable = {os.path.normcase(os.path.abspath(p)) for p in shared}
    quiet = {os.path.normcase(os.path.abspath(p)) for p in no_stat_quiet}
    unseen = {os.path.normcase(os.path.abspath(p)) for p in no_stat} | quiet

    def is_held(p, reading=False) -> bool:
        k = os.path.normcase(os.path.abspath(p))
        return k in held or (not reading and k in readable)

    def refuse(p):
        raise PermissionError(13, "the file is being used by another process", str(p))

    real = {name: getattr(Path, name) for name in ("read_text", "read_bytes", "write_text", "write_bytes", "unlink")}

    def guarded(name):
        def call(self, *args, **kwargs):
            if is_held(self, reading=name.startswith("read")):
                refuse(self)
            if name == "read_text" and default_encoding and not args and kwargs.get("encoding") is None:
                kwargs["encoding"] = default_encoding
            return real[name](self, *args, **kwargs)
        return call

    real_replace = os.replace

    def replace(src, dst, **kwargs):
        for p in (src, dst):
            if is_held(p):
                refuse(p)
        return real_replace(src, dst, **kwargs)

    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        if os.path.normcase(os.path.abspath(self)) in unseen:
            refuse(self)
        return real_stat(self, *args, **kwargs)

    def predicate(name):
        real_predicate = getattr(Path, name)

        def call(self, *args, **kwargs):
            k = os.path.normcase(os.path.abspath(self))
            if k in quiet:
                return False
            if k in unseen:
                refuse(self)
            return real_predicate(self, *args, **kwargs)
        return call

    with ExitStack() as stack:
        for name in real:
            stack.enter_context(patch.object(Path, name, guarded(name)))
        stack.enter_context(patch.object(os, "replace", replace))
        stack.enter_context(patch.object(Path, "stat", stat))
        for name in ("exists", "is_file", "is_dir"):  # as each Python version answers, not via Path.stat
            stack.enter_context(patch.object(Path, name, predicate(name)))
        yield


def local_mark(data: bytes) -> str:
    """The sidecar text ``LakeClient.mirror`` records before it replaces a local-only file holding ``data``
    (``alphalab.lake.sidecar``), spelled out so these tests also run against code that predates it."""
    return "download-pending sha1:" + hashlib.sha1(data).hexdigest()


class FakeLake(LakeClient):
    """The real ``LakeClient`` (``mirror``, ``evict``, ...) over an in-memory S3: ``remote`` S3 key -> (bytes, ETag),
    changed by assigning or deleting keys. ``mirrored`` lists the prefixes mirrored, ``listed`` those listed;
    downloading a key in ``failing`` raises an S3 error."""

    def __init__(self, mirror_root, remote):
        self.bucket, self.mirror_root, self.remote, self.listed = "fake", Path(mirror_root), remote, []
        self.mirrored = _Calls()
        self._s3 = _FakeS3(remote)
        self.failing = self._s3.failing

    def list_keys(self, prefix):
        self.listed.append(prefix)
        return [KeyInfo(k, len(b), e) for k, (b, e) in self.remote.items() if k.startswith(prefix)]

    def list_dirs(self, prefix):
        return sorted({k[len(prefix):].split("/")[0] for k in self.remote if k.startswith(prefix)})


# --- multi-statement expressions for property tests: (kind, target, target2, reads) statements ---
KINDS = ("expr", "assign", "chain", "tuple", "augassign")
EVALUATED = ("expr", "assign", "chain", "tuple")  # the kinds the DSL evaluator runs (it rejects +=)


def programs(names, kinds=KINDS, min_reads=0):
    """Programs over ``names``: 1-5 statements, each an expression (``kind`` "expr"), ``t = ...`` ("assign"),
    ``t = t2 = ...`` ("chain"), ``t, t2 = ...`` ("tuple") or ``t += ...`` ("augassign") reading 0-3 (at least
    ``min_reads``) of the names."""
    reads = st.lists(st.sampled_from(names), min_size=min_reads, max_size=3)
    stmt = st.tuples(st.sampled_from(kinds), st.sampled_from(names), st.sampled_from(names), reads)
    return st.lists(stmt, min_size=1, max_size=5)


def render(program, sep="; ") -> str:
    out = []
    for kind, t, t2, reads in program:
        rhs = " + ".join(f"rank({r})" for r in reads) or "1"
        out.append({"expr": rhs, "assign": f"{t} = {rhs}", "chain": f"{t} = {t2} = {rhs}",
                    "tuple": f"{t}, {t2} = {rhs}", "augassign": f"{t} += {rhs}"}[kind])
    return sep.join(out)


def free_reads(program) -> set[str]:
    """What a run of ``program`` reads from its inputs, statement by statement, as the DSL evaluator binds names:
    only ``t = ...`` and the first target of ``t = t2 = ...`` bind (after the right side is read); ``t, t2 = ...``
    binds nothing; ``t += ...`` reads ``t``."""
    free, bound = set(), set()
    for kind, t, _t2, reads in program:
        free |= (set(reads) | ({t} if kind == "augassign" else set())) - bound
        if kind in ("assign", "chain"):
            bound.add(t)
    return free
