"""Thin boto3 client for the Hetzner S3 data lake.

Reads are allowed everywhere; writes are restricted to the ``alphalab/`` prefix.
Raw lake files are mirrored byte-for-byte to ``$LOCAL_STORAGE_PATH/lake/<key>``; ``<file>.etag`` next to a mirror
file records the S3 ETag it matches (``mirror`` skips files whose readable sidecar and size match the listing, and drops
the copies of objects S3 no longer holds, so a warm mirror shows what a fresh one would). Uploading
the mirror file itself records the new object's ETag; a builder about to rewrite a mirror file drops its sidecar
first (``clear_etag``), so an interrupted build is downloaded again rather than trusted.

The mirror is a cache, not a store (user decision 2026-12-05: data lives in S3): a file with an ETag sidecar equals
an S3 object (or, its sidecar recording ``PENDING_ETAG``, is a copy ``mirror`` did not finish replacing) and may be
deleted at any time (``evict``, ``prune``); a file without one may be local-only and is never deleted by them, nor is
a local-only file whose replacement failed (its sidecar records the pending mark with its own hash; see
``alphalab.lake.sidecar``). ``prune`` keeps the mirror under ``ALPHALAB_CACHE_GB`` (default 20) by dropping the least recently
used files first; ``PINNED`` prefixes (master tables, universes) are never pruned.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import boto3
from dotenv import load_dotenv
from botocore.exceptions import ClientError

from alphalab.lake.sidecar import ETAG_ENCODING, PENDING_ETAG, has_sidecar, is_copy, pending_mark  # noqa: F401
from alphalab.lake.sidecar import recorded as _recorded
from alphalab.lake.sidecar import sidecar as _sidecar

DEFAULT_BUCKET = "qr-data-2026"
DEFAULT_PROFILE = "hetzner-fsn1"
DEFAULT_ENDPOINT = "https://fsn1.your-objectstorage.com"
WRITE_PREFIX = "alphalab/"
PINNED = ("alphalab/master/", "alphalab/universe/")
DEFAULT_CACHE_GB = 20.0


def _surely_copy(path: Path) -> bool:
    """``path`` is a copy (``is_copy``); False when that cannot be told, so it is not deleted."""
    try:
        return is_copy(path)
    except OSError:
        return False


def _write_sidecar(sidecar: Path, text: str) -> None:
    """Replace ``sidecar`` with one recording ``text``, atomically (a new file renamed over it): it records either
    the old text or ``text``, never part of one, and a file sharing its old one (a hard link) is not written."""
    part = sidecar.with_name(sidecar.name + ".part")
    try:
        part.write_text(text, encoding=ETAG_ENCODING)
        os.replace(part, sidecar)
    except OSError:
        part.unlink(missing_ok=True)
        raise


def _current(dest: Path, info: KeyInfo) -> bool:
    """``dest`` is a copy of S3's object ``info``: its sidecar records ``info``'s ETag and it has its size. False
    when either cannot be read (or the sidecar looked up), or the copy is gone (another process may evict it
    meanwhile)."""
    try:
        return has_sidecar(dest) and _recorded(_sidecar(dest)) == info.etag and dest.stat().st_size == info.size
    except OSError:
        return False


def _maybe_sidecar(path: Path) -> bool:
    """``path`` has a sidecar, or one that cannot be looked up: ``mirror`` then names it (``is_copy`` cannot tell
    whether it is a copy), never taking it for a local-only file."""
    try:
        return has_sidecar(path)
    except OSError:
        return True


def _is_dir(path: Path) -> bool:
    """``path`` is a folder (a folder's name may end in ``.etag`` too); False when it cannot be looked up, as a
    sidecar whose metadata is denied: the entry is then told by its name, never stopping the scan."""
    try:
        return path.is_dir()
    except OSError:
        return False


def clear_etag(path: Path) -> None:
    """Drop the ETag sidecar of mirror file ``path`` (call before rewriting it locally)."""
    _sidecar(Path(path)).unlink(missing_ok=True)


class LakeWriteError(Exception):
    """Raised on a write outside the ``alphalab/`` prefix."""


class LakeKeyCollision(Exception):
    """Raised when an S3 key would land on a mirror path that already holds another key, which differs from it
    only in letter case (a case-insensitive file system, as on Windows): the mirror cannot hold both."""


class LakeMirrorIncomplete(Exception):
    """``mirror`` brought every other key up to date but could not replace or drop the copies of these, e.g. a file
    another process holds locked. ``failed``: S3 key -> why. Such a copy may be stale, so it must not be read as S3's
    object (``FeatureStore.sync`` records them as unverified). It keeps its sidecar (its old ETag, or
    ``PENDING_ETAG`` once its download began), so the next ``mirror`` still treats it as a copy: it downloads S3's
    object again, or drops the copy once S3 no longer holds the key. A local-only file whose replacement failed keeps
    its bytes and the pending mark with their hash: still local-only, it is never dropped."""

    def __init__(self, failed: dict[str, str]):
        self.failed = dict(failed)
        shown = "; ".join(f"{k} ({why})" for k, why in sorted(self.failed.items())[:5])
        more = f" and {len(self.failed) - 5} more" if len(self.failed) > 5 else ""
        super().__init__(f"{len(self.failed)} mirror copies could not be brought up to date with S3: {shown}{more}")


@dataclass(frozen=True)
class KeyInfo:
    key: str
    size: int
    etag: str


class LakeClient:
    def __init__(
        self,
        bucket: str | None = None,
        profile: str | None = None,
        endpoint: str | None = None,
        mirror_root: Path | None = None,
    ) -> None:
        self.bucket = bucket or os.getenv("ALPHALAB_S3_BUCKET") or DEFAULT_BUCKET
        self.profile = profile or os.getenv("ALPHALAB_S3_PROFILE") or DEFAULT_PROFILE
        self.endpoint = endpoint or os.getenv("ALPHALAB_S3_ENDPOINT") or DEFAULT_ENDPOINT
        if mirror_root is None:
            base = os.getenv("LOCAL_STORAGE_PATH", "")
            if not base:
                raise ValueError("LOCAL_STORAGE_PATH environment variable required")
            mirror_root = Path(os.path.expanduser(base)) / "lake"
        self.mirror_root = Path(mirror_root)
        self.mirrored: set[str] = set()  # prefixes mirrored by this process (``evict_mirrored``)
        self._s3 = boto3.Session(profile_name=self.profile).client(
            "s3", endpoint_url=self.endpoint
        )

    @classmethod
    def from_env(cls) -> LakeClient:
        load_dotenv()
        return cls()

    def list_keys(self, prefix: str) -> list[KeyInfo]:
        out: list[KeyInfo] = []
        pages = self._s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        for page in pages:
            for obj in page.get("Contents", []):
                out.append(KeyInfo(obj["Key"], obj["Size"], obj["ETag"].strip('"')))
        return out

    def list_dirs(self, prefix: str) -> list[str]:
        """Names of the immediate sub-"directories" of ``prefix`` (S3 common prefixes, without the slash)."""
        out: list[str] = []
        pages = self._s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix, Delimiter="/")
        for page in pages:
            out += [c["Prefix"][len(prefix):].rstrip("/") for c in page.get("CommonPrefixes", [])]
        return out

    def _cached(self, prefix: str) -> list[Path]:
        """Mirror copies (``is_copy``: equal to an S3 object, or being made one) whose key starts with ``prefix`` (a
        folder, a single object key or a partial key such as ``.../year=2020.``)."""
        base = self.local_path(prefix.rstrip("/"))
        if base.is_file():
            hits = [base]
        elif base.is_dir():
            hits = list(base.rglob("*"))
        elif base.parent.is_dir() and not prefix.endswith("/"):
            hits = [g for m in base.parent.glob(base.name + "*") for g in (m.rglob("*") if _is_dir(m) else [m])]
        else:
            return []
        # files named like a sidecar are told by name, never looked up: one whose metadata cannot be read must not
        # stop the rest (folders so named were searched above)
        return [f for f in hits if not f.name.endswith(".etag") and f.is_file() and _surely_copy(f)]

    def _copies(self, prefix: str) -> list[Path]:
        """Mirror files with a sidecar (copies, and local-only files a failed replacement marked: ``mirror`` tells
        them apart) whose key starts with ``prefix`` as S3 matches it: case-sensitively, even on
        a case-insensitive file system, and ``a/b`` also matches ``a/bc/...`` (unlike ``_cached``'s folder
        reading). Paths are built from the names on disk, so each one's key is its real key."""
        head, _, tail = prefix.rpartition("/")
        if head:
            self.local_path(head)  # refuses a key escaping the mirror root
        base = self.mirror_root
        for part in head.split("/") if head else ():
            if not base.is_dir() or part not in os.listdir(base):  # exact name: Windows paths ignore case
                return []
            base = base / part
        if not base.is_dir():
            return []
        hits: list[Path] = []
        for name in os.listdir(base):
            if not name.startswith(tail):
                continue
            if _is_dir(m := base / name):  # also a folder named like a sidecar
                hits += [Path(d) / f for d, _, files in os.walk(m) for f in files]
            else:
                hits.append(m)
        # files named like a sidecar are told by name, never looked up (one whose metadata cannot be read must not
        # stop the scan)
        return [f for f in hits if not f.name.endswith(".etag") and f.is_file() and _maybe_sidecar(f)]

    def evict(self, prefix: str) -> tuple[int, int]:
        """Delete the local mirror copies under ``prefix`` (``is_copy``), with their sidecars. Local-only files are
        kept, also one whose replacement failed. Returns (files deleted, bytes freed)."""
        n = freed = 0
        for f in self._cached(prefix):
            freed += f.stat().st_size
            f.unlink()
            _sidecar(f).unlink(missing_ok=True)
            n += 1
        return n, freed

    def evict_mirrored(self, under: str = "data/") -> tuple[int, int]:
        """``evict`` every prefix below ``under`` that this process mirrored (another process's inputs stay)."""
        n = freed = 0
        for prefix in sorted(p for p in self.mirrored if p.startswith(under)):
            a, b = self.evict(prefix)
            n, freed = n + a, freed + b
        return n, freed

    def prune(self, max_gb: float | None = None) -> tuple[int, int, int]:
        """Keep the mirror under ``max_gb`` (default ``ALPHALAB_CACHE_GB`` or 20): delete the least recently used
        (oldest modification time; readers touch what they read) S3-backed files first, never ``PINNED`` ones.
        Returns (files deleted, bytes freed, bytes still held)."""
        cap = int((max_gb if max_gb is not None else float(os.getenv("ALPHALAB_CACHE_GB", DEFAULT_CACHE_GB))) * 1024 ** 3)
        root = self.mirror_root.resolve()
        files = [f for f in self.mirror_root.rglob("*") if not f.name.endswith(".etag") and f.is_file()]
        held = sum(f.stat().st_size for f in files)
        pinned = tuple(str(root / p) for p in PINNED)
        victims = sorted((f for f in files if not str(f.resolve()).startswith(pinned) and _surely_copy(f)),
                         key=lambda f: f.stat().st_mtime)
        n = freed = 0
        for f in victims:
            if held - freed <= cap:
                break
            size = f.stat().st_size
            f.unlink()
            _sidecar(f).unlink(missing_ok=True)
            freed += size
            n += 1
        return n, freed, held - freed

    def get_bytes(self, key: str) -> bytes | None:
        try:
            return self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                return None
            raise

    def read_json(self, key: str) -> dict | None:
        data = self.get_bytes(key)
        return None if data is None else json.loads(data)

    def local_path(self, key: str) -> Path:
        root = self.mirror_root.resolve()
        path = (root / key).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"key escapes mirror root: {key!r}")
        return self.mirror_root / key

    def _case_alias(self, key: str, names: dict[Path, list[str]]) -> str | None:
        """The mirror path (as a key) that ``key`` reaches through an existing folder or file named with other
        letter case, which a case-insensitive file system resolves to; None when every existing part of its path
        has exactly its name. ``names`` caches folder listings."""
        base, parts = self.mirror_root, key.split("/")
        for i, part in enumerate(parts):
            if not base.is_dir():
                return None
            if base not in names:
                names[base] = os.listdir(base)
            if part in names[base]:
                base = base / part
                continue
            if not (base / part).exists():  # nothing there: the rest of the path is new
                return None
            other = next((n for n in names[base] if n.lower() == part.lower()), part)  # the file system's match
            return "/".join([*parts[:i], other, *parts[i + 1:]])
        return None

    def _case_blind(self) -> bool:
        """The mirror's file system ignores letter case (Windows, macOS by default)."""
        self.mirror_root.mkdir(parents=True, exist_ok=True)
        root = str(self.mirror_root.resolve())
        return root != root.swapcase() and os.path.exists(root.swapcase())

    def _check_case(self, keys: list[str]) -> None:
        """``LakeKeyCollision`` unless the mirror can hold each of ``keys`` at exactly its path: none reaches an
        existing folder or file named with other letter case, and no two of them have folders or names that differ
        only in case, when the file system ignores case."""
        names: dict[Path, list[str]] = {}  # folder -> its entries, read once
        seen: dict[str, str] = {}  # lower-cased folder or key -> as listed
        blind: bool | None = None
        for key in keys:
            if (other := self._case_alias(key, names)) is not None:
                raise LakeKeyCollision(f"S3 key {key} would land on the mirror's {other}: this file system ignores "
                                       f"letter case, so the mirror cannot hold both")
            parts = key.split("/")
            for i in range(1, len(parts) + 1):
                sub = "/".join(parts[:i])
                if (twin := seen.setdefault(sub.lower(), sub)) != sub:
                    blind = self._case_blind() if blind is None else blind
                    if blind:
                        raise LakeKeyCollision(f"S3 keys under {sub} and {twin} would share one mirror path: this "
                                               f"file system ignores letter case")

    def mirror(self, prefix: str, suffixes: tuple[str, ...] = (".parquet", ".json")) -> Path:
        """Bring the mirror of the ``suffixes`` objects under ``prefix`` (a folder, an object key or a partial key)
        up to date with S3: download what is missing or whose ETag or size differs (or whose ETag sidecar cannot be
        read), and drop the copies (ETag recorded) of objects S3 no longer holds. Local-only files (no ETag recorded)
        are kept. ``LakeKeyCollision`` (before any change) when a listed key would land on a path holding another key
        that differs from it only in letter case, so the mirror never merges two S3 keys into one folder or file; a
        refused ``prefix`` is not recorded in ``mirrored``, so ``evict_mirrored`` never deletes what it would have
        reached (another prefix's copies). A copy it cannot replace or drop (``OSError``, e.g. a locked file, or a
        sidecar whose metadata cannot be read) does not stop the other keys: ``LakeMirrorIncomplete`` names them at
        the end. A copy is never left without its
        sidecar: before its download the sidecar records ``PENDING_ETAG``, so a copy whose download failed or was
        interrupted is still a copy (never taken for a local-only file). A local-only file it replaces records the
        pending mark with its own hash (``pending_mark``): when the replacement fails it keeps its bytes and stays
        local-only, never dropped, and once S3 no longer holds its key the mark is removed. A copy another process
        deletes meanwhile is downloaded again, or is already dropped."""
        listed = self.list_keys(prefix)
        held = {info.key for info in listed}
        self._check_case([info.key for info in listed if info.key.endswith(suffixes)])  # before any change
        self.mirrored.add(prefix)  # only once accepted; from here on copies under it may change
        failed: dict[str, str] = {}
        for f in self._copies(prefix):
            key = f.relative_to(self.mirror_root).as_posix()
            if key.startswith(prefix) and key.endswith(suffixes) and key not in held:
                try:
                    if is_copy(f):
                        f.unlink(missing_ok=True)  # the data first: a copy that keeps its sidecar is dropped next time
                    _sidecar(f).unlink(missing_ok=True)  # a local-only file never replaced: local-only again
                except OSError as e:
                    failed[key] = f"{type(e).__name__}: {e}"
        for info in listed:
            if not info.key.endswith(suffixes):
                continue
            dest = self.local_path(info.key)
            if _current(dest, info):
                continue
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                _write_sidecar(_sidecar(dest), pending_mark(dest))  # first: until the ETag is written, no copy
                self._s3.download_file(self.bucket, info.key, str(dest))
                _write_sidecar(_sidecar(dest), info.etag)
            except OSError as e:
                failed[info.key] = f"{type(e).__name__}: {e}"
        if failed:
            raise LakeMirrorIncomplete(failed)
        return self.local_path(prefix)

    @staticmethod
    def _check_writable(key: str) -> None:
        if (
            not key.startswith(WRITE_PREFIX)
            or "//" in key
            or ".." in key.split("/")
        ):
            raise LakeWriteError(f"writes allowed only under {WRITE_PREFIX!r}, got {key!r}")

    def _record_etag(self, key: str) -> None:
        """Write the uploaded object's ETag (head_object) to the mirror file's sidecar."""
        etag = self._s3.head_object(Bucket=self.bucket, Key=key)["ETag"].strip('"')
        _sidecar(self.local_path(key)).write_text(etag, encoding=ETAG_ENCODING)

    def put_file(self, local: Path, key: str) -> None:
        """Upload ``local`` to ``key``. When ``local`` is the mirror path of ``key``, record the new ETag in its
        sidecar, so the next ``mirror`` does not download the file back."""
        self._check_writable(key)
        self._s3.upload_file(str(local), self.bucket, key)
        if Path(local).resolve() == self.local_path(key).resolve():
            self._record_etag(key)

    def put_bytes(self, data: bytes, key: str) -> None:
        """Upload ``data`` to ``key``. A mirror file of ``key`` holding exactly ``data`` gets the new ETag in its
        sidecar; one holding anything else loses its (now stale) sidecar."""
        self._check_writable(key)
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        mirror = self.local_path(key)
        if not mirror.is_file():
            return
        if mirror.read_bytes() == data:
            self._record_etag(key)
        else:
            clear_etag(mirror)
