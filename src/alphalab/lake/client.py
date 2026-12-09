"""Thin boto3 client for the Hetzner S3 data lake.

Reads are allowed everywhere; writes are restricted to the ``alphalab/`` prefix, as are the expiring signed links
``presign`` makes to private objects.
Raw lake files are mirrored byte-for-byte to ``$LOCAL_STORAGE_PATH/lake/<key>``; ``<file>.etag`` next to a mirror
file records the S3 ETag it matches. Downloads also record a unique publication ID. ``mirror`` skips files whose
ETag and size match the listing and drops copies of objects S3 no longer holds. Uploading
the mirror file itself records the new object's ETag; a builder about to rewrite a mirror file drops its sidecar
first (``clear_etag``), so an interrupted build is downloaded again rather than trusted.

The mirror is a cache. A file with an ETag sidecar can be evicted or pruned. A pending sidecar marks an
unfinished publication and forces a fresh download. Files without sidecars may be local-only and are kept.
``prune`` keeps the mirror under ``ALPHALAB_CACHE_GB`` (default 20) by dropping the least recently used files
first, except those under the ``PINNED`` prefixes (master tables and universes).
"""

from __future__ import annotations

import json
import os
import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from filelock import FileLock

from alphalab.utils.private import refuse_inside_git

DEFAULT_BUCKET = "qr-data-2026"
DEFAULT_PROFILE = "hetzner-fsn1"
DEFAULT_ENDPOINT = "https://fsn1.your-objectstorage.com"
WRITE_PREFIX = "alphalab/"
PINNED = ("alphalab/master/", "alphalab/universe/")
DEFAULT_CACHE_GB = 20.0
_PENDING_ETAG = b"mirror publication in progress"
MAX_LINK_SECONDS = 7 * 24 * 3600  # the longest a Signature Version 4 link may last


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".etag")


def check_mirror_destinations(*paths: Path) -> None:
    """Check local data and its sidecars before writing either of them."""
    refuse_inside_git((dest for path in paths for dest in (path, _sidecar(path))), "the lake mirror")


def clear_etag(path: Path) -> None:
    """Drop the ETag sidecar of mirror file ``path`` (call before rewriting it locally)."""
    sidecar = _sidecar(Path(path))
    refuse_inside_git([sidecar], "the lake mirror")
    sidecar.unlink(missing_ok=True)


class InputChanged(RuntimeError):
    """A lake object changed between identifying it and reading it."""


def _replaced(exc: ClientError) -> bool:
    """A conditional GET refused because the object is no longer the version asked for (or is gone)."""
    code = exc.response.get("Error", {}).get("Code")
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in ("PreconditionFailed", "412", "NoSuchKey", "404") or status in (404, 412)


def _read_etag(path: Path) -> bytes | None:
    try:
        return _sidecar(path).read_bytes()
    except FileNotFoundError:
        return None


def mirror_version(path: Path) -> tuple[str, str] | None:
    """The cached S3 ETag and local publication ID. Older sidecars have only an ETag."""
    record = _read_etag(path)
    if record is None:
        return None
    if not record.strip() or record == _PENDING_ETAG:
        raise InputChanged(f"{path} has an incomplete mirror publication")
    etag, _, publication = record.decode().strip().partition("\n")
    return etag.strip(), publication


def mirror_etag(path: Path) -> str | None:
    """The cached object's ETag, which is independent of how often it was mirrored."""
    version = mirror_version(path)
    return version[0] if version is not None else None


def _write_etag(path: Path, etag: bytes) -> None:
    """Atomically replace the sidecar so readers see one complete tag or the pending marker."""
    part = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
            part = Path(out.name)
            out.write(etag)
        part.replace(_sidecar(path))
    finally:
        if part is not None:
            part.unlink(missing_ok=True)


class LakeWriteError(Exception):
    """Raised on a write outside the ``alphalab/`` prefix."""


class LakeKeyCollision(Exception):
    """Raised when an S3 key would land on a mirror path that already holds another key, which differs from it
    only in letter case (a case-insensitive file system, as on Windows): the mirror cannot hold both."""


@dataclass(frozen=True)
class KeyInfo:
    key: str
    size: int
    etag: str


class LakeNotConfigured(ValueError):
    """No lake mirror is set up: ``LOCAL_STORAGE_PATH`` is missing."""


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
                raise LakeNotConfigured("LOCAL_STORAGE_PATH environment variable required")
            mirror_root = Path(os.path.expanduser(base)) / "lake"
        self.mirror_root = Path(mirror_root)
        self.mirrored: set[str] = set()  # prefixes mirrored by this process (``evict_mirrored``)
        self._signer: Any = None  # the client ``presign`` signs links with, made on first use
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
        """Mirror data files whose key starts with ``prefix`` (a folder, a single object key or a partial key such
        as ``.../year=2020.``) that have an ETag sidecar (equal to an S3 object)."""
        base = self.local_path(prefix.rstrip("/"))
        if base.is_file():
            hits = [base]
        elif base.is_dir():
            hits = list(base.rglob("*"))
        elif base.parent.is_dir() and not prefix.endswith("/"):
            hits = [g for m in base.parent.glob(base.name + "*") for g in ([m] if m.is_file() else m.rglob("*"))]
        else:
            return []
        return [f for f in hits if f.is_file() and not f.name.endswith(".etag") and _sidecar(f).exists()]

    def _copies(self, prefix: str) -> list[Path]:
        """Mirror files (ETag recorded) whose key starts with ``prefix`` as S3 matches it: case-sensitively, even on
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
            if (m := base / name).is_dir():
                hits += [Path(d) / f for d, _, files in os.walk(m) for f in files]
            else:
                hits.append(m)
        return [f for f in hits if f.is_file() and not f.name.endswith(".etag") and _sidecar(f).exists()]

    def evict(self, prefix: str) -> tuple[int, int]:
        """Delete the local mirror files under ``prefix`` that equal an S3 object (sidecar present), with their
        sidecars. Local-only files are kept. Returns (files deleted, bytes freed)."""
        files = self._cached(prefix)
        check_mirror_destinations(*files)
        n = freed = 0
        for f in files:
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
        files = [f for f in self.mirror_root.rglob("*") if f.is_file() and not f.name.endswith(".etag")]
        held = sum(f.stat().st_size for f in files)
        if held <= cap:
            return 0, 0, held
        pinned = tuple(str(root / p) for p in PINNED)
        victims = sorted((f for f in files if _sidecar(f).exists() and not str(f.resolve()).startswith(pinned)),
                         key=lambda f: f.stat().st_mtime)
        check_mirror_destinations(*victims)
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

    def get_range(self, key: str, start: int, end: int, etag: str) -> bytes:
        """Bytes ``[start, end)`` of the version of ``key`` listed with ``etag``: one ranged GET that fails with
        ``InputChanged`` once the object has been replaced, so ranges read in parallel never mix two versions."""
        try:
            obj = self._s3.get_object(Bucket=self.bucket, Key=key, Range=f"bytes={start}-{end - 1}",
                                      IfMatch=f'"{etag}"')
        except ClientError as exc:
            if _replaced(exc):
                raise InputChanged(f"{key} changed after it was listed with ETag {etag}") from exc
            raise
        return obj["Body"].read()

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
        up to date with S3: download what is missing or whose ETag or size differs, and drop the copies (ETag
        recorded) of objects S3 no longer holds. Local-only files (no ETag recorded) are kept. ``LakeKeyCollision``
        (before any change) when a listed key would land on a path holding another key that differs from it only
        in letter case, so the mirror never merges two S3 keys into one folder or file. A refused ``prefix`` is not
        recorded in ``mirrored``, so ``evict_mirrored`` never deletes what it would have reached (another prefix's
        copies). A copy whose ETag sidecar is not text is downloaded again."""
        lock = self.mirror_root / ".mirror.lock"
        refuse_inside_git([self.mirror_root, self.mirror_root / prefix, lock], "the lake mirror")
        result = self.local_path(prefix)
        listed = self.list_keys(prefix)
        held = {info.key for info in listed}
        wanted = [info for info in listed if info.key.endswith(suffixes)]
        check_mirror_destinations(*(self.mirror_root / info.key for info in wanted))
        downloads = [(info, self.local_path(info.key)) for info in wanted]
        stale = []
        for f in self._copies(prefix):
            key = f.relative_to(self.mirror_root).as_posix()
            if key.startswith(prefix) and key.endswith(suffixes) and key not in held:
                stale.append(f)
        check_mirror_destinations(*stale)
        self._check_case([info.key for info in wanted])  # before any change
        self.mirrored.add(prefix)  # only once accepted: from here on, copies under it may change
        for f in stale:
            f.unlink()
            clear_etag(f)
        for info, dest in downloads:
            try:
                if mirror_etag(dest) == info.etag and dest.stat().st_size == info.size:
                    continue
            except (InputChanged, FileNotFoundError, UnicodeDecodeError):
                pass  # The local entry is incomplete, was evicted or its sidecar is not text. Download it again.
            self._download_listed(info, dest)
        return result

    def _download_listed(self, info: KeyInfo, dest: Path) -> None:
        try:
            obj = self._s3.get_object(Bucket=self.bucket, Key=info.key, IfMatch=f'"{info.etag}"')
        except ClientError as exc:
            if _replaced(exc):
                raise InputChanged(f"{info.key} changed after it was listed with ETag {info.etag}") from exc
            raise

        part = None
        try:
            with closing(obj["Body"]) as body:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as out:
                    part = Path(out.name)
                    shutil.copyfileobj(body, out)
            self._publish_download(part, dest, info.etag)
        finally:
            if part is not None:
                part.unlink(missing_ok=True)

    def _publish_download(self, part: Path, dest: Path, etag: str) -> None:
        # Downloads can run in parallel. Serialize publication across clients sharing this mirror.
        with FileLock(self.mirror_root / ".mirror.lock"):
            previous = _read_etag(dest)
            _write_etag(dest, _PENDING_ETAG)
            try:
                part.replace(dest)
            except OSError:
                if previous is None:
                    clear_etag(dest)
                else:
                    _write_etag(dest, previous)
                raise
            _write_etag(dest, f"{etag}\n{uuid4().hex}".encode())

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
        path = self.local_path(key)
        check_mirror_destinations(path)
        etag = self._s3.head_object(Bucket=self.bucket, Key=key)["ETag"].strip('"')
        _sidecar(path).write_text(etag)

    def put_file(self, local: Path, key: str) -> None:
        """Upload ``local`` to ``key``. When ``local`` is the mirror path of ``key``, record the new ETag in its
        sidecar, so the next ``mirror`` does not download the file back."""
        self._check_writable(key)
        mirror = Path(local).resolve() == self.local_path(key).resolve()
        if mirror:
            check_mirror_destinations(self.mirror_root / key)
        self._s3.upload_file(str(local), self.bucket, key)
        if mirror:
            self._record_etag(key)

    def presign(self, key: str, seconds: int, content_type: str | None = None) -> str:
        """A signed link (S3 Signature Version 4) that opens the object ``key`` under ``alphalab/`` with a plain GET
        until it expires after ``seconds`` (1 to ``MAX_LINK_SECONDS``, the signature's limit), served as
        ``content_type`` when given (``text/plain`` shows a Markdown file in any browser). Anyone holding the link
        reads that one object until then, so it goes only to its intended reader; the bucket refuses the same address
        without a valid signature. The link carries the access key id and a signature, never the secret key. Signs
        locally: nothing is sent."""
        if not key.startswith(WRITE_PREFIX) or "//" in key or ".." in key.split("/") or key.endswith("/"):
            raise ValueError(f"links open objects under {WRITE_PREFIX!r} only, got {key!r}")
        if isinstance(seconds, bool) or not isinstance(seconds, int) or not 1 <= seconds <= MAX_LINK_SECONDS:
            raise ValueError(f"a link expires after 1 to {MAX_LINK_SECONDS} seconds, got {seconds!r}")
        if self._signer is None:
            self._signer = boto3.Session(profile_name=self.profile).client(
                "s3", endpoint_url=self.endpoint, config=Config(signature_version="s3v4"))
        params = {"Bucket": self.bucket, "Key": key}
        if content_type:
            params["ResponseContentType"] = content_type
        return self._signer.generate_presigned_url("get_object", Params=params, ExpiresIn=seconds)

    def put_bytes(self, data: bytes, key: str) -> None:
        """Upload ``data`` to ``key``. A mirror file of ``key`` holding exactly ``data`` gets the new ETag in its
        sidecar; one holding anything else loses its (now stale) sidecar."""
        self._check_writable(key)
        mirror = self.local_path(key)
        if mirror.is_file():
            check_mirror_destinations(mirror)
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        if not mirror.is_file():
            return
        if mirror.read_bytes() == data:
            self._record_etag(key)
        else:
            clear_etag(mirror)
