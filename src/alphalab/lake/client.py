"""Thin boto3 client for the Hetzner S3 data lake.

Reads are allowed everywhere; writes are restricted to the ``alphalab/`` prefix, as are the expiring signed links
``presign`` makes to private objects.
Raw lake files are mirrored byte-for-byte to ``$LOCAL_STORAGE_PATH/lake/<key>``; ``<file>.etag`` next to a mirror
file records the S3 ETag it matches. Downloads also record a unique publication ID. ``mirror`` skips files whose
ETag and size match the listing and drops copies of objects S3 no longer holds. Uploading
the mirror file itself records the new object's ETag; a builder about to rewrite a mirror file drops its sidecar
first (``clear_etag``), so an interrupted build is downloaded again rather than trusted.

The mirror is a cache. A pending sidecar marks an unfinished publication and forces a fresh download.
Cleanup only drops files it can identify as cache copies. An interrupted replacement may still contain
local-only data, so it is kept unless the pending sidecar records that the file is safe to discard.
``prune`` keeps the mirror under ``ALPHALAB_CACHE_GB`` (default 20) by dropping the least recently used files
first, except those under the ``PINNED`` prefixes (master tables and universes).
"""

from __future__ import annotations

import json
import os
import shutil
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv
from filelock import FileLock

from alphalab.utils.private import refuse_inside_git

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _create_file = _kernel32.CreateFileW
    _create_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    _create_file.restype = wintypes.HANDLE
    _close_handle = _kernel32.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _close_handle.restype = wintypes.BOOL

DEFAULT_BUCKET = "qr-data-2026"
DEFAULT_PROFILE = "hetzner-fsn1"
DEFAULT_ENDPOINT = "https://fsn1.your-objectstorage.com"
WRITE_PREFIX = "alphalab/"
PINNED = ("alphalab/master/", "alphalab/universe/")
DEFAULT_CACHE_GB = 20.0
_PENDING_ETAG = b"mirror publication in progress"
_PENDING_COPY = _PENDING_ETAG + b"\nS3-backed"
_LOCK_NAME = ".mirror.lock"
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


def _read_etag(path: Path, *, directory: int | None = None) -> bytes | None:
    sidecar = _sidecar(path)
    try:
        if directory is None:
            if S_ISREG(sidecar.stat(follow_symlinks=False).st_mode):
                return sidecar.read_bytes()
        elif S_ISREG(os.stat(sidecar.name, dir_fd=directory, follow_symlinks=False).st_mode):
            fd = os.open(sidecar.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, "rb") as source:
                if S_ISREG(os.fstat(fd).st_mode):
                    return source.read()
    except FileNotFoundError:
        pass
    return None


def mirror_version(path: Path) -> tuple[str, str] | None:
    """The cached S3 ETag and local publication ID. Older sidecars have only an ETag."""
    record = _read_etag(path)
    if record is None:
        return None
    if not record.strip() or record in (_PENDING_ETAG, _PENDING_COPY):
        raise InputChanged(f"{path} has an incomplete mirror publication")
    etag, _, publication = record.decode().strip().partition("\n")
    return etag.strip(), publication


def mirror_etag(path: Path) -> str | None:
    """The cached object's ETag, which is independent of how often it was mirrored."""
    version = mirror_version(path)
    return version[0] if version is not None else None


def _replace_file(source: Path, target: Path, *, source_dir: int | None = None,
                  target_dir: int | None = None) -> None:
    os.replace(source if source_dir is None else source.name, target if target_dir is None else target.name,
               src_dir_fd=source_dir, dst_dir_fd=target_dir)


def _check_directory(path: Path, directory: int | None) -> None:
    if directory is not None and not os.path.samestat(path.lstat(), os.fstat(directory)):
        raise OSError(f"mirror directory changed during publication: {path}")


def _write_etag(path: Path, etag: bytes, *, directory: int | None = None) -> None:
    """Atomically replace the sidecar so readers see one complete tag or the pending marker."""
    _check_directory(path.parent, directory)
    check_mirror_destinations(path)
    if directory is not None:
        part = path.with_name(f"{uuid4().hex}.part")
        fd = os.open(part.name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(etag)
            _replace_file(part, _sidecar(path), source_dir=directory, target_dir=directory)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(part.name, dir_fd=directory)
        return

    part = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as out:
            part = Path(out.name)
            out.write(etag)
        _replace_file(part, _sidecar(path))
    finally:
        if part is not None:
            part.unlink(missing_ok=True)


@contextmanager
def _windows_directory(path: Path):
    # Open the directory itself, even for a reparse point. Share read/write access without sharing delete.
    handle = _create_file(str(path), 1, 3, None, 3, 0x02200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not S_ISDIR(path.lstat().st_mode) or path.is_junction():
            raise OSError(f"mirror publication requires a real directory: {path}")
        yield
    finally:
        _close_handle(handle)


@contextmanager
def _publication_directories(root: Path, directory: Path):
    """Keep the staging root and each destination directory bound for the entire publication."""
    components = directory.relative_to(root).parts
    with ExitStack() as resources:
        if os.name == "nt":
            resources.enter_context(_windows_directory(root))
            parent = root
            for component in components:
                parent /= component
                parent.mkdir(exist_ok=True)
                resources.enter_context(_windows_directory(parent))
            yield None, None
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            source_dir = target_dir = os.open(root, flags)
            resources.callback(os.close, source_dir)
            for component in components:
                with suppress(FileExistsError):
                    os.mkdir(component, dir_fd=target_dir)
                target_dir = os.open(component, flags, dir_fd=target_dir)
                resources.callback(os.close, target_dir)
            yield source_dir, target_dir


class LakeWriteError(Exception):
    """Raised on a write outside the ``alphalab/`` prefix."""


class LakeKeyCollision(Exception):
    """Raised when an S3 key would land on a mirror path that already holds another key, which differs from it
    only in letter case (a case-insensitive file system, as on Windows): the mirror cannot hold both."""


class LakeMirrorIncomplete(OSError):
    """A cache operation could not update or remove these keys."""

    def __init__(self, failed: dict[str, OSError]):
        self.failed = failed
        super().__init__(", ".join(f"{key}: {error}" for key, error in failed.items()))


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

    def _mirror_lock(self) -> FileLock:
        path = self.mirror_root / _LOCK_NAME
        refuse_inside_git([self.mirror_root, path], "the lake mirror")
        return FileLock(path)

    def _entries(self, directory: Path, failed: dict[str, OSError]) -> list[os.DirEntry]:
        try:
            with os.scandir(directory) as entries:
                return list(entries)
        except FileNotFoundError:
            return []
        except OSError as e:
            name = directory.relative_to(self.mirror_root).as_posix()
            failed[f"{name}/" if name != "." else "/"] = e
            return []

    def _files(self, prefix: str, failed: dict[str, OSError], *, exact: bool = False) -> list[Path]:
        """Mirror data files whose keys start with ``prefix``, using the exact names on disk as S3 does."""
        self._relative_key_path(prefix)
        head, _, tail = prefix.rpartition("/")
        base = self.mirror_root
        for part in head.split("/") if head else ():
            entry = next((e for e in self._entries(base, failed) if e.name == part), None)
            if entry is None:
                return []
            base = base / part
            try:
                if not entry.is_dir(follow_symlinks=False) or base.is_junction():
                    return []
            except OSError as e:
                failed[base.relative_to(self.mirror_root).as_posix() + "/"] = e
                return []
        hits: list[Path] = []
        pending = [(base, tail)]
        while pending:
            directory, start = pending.pop()
            for entry in self._entries(directory, failed):
                if not (entry.name == start if exact else entry.name.startswith(start)):
                    continue
                path = Path(entry.path)
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if not exact and not path.is_junction():
                            pending.append((path, ""))
                    elif (path != self.mirror_root / _LOCK_NAME and not path.name.endswith(".etag")
                          and entry.is_file(follow_symlinks=False)):
                        hits.append(path)
                except OSError as e:
                    failed[path.relative_to(self.mirror_root).as_posix()] = e
        return hits

    @staticmethod
    def _discard_copy(path: Path) -> int | None:
        """With the mirror locked, remove a data file and its sidecar if the bytes are safe to discard."""
        record = _read_etag(path)
        if record in (None, _PENDING_ETAG):
            return None
        original = path.stat(follow_symlinks=False)
        if not S_ISREG(original.st_mode):
            return None
        check_mirror_destinations(path)
        # Clear the trusted ETag before the filename becomes available for reuse.
        _sidecar(path).unlink()
        try:
            path.unlink()
        except FileNotFoundError:
            return None
        except OSError:
            with suppress(FileNotFoundError):
                current = path.stat(follow_symlinks=False)
                if S_ISREG(current.st_mode) and os.path.samestat(original, current):
                    _write_etag(path, record)
            raise
        return original.st_size

    def discard_copy(self, key: str) -> bool:
        """Drop one exact cached key. Local-only data and bytes of uncertain ownership are kept."""
        with self._mirror_lock():
            failed = {}
            paths = self._files(key, failed, exact=True)
            if failed:
                raise LakeMirrorIncomplete(failed)
            return bool(paths) and self._discard_copy(paths[0]) is not None

    def evict(self, prefix: str) -> tuple[int, int]:
        """Delete cached copies and their sidecars under the case-exact S3 ``prefix``.
        Local-only files are kept. Returns (files deleted, bytes freed)."""
        n = freed = 0
        failed = {}
        with self._mirror_lock():
            for path in self._files(prefix, failed):
                try:
                    size = self._discard_copy(path)
                except OSError as e:
                    failed[path.relative_to(self.mirror_root).as_posix()] = e
                    continue
                if size is not None:
                    n += 1
                    freed += size
        if failed:
            raise LakeMirrorIncomplete(failed)
        return n, freed

    def evict_mirrored(self, under: str = "data/") -> tuple[int, int]:
        """``evict`` every prefix below ``under`` that this process mirrored (another process's inputs stay)."""
        n = freed = 0
        failed = {}
        for prefix in sorted(p for p in self.mirrored if p.startswith(under)):
            try:
                a, b = self.evict(prefix)
            except LakeMirrorIncomplete as e:
                failed.update(e.failed)
                continue
            n, freed = n + a, freed + b
        if failed:
            raise LakeMirrorIncomplete(failed)
        return n, freed

    def prune(self, max_gb: float | None = None) -> tuple[int, int, int]:
        """Keep the mirror under ``max_gb`` (default ``ALPHALAB_CACHE_GB`` or 20): delete the least recently used
        (oldest modification time; readers touch what they read) S3-backed files first, never ``PINNED`` ones.
        Returns (files deleted, bytes freed, bytes still held)."""
        cap = int((max_gb if max_gb is not None else float(os.getenv("ALPHALAB_CACHE_GB", DEFAULT_CACHE_GB))) * 1024 ** 3)
        n = freed = 0
        failed = {}
        with self._mirror_lock():
            entries = []
            for path in self._files("", failed):
                try:
                    info = path.stat()
                except FileNotFoundError:
                    continue  # An in-flight download can remove its staging file outside the lock.
                except OSError as e:
                    failed[path.relative_to(self.mirror_root).as_posix()] = e
                    continue
                if S_ISREG(info.st_mode):
                    entries.append((info, path))
            held = sum(info.st_size for info, _ in entries)
            for _, path in sorted(entries, key=lambda item: item[0].st_mtime):
                if held - freed <= cap:
                    break
                key = path.relative_to(self.mirror_root).as_posix()
                if key.startswith(PINNED):
                    continue
                try:
                    size = self._discard_copy(path)
                except OSError as e:
                    failed[key] = e
                    continue
                if size is not None:
                    freed += size
                    n += 1
        if failed:
            raise LakeMirrorIncomplete(failed)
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

    @staticmethod
    def _relative_key_path(key: str) -> Path:
        path = Path(key)
        if path.anchor or ".." in path.parts:
            raise ValueError(f"key escapes mirror root: {key!r}")
        return path

    def local_path(self, key: str) -> Path:
        key_path = self._relative_key_path(key)
        root = self.mirror_root.resolve()
        path = (root / key_path).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"key escapes mirror root: {key!r}")
        return self.mirror_root / key_path

    def _download_path(self, key: str) -> Path:
        """A download must use real path entries so each key owns its data and ETag."""
        key_path = self._relative_key_path(key)
        root = self.mirror_root.resolve()
        path = root
        for component in key_path.parts:
            path /= component
            try:
                entry = path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                break
            if S_ISLNK(entry.st_mode) or path.is_junction():
                raise OSError(f"mirror destination uses a symlink or junction: {path}")
        if not (root / key_path).resolve().is_relative_to(root):
            raise OSError(f"key escapes mirror root: {key!r}")
        return self.mirror_root / key_path

    def _case_alias(self, key: str, names: dict[Path, list[str]]) -> str | None:
        """The mirror path (as a key) that ``key`` reaches through an existing folder or file named with other
        letter case, which a case-insensitive file system resolves to; None when every existing part of its path
        has exactly its name. ``names`` caches folder listings."""
        base, parts = self.mirror_root, key.split("/")
        for i, part in enumerate(parts):
            try:
                if not S_ISDIR(base.stat().st_mode):
                    return None
            except (FileNotFoundError, NotADirectoryError):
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

    def _check_case(self, keys: list[str], failed: dict[str, OSError] | None = None) -> None:
        """``LakeKeyCollision`` unless the mirror can hold each of ``keys`` at exactly its path: none reaches an
        existing folder or file named with other letter case, and no two of them have folders or names that differ
        only in case, when the file system ignores case."""
        names: dict[Path, list[str]] = {}  # folder -> its entries, read once
        seen: dict[str, str] = {}  # lower-cased folder or key -> as listed
        blind: bool | None = None
        for key in keys:
            try:
                other = self._case_alias(key, names)
            except OSError as e:
                if failed is None:
                    raise
                failed[key] = e
                other = None
            if other is not None:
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
        copies). A copy whose ETag sidecar is not text is downloaded again. Local I/O errors are reported by key in
        ``LakeMirrorIncomplete`` after the remaining keys have been handled."""
        location = self.mirror_root / self._relative_key_path(prefix)
        refuse_inside_git([self.mirror_root, location, self.mirror_root / _LOCK_NAME], "the lake mirror")
        listed = self.list_keys(prefix)
        held = {info.key for info in listed}
        failed = {}
        accepted = []
        for info in listed:
            if info.key.endswith(suffixes):
                path = self.mirror_root / self._relative_key_path(info.key)
                try:
                    check_mirror_destinations(path)
                except OSError as e:
                    failed[info.key] = e
                else:
                    accepted.append(info)
        downloads = []
        with self._mirror_lock():
            wanted = []
            for info in accepted:
                try:
                    wanted.append((info, self._download_path(info.key)))
                except OSError as e:
                    failed[info.key] = e
            self._check_case([info.key for info, _ in wanted], failed)  # before any change
            self.mirrored.add(prefix)
            for path in self._files(prefix, failed):
                key = path.relative_to(self.mirror_root).as_posix()
                if key.endswith(suffixes) and key not in held:
                    try:
                        self._discard_copy(path)
                    except OSError as e:
                        failed[key] = e
            for info, dest in wanted:
                if info.key in failed:
                    continue
                try:
                    if mirror_etag(dest) == info.etag and dest.stat().st_size == info.size:
                        continue
                except (InputChanged, FileNotFoundError, UnicodeDecodeError):
                    pass  # Incomplete, evicted or corrupt: download it again.
                except OSError as e:
                    failed[info.key] = e
                    continue
                downloads.append((info, dest))
        for info, dest in downloads:
            try:
                self._download_listed(info, dest)
            except OSError as e:
                failed[info.key] = e
        try:
            result = self.local_path(prefix)
        except ValueError as e:
            failed[prefix] = OSError(str(e))
        except OSError as e:
            failed[prefix] = e
        if failed:
            raise LakeMirrorIncomplete(failed)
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
                self._download_path(info.key)
                staging = self.mirror_root.resolve()
                refuse_inside_git([staging], "the lake mirror")
                # Keep the temporary file independent of any rename of the destination directory.
                with NamedTemporaryFile(dir=staging, suffix=".part", delete=False) as out:
                    part = Path(out.name)
                    shutil.copyfileobj(body, out)
            self._publish_download(part, dest, info.etag)
        finally:
            if part is not None and part.parent == self.mirror_root.resolve():
                part.unlink(missing_ok=True)

    def _publish_download(self, part: Path, dest: Path, etag: str) -> None:
        # Downloads can run in parallel. Serialize publication across clients sharing this mirror.
        with self._mirror_lock():
            if part.parent != self.mirror_root.resolve():
                raise OSError("mirror root changed before publication")
            key = dest.relative_to(self.mirror_root).as_posix()
            self._download_path(key)
            self._check_case([key])
            dest = part.parent / self._relative_key_path(key)
            check_mirror_destinations(dest)
            with _publication_directories(part.parent, dest.parent) as (source_dir, target_dir):
                self._download_path(key)
                previous = _read_etag(dest, directory=target_dir)
                name = dest if target_dir is None else dest.name
                had_local_data = previous == _PENDING_ETAG
                if previous is None:
                    with suppress(FileNotFoundError):
                        held = os.stat(name, dir_fd=target_dir, follow_symlinks=False)
                        had_local_data = S_ISREG(held.st_mode)
                pending = _PENDING_ETAG if had_local_data else _PENDING_COPY
                _write_etag(dest, pending, directory=target_dir)
                try:
                    _check_directory(dest.parent, target_dir)
                    _replace_file(part, dest, source_dir=source_dir, target_dir=target_dir)
                except OSError:
                    _check_directory(dest.parent, target_dir)
                    if previous is not None:
                        _write_etag(dest, previous, directory=target_dir)
                    elif target_dir is None:
                        clear_etag(dest)
                    else:
                        with suppress(FileNotFoundError):
                            os.unlink(_sidecar(dest).name, dir_fd=target_dir)
                    raise
                _write_etag(dest, f"{etag}\n{uuid4().hex}".encode(), directory=target_dir)
                _check_directory(dest.parent, target_dir)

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
