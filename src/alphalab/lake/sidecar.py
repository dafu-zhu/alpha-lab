"""ETag sidecars of the lake mirror, read by ``LakeClient`` and ``FeatureStore`` by the same rules (no boto3 here).

``<file>.etag`` next to a mirror file records the S3 ETag of the object the file is a copy of. While
``LakeClient.mirror`` replaces a file, the sidecar records a pending mark instead:

- ``PENDING_ETAG`` for a copy (or for nothing there yet): until the new ETag is written the file equals no known S3
  object, so a download that failed or was interrupted leaves a copy that is downloaded again or dropped, never read.
- ``PENDING_ETAG sha1:<hex>`` for a local-only file, with the hash of its bytes: as long as the file still holds those
  bytes (its replacement failed), it is still that local-only file and is never deleted as a copy.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ETAG_ENCODING = "ascii"  # of the sidecars (S3 ETags are ASCII): the same bytes read alike in every locale
PENDING_ETAG = "download-pending"  # a sidecar's text while its file is being replaced: the ETag of no S3 object
_LOCAL = PENDING_ETAG + " sha1:"
_LOCAL_SIZE = len(_LOCAL) + 40  # bytes of a local-only file's pending mark, as written


def sidecar(path: Path) -> Path:
    """The ETag sidecar of mirror file ``path``."""
    return path.with_name(path.name + ".etag")


def has_sidecar(path: Path) -> bool:
    """``path`` has an ETag sidecar; ``OSError`` when that cannot be looked up (e.g. access denied). An explicit
    ``stat``: from Python 3.14 ``Path.exists`` and ``is_file`` return False then, taking the file for local-only."""
    try:
        sidecar(path).stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def recorded(side: Path) -> str | None:
    """What the sidecar ``side`` records; None when it cannot be read as ASCII text, or at all."""
    try:
        return side.read_text(encoding=ETAG_ENCODING).strip()
    except (OSError, UnicodeDecodeError):
        return None


def _local_mark(data: bytes) -> str:
    return _LOCAL + hashlib.sha1(data).hexdigest()


def is_copy(path: Path) -> bool:
    """``path`` is a mirror copy of an S3 object, or was being made one: it has a sidecar, other than the pending mark
    of a local-only file whose bytes it still holds. A copy may be deleted at any time; a local-only file never is. A
    sidecar that is not text counts as a copy's. ``OSError`` when it cannot tell (a local-only file's pending mark, or
    the file it marks, cannot be read)."""
    side = sidecar(path)
    try:
        if side.stat().st_size != _LOCAL_SIZE:
            return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    try:
        text = side.read_bytes().decode(ETAG_ENCODING).strip()
    except UnicodeDecodeError:
        return True
    if not text.startswith(_LOCAL):
        return True
    try:
        return text != _local_mark(path.read_bytes())
    except FileNotFoundError:  # nothing local left to keep
        return True


def is_unverified(path: Path) -> bool:
    """``path`` has a sidecar that vouches for it neither as a copy of a known S3 object nor as a local-only file: the
    sidecar cannot be read (as ASCII text, or at all, or even looked up), or it records the pending mark of a copy
    whose download did not finish, or of a file whose bytes cannot be read to tell. Such a file must not be read as
    any object."""
    try:
        if not has_sidecar(path):
            return False
    except OSError:  # cannot even tell whether it has one
        return True
    text = recorded(sidecar(path))
    if text is None:
        return True
    if not text.startswith(PENDING_ETAG):
        return False
    try:
        return is_copy(path)
    except OSError:
        return True


def pending_mark(path: Path) -> str:
    """What ``mirror`` records in ``path``'s sidecar before it replaces it: for a local-only file the pending mark with
    the hash of its bytes (a failed replacement leaves it local-only), else ``PENDING_ETAG``. ``OSError`` when a
    local-only file cannot be read: it is then not replaced."""
    try:
        if not is_copy(path):
            return _local_mark(path.read_bytes())
    except FileNotFoundError:
        pass
    return PENDING_ETAG
