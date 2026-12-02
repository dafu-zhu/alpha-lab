"""Thin boto3 client for the Hetzner S3 data lake.

Reads are allowed everywhere; writes are restricted to the ``alphalab/`` prefix.
Raw lake files are mirrored byte-for-byte to ``$LOCAL_STORAGE_PATH/lake/<key>``; ``<file>.etag`` next to a mirror
file records the S3 ETag it matches (``mirror`` skips files whose sidecar and size match the listing). Uploading
the mirror file itself records the new object's ETag; a builder about to rewrite a mirror file drops its sidecar
first (``clear_etag``), so an interrupted build is downloaded again rather than trusted.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import boto3
from dotenv import load_dotenv
from botocore.exceptions import ClientError

DEFAULT_BUCKET = "qr-data-2026"
DEFAULT_PROFILE = "hetzner-fsn1"
DEFAULT_ENDPOINT = "https://fsn1.your-objectstorage.com"
WRITE_PREFIX = "alphalab/"


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".etag")


def clear_etag(path: Path) -> None:
    """Drop the ETag sidecar of mirror file ``path`` (call before rewriting it locally)."""
    _sidecar(Path(path)).unlink(missing_ok=True)


class LakeWriteError(Exception):
    """Raised on a write outside the ``alphalab/`` prefix."""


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

    def mirror(self, prefix: str, suffixes: tuple[str, ...] = (".parquet", ".json")) -> Path:
        for info in self.list_keys(prefix):
            if not info.key.endswith(suffixes):
                continue
            dest = self.local_path(info.key)
            sidecar = _sidecar(dest)
            if (
                dest.exists()
                and sidecar.exists()
                and sidecar.read_text().strip() == info.etag
                and dest.stat().st_size == info.size
            ):
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            sidecar.unlink(missing_ok=True)
            self._s3.download_file(self.bucket, info.key, str(dest))
            sidecar.write_text(info.etag)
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
        _sidecar(self.local_path(key)).write_text(etag)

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
