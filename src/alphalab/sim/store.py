"""FeatureStore: BRAIN-named wide feature matrices for a date window, aligned and optionally back-adjusted.

Year files are cached as numpy 2-D arrays (NaN = null); windows are assembled by numpy indexing and the
polars frame is built once at the end.

Back-adjustment (``adjust="backadjusted"``) is anchored at a FIXED date, the store's last calendar session
("as of data end", like BRAIN's adjfactor): on day t, a per-share field (``PRICE_FIELDS``) is
``raw_t / adjfactor_t × adjfactor_anchor`` and a share count (``VOLUME_FIELDS``) is
``raw_t × _cumfacshr_t / _cumfacshr_anchor``. The anchor factor of a security is its last non-null factor on or
before the last calendar session (a security delisted earlier keeps its own last factor). A day's adjusted value
therefore does not depend on the window's end date, but it does depend on corporate actions after that day: price
and share LEVELS carry a look-ahead (a 2020 close is scaled by later splits; e.g. ``close < 5`` or a rank of close
can differ from what was knowable then), the same look-ahead BRAIN's back-adjusted data has. Ratios between days
with no action in between, returns and ``cap`` are unaffected. For the adjustment only, a null factor is carried
within the security: forward-filled across the window, then leading nulls take the next factor on or after them
(also after the window end); a security without any factor in or after the window is left unadjusted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import OrderedDict
from collections.abc import Collection, Iterable
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.lake.sidecar import ETAG_ENCODING, PENDING_ETAG, has_sidecar, is_copy, is_unverified

# back-adjusted classes: per-share amounts (÷ adjfactor_t × adjfactor_anchor) and share counts
# (× _cumfacshr_t / _cumfacshr_anchor); every other field (cap, returns, groups, factors) is never adjusted
PRICE_FIELDS = ("open", "high", "low", "close", "vwap", "_vwap_all", "dividend")
VOLUME_FIELDS = ("volume", "adv20", "sharesout")
RANKED_UNIVERSES = ("TOP3000", "TOP2000", "TOP1000", "TOP500", "TOP200")  # built under a UniverseRule
UNIVERSES = (*RANKED_UNIVERSES, "TOPSP500")  # TOPSP500: CRSP membership, valid through its meta's coverage_end
_YEAR_CACHE = 48
_WINDOW_CACHE = 6

log = logging.getLogger(__name__)


class _LRU(OrderedDict):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def lookup(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = make()
        self[key] = val
        if len(self) > self.size:
            self.popitem(last=False)
        return val


def _d64(d: date) -> np.datetime64:
    return np.datetime64(d, "D")


def _positions(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices into ascending ``dst`` for each ``src`` value, and a mask of those actually present."""
    if len(dst) == 0:
        return np.zeros(len(src), dtype=np.intp), np.zeros(len(src), dtype=bool)
    i = np.minimum(np.searchsorted(dst, src), len(dst) - 1)
    return i, dst[i] == src


def _ffill(a: np.ndarray) -> np.ndarray:
    idx = np.where(np.isnan(a), 0, np.arange(a.shape[0])[:, None])
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, axis=0)


def _fill_factor(f: np.ndarray) -> np.ndarray:
    """Forward-fill then back-fill leading nulls per column; all-null columns stay NaN."""
    return _ffill(_ffill(f)[::-1])[::-1]


def _touch(path: Path) -> None:
    """Mark a mirror file as just used (``LakeClient.prune`` drops the least recently used first)."""
    try:
        os.utime(path)
    except OSError:
        pass


_YEAR_FILE = re.compile(r"year=(\d{4})\.parquet")


def _etag_file(path: Path) -> Path:
    """The ETag sidecar ``LakeClient.mirror`` writes next to a downloaded file (``alphalab.lake.sidecar``: the rules
    both read it by)."""
    return path.with_name(path.name + ".etag")


class InputChanged(RuntimeError):
    """A file this store fingerprinted (``calendar_fingerprint``, ``universe_files``, ``year_files``) is missing or
    holds another object when it is read: its source changed after the fingerprint was taken."""


class UnreadableInput(RuntimeError):
    """A file a read or a fingerprint needs (a year file, the ETag sidecar of a mirror copy) is there but cannot be
    read, e.g. truncated; the message names it."""


def _read(name: str, read):
    """``read()`` of the file ``name``; a failure (a truncated or corrupt file) raises ``UnreadableInput`` naming it."""
    try:
        return read()
    except Exception as e:
        raise UnreadableInput(f"{name} cannot be read ({type(e).__name__}: {e})") from e


def _recorded_etag(side: Path) -> str:
    """The ETag the sidecar ``side`` records (``UnreadableInput`` when it cannot be read as ASCII text, whatever the
    locale, or at all)."""
    return _read(side.as_posix(), lambda: side.read_text(encoding=ETAG_ENCODING).strip())


def _has_sidecar(path: Path) -> bool:
    """``path`` has an ETag sidecar (``alphalab.lake.sidecar.has_sidecar``; ``UnreadableInput`` when that cannot be
    looked up, e.g. access denied, whatever the Python version's ``Path.exists`` makes of it)."""
    return _read(_etag_file(path).as_posix(), lambda: has_sidecar(path))


def _is_copy(path: Path) -> bool:
    """``path`` is a mirror copy (``alphalab.lake.sidecar.is_copy``), not a local-only file; ``UnreadableInput`` when
    that cannot be told."""
    return _read(_etag_file(path).as_posix(), lambda: is_copy(path))


def _is_unverified(path: Path) -> bool:
    """``path`` is a mirror file its sidecar does not vouch for (``alphalab.lake.sidecar.is_unverified``): the sidecar
    cannot be read, or records a copy's unfinished download. It holds no known object."""
    return path.is_file() and is_unverified(path)


def _pending_copy(path: Path) -> UnreadableInput:
    return UnreadableInput(f"{_etag_file(path).as_posix()} cannot be read (the mirror's download of this copy did not "
                           f"finish; a sync downloads it again)")


def _unverified_copy(path: Path) -> UnreadableInput:
    return UnreadableInput(f"{_etag_file(path).as_posix()} cannot be read (it does not vouch for its copy: unreadable, "
                           f"or the mirror's download did not finish; a sync downloads it again)")


def _fingerprint(path: Path) -> str:
    """The S3 ETag a mirror copy was downloaded with, else ``sha1:<hex>`` of the bytes (a local-only file, also one
    whose replacement by the mirror failed). A copy whose mirror download did not finish (``PENDING_ETAG`` recorded)
    holds no known object: ``UnreadableInput``."""
    if _has_sidecar(path):
        got = _recorded_etag(_etag_file(path))
        if not got.startswith(PENDING_ETAG):
            return got
        if _is_copy(path):
            raise _pending_copy(path)
    return "sha1:" + hashlib.sha1(path.read_bytes()).hexdigest()


def _local_years(d: Path) -> dict[int, Path]:
    if not d.is_dir():
        return {}
    return {int(m.group(1)): p for p in d.iterdir() if (m := _YEAR_FILE.fullmatch(p.name))}


class FeatureStore:
    def __init__(self, root: Path, client=None):
        """``root``: the ``alphalab`` directory of the local mirror. ``client`` (a ``LakeClient``, optional): a
        feature year file missing locally is downloaded on first use, and ``fields()`` includes the fields in S3."""
        self.root = Path(root)
        self._client = client
        self._s3_fields: set[str] | None = None
        self._s3_years: dict[str, dict[int, str]] | None = None  # field -> {year: S3 ETag} (year_files)
        self._years = _LRU(_YEAR_CACHE)  # (field, year) -> (dates, sec_ids, values, dtype) | None
        self._uyears = _LRU(32)  # (name, year) -> (dates, sec_ids) | None
        self._arrays = _LRU(_WINDOW_CACHE)  # (field, start, end) -> (ndarray, dtype)
        self._frames = _LRU(_WINDOW_CACHE)  # (kind, name, start, end, adjust) -> DataFrame
        self._meta = _LRU(32)  # (start, end) -> (sessions, sec_ids)
        self._calendar: np.ndarray | None = None
        self._memory: dict[str, pl.DataFrame] = {}  # universe name -> long (date, sec_id); see with_universes
        self._kinds: dict[str, str] = {}  # field -> "MATRIX" | "VECTOR" (from the year meta JSON)
        self._ykinds: dict[tuple[str, int], str | None] = {}  # (field, year) -> kind of its year file's columns
        self._urules: dict[tuple[str, int], dict | None] = {}  # (name, year) -> meta "rule" of the universe file
        self._pins: dict[str, str] = {}  # path under root -> the fingerprint reported for it; reads must match
        self._unverified: dict[str, str] = {}  # universe file under root -> why sync could not update its copy

    @classmethod
    def from_env(cls) -> FeatureStore:
        from alphalab.lake.client import LakeClient

        client = LakeClient.from_env()
        return cls(client.local_path("alphalab"), client)

    def with_universes(self, universes: dict[str, pl.DataFrame]) -> FeatureStore:
        """A view of this store whose universes ``universes`` (name -> long ``date``, ``sec_id`` membership) are
        served from memory instead of ``universe/`` files; other names still come from files.

        The view's ``universe()`` and its window columns (``columns()`` and every frame's columns, which follow
        TOP3000) use them. It shares this store's feature year cache; window caches are its own.
        """
        memory = dict(self._memory)
        for name, df in universes.items():
            key = name.upper()
            if key not in UNIVERSES:
                raise KeyError(f"unknown universe {name!r}; valid: {', '.join(UNIVERSES)}")
            memory[key] = df.select(pl.col("date").cast(pl.Date), pl.col("sec_id").cast(pl.Int64))
        view = FeatureStore(self.root, self._client)
        view._s3_fields, view._s3_years = self._s3_fields, self._s3_years
        view._years, view._calendar, view._memory = self._years, self._calendar, memory
        view._kinds, view._ykinds, view._pins = self._kinds, self._ykinds, self._pins
        view._unverified = self._unverified
        return view

    def fields(self) -> set[str]:
        d = self.root / "features"
        local = {p.name for p in d.iterdir() if p.is_dir()} if d.exists() else set()
        if self._client is not None and self._s3_fields is None:
            self._s3_fields = set(self._client.list_dirs("alphalab/features/"))
        return local | (self._s3_fields or set())

    def _listed(self, field: str, name: str) -> str | None:
        """The ETag this store's S3 listing holds for ``features/<field>/<name>`` (None: no listing, not in S3)."""
        m = _YEAR_FILE.fullmatch(name)
        return (self._s3_years or {}).get(field, {}).get(int(m.group(1))) if m else None

    def _gone(self, field: str, name: str, path: Path) -> bool:
        """``path`` is a mirror copy (``_is_copy``) of a year file missing from this store's S3 listing: its object
        was deleted. A local-only file (no ETag recorded, or one whose replacement failed) is not a copy and stays."""
        return (self._s3_years is not None and _YEAR_FILE.fullmatch(name) is not None
                and self._listed(field, name) is None and path.is_file() and _has_sidecar(path) and _is_copy(path))

    @staticmethod
    def _drop_copy(path: Path, why: str) -> None:
        """Delete the mirror copy ``path`` and its sidecar; one that cannot be deleted (e.g. held open by another
        process) is not read either: ``UnreadableInput``."""
        log.info("dropping mirror copy %s: %s", path, why)
        try:
            path.unlink(missing_ok=True)
            _etag_file(path).unlink(missing_ok=True)
        except OSError as e:
            raise UnreadableInput(f"{path.as_posix()} cannot be read: {why}, and its copy could not be dropped "
                                  f"({type(e).__name__}: {e})") from e

    @staticmethod
    def _copy_of_other(path: Path, etag: str | None) -> bool:
        """``path`` is a mirror copy (``_is_copy``) of an object other than ``etag``."""
        return (etag is not None and path.exists() and _has_sidecar(path) and _recorded_etag(_etag_file(path)) != etag
                and _is_copy(path))

    def _pin(self, rel: str, fp: str) -> str:
        """Record ``fp`` as the fingerprint of ``rel``; a new or different one drops what this store cached, which may
        have been read from another object."""
        if self._pins.get(rel) != fp:
            self._pins[rel] = fp
            self._forget()
        return fp

    def _forget(self) -> None:
        """Drop every cached read (calendar, universes, feature years and windows)."""
        self._calendar = None
        for cache in (self._uyears, self._urules, self._meta, self._years, self._ykinds, self._arrays, self._frames):
            cache.clear()

    def _check_pin(self, rel: str, path: Path) -> None:
        """Raise ``InputChanged`` unless ``path`` (``rel`` under the root) holds the object fingerprinted for it, when
        one was."""
        want = self._pins.get(rel)
        if want is None:
            return
        got = _fingerprint(path) if path.is_file() else None
        if got != want:
            now = "is gone" if got is None else f"now holds {got}"
            raise InputChanged(f"{rel} was fingerprinted as {want} but {now}: its source changed after the "
                               f"fingerprint was taken; load the snapshot again")

    def _file(self, field: str, name: str) -> Path:
        """Local path of ``features/<field>/<name>``, downloaded (with its year meta) when missing and a client is
        set; touched as used. The object read is the one fingerprinted for it (``year_files``) or, without one, the
        one the S3 listing holds (``sync``): a mirror copy of another object is downloaded again first, a mirror copy
        of an object the listing no longer holds is dropped (the year is missing), and a file that still differs
        from its fingerprint raises ``InputChanged``. A copy its sidecar does not vouch for (the sidecar cannot be
        read or looked up, or records a download that did not finish) is never read, listing or pin taken or not: it
        is downloaded again (or dropped when S3 no longer holds it), then checked against its fingerprint. A download
        that fails, here or for a missing file, raises ``UnreadableInput`` naming the file, as does an unvouched copy
        without a client."""
        rel = f"features/{field}/{name}"
        path = self.root / rel
        if not (unvouched := _is_unverified(path)):  # an unvouched copy is compared with nothing: the mirror repairs it
            if self._copy_of_other(path, self._pins.get(rel) or self._listed(field, name)):
                self._drop_copy(path, "S3 holds another object")
            elif self._gone(field, name, path):
                self._drop_copy(path, "its S3 object was deleted")
        if self._client is not None and (unvouched or not path.exists()):
            try:
                self._client.mirror(f"alphalab/features/{field}/{name.split('.', 1)[0]}.")
            except Exception as e:  # a copy it could not replace or drop, an S3 error, a refused key: not read
                raise UnreadableInput(f"{rel} could not be brought up to date with S3 ({type(e).__name__}: {e})") from e
        if _is_unverified(path):
            raise _unverified_copy(path)
        self._check_pin(rel, path)
        if path.exists():
            _touch(path)
        return path

    # --- internals ---
    def _cal(self) -> np.ndarray:
        if self._calendar is None:
            path = self.root / "master" / "calendar.parquet"
            self._check_pin("master/calendar.parquet", path)
            cal = pl.read_parquet(path, columns=["date"])["date"]
            self._calendar = np.unique(cal.to_numpy())
        return self._calendar

    def _sessions(self, start: date, end: date) -> np.ndarray:
        c = self._cal()
        return c[(c >= _d64(start)) & (c <= _d64(end))]

    def _session_years(self, start: date, end: date) -> list[int]:
        """The years holding a session of [start, end], ascending: the only years a read of the window opens (a year
        of the window without a session, before or after the calendar, is never read)."""
        days = self._sessions(start, end)
        return sorted({int(y) + 1970 for y in np.unique(days.astype("datetime64[Y]").astype(np.int64))})

    def _year(self, field: str, year: int):
        def make():
            path = self._file(field, f"year={year}.parquet")
            if not path.exists():
                return None
            df = _read(f"features/{field}/{path.name}", lambda: pl.read_parquet(path))
            sec = np.array(df.columns[1:], dtype=np.int64)
            dtype = df.schema[df.columns[1]] if len(sec) else pl.Float64
            vals = df.select(pl.exclude("date")).to_numpy(order="fortran").astype(np.float64, copy=False)
            return df["date"].to_numpy(), sec, vals, dtype

        return self._years.lookup((field, year), make)

    def _uyear(self, name: str, year: int):
        def make():
            if name in self._memory:
                df = self._memory[name].filter(pl.col("date").dt.year() == year)
                if df.is_empty():
                    return None
            else:
                rel = f"universe/{name.lower()}/year={year}.parquet"
                p = self.root / rel
                self._check_unverified(name, year)
                self._check_pin(rel, p)
                if not p.exists():
                    return None
                df = _read(rel, lambda: pl.read_parquet(p, columns=["date", "sec_id"]))
            return df["date"].to_numpy(), df["sec_id"].to_numpy().astype(np.int64)

        return self._uyears.lookup((name, year), make)

    def _uyear_or_previous(self, name: str, year: int):
        """``_uyear`` of a file-backed universe, except that a missing ``year`` file is replaced by the previous
        year's list: the members on that file's last session, held on every calendar session of ``year`` (logged
        as a warning). ``ValueError`` when the previous year's file is missing or empty too."""
        u = self._uyear(name, year)
        if u is not None:
            return u

        def make():
            prev = self._uyear(name, year - 1)
            if prev is None or not len(prev[0]):
                raise ValueError(f"universe {name} has no member list for {year}, nor one for {year - 1} to use")
            last = prev[0].max()
            secs = np.unique(prev[1][prev[0] == last])
            cal = self._cal()
            days = cal[(cal >= _d64(date(year, 1, 1))) & (cal <= _d64(date(year, 12, 31)))]
            log.warning(
                "universe %s has no member list for %d: using the %d members of its last %d session (%s) instead",
                name, year, len(secs), year - 1, last.astype("datetime64[D]").astype(object),
            )
            return np.repeat(days, len(secs)), np.tile(secs, len(days))

        return self._uyears.lookup((name, year, "previous"), make)

    def _after(self, field: str, end: date, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per column of ``cols``: the first and the last non-null ``field`` value on the sessions after ``end``
        through the calendar's last session (NaN where there is none)."""
        cal = self._cal()
        cal_end = cal[-1] if len(cal) else _d64(end)
        first, last = np.full(len(cols), np.nan), np.full(len(cols), np.nan)
        for y in range(end.year, cal_end.astype(object).year + 1):
            yr = self._year(field, y)
            if yr is None:
                continue
            dates, sec, vals, _ = yr
            rows = np.flatnonzero((dates > _d64(end)) & (dates <= cal_end))
            ci, cok = _positions(sec, cols)
            csel = np.flatnonzero(cok)
            if not len(rows) or not len(csel):
                continue
            ok = ~np.isnan(vals[np.ix_(rows, csel)])
            has, k = ok.any(axis=0), np.arange(len(csel))
            fv = vals[rows[ok.argmax(axis=0)], csel]
            lv = vals[rows[len(rows) - 1 - ok[::-1].argmax(axis=0)], csel]
            tgt = ci[csel]
            new = has & np.isnan(first[tgt])  # years ascend: keep the earliest first value
            first[tgt[new]] = fv[k[new]]
            last[tgt[has]] = lv[k[has]]  # later years overwrite: the latest last value
        return first, last

    def _adjustment(self, field: str, start: date, end: date) -> np.ndarray:
        """Multiplier of ``field``'s raw window values in back-adjusted mode (see the module docstring): anchor =
        the last non-null factor through the calendar's last session; window factors filled for adjustment only."""
        is_price = field in PRICE_FIELDS
        name = "adjfactor" if is_price else "_cumfacshr"
        cols = self._window(start, end)[1]
        win = self._array(name, start, end)[0]
        first_after, last_after = self._after(name, end, cols)
        f = _fill_factor(np.vstack([win, first_after[None, :]]))  # leading nulls may take a later factor
        anchor = np.where(np.isnan(last_after), f[-2] if len(win) else last_after, last_after)
        f = f[:-1]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = anchor / f if is_price else f / anchor
        return np.where(np.isfinite(ratio), ratio, 1.0)  # no factor in or after the window -> unadjusted

    def _window(self, start: date, end: date):
        def make():
            sessions = self._sessions(start, end)
            ids = [np.empty(0, np.int64)]
            for y in self._session_years(start, end):
                u = self._uyear("TOP3000", y)
                if u is not None:
                    ids.append(u[1][np.isin(u[0], sessions)])  # members on a session of the window
            return sessions, np.unique(np.concatenate(ids))

        return self._meta.lookup((start, end), make)

    def _array(self, field: str, start: date, end: date) -> tuple[np.ndarray, pl.DataType]:
        sessions, cols = self._window(start, end)

        def make():
            out = np.full((len(sessions), len(cols)), np.nan)
            dtype = None
            for y in self._session_years(start, end):
                yr = self._year(field, y)
                if yr is None:
                    continue
                dates, sec, vals, dt = yr
                dtype = dtype or dt
                ri, rok = _positions(dates, sessions)
                ci, cok = _positions(sec, cols)
                rsel, csel = np.flatnonzero(rok), np.flatnonzero(cok)
                if len(rsel) and len(csel):
                    out[np.ix_(ri[rsel], ci[csel])] = vals[np.ix_(rsel, csel)]
            return out, dtype or pl.Float64

        return self._arrays.lookup((field, start, end), make)

    def _frame(self, arr: np.ndarray, start: date, end: date, dtype) -> pl.DataFrame:
        sessions, cols = self._window(start, end)
        names = [str(c) for c in cols]
        date_s = pl.Series("date", sessions)
        if arr.shape[1] == 0:
            return pl.DataFrame([date_s])
        if dtype == pl.Boolean:
            body = pl.DataFrame(arr, schema=names, orient="row")
        else:
            body = pl.DataFrame(arr, schema=names, orient="row", nan_to_null=True)
            if dtype != pl.Float64:
                body = body.cast(dtype)
        return body.insert_column(0, date_s)

    # --- public ---
    def sessions(self, start: date, end: date) -> np.ndarray:
        """Master-calendar sessions in [start, end], ascending ``datetime64[D]`` (the rows of every frame)."""
        return self._sessions(start, end).copy()

    def columns(self, start: date, end: date) -> list[str]:
        return [str(c) for c in self._window(start, end)[1]]

    # --- what a read uses: the files behind the calendar, a universe and a field, with fingerprints ---
    def sync(self, universes: Iterable[str] = ("TOP3000",)) -> None:
        """Forget every fingerprint taken and everything this store cached. With a lake client, first bring the
        mirror's calendar and the member files of ``universes`` up to date with S3 (``LakeClient.mirror`` downloads
        what is missing or whose ETag changed) and take a fresh S3 listing of the feature year files (from here on
        every feature read is of the listed object, ``_file``). A member file whose copy the mirror could not bring up
        to date (``LakeMirrorIncomplete``, e.g. a locked file) is recorded as unverified: ``universe_files`` and every
        read of its year raise ``UnreadableInput`` instead of using the copy; the other years stay usable. A calendar
        that cannot be brought up to date raises."""
        keys = [name.upper() for name in universes]
        if bad := [k for k in keys if k not in UNIVERSES]:
            raise KeyError(f"unknown universe(s) {', '.join(bad)}; valid: {', '.join(UNIVERSES)}")
        self._pins.clear()
        self._unverified.clear()
        self._forget()
        if self._client is None:
            return
        from alphalab.lake.client import LakeMirrorIncomplete

        self._client.mirror("alphalab/master/calendar.parquet")
        for key in keys:
            try:
                self._client.mirror(f"alphalab/universe/{key.lower()}/")
            except LakeMirrorIncomplete as e:
                for k, why in e.failed.items():
                    self._unverified[k.removeprefix("alphalab/")] = why
                log.warning("universe %s: %s", key, e)
        self._forget()
        self._s3_years = None
        self._s3_year_etags()

    def _check_unverified(self, name: str, year: int) -> None:
        """``UnreadableInput`` when ``sync`` could not bring universe ``name``'s ``year`` member file or its meta JSON
        up to date with S3: the copy may be stale or have lost its ETag sidecar."""
        for suffix in ("parquet", "meta.json"):
            rel = f"universe/{name.lower()}/year={year}.{suffix}"
            if (why := self._unverified.get(rel)) is not None:
                raise UnreadableInput(f"{rel} could not be brought up to date with S3 ({why})")

    def calendar_fingerprint(self) -> str:
        """Fingerprint of the master calendar file (its S3 ETag, or a hash of a local-only file). A later read of the
        calendar by this store must find it unchanged (``InputChanged``)."""
        return self._pin("master/calendar.parquet", _fingerprint(self.root / "master" / "calendar.parquet"))

    def universe_files(self, name: str, rule=None, years: Collection[int] | None = None) -> dict[int, str]:
        """Universe ``name``'s member files in the mirror (``sync`` updates them from S3) of the years in ``years``
        (default: every year held): year -> fingerprint (S3 ETag, or a hash of a local-only file), ascending; later
        reads by this store must find them unchanged (``InputChanged``). Only those years' files and ETag sidecars
        are read (one that cannot be read, or a copy ``sync`` could not bring up to date: ``UnreadableInput``).
        ``rule``: as for ``universe``, every year file of a ranked universe in ``years`` must record it, else
        ``ValueError``."""
        key = name.upper()
        if key not in UNIVERSES:
            raise KeyError(f"unknown universe {name!r}; valid: {', '.join(UNIVERSES)}")
        paths = _local_years(self.root / "universe" / key.lower())
        for y in sorted(set(paths) if years is None else set(years)):
            self._check_unverified(key, y)
        out = {y: self._pin(f"universe/{key.lower()}/{paths[y].name}", _fingerprint(paths[y]))
               for y in sorted(paths) if years is None or y in years}
        span = years if years is not None else range(min(paths), max(paths) + 1) if paths else range(0)
        if len(span) and rule is not None and key in RANKED_UNIVERSES:
            self._check_rule(key, span, rule)
        return out

    def _s3_year_etags(self) -> dict[str, dict[int, str]]:
        """field -> {year: ETag} of the feature year files in S3: one listing of ``features/`` per store (``sync``
        takes a fresh one). Taking it drops the feature data cached so far, which may have come from stale mirror
        copies; reads after it are checked against it (``_file``)."""
        if self._s3_years is None:
            out: dict[str, dict[int, str]] = {}
            for info in self._client.list_keys("alphalab/features/"):
                parts = info.key.split("/")
                if len(parts) == 4 and (m := _YEAR_FILE.fullmatch(parts[3])):
                    out.setdefault(parts[2], {})[int(m.group(1))] = info.etag
            self._s3_years = out
            for cache in (self._years, self._ykinds, self._arrays, self._frames):
                cache.clear()
        return self._s3_years

    def year_files(self, field: str, years: Collection[int] | None = None) -> dict[int, str]:
        """``field``'s year files of the years in ``years`` (default: every year held), as ``load`` reads them: year
        -> fingerprint, ascending. Only those years' files and ETag sidecars are read (a sidecar that cannot be read or
        looked up: ``UnreadableInput``).

        Without a lake client, the local files: a mirror copy is fingerprinted by the S3 ETag it was downloaded with,
        a local-only file (no ETag recorded) by a hash of its bytes. With a client (S3 listing taken on first use),
        also every year only in S3, and a stale mirror copy counts as the listed object, by its listed ETag: ``load``
        downloads it again before reading it (``_file``). A mirror copy of an object the listing no longer holds
        (deleted in S3) is dropped, not counted. A local-only file is read in preference to S3's.

        Every later read of these years by this store is of exactly these objects: one that changed since (in S3
        before its first download, or locally) raises ``InputChanged`` instead of being read.
        """
        remote = self._s3_year_etags().get(field, {}) if self._client is not None else {}
        out: dict[int, str] = {}
        for year, path in _local_years(self.root / "features" / field).items():
            if years is not None and year not in years:
                continue
            if self._gone(field, path.name, path):
                self._drop_copy(path, "its S3 object was deleted")
                continue
            out[year] = remote[year] if self._copy_of_other(path, remote.get(year)) else _fingerprint(path)
        for year, etag in remote.items():
            if years is None or year in years:
                out.setdefault(year, etag)
        return {y: self._pin(f"features/{field}/year={y}.parquet", out[y]) for y in sorted(out)}

    def session_years(self, start: date, end: date) -> list[int]:
        """The years holding a calendar session of [start, end], ascending: the only years a read of the window opens
        (``load``, ``universe``, ``check_years``)."""
        return self._session_years(start, end)

    def check_years(self, field: str, start: date, end: date) -> None:
        """Open every year file of ``field`` that a read of [start, end] opens (``session_years``) as that read does,
        so a file that cannot be read raises ``UnreadableInput`` here rather than in a run (one that changed since its
        fingerprint: ``InputChanged``). A missing year file is not an error here (``year_files`` shows it)."""
        for year in self._session_years(start, end):
            if self._year_kind(field, year) == "VECTOR":  # read per call by load_vector, not into the year cache
                path = self._file(field, f"year={year}.parquet")
                _read(f"features/{field}/{path.name}", lambda: pl.read_parquet(path))
            else:
                self._year(field, year)

    def last_valued(self, field: str, start: date, end: date) -> date | None:
        """The last calendar session in [start, end] on which ``field``'s year files hold a value for any security,
        whatever the universes hold (``load`` only has columns for TOP3000 members); a row dated off the calendar
        does not count. None when there is none."""
        days = self._sessions(start, end)
        if not len(days):
            return None
        for year in reversed(self._session_years(start, end)):  # latest year first: one file each
            yr = self._year(field, year)
            if yr is None:
                continue
            dates, _, vals, _ = yr
            ok = np.isin(dates.astype("datetime64[D]"), days) & ~np.isnan(vals).all(axis=1)
            if ok.any():
                return dates[np.flatnonzero(ok)[-1]].astype("datetime64[D]").item()
        return None

    def kind(self, field: str, start: date | None = None, end: date | None = None) -> Literal["MATRIX", "VECTOR"]:
        """The field's kind. On a window [start, end] (as ``load`` and the engine ask): read from the year files the
        window reads (the objects ``year_files`` fingerprints, ``_file``), VECTOR when the first one holding a
        security has list columns, else MATRIX; so a meta JSON, or a year outside the window, never decides it.
        Without a window: the ``kind`` recorded in the field's year meta JSON (first year file found); MATRIX when
        absent."""
        if start is not None and end is not None:
            for year in self._session_years(start, end):
                if (got := self._year_kind(field, year)) is not None:
                    return got  # type: ignore[return-value]
            return "MATRIX"
        if field not in self._kinds:
            kind = "MATRIX"
            metas = sorted((self.root / "features" / field).glob("year=*.meta.json"))
            if not metas and self._client is not None:
                keys = sorted(k.key for k in self._client.list_keys(f"alphalab/features/{field}/")
                              if k.key.endswith(".meta.json"))
                if keys:
                    self._client.mirror(keys[0])
                    metas = [self._client.local_path(keys[0])]
            for meta in metas:
                kind = json.loads(meta.read_text()).get("kind", "MATRIX")
                break
            self._kinds[field] = kind
        return self._kinds[field]  # type: ignore[return-value]

    def _year_kind(self, field: str, year: int) -> str | None:
        """VECTOR or MATRIX from the column types of ``field``'s ``year`` file; None without a file or a security."""
        if (field, year) not in self._ykinds:
            path = self._file(field, f"year={year}.parquet")
            schema = (_read(f"features/{field}/{path.name}", lambda: pl.read_parquet_schema(path)) if path.exists()
                      else {})
            types = [t for c, t in schema.items() if c != "date"]
            self._ykinds[(field, year)] = (None if not types else
                                           "VECTOR" if isinstance(types[0], pl.List) else "MATRIX")
        return self._ykinds[(field, year)]

    def load_vector(self, field: str, start: date, end: date) -> pl.DataFrame:
        """A VECTOR field on the window: ``load``'s rows and columns, each cell a ``List(Float64)`` (null where the
        year file, session or security is missing). Read per call, not cached."""
        if field not in self.fields():
            raise KeyError(f"unknown field {field!r}")
        sessions, cols = self._window(start, end)
        names = [str(c) for c in cols]
        lst = pl.List(pl.Float64)
        parts = []
        for y in self._session_years(start, end):
            path = self._file(field, f"year={y}.parquet")
            if not path.exists():
                continue
            have = set(pl.read_parquet_schema(path))
            df = pl.read_parquet(path, columns=["date", *[n for n in names if n in have]])
            df = df.filter(pl.col("date").is_in(sessions.tolist()))
            parts.append(df.select(
                "date", *[pl.col(n).cast(lst) if n in have else pl.lit(None, dtype=lst).alias(n) for n in names]
            ))
        base = pl.DataFrame({"date": sessions})
        if not parts:
            return base.with_columns(*[pl.lit(None, dtype=lst).alias(n) for n in names])
        return base.join(pl.concat(parts), on="date", how="left").select("date", *names)

    def load(
        self,
        field: str,
        start: date,
        end: date,
        adjust: Literal["raw", "backadjusted"] = "raw",
    ) -> pl.DataFrame:
        if adjust not in ("raw", "backadjusted"):
            raise ValueError(f"adjust must be 'raw' or 'backadjusted', got {adjust!r}")
        if field not in self.fields():
            raise KeyError(f"unknown field {field!r}")
        if self.kind(field, start, end) == "VECTOR":
            raise TypeError(f"{field!r} is a VECTOR field: use load_vector (or wrap it in vec_avg / vec_sum)")
        if field not in PRICE_FIELDS and field not in VOLUME_FIELDS:
            adjust = "raw"

        def make():
            arr, dtype = self._array(field, start, end)
            if adjust == "backadjusted":
                arr = arr * self._adjustment(field, start, end)
            return self._frame(arr, start, end, dtype)

        return self._frames.lookup(("f", field, start, end, adjust), make)

    def _check_rule(self, key: str, years, rule) -> None:
        """Raise unless every ``universe/<key>/year=Y`` file of ``years`` records ``rule`` in its meta JSON."""
        from alphalab.build.universe import rule_meta

        want = rule_meta(rule)
        for y in years:
            d = self.root / "universe" / key.lower()
            if not (d / f"year={y}.parquet").exists():
                continue
            if (key, y) not in self._urules:
                meta = d / f"year={y}.meta.json"
                self._urules[(key, y)] = json.loads(meta.read_text()).get("rule") if meta.exists() else None
            got = self._urules[(key, y)]
            if isinstance(got, dict) and "buffer" not in got:
                got = {**got, "buffer": 0.0}  # files built before the stay-in buffer existed
            if got != want:
                built = "has no recorded rule (no meta JSON)" if got is None else f"was built with rule {got}"
                raise ValueError(
                    f"universe {key} year={y} ({d / f'year={y}.parquet'}) {built}, but the conventions expect "
                    f"{want}; rebuild the universes with `alab build universe` (it uses configs/sim_conventions.yaml)"
                )

    def _check_coverage(self, key: str, end: date) -> None:
        """Raise unless the ``coverage_end`` recorded for ``universe/<key>`` is on or after ``end``, the window's last
        session (a window past the source's coverage would silently hold no members). It is read from the meta JSON
        of ``end``'s year or, when that year's member list is missing (``_uyear_or_previous`` then uses the previous
        year's), of the previous year: every year's meta records the same archive-wide ``coverage_end``."""
        d = self.root / "universe" / key.lower()
        year = end.year if (d / f"year={end.year}.parquet").is_file() else end.year - 1
        meta = d / f"year={year}.meta.json"
        cover = json.loads(meta.read_text()).get("coverage_end") if meta.is_file() else None
        if cover is None or date.fromisoformat(cover) < end:
            known = f"its source covers through {cover}" if cover else f"there is no {meta.name} with a coverage_end"
            raise ValueError(f"universe {key} has no membership for a window whose last session is {end}: {known}")

    def universe(self, name: str, start: date, end: date, rule=None) -> pl.DataFrame:
        """Boolean membership mask of universe ``name`` on the window (frame layout as ``load``).

        ``rule`` (a ``UniverseRule``; the engine passes ``conv.universe_rule``): a file-backed ranked universe
        (``RANKED_UNIVERSES``) must record exactly this rule in the year meta JSON of each year with a session in the
        window, else ``ValueError`` (no check when None). A file-backed TOPSP500 is not ranked: instead the window's
        last session (not ``end``, which may fall after it) must be on or before its meta's ``coverage_end``, else
        ``ValueError``. Universes served from memory (``with_universes``) are exempt from both. Membership, like every
        read of a window, opens only the years with a session in it. A file-backed TOPSP500 such year whose file is
        missing takes the previous year's list (its last session's members) with a logged warning; ``ValueError`` if
        the previous year's file is missing too.

        The columns include securities in TOP3000 on at least one session of the window. A TOPSP500 member that
        never appears in TOP3000 during the window is omitted from the mask.
        """
        key = name.upper()
        if key not in UNIVERSES:
            raise KeyError(f"unknown universe {name!r}; valid: {', '.join(UNIVERSES)}")
        fallback = key not in self._memory and key not in RANKED_UNIVERSES
        if fallback:
            if len(days := self._sessions(start, end)):
                self._check_coverage(key, days[-1].item())
        elif key not in self._memory and rule is not None:
            self._check_rule(key, self._session_years(start, end), rule)

        def make():
            sessions, cols = self._window(start, end)
            mask = np.zeros((len(sessions), len(cols)), dtype=bool)
            for y in self._session_years(start, end):
                u = self._uyear_or_previous(key, y) if fallback else self._uyear(key, y)
                if u is None:
                    continue
                ri, rok = _positions(u[0], sessions)
                ci, cok = _positions(u[1], cols)
                ok = rok & cok
                mask[ri[ok], ci[ok]] = True
            return self._frame(mask, start, end, pl.Boolean)

        return self._frames.lookup(("u", key, start, end, ""), make)
