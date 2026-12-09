"""FeatureStore: BRAIN-named wide feature matrices for a date window, aligned and optionally back-adjusted.

Year files are cached as numpy 2-D arrays (NaN = null); windows are assembled by numpy indexing and the
polars frame is built once at the end. A ``lean`` store (a search snapshot's) caches the windows only: not the year
files and member lists they come from, nor a frame's array beside the frame.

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
from contextlib import contextmanager
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.lake.client import InputChanged, LakeMirrorIncomplete, mirror_version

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

    def lookup(self, key, make, keep: bool = True):
        """The cached value of ``key``, else ``make()``, kept for later lookups only when ``keep``."""
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = make()
        if keep:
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
_UNIVERSE_YEAR_INPUT = re.compile(r"year=(\d{4})\.(?:parquet|meta\.json)(?:\.etag)?")


def _etag_file(path: Path) -> Path:
    """The ETag sidecar ``LakeClient.mirror`` writes next to a downloaded file."""
    return path.with_name(path.name + ".etag")


class UnreadableInput(RuntimeError):
    """A file a read or a fingerprint needs (a year file, the ETag sidecar of a mirror copy) is there but cannot be
    read, e.g. truncated or not text; the message names it."""


def _read(name: str, read):
    """``read()`` of the file ``name``; a failure (a truncated or corrupt file) raises ``UnreadableInput`` naming it.
    ``InputChanged`` and a missing file pass through: the caller tells a changed or vanished input."""
    try:
        return read()
    except (InputChanged, UnreadableInput, FileNotFoundError):
        raise
    except Exception as e:
        raise UnreadableInput(f"{name} cannot be read ({type(e).__name__}: {e})") from e


def _matrix(df: pl.DataFrame):
    """A MATRIX year file's frame as the simulator holds it: its dates, security ids (the column names after
    ``date``), values as float64 and their dtype. Raises on a frame it cannot decode: list or array columns (a VECTOR
    file; ``load`` refuses a window whose first file is one, and numpy would turn one-value lists in a later file into
    numbers), a security column whose name is not an integer, values that are not numbers, no ``date`` column."""
    nested = [c for c, t in df.schema.items() if c != "date" and isinstance(t, (pl.List, pl.Array))]
    if nested:
        raise ValueError(f"{len(nested)} list column(s), e.g. {nested[0]!r}: a VECTOR file, not a matrix")
    sec = np.array(df.columns[1:], dtype=np.int64)
    dtype = df.schema[df.columns[1]] if len(sec) else pl.Float64
    vals = df.select(pl.exclude("date")).to_numpy(order="fortran").astype(np.float64, copy=False)
    return df["date"].to_numpy(), sec, vals, dtype


def _version(path: Path) -> tuple[str, str] | None:
    """``mirror_version`` of ``path``; a sidecar that cannot be read raises ``UnreadableInput`` naming it."""
    try:
        return mirror_version(path)
    except (OSError, UnicodeDecodeError) as e:
        raise UnreadableInput(f"{_etag_file(path).as_posix()} cannot be read ({type(e).__name__}: {e})") from e


def _etag(path: Path) -> str | None:
    """The cached S3 ETag of ``path`` (``mirror_etag``), by ``_version``'s rules."""
    version = _version(path)
    return version[0] if version is not None else None


def _fingerprint(path: Path) -> str:
    """The S3 ETag a mirror copy was downloaded with, else ``sha1:<hex>`` of the bytes (a local-only file). A sidecar
    that is not text raises ``UnreadableInput`` naming it."""
    if (etag := _etag(path)) is not None:
        return etag
    with path.open("rb") as source:
        return "sha1:" + hashlib.file_digest(source, "sha1").hexdigest()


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
        self._derived = _LRU(_WINDOW_CACHE)  # what the simulator computes once per window (``derived``)
        self._calendar: np.ndarray | None = None
        self._pinned_calendar: np.ndarray | None = None
        self._memory: dict[str, pl.DataFrame] = {}  # universe name -> long (date, sec_id); see with_universes
        self._kinds: dict[str, str] = {}  # field -> "MATRIX" | "VECTOR" (from the year meta JSON)
        self._ykinds: dict[tuple[str, int], str | None] = {}  # (field, year) -> kind of its year file's columns
        self._urules: dict[tuple[str, int], dict | None] = {}  # (name, year) -> meta "rule" of the universe file
        self._pins: dict[str, str] = {}  # path under root -> the fingerprint reported for it; reads must match
        self._unverified: dict[str, str] = {}  # universe input -> failure refreshing it from S3
        # lean: cache each window (its arrays, frames and masks) but not the year files and member lists a window is
        # assembled from, nor a frame's array beside the frame: a search snapshot's store, which reads one window
        # again and again. Off: those are kept too, for callers that assemble many windows (calibration's views).
        self.lean = False

    @classmethod
    def from_env(cls) -> FeatureStore:
        from alphalab.lake.client import LakeClient

        client = LakeClient.from_env()
        return cls(client.local_path("alphalab"), client)

    def snapshot_view(self) -> FeatureStore:
        """An independent view of the same sources, with fresh listings, pins and read caches."""
        view = FeatureStore(self.root, self._client)
        view._memory = self._memory.copy()
        return view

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
        view._pinned_calendar = self._pinned_calendar
        view._kinds, view._ykinds, view._pins = self._kinds, self._ykinds, self._pins
        view._unverified = self._unverified
        view.lean = self.lean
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
        """``path`` is a mirror copy (ETag recorded) of a year file missing from this store's S3 listing: its object
        was deleted. A local-only file (no ETag recorded) is not a copy and stays."""
        return (self._s3_years is not None and _YEAR_FILE.fullmatch(name) is not None
                and self._listed(field, name) is None and path.is_file() and _etag_file(path).is_file())

    def _drop_copy(self, path: Path) -> bool:
        key = f"alphalab/{path.relative_to(self.root).as_posix()}"
        if self._client.discard_copy(key):
            log.info("dropped mirror copy %s: its S3 object was deleted", path)
            return True
        return not path.exists()

    @staticmethod
    def _copy_of_other(path: Path, etag: str | None) -> bool:
        """``path`` is a mirror copy (ETag recorded) of an object other than ``etag``, or one whose sidecar vouches for
        no object (an unfinished publication, or not text): it is downloaded again before it is read."""
        if etag is None or not path.exists():
            return False
        try:
            cached = _etag(path)
        except (InputChanged, UnreadableInput):
            return True
        return cached is not None and cached != etag

    def _pin(self, rel: str, fp: str) -> str:
        """Pin this object, invalidating reads cached before the pin was taken."""
        want = self._pins.get(rel)
        if want is None:
            self._pins[rel] = fp
            self._forget()
        elif want != fp:
            raise InputChanged(f"{rel} was fingerprinted as {want} but now holds {fp}: load the snapshot again")
        return fp

    def _pin_years(self, directory: str, fingerprints: dict[int, str],
                   years: Collection[int] | None = None) -> dict[int, str]:
        paths = {f"{directory}/year={year}.parquet" for year in fingerprints}
        previous = (self._pins.keys() if years is None
                    else {f"{directory}/year={year}.parquet" for year in years} & self._pins.keys())
        for rel in previous - paths:
            if rel.startswith(f"{directory}/"):
                raise InputChanged(f"{rel} is gone after it was fingerprinted: load the snapshot again")
        return {year: self._pin(f"{directory}/year={year}.parquet", fp)
                for year, fp in sorted(fingerprints.items())}

    def _feature_caches(self) -> tuple[dict, ...]:
        """Every cache holding feature data or what was computed from it: whatever drops cached feature reads drops
        all of these together, so no value outlives the data it was computed from."""
        return self._years, self._ykinds, self._arrays, self._frames, self._derived

    def _forget(self) -> None:
        """Drop cached reads while retaining pinned calendar sessions."""
        self._calendar = None
        for cache in (self._uyears, self._urules, self._meta, *self._feature_caches()):
            cache.clear()

    def _check_pin(self, rel: str, path: Path) -> None:
        """Raise ``InputChanged`` unless ``path`` (``rel`` under the root) holds the object fingerprinted for it, when
        one was."""
        want = self._pins.get(rel)
        if want is None:
            return
        try:
            got = _fingerprint(path) if path.is_file() else None
        except FileNotFoundError:
            got = None
        if got != want:
            now = "is gone" if got is None else f"now holds {got}"
            raise InputChanged(f"{rel} was fingerprinted as {want} but {now}: its source changed after the "
                               f"fingerprint was taken; load the snapshot again")

    @contextmanager
    def _verified_source(self, path: Path):
        rel = path.relative_to(self.root).as_posix()
        want = self._pins.get(rel)
        if want is None:
            before = _version(path)
            yield path
            if _version(path) != before:
                raise InputChanged(f"{rel} was replaced during the read: try again")
            return
        try:
            before = _version(path)
            if before is None and want.startswith("sha1:"):
                # Decode the same local bytes we hash, even if the path is rewritten during decoding.
                data = path.read_bytes()
                if "sha1:" + hashlib.sha1(data).hexdigest() != want:
                    raise InputChanged(f"{rel} changed before the read: load the snapshot again")
                yield BytesIO(data)
            else:
                yield path
        except FileNotFoundError as exc:
            raise InputChanged(f"{rel} disappeared during the read: load the snapshot again") from exc
        finally:
            self._check_pin(rel, path)
        # Each download records a new publication ID, even when it restores the original ETag.
        if _version(path) != before:
            raise InputChanged(f"{rel} was replaced during the read: load the snapshot again")

    def _read_parquet(self, path: Path, *, columns: list[str] | None = None) -> pl.DataFrame:
        """``path`` read as pinned (``_verified_source``); a file that cannot be read raises ``UnreadableInput``."""
        with self._verified_source(path) as source:
            return _read(path.relative_to(self.root).as_posix(), lambda: pl.read_parquet(source, columns=columns))

    def _read_parquet_schema(self, path: Path) -> dict[str, pl.DataType]:
        with self._verified_source(path) as source:
            if isinstance(source, Path) and not source.exists():
                return {}
            return _read(path.relative_to(self.root).as_posix(), lambda: pl.read_parquet_schema(source))

    def _read_json(self, path: Path):
        with self._verified_source(path) as source:
            return json.loads(source.read_text() if isinstance(source, Path) else source.read())

    def _file(self, field: str, name: str) -> Path:
        """Local path of ``features/<field>/<name>``, downloaded (with its year meta) when missing and a client is
        set; touched as used. The object read is the one fingerprinted for it (``year_files``) or, without one, the
        one the S3 listing holds (``sync``): a mirror copy of another object is downloaded again first, a mirror copy
        of an object the listing no longer holds is dropped (the year is missing), and a file that still differs
        from its fingerprint raises ``InputChanged``."""
        rel = f"features/{field}/{name}"
        path = self.root / rel
        if self._gone(field, name, path):
            self._drop_copy(path)
        if self._client is not None and (
            not path.exists() or self._copy_of_other(path, self._pins.get(rel) or self._listed(field, name))
        ):
            self._client.mirror(f"alphalab/features/{field}/{name.split('.', 1)[0]}.")
        self._check_pin(rel, path)
        if path.exists():
            _touch(path)
        else:
            _version(path)  # A pending sidecar can outlive the data file.
        return path

    # --- internals ---
    def _cal(self) -> np.ndarray:
        if self._pinned_calendar is not None:
            return self._pinned_calendar
        if self._calendar is None:
            path = self.root / "master" / "calendar.parquet"
            self._check_pin("master/calendar.parquet", path)
            cal = self._read_parquet(path, columns=["date"])["date"]
            self._calendar = np.unique(cal.to_numpy())
        return self._calendar

    def _sessions(self, start: date, end: date) -> np.ndarray:
        c = self._cal()
        return c[(c >= _d64(start)) & (c <= _d64(end))]

    def session_years(self, start: date, end: date) -> list[int]:
        """The years holding a session of [start, end], ascending: the only years a read of the window opens (a year
        of the window without a session, before or after the calendar, is never read)."""
        days = self._sessions(start, end)
        return sorted({int(y) + 1970 for y in np.unique(days.astype("datetime64[Y]").astype(np.int64))})

    def _year(self, field: str, year: int, keep: bool = True):
        def make():
            path = self._file(field, f"year={year}.parquet")
            if not path.exists():
                self._check_pin(path.relative_to(self.root).as_posix(), path)
                return None
            df = self._read_parquet(path)
            return _read(path.relative_to(self.root).as_posix(), lambda: _matrix(df))  # a decoding error names it

        return self._years.lookup((field, year), make, keep)

    def _uyear(self, name: str, year: int, keep: bool = True):
        def make():
            if name in self._memory:
                df = self._memory[name].filter(pl.col("date").dt.year() == year)
                if df.is_empty():
                    return None
            else:
                rel = f"universe/{name.lower()}/year={year}.parquet"
                p = self.root / rel
                self._check_universe_inputs(name, (year,))
                self._check_pin(rel, p)
                if not p.exists():
                    return None
                df = self._read_parquet(p, columns=["date", "sec_id"])
                return _read(rel, lambda: (df["date"].to_numpy(), df["sec_id"].to_numpy().astype(np.int64)))
            return df["date"].to_numpy(), df["sec_id"].to_numpy().astype(np.int64)

        return self._uyears.lookup((name, year), make, keep)

    def _uyear_or_previous(self, name: str, year: int, keep: bool = True):
        """``_uyear`` of a file-backed universe, except that a missing ``year`` file is replaced by the previous
        year's list: the members on that file's last session, held on every calendar session of ``year`` (logged
        as a warning). ``ValueError`` when the previous year's file is missing or empty too."""
        u = self._uyear(name, year, keep)
        if u is not None:
            return u

        def make():
            prev = self._uyear(name, year - 1, keep)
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

        return self._uyears.lookup((name, year, "previous"), make, keep)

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
            years = self.session_years(start, end)
            if "TOP3000" not in self._memory:
                self._check_universe_inputs("TOP3000", years)
            for y in years:
                u = self._uyear("TOP3000", y, keep=not self.lean)
                if u is not None:
                    ids.append(u[1][np.isin(u[0], sessions)])  # members on a session of the window
            return sessions, np.unique(np.concatenate(ids))

        return self._meta.lookup((start, end), make)

    def _array(self, field: str, start: date, end: date, keep: bool = True) -> tuple[np.ndarray, pl.DataType]:
        """``field`` on the window as a read-only float64 sessions x columns array (NaN = null) and the dtype of its
        first year file; cached when ``keep``. A ``lean`` store does not keep the year files it is assembled from."""
        sessions, cols = self._window(start, end)

        def make():
            out = np.full((len(sessions), len(cols)), np.nan)
            dtype = None
            for y in self.session_years(start, end):
                yr = self._year(field, y, keep=not self.lean)
                if yr is None:
                    continue
                dates, sec, vals, dt = yr
                dtype = dtype or dt
                ri, rok = _positions(dates, sessions)
                ci, cok = _positions(sec, cols)
                rsel, csel = np.flatnonzero(rok), np.flatnonzero(cok)
                if len(rsel) and len(csel):
                    out[np.ix_(ri[rsel], ci[csel])] = vals[np.ix_(rsel, csel)]
            out.setflags(write=False)  # cached and shared: nobody may write into it
            return out, dtype or pl.Float64

        return self._arrays.lookup((field, start, end), make, keep)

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

    def matrix(self, field: str, start: date, end: date, columns: list[str] | None = None, *,
               keep: bool | None = None) -> np.ndarray:
        """``load(field, start, end)`` (raw) as a float64 sessions x ``columns`` array (default: every column of the
        window; each must be one of them, else ``KeyError``), null -> NaN: the same numbers as converting that frame,
        without building it. Read-only. ``keep``: cache the window's array for later calls (default: unless the store
        is ``lean``)."""
        if field not in self.fields():
            raise KeyError(f"unknown field {field!r}")
        if self.kind(field, start, end) == "VECTOR":
            raise TypeError(f"{field!r} is a VECTOR field: use load_vector (or wrap it in vec_avg / vec_sum)")
        arr, dtype = self._array(field, start, end, keep=not self.lean if keep is None else keep)
        if dtype != pl.Float64:  # the frame casts to the file's dtype: convert exactly what it holds
            frame = self._frame(arr, start, end, dtype)
            names = frame.columns[1:] if columns is None else columns
            out = np.array(frame.select(pl.col(names).cast(pl.Float64)).to_numpy(), dtype=np.float64, order="C")
            out.setflags(write=False)
            return out
        if columns is None:
            return arr
        have = self._window(start, end)[1]
        want = np.array(columns, dtype=np.int64)
        idx, ok = _positions(want, have)
        if not ok.all():
            raise KeyError(f"{int((~ok).sum())} column(s) not in the window of {field!r}, e.g. {want[~ok][0]}")
        out = np.ascontiguousarray(arr[:, idx])  # C order as the frame conversion gives: numpy's reductions over a
        out.setflags(write=False)  # row (the engine's einsum) group their sums by the memory layout
        return out

    def derived(self, key: tuple, make):
        """A value the simulator computes from this store's window data and reuses across simulations (the PnL
        returns and the fill ratios of a window): ``make()`` once per ``key``, dropped with every other cached read
        when an input is fingerprinted again. The value must not be changed by its users."""
        return self._derived.lookup(key, make)

    # --- what a read uses: the files behind the calendar, a universe and a field, with fingerprints ---
    def sync(self, universes: Iterable[str] = ("TOP3000",)) -> None:
        """Forget every fingerprint taken and everything this store cached. With a lake client, first bring the
        mirror's calendar and the member files of ``universes`` up to date with S3 (``LakeClient.mirror`` downloads
        what is missing or whose ETag changed) and take a fresh S3 listing of the feature year files (from here on
        every feature read is of the listed object, ``_file``). Universe inputs whose mirror refresh failed are
        reported when their years are requested. Other universe years remain usable."""
        keys = [name.upper() for name in universes]
        if bad := [k for k in keys if k not in UNIVERSES]:
            raise KeyError(f"unknown universe(s) {', '.join(bad)}; valid: {', '.join(UNIVERSES)}")
        self._pins.clear()
        self._pinned_calendar = None
        self._forget()
        if self._client is None:
            return
        self._client.mirror("alphalab/master/calendar.parquet")
        for key in keys:
            prefix = f"universe/{key.lower()}/"
            failed = {}
            try:
                self._client.mirror(f"alphalab/{prefix}")
            except LakeMirrorIncomplete as e:
                for name, error in e.failed.items():
                    if name == "/" or (name.endswith("/") and f"alphalab/{prefix}".startswith(name)):
                        failed[prefix] = str(error)
                    else:
                        failed[name.removeprefix("alphalab/")] = str(error)
                log.warning("universe %s: %s", key, e)
            for rel in list(self._unverified):
                if rel.startswith(prefix):
                    del self._unverified[rel]
            self._unverified.update(failed)
        self._forget()
        self._s3_years = None
        self._s3_year_etags()

    def pin_calendar_sessions(self) -> None:
        """Keep the observed sessions for this view's lifetime, including across file pin changes.

        A snapshot can fingerprint subsets of these sessions for its windows. The calendar is small enough to
        retain, so a later rebuild does not require rereading it or invalidate a window that uses the same sessions.
        """
        self._pinned_calendar = self._cal()

    def calendar_fingerprint(self) -> str:
        """Fingerprint of the master calendar file (its S3 ETag, or a hash of a local-only file). A later read of the
        calendar by this store must find it unchanged (``InputChanged``)."""
        return self._pin("master/calendar.parquet", _fingerprint(self.root / "master" / "calendar.parquet"))

    def _check_universe_inputs(self, key: str, years: Iterable[int]) -> None:
        """Refuse incomplete member files and metadata before using any of the requested years."""
        prefix = f"universe/{key.lower()}/"
        if error := self._unverified.get(prefix):
            raise UnreadableInput(f"{prefix} could not be refreshed from S3: {error}")
        for year in sorted(set(years)):
            member = f"{prefix}year={year}.parquet"
            meta = f"{prefix}year={year}.meta.json"
            try:
                for rel in (member, meta):
                    _version(self.root / rel)
                    if (error := self._unverified.get(rel)) is not None:
                        raise UnreadableInput(f"{rel} could not be refreshed from S3: {error}")
            except UnreadableInput:
                self._check_pin(member, self.root / member)
                raise

    def universe_files(self, name: str, rule=None, years: Collection[int] | None = None, *,
                       fingerprint_years: Collection[int] | None = None) -> dict[int, str]:
        """Universe ``name``'s member files in the mirror (``sync`` updates them from S3): year -> fingerprint (S3
        ETag, or a hash of a local-only file), ascending; later reads by this store must find them unchanged
        (``InputChanged``). ``rule``: as for ``universe``, every year file of a ranked universe in ``years`` (default:
        every year held) must record it, else ``ValueError``. When ``fingerprint_years`` is supplied, fingerprint
        only those years."""
        key = name.upper()
        if key not in UNIVERSES:
            raise KeyError(f"unknown universe {name!r}; valid: {', '.join(UNIVERSES)}")
        prefix = f"universe/{key.lower()}/"
        directory = self.root / prefix
        self._check_universe_inputs(key, ())
        paths = _local_years(directory)
        rule_applies = rule is not None and key in RANKED_UNIVERSES
        default_rule_years = rule_applies and years is None
        available = set(paths)
        if fingerprint_years is None or default_rule_years:
            pending = (p.name for p in directory.glob("year=*.etag"))
            failed = (rel.removeprefix(prefix) for rel in self._unverified if rel.startswith(prefix))
            for name in (*pending, *failed):
                if m := _UNIVERSE_YEAR_INPUT.fullmatch(name):
                    available.add(int(m[1]))
        span = years
        if default_rule_years and available:
            span = range(min(available), max(available) + 1)
        covered = set(available if fingerprint_years is None else fingerprint_years)
        covered.update(span or ())
        self._check_universe_inputs(key, covered)
        fingerprints = {year: _fingerprint(path) for year, path in paths.items()
                        if fingerprint_years is None or year in fingerprint_years}
        out = self._pin_years(f"universe/{key.lower()}", fingerprints, fingerprint_years)
        if span and rule_applies:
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
            for cache in self._feature_caches():
                cache.clear()
        return self._s3_years

    def year_files(self, field: str, years: Collection[int] | None = None) -> dict[int, str]:
        """``field``'s year files, as ``load`` reads them: year -> fingerprint, ascending.

        When ``years`` is given, only fingerprint and check those years.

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
            if self._gone(field, path.name, path) and self._drop_copy(path):
                continue
            out[year] = remote[year] if self._copy_of_other(path, remote.get(year)) else _fingerprint(path)
        for year, etag in remote.items():
            if years is None or year in years:
                out.setdefault(year, etag)
        return self._pin_years(f"features/{field}", out, years)

    def check_years(self, field: str, start: date, end: date) -> None:
        """Read every year file of the scalar field ``field`` that a read of [start, end] opens (``session_years``),
        whole and as pinned, and decode it as a matrix as ``load`` does every year (``_matrix``; the simulator's own
        inputs, the pv1 fields, are read with ``load``), so a file that cannot be read or decoded, one with list columns
        included, raises ``UnreadableInput`` naming it here rather than in a run (one that changed since its
        fingerprint: ``InputChanged``). A missing year file is not an error here (``year_files`` shows it)."""
        for year in self.session_years(start, end):
            path = self._file(field, f"year={year}.parquet")  # downloaded when missing; raises if a pinned one is gone
            if not path.exists():
                continue
            df = self._read_parquet(path)
            _read(path.relative_to(self.root).as_posix(), lambda: _matrix(df))

    def last_valued(self, field: str, start: date, end: date) -> date | None:
        """The last calendar session in [start, end] on which ``field``'s year files hold a value for any security,
        whatever the universes hold (``load`` only has columns for TOP3000 members); a row dated off the calendar
        does not count. None when there is none."""
        days = self._sessions(start, end)
        if not len(days):
            return None
        for year in reversed(self.session_years(start, end)):  # latest year first: one file each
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
            for year in self.session_years(start, end):
                if (got := self._year_kind(field, year)) is not None:
                    return got  # type: ignore[return-value]
            return "MATRIX"
        if field not in self._kinds:
            kind = "MATRIX"
            directory = self.root / "features" / field
            metas = set(directory.glob("year=*.meta.json"))
            metas.update(tag.with_suffix("") for tag in directory.glob("year=*.meta.json.etag"))
            for meta in sorted(metas):
                if not meta.is_file():
                    _version(meta)
                    continue
                kind = self._read_json(meta).get("kind", "MATRIX")
                break
            else:
                if self._client is not None:
                    keys = sorted(k.key for k in self._client.list_keys(f"alphalab/features/{field}/")
                                  if k.key.endswith(".meta.json"))
                    if keys:
                        self._client.mirror(keys[0])
                        kind = self._read_json(self._client.local_path(keys[0])).get("kind", "MATRIX")
            self._kinds[field] = kind
        return self._kinds[field]  # type: ignore[return-value]

    def _year_kind(self, field: str, year: int) -> str | None:
        """VECTOR or MATRIX from the column types of ``field``'s ``year`` file; None without a file or a security."""
        if (field, year) not in self._ykinds:
            path = self._file(field, f"year={year}.parquet")
            types = [t for c, t in self._read_parquet_schema(path).items() if c != "date"]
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
        for y in self.session_years(start, end):
            path = self._file(field, f"year={y}.parquet")
            have = self._read_parquet_schema(path)
            if not have:
                continue
            df = self._read_parquet(path, columns=["date", *[n for n in names if n in have]])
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
            arr, dtype = self._array(field, start, end, keep=not self.lean)  # lean: the frame, not its array too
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
                self._urules[(key, y)] = self._read_json(meta).get("rule") if meta.exists() else None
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
        self._check_universe_inputs(key, (year,))
        meta = d / f"year={year}.meta.json"
        cover = self._read_json(meta).get("coverage_end") if meta.is_file() else None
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
        years = self.session_years(start, end)
        if key not in self._memory:
            self._check_universe_inputs(key, years)
        fallback = key not in self._memory and key not in RANKED_UNIVERSES
        if fallback:
            if len(days := self._sessions(start, end)):
                self._check_coverage(key, days[-1].item())
        elif key not in self._memory and rule is not None:
            self._check_rule(key, years, rule)

        def make():
            sessions, cols = self._window(start, end)
            mask = np.zeros((len(sessions), len(cols)), dtype=bool)
            for y in years:
                keep = not self.lean
                u = self._uyear_or_previous(key, y, keep) if fallback else self._uyear(key, y, keep)
                if u is None:
                    continue
                ri, rok = _positions(u[0], sessions)
                ci, cok = _positions(u[1], cols)
                ok = rok & cok
                mask[ri[ok], ci[ok]] = True
            return self._frame(mask, start, end, pl.Boolean)

        return self._frames.lookup(("u", key, start, end, ""), make)
