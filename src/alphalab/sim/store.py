"""FeatureStore: BRAIN-named wide feature matrices for a date window, aligned and optionally back-adjusted."""

from __future__ import annotations

from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Literal

import polars as pl

PRICE_FIELDS = ("open", "high", "low", "close", "vwap", "_vwap_all")
VOLUME_FIELDS = ("volume", "adv20")
_CACHE_SIZE = 64


class FeatureStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._cache: OrderedDict[tuple[str, int], pl.DataFrame | None] = OrderedDict()
        self._calendar: pl.Series | None = None

    @classmethod
    def from_env(cls) -> FeatureStore:
        from alphalab.lake.client import LakeClient

        return cls(LakeClient.from_env().local_path("alphalab"))

    def fields(self) -> set[str]:
        d = self.root / "features"
        return {p.name for p in d.iterdir() if p.is_dir()} if d.exists() else set()

    # --- internals ---
    def _sessions(self, start: date, end: date) -> pl.DataFrame:
        if self._calendar is None:
            self._calendar = pl.read_parquet(self.root / "master" / "calendar.parquet", columns=["date"])["date"].unique().sort()
        c = self._calendar
        return pl.DataFrame({"date": c.filter((c >= start) & (c <= end))})

    def _year(self, field: str, year: int) -> pl.DataFrame | None:
        key = (field, year)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        path = self.root / "features" / field / f"year={year}.parquet"
        df = pl.read_parquet(path) if path.exists() else None
        self._cache[key] = df
        if len(self._cache) > _CACHE_SIZE:
            self._cache.popitem(last=False)
        return df

    def _universe_long(self, name: str, start: date, end: date) -> pl.DataFrame:
        frames = []
        for y in range(start.year, end.year + 1):
            p = self.root / "universe" / name.lower() / f"year={y}.parquet"
            if p.exists():
                frames.append(pl.read_parquet(p, columns=["date", "sec_id"]))
        if not frames:
            return pl.DataFrame(schema={"date": pl.Date, "sec_id": pl.Int64})
        df = pl.concat(frames)
        return df.filter((pl.col("date") >= start) & (pl.col("date") <= end))

    # --- public ---
    def columns(self, start: date, end: date) -> list[str]:
        ids = self._universe_long("top3000", start, end)["sec_id"].unique().sort().to_list()
        return [str(i) for i in ids]

    def _raw(self, field: str, start: date, end: date, cols: list[str]) -> pl.DataFrame:
        parts, dtype = [], None
        for y in range(start.year, end.year + 1):
            df = self._year(field, y)
            if df is None:
                continue
            if dtype is None and len(df.columns) > 1:
                dtype = df.schema[df.columns[1]]
            have = [c for c in cols if c in df.columns]
            parts.append(df.select("date", *have))
        dtype = dtype or pl.Float64
        out = self._sessions(start, end)
        if parts:
            out = out.join(pl.concat(parts, how="diagonal").unique("date"), on="date", how="left")
        missing = [c for c in cols if c not in out.columns]
        out = out.with_columns(*[pl.lit(None, dtype=dtype).alias(c) for c in missing])
        return out.select("date", *cols).with_columns(pl.col(c).cast(dtype) for c in cols)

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
        cols = self.columns(start, end)
        df = self._raw(field, start, end, cols)
        if adjust == "raw" or (field not in PRICE_FIELDS and field not in VOLUME_FIELDS):
            return df
        if field in PRICE_FIELDS:
            f = self._raw("adjfactor", start, end, cols)
            return self._scale(df, f, cols, invert=True)
        f = self._raw("_cumfacshr", start, end, cols)
        return self._scale(df, f, cols, invert=False)

    @staticmethod
    def _scale(df: pl.DataFrame, f: pl.DataFrame, cols: list[str], invert: bool) -> pl.DataFrame:
        """prices: x / f_t * f_end ; volume: x * f_t / f_end. f_end = last non-null f in the window."""
        out = [df["date"]]
        for c in cols:
            ft = f[c]
            nn = ft.drop_nulls()
            if len(nn) == 0:
                out.append(pl.Series(c, [None] * len(df), dtype=pl.Float64))
                continue
            end = nn[-1]
            out.append((df[c] / ft * end if invert else df[c] * ft / end).alias(c))
        return pl.DataFrame(out)

    def universe(self, name: str, start: date, end: date) -> pl.DataFrame:
        cols = self.columns(start, end)
        long = self._universe_long(name, start, end)
        out = self._sessions(start, end)
        if long.height and cols:
            wide = (
                long.with_columns(pl.col("sec_id").cast(pl.Utf8), pl.lit(True).alias("v"))
                .pivot(on="sec_id", index="date", values="v", aggregate_function="first")
            )
            out = out.join(wide, on="date", how="left")
        missing = [c for c in cols if c not in out.columns]
        out = out.with_columns(*[pl.lit(None, dtype=pl.Boolean).alias(c) for c in missing])
        return out.select("date", *[pl.col(c).fill_null(False).cast(pl.Boolean) for c in cols])

