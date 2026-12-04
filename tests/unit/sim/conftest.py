"""Synthetic FeatureStore builders shared by the sim tests (layout as read by ``FeatureStore``)."""

from datetime import date
from pathlib import Path

import json

import polars as pl

from alphalab.build.features_pv1 import write_wide
from alphalab.build.universe import UniverseRule, rule_meta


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
