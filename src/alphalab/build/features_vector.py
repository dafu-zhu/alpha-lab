"""BRAIN VECTOR fields (a list of numbers per security-day) from ``alphalab/fundamentals_pit/``.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json`` with ``kind: "VECTOR"``), column
``date`` (every calendar session of the year) then one ``List(Float64)`` column per security, named ``str(sec_id)``,
ascending. A security-day with no list is null.

Family ``compustat_events`` (params ``table``, ``item``) -- a reading of the BRAIN field descriptions, ``unvalidated``
until calibrated: on session d, for the most recent ``datadate`` that has a version of ``item`` visible by d
(``valid_from <= d``), the values of every fundamentals_pit row of that period with ``valid_from <= d``, oldest
``valid_from`` first. fundamentals_pit coalesces consecutive unchanged versions into one row, so a value that
changed and changed back appears as separate entries. ``valid_to`` is not used: a superseded version stays in the
list (that is the point of an event list). Null more than ``STALE_DAYS`` after the shown ``datadate``.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import polars as pl

from alphalab.build.features_fnd6 import CALENDAR_KEY, DATASET, PIT_PREFIX, STALE_DAYS
from alphalab.build.features_pv1 import UPLOAD_PREFIX, _write
from alphalab.build.master import _git_commit
from alphalab.fields.field_map import FieldSpec
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

FAMILY = "compustat_events"
DEFAULT_YEARS = range(2009, 2027)
_LIST = pl.List(pl.Float64)


def _one_field(rows: pl.DataFrame, sessions: list[dt.date]) -> pl.DataFrame:
    """Wide (date + str(sec_id) list columns) for one item's rows (sec_id, datadate, value, valid_from)."""
    secs = sorted(rows["sec_id"].unique().to_list())
    grid = pl.DataFrame({"sec_id": secs}).join(pl.DataFrame({"date": sessions}), how="cross")
    # every (session, version) pair visible by the session, the latest period's, oldest version first
    pairs = (
        grid.join(rows, on="sec_id")
        .filter(pl.col("valid_from") <= pl.col("date"))
        .with_columns(pl.col("datadate").max().over("sec_id", "date").alias("_p"))
        .filter(pl.col("datadate") == pl.col("_p"))
        .filter((pl.col("date") - pl.col("datadate")).dt.total_days() <= STALE_DAYS)
        .sort("sec_id", "date", "valid_from", maintain_order=True)
        .group_by("sec_id", "date", maintain_order=True)
        .agg(pl.col("value"))
    )
    lists = pairs.pivot(on="sec_id", index="date", values="value", aggregate_function="first")
    names = [str(s) for s in secs]
    have = set(lists.columns)
    return (
        pl.DataFrame({"date": sessions})
        .join(lists, on="date", how="left")
        .select("date", *[pl.col(n).cast(_LIST) if n in have else pl.lit(None, dtype=_LIST).alias(n) for n in names])
        .sort("date")
    )


def build_vector(
    pit: pl.LazyFrame, specs: list[FieldSpec], calendar: list[dt.date], out_root: Path, years: range
) -> list[str]:
    """Write every ``compustat_events`` field of ``specs`` for ``years`` under ``out_root/<field>/year=YYYY.parquet``;
    returns the names written. ``pit``: fundamentals_pit long rows (all tables). One year and one field at a time.
    """
    out_root = Path(out_root)
    for s in specs:
        if s.family != FAMILY:
            raise ValueError(f"{s.id}: family {s.family!r} is not built by features_vector")
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"fundamentals_pit": PIT_PREFIX, "calendar": CALENDAR_KEY}
    written: dict[str, None] = {}
    for year in years:
        y1 = dt.date(year, 12, 31)
        sessions = sorted(d for d in calendar if d.year == year)
        if not sessions:
            log.info("%d: no sessions, skipped", year)
            continue
        cutoff = dt.date(year, 1, 1) - dt.timedelta(days=STALE_DAYS)
        for spec in specs:
            table, item = spec.params["table"], str(spec.params["item"]).lower()
            rows = (
                pit.filter(
                    (pl.col("table") == table) & (pl.col("item") == item)
                    & (pl.col("valid_from") <= y1) & (pl.col("datadate") >= cutoff)
                )
                .select("sec_id", "datadate", "value", "valid_from")
                .collect()
            )
            if rows.is_empty():
                log.warning("%s: no fundamentals_pit rows reach %d; no file written", spec.id, year)
                continue
            wide = _one_field(rows, sessions)
            meta = {
                "rule": {"family": spec.family, "params": spec.params}, "kind": "VECTOR", "dataset": DATASET,
                "inputs": inputs, "git_commit": commit, "built_at": built_at,
            }
            _write(wide, spec.id, out_root, year, meta)
            written[spec.id] = None
        log.info("%d: %d fields written so far", year, len(written))
    return [s.id for s in specs if s.id in written]


def build_features_vector(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build the VECTOR fields of fundamental6 into the local mirror year by year, uploading every file written."""
    from alphalab.fields.field_map import load_field_map

    specs = [
        s for s in load_field_map().values()
        if s.dataset == DATASET and s.family == FAMILY and (fields is None or s.id in fields)
    ]
    pit_dir = Path(client.mirror(PIT_PREFIX))
    pit = pl.scan_parquet(str(pit_dir / "table=*" / "year=*.parquet"), hive_partitioning=False)
    client.mirror(CALENDAR_KEY)
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names: dict[str, None] = {}
    for year in years:
        for field in build_vector(pit, specs, calendar, out_root, range(year, year + 1)):
            names[field] = None
            for suffix in ("parquet", "meta.json"):
                path = out_root / field / f"year={year}.{suffix}"
                if path.exists():
                    client.put_file(path, f"{UPLOAD_PREFIX}{field}/{path.name}")
    return list(names)
