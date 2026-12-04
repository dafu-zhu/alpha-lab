"""BRAIN VECTOR fields (a list of numbers per security-day) from ``alphalab/fundamentals_pit/``.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json`` with ``kind: "VECTOR"``), column
``date`` (every calendar session of the year) then one ``List(Float64)`` column per security that has a list in the
year, named ``str(sec_id)``, ascending. A security-day with no list is null.

Family ``compustat_events`` (params ``table``, ``item``) -- a reading of the BRAIN field descriptions, ``unvalidated``
until calibrated: on session d, for the most recent ``datadate`` that has a version of ``item`` visible by d
(``valid_from <= d``), the values of every fundamentals_pit row of that period with ``valid_from <= d``, oldest
``valid_from`` first. fundamentals_pit coalesces consecutive unchanged versions into one row, so a value that
changed and changed back appears as separate entries. ``valid_to`` is not used: a superseded version stays in the
list (that is the point of an event list). Null more than ``STALE_DAYS`` after the shown ``datadate``.

The list of a security changes only on event dates (a version becoming visible, its period going stale), so it is
built there and carried onto the sessions by an asof join; securities are processed in batches of ``SEC_BATCH``.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import polars as pl

from alphalab.build.features_fnd6 import (
    CALENDAR_KEY, DATASET, MAX_ITEMS_PER_CHUNK, PIT_PREFIX, SEC_BATCH, STALE_DAYS,
)
from alphalab.build.features_pv1 import UPLOAD_PREFIX, _write
from alphalab.build.master import _git_commit
from alphalab.fields.field_map import FieldSpec
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

FAMILY = "compustat_events"
DEFAULT_YEARS = range(2009, 2027)
_LIST = pl.List(pl.Float64)


def _batch_wide(rows: pl.DataFrame, sessions: list[dt.date], y0: dt.date, y1: dt.date) -> pl.DataFrame | None:
    """Wide (date + str(sec_id) list columns) for the rows of a few securities of one item, or None if no list.

    Event dates per security: a version's ``valid_from`` (clipped to the year start), the first day its ``datadate``
    is stale, and the year start. The list is built at those dates and carried onto the sessions with an asof join,
    so the work is (events x versions) per security, not sessions x versions.
    """
    secs = sorted(rows["sec_id"].unique().to_list())
    stale_from = pl.col("datadate") + pl.duration(days=STALE_DAYS + 1)
    events = (
        pl.concat([
            rows.select("sec_id", pl.col("valid_from").clip(lower_bound=y0).alias("e")),
            rows.select("sec_id", stale_from.alias("e")),
            pl.DataFrame({"sec_id": secs, "e": [y0] * len(secs)}, schema={"sec_id": pl.Int64, "e": pl.Date}),
        ])
        .filter(pl.col("e").is_between(y0, y1))
        .unique()
    )
    state = (
        events.join(rows, on="sec_id")
        .filter(pl.col("valid_from") <= pl.col("e"))
        .with_columns(pl.col("datadate").max().over("sec_id", "e").alias("_p"))
        .filter(pl.col("datadate") == pl.col("_p"))
        .sort("sec_id", "e", "valid_from", maintain_order=True)
        .group_by("sec_id", "e", maintain_order=True)
        .agg(pl.col("value"), pl.col("_p").first())
        .with_columns(
            pl.when((pl.col("e") - pl.col("_p")).dt.total_days() <= STALE_DAYS).then(pl.col("value")).alias("value")
        )
        .select("sec_id", "e", "value")
        .sort("e")
    )
    if state.is_empty() or state["value"].null_count() == state.height:
        return None
    grid = pl.DataFrame({"sec_id": secs}).join(pl.DataFrame({"date": sessions}), how="cross").sort("date")
    long = grid.join_asof(state, left_on="date", right_on="e", by="sec_id", strategy="backward", check_sortedness=False)
    lists = long.pivot(on="sec_id", index="date", values="value", aggregate_function="first").sort("date")
    return lists.select("date", *[pl.col(str(s)).cast(_LIST) for s in secs])


def _one_field(rows: pl.DataFrame, sessions: list[dt.date], y0: dt.date, y1: dt.date) -> pl.DataFrame | None:
    """One item's wide frame (rows: sec_id, datadate, value, valid_from), securities in batches of ``SEC_BATCH``;
    None when no security has a list in the year."""
    secs = rows["sec_id"].unique().sort()
    parts = []
    for i in range(0, len(secs), SEC_BATCH):
        part = _batch_wide(rows.filter(pl.col("sec_id").is_in(secs[i:i + SEC_BATCH])), sessions, y0, y1)
        if part is not None:
            parts.append(part if not parts else part.drop("date"))
    return pl.concat(parts, how="horizontal") if parts else None


def _item(spec: FieldSpec) -> str:
    return str(spec.params["item"]).lower()


def _chunks(specs: list[FieldSpec]) -> list[list[FieldSpec]]:
    """Group specs of one table so that each group's item union stays within ``MAX_ITEMS_PER_CHUNK``."""
    out: list[list[FieldSpec]] = []
    items: set[str] = set()
    for s in specs:
        if not out or len(items | {_item(s)}) > MAX_ITEMS_PER_CHUNK:
            out.append([])
            items = set()
        out[-1].append(s)
        items.add(_item(s))
    return out


def build_vector(
    pit: pl.LazyFrame, specs: list[FieldSpec], calendar: list[dt.date], out_root: Path, years: range
) -> list[str]:
    """Write every ``compustat_events`` field of ``specs`` for ``years`` under ``out_root/<field>/year=YYYY.parquet``;
    returns the names written. ``pit``: fundamentals_pit long rows (all tables). Per year and table, the rows of
    each chunk of up to ``MAX_ITEMS_PER_CHUNK`` items are collected once and every field of the chunk is built from
    that in-memory slice. A field with no list in a year gets no file for it (and a warning).
    """
    out_root = Path(out_root)
    for s in specs:
        if s.family != FAMILY:
            raise ValueError(f"{s.id}: family {s.family!r} is not built by features_vector")
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"fundamentals_pit": PIT_PREFIX, "calendar": CALENDAR_KEY}
    by_table: dict[str, list[FieldSpec]] = {}
    for s in specs:
        by_table.setdefault(s.params["table"], []).append(s)
    written: dict[str, None] = {}
    for year in years:
        y0, y1 = dt.date(year, 1, 1), dt.date(year, 12, 31)
        sessions = sorted(d for d in calendar if d.year == year)
        if not sessions:
            log.info("%d: no sessions, skipped", year)
            continue
        cutoff = y0 - dt.timedelta(days=STALE_DAYS)
        for table, tspecs in by_table.items():
            for chunk in _chunks(tspecs):
                items = sorted({_item(s) for s in chunk})
                rows = (
                    pit.filter(
                        (pl.col("table") == table) & pl.col("item").is_in(items)
                        & (pl.col("valid_from") <= y1) & (pl.col("datadate") >= cutoff)
                    )
                    .select("sec_id", "item", "datadate", "value", "valid_from")
                    .collect()
                )
                for spec in chunk:
                    srows = rows.filter(pl.col("item") == _item(spec)).drop("item")
                    wide = None if srows.is_empty() else _one_field(srows, sessions, y0, y1)
                    if wide is None:
                        log.warning("%s: no fundamentals_pit list reaches %d; no file written", spec.id, year)
                        continue
                    meta = {
                        "rule": {"family": spec.family, "params": spec.params}, "kind": "VECTOR",
                        "dataset": DATASET, "inputs": inputs, "git_commit": commit, "built_at": built_at,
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
