"""Point-in-time long table of Compustat items (input to the BRAIN fundamental6 features).

Layout: ``alphalab/fundamentals_pit/table=<q|a>/year=<valid_from year>.parquet`` plus ``.meta.json``. Long rows:
``sec_id, table, item, datadate, fyear, fqtr, fyr, value, valid_from, valid_to, source, available_at``.

Conventions
-----------
* A row is one version of one item of one (gvkey, datadate) and is visible on ``[valid_from, valid_to]``
  (inclusive; null ``valid_to`` = still current). ``available_at`` = 00:00 America/New_York of ``valid_from``, in UTC.
* ``compustat_snapshot`` rows come from the Compustat Snapshot PIT archives (quarterly ``wrds_csq_pit``, annual
  ``wrds_csa_pit``): ``valid_from`` = ``pitdate1``, ``valid_to`` = ``pitdate2``, so a restatement is visible only from
  its own ``pitdate1``.
* ``compustat_fundq`` / ``compustat_funda`` rows (latest-vintage fundq/funda) fill only the (gvkey, datadate) pairs
  with no Snapshot version at all: ``valid_from`` = first session strictly after ``rdq`` (quarterly), or
  ``datadate`` + ``FALLBACK_LAG_DAYS`` calendar days when ``rdq`` is null and for every annual row (funda has no
  ``rdq``); ``valid_to`` null. A row whose ``rdq`` lies after the last calendar session is dropped.
* ``fyr`` is the fiscal-year-end month (Int64) of the version, null where the input has no ``fyr`` column (the
  annual Snapshot ``wrds_csa_pit``). It lets the YTD differencing in ``features_fnd6`` see a fiscal-year-end change.
* One version per (gvkey, table, item, datadate, valid_from): Snapshot can carry the same version twice under two
  fiscal-year ends (same ``pitdate1``, different ``fyr``, e.g. around a fiscal-year-end change). The row kept is the
  one with the larger ``fyr``, then the larger ``fyear``, ``fqtr``, the later (open first) ``valid_to`` and the larger
  value: a total order, so the build is deterministic whatever the input order.
* Consecutive versions of one (gvkey, table, item, datadate, fyear, fqtr, fyr) with an unchanged value and contiguous
  or overlapping validity (next ``valid_from`` <= previous ``valid_to`` + 1 day, null = open) are merged into one row
  (``valid_from`` = first, ``valid_to`` = last, open if any is open): Snapshot repeats every item on each new
  version. A changed value, or a gap, starts a new row. Done before the link join.
* USD only (``curcdq`` / ``curcd``). Null values are dropped: they carry no information, and the previous version's
  ``pitdate2`` already ends its validity.
* ``gvkey`` is normalized to a 6-character zero-padded string on both sides and joined to ``id_map`` rows with
  ``id_type == "gvkey"``; a row maps to every ``sec_id`` whose link range overlaps its validity, and the row is clipped
  to the link: ``valid_from = max(valid_from, link_from)``, ``valid_to = min(valid_to, link_to)`` (null = open), empty
  ranges dropped, ``available_at`` follows the clipped ``valid_from``. Items missing from both input frames are
  logged as a warning and absent from the output.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import polars as pl

from alphalab.build.master import UTC_US, _git_commit, avail_at
from alphalab.lake.client import LakeClient, check_mirror_destinations, clear_etag
from alphalab.utils.private import refuse_inside_git

log = logging.getLogger(__name__)

SNAP_Q_PREFIX = "data/wrds_us/comp_snapshot/wrds_csq_pit/"
SNAP_A_PREFIX = "data/wrds_us/comp_snapshot/wrds_csa_pit/"
FUNDQ_PREFIX = "data/wrds_us/comp/fundq/"
FUNDA_PREFIX = "data/wrds_us/comp/funda/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
UPLOAD_PREFIX = "alphalab/fundamentals_pit/"
FALLBACK_LAG_DAYS = 90
ITEM_BATCH = 25  # items unpivoted and coalesced together: bounds peak memory
TMP_KEY = "alphalab/_tmp/fundamentals_pit"
OPEN_END = dt.date(9000, 1, 1)  # sentinel for an open valid_to while coalescing
NON_ITEM_TOKENS = {"cap_mm"}
OUT_COLS = ["sec_id", "table", "item", "datadate", "fyear", "fqtr", "fyr", "value", "valid_from", "valid_to",
            "source", "available_at"]
SCHEMA = {
    "sec_id": pl.Int64, "table": pl.String, "item": pl.String, "datadate": pl.Date, "fyear": pl.Int64,
    "fqtr": pl.Int64, "fyr": pl.Int64, "value": pl.Float64, "valid_from": pl.Date, "valid_to": pl.Date,
    "source": pl.String, "available_at": UTC_US,
}
VERSION_KEY = ["gvkey", "table", "item", "datadate", "valid_from"]
RULE = ("Compustat Snapshot PIT versions (valid_from = pitdate1, valid_to = pitdate2); fundq/funda only for "
        "(gvkey, datadate) with no Snapshot version (valid_from = session after rdq, or datadate + "
        f"{FALLBACK_LAG_DAYS} days); USD only; null values dropped; fyr carried (null if absent); one version per "
        "(gvkey, item, datadate, valid_from): larger fyr, then fyear, fqtr, valid_to, value")

# per table: (snapshot/fund fiscal-year col, fiscal-quarter col or None, currency col, snapshot source, fallback source)
_TABLES = {
    "q": {"fyear": "fyearq", "fqtr": "fqtr", "cur": "curcdq", "fallback": "compustat_fundq"},
    "a": {"fyear": "fyear", "fqtr": None, "cur": "curcd", "fallback": "compustat_funda"},
}


def items_from_field_map(specs) -> dict[str, list[str]]:
    """Every Compustat item the field-map recipes reference, per table (sorted, lowercase)."""
    found: dict[str, set[str]] = {"q": set(), "a": set()}
    for spec in specs.values():
        if spec.family in ("compustat_item", "compustat_events"):
            found[spec.params["table"]].add(str(spec.params["item"]).lower())
        elif spec.family == "compustat_expr":
            tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(spec.params["expr"]))
            found[spec.params["table"]].update(t.lower() for t in tokens if t.lower() not in NON_ITEM_TOKENS)
    return {t: sorted(v) for t, v in found.items()}


def _gvkey(col: str = "gvkey") -> pl.Expr:
    return pl.col(col).cast(pl.String).str.strip_chars().str.zfill(6).alias("gvkey")


def _long(lf: pl.LazyFrame, table: str, items: list[str], extra: list[str]) -> pl.LazyFrame:
    """Keep USD rows, select keys + the requested items present, unpivot to (item, value) without nulls."""
    meta = _TABLES[table]
    cols = lf.collect_schema().names()
    present = [i for i in items if i in cols]
    keys = ["gvkey", "datadate", "fyear", "fqtr", "fyr", *extra]
    lf = lf.filter(pl.col(meta["cur"]) == "USD").select(
        _gvkey(),
        pl.col("datadate").cast(pl.Date),
        pl.col(meta["fyear"]).cast(pl.Int64).alias("fyear"),
        (pl.col(meta["fqtr"]).cast(pl.Int64) if meta["fqtr"] else pl.lit(None, dtype=pl.Int64)).alias("fqtr"),
        (pl.col("fyr").cast(pl.Int64) if "fyr" in cols else pl.lit(None, dtype=pl.Int64)).alias("fyr"),
        *[pl.col(c).cast(pl.Date) if c in ("pitdate1", "pitdate2", "rdq") else pl.col(c) for c in extra],
        *[pl.col(i).cast(pl.Float64) for i in present],
    )
    if not present:  # nothing requested exists here: typed empty frame with the same columns
        return lf.head(0).with_columns(
            pl.lit(None, dtype=pl.String).alias("item"), pl.lit(None, dtype=pl.Float64).alias("value")
        )
    return lf.unpivot(on=present, index=keys, variable_name="item", value_name="value").filter(
        pl.col("value").is_not_null()
    )


def _build_table(
    snap: pl.LazyFrame, fund: pl.LazyFrame, table: str, items: list[str], calendar: pl.DataFrame,
    datadate_range: tuple[dt.date, dt.date] | None = None,
) -> pl.LazyFrame:
    meta = _TABLES[table]
    if datadate_range is not None:
        lo, hi = datadate_range
        in_range = pl.col("datadate").cast(pl.Date).is_between(lo, hi)
        snap, fund = snap.filter(in_range), fund.filter(in_range)
    snap_rows = _long(snap, table, items, ["pitdate1", "pitdate2"]).select(
        "gvkey", "datadate", "fyear", "fqtr", "fyr", "item", "value",
        pl.col("pitdate1").alias("valid_from"), pl.col("pitdate2").alias("valid_to"),
        pl.lit("compustat_snapshot").alias("source"),
    )
    # pairs with any Snapshot version (any currency)
    snap_keys = snap.select(_gvkey(), pl.col("datadate").cast(pl.Date)).unique()
    if table == "q":
        fb = _long(fund, table, items, ["rdq"])
        # first session strictly after rdq; 90 days after datadate when rdq is null
        fb = (
            fb.with_columns((pl.col("rdq") + pl.duration(days=1)).alias("_after"))
            .sort("_after")
            .join_asof(calendar.lazy().rename({"date": "_session"}), left_on="_after", right_on="_session",
                       strategy="forward")
            .with_columns(
                pl.when(pl.col("rdq").is_null())
                .then(pl.col("datadate") + pl.duration(days=FALLBACK_LAG_DAYS))
                .otherwise(pl.col("_session"))
                .alias("valid_from")
            )
        )
    else:
        fb = _long(fund, table, items, []).with_columns(
            (pl.col("datadate") + pl.duration(days=FALLBACK_LAG_DAYS)).alias("valid_from")
        )
    fb_rows = (
        fb.join(snap_keys, on=["gvkey", "datadate"], how="anti")
        .filter(pl.col("valid_from").is_not_null())
        .select(
            "gvkey", "datadate", "fyear", "fqtr", "fyr", "item", "value", "valid_from",
            pl.lit(None, dtype=pl.Date).alias("valid_to"), pl.lit(meta["fallback"]).alias("source"),
        )
    )
    return pl.concat([snap_rows.select(fb_rows.collect_schema().names()), fb_rows]).with_columns(
        pl.lit(table).alias("table")
    )


def _one_version(rows: pl.LazyFrame) -> pl.LazyFrame:
    """One row per ``VERSION_KEY`` (see the module docstring): the larger ``fyr``, then the larger ``fyear``,
    ``fqtr``, the later ``valid_to`` (open first) and the larger value; nulls lose. Deterministic in any input
    order."""
    order = [pl.col(c).fill_null(-1) for c in ("fyr", "fyear", "fqtr")]
    order += [pl.coalesce("valid_to", pl.lit(OPEN_END)), pl.col("value")]
    return rows.sort([*VERSION_KEY, *order], descending=[False] * len(VERSION_KEY) + [True] * len(order),
                     nulls_last=True).unique(subset=VERSION_KEY, keep="first", maintain_order=True)


def _coalesce(rows: pl.LazyFrame) -> pl.LazyFrame:
    """Merge unchanged, contiguous/overlapping versions per (gvkey, table, item, datadate, fyear, fqtr, fyr)."""
    keys = ["gvkey", "table", "item", "datadate", "fyear", "fqtr", "fyr"]
    end = pl.coalesce("valid_to", pl.lit(OPEN_END))
    ordered = rows.sort([*keys, "valid_from"], nulls_last=True).with_columns(end.alias("_end"))
    prev_end = pl.col("_end").cum_max().shift(1).over(keys)
    prev_val = pl.col("value").shift(1).over(keys)
    flagged = ordered.with_columns(
        (prev_val.is_null() | (pl.col("value") != prev_val) | (pl.col("valid_from") > prev_end + pl.duration(days=1)))
        .cum_sum().over(keys).alias("_grp")
    )
    return (
        flagged.group_by([*keys, "_grp"], maintain_order=True)
        .agg(
            pl.col("value").first(), pl.col("valid_from").min(), pl.col("_end").max().alias("_end"),
            pl.col("source").first(),
        )
        .with_columns(
            pl.when(pl.col("_end") == OPEN_END).then(None).otherwise(pl.col("_end")).cast(pl.Date).alias("valid_to")
        )
        .drop("_grp", "_end")
    )


def _warn_missing(snap: pl.LazyFrame, fund: pl.LazyFrame, table: str, items: list[str]) -> None:
    have = set(snap.collect_schema().names()) | set(fund.collect_schema().names())
    missing = [i for i in items if i not in have]
    if missing:
        log.warning("fundamentals_pit table=%s: items absent from snapshot and fund, dropped: %s",
                    table, ", ".join(missing))


def iter_fundamentals_pit(
    snap_q: pl.LazyFrame,
    snap_a: pl.LazyFrame,
    fundq: pl.LazyFrame,
    funda: pl.LazyFrame,
    id_map: pl.DataFrame,
    items: dict[str, list[str]],
    calendar: list[dt.date],
    datadate_range: tuple[dt.date, dt.date] | None = None,
    warn_missing: bool = True,
    batch_size: int = ITEM_BATCH,
    stats: dict | None = None,
) -> Iterator[pl.DataFrame]:
    """Yield the long PIT table (``SCHEMA``) one (table, item batch) at a time: unpivot, coalesce, link-join,
    so peak memory is one batch. ``stats`` (optional) accumulates ``before``/``after`` coalescing row counts."""
    cal = pl.DataFrame({"date": sorted(calendar)}, schema={"date": pl.Date})
    links = (
        id_map.filter(pl.col("id_type") == "gvkey")
        .select(
            pl.col("sec_id").cast(pl.Int64),
            pl.col("id_value").cast(pl.String).str.strip_chars().str.zfill(6).alias("gvkey"),
            pl.col("valid_from").alias("link_from"),
            pl.col("valid_to").alias("link_to"),
        )
        .lazy()
    )
    for table, snap, fund in (("q", snap_q, fundq), ("a", snap_a, funda)):
        names = sorted({i.lower() for i in items.get(table, [])})
        if warn_missing:
            _warn_missing(snap, fund, table, names)
        for lo in range(0, len(names), batch_size):
            rows = _build_table(snap, fund, table, names[lo : lo + batch_size], cal, datadate_range).collect(
                engine="streaming"
            )
            merged = _coalesce(_one_version(rows.lazy())).collect()
            if stats is not None:
                stats["before"] = stats.get("before", 0) + rows.height
                stats["after"] = stats.get("after", 0) + merged.height
            del rows
            out = (
                merged.lazy().join(links, on="gvkey")
                .with_columns(
                    pl.max_horizontal("valid_from", "link_from").alias("valid_from"),
                    pl.min_horizontal("valid_to", "link_to").alias("valid_to"),
                )
                .filter(pl.col("valid_to").is_null() | (pl.col("valid_from") <= pl.col("valid_to")))
                .select(
                    "sec_id", "table", "item", "datadate", "fyear", "fqtr", "fyr", "value", "valid_from",
                    "valid_to", "source", avail_at("valid_from"),
                )
                .collect(engine="streaming")
            )
            yield out.cast(SCHEMA).select(OUT_COLS)


def build_fundamentals_pit(
    snap_q: pl.LazyFrame,
    snap_a: pl.LazyFrame,
    fundq: pl.LazyFrame,
    funda: pl.LazyFrame,
    id_map: pl.DataFrame,
    items: dict[str, list[str]],
    calendar: list[dt.date],
    datadate_range: tuple[dt.date, dt.date] | None = None,
    warn_missing: bool = True,
) -> pl.DataFrame:
    """Long PIT table (``SCHEMA``) of ``items`` ({"q": [...], "a": [...]}) for every linked sec_id, in memory.

    ``datadate_range`` (inclusive) restricts the inputs to one slice of datadates; fallback eligibility is per
    (gvkey, datadate), so slices are independent. The wrapper uses ``iter_fundamentals_pit`` instead."""
    parts = list(iter_fundamentals_pit(snap_q, snap_a, fundq, funda, id_map, items, calendar, datadate_range,
                                       warn_missing))
    out = pl.concat(parts) if parts else pl.DataFrame(schema=SCHEMA)
    return out.sort("table", "valid_from", "sec_id", "item", "datadate", "fyr", nulls_last=True)


def _write_parts(df: pl.DataFrame, parts_dir: Path, tag: str) -> None:
    """Spill one slice as ``<parts_dir>/table=<t>/year=<Y>/<tag>.parquet`` (Y = valid_from year)."""
    for (table, year), part in df.with_columns(_y=pl.col("valid_from").dt.year()).partition_by(
        "table", "_y", as_dict=True
    ).items():
        d = parts_dir / f"table={table}" / f"year={year}"
        path = d / f"{tag}.parquet"
        refuse_inside_git([path], "the fundamentals staging file")
        d.mkdir(parents=True, exist_ok=True)
        part.drop("_y").write_parquet(path)


def _publish_parts(parts_dir: Path, client: LakeClient, inputs: dict, items: dict[str, list[str]]) -> list[Path]:
    """Concatenate the spilled slices into ``table=<t>/year=<Y>.parquet`` (streamed), write meta, upload."""
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    paths: list[Path] = []
    uploads: list[tuple[Path, str]] = []
    for ydir in sorted(parts_dir.glob("table=*/year=*")):
        table, year = ydir.parent.name.split("=")[1], int(ydir.name.split("=")[1])
        prefix = f"{UPLOAD_PREFIX}table={table}/"
        out_dir = client.local_path(prefix.rstrip("/"))
        path, meta = out_dir / f"year={year}.parquet", out_dir / f"year={year}.meta.json"
        check_mirror_destinations(path, meta)
        out_dir.mkdir(parents=True, exist_ok=True)
        clear_etag(path), clear_etag(meta)  # rewritten locally: the mirrored ETags no longer describe them
        pl.scan_parquet(str(ydir / "*.parquet")).sink_parquet(path)
        rows = pl.scan_parquet(path).select(pl.len()).collect().item()
        meta.write_text(json.dumps({
            "table": table, "year": year, "rule": RULE, "inputs": inputs, "items": items[table],
            "rows": rows, "git_commit": commit, "built_at": built_at,
        }, indent=2))
        paths.append(path)
        uploads += [(path, prefix + path.name), (meta, prefix + meta.name)]
    for local, key in uploads:
        client.put_file(local, key)
    return paths


def build_fundamentals(client: LakeClient, items: dict[str, list[str]] | None = None) -> tuple[dict[str, int], list[Path]]:
    """Mirror the archives, build for the field map's items, write and upload; returns (rows per table, paths).

    Peak memory = one datadate-year slice (all four frames filtered to it, built with the streaming engine, spilled
    to a temp dir), then one output file at a time when slices are concatenated with ``sink_parquet``. The whole
    long table is never held.
    """
    tmp = client.local_path(TMP_KEY)
    refuse_inside_git([tmp], "the fundamentals staging folder")
    if items is None:
        from alphalab.fields.field_map import load_field_map

        items = items_from_field_map(load_field_map())

    def scan(prefix: str) -> pl.LazyFrame:
        return pl.scan_parquet(str(Path(client.mirror(prefix)) / "**" / "*.parquet"), hive_partitioning=False)

    snap_q, snap_a, fq, fa = scan(SNAP_Q_PREFIX), scan(SNAP_A_PREFIX), scan(FUNDQ_PREFIX), scan(FUNDA_PREFIX)
    client.mirror(ID_MAP_KEY)
    client.mirror(CALENDAR_KEY)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY))
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    dd = pl.col("datadate").cast(pl.Date)
    span = pl.concat(
        [f.select(dd.min().alias("lo"), dd.max().alias("hi")) for f in (snap_q, snap_a, fq, fa)]
    ).select(pl.col("lo").min(), pl.col("hi").max()).collect(engine="streaming").row(0)
    inputs = {"snapshot_q": SNAP_Q_PREFIX, "snapshot_a": SNAP_A_PREFIX, "fundq": FUNDQ_PREFIX, "funda": FUNDA_PREFIX,
              "id_map": ID_MAP_KEY, "calendar": CALENDAR_KEY}
    counts = {"q": 0, "a": 0}
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        for n, year in enumerate(range(span[0].year, span[1].year + 1)):
            stats: dict = {}
            rows = 0
            for k, df in enumerate(iter_fundamentals_pit(
                snap_q, snap_a, fq, fa, id_map, items, calendar,
                datadate_range=(dt.date(year, 1, 1), dt.date(year, 12, 31)), warn_missing=n == 0, stats=stats,
            )):
                for t in counts:
                    counts[t] += df.filter(pl.col("table") == t).height
                rows += df.height
                _write_parts(df, tmp, f"dd{year}_{k}")
            log.info("datadate %d: %d rows before coalescing, %d after, %d after link join",
                     year, stats.get("before", 0), stats.get("after", 0), rows)
        paths = _publish_parts(tmp, client, inputs, items)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return counts, paths
