"""Normalized point-in-time IBES tables (input to the BRAIN analyst4 features).

Layout: ``alphalab/estimates/<name>/year=<key-date year>.parquet`` plus ``.meta.json``. Every table has
``sec_id, source ("ibes"), available_at`` plus the key and value columns of ``TABLES`` below.

Conventions
-----------
* ``available_at`` = 00:00 America/New_York of the first session strictly after the key date (``statpers`` for the
  summary tables, ``anndats`` for the others), in UTC. The archive's own ``available_at`` / ``captured_at_utc``
  columns are the pull time of the vendor snapshot, not point-in-time, and are ignored. Only rows with a session
  after the key date inside the calendar are kept: a key date on or after the calendar's last session is dropped. A
  key date before the calendar's first session gets that first session (the first one after it that the calendar
  knows): never earlier than its true availability, so no feature sees it early, and the history the features look
  back on (up to ~500 days) is kept.
* Built years: key-date years from max(the archive's first year, the calendar's first year - ``LOOKBACK_YEARS``) to
  the archive's last year; older rows are not built.
* ``ticker`` is the IBES ticker; it maps to every ``sec_id`` whose ``ibes_ticker`` link (``id_map``) is valid on the
  row's key date (``valid_from``/``valid_to`` inclusive, null = open), so a re-used ticker maps by validity. WRDS's
  CRSP-IBES link table closes every current link on its own last date (no link is open): when no ``ibes_ticker``
  link is open, a link ending on the latest ``valid_to`` of them all is treated as open.
* USD only where the source has a currency column; ``*PAR`` measures (parent-level) dropped. ``cur`` may list
  several columns, coalesced in order: IBES detail files carry the estimate currency in ``report_curr`` (``curr`` is
  null on every row), so ``detail`` uses ``report_curr`` then ``curr``; rows with every currency column null drop.
* ``consensus`` / ``detail`` / ``actuals`` union the EPS archive (``*_epsus``) and the extended, non-EPS measures
  archive (``*_xepsus``: sales, net income, EBITDA, ...); rows that coincide on the table key are kept once, the
  ``*_epsus`` row winning.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import polars as pl

from alphalab.build.master import UTC_US, _git_commit, avail_at
from alphalab.lake.client import LakeClient, check_mirror_destinations, clear_etag

log = logging.getLogger(__name__)

IBES = "data/wrds_us/tr_ibes/"
GUIDANCE_PREFIX = "data/wrds_us/tr_ibes_guidance/det_guidance/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
UPLOAD_PREFIX = "alphalab/estimates/"
SOURCE = "ibes"
LOOKBACK_YEARS = 2  # key-date years built before the calendar's first year (feature look-backs reach ~500 days)
RULE = ("IBES; available_at = 00:00 America/New_York of the first calendar session after statpers/anndats; ticker "
        "mapped to sec_id by ibes_ticker link validity on the key date (links ending on the link table's last date "
        "are open); USD only; *PAR measures dropped; eps (EPS) / xeps (extended measures) unioned (eps wins ties)")

# name -> spec. srcs: raw keys in priority order; date: key date column; cur: currency column, list of columns coalesced in order, or None; keys/vals:
# output columns; dates/ints: which columns to cast to Date / Int64 (others numeric Float64 unless in strs).
TABLES: dict[str, dict] = {
    "consensus": {
        "srcs": ["statsum_epsus", "statsum_xepsus"], "date": "statpers", "cur": "curcode",
        "keys": ["measure", "fpi", "statpers", "fpedats"],
        "vals": ["meanest", "medest", "highest", "lowest", "stdev", "numest", "numup", "numdown"],
        "dates": ["statpers", "fpedats"], "ints": ["numest", "numup", "numdown"], "strs": ["measure", "fpi"],
    },
    "detail": {
        "srcs": ["det_epsus", "det_xepsus"], "date": "anndats", "cur": ["report_curr", "curr"],
        "keys": ["measure", "fpi", "analys", "estimator", "anndats", "fpedats"], "vals": ["value"],
        "dates": ["anndats", "fpedats"], "ints": [], "strs": ["measure", "fpi", "analys", "estimator"],
    },
    "actuals": {
        "srcs": ["act_epsus", "act_xepsus"], "date": "anndats", "cur": "curr_act",
        "keys": ["measure", "pdicity", "pends", "anndats"], "vals": ["value"],
        "dates": ["pends", "anndats"], "ints": [], "strs": ["measure", "pdicity"],
    },
    "guidance": {
        "srcs": ["det_guidance"], "date": "anndats", "cur": "curr",
        "keys": ["measure", "pdicity", "prd_yr", "prd_mon", "anndats"], "vals": ["val_1", "val_2"],
        "dates": ["anndats"], "ints": ["prd_yr", "prd_mon"], "strs": ["measure", "pdicity"],
    },
    "recs": {
        "srcs": ["recdsum"], "date": "statpers", "cur": None, "keys": ["statpers"],
        "vals": ["meanrec", "medrec", "stdev", "numrec", "numup", "numdown"],
        "dates": ["statpers"], "ints": ["numrec", "numup", "numdown"], "strs": [],
    },
    "targets": {
        "srcs": ["ptgsum"], "date": "statpers", "cur": "curr", "keys": ["statpers"],
        "vals": ["meanptg", "medptg", "stdev", "ptghigh", "ptglow", "numest"],
        "dates": ["statpers"], "ints": ["numest"], "strs": [],
    },
    "surprise": {
        "srcs": ["surpsum"], "date": "anndats", "cur": None,
        "keys": ["measure", "fiscalp", "pyear", "pmon", "anndats"],
        "vals": ["actual", "surpmean", "surpstdev", "suescore"],
        "dates": ["anndats"], "ints": ["pyear", "pmon"], "strs": ["measure", "fiscalp"],
    },
}
RAW_PREFIXES = {
    **{s: f"{IBES}{s}/" for t in TABLES.values() for s in t["srcs"] if s != "det_guidance"},
    "det_guidance": GUIDANCE_PREFIX,
}


def _schema(spec: dict) -> dict:
    out: dict = {"sec_id": pl.Int64, "source": pl.String, "available_at": UTC_US}
    for c in spec["keys"] + spec["vals"]:
        out[c] = (pl.Date if c in spec["dates"] else pl.Int64 if c in spec["ints"]
                  else pl.String if c in spec["strs"] else pl.Float64)
    return out


def _cast(c: str, spec: dict, dtype: pl.DataType | None = None) -> pl.Expr:
    if c in spec["dates"]:
        if dtype == pl.String:  # ISO dates, with or without a time part (polars 2 has no str -> date cast)
            return pl.col(c).str.slice(0, 10).str.to_date("%Y-%m-%d")
        return pl.col(c).cast(pl.Date)
    if c in spec["ints"]:
        return pl.col(c).cast(pl.Int64, strict=False)
    if c in spec["strs"]:
        return pl.col(c).cast(pl.String)
    return pl.col(c).cast(pl.Float64, strict=False)


def _in_year(dtype: pl.DataType, col: str, year: int) -> pl.Expr:
    """``col`` (raw, not cast) lies in ``year``: compared in its own type so the parquet scan can prune row groups."""
    c = pl.col(col)
    if dtype == pl.Date:
        return c.is_between(dt.date(year, 1, 1), dt.date(year, 12, 31))
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is None:
        return (c >= dt.datetime(year, 1, 1)) & (c < dt.datetime(year + 1, 1, 1))
    if dtype == pl.String:  # ISO dates, with or without a time part
        return (c >= f"{year}-01-01") & (c < f"{year + 1}-01-01")
    return c.cast(pl.Date).dt.year() == year


def _source_rows(lf: pl.LazyFrame, spec: dict, priority: int, year: int | None) -> pl.LazyFrame:
    """One raw source: USD / non-PAR rows of ``year`` (of the key date), typed columns + ticker + _prio."""
    schema = lf.collect_schema()
    have = schema.names()
    if year is not None:
        lf = lf.filter(_in_year(schema[spec["date"]], spec["date"], year))
    if spec["cur"] is not None:
        cur = [spec["cur"]] if isinstance(spec["cur"], str) else spec["cur"]
        cur = [c for c in cur if c in have]
        lf = lf.filter(pl.coalesce(*[pl.col(c) for c in cur]) == "USD")
    if "measure" in have:
        lf = lf.filter(~pl.col("measure").cast(pl.String).str.ends_with("PAR").fill_null(False))
    cols = spec["keys"] + spec["vals"]
    return lf.select(
        pl.col("ticker").cast(pl.String).str.strip_chars(),
        *[_cast(c, spec, schema.get(c)) for c in cols],
        pl.lit(priority, dtype=pl.Int64).alias("_prio"),
    )


def _build_one(
    name: str, raw: dict[str, pl.LazyFrame], links: pl.LazyFrame, cal: pl.DataFrame, year: int | None
) -> pl.DataFrame:
    spec = TABLES[name]
    date = spec["date"]
    parts = [_source_rows(raw[s], spec, i, year) for i, s in enumerate(spec["srcs"]) if s in raw]
    schema = _schema(spec)
    if not parts:
        return pl.DataFrame(schema=schema)
    rows = pl.concat(parts)
    if len(parts) > 1:  # eps / xeps coincide on the key: keep one, preferring the first source
        rows = rows.sort("_prio").unique(subset=["ticker", *spec["keys"]], keep="first", maintain_order=True)
    rows = (
        rows.filter(pl.col(date).is_not_null())
        .join(links, on="ticker")  # ticker -> every sec_id linked on the key date
        .filter(
            (pl.col("link_from").is_null() | (pl.col("link_from") <= pl.col(date)))
            & (pl.col("link_to").is_null() | (pl.col("link_to") >= pl.col(date)))
        )
        .with_columns((pl.col(date) + pl.duration(days=1)).alias("_after"))
        .sort("_after")
        .join_asof(cal.lazy().rename({"date": "_session"}), left_on="_after", right_on="_session",
                   strategy="forward")
        .filter(pl.col("_session").is_not_null())
        .select(
            "sec_id", pl.lit(SOURCE).alias("source"), avail_at("_session"), *spec["keys"], *spec["vals"],
        )
    )
    out = rows.collect(engine="streaming")
    return out.cast(schema).select(list(schema)).sort(date, "sec_id", *[k for k in spec["keys"] if k != date])


def _links(id_map: pl.DataFrame) -> pl.LazyFrame:
    """``ibes_ticker`` links (sec_id, ticker, link_from, link_to). When none is open (null ``valid_to``), the link
    table was closed at its own last date (WRDS's CRSP-IBES table ends every current link there): a link ending on
    the latest ``valid_to`` is open."""
    ib = id_map.filter(pl.col("id_type") == "ibes_ticker")
    link_to = pl.col("valid_to").cast(pl.Date)
    end = ib["valid_to"].cast(pl.Date).max() if ib.height and ib["valid_to"].null_count() == 0 else None
    if end is not None:
        link_to = pl.when(link_to == end).then(None).otherwise(link_to)
    return ib.select(
        pl.col("sec_id").cast(pl.Int64),
        pl.col("id_value").cast(pl.String).str.strip_chars().alias("ticker"),
        pl.col("valid_from").cast(pl.Date).alias("link_from"),
        link_to.alias("link_to"),
    ).lazy()


def build_estimates(
    raw: dict[str, pl.LazyFrame],
    id_map: pl.DataFrame,
    calendar: list[dt.date],
    year: int | None = None,
    names: list[str] | None = None,
) -> dict[str, pl.DataFrame]:
    """Normalized tables (``TABLES``) from raw IBES frames keyed by archive name (``statsum_epsus``, ...,
    ``det_guidance``); absent sources are skipped. ``year`` restricts to rows whose key date lies in that year
    (bounds memory); ``names`` restricts the tables built."""
    cal = pl.DataFrame({"date": sorted(calendar)}, schema={"date": pl.Date})
    links = _links(id_map)
    return {n: _build_one(n, raw, links, cal, year) for n in (names or list(TABLES))}


def _year_span(frames: list[pl.LazyFrame], date: str, calendar: list[dt.date] | None = None) -> tuple[int, int] | None:
    """(first, last) key-date year to build: the archive's years, starting no earlier than the calendar's first
    year - ``LOOKBACK_YEARS``; None when there are no rows (or none that late)."""
    d = pl.col(date).cast(pl.Date)
    lo_hi = pl.concat([f.select(d.min().alias("lo"), d.max().alias("hi")) for f in frames]).select(
        pl.col("lo").min(), pl.col("hi").max()
    ).collect(engine="streaming").row(0)
    if lo_hi[0] is None:
        return None
    lo, hi = lo_hi[0].year, lo_hi[1].year
    if calendar:
        lo = max(lo, min(calendar).year - LOOKBACK_YEARS)
    return (lo, hi) if lo <= hi else None


def build_estimates_lake(client: LakeClient, names: list[str] | None = None) -> tuple[dict[str, int], list[Path]]:
    """Mirror the IBES archives, build each table per key-date year (one table-year slice in memory at a time),
    write ``alphalab/estimates/<name>/year=YYYY.parquet`` + meta, upload; returns (rows per table, paths).

    ``names``: the tables to build (default all), e.g. to resume a failed run with the ones not yet written."""
    names = names or list(TABLES)
    unknown = [n for n in names if n not in TABLES]
    if unknown:
        raise ValueError(f"unknown estimates table(s) {', '.join(unknown)}; valid: {', '.join(TABLES)}")
    wanted = {s for n in names for s in TABLES[n]["srcs"]}
    raw = {
        s: pl.scan_parquet(str(Path(client.mirror(RAW_PREFIXES[s])) / "**" / "*.parquet"), hive_partitioning=False)
        for s in sorted(wanted)
    }
    client.mirror(ID_MAP_KEY)
    client.mirror(CALENDAR_KEY)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY))
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    counts: dict[str, int] = {}
    paths: list[Path] = []
    for name in names:
        spec = TABLES[name]
        counts[name] = 0
        span = _year_span([raw[s] for s in spec["srcs"]], spec["date"], calendar)
        if span is None:
            continue
        prefix = f"{UPLOAD_PREFIX}{name}/"
        out_dir = client.local_path(prefix.rstrip("/"))
        check_mirror_destinations(*(out_dir / f"year={year}.{suffix}"
                                    for year in range(span[0], span[1] + 1) for suffix in ("parquet", "meta.json")))
        out_dir.mkdir(parents=True, exist_ok=True)
        inputs = {s: RAW_PREFIXES[s] for s in spec["srcs"]} | {"id_map": ID_MAP_KEY, "calendar": CALENDAR_KEY}
        for year in range(span[0], span[1] + 1):
            df = build_estimates(raw, id_map, calendar, year=year, names=[name])[name]
            log.info("%s %d: %d rows", name, year, df.height)
            if df.is_empty():
                continue
            path, meta = out_dir / f"year={year}.parquet", out_dir / f"year={year}.meta.json"
            clear_etag(path), clear_etag(meta)  # rewritten locally: the mirrored ETags no longer describe them
            df.write_parquet(path)
            meta.write_text(json.dumps({
                "table": name, "year": year, "rule": RULE, "inputs": inputs, "rows": df.height,
                "git_commit": commit, "built_at": built_at,
            }, indent=2))
            counts[name] += df.height
            paths.append(path)
            client.put_file(path, prefix + path.name)
            client.put_file(meta, prefix + meta.name)
            del df
    return counts, paths
