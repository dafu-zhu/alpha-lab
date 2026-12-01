"""Normalized daily stock panel: CRSP CIZ daily prices joined to TAQ-derived VWAP.

Output ``alphalab/panel/equity_daily/year=YYYY.parquet``, one row per (sec_id, date).

Conventions
-----------
* permno -> sec_id through the master ``id_map`` (id_type ``permno``), valid on the date
  (inclusive ranges, null end = open). Unmapped rows are dropped and counted.
* TAQ (sym_root, sym_suffix) -> ``taq_symbol`` string -> sec_id through ``id_map`` rows valid on
  the date. An ambiguous mapping never guesses: the vwap stays null.
* ``split`` is CIZ ``dlyfacprc`` where > 0 (1.0 = no event; 7.0 = AAPL 7:1 on 2014-06-09), else 1.
* Prices are raw. ``close`` falls back to ``abs(dlyprc)`` (CRSP stores a negative bid/ask midpoint on
  no-trade days).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import polars as pl

from alphalab.build.master import FAR_FUTURE, _git_commit, symbol_expr
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

UPLOAD_PREFIX = "alphalab/panel/equity_daily/"
MASTER_PREFIX = "alphalab/master/"
TAQ_PREFIX = "alphalab/staging/taq_daily/"
DSF_KEY = "data/wrds_us/crsp_m_stock/dsf_v2/"
DEFAULT_YEARS = range(2009, 2027)
NO_VWAP = {"vwap_rth": pl.Float64, "vwap_all": pl.Float64}


def _f(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Float64)


def _in_range(date: str = "date") -> pl.Expr:
    return (pl.col("valid_from") <= pl.col(date)) & (pl.col(date) <= pl.col("valid_to").fill_null(FAR_FUTURE))


def _permno_sec(rows: pl.DataFrame, id_map: pl.DataFrame) -> pl.DataFrame:
    """Left-join sec_id onto rows (permno, date) via the permno range valid on the date (null if unmapped)."""
    pm = id_map.filter(pl.col("id_type") == "permno").select(
        pl.col("id_value").cast(pl.Int64).alias("permno"), "sec_id", "valid_from", "valid_to"
    )
    rows = rows.with_row_index("_rid")
    hit = rows.select("_rid", "permno", "date").join(pm, on="permno").filter(_in_range()).select("_rid", "sec_id")
    return rows.join(hit, on="_rid", how="left").drop("_rid")


def _taq_vwap(taq: pl.LazyFrame, id_map: pl.DataFrame) -> pl.LazyFrame:
    """(sec_id, date, vwap_rth, vwap_all); unambiguous TAQ rows only."""
    ts = id_map.filter(pl.col("id_type") == "taq_symbol").select(
        pl.col("id_value").alias("symbol"), "sec_id", "valid_from", "valid_to"
    )
    mapped = (
        taq.select("date", symbol_expr().alias("symbol"), _f("vwap_rth"), _f("vwap_all"))
        .join(ts.lazy(), on="symbol")
        .filter(_in_range())
    )
    # a (symbol, date) that resolves to several sec_ids is ambiguous, as is a (sec_id, date) with several rows
    ambiguous_symbol = (
        mapped.group_by("symbol", "date").agg(pl.col("sec_id").n_unique().alias("_n")).filter(pl.col("_n") > 1)
    )
    ok = mapped.join(ambiguous_symbol.select("symbol", "date"), on=["symbol", "date"], how="anti")
    return (
        ok.group_by("sec_id", "date")
        .agg(pl.len().alias("_n"), pl.col("vwap_rth").first(), pl.col("vwap_all").first())
        .filter(pl.col("_n") == 1)
        .select("sec_id", "date", "vwap_rth", "vwap_all")
    )


def build_year(
    dsf: pl.LazyFrame, id_map: pl.DataFrame, taq: pl.LazyFrame | None
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Panel rows for the CRSP rows in ``dsf`` (one year). Returns (panel, stats)."""
    # Normalize first: decimals become float64 up front. Polars segfaults (Windows) when sorting,
    # de-duplicating or joining year-sized frames that still carry the Decimal columns.
    base = dsf.select(
        pl.col("permno").cast(pl.Int64),
        pl.col("dlycaldt").alias("date"),
        _f("dlyopen").alias("open"),
        _f("dlyhigh").alias("high"),
        _f("dlylow").alias("low"),
        pl.coalesce(_f("dlyclose"), _f("dlyprc").abs()).alias("close"),
        _f("dlyvol").alias("volume"),
        _f("dlyret").alias("returns"),
        (_f("shrout") / 1000).alias("sharesout"),
        (_f("dlycap") / 1000).alias("cap"),
        _f("dlycumfacpr").alias("cumfacpr"),
        _f("dlycumfacshr").alias("cumfacshr"),
        _f("dlyorddivamt").alias("dividend"),
        pl.when(_f("dlyfacprc") > 0).then(_f("dlyfacprc")).otherwise(1.0).alias("split"),
        pl.col("primaryexch").alias("exchange"),
        pl.col("securitytype").alias("security_type"),
        pl.col("securitysubtype").alias("security_subtype"),
    ).collect()
    mapped = _permno_sec(base, id_map)
    n_in = mapped.height
    mapped = mapped.filter(pl.col("sec_id").is_not_null())
    dropped_unmapped = n_in - mapped.height
    deduped = mapped.sort("sec_id", "date", "permno").unique(["sec_id", "date"], keep="first", maintain_order=True)
    dup = mapped.height - deduped.height
    out = deduped.drop("permno").lazy()
    if taq is not None:
        out = out.join(_taq_vwap(taq, id_map), on=["sec_id", "date"], how="left")
    else:
        out = out.with_columns(**{k: pl.lit(None, dtype=v) for k, v in NO_VWAP.items()})
    out = out.with_columns(
        pl.when(pl.col("vwap_rth").is_not_null() | pl.col("vwap_all").is_not_null())
        .then(pl.lit("crsp_ciz+taq"))
        .otherwise(pl.lit("crsp_ciz"))
        .alias("source"),
        (pl.col("date").cast(pl.Datetime("us")) + pl.duration(hours=18))
        .dt.replace_time_zone("America/New_York")
        .dt.convert_time_zone("UTC")
        .alias("available_at"),
    ).select(
        "date", "sec_id", "open", "high", "low", "close", "volume", "vwap_rth", "vwap_all", "returns",
        "sharesout", "cap", "cumfacpr", "cumfacshr", "dividend", "split", "exchange", "security_type",
        "security_subtype", "source", "available_at",
    )
    df = out.sort("sec_id", "date").collect()
    return df, {"dropped_unmapped": dropped_unmapped, "duplicate_keys_dropped": dup, "rows": df.height}


def build_equity_daily(
    client: LakeClient, out_root: Path | None = None, years: range = DEFAULT_YEARS
) -> list[Path]:
    """Build the yearly panels locally, then upload all of them (never a half-updated prefix)."""
    out_root = Path(out_root) if out_root is not None else client.local_path(UPLOAD_PREFIX.rstrip("/"))
    out_root.mkdir(parents=True, exist_ok=True)
    id_map = pl.read_parquet(Path(client.mirror(MASTER_PREFIX)) / "id_map.parquet")
    dsf_dir = client.mirror(DSF_KEY)
    taq_dir = Path(client.mirror(TAQ_PREFIX))
    have_taq = taq_dir.is_dir() and any(taq_dir.glob("year=*.parquet"))
    if not have_taq:
        log.warning("no TAQ daily aggregates under %s: building without vwap (vwap_rth/vwap_all null)", TAQ_PREFIX)
    dsf = pl.scan_parquet(str(Path(dsf_dir) / "part-*.parquet"))
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()

    paths: list[Path] = []
    uploads: list[tuple[Path, str]] = []
    for year in years:
        taq_file = taq_dir / f"year={year}.parquet"
        taq = pl.scan_parquet(taq_file) if have_taq and taq_file.exists() else None
        year_rows = dsf.filter(pl.col("dlycaldt").is_between(dt.date(year, 1, 1), dt.date(year, 12, 31)))
        df, stats = build_year(year_rows, id_map, taq)
        if df.is_empty():
            log.info("%d: no rows, skipped", year)
            continue
        log.info(
            "%d: %s rows, dropped_unmapped=%d, duplicate_keys_dropped=%d, taq=%s",
            year, f"{df.height:,}", stats["dropped_unmapped"], stats["duplicate_keys_dropped"], taq is not None,
        )
        path = out_root / f"year={year}.parquet"
        df.write_parquet(path)
        meta = out_root / f"year={year}.meta.json"
        meta.write_text(
            json.dumps(
                {
                    "year": year,
                    "inputs": {
                        "dsf": DSF_KEY,
                        "master": MASTER_PREFIX + "id_map.parquet",
                        "taq_daily": taq_file.name if taq is not None else None,
                    },
                    **stats,
                    "vwap_rows": int(df["vwap_rth"].is_not_null().sum()),
                    "git_commit": commit,
                    "built_at": built_at,
                },
                indent=2,
            )
        )
        paths.append(path)
        uploads += [(path, UPLOAD_PREFIX + path.name), (meta, UPLOAD_PREFIX + meta.name)]
    for local, key in uploads:
        client.put_file(local, key)
    return paths
