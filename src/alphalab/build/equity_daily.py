"""Normalized daily stock panel: CRSP CIZ daily prices joined to TAQ-derived VWAP.

Output ``alphalab/panel/equity_daily/year=YYYY.parquet``, one row per (sec_id, date).

Conventions
-----------
* permno -> sec_id through the master ``id_map`` (id_type ``permno``), valid on the date
  (inclusive ranges, null end = open). Unmapped rows are dropped and counted.
* TAQ (sym_root, sym_suffix) -> symbol -> sec_id: link-table ``taq_symbol`` rows valid on the date,
  falling back to master listings tickers. An ambiguous mapping never guesses: the vwap stays null.
  The vwap is also null on rows where CRSP shows no trade (delisting pseudo-row, null volume or null
  close) and when ``vwap_rth`` lies more than ``VWAP_RANGE_TOL`` outside CRSP's [low, high].
* Delisting pseudo-rows (``dlyprcflg`` DA/DP/DM) keep their return and have a null close. Neither they
  nor null-volume rows win de-duplication over a real trading row of the same sec_id and date.
* ``split`` is CIZ ``dlyfacprc`` where > 0 (1.0 = no event; 7.0 = AAPL 7:1 on 2014-06-09), else 1.
* Prices are raw. ``close`` is ``dlyclose``; only a positive bid/ask midpoint (``dlyprcflg`` BA)
  stands in when it is null.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import polars as pl

from alphalab.build.master import FAR_FUTURE, _git_commit, symbol_expr
from alphalab.lake.client import LakeClient, check_mirror_destinations, clear_etag
from alphalab.utils.private import refuse_inside_git

log = logging.getLogger(__name__)

UPLOAD_PREFIX = "alphalab/panel/equity_daily/"
MASTER_PREFIX = "alphalab/master/"
TAQ_PREFIX = "alphalab/staging/taq_daily/"
DSF_KEY = "data/wrds_us/crsp_m_stock/dsf_v2/"
DEFAULT_YEARS = range(2009, 2027)
NO_VWAP = {"vwap_rth": pl.Float64, "vwap_all": pl.Float64}
PSEUDO_FLAGS = ["DA", "DP", "DM"]  # CIZ dlyprcflg of delisting pseudo-rows (no trade on the date)
# vwap_rth more than this outside CRSP [low, high] is not trusted. TAQ bars keep every uncorrected trade whatever its
# sale condition, so a sliver past the range is normal; in TOP3000 only ~0.005% of rows exceed 0.5% (2010-2026).
VWAP_RANGE_TOL = 0.005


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


def _symbol_candidates(id_map: pl.DataFrame, listings: pl.DataFrame | None) -> pl.DataFrame:
    """TAQ symbol -> sec_id ranges: link-table taq_symbol rows (priority 1), listings tickers (priority 2)."""
    cols = ["symbol", "sec_id", "valid_from", "valid_to", "priority"]
    link = id_map.filter(pl.col("id_type") == "taq_symbol").select(
        pl.col("id_value").alias("symbol"), "sec_id", "valid_from", "valid_to", pl.lit(1).alias("priority")
    )
    if listings is None:
        return link.select(cols)
    lst = listings.select(
        pl.col("ticker").alias("symbol"), "sec_id", "valid_from", "valid_to", pl.lit(2).alias("priority")
    )
    return pl.concat([link.select(cols), lst.select(cols)])


def _taq_vwap(taq: pl.LazyFrame, id_map: pl.DataFrame, listings: pl.DataFrame | None = None) -> pl.LazyFrame:
    """(sec_id, date, vwap_rth, vwap_all); unambiguous TAQ rows only.

    Per (symbol, date) only the best priority present is used; if that still maps to several
    sec_ids the symbol is ambiguous. A (sec_id, date) fed by several TAQ rows is ambiguous too.
    """
    mapped = (
        taq.select("date", symbol_expr().alias("symbol"), _f("vwap_rth"), _f("vwap_all"))
        .with_row_index("_tid")
        .join(_symbol_candidates(id_map, listings).lazy(), on="symbol")
        .filter(_in_range())
        .filter(pl.col("priority") == pl.col("priority").min().over("symbol", "date"))
    )
    ambiguous_symbol = (
        mapped.group_by("symbol", "date").agg(pl.col("sec_id").n_unique().alias("_n")).filter(pl.col("_n") > 1)
    )
    ok = mapped.join(ambiguous_symbol.select("symbol", "date"), on=["symbol", "date"], how="anti")
    return (
        ok.group_by("sec_id", "date")
        .agg(pl.col("_tid").n_unique().alias("_n"), pl.col("vwap_rth").first(), pl.col("vwap_all").first())
        .filter(pl.col("_n") == 1)
        .select("sec_id", "date", "vwap_rth", "vwap_all")
    )


def _handoff_returns(unmapped: pl.DataFrame, mapped: pl.DataFrame, id_map: pl.DataFrame) -> pl.DataFrame:
    """Returns of predecessor rows that sit one session past their permno's id_map range.

    The CIZ delisting row of a predecessor permno falls on the successor's first date, after the
    predecessor's range ended. Returns (sec_id, date, pred_returns) for those rows when the same
    sec_id has a row from another permno on that date.
    """
    pm = id_map.filter(pl.col("id_type") == "permno").select(
        pl.col("id_value").cast(pl.Int64).alias("permno"), "sec_id", "valid_to"
    )
    dates = mapped.select("date").unique().sort("date").with_columns(_prev=pl.col("date"))
    cand = (
        unmapped.select("permno", "date", pl.col("returns").alias("pred_returns"))
        .with_row_index("_rid")
        .join(pm.filter(pl.col("valid_to").is_not_null()), on="permno")
        .filter(pl.col("valid_to") < pl.col("date"))
        .sort("_rid", "valid_to")
        .unique("_rid", keep="last")
        .sort("date")
        .join_asof(dates, on="date", strategy="backward", allow_exact_matches=False)
        .filter(pl.col("_prev").is_null() | (pl.col("valid_to") >= pl.col("_prev")))
    )
    return (
        cand.join(mapped.select("sec_id", "date").unique(), on=["sec_id", "date"])
        .sort("sec_id", "date", "permno")
        .unique(["sec_id", "date"], keep="first")
        .select("sec_id", "date", "pred_returns")
    )


def build_year(
    dsf: pl.LazyFrame,
    id_map: pl.DataFrame,
    taq: pl.LazyFrame | None,
    listings: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Panel rows for the CRSP rows in ``dsf`` (one year). Returns (panel, stats)."""
    # Normalize first: decimals become float64 up front. Polars segfaults (Windows) when sorting,
    # de-duplicating or joining year-sized frames that still carry the Decimal columns.
    # close: dlyclose; only a positive bid/ask midpoint (dlyprcflg 'BA') stands in when it is null.
    # Delisting pseudo-rows (PSEUDO_FLAGS) keep close null; their return stays.
    base = dsf.select(
        pl.col("permno").cast(pl.Int64),
        pl.col("dlycaldt").alias("date"),
        _f("dlyopen").alias("open"),
        _f("dlyhigh").alias("high"),
        _f("dlylow").alias("low"),
        pl.coalesce(
            _f("dlyclose"),
            pl.when((pl.col("dlyprcflg") == "BA") & (_f("dlyprc") > 0)).then(_f("dlyprc")),
        ).alias("close"),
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
        pl.col("dlyprcflg").is_in(PSEUDO_FLAGS).fill_null(False).alias("_pseudo"),
    ).collect()
    all_rows = _permno_sec(base, id_map)
    mapped = all_rows.filter(pl.col("sec_id").is_not_null())
    unmapped = all_rows.filter(pl.col("sec_id").is_null())
    handoff = _handoff_returns(unmapped, mapped, id_map)
    merged = handoff.height
    dropped_unmapped = unmapped.height - merged
    # a delisting pseudo-row or a no-volume row never wins over a real trading row
    deduped = (
        mapped.with_columns(_novol=pl.col("volume").is_null())
        .sort("sec_id", "date", "_pseudo", "_novol", "permno")
        .unique(["sec_id", "date"], keep="first", maintain_order=True)
        .drop("_novol")
    )
    dup = mapped.height - deduped.height
    out = (
        deduped.join(handoff, on=["sec_id", "date"], how="left")
        .with_columns(returns=pl.coalesce("returns", "pred_returns"))
        .drop("permno", "pred_returns")
        .lazy()
    )
    if taq is not None:
        out = out.join(_taq_vwap(taq, id_map, listings), on=["sec_id", "date"], how="left")
        # CRSP says the security did not trade (pseudo-row, no volume, no close): a TAQ row under its symbol belongs
        # to someone else (recycled/stale ticker), so it must not price this row. Same when the RTH vwap is outside
        # CRSP's day range: another security behind the symbol, or bad prints.
        lo, hi = pl.col("low") * (1 - VWAP_RANGE_TOL), pl.col("high") * (1 + VWAP_RANGE_TOL)
        off_range = ((pl.col("vwap_rth") < lo) | (pl.col("vwap_rth") > hi)).fill_null(False)
        no_trade = pl.col("_pseudo") | pl.col("volume").is_null() | pl.col("close").is_null() | off_range
        out = out.with_columns(**{k: pl.when(no_trade).then(None).otherwise(pl.col(k)) for k in NO_VWAP})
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
    return df, {
        "dropped_unmapped": dropped_unmapped,
        "handoff_merged": merged,
        "duplicate_keys_dropped": dup,
        "rows": df.height,
    }


def build_equity_daily(
    client: LakeClient, out_root: Path | None = None, years: range = DEFAULT_YEARS
) -> list[Path]:
    """Build the yearly panels locally, then upload all of them (never a half-updated prefix)."""
    out_root = Path(out_root) if out_root is not None else client.local_path(UPLOAD_PREFIX.rstrip("/"))
    check_mirror_destinations(*(out_root / f"year={year}.{suffix}"
                                for year in years for suffix in ("parquet", "meta.json")))
    refuse_inside_git([out_root], "the equity panel")
    out_root.mkdir(parents=True, exist_ok=True)
    master_dir = Path(client.mirror(MASTER_PREFIX))
    id_map = pl.read_parquet(master_dir / "id_map.parquet")
    listings = pl.read_parquet(master_dir / "listings.parquet")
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
        df, stats = build_year(year_rows, id_map, taq, listings)
        if df.is_empty():
            log.info("%d: no rows, skipped", year)
            continue
        log.info(
            "%d: %s rows, dropped_unmapped=%d, handoff_merged=%d, duplicate_keys_dropped=%d, taq=%s",
            year, f"{df.height:,}", stats["dropped_unmapped"], stats["handoff_merged"], stats["duplicate_keys_dropped"], taq is not None,
        )
        path = out_root / f"year={year}.parquet"
        meta = out_root / f"year={year}.meta.json"
        clear_etag(path), clear_etag(meta)  # rewritten locally: the mirrored ETags no longer describe them
        df.write_parquet(path)
        meta.write_text(
            json.dumps(
                {
                    "year": year,
                    "inputs": {
                        "dsf": DSF_KEY,
                        "master": [MASTER_PREFIX + "id_map.parquet", MASTER_PREFIX + "listings.parquet"],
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
