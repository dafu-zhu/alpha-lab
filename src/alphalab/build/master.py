"""Alphalab security master: lake master (2021-01-04+) extended back to 2009 with CRSP.

Conventions
-----------
* ``sec_id`` is the lake master's ``sec_id`` where the lake knows the CRSP permno,
  otherwise the permno itself.
* All ranges are inclusive on both ends; a null end means open. (The lake's own
  ``listings.valid_to`` is exclusive and is converted on the way in.)
* Pre-lake history comes from CRSP and is clipped to ``[HISTORY_START, LAKE_START - 1 day]``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import subprocess
from pathlib import Path

import polars as pl

from alphalab.lake.client import LakeClient, check_mirror_destinations, clear_etag
from alphalab.lake.sessions import crsp_sessions

log = logging.getLogger(__name__)

HISTORY_START = dt.date(2009, 1, 1)
LAKE_START = dt.date(2021, 1, 4)
CRSP_END = LAKE_START - dt.timedelta(days=1)
FAR_FUTURE = dt.date(9999, 12, 31)
UPLOAD_PREFIX = "alphalab/master/"
WRDS = "data/wrds_us/"
LAKE_MASTER = "reference/equity/master/"

RAW_KEYS = {
    "lake_securities": LAKE_MASTER + "securities.parquet",
    "lake_listings": LAKE_MASTER + "listings.parquet",
    "lake_id_map": LAKE_MASTER + "id_map.parquet",
    "stocknames": WRDS + "crsp_m_stock/stocknames_v2/",
    "dsf_v2": WRDS + "crsp_m_stock/dsf_v2/",
    "ccm": WRDS + "crsp_a_ccm/ccmxpf_lnkhist/",
    "hgic": WRDS + "comp/co_hgic/",
    "ibcrsphist": WRDS + "wrdsapps_link_crsp_ibes/ibcrsphist/",
    "opcrsphist": WRDS + "wrdsapps_link_crsp_optionm/opcrsphist/",
    "taqmclink": WRDS + "wrdsapps_link_crsp_taqm/taqmclink/",
}
# lake id_map is read only for its permno entries (sec_id resolution); other ids are
# re-derived from the raw sources.

CRSP_EXCHANGE = {"N": "NYSE", "A": "AMEX", "Q": "NASDAQ", "R": "ARCA", "B": "BATS", "I": "IEX"}
CRSP_SECURITY_TYPE = {"COM": "common_stock", "ETF": "etf", "CEF": "closed_end_fund"}
IBES_MAX_SCORE = 5  # ibcrsphist score 1 = best; 6 = weak match
UTC_US = pl.Datetime("us", "UTC")
ID_COLS = ["sec_id", "id_type", "id_value", "valid_from", "valid_to", "source", "available_at"]
OPEN = pl.lit(None, dtype=pl.Date)


def avail_at(col: str) -> pl.Expr:
    """Midnight America/New_York on a date column, in UTC (approximates knowledge time by effective date)."""
    return (
        pl.col(col)
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone("America/New_York")
        .dt.convert_time_zone("UTC")
        .alias("available_at")
    )


def symbol_expr() -> pl.Expr:
    """Lake ticker format: sym_root, plus " " + sym_suffix when a suffix exists."""
    has_suffix = pl.col("sym_suffix").is_not_null() & (pl.col("sym_suffix") != "")
    return pl.when(has_suffix).then(pl.col("sym_root") + " " + pl.col("sym_suffix")).otherwise(pl.col("sym_root"))


class MasterBuildError(Exception):
    """Raised when the inputs cannot be combined under the master's rules."""


# --------------------------------------------------------------------- helpers
def collapse_ranges(lf: pl.LazyFrame, keys: list[str], start: str = "valid_from", end: str = "valid_to") -> pl.LazyFrame:
    """Merge overlapping or day-adjacent ranges per key. Null end = open."""
    lf = lf.with_columns(pl.col(end).fill_null(FAR_FUTURE)).sort([*keys, start])
    prev_end = pl.col(end).cum_max().shift(1).over(keys)
    new_island = prev_end.is_null() | (pl.col(start) > prev_end + pl.duration(days=1))
    return (
        lf.with_columns(_island=new_island.cast(pl.Int64).cum_sum().over(keys))
        .group_by([*keys, "_island"])
        .agg(pl.col(start).min(), pl.col(end).max())
        .with_columns(pl.when(pl.col(end) == FAR_FUTURE).then(None).otherwise(pl.col(end)).alias(end))
        .select([*keys, start, end])
    )


def assert_no_overlap(df: pl.DataFrame, start: str = "valid_from", end: str = "valid_to") -> None:
    """Raise if any sec_id has two ranges covering the same date."""
    d = df.sort("sec_id", start).with_columns(
        _prev=pl.col(end).fill_null(FAR_FUTURE).cum_max().shift(1).over("sec_id")
    )
    bad = d.filter(pl.col("_prev").is_not_null() & (pl.col(start) <= pl.col("_prev")))
    if bad.height:
        raise MasterBuildError(f"{bad.height} overlapping ranges, e.g. sec_id {bad['sec_id'][0]}")


def resolve_sec_ids(
    lake_securities: pl.DataFrame, crsp_permnos: pl.Series, lake_id_map: pl.DataFrame | None = None
) -> pl.DataFrame:
    """permno -> sec_id, with a ``predecessor`` flag. Rules, in order:

    1. the lake id_map's permno entry;
    2. the lake security whose ``permno`` equals P;
    3. a lake sec_id S == P: if that security has a different non-null permno it is the same
       entity under its predecessor permno (predecessor=True); a null permno is a genuine
       collision and raises;
    4. otherwise sec_id = P.
    """
    perm = crsp_permnos.cast(pl.Int64).unique().to_frame("permno")
    by_id_map = (
        lake_id_map.filter(pl.col("key_type") == "permno").select(
            pl.col("key").cast(pl.Int64).alias("permno"), pl.col("sec_id").cast(pl.Int64)
        )
        if lake_id_map is not None
        else pl.DataFrame(schema={"permno": pl.Int64, "sec_id": pl.Int64})
    )
    by_sec = lake_securities.filter(pl.col("permno").is_not_null()).select(
        pl.col("permno").cast(pl.Int64), pl.col("sec_id").cast(pl.Int64)
    )
    known = pl.concat([by_id_map, by_sec]).unique("permno", keep="first", maintain_order=True)
    rest = perm.join(known, on="permno", how="anti")
    lake_ids = lake_securities.select(
        pl.col("sec_id").cast(pl.Int64).alias("permno"), pl.col("permno").alias("lake_permno")
    )
    hit = rest.join(lake_ids, on="permno")  # lake sec_id S == P
    clash = hit.filter(pl.col("lake_permno").is_null())["permno"].sort().to_list()
    if clash:
        raise MasterBuildError(
            f"{len(clash)} CRSP permnos equal a lake-generated sec_id (null permno): {clash[:20]}"
        )
    fresh = rest.with_columns(sec_id=pl.col("permno"))  # rules 3 (predecessor) and 4
    out = pl.concat([known.join(perm, on="permno", how="semi"), fresh])
    # predecessor: the resolved sec_id's lake security carries a different permno
    lake_perm = lake_securities.select(pl.col("sec_id").cast(pl.Int64), pl.col("permno").alias("lake_permno"))
    out = out.join(lake_perm, on="sec_id", how="left").with_columns(
        predecessor=pl.col("lake_permno").is_not_null() & (pl.col("lake_permno") != pl.col("permno"))
    )
    return out.select("permno", "sec_id", "predecessor").sort("permno")


# -------------------------------------------------------------------- listings
def _crsp_rows(crsp_names: pl.LazyFrame, sec_map: pl.LazyFrame, clip_end: bool = True) -> pl.LazyFrame:
    """CRSP name rows with sec_id, clipped to [HISTORY_START, CRSP_END] (end clip optional)."""
    return (
        crsp_names.with_columns(pl.col("permno").cast(pl.Int64))
        .join(sec_map.select("permno", "sec_id"), on="permno")
        .with_columns(
            valid_from=pl.col("namedt").clip(lower_bound=HISTORY_START),
            valid_to=pl.col("nameenddt").clip(upper_bound=CRSP_END) if clip_end else pl.col("nameenddt"),
        )
        .filter(pl.col("valid_from") <= pl.col("valid_to"))
    )


def taq_spellings(taq: pl.LazyFrame) -> pl.LazyFrame:
    """Per (permno, ticker, lake-format symbol): first and last date TAQ shows that spelling."""
    return (
        taq.select(
            pl.col("permno").cast(pl.Int64),
            "ticker",
            "sym_root",
            pl.col("sym_suffix").fill_null(""),
            symbol_expr().alias("symbol"),
            "date",
        )
        .group_by("permno", "ticker", "sym_root", "sym_suffix", "symbol")
        .agg(pl.col("date").min().alias("first_seen"), pl.col("date").max().alias("last_seen"))
    )


NEAR_END_DAYS = 31


def _spelling_rank(ticker: str = "ticker") -> pl.Expr:
    """0: spelling equals the CRSP ticker; 1: ticker plus one class letter A-D; 2: anything else."""
    cls = pl.col("sym_suffix").str.contains(r"^[A-D]$")
    return (
        pl.when((pl.col("sym_suffix") == "") & (pl.col("symbol") == pl.col(ticker)))
        .then(0)
        .when(cls & ((pl.col("sym_root") == pl.col(ticker)) | ((pl.col("sym_root") + pl.col("sym_suffix")) == pl.col(ticker))))
        .then(1)
        .otherwise(2)
    )


def pick_spellings(rows: pl.LazyFrame, spellings: pl.LazyFrame) -> pl.LazyFrame:
    """Add ``symbol`` to CRSP rows (permno, ticker, valid_from, valid_to) from date-aware TAQ spellings.

    A spelling qualifies if TAQ saw it inside the row's dates and still near the row's end. Ranks 0-1
    only (never preferred / when-issued suffixes); ties break on most overlap, then symbol.
    """
    keyed = rows.with_row_index("_rid")
    cand = (
        keyed.select("_rid", "permno", "ticker", "valid_from", "valid_to")
        .join(spellings, on=["permno", "ticker"])
        .filter(
            (pl.col("first_seen") <= pl.col("valid_to"))
            & (pl.col("last_seen") >= pl.col("valid_from"))
            & (pl.col("last_seen") >= pl.col("valid_to") - pl.duration(days=NEAR_END_DAYS))
        )
        .with_columns(
            _rank=_spelling_rank(),
            _overlap=(
                pl.min_horizontal("last_seen", "valid_to") - pl.max_horizontal("first_seen", "valid_from")
            ).dt.total_days(),
        )
        .filter(pl.col("_rank") <= 1)
        .sort("_rid", "_rank", pl.col("_overlap"), "symbol", descending=[False, False, True, False])
        .group_by("_rid", maintain_order=True)
        .agg(pl.col("symbol").first())
    )
    return keyed.join(cand, on="_rid", how="left").drop("_rid")


def build_listings(
    crsp_names: pl.LazyFrame,
    lake_listings: pl.LazyFrame,
    sec_map: pl.LazyFrame,
    spellings: pl.LazyFrame | None = None,
) -> pl.DataFrame:
    # CRSP marks non-trading periods tradingstatusflg='X' (null ticker); they are not listings
    trading = crsp_names.filter(pl.col("tradingstatusflg").is_null() | (pl.col("tradingstatusflg") != "X"))
    rows = _crsp_rows(trading, sec_map)
    if spellings is not None:
        rows = pick_spellings(rows, spellings)
    else:
        rows = rows.with_columns(symbol=pl.lit(None, dtype=pl.String))
    # no TAQ row: reuse the lake's own spelling of the same ticker for this security (CRSP drops the space)
    spelled = (
        lake_listings.select("sec_id", pl.col("ticker").alias("lake_ticker"))
        .filter(pl.col("lake_ticker").str.contains(" "))
        .unique()
        .with_columns(ticker=pl.col("lake_ticker").str.replace_all(" ", ""))
    )
    rows = rows.join(spelled, on=["sec_id", "ticker"], how="left")
    crsp = rows.select(
        "sec_id",
        pl.coalesce("symbol", "lake_ticker", "ticker").alias("ticker"),
        pl.col("primaryexch").replace_strict(CRSP_EXCHANGE, default="OTHER").alias("exchange"),
        pl.col("shareclass").alias("share_class"),
        "valid_from",
        "valid_to",
        pl.lit("crsp:stocknames_v2").alias("source"),
        avail_at("valid_from"),  # effective date, not the WRDS pull time
    )
    lake = lake_listings.filter(pl.col("valid_from") >= LAKE_START).select(
        "sec_id",
        "ticker",
        "exchange",
        pl.lit(None, dtype=pl.String).alias("share_class"),
        "valid_from",
        # lake valid_to is exclusive; the master is inclusive
        (pl.col("valid_to") - pl.duration(days=1)).alias("valid_to"),
        pl.concat_str(pl.lit("lake:"), pl.col("source")).alias("source"),
        pl.col("available_at").cast(UTC_US),
    )
    out = pl.concat([crsp, lake]).sort("sec_id", "valid_from").collect()
    assert_no_overlap(out)
    return out


# ------------------------------------------------------------------ securities
def build_securities(lake_securities: pl.DataFrame, crsp_names: pl.LazyFrame, sec_map: pl.DataFrame) -> pl.DataFrame:
    lake = lake_securities.select(
        "sec_id",
        pl.col("permno").cast(pl.Int64),
        pl.col("permco").cast(pl.Int64),
        "name",
        "security_type",
        pl.col("first_trading_date").alias("first_date"),
        pl.col("last_trading_date").alias("last_date"),
        pl.concat_str(pl.lit("lake:"), pl.col("sources")).alias("source"),
        pl.col("available_at").cast(UTC_US),
    )
    lake_permnos = lake_securities.filter(pl.col("permno").is_not_null())["permno"].cast(pl.Int64)
    crsp = (
        crsp_names.with_columns(pl.col("permno").cast(pl.Int64))
        .filter(pl.col("nameenddt") >= HISTORY_START)
        .join(sec_map.lazy(), on="permno")
        .filter(~pl.col("permno").is_in(lake_permnos.implode()))
        .filter(~pl.col("sec_id").is_in(lake_securities["sec_id"].implode()))
        .sort("permno", "namedt")
        .group_by("permno", maintain_order=True)
        .agg(
            pl.col("sec_id").last(),
            pl.col("permco").last().cast(pl.Int64),
            pl.col("issuernm").last().alias("name"),
            pl.col("securitysubtype").last().replace_strict(CRSP_SECURITY_TYPE, default="other").alias("security_type"),
            pl.col("namedt").min().alias("first_date"),
            pl.col("nameenddt").max().alias("last_date"),
            pl.col("available_at").max().cast(UTC_US),
        )
        .with_columns(source=pl.lit("crsp:stocknames_v2"))
        .select(lake.columns)
        .collect()
    )
    out = pl.concat([lake, crsp]).sort("sec_id")
    if out["sec_id"].is_duplicated().any():
        raise MasterBuildError("duplicate sec_id in securities")
    return out


# ----------------------------------------------------------------------- id_map
def taq_ranges(taq: pl.LazyFrame) -> pl.LazyFrame:
    """Daily (date, sym_root, sym_suffix, permno) rows -> (permno, id_value, valid_from, valid_to).

    "Consecutive" means consecutive trading days as seen in the table itself.
    """
    t = taq.select("date", pl.col("permno").cast(pl.Int64), symbol_expr().alias("id_value")).unique()
    days = t.select("date").unique().sort("date").with_row_index("rank")
    keys = ["permno", "id_value"]
    t = t.join(days, on="date").sort([*keys, "rank"])
    t = t.with_columns(_island=pl.col("rank") - pl.int_range(pl.len()).over(keys))
    runs = t.group_by([*keys, "_island"]).agg(pl.col("rank").min().alias("r0"), pl.col("rank").max().alias("r1"))
    return (
        runs.join(days.rename({"date": "valid_from", "rank": "r0"}), on="r0")
        .join(days.rename({"date": "valid_to", "rank": "r1"}), on="r1")
        .select("permno", "id_value", "valid_from", "valid_to")
    )


def _typed(lf: pl.LazyFrame, id_type: str, source: str) -> pl.LazyFrame:
    """Columns sec_id, id_value, valid_from, valid_to -> collapsed id_map rows of one type."""
    lf = lf.filter(pl.col("id_value").is_not_null()).with_columns(
        pl.col("id_value").cast(pl.String), pl.lit(id_type).alias("id_type"), pl.lit(source).alias("source")
    )
    out = collapse_ranges(lf, ["sec_id", "id_type", "id_value", "source"])
    return out.with_columns(avail_at("valid_from")).select(ID_COLS)


def cusip8_parts(
    crsp_names: pl.LazyFrame, sec_map: pl.LazyFrame, lake_securities: pl.DataFrame
) -> tuple[pl.LazyFrame, pl.LazyFrame]:
    """Point-in-time cusip8 ranges: (CRSP history, lake continuation).

    CRSP history is clipped only at HISTORY_START, so it stays valid after 2021. The lake cusip8
    continues each security after CRSP's last cusip date (or covers lake-only securities).
    Lake-only lines that clash with CRSP on the same dates are dropped (CRSP wins).
    """
    crsp = _crsp_rows(crsp_names.filter(pl.col("cusip").is_not_null()), sec_map, clip_end=False).select(
        "sec_id", pl.col("cusip").alias("id_value"), "valid_from", "valid_to"
    )
    crsp_last = crsp.group_by("sec_id").agg(pl.col("valid_to").max().alias("_crsp_last"))
    # The lake only knows the current cusip8. It starts the day after CRSP's last cusip date for the
    # security (or at its first trading date / LAKE_START when CRSP has none) and runs to its last
    # trading date, open if active. when-issued lines trade under their parent's CUSIP by design.
    lake = (
        lake_securities.lazy()
        .filter(pl.col("cusip8").is_not_null() & (pl.col("security_type") != "when_issued"))
        .join(crsp_last, on="sec_id", how="left")
        .select(
            "sec_id",
            pl.col("cusip8").alias("id_value"),
            pl.coalesce(
                pl.col("_crsp_last") + pl.duration(days=1),
                pl.max_horizontal(pl.col("first_trading_date").fill_null(LAKE_START), pl.lit(LAKE_START)),
            ).alias("valid_from"),
            pl.when(pl.col("is_active")).then(None).otherwise(pl.col("last_trading_date")).alias("valid_to"),
        )
        .filter(pl.col("valid_to").is_null() | (pl.col("valid_from") <= pl.col("valid_to")))
    )
    # CRSP is authoritative: a lake-only line that shares a cusip8 with a CRSP security on the same dates is dropped
    ref = crsp.select("id_value", pl.col("valid_from").alias("_f"), pl.col("valid_to").fill_null(FAR_FUTURE).alias("_t"))
    clash = (
        lake.join(ref, on="id_value")
        .filter((pl.col("valid_from") <= pl.col("_t")) & (pl.col("_f") <= pl.col("valid_to").fill_null(FAR_FUTURE)))
        .select("sec_id", "id_value", "valid_from")
        .unique()
    )
    lake = lake.join(clash, on=["sec_id", "id_value", "valid_from"], how="anti")
    return crsp, lake


def assert_unique_per_date(id_map: pl.DataFrame, id_type: str) -> None:
    """Raise if one id_value of ``id_type`` maps to two sec_ids on the same date."""
    d = id_map.filter(pl.col("id_type") == id_type).select(
        "sec_id", "id_value", "valid_from", pl.col("valid_to").fill_null(FAR_FUTURE)
    )
    bad = d.join(d, on="id_value", suffix="_b").filter(
        (pl.col("sec_id") < pl.col("sec_id_b"))
        & (pl.col("valid_from") <= pl.col("valid_to_b"))
        & (pl.col("valid_from_b") <= pl.col("valid_to"))
    )
    if bad.height:
        raise MasterBuildError(f"{bad.height} {id_type} overlaps across sec_ids, e.g. {bad['id_value'][0]}")


def build_id_map(
    securities: pl.DataFrame,
    listings: pl.DataFrame,
    crsp_names: pl.LazyFrame,
    lake_securities: pl.DataFrame,
    ccm: pl.LazyFrame,
    ibes: pl.LazyFrame,
    optionm: pl.LazyFrame,
    taq: pl.LazyFrame,
    sec_map: pl.DataFrame,
    predecessors: pl.DataFrame | None = None,
) -> pl.DataFrame:
    smap = sec_map.lazy()
    pred = (predecessors if predecessors is not None else sec_map.clear()).lazy().select("permno", "sec_id")
    pred_rows = (
        crsp_names.with_columns(pl.col("permno").cast(pl.Int64))
        .join(pred, on="permno")
        .group_by("sec_id", "permno")
        .agg(
            pl.col("namedt").min().clip(lower_bound=HISTORY_START).alias("valid_from"),
            pl.col("nameenddt").max().alias("valid_to"),
        )
        .select("sec_id", pl.col("permno").alias("id_value"), "valid_from", "valid_to")
    )

    def via_permno(lf: pl.LazyFrame, col: str = "permno") -> pl.LazyFrame:
        return lf.with_columns(pl.col(col).cast(pl.Int64).alias("permno")).join(smap, on="permno")

    def static(df: pl.DataFrame, col: str, id_type: str, source: str) -> pl.LazyFrame:
        # permanent identifiers: valid from the security's first date, never closed
        lf = df.lazy().filter(pl.col(col).is_not_null()).select(
            "sec_id", pl.col(col).alias("id_value"), pl.col("first_date").alias("valid_from"), OPEN.alias("valid_to")
        )
        return _typed(lf, id_type, source)

    lake_first = lake_securities.select("sec_id", "cik", "composite_figi", pl.col("first_trading_date").alias("first_date"))
    cusip_crsp, cusip_lake = cusip8_parts(crsp_names, smap, lake_securities)
    parts = [
        _typed(pred_rows, "permno", "crsp_ciz+lake_predecessor"),
        static(securities, "permno", "permno", "master:securities"),
        static(securities, "permco", "permco", "master:securities"),
        static(lake_first, "cik", "cik", "lake:securities"),
        static(lake_first, "composite_figi", "figi", "lake:securities"),
        _typed(cusip_crsp, "cusip8", "crsp:stocknames_v2"),
        _typed(cusip_lake, "cusip8", "lake:securities"),
        _typed(
            listings.lazy().select("sec_id", pl.col("ticker").alias("id_value"), "valid_from", "valid_to"),
            "ticker", "master:listings",
        ),
        _typed(
            via_permno(
                ccm.filter(
                    pl.col("linktype").is_in(["LU", "LC"])
                    & pl.col("linkprim").is_in(["P", "C"])
                    & pl.col("lpermno").is_not_null()
                ),
                "lpermno",
            ).select("sec_id", pl.col("gvkey").alias("id_value"), pl.col("linkdt").alias("valid_from"), pl.col("linkenddt").alias("valid_to")),
            "gvkey", "ccm",
        ),
        _typed(
            via_permno(ibes.filter(pl.col("score") <= IBES_MAX_SCORE)).select(
                "sec_id", pl.col("ticker").alias("id_value"), pl.col("sdate").alias("valid_from"), pl.col("edate").alias("valid_to")
            ),
            "ibes_ticker", "wrdsapps_link_crsp_ibes",
        ),
        _typed(
            via_permno(optionm).select(
                "sec_id",
                pl.col("secid").cast(pl.Int64).alias("id_value"),
                pl.col("sdate").alias("valid_from"),
                pl.col("edate").alias("valid_to"),
            ),
            "om_secid", "wrdsapps_link_crsp_optionm",
        ),
        _typed(via_permno(taq_ranges(taq)).select("sec_id", "id_value", "valid_from", "valid_to"), "taq_symbol", "wrdsapps_link_crsp_taqm"),
    ]
    return pl.concat(parts).sort("sec_id", "id_type", "valid_from", "id_value").collect(engine="streaming")


# --------------------------------------------------------------- classification
def gics_via_ccm(hgic: pl.LazyFrame, ccm: pl.LazyFrame, sec_map: pl.LazyFrame) -> pl.DataFrame:
    """GICS per sec_id over the intersection of the Compustat industry range and the CCM link range."""
    links = (
        ccm.filter(
            pl.col("linktype").is_in(["LU", "LC"]) & pl.col("linkprim").is_in(["P", "C"]) & pl.col("lpermno").is_not_null()
        )
        .with_columns(permno=pl.col("lpermno").cast(pl.Int64))
        .join(sec_map.select("permno", "sec_id"), on="permno")
        .select("gvkey", "sec_id", "linkdt", "linkenddt")
    )
    return (
        hgic.filter(pl.col("indtype") == "GICS")
        .join(links, on="gvkey")
        .with_columns(
            date_from=pl.max_horizontal("indfrom", "linkdt"),
            # min_horizontal skips nulls, so an open side drops out; both open stays null
            date_to=pl.min_horizontal("indthru", "linkenddt"),
        )
        .filter(pl.col("date_to").is_null() | (pl.col("date_from") <= pl.col("date_to")))
        .select(
            "sec_id",
            "date_from",
            "date_to",
            pl.col("gsector").alias("sector"),
            pl.col("gind").alias("industry"),
            pl.col("gsubind").alias("subindustry"),
        )
        .unique()
        .sort("sec_id", "date_from")
        .collect()
    )


def build_classification(gics: pl.DataFrame, listings: pl.DataFrame) -> pl.DataFrame:
    """Keep GICS only while listed; attach the listing exchange, splitting where it changes."""
    ex = collapse_ranges(listings.lazy().select("sec_id", "exchange", "valid_from", "valid_to"), ["sec_id", "exchange"])
    return (
        gics.lazy()
        .join(ex, on="sec_id")
        .with_columns(
            lo=pl.max_horizontal("date_from", "valid_from"),
            hi=pl.min_horizontal("date_to", "valid_to"),
        )
        .filter(pl.col("hi").is_null() | (pl.col("lo") <= pl.col("hi")))
        .select(
            "sec_id",
            pl.col("lo").alias("date_from"),
            pl.col("hi").alias("date_to"),
            "sector",
            "industry",
            "subindustry",
            "exchange",
        )
        .with_columns(source=pl.lit("wrds:comp.co_hgic+crsp_a_ccm"), **{"available_at": avail_at("date_from")})
        .sort("sec_id", "date_from")
        .collect()
    )


# ------------------------------------------------------------------------ build
def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=Path(__file__).parent
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _scan(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(str(Path(path) / "part-*.parquet"))


def build_master(client: LakeClient, out_root: Path | None = None) -> dict[str, Path]:
    """Build all master tables, write them locally, then upload.

    Default ``out_root`` is the mirror path of ``alphalab/master/`` so local files match S3 keys.
    """
    out_root = Path(out_root) if out_root is not None else client.local_path(UPLOAD_PREFIX.rstrip("/"))
    check_mirror_destinations(*(out_root / f"{name}.{suffix}"
                                for name in ("securities", "listings", "id_map", "classification", "calendar")
                                for suffix in ("parquet", "meta.json")))
    out_root.mkdir(parents=True, exist_ok=True)
    dirs = {name: client.mirror(key) for name, key in RAW_KEYS.items()}
    lake_sec = pl.read_parquet(dirs["lake_securities"])
    lake_lst = pl.scan_parquet(dirs["lake_listings"])
    names = _scan(dirs["stocknames"])
    ccm, hgic, taq = _scan(dirs["ccm"]), _scan(dirs["hgic"]), _scan(dirs["taqmclink"])

    crsp_permnos = (
        names.filter(pl.col("nameenddt") >= HISTORY_START)
        .select(pl.col("permno").cast(pl.Int64))
        .unique()
        .collect()["permno"]
    )
    resolved = resolve_sec_ids(lake_sec, crsp_permnos, pl.read_parquet(dirs["lake_id_map"]))
    sec_map = resolved.select("permno", "sec_id")
    predecessors = resolved.filter(pl.col("predecessor"))
    log.info("predecessor permnos mapped to lake sec_ids: %d", predecessors.height)
    for r in predecessors.head(20).iter_rows(named=True):
        log.info("  permno %d -> sec_id %d", r["permno"], r["sec_id"])

    listings = build_listings(names, lake_lst, sec_map.lazy(), taq_spellings(taq))
    securities = build_securities(lake_sec, names, sec_map)
    id_map = build_id_map(
        securities, listings, names, lake_sec, ccm, _scan(dirs["ibcrsphist"]), _scan(dirs["opcrsphist"]),
        taq, sec_map, predecessors,
    )
    assert_unique_per_date(id_map, "cusip8")
    classification = build_classification(gics_via_ccm(hgic, ccm, sec_map.lazy()), listings)
    calendar = (
        pl.DataFrame({"date": [d for d in crsp_sessions(client) if d >= HISTORY_START]}, schema={"date": pl.Date})
        .with_columns(source=pl.lit("crsp_ciz:dsf_v2"), **{"available_at": avail_at("date")})
    )

    tables = {
        "securities": securities,
        "listings": listings,
        "id_map": id_map,
        "classification": classification,
        "calendar": calendar,
    }
    meta_base = {
        "raw_keys": RAW_KEYS,
        "ranges": "inclusive [from, to]; null end = open",
        "available_at_note": (
            "id_map, classification and calendar available_at approximate knowledge time by the effective "
            "date (range start, midnight America/New_York in UTC); co_hgic has no announcement date"
        ),
        "predecessor_permnos": predecessors.height,
        "git_commit": _git_commit(),
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    # write everything first, upload after: a failure never leaves two builds' tables on S3
    paths: dict[str, Path] = {}
    uploads: list[tuple[Path, str]] = []
    for name, df in tables.items():
        path = out_root / f"{name}.parquet"
        meta = out_root / f"{name}.meta.json"
        clear_etag(path), clear_etag(meta)  # rewritten locally: the mirrored ETags no longer describe them
        df.write_parquet(path)
        meta.write_text(json.dumps({**meta_base, "table": name, "rows": df.height}, indent=2))
        uploads += [(path, UPLOAD_PREFIX + path.name), (meta, UPLOAD_PREFIX + meta.name)]
        paths[name] = path
    for local, key in uploads:
        client.put_file(local, key)
    return paths
