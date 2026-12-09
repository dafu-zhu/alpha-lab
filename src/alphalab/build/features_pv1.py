"""BRAIN pv1 fields as wide date x sec_id matrices.

Layout: ``alphalab/features/<field>/year=YYYY.parquet`` plus ``year=YYYY.meta.json``. Column ``date`` (Date)
then one column per security, named ``str(sec_id)``, ascending by sec_id. A year file holds every sec_id with
at least one panel row in that year. Numeric fields are Float64; group/code fields are Int64. Prices are raw
(unadjusted): back-adjustment with ``adjfactor`` happens when the FeatureStore loads them.

Conventions
-----------
* ``adv20`` on day t = mean of ``volume_s · cumfacshr_s / cumfacshr_t`` over the non-null ``volume`` values of
  the 20 panel sessions s before t (t itself excluded: BRAIN's adv20, calibration batch 4, where
  ``adv20 / ts_mean(volume, 20)`` differs from 1 for nearly every name and the one-session-earlier window
  reproduces BRAIN's PnL): shares in day t's own share basis, like t's ``volume``, so a split inside the
  window does not mix bases (the FeatureStore's share adjustment of day t then applies to both alike). Null if
  fewer than ``ADV_MIN_OBS`` (10) volumes are non-null. Sessions are the panel's calendar, so a session where
  the security has no row is a missing value, not a shorter window.
  Prior-year sessions warm the window up. For the conversion only, a null or non-positive ``cumfacshr`` is
  carried within the security (see ``_adv20``).
* ``sector`` / ``industry`` / ``subindustry`` are the integer GICS codes (2/6/8 digits) of the classification
  range containing the date (inclusive bounds, null end = open); null outside any range.
* ``exchange`` maps the panel's CRSP ``primaryexch`` letter through ``EXCHANGE_CODES``; any other letter is
  ``EXCHANGE_OTHER``; a null label stays null.
* ``market``, ``country`` and ``currency`` are 1 wherever the security has a panel row (USA / USD).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import polars as pl

from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient, check_mirror_destinations, clear_etag

log = logging.getLogger(__name__)

PANEL_PREFIX = "alphalab/panel/equity_daily/"
CLASSIFICATION_KEY = "alphalab/master/classification.parquet"
UPLOAD_PREFIX = "alphalab/features/"
DEFAULT_YEARS = range(2009, 2027)
ADV_WINDOW = 20
ADV_MIN_OBS = 10
WARMUP_START = (11, 1)  # prior-year rows kept as warm-up: Nov 1 onward cover the 20 sessions before Jan 2

# CRSP primaryexch letter -> code
EXCHANGE_CODES = {"N": 1, "A": 2, "Q": 3, "R": 4, "B": 5}  # NYSE, NYSE American, NASDAQ, NYSE Arca, BATS
EXCHANGE_OTHER = 9

PASSTHROUGH = {  # field -> panel column
    "open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume",
    "vwap": "vwap_rth", "_vwap_all": "vwap_all", "returns": "returns", "cap": "cap", "sharesout": "sharesout",
    "adjfactor": "cumfacpr", "_cumfacshr": "cumfacshr", "dividend": "dividend", "split": "split",
}
GROUPS = ("sector", "industry", "subindustry")
CONSTANTS = ("market", "country", "currency")
FIELDS = (
    "open", "high", "low", "close", "volume", "vwap", "_vwap_all", "returns", "adv20", "cap", "sharesout",
    "adjfactor", "_cumfacshr", "dividend", "split", *GROUPS, "exchange", *CONSTANTS,
)
RULES = {
    **{k: f"panel.{v}" for k, v in PASSTHROUGH.items()},
    "adv20": (f"mean of non-null volume_s * cumfacshr_s / cumfacshr_t over the {ADV_WINDOW} sessions before day t "
              f"(day t excluded), null if < {ADV_MIN_OBS} (shares, day-t basis)"),
    **{g: f"GICS {g} code as of date from classification (Int64)" for g in GROUPS},
    "exchange": "panel.exchange via EXCHANGE_CODES; other letters -> EXCHANGE_OTHER",
    **{c: "1 where the security has a panel row" for c in CONSTANTS},
}
PANEL_COLS = ["date", "sec_id", "exchange", *dict.fromkeys(PASSTHROUGH.values())]


def _to_wide(long: pl.DataFrame, field: str, columns: list[int]) -> pl.DataFrame:
    """Pivot (date, sec_id, <field>) to wide with exactly ``columns`` (ascending), missing ones null."""
    dtype = long.schema[field]
    wide = long.pivot(on="sec_id", index="date", values=field, aggregate_function="first").sort("date")
    names = [str(c) for c in columns]
    have = set(wide.columns)
    return wide.select(
        "date", *[pl.col(n) if n in have else pl.lit(None, dtype=dtype).alias(n) for n in names]
    )


def _write(wide: pl.DataFrame, field: str, out_dir: Path, year: int, meta: dict | None) -> Path:
    field_dir = Path(out_dir) / field
    path = field_dir / f"year={year}.parquet"
    meta_path = field_dir / f"year={year}.meta.json"
    check_mirror_destinations(path, meta_path)
    field_dir.mkdir(parents=True, exist_ok=True)
    clear_etag(path), clear_etag(meta_path)  # rewritten locally: the mirrored ETags no longer describe them
    wide.write_parquet(path)
    info = {"field": field, "year": year, "rows": wide.height, "columns": wide.width - 1, **(meta or {})}
    meta_path.write_text(json.dumps(info, indent=2))
    return path


def write_wide(
    df_long: pl.DataFrame,
    field: str,
    out_dir: Path,
    columns: list[int] | None = None,
    meta: dict | None = None,
) -> Path:
    """Write one year of ``field`` as ``<out_dir>/<field>/year=YYYY.parquet`` (+ ``.meta.json``).

    ``df_long``: columns ``date``, ``sec_id`` and a value column named ``field``; all dates in one calendar
    year. ``columns``: sec_ids to emit (default: those present); output order is ascending, absent ones null.
    ``meta`` entries are merged into the meta JSON next to the parquet. Returns the parquet path.
    """
    years = df_long["date"].dt.year().unique().to_list()
    if len(years) != 1:
        raise ValueError(f"df_long must cover exactly one year, got {years}")
    cols = sorted(set(columns) if columns is not None else set(df_long["sec_id"].to_list()))
    return _write(_to_wide(df_long, field, cols), field, out_dir, years[0], meta)


def _group_codes(cur: pl.DataFrame, classification: pl.DataFrame) -> pl.DataFrame:
    """(date, sec_id, sector, industry, subindustry) Int64 as of date; null outside any range."""
    keys = cur.select("date", "sec_id").sort("date")
    rng = classification.select(
        "sec_id", "date_from", "date_to", *[pl.col(g).cast(pl.Int64) for g in GROUPS]
    ).sort("date_from")
    out = keys.join_asof(rng, left_on="date", right_on="date_from", by="sec_id", strategy="backward", check_sortedness=False)
    expired = pl.col("date_to").is_not_null() & (pl.col("date") > pl.col("date_to"))
    return out.with_columns(*[pl.when(expired).then(None).otherwise(pl.col(g)).alias(g) for g in GROUPS])


def _exchange_code(cur: pl.DataFrame) -> pl.Series:
    ex = pl.col("exchange")
    return cur.select(
        pl.when(ex.is_null())
        .then(None)
        .otherwise(ex.replace_strict(EXCHANGE_CODES, default=EXCHANGE_OTHER, return_dtype=pl.Int64))
        .cast(pl.Int64)
        .alias("exchange")
    )["exchange"]


def _adv20(vol: pl.DataFrame, fac: pl.DataFrame) -> pl.DataFrame:
    """Wide adv20 in each day's own share basis: mean of volume_s · cumfacshr_s / cumfacshr_t over the window of
    the ``ADV_WINDOW`` sessions before t (t excluded).

    ``vol`` and ``fac`` (cumfacshr) are aligned wide frames sorted by date. For the conversion only, a non-positive
    or null factor is carried within the security (forward, then backward for leading nulls); a security with no
    factor at all is not converted (factor 1). The window and the min-observation rule count non-null volumes.
    """
    names = vol.columns[1:]
    if not names:
        return vol
    f = fac.select(*[
        pl.when(pl.col(c) > 0).then(pl.col(c)).forward_fill().backward_fill().fill_null(1.0).alias(f"{c}_f")
        for c in names
    ])
    both = pl.concat([vol, f], how="horizontal")
    return both.select(
        "date",
        *[
            ((pl.col(c) * pl.col(f"{c}_f")).rolling_mean(ADV_WINDOW, min_samples=ADV_MIN_OBS).shift(1)
             / pl.col(f"{c}_f"))
            .alias(c)
            for c in names
        ],
    )


def build_pv1(
    panel: pl.LazyFrame,
    classification: pl.DataFrame,
    out_root: Path,
    years: range,
    fields: set[str] | None = None,
) -> list[str]:
    """Write every pv1 field for ``years`` under ``out_root/<field>/year=YYYY.parquet``; returns field names.

    ``panel``: equity_daily columns (date, sec_id, exchange, open..split). Needs prior-year rows only for the
    ``adv20`` warm-up; years with no panel rows are skipped. ``fields`` restricts the build to those names.
    """
    out_root = Path(out_root)
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    inputs = {"panel": PANEL_PREFIX, "classification": CLASSIFICATION_KEY}
    written: dict[str, None] = {}
    for year in years:
        rows = (
            panel.select(PANEL_COLS)
            .filter(pl.col("date").is_between(dt.date(year - 1, *WARMUP_START), dt.date(year, 12, 31)))
            .collect()
        )
        cur = rows.filter(pl.col("date").dt.year() == year)
        if cur.is_empty():
            log.info("%d: no panel rows, skipped", year)
            continue
        columns = sorted(cur["sec_id"].unique().to_list())
        base = {"inputs": inputs, "git_commit": commit, "built_at": built_at}

        def emit(field: str, long: pl.DataFrame, extra: dict | None = None) -> None:
            if fields is not None and field not in fields:
                return
            meta = {**base, "rule": RULES[field], **(extra or {})}
            write_wide(long, field, out_root, columns, meta)
            written[field] = None

        for field, col in PASSTHROUGH.items():
            emit(field, cur.select("date", "sec_id", pl.col(col).cast(pl.Float64).alias(field)))

        if fields is None or "adv20" in fields:
            keep = rows.filter(pl.col("sec_id").is_in(columns))
            vol = _to_wide(keep.select("date", "sec_id", pl.col("volume").cast(pl.Float64)), "volume", columns)
            fac = _to_wide(keep.select("date", "sec_id", pl.col("cumfacshr").cast(pl.Float64)), "cumfacshr", columns)
            adv = _adv20(vol, fac).filter(pl.col("date").dt.year() == year)
            _write(adv, "adv20", out_root, year, {**base, "rule": RULES["adv20"]})
            written["adv20"] = None

        codes = _group_codes(cur, classification)
        for g in GROUPS:
            emit(g, codes.select("date", "sec_id", g))
        emit(
            "exchange",
            cur.select("date", "sec_id").with_columns(exchange=_exchange_code(cur)),
            {"codes": {**EXCHANGE_CODES, "other": EXCHANGE_OTHER}},
        )
        for c in CONSTANTS:
            emit(c, cur.select("date", "sec_id", pl.lit(1, dtype=pl.Int64).alias(c)))
        log.info("%d: %d fields, %d securities, %d sessions", year, len(FIELDS), len(columns), cur["date"].n_unique())
    return [f for f in FIELDS if f in written]


def build_features_pv1(
    client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None
) -> list[str]:
    """Build pv1 into the local mirror, then upload every file written to the same key."""
    panel_dir = Path(client.mirror(PANEL_PREFIX))
    panel = pl.scan_parquet(str(panel_dir / "year=*.parquet"), hive_partitioning=False)
    classification = pl.read_parquet(client.local_path(CLASSIFICATION_KEY))
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    names = build_pv1(panel, classification, out_root, years, fields)
    for field in names:
        for year in years:
            for suffix in ("parquet", "meta.json"):
                path = out_root / field / f"year={year}.{suffix}"
                if path.exists():
                    client.put_file(path, f"{UPLOAD_PREFIX}{field}/{path.name}")
    return names
