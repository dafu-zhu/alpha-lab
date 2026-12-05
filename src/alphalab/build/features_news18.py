"""BRAIN news18 (RavenPack News Data) MATRIX fields as wide date x sec_id matrices, from the RavenPack Analytics
Dow Jones + PR edition in the WRDS archive (``data/wrds_us/ravenpack_dj/``, 2009 on).

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``), column ``date`` then one Float64
column per security, named ``str(sec_id)``, ascending. Every session of the year is a row; a sec_id is a column when
it has a value in that year. A field with no value in a year gets no file for that year.

Rules (defaults; each knob is a parameter of ``build_features_news18`` and recorded in the meta JSON)
-----
* Events: ``rpa_djpr_equities_<YYYY>`` (country_code US) united with ``rpa_djpr_equities_<YYYY>_nonus`` (non-US
  domiciled entities with a US listing), whichever exist.
* Session: an event belongs to the first session whose ``cutoff`` (16:00 America/New_York) is at or after its
  timestamp: after-close news goes to the next session, weekend and holiday news to the next session. ``cutoff=None``
  uses the calendar date in ``tz`` (``tz="UTC"`` = the UTC date).
* Entity -> sec_id, point in time on the event's UTC date: ``rpa_entity_mappings`` CUSIP ranges (first 8 characters,
  ``range_end`` exclusive) -> ``id_map`` ``cusip8`` valid that date. Entity-days without a CUSIP link fall back to the
  entity's US LISTING (``<MIC>:<ticker>``, MIC in ``US_MICS``) -> ``id_map`` ``ticker`` (punctuation and spaces
  ignored). RavenPack's bare TICKER rows are not used: they collide with foreign tickers (a European issuer's home
  ticker equal to an unrelated US one).
* ``rp_<score>_<group>`` = daily mean of ``css`` / ``event_sentiment_score`` / ``nip`` over the events whose RavenPack
  ``topic`` or ``group`` is the suffix's (``GROUPS``); ``mean_*`` = daily mean of one score over all events
  (``MEAN_FIELDS``). Means skip null scores; ``unit="stories"`` averages per story first; ``drop_zero`` skips scores
  of exactly 0 (neutral).
* ``min_relevance`` (default none) keeps events with ``relevance >= min_relevance``; ``ffill`` (default none: null on
  days without events) forward-fills up to that many sessions, warmed up from the previous year's events.
"""

from __future__ import annotations

import datetime as dt
import gc
import logging
from itertools import groupby
from pathlib import Path

import polars as pl

from alphalab.build.features_pv1 import UPLOAD_PREFIX, _to_wide, _write
from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

DATASET = "news18"
RP_PREFIX = "data/wrds_us/ravenpack_dj/"
EDITIONS = ("rpa_djpr_equities_{year}", "rpa_djpr_equities_{year}_nonus")
ENTITY_MAP_PREFIX = "data/wrds_us/ravenpack_common/rpa_entity_mappings/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
DEFAULT_YEARS = range(2009, 2027)
DEFAULT_CUTOFF = dt.time(16, 0)
DEFAULT_TZ = "America/New_York"
US_MICS = ("XNYS", "XNAS", "XASE", "ARCX", "BATS", "XNGS", "XNMS", "XNCM")
FAR = dt.date(2100, 1, 1)

GROUPS: dict[str, tuple[str, str]] = {  # BRAIN suffix -> (RavenPack column, value)
    "business": ("topic", "business"), "society": ("topic", "society"),
    "assets": ("group", "assets"), "credit": ("group", "credit"), "credit_ratings": ("group", "credit-ratings"),
    "dividends": ("group", "dividends"), "earnings": ("group", "earnings"), "equity": ("group", "equity-actions"),
    "insider": ("group", "insider-trading"), "inverstor": ("group", "investor-relations"),
    "labor": ("group", "labor-issues"), "legal": ("group", "legal"), "marketing": ("group", "marketing"),
    "mna": ("group", "acquisitions-mergers"), "partner": ("group", "partnerships"), "price": ("group", "stock-prices"),
    "product": ("group", "products-services"), "ptg": ("group", "price-targets"), "ratings": ("group", "analyst-ratings"),
    "revenue": ("group", "revenues"), "technical": ("group", "technical-analysis"),
}
SCORES = {"css": "css", "ess": "event_sentiment_score", "nip": "nip"}
NO_ESS = ("inverstor", "marketing")  # BRAIN has no rp_ess_ field for these groups
GROUP_FIELDS: dict[str, tuple[str, str, str]] = {  # field -> (score column, RavenPack column, value)
    f"rp_{s}_{g}": (col, *GROUPS[g]) for s, col in SCORES.items() for g in sorted(GROUPS)
    if not (s == "ess" and g in NO_ESS)
}
MEAN_FIELDS = {  # field -> score column, averaged over all events
    "mean_composite_sentiment_score": "css",
    "mean_corporate_action_sentiment": "bca",
    "mean_earnings_evaluation_sentiment": "bee",
    "mean_editorial_commentary_sentiment": "bmq",
    "mean_entity_relevance_score": "relevance",
    "mean_equity_sentiment_score": "peq",
    "mean_event_sentiment_score": "event_sentiment_score",
    "mean_merger_acquisition_sentiment": "bam",
    "mean_news_impact_projection": "nip",
}
FIELDS = tuple(GROUP_FIELDS) + tuple(MEAN_FIELDS)
NOT_BUILT = {"mean_event_novelty_score": "the DJ edition has no event novelty score column"}


def _like(table: pl.DataFrame, frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    return table.lazy() if isinstance(frame, pl.LazyFrame) else table


def session_lookup(sessions: list[dt.date] | pl.Series, start: dt.date | None = None) -> pl.DataFrame:
    """Every calendar day from ``start`` (default: 10 days before the first session) through the last session ->
    the first session on or after it (``key``, ``session``)."""
    s = pl.DataFrame({"session": pl.Series(sessions, dtype=pl.Date)}).unique().sort("session")
    if s.is_empty():
        return pl.DataFrame(schema={"key": pl.Date, "session": pl.Date})
    lo = start or s["session"][0] - dt.timedelta(days=10)
    days = pl.DataFrame({"key": pl.date_range(lo, s["session"][-1], "1d", eager=True)})
    return days.join_asof(s.with_columns(pl.col("session").alias("j")), left_on="key", right_on="j",
                          strategy="forward").drop("j").drop_nulls("session")


def assign_sessions(events: pl.DataFrame | pl.LazyFrame, sessions: list[dt.date] | pl.Series,
                    cutoff: dt.time | None = DEFAULT_CUTOFF, tz: str = DEFAULT_TZ) -> pl.DataFrame | pl.LazyFrame:
    """Add ``session`` to events with a naive-UTC ``timestamp_utc``: the first session whose ``cutoff`` (local time
    in ``tz``) is at or after the event; ``cutoff=None``: the first session on or after the local calendar date.
    Events after the last session are dropped."""
    local = pl.col("timestamp_utc").dt.replace_time_zone("UTC").dt.convert_time_zone(tz)
    day = local.dt.date()
    key = day if cutoff is None else pl.when(local.dt.time() <= cutoff).then(day).otherwise(day + pl.duration(days=1))
    lookup = session_lookup(sessions)
    return events.with_columns(key.alias("key")).join(_like(lookup, events), on="key", how="inner").drop("key")


def _norm_ticker(e: pl.Expr) -> pl.Expr:
    return e.str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "")


def entity_links(entity_map: pl.DataFrame, id_map: pl.DataFrame, us_mics: tuple[str, ...] = US_MICS) -> pl.DataFrame:
    """Date intervals ``rp_entity_id, sec_id, start, end`` (``end`` exclusive), ``how`` in {cusip8, ticker}: the
    overlap of a RavenPack CUSIP / US LISTING range with the ``id_map`` row of that cusip8 / ticker."""
    em = entity_map.select("rp_entity_id", "data_type", "data_value", "range_start", "range_end")

    def link(ranges: pl.DataFrame, id_type: str, norm=lambda e: e) -> pl.DataFrame:
        ids = id_map.filter(pl.col("id_type") == id_type).select(
            "sec_id", norm(pl.col("id_value")).alias("k"), "valid_from",
            (pl.col("valid_to").fill_null(FAR) + pl.duration(days=1)).alias("valid_end"))
        return (ranges.join(ids, on="k", how="inner")
                .select("rp_entity_id", "sec_id",
                        pl.max_horizontal(pl.col("range_start").fill_null(dt.date(1900, 1, 1)), "valid_from")
                        .alias("start"),
                        pl.min_horizontal(pl.col("range_end").fill_null(FAR), "valid_end").alias("end"))
                .filter(pl.col("start") < pl.col("end")).unique()
                .with_columns(pl.lit(id_type).alias("how")))

    cusip = em.filter(pl.col("data_type") == "CUSIP").select(
        "rp_entity_id", pl.col("data_value").str.slice(0, 8).alias("k"), "range_start", "range_end")
    split = pl.col("data_value").str.split_exact(":", 1)
    mic, tick = split.struct.field("field_0"), split.struct.field("field_1")
    listing = em.filter((pl.col("data_type") == "LISTING") & mic.is_in(list(us_mics))).select(
        "rp_entity_id", _norm_ticker(tick).alias("k"), "range_start", "range_end")
    return pl.concat([link(cusip, "cusip8"), link(listing, "ticker", _norm_ticker)])


def link_pairs(pairs: pl.DataFrame, links: pl.DataFrame) -> pl.DataFrame:
    """``pairs`` (``rp_entity_id``, ``date``) -> rows ``rp_entity_id, date, sec_id, how`` through ``entity_links``
    intervals; the ticker links serve only pairs without a cusip8 link. A pair may reach several sec_ids (share
    classes); pairs without a link are absent."""
    hit = (pairs.join(links, on="rp_entity_id", how="inner")
           .filter((pl.col("date") >= pl.col("start")) & (pl.col("date") < pl.col("end")))
           .select("rp_entity_id", "date", "sec_id", "how").unique())
    by_cusip = hit.filter(pl.col("how") == "cusip8")
    by_ticker = hit.filter(pl.col("how") == "ticker").join(by_cusip, on=["rp_entity_id", "date"], how="anti")
    return pl.concat([by_cusip, by_ticker])


def map_entities(pairs: pl.DataFrame, entity_map: pl.DataFrame, id_map: pl.DataFrame,
                 us_mics: tuple[str, ...] = US_MICS) -> pl.DataFrame:
    """``pairs`` (``rp_entity_id``, ``date``) -> ``rp_entity_id, date, sec_id, how``, point in time (module doc)."""
    return link_pairs(pairs, entity_links(entity_map, id_map, us_mics))


def _mean(col: str, drop_zero: bool) -> pl.Expr:
    c = pl.col(col)
    return (c.filter(c != 0) if drop_zero and col != "relevance" else c).mean().alias(col)


def daily_mean(events: pl.DataFrame | pl.LazyFrame, by: str | None, scores: list[str], unit: str = "rows",
               drop_zero: bool = False) -> pl.DataFrame | pl.LazyFrame:
    """Mean of each score per ``sec_id, session`` (and ``by`` when given; rows with a null ``by`` are left out).
    ``unit="stories"``: mean per ``rp_story_id`` first, then across stories."""
    keys = ["sec_id", "session"] + ([by] if by else [])
    if by:
        events = events.filter(pl.col(by).is_not_null())
    if unit == "stories":
        events = events.group_by(*keys, "rp_story_id").agg(_mean(s, drop_zero) for s in scores)
        return events.group_by(*keys).agg(pl.col(s).mean() for s in scores)
    if unit != "rows":
        raise ValueError(f"unit must be 'rows' or 'stories', got {unit!r}")
    return events.group_by(*keys).agg(_mean(s, drop_zero) for s in scores)


def daily_fields(events: pl.DataFrame | pl.LazyFrame, fields: list[str], unit: str = "rows",
                 drop_zero: bool = False) -> dict[str, pl.DataFrame]:
    """news18 ``fields`` from mapped events (``sec_id, session, topic, group`` + score columns [+ ``rp_story_id``]):
    field -> long ``date, sec_id, <field>`` without nulls."""
    out: dict[str, pl.DataFrame] = {}
    for by in ("topic", "group"):
        want = {f: GROUP_FIELDS[f] for f in fields if f in GROUP_FIELDS and GROUP_FIELDS[f][1] == by}
        if not want:
            continue
        scores = sorted({s for s, _, _ in want.values()})
        values = sorted({v for _, _, v in want.values()})
        q = daily_mean(events.filter(pl.col(by).is_in(values)), by, scores, unit, drop_zero)
        agg = q.collect(engine="streaming") if isinstance(q, pl.LazyFrame) else q
        for f, (s, _, v) in want.items():
            out[f] = (agg.filter((pl.col(by) == v) & pl.col(s).is_not_null())
                      .select(pl.col("session").alias("date"), "sec_id", pl.col(s).cast(pl.Float64).alias(f)))
    want_mean = {f: MEAN_FIELDS[f] for f in fields if f in MEAN_FIELDS}
    if want_mean:
        q = daily_mean(events, None, sorted(set(want_mean.values())), unit, drop_zero)
        agg = q.collect(engine="streaming") if isinstance(q, pl.LazyFrame) else q
        for f, s in want_mean.items():
            out[f] = agg.filter(pl.col(s).is_not_null()).select(
                pl.col("session").alias("date"), "sec_id", pl.col(s).cast(pl.Float64).alias(f))
    return {f: out[f].sort("date", "sec_id") for f in fields if f in out and not out[f].is_empty()}


def to_wide(long: pl.DataFrame, field: str, sessions: list[dt.date], ffill: int | None = None,
            warmup: list[dt.date] = ()) -> pl.DataFrame:
    """Wide ``date`` + ``str(sec_id)`` columns (ascending) on exactly ``sessions``. ``ffill``: forward-fill each
    column up to that many sessions over ``warmup`` (the sessions before ``sessions``) + ``sessions``; warm-up
    rows are dropped after the fill. Values on other dates and columns without a value on ``sessions`` are
    dropped."""
    frame = pl.DataFrame({"date": pl.Series([*warmup, *sessions], dtype=pl.Date)}).unique().sort("date")
    long = long.join(frame, on="date", how="semi")
    wide = frame.join(_to_wide(long, field, sorted(set(long["sec_id"].to_list()))), on="date", how="left")
    if ffill:
        wide = wide.with_columns(pl.exclude("date").forward_fill(limit=ffill))
    wide = wide.filter(pl.col("date") >= min(sessions)) if sessions else wide.clear()
    keep = [c for c in wide.columns[1:] if wide[c].null_count() < wide.height]
    return wide.select("date", *keep)


def _edition_files(client: LakeClient, year: int) -> list[Path]:
    files: list[Path] = []
    for ed in EDITIONS:
        prefix = f"{RP_PREFIX}{ed.format(year=year)}/"
        if not any(k.key.endswith(".parquet") for k in client.list_keys(prefix)):
            continue
        files += sorted(Path(client.mirror(prefix, suffixes=(".parquet",))).glob("*.parquet"))
    return files


def build_features_news18(
    client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None, *,
    cutoff: dt.time | None = DEFAULT_CUTOFF, tz: str = DEFAULT_TZ, min_relevance: float | None = None,
    ffill: int | None = None, unit: str = "rows", drop_zero: bool = False,
) -> list[str]:
    """Build news18 into the local mirror year by year, uploading every file written to the same key."""
    bad = {f: NOT_BUILT.get(f, "not a news18 field") for f in sorted(set(fields or ()) - set(FIELDS))}
    if bad:
        raise ValueError("; ".join(f"{f}: {why}" for f, why in bad.items()))
    want = [f for f in FIELDS if fields is None or f in fields]
    if ffill is not None and not 0 < ffill <= 250:
        raise ValueError("ffill must be 1..250 sessions (warm-up reads one prior year)")
    client.mirror(ID_MAP_KEY), client.mirror(CALENDAR_KEY), client.mirror(ENTITY_MAP_PREFIX)
    id_map = pl.read_parquet(client.local_path(ID_MAP_KEY), columns=["sec_id", "id_type", "id_value", "valid_from",
                                                                     "valid_to"]).filter(
        pl.col("id_type").is_in(["cusip8", "ticker"]))
    entity_map = (pl.scan_parquet(sorted(client.local_path(ENTITY_MAP_PREFIX).glob("*.parquet")))
                  .select("rp_entity_id", "data_type", "data_value", "range_start", "range_end")
                  .filter(pl.col("data_type").is_in(["CUSIP", "LISTING"])).unique().collect())
    links = entity_links(entity_map, id_map)  # small: the intervals, not entity-days
    del entity_map, id_map
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY), columns=["date"])["date"].unique().sort().to_list()
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    knobs = {"cutoff": cutoff.isoformat() if cutoff else None, "tz": tz, "min_relevance": min_relevance,
             "ffill": ffill, "unit": unit, "drop_zero": drop_zero}
    meta0 = {"kind": "MATRIX", "dataset": DATASET, "git_commit": _git_commit(),
             "built_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    scores = sorted({GROUP_FIELDS[f][0] for f in want if f in GROUP_FIELDS} | {MEAN_FIELDS[f] for f in want
                                                                                if f in MEAN_FIELDS})
    cols = ["timestamp_utc", "rp_entity_id", "topic", "group", *scores]
    cols += ["relevance"] if min_relevance is not None and "relevance" not in cols else []
    cols += ["rp_story_id"] if unit == "stories" else []
    def scan(files: list[Path], first: dt.date, last: dt.date) -> pl.LazyFrame:
        """Events of the sessions ``first..last`` with their ``session`` and UTC ``date``."""
        i = calendar.index(first)
        lo = dt.datetime.combine(calendar[max(i - 1, 0)] - dt.timedelta(days=7), dt.time())
        hi = dt.datetime.combine(last + dt.timedelta(days=2), dt.time())
        ev = pl.scan_parquet(files).select(cols).filter(pl.col("timestamp_utc").is_between(lo, hi, closed="left"))
        if min_relevance is not None:
            ev = ev.filter(pl.col("relevance") >= min_relevance)
        ev = assign_sessions(ev, calendar, cutoff, tz).filter(pl.col("session").is_between(first, last))
        return ev.with_columns(pl.col("timestamp_utc").dt.date().alias("date"))

    written: dict[str, None] = {}
    for year in years:
        sessions = [d for d in calendar if d.year == year]
        files = [p for y in (year - 1, year, year + 1) for p in _edition_files(client, y)]
        if not sessions or not files:
            log.info("%d: no sessions or no RavenPack files, skipped", year)
            continue
        i0 = calendar.index(sessions[0])
        frame = calendar[max(i0 - (ffill or 0), 0):i0 + len(sessions)]  # warm-up + the year
        parts: dict[str, list[pl.DataFrame]] = {f: [] for f in want}
        n_pairs = n_linked = 0
        for _, block in groupby(frame, key=lambda d: (d.year, d.month)):  # bounded state per query
            block = list(block)
            ev = scan(files, block[0], block[-1])
            pairs = ev.select("rp_entity_id", "date").unique().collect(engine="streaming")
            hit = link_pairs(pairs, links).select("rp_entity_id", "date", "sec_id")
            n_pairs, n_linked = n_pairs + pairs.height, n_linked + hit.select("rp_entity_id", "date").n_unique()
            mapped = ev.join(hit.lazy(), on=["rp_entity_id", "date"], how="inner")
            for f, long in daily_fields(mapped, want, unit, drop_zero).items():
                parts[f].append(long)
            del pairs, hit, mapped
        log.info("%d: %d entity-days, %d linked", year, n_pairs, n_linked)
        for f in want:
            long = pl.concat(parts.pop(f)) if parts.get(f) else None
            if long is None or long.is_empty():
                continue
            wide = to_wide(long, f, sessions, ffill, frame[:len(frame) - len(sessions)])
            if wide.width == 1:
                continue
            score, *grp = GROUP_FIELDS[f] if f in GROUP_FIELDS else (MEAN_FIELDS[f],)
            rule = {"score": score, "filter": dict(zip(("column", "value"), grp)) or None, **knobs,
                    "sources": [f"{RP_PREFIX}{ed.format(year=year)}" for ed in EDITIONS]}
            _write(wide, f, out_root, year, {**meta0, "rule": rule})
            for suffix in ("parquet", "meta.json"):
                path = out_root / f / f"year={year}.{suffix}"
                client.put_file(path, f"{UPLOAD_PREFIX}{f}/{path.name}")
            written[f] = None
            del long, wide
        gc.collect()
        log.info("%d: %d fields written so far", year, len(written))
    return [f for f in want if f in written]
