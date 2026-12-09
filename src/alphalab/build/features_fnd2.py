"""BRAIN fundamental2 ("Report Footnotes", as-reported XBRL) fields as wide date x sec_id matrices, from the SEC
companyfacts facts in the lake (``data/company/sec/normalized/facts/``: one row per non-dimensional fact per filing,
``available_at`` = EDGAR acceptance time) and the per-field tag lists of ``configs/fnd2_xbrl.yaml``.

Layout is pv1's: ``alphalab/features/<field>/year=YYYY.parquet`` (+ ``.meta.json``).

Rules
-----
* Facts: taxonomy ``us-gaap``, the field's tags only. Forms: annual fields (``freq: a``) 10-K / 20-F / 40-F, quarterly
  fields (``freq: q``) also 10-Q; amendments (``/A``) and transition reports (10-KT, 10-QT) included.
* Availability: a fact is visible from the first calendar session on or after its filing's acceptance DATE in
  America/New_York, whatever the time of day (a filing accepted after the close shows on that date's row).
* Units: USD as reported. Another ISO currency (``EUR``, ``EUR/shares``) is converted to USD at the rate of the
  fact's ``period_end`` (latest observation at most 10 days before; ``data/fx/eod``: direct USD pairs, else the EUR
  cross); no rate -> the fact is dropped. Non-currency units (``pure``, ``shares``) are kept as reported.
* One value per filing and period: the first tag of the field's list that the filing reports; one tag in several
  units: USD first, then the smaller value (a total order).
* Annual: facts lasting 330-380 days, or instants (balance-sheet items) of the annual forms.
* Quarterly: facts lasting 80-100 days, or instants. A monetary flow (unit = a currency) a filing reports only as a
  year-to-date total gets 3-month value = that YTD minus the previous YTD of the same fiscal year (same
  ``period_start``, one quarter shorter, ending 80-100 days earlier; its latest version visible at the filing): Q2 =
  6M - 3M, Q3 = 9M - 6M, and Q4 = FY - 9M at the 10-K. No previous YTD -> no value. Non-monetary units (rates, share
  counts, per-share amounts) are never differenced.
* Point in time: on each session the field shows the latest ``period_end`` seen so far and that period's newest
  visible version. A later filing of the same period (restatement, 10-K/A, next year's comparative) replaces the
  value from its own acceptance only; a re-reported older period never changes what is shown. Several filings of
  one period visible on the same session: the latest acceptance wins.
* Carried forward until a newer period or version, without a staleness cut. A reported 0 is kept (an XBRL zero is a
  value; Compustat's zero-fill is what ``features_fnd6`` drops).
* cik -> sec_id: ``id_map`` rows ``id_type == "cik"`` over their validity; a sec_id without any such row falls back
  to its ``gvkey`` links joined to Compustat ``comp.company.cik`` (over the gvkey link's validity). Several sec_ids
  of one cik (share classes) all get the value; a sec_id linked to two ciks on a date takes the ``id_map`` one, then
  the lower cik.
"""

from __future__ import annotations

import datetime as dt
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

from alphalab.build.features_pv1 import UPLOAD_PREFIX, write_wide
from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient
from alphalab.utils.private import private_temp_base

log = logging.getLogger(__name__)

DATASET = "fundamental2"
DEFAULT_YEARS = range(2009, 2027)
CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "fnd2_xbrl.yaml"
FACTS_PREFIX = "data/company/sec/normalized/facts/"
FX_KEY = "data/fx/eod/fx_eod.parquet"
COMPANY_PREFIX = "data/wrds_us/comp/company/"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
TZ = "America/New_York"
ANNUAL_FORMS = r"^(10-K|20-F|40-F)"
QUARTER_FORMS = r"^(10-K|10-Q|20-F|40-F)"
ANNUAL_DAYS = (330, 380)
QUARTER_DAYS = (80, 100)
FX_TOLERANCE = "10d"
FACT_COLS = ["cik", "concept", "unit", "period_start", "period_end", "value", "form", "accn", "available_at"]
_OPEN = dt.date(9999, 12, 31)


@dataclass(frozen=True)
class Recipe:
    freq: str  # "a" | "q"
    tags: tuple[str, ...]  # us-gaap concepts, priority order


def load_config(path: Path = CONFIG_PATH) -> dict[str, Recipe]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: dict[str, Recipe] = {}
    for field, spec in raw.items():
        freq, tags = spec.get("freq"), tuple(spec.get("tags") or ())
        if freq not in ("a", "q") or not tags or any(":" in t for t in tags):
            raise ValueError(f"{path}: {field}: needs freq a|q and a non-empty list of bare us-gaap tags")
        out[field] = Recipe(freq, tags)
    return out


# --- reference data ------------------------------------------------------------------------------------------------

def usd_rates(fx: pl.DataFrame) -> pl.DataFrame:
    """``fx``: fx_eod rows (pair, base, quote, observation_date, rate). Returns ``cur, date, usd_per`` = USD per 1 unit
    of ``cur``: a direct XXXUSD / USDXXX pair first, else the EUR cross (EURUSD / EURXXX), sorted by date."""
    f = (fx.filter(pl.col("rate").is_not_null() & (pl.col("rate") > 0))
         .sort("pair", "observation_date", "rate").unique(["pair", "observation_date"], keep="first"))
    obs = pl.col("observation_date").alias("date")
    direct_a = f.filter(pl.col("quote") == "USD").select(pl.col("base").alias("cur"), obs, pl.col("rate").alias("usd_per"))
    direct_b = f.filter((pl.col("base") == "USD") & (pl.col("quote").str.len_chars() == 3)).select(
        pl.col("quote").alias("cur"), obs, (1.0 / pl.col("rate")).alias("usd_per"))
    eurusd = f.filter(pl.col("pair") == "EURUSD").select(obs, pl.col("rate").alias("_eu"))
    cross = (f.filter((pl.col("base") == "EUR") & (pl.col("quote") != "USD")).select(pl.col("quote").alias("cur"), obs, "rate")
             .join(eurusd, on="date").select("cur", "date", (pl.col("_eu") / pl.col("rate")).alias("usd_per")))
    both = pl.concat([direct_a.with_columns(pl.lit(0).alias("_p")), direct_b.with_columns(pl.lit(0).alias("_p")),
                      cross.with_columns(pl.lit(1).alias("_p"))])
    return (both.sort("cur", "date", "_p", "usd_per").unique(["cur", "date"], keep="first")
            .select("cur", "date", "usd_per").sort("date"))


def to_usd(facts: pl.DataFrame, rates: pl.DataFrame) -> pl.DataFrame:
    """Convert currency facts to USD at the ``period_end`` rate; adds ``monetary`` (unit is a currency amount) and
    ``usd`` (0 = reported in USD or a non-currency unit, 1 = converted). Facts without a rate are dropped."""
    code = pl.col("unit").str.extract(r"^([A-Z]{3})(?:/shares)?$", 1)
    f = facts.with_columns(code.alias("_cur"), pl.col("unit").str.contains(r"^[A-Z]{3}$").alias("monetary"))
    keep = f.filter(pl.col("_cur").is_null() | (pl.col("_cur") == "USD")).with_columns(pl.lit(0).alias("usd"))
    conv = f.filter(pl.col("_cur").is_not_null() & (pl.col("_cur") != "USD")).sort("period_end")
    if conv.height:
        conv = (conv.join_asof(rates.rename({"cur": "_cur", "date": "_rd"}), left_on="period_end", right_on="_rd",
                               by="_cur", strategy="backward", tolerance=FX_TOLERANCE, check_sortedness=False)
                .filter(pl.col("usd_per").is_not_null())
                .with_columns((pl.col("value") * pl.col("usd_per")).alias("value"), pl.lit(1).alias("usd"))
                .drop("_rd", "usd_per"))
    else:
        conv = conv.with_columns(pl.lit(1).alias("usd"))
    return pl.concat([keep, conv.select(keep.columns)]).drop("_cur")


def acceptance_session(facts: pl.DataFrame, sessions: list[dt.date]) -> pl.DataFrame:
    """Adds ``a`` = the first session on or after the acceptance date in America/New_York (any time of day); facts
    accepted after the last session are dropped."""
    s = pl.DataFrame({"a": sessions}, schema={"a": pl.Date}).sort("a")
    d = facts.with_columns(pl.col("available_at").dt.convert_time_zone(TZ).dt.date().alias("_ad")).sort("_ad")
    return d.join_asof(s, left_on="_ad", right_on="a", strategy="forward").filter(pl.col("a").is_not_null()).drop("_ad")


def cik_links(id_map: pl.DataFrame, company: pl.DataFrame) -> pl.DataFrame:
    """``sec_id, cik, lo, hi, src`` (src 0 = id_map cik row, 1 = gvkey -> comp.company fallback; ``hi`` open = 9999-12-31)."""
    rng = [pl.col("valid_from").alias("lo"), pl.col("valid_to").fill_null(_OPEN).alias("hi")]
    ck = (id_map.filter(pl.col("id_type") == "cik")
          .select("sec_id", pl.col("id_value").cast(pl.Int64, strict=False).alias("cik"), *rng, pl.lit(0).alias("src"))
          .filter(pl.col("cik").is_not_null()))
    co = (company.filter(pl.col("cik").is_not_null())
          .select(pl.col("gvkey").cast(pl.String).str.zfill(6).alias("_g"), pl.col("cik").cast(pl.Int64, strict=False))
          .filter(pl.col("cik").is_not_null()).unique())
    gv = (id_map.filter((pl.col("id_type") == "gvkey") & ~pl.col("sec_id").is_in(ck["sec_id"].unique().implode()))
          .with_columns(pl.col("id_value").str.zfill(6).alias("_g"))
          .join(co, on="_g").select("sec_id", "cik", *rng, pl.lit(1).alias("src")))
    return pl.concat([ck, gv]).unique().sort("sec_id", "lo", "src", "cik")


# --- per-field values ----------------------------------------------------------------------------------------------

def _best_per_filing(f: pl.DataFrame) -> pl.DataFrame:
    """One row per (cik, accn, period_start, period_end): the highest-priority tag, then USD, then the smaller value."""
    keys = ["cik", "accn", "period_start", "period_end"]
    order = pl.int_range(pl.len()).over(keys)
    return f.sort(*keys, "pri", "usd", "value", nulls_last=False).filter(order == 0)


def _latest_per_session(v: pl.DataFrame) -> pl.DataFrame:
    """One version per (cik, period_end, a): the latest acceptance (then the higher-priority tag, smaller value)."""
    keys = ["cik", "period_end", "a"]
    v = v.sort(*keys, "available_at", "pri", "value", descending=[False, False, False, True, False, False])
    return v.filter(pl.int_range(pl.len()).over(keys) == 0).select("cik", "period_end", "a", "available_at", "value")


def versions(facts: pl.DataFrame, freq: str) -> pl.DataFrame:
    """``facts``: one field's facts with ``pri`` (tag rank), ``usd``, ``monetary`` and ``a`` (``acceptance_session``).
    Returns the period versions ``cik, period_end, a, available_at, value`` (see the module rules)."""
    f = facts.with_columns((pl.col("period_end") - pl.col("period_start")).dt.total_days().alias("dur"))
    f = _best_per_filing(f)
    instant = pl.col("period_start").is_null()
    if freq == "a":
        return _latest_per_session(f.filter(instant | pl.col("dur").is_between(*ANNUAL_DAYS)))
    q3 = f.filter(instant | pl.col("dur").is_between(*QUARTER_DAYS))
    cum = (f.filter(pl.col("monetary") & pl.col("dur").is_between(QUARTER_DAYS[0], ANNUAL_DAYS[1]))
           .with_columns((pl.col("dur") / 91.3).round().cast(pl.Int32).alias("qn")))
    prev = cum.select("cik", "period_start", (pl.col("qn") + 1).alias("qn"), pl.col("period_end").alias("_pe0"),
                      pl.col("value").alias("_v0"), pl.col("a").alias("_a0"), pl.col("available_at").alias("_t0"))
    keys = ["cik", "accn", "period_start", "period_end"]
    j = (cum.filter(pl.col("qn") >= 2).join(prev, on=["cik", "period_start", "qn"])
         .filter((pl.col("period_end") - pl.col("_pe0")).dt.total_days().is_between(*QUARTER_DAYS)
                 & (pl.col("_a0") <= pl.col("a")))
         .sort(*keys, "_a0", "_t0", descending=[False, False, False, False, True, True]))
    j = j.filter(pl.int_range(pl.len()).over(keys) == 0)
    derived = (j.with_columns((pl.col("value") - pl.col("_v0")).alias("value"))
               .join(q3.select("cik", "accn", "period_end"), on=["cik", "accn", "period_end"], how="anti")
               .select(q3.columns))
    return _latest_per_session(pl.concat([q3, derived]))


def state(v: pl.DataFrame) -> pl.DataFrame:
    """``cik, e, value``: at each session ``e`` where a version becomes visible, the value shown from then on (the
    latest period seen so far, its newest version)."""
    pe = pl.col("period_end").cast(pl.Int32)
    s = v.sort("cik", "a", "period_end", "available_at").with_columns(pe.cum_max().over("cik").alias("_run"))
    s = s.with_columns(pl.when(pe == pl.col("_run")).then(pl.col("value")).alias("_v"))
    s = s.with_columns(pl.col("_v").forward_fill().over("cik"))
    last = pl.int_range(pl.len()).over("cik", "a") == pl.len().over("cik", "a") - 1
    return s.filter(last & pl.col("_v").is_not_null()).select("cik", pl.col("a").alias("e"), pl.col("_v").alias("value"))


def panel(st: pl.DataFrame, links: pl.DataFrame, days: list[dt.date], field: str) -> pl.DataFrame:
    """``date, sec_id, <field>`` on ``days`` (one year of sessions): the cik's state carried forward, mapped to every
    sec_id linked to the cik on the date."""
    lo, hi = min(days), max(days)
    lk = links.filter((pl.col("lo") <= hi) & (pl.col("hi") >= lo))
    st = st.filter(pl.col("cik").is_in(lk["cik"].unique().implode()))
    grid = st.select("cik").unique().join(pl.DataFrame({"date": days}, schema={"date": pl.Date}), how="cross").sort("date")
    p = grid.join_asof(st.sort("e"), left_on="date", right_on="e", by="cik", strategy="backward",
                       check_sortedness=False).filter(pl.col("value").is_not_null())
    m = p.join(lk, on="cik").filter(pl.col("date").is_between(pl.col("lo"), pl.col("hi")))
    m = m.sort("date", "sec_id", "src", "cik").filter(pl.int_range(pl.len()).over("date", "sec_id") == 0)
    return m.select("date", "sec_id", pl.col("value").cast(pl.Float64).alias(field))


def field_state(facts: pl.DataFrame, recipe: Recipe, rates: pl.DataFrame, sessions: list[dt.date]) -> pl.DataFrame:
    """Facts of one field (columns ``FACT_COLS``, any tags/forms) -> its ``state``."""
    forms = ANNUAL_FORMS if recipe.freq == "a" else QUARTER_FORMS
    pri = {t: i for i, t in enumerate(recipe.tags)}
    f = (facts.filter(pl.col("concept").is_in(list(recipe.tags)) & pl.col("form").str.contains(forms)
                      & pl.col("value").is_not_null() & pl.col("value").is_finite())
         .with_columns(pl.col("concept").replace_strict(pri, return_dtype=pl.Int32).alias("pri")))
    f = acceptance_session(to_usd(f, rates), sessions)
    return state(versions(f, recipe.freq))


# --- build ---------------------------------------------------------------------------------------------------------

def _stage_facts(files: list[Path], tags: set[str], out_dir: Path) -> list[Path]:
    """Copy the us-gaap facts of ``tags`` in annual/quarterly forms out of each facts file (one file at a time, lazy
    filtered scans) into ``out_dir``; returns the staged files."""
    staged = []
    for i, src in enumerate(files):
        df = (pl.scan_parquet(src)
              .filter((pl.col("taxonomy") == "us-gaap") & pl.col("concept").is_in(sorted(tags))
                      & pl.col("form").str.contains(QUARTER_FORMS))
              .select(FACT_COLS).collect())
        if df.height:
            path = out_dir / f"part-{i:04d}.parquet"
            df.write_parquet(path)
            staged.append(path)
    return staged


def build_features_fnd2(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build the ``configs/fnd2_xbrl.yaml`` fields (optionally only ``fields``) into the local mirror, field by
    field and year by year, uploading every file written to the same key. Returns the ids written."""
    base = private_temp_base("the fundamentals facts copy", base=client.mirror_root)
    cfg = load_config()
    unknown = sorted(set(fields or ()) - set(cfg))
    if unknown:
        raise ValueError(f"not in {CONFIG_PATH.name}: {', '.join(unknown)}")
    want = {f: r for f, r in cfg.items() if fields is None or f in fields}
    for key in (ID_MAP_KEY, CALENDAR_KEY, FX_KEY):
        client.mirror(key)
    client.mirror(COMPANY_PREFIX)
    sessions = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    company = pl.read_parquet(sorted(Path(client.local_path(COMPANY_PREFIX)).glob("*.parquet")), columns=["gvkey", "cik"])
    links = cik_links(pl.read_parquet(client.local_path(ID_MAP_KEY)), company)
    rates = usd_rates(pl.read_parquet(client.local_path(FX_KEY)))
    facts_dir = Path(client.mirror(FACTS_PREFIX))
    files = sorted(facts_dir.rglob("*.parquet"))
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    meta0 = {"kind": "MATRIX", "dataset": DATASET, "git_commit": _git_commit(),
             "built_at": dt.datetime.now(dt.timezone.utc).isoformat(),
             "inputs": {"facts": FACTS_PREFIX, "fx": FX_KEY, "id_map": ID_MAP_KEY, "company": COMPANY_PREFIX,
                        "calendar": CALENDAR_KEY}}
    written: dict[str, None] = {}
    with tempfile.TemporaryDirectory(prefix="fnd2_", dir=base) as tmp:
        staged = _stage_facts(files, {t for r in want.values() for t in r.tags}, Path(tmp))
        log.info("staged %d facts files for %d fields", len(staged), len(want))
        for field, recipe in want.items():
            facts = (pl.scan_parquet(staged).filter(pl.col("concept").is_in(list(recipe.tags))).collect()
                     if staged else pl.DataFrame())
            if facts.is_empty():
                log.warning("%s: no facts for %s", field, ", ".join(recipe.tags))
                continue
            st = field_state(facts, recipe, rates, sessions)
            del facts
            meta = {**meta0, "rule": {"family": "xbrl_companyfacts", "freq": recipe.freq, "tags": list(recipe.tags),
                                      "recipe": "see alphalab.build.features_fnd2"}}
            for year in years:
                days = [d for d in sessions if d.year == year]
                if not days:
                    continue
                long = panel(st, links, days, field)
                if long.is_empty():
                    continue
                missing = sorted(set(days) - set(long["date"].unique().to_list()))
                if missing:  # every session gets a row, even one where nothing is visible yet
                    pad = pl.DataFrame({"date": missing, "sec_id": [long["sec_id"][0]] * len(missing)},
                                       schema={"date": pl.Date, "sec_id": pl.Int64})
                    long = pl.concat([long, pad.with_columns(pl.lit(None, dtype=pl.Float64).alias(field))])
                write_wide(long, field, out_root, meta=meta)
                for suffix in ("parquet", "meta.json"):
                    path = out_root / field / f"year={year}.{suffix}"
                    client.put_file(path, f"{UPLOAD_PREFIX}{field}/{path.name}")
                written[field] = None
            log.info("%s: built (%d so far)", field, len(written))
    return [f for f in want if f in written]
