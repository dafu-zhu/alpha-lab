"""wrds_us_archive: full US-universe WRDS history for alpha-lab, pulled before the school subscription ends (2026-12-09).

Reuses the tradingview data lake's `dl.jobs.wrds_archive` (typed server-side streaming, zstd parquet parts, manifests,
.meta files) but writes under its own prefix `data/wrds_us/` so the narrow 2026-11-16 archive (`data/wrds/`, ~10 names)
is never modified. Scope approved by the user 2026-12-01: CRSP, Compustat, IBES, OptionMetrics, RavenPack; all US
securities; history from 2009/2007 (one-year / three-year warm-up before the 2010-01-04 research start). Groups:
main (that scope), extra (link tables + TAQ intraday indicators), extra2 (Compustat Snapshot PIT, Markit securities
lending, IBES guidance, CIQ key developments, insiders, S&P 500 membership, JKP characteristics, 13F). TAQ minute bars:
scripts/taq_bars_server.py.

Runs on the server inside the datalake image (WRDS secrets + ~/.aws mounted by docker compose):

  cd ~/apps/tradingview && docker compose --profile jobs run --rm -T --name dl-wrds-us \
      -v ~/alphalab-wrds:/job:ro --entrypoint python datalake /job/wrds_us_archive.py <mode>

  discover   one connection: catalog rows + columns of every candidate table (no data). Log only.
  plan       one connection: resolve TASKS against the catalog -> data/wrds_us/_plan/plan.json
  run        one connection: every planned task without a _manifest.json, in priority order. Resumable.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.getcwd())  # the image's working directory holds the `dl` package

from dl import common as c  # noqa: E402
from dl.jobs import wrds_archive as wa  # noqa: E402

log = logging.getLogger("wrds_us")
wa.PREFIX = "data/wrds_us"  # Task.prefix reads this module global
PREFIX = wa.PREFIX
PLAN_KEY = f"{PREFIX}/_plan/plan.json"
CELLS_PER_BATCH = 1_500_000  # rows per fetch = this / columns (wide Compustat tables stay well under mem_limit)

D_DAILY = "2009-01-01"  # daily data: one year of warm-up before 2010-01-04
D_FUND = "2007-01-01"  # fundamentals: three years (TTM, YoY, 2-year growth)
YEARS = range(2009, 2027)

CANDIDATE_SCHEMAS = ("crsp_m_stock", "crsp", "crsp_a_ccm", "comp", "tr_ibes", "optionm_all", "ravenpack_dj",
                     "ravenpack_common", "wrdsapps_link_crsp_taqm", "wrdsapps_link_crsp_optionm",
                     "wrdsapps_link_crsp_ibes", "wrdsapps_evtstudy_intraday_rav",
                     *(f"taqm_{y}" for y in range(2009, 2027)),
                     "comp_snapshot", "markit_msf_analytics_eqty_amer", "tr_ibes_guidance", "ciq_keydev",
                     "tr_insiders", "crsp_a_indexes", "contrib_global_factor", "tr_13f",
                     "comp_segments_hist_daily", "comp_segments_hist", "compseg",
                     "ravenpack_full", "ravenpack_web", "ravenpack_pr_new", "rpna")
STD = "indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'"  # Compustat NA standard filters


def extra_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'extra' (added 2026-12-01): vendor-id -> PERMNO link tables and WRDS TAQ intraday indicators."""
    t = [T("wrdsapps_link_crsp_taqm", "taqmclink"), T("wrdsapps_link_crsp_taqm", "taqmclink_cusip_2010"),
         T("wrdsapps_link_crsp_optionm", "opcrsphist"), T("wrdsapps_link_crsp_ibes", "ibcrsphist"),
         T("wrdsapps_evtstudy_intraday_rav", "rpevts")]
    t += [T(f"taqm_{y}", f"wrds_iid_{y}") for y in range(2009, 2027) if (f"taqm_{y}", f"wrds_iid_{y}") in catalog]
    return t


def extra2_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'extra2' (added 2026-12-01, after main finished; SELECT access probed): point-in-time Compustat, securities
    lending, guidance, key corporate events, insiders, S&P 500 membership, JKP characteristics, 13F. Most valuable first."""
    t = [T("comp_snapshot", "wrds_csq_pit", f"datadate >= '{D_FUND}' AND {STD}"),  # versions: pitdate1..pitdate2
         T("comp_snapshot", "wrds_csa_pit", f"datadate >= '{D_FUND}' AND {STD}"),
         T("comp_snapshot", "cssecurity")]  # security-level history (exchg, tpci, cusip) with effdate/thrudate
    t += [T("markit_msf_analytics_eqty_amer", f"amereqty{y}") for y in YEARS
          if ("markit_msf_analytics_eqty_amer", f"amereqty{y}") in catalog]
    t += [T("tr_ibes_guidance", "id_guidance"), T("tr_ibes_guidance", "det_guidance", f"anndats >= '{D_DAILY}'")]
    t += [T("ciq_keydev", "wrds_keydev",  # North American companies (Compustat NA gvkeys) only
            f"announcedate >= '{D_DAILY}' AND gvkey IN (SELECT gvkey FROM comp.company)")]
    t += [T("tr_insiders", "company"), T("tr_insiders", "table1", f"fdate >= '{D_DAILY}'"),
          T("tr_insiders", "table2", f"fdate >= '{D_DAILY}'")]
    t += [T("crsp_a_indexes", "dsp500list")]
    t += [T("contrib_global_factor", "global_factor", f"excntry = 'USA' AND eom >= '{D_FUND}'")]
    t += [T("tr_13f", "s34names"), T("tr_13f", "s34", f"fdate >= '{D_DAILY}'")]  # largest, last
    return t


@dataclasses.dataclass(frozen=True)
class XTask(wa.Task):
    """A wa.Task with an output name (``dest``: <PREFIX>/<schema>/<dest>, default the source table), a column subset
    (``cols``) or a constant aggregate query from AGG (``agg``) instead of SELECT *."""
    dest: str | None = None
    cols: tuple[str, ...] | None = None
    agg: str | None = None

    @property
    def prefix(self) -> str:
        return f"{PREFIX}/{self.schema}/{self.dest or self.table}"


# agg name -> (constant SQL, output columns): OptionMetrics per (secid, date, expiry, call/put) sums for put/call
# ratios and open-interest-weighted breakevens (Quantcha QOA recipe); strike_price is in 1/1000 dollars
AGG: dict[str, tuple[str, list[tuple[str, object]]]] = {}
_AGG_COLS = [("secid", "int64"), ("date", "date32"), ("exdate", "date32"), ("cp_flag", "string"), ("n", "int64"),
             ("n_quoted", "int64"), ("oi", "float64"), ("vol", "float64"), ("oi_quoted", "float64"),
             ("oi_x_strike_plus_mid", "float64"), ("oi_x_strike_minus_mid", "float64")]
for _y in YEARS:
    AGG[f"opprcd_agg{_y}"] = (
        "SELECT secid::bigint AS secid, date, exdate, cp_flag::text AS cp_flag, count(*)::bigint AS n, "
        "count(*) FILTER (WHERE best_bid > 0)::bigint AS n_quoted, "
        "sum(open_interest)::double precision AS oi, sum(volume)::double precision AS vol, "
        "sum(open_interest) FILTER (WHERE best_bid > 0)::double precision AS oi_quoted, "
        "sum(open_interest * (strike_price / 1000.0 + (best_bid + best_offer) / 2.0)) FILTER (WHERE best_bid > 0)"
        "::double precision AS oi_x_strike_plus_mid, "
        "sum(open_interest * (strike_price / 1000.0 - (best_bid + best_offer) / 2.0)) FILTER (WHERE best_bid > 0)"
        "::double precision AS oi_x_strike_minus_mid "
        f"FROM optionm_all.opprcd{_y} GROUP BY secid, date, exdate, cp_flag", _AGG_COLS)
OPPRCD_SLIM = ("secid", "date", "exdate", "cp_flag", "strike_price", "best_bid", "best_offer", "volume",
               "open_interest", "impl_volatility", "delta", "ss_flag", "expiry_indicator", "am_settlement")
# RavenPack entities with a US exchange listing (the main pull kept country_code = 'US' only: non-US-domiciled US
# listings such as AVGO were missing)
RP_US_LISTED = ("rp_entity_id IN (SELECT DISTINCT rp_entity_id FROM ravenpack_common.rpa_entity_mappings "
                "WHERE data_type = 'LISTING' AND split_part(data_value, ':', 1) IN "
                "('XNYS', 'XNAS', 'XASE', 'ARCX', 'BATS', 'XNGS', 'XNMS', 'XNCM'))")


def X(schema: str, table: str, where: str | None = None, **kw) -> XTask:
    return XTask(schema, table, where=where, **kw)


def extra3_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'extra3' (user-approved 2026-12-05, dataset scoping): smallest first."""
    t: list[wa.Task] = []
    for schema in ("comp_segments_hist_daily", "comp_segments_hist", "compseg"):  # whichever library exists
        for table in ("wrds_segmerged", "seg_customer"):
            if (schema, table) in catalog:
                t.append(X(schema, table))
    for y in YEARS:
        t.append(X("ravenpack_dj", f"rpa_djpr_equities_{y}", f"country_code <> 'US' AND {RP_US_LISTED}",
                   dest=f"rpa_djpr_equities_{y}_nonus"))
    for y in YEARS:
        if ("optionm_all", f"opprcd{y}") in catalog:
            t.append(X("optionm_all", f"opprcd{y}", agg=f"opprcd_agg{y}", dest=f"opprcd_agg{y}"))
    for y in (2023, 2022, 2021, 2020, 2019):  # the probe window first; slim columns
        t.append(X("optionm_all", f"opprcd{y}", cols=OPPRCD_SLIM, dest=f"opprcd_slim{y}"))
    return t


RP_SLIM = ("rpa_date_utc", "timestamp_utc", "rp_story_id", "rp_entity_id", "entity_type", "country_code", "relevance",
           "event_sentiment_score", "event_relevance", "event_similarity_key", "event_similarity_days", "topic", "group",
           "type", "sub_type", "property", "category", "news_type", "earnings_type", "event_start_date_utc",
           "reporting_period", "reporting_end_date_utc", "rp_source_id", "source_name", "css", "nip", "peq", "bee",
           "bmq", "bam", "bca", "ber", "anl_chg", "mcq", "rp_story_event_index", "rp_story_event_count", "provider_id")


def extra4_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'extra4' (2026-12-05): RavenPack FULL edition (DJ + PR + web sources) for the BRAIN probe window, US or
    US-listed entities, slim columns (no headline/text): tests whether BRAIN news18/news12 use the full edition."""
    return [X("ravenpack_full", f"rpa_full_equities_{y}", f"(country_code = 'US' OR {RP_US_LISTED})", cols=RP_SLIM,
              dest=f"rpa_full_equities_{y}_us") for y in (2023, 2022, 2021, 2020, 2019)
            if ("ravenpack_full", f"rpa_full_equities_{y}") in catalog]


def rpnaprobe_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'rpnaprobe' (2026-12-05): one day of the legacy rpna views (full and DJ+PR equities) to see whether they
    expose the full edition and the novelty score (news18 fitting)."""
    day = "timestamp_utc >= '2022-06-01' AND timestamp_utc < '2022-06-02'"
    return [X("rpna", t, day, dest=f"{t}_probe_20220601") for t in ("rpa_full_equities_2022", "rpa_djpr_equities_2022")
            if ("rpna", t) in catalog]


def rpsize_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'rpsize': no tasks; `plan` logs the relations and row counts of the other RavenPack editions."""
    return []


# the per-contract years the extra3 slim pull (2019 to 2023) left out, newest first
OPSLIM_YEARS = (2025, 2024, *range(2018, 2008, -1))


def opslim_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'opslim' (user-approved 2026-12-06, ENG-117): OptionMetrics per-contract quotes with the slim columns for
    the years extra3 did not take, in the same layout (opprcd_slim<year>), so the option8 skew build reads them as is."""
    return [X("optionm_all", f"opprcd{y}", cols=OPPRCD_SLIM, dest=f"opprcd_slim{y}") for y in OPSLIM_YEARS]


def rp2026_task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Group 'rp2026': RavenPack 2026 refreshed after November (run on 2026-12-07/08), US + US-listed, new name."""
    return [X("ravenpack_dj", "rpa_djpr_equities_2026", f"(country_code = 'US' OR {RP_US_LISTED})",
              dest="rpa_djpr_equities_2026_r2")]


_CURRENT: dict = {}
_orig_columns, _orig_select = wa.columns, wa.select_sql


def _columns(cur, schema, table):
    task = _CURRENT.get("task")
    if task is not None and getattr(task, "agg", None):
        import pyarrow as pa
        return [(n, getattr(pa, typ)()) for n, typ in AGG[task.agg][1]]
    cols = _orig_columns(cur, schema, table)
    if task is not None and getattr(task, "cols", None):
        keep = set(task.cols)
        cols = [x for x in cols if x[0] in keep]
    return cols


def _select(task, cols):
    if getattr(task, "agg", None):
        from psycopg2 import sql
        return sql.SQL(AGG[task.agg][0])
    return _orig_select(task, cols)


wa.columns, wa.select_sql = _columns, _select  # run_task looks both up as module globals


GROUP = "main"  # set from --group; selects the task list and the plan key


def tasks_for(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    return {"extra": extra_task_list, "extra2": extra2_task_list, "extra3": extra3_task_list,
            "rp2026": rp2026_task_list, "rpsize": rpsize_task_list, "extra4": extra4_task_list,
            "rpnaprobe": rpnaprobe_task_list, "opslim": opslim_task_list}.get(GROUP, task_list)(catalog)


def T(schema: str, table: str, where: str | None = None) -> wa.Task:
    return wa.Task(schema, table, where=where)


def task_list(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    """Priority order: security master backbone, prices, fundamentals, estimates, options, news, IBES non-EPS."""
    t: list[wa.Task] = []
    # ---- CRSP (CIZ monthly-update schema: runs months past crsp.*)
    for x in ("stksecurityinfohist", "stkissuerinfohist", "stkdelists", "stkdistributions", "stocknames_v2",
              "dsedelist", "metaflaginfo"):
        t.append(T("crsp_m_stock", x))
    t.append(T("crsp_m_stock", "dsf_v2", f"dlycaldt >= '{D_DAILY}'"))
    t.append(T("crsp_m_stock", "dsi", f"date >= '{D_DAILY}'"))  # market indices (vwretd/ewretd)
    t.append(T("crsp_a_ccm", "ccmxpf_lnkhist"))
    # ---- Compustat North America (standard filters: industrial format, standardized, domestic, consolidated)
    std = STD
    for x in ("company", "security", "co_hgic", "idxcst_his", "names"):
        t.append(T("comp", x))
    t.append(T("comp", "fundq", f"datadate >= '{D_FUND}' AND {std}"))
    t.append(T("comp", "funda", f"datadate >= '{D_FUND}' AND {std}"))
    t.append(T("comp", "sec_shortint", f"datadate >= '{D_DAILY}'"))
    # ---- IBES (US): identifiers, consensus, detail, actuals, surprises, recommendations, price targets
    t.append(T("tr_ibes", "idsum"))
    t.append(T("tr_ibes", "statsum_epsus", f"statpers >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "act_epsus", f"anndats >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "surpsum", f"anndats >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "recdsum", f"statpers >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "ptgsum", f"statpers >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "det_epsus", f"anndats >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "recddet", f"anndats >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "ptgdet", f"anndats >= '{D_DAILY}'"))
    # ---- OptionMetrics IvyDB US (all secids): reference/linking tables, option volume + OI by underlying,
    #      security prices, standardized options, vol surface
    for x in ("optionmnames", "secnmd", "securd", "opinfd", "exchgd", "distrd", "zerocd", "idxdvd"):
        t.append(T("optionm_all", x))
    t.append(T("optionm_all", "opvold", f"date >= '{D_DAILY}'"))
    for y in YEARS:
        for fam in ("secprd", "stdopd"):
            if ("optionm_all", f"{fam}{y}") in catalog:
                t.append(T("optionm_all", f"{fam}{y}"))
    for y in YEARS:  # 5 tenors x 3 call + 3 put deltas of 286 grid points per secid-day
        t.append(T("optionm_all", f"vsurfd{y}", "days IN (30, 60, 91, 182, 365) AND abs(delta) IN (25, 50, 75)"))
    # ---- RavenPack DJ edition: US equity news, by year
    for y in YEARS:
        t.append(T("ravenpack_dj", f"rpa_djpr_equities_{y}", "country_code = 'US'"))  # all relevance levels
    for x in ("rpa_entity_mappings", "wrds_rpa_company_mappings", "wrds_rpa_company_mappings_hist", "rpa_taxonomy"):
        t.append(T("ravenpack_common", x))  # entity -> CUSIP/ticker links, event taxonomy
    # ---- IBES non-EPS measures (revenue, EBITDA, CFPS, ...): largest, last
    t.append(T("tr_ibes", "statsum_xepsus", f"statpers >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "act_xepsus", f"anndats >= '{D_DAILY}'"))
    t.append(T("tr_ibes", "det_xepsus", f"anndats >= '{D_DAILY}'"))
    return t


def catalog_rows(cur) -> dict[tuple[str, str], tuple[int, bool, str]]:
    cur.execute("SELECT n.nspname, c.relname, c.reltuples::bigint, has_table_privilege(c.oid, 'SELECT'), c.relkind "
                "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE c.relkind IN ('r','p','m','v') AND n.nspname = ANY(%s)", (list(CANDIDATE_SCHEMAS),))
    return {(s, t): (int(r), bool(sel), k) for s, t, r, sel, k in cur.fetchall()}


def discover(con) -> None:
    cur = con.cursor()
    cat = catalog_rows(cur)
    tasks = tasks_for(set(cat))
    log.info("catalog: %d relations in %s", len(cat), ",".join(CANDIDATE_SCHEMAS))
    for task in tasks:
        key = (task.schema, task.table)
        if key not in cat:
            log.warning("MISSING %s", task.name)
            continue
        rows, sel, kind = cat[key]
        cols = wa.columns(cur, task.schema, task.table)
        names = [n for n, _ in cols]
        bad = [w for w in _where_columns(task.where) if w not in names]
        log.info("%s %s kind=%s rows~%s cols=%d%s%s", "OK " if sel else "NOSELECT", task.name, kind, f"{rows:,}",
                 len(cols), f" WHERE-COLUMNS-MISSING={bad}" if bad else "",
                 "" if len(cols) > 40 else f" [{', '.join(names)}]")
    # neighbours worth knowing about (names only)
    for schema in CANDIDATE_SCHEMAS:
        names = sorted(t for s, t in cat if s == schema and not t[-4:].isdigit() and not t[-1:].isdigit())
        log.info("schema %s (%d non-yearly relations): %s", schema, len(names), ", ".join(names)[:1500])


def _where_columns(where: str | None) -> list[str]:
    """Column names referenced by a constant WHERE clause (quoted literals and SQL keywords skipped)."""
    import re
    skip = {"and", "or", "in", "abs", "not", "null", "is"}
    where = re.sub(r"\(\s*SELECT[^)]*\)", "", where or "", flags=re.I)  # subqueries reference other tables
    toks = re.findall(r"'[^']*'|[a-z_][a-z0-9_]*", where)
    return sorted({t for t in toks if not t.startswith("'") and t not in skip})


def make_plan(con) -> dict:
    cur = con.cursor()
    cat = catalog_rows(cur)
    out, problems = [], []
    for task in tasks_for(set(cat)):
        key = (task.schema, task.table)
        if key not in cat:
            problems.append(f"{task.name}: not found")
            continue
        rows, sel, _ = cat[key]
        if not sel:
            problems.append(f"{task.name}: no SELECT")
            continue
        names = [n for n, _ in wa.columns(cur, task.schema, task.table)]
        bad = [w for w in _where_columns(task.where) if w not in names]
        if bad:
            problems.append(f"{task.name}: where columns missing {bad}")
            continue
        ncols = (len(AGG[task.agg][1]) if getattr(task, "agg", None)
                 else len([n for n in names if n in task.cols]) if getattr(task, "cols", None) else len(names))
        if getattr(task, "cols", None) and ncols != len(task.cols):
            problems.append(f"{task.name}: columns missing {sorted(set(task.cols) - set(names))}")
            continue
        out.append({**dataclasses.asdict(task), "catalog_rows": rows, "ncols": ncols})
    if GROUP == "rpsize":
        cur.execute("SELECT nspname, has_schema_privilege(nspname, 'USAGE') FROM pg_namespace "
                    "WHERE nspname ILIKE '%%raven%%' OR nspname ILIKE 'rpna%%' OR nspname ILIKE '%%seg%%' ORDER BY 1")
        log.info("schema USAGE: %s", ", ".join(f"{s}={u}" for s, u in cur.fetchall()))
        for (s, tb), (rows, sel, _) in sorted(cat.items()):
            if s in ("ravenpack_full", "ravenpack_web", "ravenpack_pr_new", "rpna"):
                log.info("relation %s.%s rows~%s select=%s", s, tb, f"{rows:,}", sel)
    if GROUP in ("extra3", "rp2026"):
        cur.execute("SELECT nspname FROM pg_namespace WHERE nspname ILIKE '%%raven%%' OR nspname ILIKE 'rpna%%' "
                    "OR nspname ILIKE '%%seg%%' ORDER BY 1")
        log.info("libraries matching raven/rpna/seg: %s", ", ".join(r[0] for r in cur.fetchall()))
    plan = {"created_at": c.now_utc().isoformat(), "tasks": out, "problems": problems}
    plan["plan_id"] = hashlib.sha256(json.dumps(plan["tasks"], sort_keys=True).encode()).hexdigest()[:16]
    return plan


def run(con, plan: dict, only: str | None, force: bool) -> int:
    todo = [t for t in plan["tasks"] if not only or f"{t['schema']}.{t['table']}".startswith(only)]
    todo = [t for t in todo
            if force or not c.exists(f"{PREFIX}/{t['schema']}/{t.get('dest') or t['table']}/_manifest.json")]
    log.info("plan %s: %d task(s) to run, ~%s catalog rows (upper bound: filters not applied)", plan["plan_id"],
             len(todo), f"{sum(t['catalog_rows'] for t in todo):,}")
    captured, failed = c.now_utc(), []
    for i, t in enumerate(todo, 1):
        task = XTask(**{k: t[k] for k in ("schema", "table", "filter_column", "lookup", "where")},
                     dest=t.get("dest"), cols=tuple(t["cols"]) if t.get("cols") else None, agg=t.get("agg"))
        _CURRENT["task"] = task
        wa.FETCH_ROWS = max(2_000, min(100_000, CELLS_PER_BATCH // max(1, t["ncols"])))
        t0 = time.monotonic()
        try:
            man = wa.run_task(con, task, None, captured)
        except Exception as e:  # noqa: BLE001 - next task; exit 1 at the end
            con.rollback()
            failed.append(task.name)
            log.error("[%d/%d] %s failed: %s", i, len(todo), task.name, str(e).splitlines()[0][:300])
            if con.closed:
                raise SystemExit(75)  # connection lost: the wrapper reconnects and resumes
            continue
        c.put_json(f"{task.prefix}/_manifest.json", man)
        if man["files"]:
            c.write_meta(task.prefix, task.table, description=f"WRDS {task.name}, full US universe (archived history).",
                         source=f"WRDS PostgreSQL {task.name}" + (f", {task.where}" if task.where else "")
                                + "; alpha-lab scripts/wrds_us_archive.py (dl.jobs.wrds_archive streaming)",
                         notes="One-time archive before the WRDS subscription ends 2026-12-09; row counts in "
                               "_manifest.json. available_at = captured_at_utc = run time (vendor snapshot, not "
                               "point-in-time: use the table's own announcement/filing dates downstream).")
        secs = time.monotonic() - t0
        _CURRENT.pop("task", None)
        log.info("[%d/%d] %s: %s rows, %d file(s), %.0f s (%s rows/s)", i, len(todo), task.prefix, f"{man['rows']:,}",
                 len(man["files"]), secs, f"{man['rows'] / max(secs, 1):,.0f}")
    if failed:
        log.error("%d task(s) failed: %s", len(failed), ", ".join(failed))
        return 1
    log.info("all tasks done")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("botocore").setLevel(logging.WARNING)
    p = argparse.ArgumentParser(prog="wrds_us_archive")
    p.add_argument("mode", choices=["discover", "plan", "run"])
    p.add_argument("--only", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--plan-first", action="store_true", help="run: make the plan on the same connection if missing")
    p.add_argument("--group", choices=["main", "extra", "extra2", "extra3", "rp2026", "rpsize", "extra4", "rpnaprobe",
                                          "opslim"], default="main")
    a = p.parse_args()
    global GROUP, PLAN_KEY
    GROUP = a.group
    if GROUP != "main":
        PLAN_KEY = f"{PREFIX}/_plan/plan_{GROUP}.json"
    plan = None
    if a.mode == "run":
        raw = c.get_bytes(PLAN_KEY)
        if raw is None and not a.plan_first:
            raise SystemExit("no plan: run `plan` first")
        plan = json.loads(raw) if raw is not None else None
    con = wa.connect()
    log.info("WRDS connected")
    try:
        if a.mode == "discover":
            discover(con)
            return 0
        if a.mode == "plan" or plan is None:  # run --plan-first: plan on the same connection (one Duo push)
            plan = make_plan(con)
            c.put_json(PLAN_KEY, plan)
            log.info("plan %s: %d tasks, ~%s catalog rows", plan["plan_id"], len(plan["tasks"]),
                     f"{sum(t['catalog_rows'] for t in plan['tasks']):,}")
            for pr in plan["problems"]:
                log.warning("plan: %s", pr)
            if a.mode == "plan":
                return 0
        return run(con, plan, a.only, a.force)
    finally:
        con.close()
        log.info("WRDS connection closed")


if __name__ == "__main__":
    sys.exit(main())
