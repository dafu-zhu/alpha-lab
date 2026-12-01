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
                     "tr_insiders", "crsp_a_indexes", "contrib_global_factor", "tr_13f")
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


GROUP = "main"  # set from --group; selects the task list and the plan key


def tasks_for(catalog: set[tuple[str, str]]) -> list[wa.Task]:
    return {"extra": extra_task_list, "extra2": extra2_task_list}.get(GROUP, task_list)(catalog)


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
        out.append({**dataclasses.asdict(task), "catalog_rows": rows, "ncols": len(names)})
    plan = {"created_at": c.now_utc().isoformat(), "tasks": out, "problems": problems}
    plan["plan_id"] = hashlib.sha256(json.dumps(plan["tasks"], sort_keys=True).encode()).hexdigest()[:16]
    return plan


def run(con, plan: dict, only: str | None, force: bool) -> int:
    todo = [t for t in plan["tasks"] if not only or f"{t['schema']}.{t['table']}".startswith(only)]
    todo = [t for t in todo if force or not c.exists(f"{PREFIX}/{t['schema']}/{t['table']}/_manifest.json")]
    log.info("plan %s: %d task(s) to run, ~%s catalog rows (upper bound: filters not applied)", plan["plan_id"],
             len(todo), f"{sum(t['catalog_rows'] for t in todo):,}")
    captured, failed = c.now_utc(), []
    for i, t in enumerate(todo, 1):
        task = wa.Task(**{k: t[k] for k in ("schema", "table", "filter_column", "lookup", "where")})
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
        log.info("[%d/%d] %s: %s rows, %d file(s), %.0f s (%s rows/s)", i, len(todo), task.name, f"{man['rows']:,}",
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
    p.add_argument("--group", choices=["main", "extra", "extra2"], default="main")
    a = p.parse_args()
    global GROUP, PLAN_KEY
    GROUP = a.group
    if GROUP != "main":
        PLAN_KEY = f"{PREFIX}/_plan/plan_{GROUP}.json"
    plan = None
    if a.mode == "run":
        raw = c.get_bytes(PLAN_KEY)
        if raw is None:
            raise SystemExit("no plan: run `plan` first")
        plan = json.loads(raw)
    con = wa.connect()
    log.info("WRDS connected")
    try:
        if a.mode == "discover":
            discover(con)
            return 0
        if a.mode == "plan":
            plan = make_plan(con)
            c.put_json(PLAN_KEY, plan)
            log.info("plan %s: %d tasks, ~%s catalog rows", plan["plan_id"], len(plan["tasks"]),
                     f"{sum(t['catalog_rows'] for t in plan['tasks']):,}")
            for pr in plan["problems"]:
                log.warning("plan: %s", pr)
            return 0
        return run(con, plan, a.only, a.force)
    finally:
        con.close()
        log.info("WRDS connection closed")


if __name__ == "__main__":
    sys.exit(main())
