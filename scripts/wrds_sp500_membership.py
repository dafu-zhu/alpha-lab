"""wrds_sp500_membership: CRSP S&P 500 membership intervals after 2024 (ENG-95), in one read-only WRDS session.

The 2026-12-01 archive of the legacy table (data/wrds_us/crsp_a_indexes/dsp500list) ends 2024-12-31 and no
dsp500list_v2 was retained, so the 2025-2026 part of the native TOPSP500 path has no dated membership.

Approved scope (ENG-95, human-only card "WRDS: Archive CRSP S&P 500 membership for 2025-2026 (up to 10 minutes)"):
only crsp.dsp500list_v2 or its crsp_a_indexes equivalent; only PERMNO and the membership start/end dates; one session
of at most 10 minutes; output only under s3://qr-data-2026/alphalab/backfills/crsp/dsp500list_v2/.

Before connecting: refuses to run when <OUT>/_status.json exists (one session only; --force to override) and reads the
earlier archive, so an unreadable reference never costs the session.
Session (one connection, read-only, statement_timeout 60 s): catalog lookup of the two relations and the SELECT right,
their column names, then one SELECT of the three columns per relation, all rows, intervals as recorded (open ends and
history kept). Closed before any check or write. A watchdog cancels the query in flight and exits 77 SESSION_BUDGET
seconds after start, connect included.
After the session (no WRDS): sp500_membership_verify checks (columns, rows, overlap with the earlier archive, members as
of representative 2025 and 2026 sessions, latest covered date), then writes
  <OUT>/<schema>/dsp500list_v2.parquet + _manifest.json    a relation that passed the checks
  <OUT>/_rejected/<schema>/...                             one that failed them (rows kept; a person decides)
  <OUT>/_verification.json                                 every check per relation
  <OUT>/_status.json                                       the outcome, also when nothing was found
Exit: 0 published and extends coverage past 2024; 1 failed checks or error; 3 unavailable, or no coverage past 2024
(recorded); 77 over budget.

  cd ~/apps/tradesk && docker compose --profile jobs run --rm -T --name alab-sp500 \\
      -v ~/alphalab-sp500:/job:ro --entrypoint python datalake /job/wrds_sp500_membership.py
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time

sys.path.insert(0, os.getcwd())  # the image's working directory holds the `dl` package

import polars as pl  # noqa: E402

import sp500_membership_verify as v  # noqa: E402  (same directory)
from dl import common as c  # noqa: E402
from dl.jobs import wrds_archive as wa  # noqa: E402

log = logging.getLogger("wrds_sp500")
RELATIONS = (("crsp", "dsp500list_v2"), ("crsp_a_indexes", "dsp500list_v2"))
SESSION_BUDGET = 540  # seconds from start, connect included (the approved budget is 10 minutes)
STATEMENT_TIMEOUT = "60s"
PUBLISHED, FAILED, NO_COVERAGE, OVER_BUDGET = 0, 1, 3, 77
TASK = "ENG-95"


def session(captured) -> tuple[dict, dict]:
    """The one WRDS session: (what was found per relation, fetched arrow table per relation)."""
    from psycopg2 import sql
    holder: dict = {}

    def over_budget() -> None:
        log.error("session budget of %d s reached: cancelling the query in flight and exiting", SESSION_BUDGET)
        try:
            if holder.get("con") is not None:
                holder["con"].cancel()
        finally:
            os._exit(OVER_BUDGET)

    timer = threading.Timer(SESSION_BUDGET, over_budget)
    timer.daemon = True
    timer.start()
    t0 = time.monotonic()
    found: dict = {f"{s}.{t}": {"exists": False} for s, t in RELATIONS}
    tables: dict = {}
    con = holder["con"] = wa.connect()
    try:
        log.info("WRDS connected in %.0f s", time.monotonic() - t0)
        with con.cursor() as cur:
            cur.execute(f"SET statement_timeout = '{STATEMENT_TIMEOUT}'")
        con.commit()
        with con.cursor() as cur:
            cur.execute("SELECT n.nspname, c.relname, c.relkind, has_table_privilege(c.oid, 'SELECT') "
                        "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE c.relname = %s AND n.nspname = ANY(%s)",
                        (RELATIONS[0][1], [s for s, _ in RELATIONS]))
            catalog = cur.fetchall()
        con.commit()
        for schema, table, kind, can_select in catalog:
            name = f"{schema}.{table}"
            found[name] = {"exists": True, "relkind": kind, "select": bool(can_select)}
            if not can_select:
                log.warning("%s: no SELECT right", name)
                continue
            try:
                with con.cursor() as cur:
                    cols = wa.columns(cur, schema, table)
                    found[name]["columns"] = [n for n, _ in cols]
                    names = v.resolve([n for n, _ in cols])
                    if names is None:
                        log.warning("%s: permno/start/end columns not found in %s", name, found[name]["columns"])
                        continue
                    keep = [next(x for x in cols if x[0] == n) for n in names]
                    q = sql.SQL("SELECT {}, {}, {} FROM {}.{} ORDER BY 1, 2").format(
                        *(sql.Identifier(n) for n in names), sql.Identifier(schema), sql.Identifier(table))
                    t1 = time.monotonic()
                    cur.execute(q)
                    rows = cur.fetchall()
                con.commit()
                tables[schema] = wa.to_table(rows, keep, captured)
                found[name] |= {"fetched_rows": len(rows), "fetch_seconds": round(time.monotonic() - t1, 1)}
                log.info("%s: %d rows of (%s) in %.1f s", name, len(rows), ", ".join(names), time.monotonic() - t1)
            except Exception as e:  # noqa: BLE001 - record and try the other relation
                con.rollback()
                found[name]["error"] = str(e).splitlines()[0][:300]
                log.error("%s: %s", name, found[name]["error"])
    finally:
        con.close()
        timer.cancel()
        log.info("WRDS session closed after %.0f s", time.monotonic() - t0)
    found["_session_seconds"] = round(time.monotonic() - t0, 1)
    return found, tables


def publish(schema: str, table, res: dict, found: dict, captured) -> str:
    base = f"{v.OUT}/{schema}" if res["ok"] else f"{v.OUT}/_rejected/{schema}"
    key = f"{base}/dsp500list_v2.parquet"
    c.write_parquet(key, table)
    c.put_json(f"{base}/_manifest.json", {
        "task": TASK, "source": f"WRDS PostgreSQL {schema}.dsp500list_v2", "relation": found,
        "columns": {f.name: str(f.type) for f in table.schema}, "rows": table.num_rows, "key": key,
        "captured_at_utc": captured.isoformat(), "checks_ok": res["ok"], "check_reasons": res["reasons"],
        "notes": "Intervals as recorded by CRSP (open ends and history kept); only PERMNO and the membership "
                 "start/end dates were selected. available_at = captured_at_utc = run time (vendor snapshot)."})
    if res["ok"]:
        try:
            c.write_meta(base, "dsp500list_v2", description=f"CRSP S&P 500 membership intervals ({schema}.dsp500list_v2)",
                         source=f"WRDS PostgreSQL {schema}.dsp500list_v2 (permno, start, end); alpha-lab "
                                "scripts/wrds_sp500_membership.py",
                         notes="One session before the WRDS subscription ends 2026-12-09 (ENG-95). Membership is "
                               "inclusive: start <= day <= end. Checks in ../_verification.json.")
        except Exception as e:  # noqa: BLE001 - the data and manifest are written; the .meta is a convenience
            log.warning("write_meta %s: %s", base, e)
    return key


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("botocore").setLevel(logging.WARNING)
    p = argparse.ArgumentParser(prog="wrds_sp500_membership")
    p.add_argument("--force", action="store_true", help="run although <OUT>/_status.json exists")
    a = p.parse_args()
    status_key = f"{v.OUT}/_status.json"
    if c.exists(status_key) and not a.force:
        log.error("%s exists: this pull already ran (one session only). --force to run again.", status_key)
        return FAILED
    old, old_info = v.load_old()
    if old is None:
        log.error("earlier archive unreadable (%s): not connecting", old_info)
        return FAILED
    log.info("earlier archive: %d intervals, last date %s", old.height, old["end"].max())

    captured = c.now_utc()
    found, tables = session(captured)

    results, keys = {}, {}
    for schema, table in tables.items():
        name = f"{schema}.dsp500list_v2"
        try:
            raw = pl.from_arrow(table)
            res = v.verify(raw, v.resolve(raw.columns), old)
        except Exception as e:  # noqa: BLE001 - keep the rows of the one session even when a check crashes
            log.exception("%s: checks failed to run", name)
            res = {"ok": False, "reasons": [f"checks crashed: {e}"]}
        results[name] = res
        keys[name] = publish(schema, table, res, found.get(name, {}), captured)
        log.info("%s: checks %s%s -> %s", name, "ok" if res["ok"] else "FAILED",
                 "" if res["ok"] else f" ({'; '.join(res['reasons'])})", keys[name])

    passed = {n: r for n, r in results.items() if r["ok"]}
    primary = max(passed, key=lambda n: passed[n]["coverage"]["latest_covered_date"]) if passed else None
    if not tables:
        outcome = "unavailable"
    elif primary is None:
        outcome = "failed_checks"
    elif not passed[primary]["extends_coverage"]:
        outcome = "no_coverage_after_2024"
    else:
        outcome = "published"
    prim = passed.get(primary, {})
    status = {"task": TASK, "outcome": outcome, "captured_at_utc": captured.isoformat(), "relations": found,
              "primary": primary, "primary_key": keys.get(primary),
              "latest_covered_date": prim.get("coverage", {}).get("latest_covered_date"),
              "latest_is_lower_bound": prim.get("coverage", {}).get("latest_is_lower_bound"),
              "covers_2025": prim.get("covers_2025"), "covers_2026_through": prim.get("covers_2026_through"),
              "earlier_archive": old_info, "keys": keys}
    c.put_bytes(f"{v.OUT}/_verification.json", v.dumps({"task": TASK, "results": results}).encode(),
                "application/json")
    c.put_bytes(status_key, v.dumps(status).encode(), "application/json")
    log.info("outcome %s: primary %s, latest covered %s%s", outcome, primary, status["latest_covered_date"],
             " (lower bound)" if status["latest_is_lower_bound"] else "")
    return {"published": PUBLISHED, "failed_checks": FAILED}.get(outcome, NO_COVERAGE)


if __name__ == "__main__":
    sys.exit(main())
