"""brain_pnl: read-only download of BRAIN daily PnL for the calibration alphas (configs/brain_calibration/summary.csv).

User-approved 2026-12-01 ("yes" to pulling daily PnL for the 20 calibration alphas through the read-only API).
GET only after sign-in (reuses brain_catalog.sign_in); never simulates or submits.

  1. GET /users/self/alphas (paged) -> match each calibration row by expression (whitespace-insensitive), region USA,
     delay 1, universe TOP3000; ties broken by the IS Sharpe/fitness on the screenshot.
  2. GET /alphas/{id}/recordsets/pnl for each match (BRAIN answers 200 + Retry-After while it builds the recordset).

Writes (local only: the repo is public, BRAIN output is not committed):
  <out>/matched.csv          calibration id -> BRAIN alpha id, settings, IS stats from the API
  <out>/pnl/<id>.csv         date, pnl (cumulative, as BRAIN returns it)
  <out>/raw/<date>/          matched alpha JSON + raw recordsets (provenance)
The full alpha list is only kept in memory (it can hold the user's own ideas).

  uv run python scripts/brain_pnl.py [--out configs/brain_calibration] [--only A002 ...]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brain_catalog import API, paged, sign_in  # noqa: E402


def norm(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "").rstrip(";")


def recordset(s: requests.Session, alpha_id: str, name: str, wait_s: int = 600) -> dict:
    deadline = time.time() + wait_s
    while time.time() < deadline:
        r = s.get(f"{API}/alphas/{alpha_id}/recordsets/{name}", timeout=60)
        if r.status_code == 429 or r.status_code >= 500 or (r.ok and not r.content and "Retry-After" in r.headers):
            time.sleep(float(r.headers.get("Retry-After", 5)))
            continue
        r.raise_for_status()
        return r.json()
    raise SystemExit(f"{alpha_id}: recordset {name} not ready after {wait_s} s")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="configs/brain_calibration")
    p.add_argument("--only", nargs="*", default=None, help="calibration ids to (re)fetch; merged into matched.csv")
    a = p.parse_args()
    out = Path(a.out)
    calib = list(csv.DictReader((out / "summary.csv").open(encoding="utf-8")))
    if a.only:
        calib = [c for c in calib if c["id"] in a.only]
    raw = out / "raw" / dt.date.today().isoformat()
    (out / "pnl").mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    s = requests.Session()
    sign_in(s)
    with tempfile.TemporaryDirectory() as tmp:  # list pages are not kept on disk
        alphas = paged(s, "/users/self/alphas", {"order": "-dateCreated"}, Path(tmp), "alphas")
    print(f"{len(alphas)} alphas on the account", flush=True)
    by_expr: dict[str, list[dict]] = {}
    usa = []
    for x in alphas:
        st = x.get("settings") or {}
        if (st.get("region"), st.get("delay"), st.get("universe")) != ("USA", 1, "TOP3000"):
            continue
        usa.append(x)
        by_expr.setdefault(norm((x.get("regular") or {}).get("code", "")), []).append(x)

    def by_stats(c: dict) -> list[dict]:
        """Fallback when the transcribed expression differs from what was typed: IS Sharpe, fitness and turnover
        all equal to the screenshot's (2-decimal) values."""
        def close(x: dict) -> bool:
            i = x.get("is") or {}
            return (abs(i.get("sharpe", 99) - float(c["sharpe"])) < 0.006
                    and abs(i.get("fitness", 99) - float(c["fitness"])) < 0.006
                    and abs(i.get("turnover", 99) * 100 - float(c["turnover_pct"])) < 0.006)
        return [x for x in usa if close(x)]

    rows = []
    for c in calib:
        cands, how = by_expr.get(norm(c["expression"]), []), "expression"
        if not cands:
            cands, how = by_stats(c), "IS stats"
            if len(cands) != 1:
                print(f"  {c['id']}: NO MATCH ({len(cands)} by stats) for {c['expression'][:70]}", flush=True)
                continue
            print(f"  {c['id']}: matched by IS stats; BRAIN code: {(cands[0].get('regular') or {}).get('code')}",
                  flush=True)
        want = (float(c["sharpe"]), float(c["fitness"]))
        best = min(cands, key=lambda x: abs((x.get("is") or {}).get("sharpe", 9) - want[0])
                   + abs((x.get("is") or {}).get("fitness", 9) - want[1]))
        st, isx = best.get("settings") or {}, best.get("is") or {}
        (raw / f"alpha_{c['id']}_{best['id']}.json").write_text(json.dumps(best), encoding="utf-8")
        rs = recordset(s, best["id"], "pnl")
        (raw / f"pnl_{c['id']}_{best['id']}.json").write_text(json.dumps(rs), encoding="utf-8")
        names = [f["name"] for f in rs.get("schema", {}).get("properties", [])]
        with (out / "pnl" / f"{c['id']}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(names)
            w.writerows(rs.get("records", []))
        rows.append({"id": c["id"], "alpha_id": best["id"], "matched_by": how, "n_candidates": len(cands), "pnl_days": len(rs.get("records", [])),
                     "sharpe_api": isx.get("sharpe"), "sharpe_screen": c["sharpe"], "fitness_api": isx.get("fitness"),
                     "fitness_screen": c["fitness"], "turnover_api": isx.get("turnover"),
                     **{f"settings.{k}": v for k, v in st.items()}})
        print(f"  {c['id']} -> {best['id']}: {len(rs.get('records', []))} PnL rows, IS sharpe {isx.get('sharpe')} "
              f"(screen {c['sharpe']}), {len(cands)} candidate(s)", flush=True)
        time.sleep(1)
    if a.only and (out / "matched.csv").exists():  # keep the rows of ids not refetched
        old = [r for r in csv.DictReader((out / "matched.csv").open(encoding="utf-8")) if r["id"] not in a.only]
        rows = sorted(old + rows, key=lambda r: r["id"])
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with (out / "matched.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    n_new = sum(1 for r in rows if r["id"] in {c["id"] for c in calib})
    print(f"matched {n_new}/{len(calib)} requested ({len(rows)} rows in matched.csv); wrote {out / 'matched.csv'} and {out / 'pnl'}/")
    return 0 if n_new == len(calib) else 1


if __name__ == "__main__":
    sys.exit(main())
