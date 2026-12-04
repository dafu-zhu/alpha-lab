"""brain_catalog: read-only export of the WorldQuant BRAIN data catalog (datasets + fields) for one region/delay/universe.

User-approved 2026-12-01 ("do A"). Read-only: GET requests only after sign-in; never simulates or submits.
Sign-in follows BRAIN's documented API (platform docs "BRAIN API": POST /authentication with basic auth; biometric
"persona" step completed by the user in the browser when BRAIN asks for it).

Credentials: ~/.brain_credentials, either BRAIN's documented JSON form (["email", "password"]), key=value lines
(email=..., password=...) or two bare lines (email, then password). Never printed or logged.

  uv run python scripts/brain_catalog.py [--region USA] [--delay 1] [--universe TOP3000] [--out configs/brain_fields]

Writes <out>/<region>_d<delay>_<universe>_datasets.csv, ..._fields.csv and the raw JSON pages to
<out>/raw/<date>/ (provenance).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests

API = "https://api.worldquantbrain.com"
PAGE = 50  # page size the BRAIN web app uses for data fields


def credentials() -> tuple[str, str]:
    raw = Path(os.path.expanduser("~/.brain_credentials")).read_text(encoding="utf-8").strip()
    try:
        v = json.loads(raw)
        if isinstance(v, dict):
            v = [v.get("email") or v.get("username"), v.get("password")]
        user, pwd = v[0], v[1]
    except (json.JSONDecodeError, IndexError, TypeError, KeyError):
        lines = [x.strip() for x in raw.splitlines() if x.strip()]
        if all("=" in x for x in lines):  # key=value lines (email=..., password=...)
            kv = {k.strip().lower(): v.strip().strip("'\"") for k, v in (x.split("=", 1) for x in lines)}
            user = kv.get("email") or kv.get("username") or kv.get("user") or kv.get("login")
            pwd = kv.get("password") or kv.get("pass") or kv.get("pwd")
            if not (user and pwd):
                vals = list(kv.values())
                user, pwd = vals[0], vals[1]
        else:
            user, pwd = lines[0], lines[1]
    return user, pwd


def sign_in(s: requests.Session, wait_s: int = 900) -> None:
    s.auth = credentials()
    r = s.post(f"{API}/authentication")
    s.auth = None  # the session cookie / JWT carries on; keep the password out of later requests
    if r.status_code == 401 and r.headers.get("WWW-Authenticate") == "persona":
        url = urljoin(r.url, r.headers["Location"])
        print(f"BIOMETRIC STEP: open this URL in your browser and complete it:\n  {url}", flush=True)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            time.sleep(10)
            p = s.post(url)
            if p.status_code in (200, 201):
                print("signed in (biometric step done)", flush=True)
                return
        raise SystemExit("biometric step not completed in time")
    if r.status_code not in (200, 201):
        raise SystemExit(f"sign-in failed: HTTP {r.status_code} {r.text[:200]}")
    print("signed in", flush=True)


def get(s: requests.Session, path: str, params: dict) -> dict:
    for attempt in range(8):
        r = s.get(f"{API}{path}", params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("Retry-After", 5 * (attempt + 1)))
            print(f"  HTTP {r.status_code} on {path} offset={params.get('offset')}: waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise SystemExit(f"giving up on {path} {params}")


def paged(s: requests.Session, path: str, base: dict, raw_dir: Path, tag: str) -> list[dict]:
    out, offset = [], 0
    while True:
        doc = get(s, path, {**base, "limit": PAGE, "offset": offset})
        (raw_dir / f"{tag}_{offset:06d}.json").write_text(json.dumps(doc), encoding="utf-8")
        rows = doc.get("results", [])
        out += rows
        total = doc.get("count", len(out))
        if not rows or len(out) >= total:
            return out
        offset += PAGE
        time.sleep(0.5)


def flat(d: dict, prefix: str = "") -> dict:
    """Nested JSON -> flat columns (dataset.id, category.name, ...); lists become JSON strings."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        elif isinstance(v, list):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    rows = [flat(r) for r in rows]
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="USA")
    p.add_argument("--delay", type=int, default=1)
    p.add_argument("--universe", default="TOP3000")
    p.add_argument("--out", default="configs/brain_fields")
    a = p.parse_args()
    out = Path(a.out)
    raw_dir = out / "raw" / dt.date.today().isoformat()
    raw_dir.mkdir(parents=True, exist_ok=True)
    base = {"instrumentType": "EQUITY", "region": a.region, "delay": a.delay, "universe": a.universe}
    tag = f"{a.region.lower()}_d{a.delay}_{a.universe.lower()}"

    s = requests.Session()
    sign_in(s)
    datasets = paged(s, "/data-sets", base, raw_dir, f"{tag}_datasets")
    print(f"{len(datasets)} datasets", flush=True)
    fields: list[dict] = []
    for ds in datasets:
        rows = paged(s, "/data-fields", {**base, "dataset.id": ds["id"]}, raw_dir, f"{tag}_fields_{ds['id']}")
        print(f"  {ds['id']:<20} {len(rows):>5} fields", flush=True)
        fields += rows
    write_csv(out / f"{tag}_datasets.csv", datasets)
    write_csv(out / f"{tag}_fields.csv", fields)
    print(f"wrote {out / (tag + '_datasets.csv')} ({len(datasets)}) and {out / (tag + '_fields.csv')} ({len(fields)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
