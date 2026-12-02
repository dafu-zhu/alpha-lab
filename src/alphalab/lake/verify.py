"""Completeness checks for the raw data pulls in the lake.

The ``check_*`` functions are pure (plain Python in, ``Check`` list out).
``run_verify`` is the only part that talks to S3.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from alphalab.lake.client import LakeClient
from alphalab.lake.sessions import crsp_sessions

Status = Literal["PASS", "FAIL", "WARN"]

PLAN_KEYS = (
    "data/wrds_us/_plan/plan.json",
    "data/wrds_us/_plan/plan_extra.json",
    "data/wrds_us/_plan/plan_extra2.json",
)
KNOWN_DENIED = {"wrdsapps_evtstudy_intraday_rav.rpevts"}
CRSP_START, CRSP_END = date(2010, 1, 4), date(2026, 10, 30)
THETA_START, THETA_END = date(2025, 10, 1), date(2026, 12, 8)
THETA_TABLES = ("greeks_eod", "open_interest")
THETA_TIERS = (1, 2, 3)
# NYSE full-day closures after the last known session (2026-11-27 is a half-day, so it trades).
NYSE_HOLIDAYS_TAIL = frozenset({date(2026, 11, 26), date(2026, 12, 25)})
SPOT_SYMBOLS = ("AAPL", "MSFT", "XOM", "JPM", "KO")
SPOT_MIN_EVALUABLE = 0.8  # share of the planned spot points that must be comparable
SPOT_SKIPPED_SHOWN = 10

TAQ_MANIFEST_PREFIX = "data/equity/taq/bars_1m/_manifests/"
THETA_MANIFEST_PREFIX = "data/option/thetadata/universe_eod/_manifests/"
TAQ_DAILY_PREFIX = "alphalab/staging/taq_daily/"
REPORT_PREFIX = "alphalab/reports/pulls/"


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str


def _ranges(missing: list[date], ordered: list[date]) -> str:
    """Collapse missing dates into runs of consecutive sessions: 'a→b, c'."""
    pos = {d: i for i, d in enumerate(ordered)}
    runs: list[list[date]] = []
    for d in sorted(missing, key=lambda x: pos[x]):
        if runs and pos[d] == pos[runs[-1][1]] + 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
    return ", ".join(
        a.isoformat() if a == b else f"{a.isoformat()}→{b.isoformat()}" for a, b in runs
    )


def check_wrds(
    plans: dict[str, dict], manifest_keys: set[str], known_denied: set[str]
) -> list[Check]:
    out: list[Check] = []
    for plan_name, plan in plans.items():
        missing: list[str] = []
        denied: list[str] = []
        tasks = plan.get("tasks", [])
        for task in tasks:
            name = f"{task['schema']}.{task['table']}"
            key = f"data/wrds_us/{task['schema']}/{task['table']}/_manifest.json"
            if key in manifest_keys:
                continue
            (denied if name in known_denied else missing).append(name)
        label = f"wrds:{plan_name}"
        if missing:
            out.append(Check(label, "FAIL", f"missing manifest: {', '.join(missing)}"))
        else:
            out.append(Check(label, "PASS", f"{len(tasks) - len(denied)}/{len(tasks)} tasks have manifests"))
        if denied:
            out.append(Check(f"{label}:known_denied", "WARN", f"access denied, no manifest: {', '.join(denied)}"))
    return out


def check_taq(sessions: list[date], manifest_dates: set[date]) -> list[Check]:
    ordered = sorted(set(sessions))
    if not ordered:
        return [Check("taq:bars_1m", "FAIL", "no expected sessions to verify against")]
    missing = [d for d in ordered if d not in manifest_dates]
    if missing:
        return [Check("taq:bars_1m", "FAIL",
                      f"{len(missing)}/{len(ordered)} sessions missing: {_ranges(missing, ordered)}")]
    return [Check("taq:bars_1m", "PASS", f"{len(ordered)} sessions have manifests")]


def extend_sessions(
    known: list[date], end: date = THETA_END, holidays: frozenset[date] = NYSE_HOLIDAYS_TAIL
) -> list[date]:
    """``known`` (CRSP) sessions plus weekdays after the last one up to ``end``, minus ``holidays``."""
    out = sorted(set(known))
    day = out[-1] + dt.timedelta(days=1) if out else end + dt.timedelta(days=1)
    while day <= end:
        if day.weekday() < 5 and day not in holidays:
            out.append(day)
        day += dt.timedelta(days=1)
    return out


def check_theta(sessions: list[date], units: set[tuple[str, date, int]]) -> list[Check]:
    ordered = sorted(set(sessions))
    if not ordered:
        return [Check(f"theta:{t}", "FAIL", "no expected sessions to verify against") for t in THETA_TABLES]
    out: list[Check] = []
    for table in THETA_TABLES:
        gaps: list[str] = []
        for tier in THETA_TIERS:
            missing = [d for d in ordered if (table, d, tier) not in units]
            if missing:
                gaps.append(f"tier={tier}: {_ranges(missing, ordered)}")
        name = f"theta:{table}"
        if gaps:
            out.append(Check(name, "FAIL", f"{table} " + "; ".join(gaps)))
        else:
            out.append(Check(name, "PASS", f"{len(ordered)} sessions x tiers {THETA_TIERS[0]}-{THETA_TIERS[-1]}"))
    return out


def spot_check_volume(
    taq_daily_vol: dict[tuple[str, date], int],
    crsp_vol: dict[tuple[str, date], int],
    tol: float = 0.03,
    planned: Iterable[tuple[str, date]] | None = None,
    min_evaluable: float = SPOT_MIN_EVALUABLE,
) -> list[Check]:
    """TAQ vs CRSP daily volume on the ``planned`` (symbol, date) points (default: every point either side has).

    A point is evaluable when TAQ has it and CRSP has a non-zero volume; the others are skipped and named in the
    detail. FAIL when an evaluable point is off by more than ``tol``, or fewer than ``min_evaluable`` of the planned
    points were evaluable."""
    name = "spot:taq_vs_crsp_volume"
    if not taq_daily_vol:
        return [Check(name, "WARN", "taq_daily not built")]
    points = sorted(set(planned) if planned is not None else set(crsp_vol) | set(taq_daily_vol))
    if not points:
        return [Check(name, "WARN", "no planned (symbol, date) points")]
    bad: list[str] = []
    skipped: list[str] = []
    n = 0
    for key in points:
        tv, cv = taq_daily_vol.get(key), crsp_vol.get(key)
        if tv is None or not cv:
            why = "no taq" if tv is None else ("no crsp" if cv is None else "crsp volume 0")
            skipped.append(f"{key[0]} {key[1].isoformat()} ({why})")
            continue
        n += 1
        rel = abs(tv - cv) / cv
        if rel > tol:
            bad.append(f"{key[0]} {key[1].isoformat()} taq={tv} crsp={cv} ({rel:.1%})")
    counts = f"{n}/{len(points)} planned points evaluated, {len(skipped)} skipped"
    if skipped:
        more = len(skipped) - SPOT_SKIPPED_SHOWN
        counts += ": " + "; ".join(skipped[:SPOT_SKIPPED_SHOWN]) + (f"; ... {more} more" if more > 0 else "")
    if bad:
        return [Check(name, "FAIL", f"{len(bad)}/{n} outside {tol:.0%}: " + "; ".join(bad) + f" [{counts}]")]
    if n < min_evaluable * len(points):
        return [Check(name, "FAIL", f"fewer than {min_evaluable:.0%} of the planned points evaluable: {counts}")]
    return [Check(name, "PASS", f"{n} points within {tol:.0%} [{counts}]")]


# ---------------------------------------------------------------- S3 side


def _parse_date(s: str) -> date:
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


def _crsp_sessions(client: LakeClient) -> list[date]:
    return [d for d in crsp_sessions(client) if CRSP_START <= d <= CRSP_END]


def _first_sessions_by_year(sessions: list[date]) -> list[date]:
    firsts: dict[int, date] = {}
    for d in sorted(sessions):
        if 2010 <= d.year <= 2026:
            firsts.setdefault(d.year, d)
    return list(firsts.values())


def _load_taq_daily_vol(client: LakeClient, days: list[date]) -> dict[tuple[str, date], int]:
    """Total ``vol_all`` per (symbol, day) from the Task 4 staging files."""
    import polars as pl

    if not client.list_keys(TAQ_DAILY_PREFIX):
        return {}
    root = client.mirror(TAQ_DAILY_PREFIX, suffixes=(".parquet",))
    files = sorted(root.glob("year=*.parquet"))
    if not files:
        return {}
    df = (
        pl.scan_parquet(files)
        .filter(
            pl.col("date").is_in(days)
            & pl.col("sym_root").is_in(SPOT_SYMBOLS)
            & (pl.col("sym_suffix").is_null() | (pl.col("sym_suffix") == ""))
        )
        .select("sym_root", "date", "vol_all")
        .collect()
    )
    return {(r, d): int(v) for r, d, v in df.iter_rows() if v is not None}


def _load_crsp_vol(client: LakeClient, days: list[date]) -> dict[tuple[str, date], int]:
    """CRSP ``dlyvol`` per (ticker, day), ticker resolved via stocknames_v2."""
    import polars as pl

    names_root = client.mirror("data/wrds_us/crsp_m_stock/stocknames_v2/", suffixes=(".parquet",))
    names = pl.read_parquet(sorted(names_root.rglob("*.parquet")))
    dsf_root = client.mirror("data/wrds_us/crsp_m_stock/dsf_v2/", suffixes=(".parquet",))
    dsf = pl.scan_parquet(sorted(dsf_root.rglob("*.parquet")))
    out: dict[tuple[str, date], int] = {}
    for sym in SPOT_SYMBOLS:
        for d in days:
            hit = names.filter(
                (pl.col("ticker") == sym) & (pl.col("namedt") <= d) & (pl.col("nameenddt") >= d)
            )["permno"].to_list()
            if not hit:
                continue
            row = dsf.filter((pl.col("permno") == hit[0]) & (pl.col("dlycaldt") == d)).select("dlyvol").collect()
            if row.height:
                out[(sym, d)] = int(row["dlyvol"][0])
    return out


def run_verify(client: LakeClient) -> tuple[list[Check], str]:
    checks: list[Check] = []

    plans: dict[str, dict] = {}
    for key in PLAN_KEYS:
        plan = client.read_json(key)
        if plan is None:
            checks.append(Check(f"wrds:{key}", "FAIL", "plan file not found"))
        else:
            plans[key.rsplit("/", 1)[-1]] = plan
    manifest_keys = {k.key for k in client.list_keys("data/wrds_us/") if k.key.endswith("/_manifest.json")}
    checks += check_wrds(plans, manifest_keys, KNOWN_DENIED)

    taq_dates = {
        _parse_date(m.group(1))
        for k in client.list_keys(TAQ_MANIFEST_PREFIX)
        if (m := re.search(r"date=(\d{4}-\d\d-\d\d)\.json$", k.key))
    }
    crsp = _crsp_sessions(client)
    if not crsp:
        checks.append(Check("crsp:sessions", "FAIL", "no CRSP dsf_v2 sessions found; cannot build expected calendar"))
    taq_sessions = extend_sessions(crsp, end=max(taq_dates)) if crsp and taq_dates else crsp
    checks += check_taq(taq_sessions, taq_dates)

    units: set[tuple[str, date, int]] = set()
    for k in client.list_keys(THETA_MANIFEST_PREFIX):
        m = re.search(r"_manifests/(\w+)/date=(\d{4}-\d\d-\d\d)/tier=(\d)\.json$", k.key)
        if m:
            units.add((m.group(1), _parse_date(m.group(2)), int(m.group(3))))
    theta_sessions = extend_sessions(crsp) if crsp else []
    checks += check_theta([d for d in theta_sessions if THETA_START <= d <= THETA_END], units)

    sessions = taq_sessions
    days = _first_sessions_by_year(sessions)
    try:
        taq_vol = _load_taq_daily_vol(client, days)
        crsp_vol = _load_crsp_vol(client, days) if taq_vol else {}
    except Exception as e:  # advisory; never mask the completeness checks
        checks.append(Check("spot:taq_vs_crsp_volume", "WARN", f"spot check unavailable: {type(e).__name__}: {e}"))
    else:
        checks += spot_check_volume(taq_vol, crsp_vol, planned=[(s, d) for s in SPOT_SYMBOLS for d in days])

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M")
    key = f"{REPORT_PREFIX}verify_{stamp}.json"
    client.put_bytes(json.dumps([asdict(c) for c in checks], indent=2).encode(), key)
    return checks, key


def cli_verify() -> int:
    """Entry for ``alab lake verify``: print checks, exit 1 on any FAIL."""
    checks, key = run_verify(LakeClient.from_env())
    for c in checks:
        print(f"[{c.status}] {c.name}: {c.detail}")
    print(f"report: {key}")
    return 1 if any(c.status == "FAIL" for c in checks) else 0
