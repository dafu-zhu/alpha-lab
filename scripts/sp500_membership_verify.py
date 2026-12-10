"""sp500_membership_verify: checks for the CRSP S&P 500 membership pull of ENG-95. Never connects to WRDS.

Pure checks over membership intervals (PERMNO, start, end), used by wrds_sp500_membership.py right after its session
closes and before anything is written, plus two read-only modes over the bucket:

  preflight   the earlier archive (data/wrds_us/crsp_a_indexes/dsp500list, the legacy table, which ends 2024-12-31):
              columns, rows, date span, members on its last date; and what already sits under the output prefix.
  published   re-run the checks on the published files. Prints; writes nothing.

Membership is inclusive: a PERMNO is a member on day d when start <= d <= end. An end that is null or on/after
2100-01-01 is an open-end sentinel; CRSP's legacy table instead closes open memberships at the file's last date, so the
latest covered date is the largest finite end when there are no sentinels (and a lower bound when there are).

Runs in the datalake image (polars, pyarrow, the `dl` package):

  cd ~/apps/tradesk && docker compose --profile jobs run --rm -T --name alab-sp500-check \\
      -v ~/alphalab-sp500:/job:ro --entrypoint python datalake /job/sp500_membership_verify.py preflight
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys

import polars as pl

OLD_PREFIX = "data/wrds_us/crsp_a_indexes/dsp500list/"
OUT = "alphalab/backfills/crsp/dsp500list_v2"
PERMNO_COLS = ("permno",)
START_COLS = ("mbrstartdt", "start", "mbrstartdate", "startdt", "begdt")
END_COLS = ("mbrenddt", "ending", "mbrenddate", "enddt", "end")
OPEN_END = dt.date(2100, 1, 1)
# representative sessions of the 2025-2026 window (all NYSE trading days), the newest being the latest retained session
SESSIONS = (dt.date(2025, 1, 2), dt.date(2025, 6, 30), dt.date(2025, 12, 31), dt.date(2026, 1, 2),
            dt.date(2026, 6, 30), dt.date(2026, 11, 30), dt.date(2026, 12, 4))
COUNT_BAND = (495, 510)  # S&P 500 members on a covered day (share classes push it a little above 500)
SAMPLE_DAYS = tuple(dt.date(y, m, d) for y in range(2010, 2025) for m, d in ((6, 30), (12, 31)))
MAX_SET_DIFF = 2  # members that may differ between the old and new table on a sample day
LIST_MAX = 20


def resolve(columns: list[str]) -> tuple[str, str, str] | None:
    """(permno, start, end) column names of a membership table, or None when one of them is missing."""
    low = {c.lower(): c for c in columns}
    found = [next((low[n] for n in names if n in low), None) for names in (PERMNO_COLS, START_COLS, END_COLS)]
    return tuple(found) if all(found) else None  # type: ignore[return-value]


def normalize(df: pl.DataFrame, names: tuple[str, str, str]) -> pl.DataFrame:
    p, s, e = names
    return df.select(pl.col(p).cast(pl.Int64).alias("permno"), pl.col(s).cast(pl.Date).alias("start"),
                     pl.col(e).cast(pl.Date).alias("end"))


def _open(df: pl.DataFrame) -> pl.Expr:
    return pl.col("end").is_null() | (pl.col("end") >= OPEN_END)


def members(df: pl.DataFrame, day: dt.date) -> set[int]:
    return set(df.filter((pl.col("start") <= day) & (_open(df) | (pl.col("end") >= day)))["permno"].to_list())


def basic(df: pl.DataFrame) -> dict:
    return {"rows": df.height, "permnos": df["permno"].n_unique(),
            "null_permno": df["permno"].null_count(), "null_start": df["start"].null_count(),
            "open_end": df.filter(_open(df)).height,
            "end_before_start": df.filter(pl.col("end").is_not_null() & (pl.col("end") < pl.col("start"))).height,
            "duplicate_permno_start": df.height - df.unique(["permno", "start"]).height,
            "min_start": df["start"].min(), "max_start": df["start"].max()}


def coverage(df: pl.DataFrame) -> dict:
    finite = df.filter(~_open(df))
    max_end = finite["end"].max() if finite.height else None
    n_open = df.height - finite.height
    max_start = df["start"].max()
    if n_open == 0:
        latest, lower_bound = max_end, False
    else:
        latest, lower_bound = max(d for d in (max_end, max_start) if d is not None), True
    return {"max_finite_end": max_end, "ending_on_max_finite_end": finite.filter(pl.col("end") == max_end).height
            if max_end else 0, "open_end": n_open, "latest_covered_date": latest,
            "latest_is_lower_bound": lower_bound}


def compare_old(new: pl.DataFrame, old: pl.DataFrame) -> dict:
    """Overlap with the earlier archive. Its intervals still open on its last date (cap) must continue in the new
    table; closed ones should reappear unchanged; membership on sample days must agree."""
    cap = old["end"].max()
    key = ["permno", "start"]
    j = old.join(new.rename({"end": "end_new"}).with_columns(pl.lit(True).alias("hit")), on=key, how="left")
    hit = pl.col("hit").fill_null(False)
    new_open = pl.col("end_new").is_null() | (pl.col("end_new") >= OPEN_END)
    closed = j.filter(pl.col("end") < cap)
    at_cap = j.filter(pl.col("end") >= cap)
    missing = j.filter(~hit)
    new_hist = new.filter(pl.col("start") <= cap).join(old.select(key), on=key, how="anti")
    days = []
    for d in SAMPLE_DAYS + (cap,):
        a, b = members(old, d), members(new, d)
        days.append({"date": d, "old": len(a), "new": len(b), "only_old": len(a - b), "only_new": len(b - a)})
    worst = max(days, key=lambda r: r["only_old"] + r["only_new"])
    return {
        "old_rows": old.height, "old_last_date": cap,
        "old_closed": closed.height,
        "old_closed_same_end": closed.filter(hit & ~new_open & (pl.col("end_new") == pl.col("end"))).height,
        "old_closed_end_changed": closed.filter(hit & (new_open | (pl.col("end_new") != pl.col("end")))).height,
        "old_open_at_last_date": at_cap.height,
        "old_open_continued": at_cap.filter(hit & (new_open | (pl.col("end_new") >= cap))).height,
        "old_open_ended_earlier": at_cap.filter(hit & ~new_open & (pl.col("end_new") < cap)).height,
        "old_missing_in_new": missing.height,
        "old_missing_in_new_examples": missing.head(LIST_MAX).select(key + ["end"]).rows(),
        "new_history_not_in_old": new_hist.height,
        "new_history_not_in_old_examples": new_hist.head(LIST_MAX).rows(),
        "new_starting_after_old_last_date": new.filter(pl.col("start") > cap).height,
        "sample_days": days, "sample_days_worst": worst,
        "sample_days_ok": all(r["only_old"] + r["only_new"] <= MAX_SET_DIFF for r in days),
    }


def asof(df: pl.DataFrame, latest: dt.date | None, extra: tuple[dt.date, ...] = ()) -> list[dict]:
    out = []
    for d in sorted(set(SESSIONS + extra)):
        n = len(members(df, d))
        covered = latest is not None and d <= latest
        out.append({"date": d, "members": n, "covered": covered,
                    "in_band": COUNT_BAND[0] <= n <= COUNT_BAND[1] if covered else None})
    return out


def changes_by_year(df: pl.DataFrame, latest: dt.date | None) -> list[dict]:
    first = df["start"].min()
    out = []
    for y in (2023, 2024, 2025, 2026):
        lo, hi = dt.date(y, 1, 1), dt.date(y, 12, 31)
        adds = df.filter((pl.col("start") >= lo) & (pl.col("start") <= hi) & (pl.col("start") > first)).height
        drops = df.filter(~_open(df) & (pl.col("end") >= lo) & (pl.col("end") <= hi)
                          & (pl.col("end") < (latest or OPEN_END))).height
        out.append({"year": y, "adds": adds, "drops": drops})
    return out


def verify(raw: pl.DataFrame, names: tuple[str, str, str] | None, old: pl.DataFrame | None) -> dict:
    """Every check for one fetched relation. `old` is the normalized earlier archive (None when unreadable)."""
    if names is None:
        return {"ok": False, "reasons": ["permno/start/end columns not found"], "columns": raw.columns}
    df = normalize(raw, names)
    b, cov = basic(df), coverage(df)
    latest = cov["latest_covered_date"]
    res = {"columns": {"permno": names[0], "start": names[1], "end": names[2]},
           "column_types": {k: str(raw.schema[n]) for k, n in zip(("permno", "start", "end"), names)},
           "basic": b, "coverage": cov, "asof": asof(df, latest, (latest,) if latest else ()),
           "changes_by_year": changes_by_year(df, latest)}
    reasons = []
    if b["rows"] == 0:
        reasons.append("no rows")
    if b["null_permno"] or b["null_start"]:
        reasons.append("null permno or start")
    if b["end_before_start"]:
        reasons.append("intervals ending before they start")
    if b["duplicate_permno_start"]:
        reasons.append("duplicate (permno, start) intervals")
    bad = [r for r in res["asof"] if r["covered"] and not r["in_band"]]
    if bad:
        reasons.append(f"member counts outside {COUNT_BAND} on covered sessions: "
                       + ", ".join(f"{r['date']}={r['members']}" for r in bad))
    if old is not None:
        cmp = compare_old(df, old)
        res["vs_old"] = cmp
        if not cmp["sample_days_ok"]:
            w = cmp["sample_days_worst"]
            reasons.append(f"membership differs from the earlier archive on {w['date']} "
                           f"(only old {w['only_old']}, only new {w['only_new']})")
        if cmp["old_open_ended_earlier"]:
            reasons.append(f"{cmp['old_open_ended_earlier']} memberships open at the earlier archive's last date "
                           "end before it in the new table")
    else:
        reasons.append("earlier archive unavailable: overlap not checked")
    old_cap = old["end"].max() if old is not None else dt.date(2024, 12, 31)
    res["extends_coverage"] = latest is not None and latest > old_cap
    res["covers_2025"] = latest is not None and latest >= dt.date(2025, 12, 31)
    res["covers_2026_through"] = latest if latest is not None and latest >= dt.date(2026, 1, 2) else None
    res["ok"], res["reasons"] = not reasons, reasons
    return res


def _jsonable(o):
    return o.isoformat() if isinstance(o, (dt.date, dt.datetime)) else str(o)


def dumps(o) -> str:
    return json.dumps(o, indent=1, default=_jsonable)


# ---------------------------------------------------------------- bucket (datalake image only)
def _c():
    sys.path.insert(0, os.getcwd())  # the image's working directory holds the `dl` package
    from dl import common as c
    return c


def read_parts(prefix: str) -> pl.DataFrame | None:
    c = _c()
    keys = sorted(k["Key"] for k in c.list_keys(prefix) if k["Key"].endswith(".parquet"))
    if not keys:
        return None
    return pl.concat([pl.read_parquet(io.BytesIO(c.get_bytes(k))) for k in keys], how="vertical_relaxed")


def load_old() -> tuple[pl.DataFrame | None, dict]:
    raw = read_parts(OLD_PREFIX)
    if raw is None:
        return None, {"prefix": OLD_PREFIX, "found": False}
    names = resolve(raw.columns)
    info = {"prefix": OLD_PREFIX, "found": True, "columns": {n: str(t) for n, t in raw.schema.items()},
            "resolved": names}
    if names is None:
        return None, info
    df = normalize(raw, names)
    info |= {"basic": basic(df), "coverage": coverage(df)}
    cap = df["end"].max()
    info["members_on_last_date"] = len(members(df, cap))
    return df, info


def main() -> int:
    p = argparse.ArgumentParser(prog="sp500_membership_verify")
    p.add_argument("mode", choices=["preflight", "published"])
    a = p.parse_args()
    c = _c()
    old, info = load_old()
    if a.mode == "preflight":
        existing = [(k["Key"], k["Size"]) for k in c.list_keys(OUT + "/")]
        print(dumps({"earlier_archive": info, "output_prefix": OUT + "/", "output_objects": existing}))
        return 0 if old is not None else 1
    out = {}
    for k in sorted(k["Key"] for k in c.list_keys(OUT + "/")):
        if k.endswith("/dsp500list_v2.parquet") and "/_rejected/" not in k:
            raw = pl.read_parquet(io.BytesIO(c.get_bytes(k)))
            out[k] = verify(raw, resolve(raw.columns), old)
    print(dumps(out or {"published": None}))
    return 0 if out and all(r["ok"] for r in out.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
