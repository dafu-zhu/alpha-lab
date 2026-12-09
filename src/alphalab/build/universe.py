"""Daily TOPN universe membership (liquidity-ranked), approximating BRAIN TOP3000/2000/1000/500/200.

``build_universes`` is a pure function of (panel, calendar, rule); file writing is separate
(``write_universes`` / ``build_universe``). The rule fields are calibration knobs.

Conventions
-----------
* Ranking on a rebalance date R uses data through the previous session only (R's own row is never read).
* ``adv20_dollar`` = mean of ``close * volume`` over the ``lookback`` sessions ending at the previous
  session, ignoring null-close rows. A security with fewer than ``lookback`` valid sessions in the
  window still ranks if it has at least ``lookback // 2`` (10 for the default 20). ``cap`` = the previous
  session's ``cap`` (a security without a row on that session does not rank). ``cap_adv`` = the geometric mean
  sqrt(previous session's cap x the ``lookback`` dollar-volume mean above): size and liquidity together (BRAIN's
  TOP3000 holds more low-dollar-volume names than a liquidity ranking and more cheap/small names than a size
  ranking; batch-2 calibration). It needs both parts, with a positive cap.
* Eligibility: only panel rows whose ``security_subtype`` is in ``eligible_subtypes`` count. The real
  panel codes common stock as ``COM``; REIT and ADR are not coded separately (CRSP carries ETF/CEF/UNK
  for the rest), so the default is ``{"COM"}``. ETFs, funds and unknowns are excluded.
* A security whose last panel row precedes the rebalance date is not ranked (already gone).
* Rebalance: ``daily`` every session, ``monthly`` first session of each month, ``quarterly`` first
  session of Jan/Apr/Jul/Oct. The first session has no previous session and never rebalances.
* ``buffer`` (stay-in hysteresis, any rebalance): on a rebalance a security is a member if its rank is
  ``<= N``, or if it was a member at the previous rebalance and its rank is ``<= floor(N * (1 + buffer))``.
  Each size keeps its own state (nested sizes stay nested only for ``buffer == 0``).
* Daily rebalance skips the (rebalance x window x security) join: scores come from a dense
  (session x security) matrix, mean of the non-null values over sessions ``[r - lookback, r - 1]``.
* Membership holds until the next rebalance and ends early after the security's last panel row
  (delisting pseudo-rows are panel rows). Ties break by lower ``sec_id``.
* BRAIN-calibrated daily knobs (calibration batches 3-5; daily rebalance only, all off by default):
  ``cap_gate`` ranks only securities whose previous-session ``cap`` is at least the gate (a hard gate: the stay-in
  buffer never keeps a security under it); ``size_buffers`` overrides ``buffer`` per size (e.g. 0.05 for 3000 and
  0.03 below); ``confirm`` admits a non-member only after it ranked ``<= N`` on that many sessions in a row;
  ``min_stay`` keeps a new member for its first ``min_stay`` sessions whatever its rank; ``require_close`` drops a
  member from the sessions it has no close, without ending its membership (it is back the next session with a close,
  with no new confirmation). Membership still ends after the security's last panel row.
* Every membership row carries ``source`` = ``SOURCE`` and ``available_at`` = 00:00 America/New_York (in UTC)
  of the rebalance date that started its membership period (the ranking uses data through the previous session).

TOPSP500 (``build_sp500`` / ``build_sp500_universe``) is not ranked: it is the S&P 500 as CRSP records it, one
interval per (permno, membership) with both ends inclusive (an addition effective on day D starts on D; the stock it
replaces usually ends on the session before). Intervals are kept as CRSP records them. A member on session d has ``mbrstartdt <= d <= mbrenddt``; the permno maps to
the ``sec_id`` its master ``id_map`` range gives on d (unmapped member sessions are dropped and counted). CRSP closes
still-open memberships at the archive's last covered date, so no session after ``coverage_end`` has rows, and every
year file's meta records ``coverage_end`` (``FeatureStore.universe`` refuses windows that run past it).
``available_at`` = 00:00 America/New_York of the session (S&P announces changes before they take effect).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

from alphalab.build.equity_daily import _permno_sec
from alphalab.build.master import FAR_FUTURE, UTC_US, _git_commit, avail_at
from alphalab.lake.client import LakeClient, check_mirror_destinations, clear_etag
from alphalab.utils.private import refuse_inside_git

log = logging.getLogger(__name__)

PANEL_PREFIX = "alphalab/panel/equity_daily/"
CALENDAR_KEY = "alphalab/master/calendar.parquet"
ID_MAP_KEY = "alphalab/master/id_map.parquet"
UPLOAD_PREFIX = "alphalab/universe/"
DEFAULT_SIZES = (3000, 2000, 1000, 500, 200)
OUTPUT_YEARS = range(2010, 2027)  # 2009 is warm-up only
SOURCE = "alphalab_universe"
SCHEMA = {"date": pl.Date, "sec_id": pl.Int64, "source": pl.String, "available_at": UTC_US}
# TOPSP500: the CRSP S&P 500 membership archive; its status JSON names the published table and the last covered date
SP500_STATUS_KEY = "alphalab/backfills/crsp/dsp500list_v2/_status.json"
SP500_DIR = "topsp500"
SP500_SOURCE = "crsp_dsp500list_v2"


METRICS = ("adv20_dollar", "cap", "cap_adv")


@dataclass(frozen=True)
class UniverseRule:
    metric: Literal["adv20_dollar", "cap", "cap_adv"] = "adv20_dollar"
    lookback: int = 20
    rebalance: Literal["daily", "monthly", "quarterly"] = "monthly"
    eligible_subtypes: frozenset[str] = frozenset({"COM"})
    buffer: float = 0.0
    cap_gate: float = 0.0  # $M; previous-session cap floor for ranking (0 = off)
    size_buffers: tuple[tuple[int, float], ...] = ()  # (size, buffer) overrides of ``buffer``
    confirm: int = 1  # sessions in a row a non-member must rank <= N before it enters
    min_stay: int = 0  # sessions a new member stays whatever its rank
    require_close: bool = False  # a member must have a close on the session

    def buffer_for(self, n: int) -> float:
        return dict(self.size_buffers).get(n, self.buffer)

    @property
    def extended(self) -> bool:
        """Uses a knob of the daily membership state machine (``_daily_members``)."""
        return bool(self.cap_gate or self.confirm != 1 or self.min_stay or self.require_close)


def rule_meta(rule: UniverseRule) -> dict:
    """The rule as recorded in each universe file's meta JSON (``rule``) and checked by ``FeatureStore.universe``."""
    meta = {
        "metric": rule.metric,
        "lookback": rule.lookback,
        "rebalance": rule.rebalance,
        "eligible_subtypes": sorted(rule.eligible_subtypes),
        "buffer": rule.buffer,
    }
    # newer knobs only when set, so files built before they existed still match their rule
    for key, default in (("cap_gate", 0.0), ("confirm", 1), ("min_stay", 0), ("require_close", False)):
        if getattr(rule, key) != default:
            meta[key] = getattr(rule, key)
    if rule.size_buffers:
        meta["size_buffers"] = [[int(n), float(b)] for n, b in sorted(rule.size_buffers)]
    return meta


def _rebalance_idx(calendar: list[dt.date], rebalance: str) -> list[int]:
    out = []
    for i in range(1, len(calendar)):
        d, prev = calendar[i], calendar[i - 1]
        new_month = (d.year, d.month) != (prev.year, prev.month)
        if rebalance == "daily" or (new_month and (rebalance == "monthly" or d.month in (1, 4, 7, 10))):
            out.append(i)
    return out


def _daily_ranked(rows: pl.DataFrame, n_sessions: int, rebal: list[int], window: int, min_obs: int, keep: int,
                  cap_adv: bool = False, cap_gate: float = 0.0) -> pl.DataFrame:
    """Daily ranking (r, sec_id, rank, last_idx), top ``keep`` per rebalance, from a dense (session x security)
    matrix. Score at r = mean of the non-null values over sessions [r - window, r - 1]; with a ``c`` (cap) column,
    times the cap of session r - 1 (``cap_adv``: the product ranks as its square root)."""
    secs = rows["sec_id"].unique().sort().to_numpy()
    si = np.searchsorted(secs, rows["sec_id"].to_numpy())
    ix = rows["idx"].to_numpy()
    v = rows["v"].cast(pl.Float64).fill_nan(None).to_numpy()  # nulls (and NaN) become NaN
    last = np.full(len(secs), -1, dtype=np.int64)
    np.maximum.at(last, si, ix)
    ok = ~np.isnan(v)
    vz = np.zeros((n_sessions, len(secs)))
    vz[ix[ok], si[ok]] = v[ok]
    nz = np.zeros((n_sessions, len(secs)), dtype=np.int16)
    nz[ix[ok], si[ok]] = 1
    cz = None
    if "c" in rows.columns:  # cap_adv: the previous session's cap, NaN where null or not positive
        c = rows["c"].cast(pl.Float64).fill_nan(None).to_numpy()
        cz = np.full((n_sessions, len(secs)), np.nan)
        good = ~np.isnan(c) & (c > 0)
        cz[ix[good], si[good]] = c[good]
        del c, good
    del v, ok, si, ix
    rs, sids, ranks, lasts = [], [], [], []
    block = 128
    for lo in range(0, len(rebal), block):  # blocks bound the window-sum temporaries
        rb = rebal[lo : lo + block]
        span = rb[-1] - rb[0] + 1
        tot = np.zeros((span, len(secs)))
        cnt = np.zeros((span, len(secs)), dtype=np.int16)
        for k in range(1, window + 1):  # tot[r] = sum of sessions r-window .. r-1
            src_lo, src_hi = rb[0] - k, rb[-1] - k + 1  # sessions feeding rows rb[0] .. rb[-1]
            if src_hi <= 0:
                continue
            d0 = max(0, -src_lo)
            tot[d0:] += vz[max(src_lo, 0) : src_hi]
            cnt[d0:] += nz[max(src_lo, 0) : src_hi]
        for r in rb:
            c = cnt[r - rb[0]]
            cand = np.flatnonzero((c >= min_obs) & (last >= r))
            if not len(cand):
                continue
            if cap_gate > 0:  # the previous session's cap; NaN (null or not positive) fails the gate
                cand = cand[cz[r - 1, cand] >= cap_gate]
            score = tot[r - rb[0], cand] / c[cand]
            if cap_adv:
                score = score * cz[r - 1, cand]
                cand, score = cand[np.isfinite(score)], score[np.isfinite(score)]
            top = cand[np.argsort(-score, kind="stable")[:keep]]  # stable: ties keep the lower sec_id
            rs.append(np.full(len(top), r, dtype=np.int64))
            sids.append(secs[top])
            ranks.append(np.arange(1, len(top) + 1, dtype=np.int64))
            lasts.append(last[top])
    if not rs:
        return pl.DataFrame(schema={"r": pl.Int64, "sec_id": pl.Int64, "rank": pl.Int64, "last_idx": pl.Int64})
    return pl.DataFrame(
        {"r": np.concatenate(rs), "sec_id": np.concatenate(sids), "rank": np.concatenate(ranks), "last_idx": np.concatenate(lasts)}
    ).cast({"sec_id": pl.Int64})


def _stay_cap(n: int, buffer: float) -> int:
    return int(n * (1 + buffer) + 1e-9)  # floor, robust to float error (500 * 1.1 = 550.0000000000001)


def _stay_in_mask(ranked: pl.DataFrame, rebal: list[int], n: int, cap: int) -> np.ndarray:
    """Row mask over ``ranked`` (sorted by r, rank): rank <= n, or a member at the previous rebalance with rank <= cap."""
    r, sec, rank = ranked["r"].to_numpy(), ranked["sec_id"].to_numpy(), ranked["rank"].to_numpy()
    keep = rank <= n
    pos = {x: i for i, x in enumerate(rebal)}
    bounds = np.flatnonzero(np.diff(r)) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(r)]
    prev, prev_pos = np.empty(0, dtype=sec.dtype), -2
    for a, b in zip(starts, ends):
        if pos[int(r[a])] != prev_pos + 1:
            prev = np.empty(0, dtype=sec.dtype)  # a rebalance with nobody ranked broke the chain
        if len(prev):
            keep[a:b] |= np.isin(sec[a:b], prev) & (rank[a:b] <= cap)
        prev, prev_pos = sec[a:b][keep[a:b]], pos[int(r[a])]
    return keep


def _daily_members(ranked: pl.DataFrame, rebal: list[int], n: int, cap: int, confirm: int, min_stay: int) -> pl.DataFrame:
    """Daily membership (r, sec_id) from the daily ranking: a non-member enters after ranking <= n on ``confirm``
    rebalances in a row; a member stays while ranked <= ``cap`` or during its first ``min_stay`` sessions; nobody
    stays after its last panel row."""
    r, sec, rank, last = (ranked[c].to_numpy() for c in ("r", "sec_id", "rank", "last_idx"))
    secs = np.unique(sec)
    si = np.searchsorted(secs, sec)
    last_s = np.full(len(secs), -1, dtype=np.int64)
    np.maximum.at(last_s, si, last)
    first = np.r_[0, np.flatnonzero(np.diff(r)) + 1] if len(r) else np.empty(0, dtype=np.int64)
    span = {int(r[a]): (int(a), int(b)) for a, b in zip(first, np.r_[first[1:], len(r)])}
    big = np.iinfo(np.int64).max
    now = np.full(len(secs), big, dtype=np.int64)
    streak = np.zeros(len(secs), dtype=np.int64)
    age = np.zeros(len(secs), dtype=np.int64)
    prev = np.zeros(len(secs), dtype=bool)
    out_r, out_s = [], []
    for ri in rebal:
        now[:] = big
        if ri in span:
            a, b = span[ri]
            now[si[a:b]] = rank[a:b]
        q = now <= n
        streak = np.where(q, streak + 1, 0)
        stay = prev & ((now <= cap) | (age < min_stay))
        cur = ((q & (streak >= confirm)) | stay) & (last_s >= ri)
        age = np.where(cur, np.where(prev, age + 1, 1), 0)
        prev = cur
        if cur.any():
            out_s.append(secs[cur])
            out_r.append(np.full(int(cur.sum()), ri, dtype=np.int64))
    if not out_r:
        return pl.DataFrame(schema={"r": pl.Int64, "sec_id": pl.Int64})
    return pl.DataFrame({"r": np.concatenate(out_r), "sec_id": np.concatenate(out_s)}).cast({"sec_id": pl.Int64})


def build_universes(
    panel: pl.LazyFrame,
    calendar: list[dt.date],
    sizes: tuple[int, ...] = DEFAULT_SIZES,
    rule: UniverseRule = UniverseRule(),
) -> dict[int, pl.DataFrame]:
    """Long membership per size: date, sec_id, source, available_at (``SCHEMA``). ``panel``: date, sec_id, close,
    volume, cap, security_subtype."""
    cal = pl.DataFrame({"date": calendar, "idx": range(len(calendar))}, schema={"date": pl.Date, "idx": pl.Int64})
    empty = pl.DataFrame(schema=SCHEMA)
    rebal = _rebalance_idx(calendar, rule.rebalance)
    if not rebal:
        return {n: empty for n in sizes}

    if rule.metric not in METRICS:
        raise ValueError(f"unknown universe metric {rule.metric!r}; valid: {', '.join(METRICS)}")
    if rule.extended and rule.rebalance != "daily":
        raise ValueError("cap_gate, confirm, min_stay and require_close need rebalance 'daily'")
    adv = rule.metric in ("adv20_dollar", "cap_adv")
    window = rule.lookback if adv else 1
    min_obs = max(1, window // 2) if adv else 1
    value = pl.col("close") * pl.col("volume") if adv else pl.col("cap")
    with_cap = rule.metric == "cap_adv" or rule.cap_gate > 0

    rows = (
        panel.filter(pl.col("security_subtype").is_in(list(rule.eligible_subtypes)))
        .join(cal.lazy(), on="date")
        .select("sec_id", "idx", value.alias("v"), *([pl.col("cap").alias("c")] if with_cap else []))
    )
    cap_n = max(_stay_cap(n, rule.buffer_for(n)) for n in sizes)
    if rule.rebalance == "daily":
        ranked = _daily_ranked(rows.collect(), len(calendar), rebal, window, min_obs, cap_n,
                               cap_adv=rule.metric == "cap_adv", cap_gate=rule.cap_gate)
    else:
        last_idx = rows.group_by("sec_id").agg(pl.col("idx").max().alias("last_idx"))
        # one row per (rebalance, offset): the window sessions ending at the previous session
        wins = (
            pl.DataFrame({"r": rebal}, schema={"r": pl.Int64})
            .join(pl.DataFrame({"k": range(window)}, schema={"k": pl.Int64}), how="cross")
            .select("r", (pl.col("r") - 1 - pl.col("k")).alias("idx"))
        )
        scored = (
            wins.lazy()
            .join(rows.filter(pl.col("v").is_not_null()), on="idx")
            .group_by("r", "sec_id")
            .agg(pl.col("v").mean().alias("score"), pl.len().alias("n"))
            .filter(pl.col("n") >= min_obs)
        )
        if with_cap:  # times the cap of the session before the rebalance; a null or non-positive cap does not rank
            prev_cap = rows.filter(pl.col("c") > 0).select("sec_id", (pl.col("idx") + 1).alias("r"), "c")
            scored = scored.join(prev_cap, on=["r", "sec_id"]).with_columns(pl.col("score") * pl.col("c"))
        ranked = (
            scored
            .join(last_idx, on="sec_id")
            .filter(pl.col("last_idx") >= pl.col("r"))
            .sort(["r", "score", "sec_id"], descending=[False, True, False])
            .with_columns((pl.int_range(pl.len()).over("r") + 1).alias("rank"))
            .select("r", "sec_id", "rank", "last_idx")
            .collect()
        )
    nxt = pl.DataFrame(
        {"r": rebal, "nxt": rebal[1:] + [len(calendar)]}, schema={"r": pl.Int64, "nxt": pl.Int64}
    )
    out: dict[int, pl.DataFrame] = {}
    closed = None
    if rule.require_close:  # (session, sec_id) with a close
        closed = (panel.filter(pl.col("close").is_not_null()).join(cal.lazy(), on="date")
                  .select(pl.col("idx").alias("r"), "sec_id").unique().collect())
    for n in sizes:
        if rule.extended:
            top = _daily_members(ranked, rebal, n, _stay_cap(n, rule.buffer_for(n)), rule.confirm, rule.min_stay)
            if closed is not None:
                top = top.join(closed, on=["r", "sec_id"], how="semi")
        elif rule.buffer_for(n) > 0:
            keep = _stay_in_mask(ranked, rebal, n, _stay_cap(n, rule.buffer_for(n)))
            top = ranked.filter(pl.Series(keep)).join(nxt, on="r")
        else:
            top = ranked.filter(pl.col("rank") <= n).join(nxt, on="r")
        if top.is_empty():
            out[n] = empty
            continue
        if rule.rebalance == "daily":  # a membership period is the rebalance session itself: no per-day expansion
            out[n] = (
                top.select("sec_id", "r")
                .join(cal.select(pl.col("idx").alias("r"), "date", avail_at("date")), on="r")
                .select("date", "sec_id", pl.lit(SOURCE).alias("source"), "available_at")
                .sort("date", "sec_id")
            )
            continue
        out[n] = (
            top.select(
                "sec_id",
                "r",
                pl.int_ranges("r", pl.min_horizontal(pl.col("nxt"), pl.col("last_idx") + 1)).alias("idx"),
            )
            .explode("idx")
            .join(cal, on="idx")
            .join(cal.select(pl.col("idx").alias("r"), pl.col("date").alias("rebalance_date")), on="r")
            .select("date", "sec_id", pl.lit(SOURCE).alias("source"), avail_at("rebalance_date"))
            .sort("date", "sec_id")
        )
    return out


def _write_years(frames: dict[str, tuple[pl.DataFrame, dict]], client: LakeClient, years) -> list[Path]:
    """``frames``: directory under ``universe/`` -> (membership, meta). Write every year file and its meta JSON to the
    local mirror first, then upload each to the same key."""
    commit, built_at = _git_commit(), dt.datetime.now(dt.timezone.utc).isoformat()
    paths: list[Path] = []
    uploads: list[tuple[Path, str]] = []
    for name, (df, info) in frames.items():
        prefix = f"{UPLOAD_PREFIX}{name}/"
        out_dir = client.local_path(prefix.rstrip("/"))
        refuse_inside_git([out_dir], "the lake mirror")
        out_dir.mkdir(parents=True, exist_ok=True)
        for year in years:
            part = df.filter(pl.col("date").dt.year() == year)
            if part.is_empty():
                continue
            path = out_dir / f"year={year}.parquet"
            meta = out_dir / f"year={year}.meta.json"
            check_mirror_destinations(path, meta)
            clear_etag(path), clear_etag(meta)  # rewritten locally: the mirrored ETags no longer describe them
            part.write_parquet(path)
            stats = {"year": year, "rows": part.height, "sessions": part["date"].n_unique()}
            meta.write_text(json.dumps({**info, **stats, "git_commit": commit, "built_at": built_at}, indent=2))
            paths.append(path)
            uploads += [(path, prefix + path.name), (meta, prefix + meta.name)]
    for local, key in uploads:
        client.put_file(local, key)
    return paths


def write_universes(
    universes: dict[int, pl.DataFrame], client: LakeClient, rule: UniverseRule, inputs: dict, years=OUTPUT_YEARS
) -> list[Path]:
    """Write all outputs to the local mirror first, then upload every file to the same key."""
    frames = {f"top{n}": (df, {"size": n, "rule": rule_meta(rule), "inputs": inputs}) for n, df in universes.items()}
    return _write_years(frames, client, years)


def build_universe(
    client: LakeClient, rule: UniverseRule = UniverseRule(), sizes: tuple[int, ...] = DEFAULT_SIZES
) -> tuple[dict[int, pl.DataFrame], list[Path]]:
    panel_dir = Path(client.mirror(PANEL_PREFIX))
    panel = pl.scan_parquet(str(panel_dir / "year=*.parquet")).select(
        "date", "sec_id", "close", "volume", "cap", "security_subtype"
    )
    calendar = pl.read_parquet(client.local_path(CALENDAR_KEY))["date"].sort().to_list()
    universes = build_universes(panel, calendar, sizes, rule)
    paths = write_universes(universes, client, rule, {"panel": PANEL_PREFIX, "calendar": CALENDAR_KEY})
    return universes, paths


def build_sp500(
    intervals: pl.DataFrame, id_map: pl.DataFrame, calendar: list[dt.date], coverage_end: dt.date
) -> tuple[pl.DataFrame, int]:
    """Daily TOPSP500 membership (``SCHEMA``) and the number of member sessions dropped because their permno maps to
    no ``sec_id`` on the session. ``intervals``: permno, mbrstartdt, mbrenddt (inclusive; a null end is open)."""
    bad = intervals.filter(
        pl.col("permno").is_null() | pl.col("mbrstartdt").is_null() | (pl.col("mbrenddt") < pl.col("mbrstartdt"))
    )
    if bad.height:
        raise ValueError(f"{bad.height} S&P 500 intervals have a null permno or start, or end before they start")
    sessions = pl.Series("date", [d for d in calendar if d <= coverage_end], dtype=pl.Date).sort()
    cal = sessions.to_frame().with_row_index("idx").with_columns(pl.col("idx").cast(pl.Int64))
    ends = intervals.select(
        pl.min_horizontal(pl.col("mbrenddt").cast(pl.Date).fill_null(FAR_FUTURE), pl.lit(coverage_end)).alias("end")
    )["end"]
    spans = intervals.select(
        pl.col("permno").cast(pl.Int64),
        # session positions [lo, hi): the first session on or after the start, through the last on or before the end
        lo=sessions.search_sorted(intervals["mbrstartdt"].cast(pl.Date), side="left").cast(pl.Int64),
        hi=sessions.search_sorted(ends, side="right").cast(pl.Int64),
    ).filter(pl.col("hi") > pl.col("lo"))
    rows = (
        spans.select("permno", pl.int_ranges("lo", "hi").alias("idx"))
        .explode("idx")
        .join(cal, on="idx")
        .select("permno", "date")
    )
    mapped = _permno_sec(rows, id_map)
    unmapped = mapped["sec_id"].null_count()
    out = (
        mapped.drop_nulls("sec_id")
        .select("date", pl.col("sec_id").cast(pl.Int64))
        .unique()
        .sort("date", "sec_id")
        .select("date", "sec_id", pl.lit(SP500_SOURCE).alias("source"), avail_at("date"))
    )
    return out, unmapped


def build_sp500_universe(client: LakeClient, years=OUTPUT_YEARS) -> tuple[pl.DataFrame, list[Path]]:
    """Build ``universe/topsp500/`` from the published CRSP S&P 500 membership archive (its status JSON names the
    table and the last covered date). The recorded ``coverage_end`` is the last session the files really hold
    members for: the archive's last covered date clamped to the calendar's last session."""
    status = client.read_json(SP500_STATUS_KEY)
    if (not status or status.get("outcome") != "published" or not status.get("primary_key")
            or not status.get("latest_covered_date")):
        raise ValueError(f"{SP500_STATUS_KEY} does not describe a published S&P 500 membership archive")
    if status.get("latest_is_lower_bound"):
        raise ValueError(f"{SP500_STATUS_KEY}: the last covered date is only a lower bound")
    key, coverage_end = status["primary_key"], dt.date.fromisoformat(status["latest_covered_date"])
    intervals = pl.read_parquet(client.mirror(key), columns=["permno", "mbrstartdt", "mbrenddt"])
    id_map = pl.read_parquet(client.mirror(ID_MAP_KEY))
    calendar = pl.read_parquet(client.mirror(CALENDAR_KEY))["date"].sort().to_list()
    members, unmapped = build_sp500(intervals, id_map, calendar, coverage_end)
    # build_sp500 emits nothing past the calendar, so record that end: extending the calendar later without
    # rebuilding must not let FeatureStore accept a window the files hold no members for
    covered = min(coverage_end, calendar[-1]) if calendar else coverage_end
    log.info("TOPSP500 through %s: %d member sessions, %d unmapped", covered, members.height, unmapped)
    info = {
        "universe": "TOPSP500",
        "source": SP500_SOURCE,
        "coverage_end": covered.isoformat(),
        "unmapped_member_sessions": unmapped,
        "inputs": {"intervals": key, "status": SP500_STATUS_KEY, "id_map": ID_MAP_KEY, "calendar": CALENDAR_KEY},
    }
    return members, _write_years({SP500_DIR: (members, info)}, client, years)
