"""One scheduled search date: run or resume its search, write its private report, check the report against the run's
checkpoint and publish it with the date's run status under the private dated prefix ``alphalab/reports/date=<run
date>/`` (``alab search nightly``); and the Reporter's input for a date (``alab search brief``).

**Dates.** The run date is the scheduled date in Central time (``TIMEZONE``), the night a job belongs to: the
scheduler passes it (``--date``; default today in Central time, never a later day), so a retry after midnight keeps
its night. The snapshot's date is the last session of the data the run reads (its holdout's, else its selection
window's), recorded when the run opens its snapshot. The two stay apart: the dated prefix, the brief and its id carry
the run date; the status's ``snapshot`` carries the snapshot's id and date.

**One checkpoint and one brief per date.** A date's run is ``nightly-<run date>`` (``--run-id`` names another, e.g. a
finished run replayed for a date); the first status binds the date to it, and another run for that date is refused.
Every attempt (a retry, a resume after a stop) reopens that checkpoint with ``alab search run --resume`` (the
configuration and plan it recorded, whatever the new-run options say) and rewrites the date's one ``status.json``
under the same ``brief_id`` with the next ``revision``, so the Reporter updates one brief. A date already complete is
left as it is. One attempt per run at a time: a lock beside the run's records.

**The steps** (``STAGES``): ``setup`` and ``search`` (``alab search run``), ``holdout`` and ``report`` (``alab search
report``: measure the frozen shortlist on the holdout and write ``report.md`` and ``report.json`` beside the run's
records), ``check`` (``check_report``: the report against the checkpoint, and its Markdown against its JSON) and
``publish``. Before each, the status says the run is there. A step that ends otherwise leaves the status ``stopped``
(no provider could answer, or an interruption: the run resumes from its checkpoint on the next attempt) or ``failed``
(refused, an error, a report that does not match its checkpoint: the private status says why), with the stage, the
next action, the progress the records hold and the last complete date. A job killed outright leaves ``running``; the
brief says when it was last updated and calls it stale after ``STALE_HOURS``.

**Publication.** ``running`` at ``publish``; then ``report.json`` and ``report.md``, each read back and compared; then
``complete`` with the size and sha256 of both. So a complete status always names a whole report, wherever an attempt
dies. ``read_date`` trusts a complete status only when both report files match it, the Markdown renders from the
JSON and the status's summary is the report's. A date's objects are written only by its own attempts and never
deleted, so the last complete date stays the fallback (``last_complete``). ``status.md`` is written before
``status.json``, the record readers trust.

**The Reporter's input** (``brief``): the date's state (``complete``, ``stopped``, ``failed``, ``running`` or
``missing`` when nothing was published for it), the outcome (``picks`` or ``zero_picks``), the holdout coverage
(``full`` or ``partial``), counts, each pick's idea, reason, in-sample Sharpe and held-out Sharpe, turnover and
sessions (None: unavailable), the stage, reason and next action in fixed words, the last complete date, suggested
brief lines, and signed links that expire (``LakeClient.presign``): to the private report, or to the private run
status when the date is not complete, and to the last complete report. It holds no expression, setting, field id,
PnL series, error text or source diagnostic; those stay in the private report and status.

PRIVATE: the report and the status hold expressions, settings, field ids and PnL-derived numbers; they go only to the
private bucket and the run's records folder, never into git or a public channel. A signed link opens one private
object until it expires: it goes only to the intended reader. The user runs any BRAIN simulation and decides any
submission; nothing here calls BRAIN.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import re
import sys
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alphalab.search import report as report_module
from alphalab.search.run_state import RunState, RunStateError, refuse_inside_git

TIMEZONE = ZoneInfo("America/Chicago")  # the schedule's clock: run dates are Central dates
PREFIX = "alphalab/reports"  # the private dated reports: <PREFIX>/date=<run date>/
FORMAT = 1  # the status and brief records' format
STATUS_MD, STATUS_JSON = "status.md", "status.json"
REPORT_MD, REPORT_JSON = report_module.MARKDOWN, report_module.JSON
RUN_PREFIX = "nightly-"  # a date's run id: nightly-<run date>
LOCK = "nightly.lock"  # beside the run's records: one attempt per run at a time
LINK_HOURS, MAX_LINK_HOURS = 24, 7 * 24  # how long a brief's links open their objects
STALE_HOURS = 3  # a running status not updated for this long: the job may have died
TEXT = "text/plain; charset=utf-8"  # how a link serves Markdown: as text, in any browser
EXIT_FAILED, EXIT_STOPPED, EXIT_INTERRUPTED = 1, 3, 130  # as alab search run
INTERRUPTED = "The run was interrupted (stopped by the system or by hand)"
STAGES = {
    "setup": "setting up the run",
    "search": "candidate generation and screening",
    "holdout": "holdout measurement",
    "report": "writing the report",
    "check": "checking the report against its checkpoint",
    "publish": "publishing the report",
}
_DATE_DIR = re.compile(r"date=(\d{4}-\d{2}-\d{2})")


class ReportMismatch(ValueError):
    """A report that does not say what its run's checkpoint holds."""


def _out(text: str = "") -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(text, flush=True)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat(timespec="seconds")


def _finite(x: Any) -> Any:
    return None if isinstance(x, float) and not math.isfinite(x) else x


# -- names --------------------------------------------------------------------------------------------------------------


def central_date(now: datetime | None = None) -> date:
    """The date in Central time at ``now`` (default: now)."""
    return (now or _now()).astimezone(TIMEZONE).date()


def run_id_for(run_date: date) -> str:
    return f"{RUN_PREFIX}{run_date.isoformat()}"


def brief_id_for(run_date: date) -> str:
    """The one brief of a run date: every status and brief of the date carries it."""
    return f"alphalab-{run_date.isoformat()}"


def check_prefix(prefix: str) -> str:
    """``prefix`` without a trailing slash; ``ValueError`` unless it lies under ``alphalab/`` (the only place
    Alpha Lab writes) as plain folder names."""
    p = str(prefix).rstrip("/")
    parts = p.split("/")
    if parts[0] != "alphalab" or len(parts) < 2 or any(not x or x in (".", "..") for x in parts):
        raise ValueError(f"the reports prefix must be a folder under alphalab/, got {prefix!r}")
    return p


def date_prefix(run_date: date, prefix: str = PREFIX) -> str:
    return f"{check_prefix(prefix)}/date={run_date.isoformat()}/"


def _digest(data: bytes) -> dict:
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


# -- what a brief says of a report ---------------------------------------------------------------------------------------


def _coverage(h: Mapping[str, Any] | None) -> str:
    """A pick's held-out coverage in one word: full, short, unavailable (no held-out run) or not measured."""
    if h is None:
        return "not measured"
    if h["sharpe"] is None:
        return "unavailable"
    return "short" if h["short"] else "full"


def summarize(rep: Mapping[str, Any]) -> dict:
    """What a brief says of a report record (``report.build``): the outcome, the holdout coverage, the counts, the
    windows, the first failures and each pick's idea, reason and numbers. No expression, setting, field id or PnL."""
    c = rep["counts"]
    picks = []
    for s in rep["survivors"]:
        h, d = s["held_out"], s["detail"]
        picks.append({
            "rank": s["rank"], "hypothesis_id": s["hypothesis_id"], "idea": d["statement"], "source": d["source"],
            "reason": s["reason"], "in_sample_sharpe": s["in_sample"]["sharpe"],
            "held_out": {"coverage": _coverage(h),
                         **{k: None if h is None else h[k]
                            for k in ("sharpe", "turnover", "sessions", "active_sessions", "start", "end")}}})
    words = {p["held_out"]["coverage"] for p in picks}
    hold = rep["holdout"]
    return {
        "outcome": "picks" if picks else "zero_picks",
        "holdout_coverage": None if not picks else "full" if words == {"full"} else "partial",
        "counts": {k: c[k] for k in ("hypotheses", "variants_declared", "variants_screened", "variants_failed",
                                     "variants_eligible", "trials_charged", "budget", "survivors", "measured",
                                     "short_coverage", "not_measured")},
        "selection_window": list(rep["selection_window"]),
        "holdout": None if hold is None else {k: hold[k] for k in ("first_session", "last_session", "sessions")},
        "first_failures": dict(rep["first_failures"]), "picks": picks,
    }


# -- the report against its checkpoint -----------------------------------------------------------------------------------


def check_report(rep: Mapping[str, Any], state: RunState, markdown: str | None = None) -> None:
    """``ReportMismatch`` naming each way the report record ``rep`` differs from the checkpoint of its run ``state``,
    read from the records themselves (not from ``report.build``): the run, snapshot, budget and counts; the frozen
    ranking; each pick's hypothesis, attempt, variant, expression, settings, settings block, in-sample Sharpe and
    turnover, its recorded held-out dates, sessions, coverage, Sharpe and turnover, its pool entry and copy block; the
    run's holdout; and, given ``markdown``, that it is ``rep`` rendered. ``RunStateError`` when the run is not
    finished or has no frozen shortlist. Reads only."""
    from collections import Counter

    from alphalab.search.holdout import shortlist

    cfg = state.config
    if state.status != "finished":
        raise RunStateError(f"run {cfg.run_id} is {state.status}; only a finished run has a report to check")
    frozen, trials, done = shortlist(state), state.trials(), state.holdout()
    bad: list[str] = []

    def same(what: str, got: Any, want: Any) -> None:
        if got != want:
            bad.append(f"{what}: the report has {got!r}, the checkpoint {want!r}")

    same("run", rep.get("run_id"), cfg.run_id)
    same("snapshot", (rep.get("snapshot_id"), rep.get("snapshot_key")), (cfg.snapshot.snapshot_id, cfg.snapshot.key()))
    status = Counter(t.status for t in trials)
    measured = [k for k in frozen.keys if k in done]
    counts = rep.get("counts") or {}
    for k, v in {"hypotheses": len(cfg.hypotheses), "budget": cfg.budget, "trials_charged": len(trials),
                 "variants_screened": status.get("done", 0), "variants_failed": status.get("failed", 0),
                 "survivors": len(frozen.entries), "measured": len(measured),
                 "short_coverage": sum(done[k]["held_out"]["coverage"] != "" for k in measured),
                 "not_measured": len(frozen.entries) - len(measured)}.items():
        same(f"count {k}", counts.get(k), v)
    survivors = list(rep.get("survivors") or ())
    same("ranking", [(s.get("rank"), s.get("trial_key")) for s in survivors],
         [(e.rank, e.trial_key) for e in frozen.entries])
    same("empty", rep.get("empty"), not frozen.entries)
    for s, e in zip(survivors, frozen.entries):
        c, m, d, tag = e.candidate, e.screen.metrics, s.get("detail") or {}, f"pick {e.rank}"
        same(f"{tag} hypothesis, attempt and variant", (s.get("hypothesis_id"), s.get("attempt"), s.get("variant")),
             (c.hypothesis_id, c.attempt, c.variant))
        same(f"{tag} expression", d.get("expression"), c.expression)
        same(f"{tag} settings", d.get("settings"), c.settings.to_brain())
        same(f"{tag} settings block", d.get("settings_ui"), c.settings.ui_block())
        ins = s.get("in_sample") or {}
        same(f"{tag} in-sample Sharpe and turnover", (ins.get("sharpe"), ins.get("turnover")),
             (_finite(m.sharpe), _finite(m.turnover)))
        rec, h = done.get(e.trial_key), s.get("held_out")
        if rec is None:
            same(f"{tag} held-out outcome", h, None)
            continue
        r, rm = rec["held_out"], rec["held_out"]["metrics"] or {}
        want = {**{k: r[k] for k in ("first_session", "last_session", "start", "end", "sessions", "active_sessions",
                                     "coverage")},
                "short": r["coverage"] != "", "sharpe": _finite(rm.get("sharpe")),
                "turnover": _finite(rm.get("turnover"))}
        same(f"{tag} held-out outcome", None if h is None else {k: h.get(k) for k in want}, want)
        same(f"{tag} pool entry", (s.get("pool") or {}).get("pool_id"), rec["pool_id"])
        block = d.get("pool_export")
        if block is not None and not (block.startswith(f"{rec['pool_id']}  ")
                                      and f"Expression:\n{c.expression}\nSettings:\n{c.settings.ui_block()}\n" in block):
            bad.append(f"{tag} copy block: it is not pool entry {rec['pool_id']} with the pick's expression and "
                       f"settings")
    recs = [done[k]["held_out"] for k in measured]
    hold = rep.get("holdout")
    same("holdout", None if hold is None else {k: hold.get(k) for k in ("first_session", "last_session", "sessions")},
         None if not recs else {"first_session": recs[0]["first_session"], "last_session": recs[0]["last_session"],
                                "sessions": max(x["sessions"] for x in recs)})
    if markdown is not None and markdown != report_module.render(rep):
        bad.append("the Markdown is not the report rendered from its JSON")
    if bad:
        raise ReportMismatch(f"the report of run {cfg.run_id} does not match its checkpoint: " + "; ".join(bad))


# -- what a date's prefix holds --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Published:
    """A date's prefix as read (``read_date``): its status (None: nothing published, or not readable: ``problem``
    says), whether that status is complete with report files that match it, why a complete status is not trusted,
    and the report record when it is."""

    run_date: date
    status: dict | None
    complete: bool
    problem: str = ""
    report: dict | None = None


def _verified(client: Any, base: str, status: Mapping[str, Any]) -> tuple[str, dict | None]:
    """Why the complete ``status`` under ``base`` is not trusted ("" when it is), and its report record."""
    files, data = status.get("report") or {}, {}
    for kind, name in (("json", REPORT_JSON), ("markdown", REPORT_MD)):
        want, got = files.get(kind) or {}, client.get_bytes(base + name)
        if got is None:
            return f"{name} is missing", None
        if want.get("key") != base + name or _digest(got) != {"sha256": want.get("sha256"),
                                                               "bytes": want.get("bytes")}:
            return f"{name} is not the file its status names", None
        data[kind] = got
    try:
        rep = json.loads(data["json"])
        if report_module.render(rep).encode("utf-8") != data["markdown"]:
            return f"{REPORT_MD} is not {REPORT_JSON} rendered", None
        if rep.get("run_id") != status.get("run_id"):
            return f"the report is of run {rep.get('run_id')}, the status of {status.get('run_id')}", None
        if summarize(rep) != status.get("summary"):
            return "the status's summary is not the report's", None
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return f"{REPORT_JSON} is not a readable report ({type(e).__name__})", None
    return "", rep


def read_date(client: Any, run_date: date, prefix: str = PREFIX) -> Published:
    """What the dated prefix of ``run_date`` holds (see the module docstring); reads only."""
    base = date_prefix(run_date, prefix)
    raw = client.get_bytes(base + STATUS_JSON)
    if raw is None:
        return Published(run_date, None, False)
    try:
        status = json.loads(raw)
        if not isinstance(status, dict) or status.get("run_date") != run_date.isoformat() or \
                status.get("brief_id") != brief_id_for(run_date):
            raise ValueError("not this date's status")
    except ValueError as e:
        return Published(run_date, None, False, f"{STATUS_JSON} is not this date's readable status ({e})")
    if status.get("state") != "complete":
        return Published(run_date, status, False)
    problem, rep = _verified(client, base, status)
    return Published(run_date, status, not problem, problem, rep)


def dates(client: Any, prefix: str = PREFIX) -> list[date]:
    """The run dates with a dated folder under ``prefix``, latest first."""
    out = set()
    for name in client.list_dirs(check_prefix(prefix) + "/"):
        if m := _DATE_DIR.fullmatch(name):
            with contextlib.suppress(ValueError):
                out.add(date.fromisoformat(m.group(1)))
    return sorted(out, reverse=True)


def last_complete(client: Any, before: date, prefix: str = PREFIX) -> Published | None:
    """The latest date before ``before`` whose report is complete (``read_date``), or None."""
    for d in dates(client, prefix):
        if d < before and (p := read_date(client, d, prefix)).complete:
            return p
    return None


# -- the run status -----------------------------------------------------------------------------------------------------


def _long_date(d: date | str | None) -> str:
    if d is None:
        return "an unknown date"
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def _central_time(iso: str | None) -> str:
    """An ISO-8601 time as Central wall-clock time: '2:14 a.m. Central'."""
    if not iso:
        return "an unknown time"
    t = datetime.fromisoformat(iso).astimezone(TIMEZONE)
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'a.m.' if t.hour < 12 else 'p.m.'} Central"


def _when(iso: str | None) -> str:
    if not iso:
        return "unknown"
    t = datetime.fromisoformat(iso)
    return f"{t.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC ({_central_time(iso)})"


def snapshot_facts(snapshot: Any) -> dict:
    """What a brief says of a ``SearchSnapshot``: its id, its date (the last session it covers: the holdout's, else
    the selection window's) and its windows' sessions."""
    sel, hold = snapshot.selection, snapshot.holdout
    return {"snapshot_id": snapshot.snapshot_id, "date": (hold or sel).last_session.isoformat(),
            "selection": {"first_session": sel.first_session.isoformat(), "last_session": sel.last_session.isoformat(),
                          "scored_sessions": sel.scored_sessions},
            "holdout": None if hold is None else {
                "first_session": hold.first_session.isoformat(), "last_session": hold.last_session.isoformat(),
                "scored_sessions": hold.scored_sessions, "ready": not snapshot.holdout_problems}}


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_status(s: Mapping[str, Any]) -> str:
    """The private run status page of a status record."""
    snap, prog, last = s.get("snapshot") or {}, s.get("progress"), s.get("last_complete")
    state = s["state"]
    head = (f"complete: {_outcome_text(s['summary'])}" if state == "complete" else
            f"{state} during {STAGES[s['stage']]}")
    out = [f"# Alpha Lab run status: {_long_date(s['run_date'])}", "",
           "PRIVATE: run details for the intended reader only. Keep it out of git and any public channel.", "",
           f"- **State:** {head} (revision {s['revision']}, attempt {s['attempt']}, updated {_when(s['updated_at'])}).",
           f"- **Run:** {s['run_id']}, brief {s['brief_id']}, run date {s['run_date']} (Central)."]
    if snap:
        through = f", data through {_long_date(snap['date'])}" if snap.get("date") else ""
        out.append(f"- **Snapshot:** {snap['snapshot_id']}{through}.")
    if prog:
        out.append(f"- **Progress:** {prog['trials_charged']} of {prog['budget']} trials charged across "
                   f"{prog['hypotheses']} hypotheses; the checkpoint keeps them.")
    if state != "complete":
        out.append(f"- **Why:** {s['reason']}.")
        if s.get("detail"):
            out.append(f"- **Detail (private):** {s['detail']}")
        if s.get("resume_at"):
            out.append(f"- **A provider is expected back:** {_when(s['resume_at'])}.")
        out.append(f"- **Next:** {s['next_action']}")
    else:
        r = s["report"]
        out.append(f"- **Report:** {r['markdown']['key']} ({r['markdown']['bytes']} bytes, sha256 "
                   f"{r['markdown']['sha256'][:12]}) and {REPORT_JSON} ({r['json']['bytes']} bytes, sha256 "
                   f"{r['json']['sha256'][:12]}).")
        for p in s["summary"]["picks"]:
            out.append(f"- **Pick {p['rank']}:** {p['idea']} ({p['hypothesis_id']}): {_held_text(p['held_out'])}.")
    out.append("- **Last complete report:** " + (f"{_long_date(last['run_date'])} ({last['key']})." if last else
                                                  "none yet."))
    out += ["", "## Attempts", "", "| # | Started | Last update | Result |", "|---:|---|---|---|"]
    for a in s["attempts"]:
        res = "complete" if a["state"] == "complete" else f"{a['state']} during {STAGES[a['stage']]}"
        out.append(f"| {a['attempt']} | {_cell(_when(a['started_at']))} | {_cell(_when(a['updated_at']))} | "
                   f"{_cell(res)} |")
    return "\n".join(out) + "\n"


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _outcome_text(summary: Mapping[str, Any]) -> str:
    c = summary["counts"]
    text = (f"{_plural(c['survivors'], 'pick')} from {_plural(c['variants_declared'], 'variant')} across "
            f"{_plural(c['hypotheses'], 'hypothesis', 'hypotheses')}")
    return text + (" · partial holdout coverage" if summary["holdout_coverage"] == "partial" else "")


def _held_text(h: Mapping[str, Any]) -> str:
    """A pick's held-out numbers in words; unavailable ones said so."""
    if h["coverage"] == "not measured":
        return "held-out Sharpe and turnover not measured yet"
    if h["coverage"] == "unavailable":
        return "held-out Sharpe and turnover unavailable (no held-out run)"
    span = f"{_long_date(h['start'])}–{_long_date(h['end'])}" if h["start"] else "no session with positions"
    days = (f"{h['sessions']:,} sessions, {span}" if h["active_sessions"] == h["sessions"] else
            f"positions on {h['active_sessions']:,} of {h['sessions']:,} sessions, {span}")
    turnover = "unavailable" if h["turnover"] is None else f"{h['turnover']:.0%} daily turnover"
    sharpe = "unavailable" if h["sharpe"] is None else f"{h['sharpe']:.2f}"
    short = " (short coverage: not reliable yet)" if h["coverage"] == "short" else ""
    return f"held-out Sharpe {sharpe} · {turnover} · {days}{short}"


# -- one attempt --------------------------------------------------------------------------------------------------------


class _Tee:
    """Standard output that also keeps the lines written to it."""

    def __init__(self, stream: Any):
        self.stream, self.text = stream, []

    def write(self, s: str) -> int:
        self.text.append(s)
        return self.stream.write(s)

    def flush(self) -> None:
        self.stream.flush()

    def reconfigure(self, **kw: Any) -> None:
        if hasattr(self.stream, "reconfigure"):
            self.stream.reconfigure(**kw)

    def lines(self) -> list[str]:
        return "".join(self.text).splitlines()


@contextlib.contextmanager
def _captured() -> Iterator[_Tee]:
    tee = _Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        yield tee


def _said(lines: Sequence[str], *starts: str) -> str:
    """The last of ``lines`` starting with one of ``starts``, on one line and redacted (private detail only)."""
    from alphalab.search.providers import redact

    hit = next((ln for ln in reversed(lines) if ln.strip().startswith(starts)), "")
    return redact(hit.strip(), limit=1000)


class Attempt:
    """One attempt for a run date: writes the date's status (``status.md``, then ``status.json``) at each step."""

    def __init__(self, client: Any, run_date: date, run_id: str, prefix: str, previous: Mapping[str, Any] | None,
                 fallback: Published | None, clock: Callable[[], datetime] = _now):
        self.client, self.run_date, self.run_id, self.clock = client, run_date, run_id, clock
        self.base = date_prefix(run_date, prefix)
        prev = dict(previous or {})
        self.started = _iso(clock())
        self.attempts = [dict(a) for a in prev.get("attempts") or ()]
        self.number = len(self.attempts) + 1
        self.revision = int(prev.get("revision") or 0)
        self.first_started = prev.get("started_at") or self.started
        self.snapshot: dict = dict(prev.get("snapshot") or {})
        self.last = None if fallback is None else {
            "run_date": fallback.run_date.isoformat(), "key": date_prefix(fallback.run_date, prefix) + REPORT_MD}
        self.stage = "setup"

    def opened(self, snapshot: Any) -> None:
        """Record the facts of the snapshot the run opened (``cmd_run``'s and ``cmd_report``'s ``opened``)."""
        self.snapshot = snapshot_facts(snapshot)

    def write(self, state: str, stage: str | None = None, *, reason: str = "", next_action: str = "", detail: str = "",
              resume_at: str | None = None, progress: Mapping[str, Any] | None = None,
              report: Mapping[str, Any] | None = None, summary: Mapping[str, Any] | None = None) -> dict:
        if stage is not None:
            self.stage = stage
        self.revision += 1
        now = _iso(self.clock())
        mine = {"attempt": self.number, "started_at": self.started, "updated_at": now, "state": state,
                "stage": None if state == "complete" else self.stage}
        status = {
            "format": FORMAT, "brief_id": brief_id_for(self.run_date), "run_date": self.run_date.isoformat(),
            "timezone": TIMEZONE.key, "run_id": self.run_id, "revision": self.revision, "attempt": self.number,
            "state": state, "stage": mine["stage"], "reason": reason, "next_action": next_action, "detail": detail,
            "resume_at": resume_at, "progress": None if progress is None else dict(progress),
            "snapshot": self.snapshot or None, "started_at": self.first_started, "updated_at": now,
            "attempts": [*self.attempts, mine], "last_complete": self.last,
            "report": None if report is None else dict(report), "summary": None if summary is None else dict(summary)}
        self.client.put_bytes(render_status(status).encode("utf-8"), self.base + STATUS_MD)
        self.client.put_bytes((json.dumps(status, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"),
                              self.base + STATUS_JSON)
        return status

    def publish(self, rep: Mapping[str, Any], md: bytes, js: bytes, progress: Mapping[str, Any]) -> dict:
        """``running`` at ``publish``, the two report files (each read back), then ``complete`` naming both."""
        self.write("running", "publish", progress=progress)
        files = {}
        for kind, name, data in (("json", REPORT_JSON, js), ("markdown", REPORT_MD, md)):
            self.client.put_bytes(data, self.base + name)
            if self.client.get_bytes(self.base + name) != data:
                raise OSError(f"{self.base}{name} reads back other bytes than were published")
            files[kind] = {"key": self.base + name, **_digest(data)}
        return self.write("complete", progress=progress, summary=summarize(rep),
                          report={**files, "written_at": rep.get("written_at")})


def _rerun(run_date: date) -> str:
    return f"alab search nightly --date {run_date.isoformat()}"


def _to_measure(run_id: str, runs_root: Path | None) -> bool:
    """Whether the finished run has shortlist entries without a held-out outcome (or no frozen shortlist yet)."""
    state = RunState.resume(run_id, runs_root)  # a finished run stays finished
    frozen = state.shortlist()
    if frozen is None:
        return True
    done = state.holdout()
    return any(c["candidate"]["trial_key"] not in done for c in frozen["candidates"])


def _stopped_words(day: date, code: int, call: Mapping[str, Any] | None, seen: int) -> dict:
    """The fixed words of a stopped search: the router's stop when its log entry is newer than ``seen`` (the log's
    last entry before this attempt's search step), else what stopped it."""
    resume, again = None, "Alpha Lab resumes this run from its checkpoint on the next attempt for this date"
    if code == EXIT_INTERRUPTED:
        reason = INTERRUPTED
    elif call is not None and call["seq"] > seen and call["provider"] == "router" and call["outcome"] == "stopped":
        names = sorted(call["detail"].get("providers") or {})
        who = ("Both configured model providers were" if len(names) == 2 else
               "The configured model provider was" if len(names) == 1 else "Every configured model provider was")
        reason = f"{who} unavailable ({', '.join(names)}) at {_central_time(call['created_at'])}"
        resume = call["detail"].get("reopens_at")
        if resume:
            again += f", once a provider is back (expected at {_central_time(resume)})"
    else:
        reason = "A model provider gave no answer, so the run stopped at that attempt"
    return {"reason": reason, "next_action": f"{again}, and updates this brief ({_rerun(day)}).",
            "resume_at": resume}


def _fix_and_rerun(day: date) -> str:
    return (f"An engineer fixes the cause named in the private run status, then reruns this date ({_rerun(day)}); "
            f"the run resumes from its checkpoint.")


def _peek(run_id: str, runs_root: Path | None) -> dict | None:
    """``RunState.peek`` of the run, or None when it has no records yet."""
    try:
        return RunState.peek(run_id, runs_root)
    except FileNotFoundError:
        return None


def nightly(args: argparse.Namespace, *, client: Any = None, search: Callable[..., int] | None = None,
            report: Callable[..., int] | None = None, clock: Callable[[], datetime] = _now) -> int:
    """``alab search nightly`` (see the module docstring). ``search`` and ``report``: the steps (default ``alab
    search run`` and ``alab search report``, each called with its arguments and ``opened``); ``client``: the bucket
    (default ``LakeClient.from_env()``); ``clock``: now. Exit status: 0 complete (now or before); 1 refused or failed;
    3 stopped (no provider answered); 130 interrupted. Every end after the date's first status is published."""
    from filelock import FileLock, Timeout

    from alphalab.search import cli as search_cli

    today = central_date(clock())
    day = args.date or today
    try:
        if day > today:
            raise ValueError(f"run date {day} is after today in Central time ({today})")
        prefix = check_prefix(args.prefix)
        run_id = args.run_id or run_id_for(day)
        run_dir = RunState.folder(run_id, args.runs_root)
        refuse_inside_git([run_dir, run_dir / LOCK], "the run record",
                          ". Use the lake mirror (alphalab/search/runs) or another private folder.")
        if client is None:
            from alphalab.lake.client import LakeClient

            client = LakeClient.from_env()
    except ValueError as e:
        _out(f"refused: {e}")
        return EXIT_FAILED
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(run_dir / LOCK), timeout=0):
            return _attempt(args, client, day, run_id, prefix, search or search_cli.cmd_run,
                            report or search_cli.cmd_report, clock)
    except Timeout:
        _out(f"refused: another attempt for {day} (run {run_id}) is running")
        return EXIT_FAILED


def _attempt(args: argparse.Namespace, client: Any, day: date, run_id: str, prefix: str, search: Callable[..., int],
             report: Callable[..., int], clock: Callable[[], datetime]) -> int:
    from alphalab.search import cli as search_cli
    from alphalab.search.providers import redact

    prev = read_date(client, day, prefix)
    if prev.problem and prev.status is None:  # never overwritten blindly
        _out(f"refused: the status of {day} under {prefix} is not readable ({prev.problem}); look at it first")
        return EXIT_FAILED
    if prev.status is not None and prev.status.get("run_id") != run_id:
        _out(f"refused: {day} is the date of run {prev.status.get('run_id')}, not {run_id}")
        return EXIT_FAILED
    if prev.complete:
        _out(f"{day}: complete since {prev.status['updated_at']} (run {run_id}, brief {prev.status['brief_id']}); "
             f"nothing to do")
        return 0
    att = Attempt(client, day, run_id, prefix, prev.status, last_complete(client, day, prefix), clock)
    runs_root, folder = args.runs_root, RunState.folder(run_id, args.runs_root)

    def progress() -> dict | None:
        p = _peek(run_id, runs_root)
        if p is None:
            return None
        cfg = p["config"]
        if not att.snapshot:
            att.snapshot = {"snapshot_id": cfg.snapshot.snapshot_id}
        return {"trials_charged": p["spent"], "budget": cfg.budget, "hypotheses": len(cfg.hypotheses)}

    def failed(why: str, detail: str, nxt: str | None = None) -> int:
        att.write("failed", reason=why, next_action=nxt or _fix_and_rerun(day), detail=detail, progress=progress())
        _out(f"{day}: failed during {STAGES[att.stage]}: {why}. Status published under {att.base}")
        return EXIT_FAILED

    with search_cli._sigterm_as_interrupt():
        try:
            before = _peek(run_id, runs_root)
            if before is None or before["status"] != "finished":  # a finished search is never run again
                att.write("running", "setup" if before is None else "search", progress=progress())
                ns = argparse.Namespace(**{**vars(args), "run_id": run_id, "resume": before is not None})
                with _captured() as out:
                    code = search(ns, opened=att.opened)
                if code != 0 and (folder / "run.db").is_file():
                    att.stage = "search"  # the run was set up before it ended
                if code in (EXIT_STOPPED, EXIT_INTERRUPTED):
                    seen = (before or {}).get("last_call") or {}
                    words = _stopped_words(day, code, (_peek(run_id, runs_root) or {}).get("last_call"),
                                           seen.get("seq", 0))
                    att.write("stopped", **words, detail=_said(out.lines(), "stopped:", "interrupted"),
                              progress=progress())
                    _out(f"{day}: stopped during {STAGES[att.stage]}. Status published under {att.base}")
                    return code
                if code != 0:
                    return failed("The search command refused to go on (the private run status says why)",
                                  _said(out.lines(), "refused:"))
            att.write("running", "holdout" if _to_measure(run_id, runs_root) else "report", progress=progress())
            ns = argparse.Namespace(run_id=run_id, runs_root=runs_root, pool_root=args.pool_root, out=None,
                                    no_measure=False)
            with _captured() as out:
                code = report(ns, opened=att.opened)
            if code == EXIT_INTERRUPTED:
                att.write("stopped", reason=INTERRUPTED, detail=_said(out.lines(), "interrupted"), progress=progress(),
                          next_action=f"Alpha Lab finishes the report on the next attempt for this date, measuring "
                                      f"nothing twice ({_rerun(day)}).")
                _out(f"{day}: stopped during {STAGES[att.stage]}. Status published under {att.base}")
                return code
            if code != 0:
                return failed("The report command refused to go on (the private run status says why)",
                              _said(out.lines(), "refused:"))
            att.write("running", "check", progress=progress())
            js, md = (folder / REPORT_JSON).read_bytes(), (folder / REPORT_MD).read_bytes()
            rep = json.loads(js)
            check_report(rep, RunState.resume(run_id, runs_root), md.decode("utf-8"))
            hold = rep.get("holdout") or {}
            if not att.snapshot.get("date") and hold.get("last_session"):  # no attempt opened it: the holdout's end
                att.snapshot = {**att.snapshot, "snapshot_id": rep["snapshot_id"], "date": hold["last_session"]}
            status = att.publish(rep, md, js, progress())
        except KeyboardInterrupt:
            with contextlib.suppress(Exception):
                att.write("stopped", reason=INTERRUPTED, progress=progress(),
                          next_action=f"Alpha Lab goes on from its checkpoint on the next attempt for this date "
                                      f"({_rerun(day)}).")
            _out(f"{day}: interrupted during {STAGES[att.stage]}")
            return EXIT_INTERRUPTED
        except Exception as e:  # noqa: BLE001 - every other end is published as a failure, then shown
            if isinstance(e, ReportMismatch):
                why, detail, nxt = ("The report does not match the run's checkpoint, so it was not published",
                                    str(e), None)
            else:
                traceback.print_exc()
                why = "An unexpected error stopped the run (the private run status says why)"
                detail = redact(f"{type(e).__name__}: {e}", limit=1000)
                nxt = (f"Rerun this date to publish the report ({_rerun(day)}); nothing is searched or measured "
                       f"again." if att.stage == "publish" else None)
            try:
                return failed(why, detail, nxt)
            except Exception as write_error:  # noqa: BLE001 - the bucket itself may be what failed
                _out(f"{day}: failed during {STAGES[att.stage]}, and its status could not be published "
                     f"({type(write_error).__name__}); the last status under {att.base} is older")
                return EXIT_FAILED
    _out(f"{day}: complete: {_outcome_text(status['summary'])}. Report and status published under {att.base} "
         f"(revision {status['revision']})")
    return 0


# -- the Reporter's input ------------------------------------------------------------------------------------------------


def _years(a: str, b: str) -> str:
    return a[:4] if a[:4] == b[:4] else f"{a[:4]}–{b[:4]}"


def _snapshot_line(snap: Mapping[str, Any] | None, summary: Mapping[str, Any] | None) -> str | None:
    if not snap:
        return None
    text = f"Retained U.S. stock snapshot {snap['snapshot_id']}"
    text += f" through {_long_date(snap['date'])}." if snap.get("date") else "."
    if summary:
        sel = summary["selection_window"]
        text += f" The search selected on {_years(*sel)}"
        hold = summary["holdout"]
        text += (f" and measured the frozen shortlist on {_years(hold['first_session'], hold['last_session'])}."
                 if hold and hold["first_session"] else ".")
    return text


def _pick_line(p: Mapping[str, Any]) -> str:
    return f"**{p['idea']}** · {p['reason'][0].upper()}{p['reason'][1:]}. **{_held_text(p['held_out'])[0].upper()}" \
           f"{_held_text(p['held_out'])[1:]}.**"


def _zero_line(summary: Mapping[str, Any], snap: Mapping[str, Any] | None) -> str:
    c, firsts = summary["counts"], summary["first_failures"]
    screened = (f"All {c['variants_declared']} variants were screened." if c["variants_screened"] ==
                c["variants_declared"] else f"{c['variants_screened']} of {c['variants_declared']} variants were "
                                            f"screened.")
    text = screened + (" First failures: " + ", ".join(f"{k} {n}" for k, n in firsts.items()) + "." if firsts else "")
    text += " Zero candidates went to holdout measurement."
    sel, hold = (snap or {}).get("selection"), (snap or {}).get("holdout")
    if sel:
        text += f" The snapshot had {sel['scored_sessions']:,} scored selection sessions"
        text += f" and {hold['scored_sessions']:,} available holdout sessions." if hold else " and no holdout."
    return text


def brief(client: Any, run_date: date, *, prefix: str = PREFIX, link_hours: int = LINK_HOURS,
          now: datetime | None = None) -> dict:
    """The Reporter's input for ``run_date`` (see the module docstring), with links that open for ``link_hours``
    (1 to ``MAX_LINK_HOURS``). Reads only; signs links locally."""
    if isinstance(link_hours, bool) or not isinstance(link_hours, int) or not 1 <= link_hours <= MAX_LINK_HOURS:
        raise ValueError(f"links open for 1 to {MAX_LINK_HOURS} hours, got {link_hours!r}")
    now = now or _now()
    expires = _iso(now + timedelta(hours=link_hours))
    pub, fallback = read_date(client, run_date, prefix), last_complete(client, run_date, prefix)
    base, s = date_prefix(run_date, prefix), pub.status

    def link(key: str, what: str) -> dict:
        return {"what": what, "url": client.presign(key, link_hours * 3600, TEXT), "expires_at": expires}

    out: dict[str, Any] = {
        "format": FORMAT, "brief_id": brief_id_for(run_date), "run_date": run_date.isoformat(),
        "run_date_text": _long_date(run_date), "timezone": TIMEZONE.key, "written_at": _iso(now),
        "revision": None if s is None else s["revision"], "run_id": None if s is None else s["run_id"],
        "state": "missing", "stage": None, "stage_text": None, "outcome": None, "holdout_coverage": None,
        "reason": None, "next_action": None, "resume_at": None, "updated_at": None, "stale": False,
        "progress": None, "snapshot": None, "counts": None, "picks": [], "first_failures": None,
        "link": None, "last_complete": None, "lines": []}
    if fallback is not None:
        out["last_complete"] = {"run_date": fallback.run_date.isoformat(),
                                "run_date_text": _long_date(fallback.run_date),
                                "link": link(date_prefix(fallback.run_date, prefix) + REPORT_MD,
                                             "the last complete private report")}
    lines = out["lines"]
    if s is None:
        out["reason"] = (f"Nothing was published for {_long_date(run_date)}" +
                         (" (its status is not readable)" if pub.problem else ""))
        out["next_action"] = (f"An engineer checks the nightly job and its schedule; a run for this date can still "
                              f"be started ({_rerun(run_date)}).")
        lines.append(f"**Alpha Lab · No run recorded for {_long_date(run_date)} · Picks pending**")
        lines.append(f"{out['reason']}. {out['next_action']}")
    else:
        snap = s.get("snapshot")
        out.update(updated_at=s["updated_at"], progress=s.get("progress"),
                   snapshot=None if not snap else {k: snap.get(k) for k in ("snapshot_id", "date")})
        if pub.complete:
            sm = summarize(pub.report)
            out.update(state="complete", outcome=sm["outcome"], holdout_coverage=sm["holdout_coverage"],
                       counts=sm["counts"], picks=sm["picks"], first_failures=sm["first_failures"],
                       link=link(base + REPORT_MD, "the private report"))
            lines.append(f"**Alpha Lab · Complete · {_outcome_text(sm)}**")
            if snap_line := _snapshot_line(snap, sm):
                lines.append(snap_line)
            if sm["picks"]:
                lines += [_pick_line(p) for p in sm["picks"]]
                lines.append(f"[Open the private report]({out['link']['url']}) for the run counts, the ranking, why "
                             f"each pick passed, and its copyable BRAIN expression and settings.")
            else:
                lines.append(_zero_line(sm, snap))
                lines.append(f"[Open the private report]({out['link']['url']})")
        else:
            if s["state"] == "complete":  # its report files do not match it
                state, stage = "failed", "publish"
                reason = f"The published report does not match its status ({pub.problem})"
                nxt = f"Rerun this date to publish it again ({_rerun(run_date)}); nothing is searched again."
            else:
                state, stage, reason, nxt = s["state"], s["stage"], s["reason"], s["next_action"]
            stale = state == "running" and now - datetime.fromisoformat(s["updated_at"]) > timedelta(
                hours=STALE_HOURS)
            out.update(state=state, stage=stage, stage_text=STAGES[stage], reason=reason or None,
                       next_action=nxt or None, resume_at=s.get("resume_at"), stale=stale,
                       link=link(base + STATUS_MD, "the private run status"))
            if state == "running" and not stale:
                lines.append(f"**Alpha Lab · Running · {STAGES[stage][0].upper()}{STAGES[stage][1:]} · Picks pending**")
                lines.append(f"Last update at {_central_time(s['updated_at'])}.")
            elif state == "running":
                out["reason"] = (f"No update since {_central_time(s['updated_at'])}, during {STAGES[stage]}: the job "
                                 f"may have ended without saving its status")
                out["next_action"] = (f"An engineer checks the job on the server; a rerun of this date resumes from "
                                      f"its checkpoint ({_rerun(run_date)}).")
                lines.append(f"**Alpha Lab · No update since {_central_time(s['updated_at'])} · Picks pending**")
                lines.append(f"{out['reason']}. {out['next_action']}")
            else:
                lines.append(f"**Alpha Lab · {state.capitalize()} during {STAGES[stage]} · Picks pending**")
                prog = s.get("progress")
                saved = (f" The run saved its checkpoint after charging {prog['trials_charged']} of {prog['budget']} "
                         f"trials." if prog and stage == "search" else "")
                lines.append(f"{reason}.{saved} {nxt}")
            tail = (f" and [the last complete report, dated {out['last_complete']['run_date_text']}]"
                    f"({out['last_complete']['link']['url']})" if out["last_complete"] else
                    "; there is no complete report yet")
            lines.append(f"[Open the private run status]({out['link']['url']}) for progress{tail}.")
    if s is None and out["last_complete"]:
        lines.append(f"[Open the last complete report, dated {out['last_complete']['run_date_text']}]"
                     f"({out['last_complete']['link']['url']}).")
    return out


# -- the commands ----------------------------------------------------------------------------------------------------------


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a date YYYY-MM-DD, got {text!r}") from None


def configure_nightly(p: argparse.ArgumentParser) -> None:
    from alphalab.search import cli as search_cli

    p.add_argument("--date", type=_date,
                   help="The scheduled run date in Central time, YYYY-MM-DD (default today in Central time)")
    p.add_argument("--run-id", help="The date's run (default nightly-<date>); a date keeps the run it started with")
    p.add_argument("--prefix", default=PREFIX,
                   help=f"Private bucket folder of the dated reports (default {PREFIX}); a preview can use another "
                        f"folder under alphalab/")
    search_cli.add_run_options(p)


def configure_brief(p: argparse.ArgumentParser) -> None:
    p.add_argument("--date", type=_date, help="The run date, YYYY-MM-DD (default today in Central time)")
    p.add_argument("--prefix", default=PREFIX, help=f"Private bucket folder of the dated reports (default {PREFIX})")
    p.add_argument("--link-hours", type=int, default=LINK_HOURS,
                   help=f"How long the signed links open their objects, 1-{MAX_LINK_HOURS} (default {LINK_HOURS})")
    p.add_argument("--out", type=Path, help="Write the JSON to this PRIVATE file instead of the terminal")


def cmd_nightly(args: argparse.Namespace) -> int:
    return nightly(args)


def cmd_brief(args: argparse.Namespace, *, client: Any = None) -> int:
    day = args.date or central_date()
    try:
        prefix = check_prefix(args.prefix)
        if args.out is not None:
            refuse_inside_git([args.out], "the brief", ". It holds signed links to private objects.")
        if client is None:
            from alphalab.lake.client import LakeClient

            client = LakeClient.from_env()
        rec = brief(client, day, prefix=prefix, link_hours=args.link_hours)
    except ValueError as e:
        _out(f"refused: {e}")
        return EXIT_FAILED
    text = json.dumps(rec, indent=2, ensure_ascii=False) + "\n"
    if args.out is None:
        _out(text.rstrip("\n"))
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        _out(f"brief {rec['brief_id']} ({rec['state']}) written (PRIVATE: signed links) to {args.out}")
    return 0
