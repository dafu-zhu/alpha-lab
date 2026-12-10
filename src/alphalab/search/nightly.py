"""One scheduled search date: run or resume its search, write its private report, check the report against the run's
checkpoint and publish it with the date's run status under the private dated prefix ``alphalab/reports/date=<run
date>/`` (``alab search nightly``); and the Reporter's input for a date (``alab search brief``).

**Dates.** The run date is the scheduled date in Central time (``TIMEZONE``), the night a job belongs to: the
scheduler passes it (``--date``; default today in Central time, never a later day), so a retry after midnight keeps
its night. The snapshot's date is the last session of the data the run reads (its holdout's, else its selection
window's), recorded when the run opens its snapshot (a finished run replayed for a date opens it once more, as its
records pinned it). The two stay apart: the dated prefix, the brief and its id carry the run date; the status's
``snapshot`` carries the snapshot's id and date.

**One checkpoint and one brief per date.** A date's run is ``nightly-<run date>`` (``--run-id`` names another, e.g. a
finished run replayed for a date); the first status binds the date to it, and another run for that date is refused.
Every attempt (a retry, a resume after a stop) reopens that checkpoint with ``alab search run --resume`` (the
configuration and plan it recorded, whatever the new-run options say) and rewrites the date's one ``status.json``
under the same ``brief_id`` with the next ``revision``, so the Reporter updates one brief. A date already complete is
left as it is.

**One writer per date.** An attempt holds two locks: one for its destination (bucket, prefix and date) in a folder of
the machine (``LOCKS``, default ``~/.local/state/alphalab/nightly-locks``), so attempts with other run ids or runs
roots wait their turn, and one beside the run's records. The bucket has no compare-and-swap, so across machines each
status write first checks that ``status.json`` is still the one the attempt last read or wrote; when another attempt
wrote it meanwhile, this one stops (``Superseded``) without writing. An attempt's report files and pages are named by
the attempt and their content, so no other attempt ever writes them: even overlapping writers on two machines, with
identical bytes or an upload that lands cut short, cannot make a complete status name other bytes, and an attempt
says complete only when its own complete status reads back as written.

**The steps** (``STAGES``): ``setup`` and ``search`` (``alab search run``), ``holdout`` and ``report`` (``alab search
report``: measure the frozen shortlist on the holdout and write ``report.md`` and ``report.json`` beside the run's
records), ``check`` (``check_report``: the report against the checkpoint, and its Markdown against its JSON) and
``publish``. Before each, the status says the run is there. A step that ends otherwise leaves the status ``stopped``
(no provider could answer, or an interruption: the run resumes from its checkpoint on the next attempt) or ``failed``
(refused, an error, a report that does not match its checkpoint: the private status says why), with the stage, the
next action, the progress the records hold and the last complete date. A job killed outright leaves ``running``; the
brief says when it was last updated and calls it stale after ``STALE_HOURS``. The steps' own output (it names
expressions and settings) and any traceback go, redacted, only to the private log beside the run's records
(``LOG``); the job's log gets this command's own lines.

**Publication.** ``running`` at ``publish``; then the report, ``report-<attempt>-<id>.json`` and ``.md``
(``<attempt>``: the attempt's whole id, ``<id>``: of the JSON's sha256), each read back and compared; then
``complete`` with the key, size and sha256 of both. So a complete status always names a whole report, wherever an
attempt dies. Each status revision also gets its own page, ``status-r<revision>-<attempt>-<id>.md``, written before
``status.json`` names it. ``read_date`` trusts a status only when it is a well-formed record of the date, its page only
when it is that revision's and attempt's and shows that very record (so a link to it shows the revision the brief read
and no other), and a complete status only when both report files are its attempt's and match it, the Markdown renders
from the JSON and the status's summary is the report's. A date's
objects are written only by its own attempts and never deleted, so the last complete date stays the fallback
(``last_complete``), whatever a later date holds.

**The Reporter's input** (``brief``): the date's state (``complete``, ``stopped``, ``failed``, ``running`` or
``missing`` when nothing readable was published for it), the outcome (``picks`` or ``zero_picks``), the holdout
coverage (``full`` or ``partial``), counts, each pick's idea, source, reason, in-sample Sharpe and held-out Sharpe,
turnover and sessions (None: unavailable), the stage, reason and next action in fixed words, the last complete date,
suggested brief lines, and signed links that expire (``LakeClient.presign``): to the private report, or to the page of
the run status revision it read when the date is not complete, and to the last complete report. An idea, source or
hypothesis id is carried only when it reads as plain words (``public_text``): no code, settings, link, secret or text
of the pick's private detail; else it is None and the line says the idea is in the private report. It holds no
expression, setting, PnL series, error text or source diagnostic; those stay in the private report and status.

PRIVATE: the report, the status and the log hold expressions, settings, field ids and PnL-derived numbers; they go
only to the private bucket and the run's records folder, never into git or a public channel. A signed link opens one
private object until it expires: it goes only to the intended reader. The user runs any BRAIN simulation and decides
any submission; nothing here calls BRAIN.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import traceback
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from alphalab.search import report as report_module
from alphalab.search.run_state import RunState, RunStateError
from alphalab.utils.private import refuse_inside_git

TIMEZONE = ZoneInfo("America/Chicago")  # the schedule's clock: run dates are Central dates
PREFIX = "alphalab/reports"  # the private dated reports: <PREFIX>/date=<run date>/
FORMAT = 1  # the status and brief records' format
STATUS_JSON = "status.json"  # the date's status: the record readers trust (its pages: status-r<n>-<attempt>-<id>.md)
REPORT_MD, REPORT_JSON = report_module.MARKDOWN, report_module.JSON  # beside the run's records
RUN_PREFIX = "nightly-"  # a date's run id: nightly-<run date>
LOCK = "nightly.lock"  # beside the run's records: one attempt per run at a time
LOG = "nightly.log"  # beside the run's records: the steps' output and tracebacks, redacted (PRIVATE)
LOCKS: Path | None = None  # the machine's date locks (None: $XDG_STATE_HOME or ~/.local/state, alphalab/nightly-locks)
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
STATES = ("running", "stopped", "failed", "complete")
PUBLIC_CHARS = 300  # the longest idea or source a brief carries
_DATE_DIR = re.compile(r"date=(\d{4}-\d{2}-\d{2})")
_HEX = re.compile(r"[0-9a-f]{64}")
_ATTEMPT = re.compile(r"[0-9a-f]{32}")  # an attempt id (uuid4 hex)
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")  # a run, snapshot or hypothesis id: the CLI's rule (run_state)
# plain words: letters and digits, spaces, these marks, and a hyphen inside a word (mean-reversion, 2014-2023)
_MARKS = frozenset(" .,:'\"()!?%&–—‘’“”")
_HYPHEN = re.compile(r"(?<=[^\W_])-(?=[^\W_])")
# what plain words never hold even so: a call, a bare host name with labels of any length (x.io, example.invalid; a
# top-level label has 2 letters or more, so e.g. and U.S. stay words) or address (10.0.0.1), an operator made of marks
# (&&, a ? b : c), a settings line (Decay: 4)
_NOT_WORDS = re.compile(r"[^\W\d_][\w.]*\(|[^\W_]\.[^\W\d_]{2,}|\d+(?:\.\d+){3}|&&|\?[^?]*:|"
                        r"\b(?:region|universe|delay|decay|neutrali[sz]ation|truncation|pasteuri[sz]ation|"
                        r"nan\s*handling|unit\s*handling|language|instrument\s*type|test\s*period|visuali[sz]ation|"
                        r"max\s*trade)\s*:", re.I)


class ReportMismatch(ValueError):
    """A report that does not say what its run's checkpoint holds."""


class Superseded(RuntimeError):
    """Another attempt wrote the date's status since this attempt last read or wrote it: that one owns the date."""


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


def _redact(text: str, limit: int = 1000) -> str:
    """``text`` on one line without anything that looks like a key, token or password (``providers.redact``)."""
    from alphalab.search.providers import redact

    return redact(text, limit=limit)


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


def report_keys(base: str, attempt_id: str, js: bytes) -> tuple[str, str]:
    """The keys of an attempt's report under the dated prefix ``base``: ``report-<attempt>-<id>.json`` and ``.md``,
    ``<attempt>`` the attempt's whole id (two attempts may share any part of theirs) and ``<id>`` of the JSON's
    sha256. Only that attempt writes them, and
    only with those bytes, so no other attempt's upload (identical bytes or not, landing whole or not) can change
    them."""
    name = f"{base}report-{attempt_id}-{hashlib.sha256(js).hexdigest()[:16]}"
    return f"{name}.json", f"{name}.md"


def page_key(base: str, revision: int, attempt_id: str, page: bytes) -> str:
    """The key of a status revision's page under ``base``: ``status-r<revision>-<attempt>-<id>.md`` (as
    ``report_keys``)."""
    return f"{base}status-r{revision}-{attempt_id}-{hashlib.sha256(page).hexdigest()[:16]}.md"


def locks_dir() -> Path:
    """Where the machine's date locks live: ``LOCKS``, else ``$XDG_STATE_HOME`` (default ``~/.local/state``)
    ``/alphalab/nightly-locks``."""
    if LOCKS is not None:
        return Path(LOCKS)
    state = os.environ.get("XDG_STATE_HOME")
    return (Path(state) if state else Path.home() / ".local" / "state") / "alphalab" / "nightly-locks"


def date_lock(client: Any, prefix: str, run_date: date, locks: Path) -> Path:
    """The lock file of one destination, the bucket (its endpoint and name), prefix and date, under ``locks``."""
    where = "|".join([str(getattr(client, "endpoint", "")), str(getattr(client, "bucket", "")), check_prefix(prefix),
                      run_date.isoformat()])
    return Path(locks) / f"{run_date.isoformat()}-{hashlib.sha256(where.encode('utf-8')).hexdigest()[:16]}.lock"


# -- what a brief says of a report ---------------------------------------------------------------------------------------


def _coverage(h: Mapping[str, Any] | None) -> str:
    """A pick's held-out coverage in one word: full, short, unavailable (no held-out run) or not measured."""
    if h is None:
        return "not measured"
    if h["sharpe"] is None:
        return "unavailable"
    return "short" if h["short"] else "full"


def _word(p: str, t: str, flags: int = 0) -> bool:
    """Whether ``p`` stands in ``t`` as a word of its own (no letter, digit or ``_`` either side)."""
    return re.search(rf"(?<![^\W_]){re.escape(p)}(?![^\W_])", t, flags) is not None


def public_text(text: Any, private: Iterable[str] = ()) -> str | None:
    """``text`` on one line when it reads as plain words a brief may carry, else None. Plain words: a string of 1 to
    ``PUBLIC_CHARS`` characters, each a letter, a digit, a space or one of ``. , : ' " ( ) ! ? % &`` (and curly quotes
    and dashes), a hyphen only inside a word; no call (``rank(``), bare host name (``x.io``) or address or settings
    line (``Decay: 4``); nothing that looks like a key, token or password; and none of the ``private`` strings (a
    pick's expression, settings values of any type and coverage reason) in it, whatever their length: a settings value
    (``USA``, ``ON``, ``4``) as a word, as written; any other single word or short string (``low``, ``.17``) as a word,
    in any case; anything longer (``0.17``) anywhere, in any case. So no arithmetic (``close + returns``), link,
    address or code passes."""
    if not isinstance(text, str):
        return None
    t = " ".join(text.split())
    if not t or len(t) > PUBLIC_CHARS:
        return None
    if any(not (c.isalnum() or c in _MARKS) for c in _HYPHEN.sub(" ", t)):
        return None
    if _NOT_WORDS.search(t) or _redact(t, limit=10 * PUBLIC_CHARS) != t:
        return None
    folded = t.casefold()
    for p in private:
        p = " ".join(str(p).split())
        if not p:
            continue
        if p.isalnum() and p.upper() == p:  # a settings value: the word as written
            hit = _word(p, t)
        elif p.isalnum() or len(p) < 4:  # a field or other short value: the word in any case
            hit = _word(p, t, re.I)
        else:
            hit = p.casefold() in folded
        if hit:
            return None
    return t


def valid_id(text: Any) -> str | None:
    """A run, snapshot or hypothesis id when it follows the CLI's rule (1-128 letters, digits, ``.``, ``_`` or ``-``,
    not starting with ``.``, ``_`` or ``-``), else None."""
    return text if isinstance(text, str) and _ID.fullmatch(text) else None


def public_name(text: Any) -> str | None:
    """A provider's name as a brief carries it: an id (``valid_id``) with nothing that looks like a secret, else
    None."""
    return text if valid_id(text) and _redact(text) == text else None


def _private(s: Mapping[str, Any]) -> list[str]:
    """The strings of a pick's private detail a brief never repeats: its expression, its settings (the block's
    lines and every value) and its held-out coverage reason."""
    d, h = s.get("detail") or {}, s.get("held_out") or {}
    settings = d.get("settings") if isinstance(d.get("settings"), Mapping) else {}
    ui = d.get("settings_ui") if isinstance(d.get("settings_ui"), str) else ""
    return [str(d.get("expression") or ""), *ui.splitlines(), *(w for v in settings.values() for w in _forms(v)),
            str(h.get("coverage") or "")]


_LEADING_ZERO = re.compile(r"^(-?)0(?=\.\d)")


def _forms(v: Any) -> list[str]:
    """How a settings value of any type may be written: as JSON writes it and as Python does, in full precision
    (``0.1234567``, ``7.192834561e-07``, ``4``, ``true``/``True``, ``USA``), as ``:g`` rounds a float (``0.123457``,
    ``7.19283e-07``), a float's two also written out in fixed point (``0.0000007192834561``, ``0.000000719283``), and
    each of those without its leading zero (``.1234567``, ``.0000007192834561``, ``-.17``)."""
    if isinstance(v, (dict, list)) or v is None:
        return [w for x in (v.values() if isinstance(v, dict) else v or ()) for w in _forms(x)]
    out = {v} if isinstance(v, str) else {json.dumps(v), str(v)}
    if isinstance(v, float) and math.isfinite(v):
        out |= {f"{v:g}", *(format(Decimal(w), "f") for w in (repr(v), f"{v:g}"))}
    return sorted(out | {_LEADING_ZERO.sub(r"\1", w) for w in out})


def summarize(rep: Mapping[str, Any]) -> dict:
    """What a brief says of a report record (``report.build``): the outcome, the holdout coverage, the counts, the
    windows, the first failures and each pick's idea, source, reason and numbers. The idea, source and hypothesis id
    only as plain words (``public_text``, ``public_name``; else None). No expression, setting, field id or PnL."""
    c = rep["counts"]
    picks = []
    for s in rep["survivors"]:
        h, d, private = s["held_out"], s["detail"], _private(s)
        picks.append({
            "rank": s["rank"], "hypothesis_id": valid_id(s["hypothesis_id"]),
            "idea": public_text(d["statement"], private), "source": public_text(d["source"], private),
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


def _differences(got: Any, want: Any, path: str = "") -> list[str]:
    """The paths where ``got`` and ``want`` (JSON values) differ, in value or in type."""
    if isinstance(got, dict) and isinstance(want, dict):
        out = []
        for k in sorted(set(got) | set(want), key=str):
            at = f"{path}.{k}" if path else str(k)
            out += [at] if k not in got or k not in want else _differences(got[k], want[k], at)
        return out
    if isinstance(got, list) and isinstance(want, list):
        if len(got) != len(want):
            return [f"{path} (length)"]
        return [x for i, (g, w) in enumerate(zip(got, want)) for x in _differences(g, w, f"{path}[{i}]")]
    return [] if type(got) is type(want) and got == want else [path or "the report"]


def _json_number(x: Any) -> Any:
    """A numpy number as the Python number JSON writes for it (``json.dumps``'s ``default``)."""
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(f"{type(x).__name__} is not a JSON value")


def _is_time(x: Any) -> bool:
    """Whether ``x`` is an ISO-8601 time with its offset that the readers can show: ``_when`` (in UTC and in Central)
    takes it, as the status page and the brief do (``0001-01-01T00:00:00+00:00`` is before Central's first hour)."""
    if not isinstance(x, str):
        return False
    try:
        if datetime.fromisoformat(x).tzinfo is None:
            return False
        _when(x)
    except (ValueError, OverflowError):
        return False
    return True


def _writable(x: Any) -> bool:
    """Whether the JSON value ``x`` writes as UTF-8, as every reader writes it (``brief_json``, the status page):
    no lone surrogate (``"\\ud800"`` in the JSON) in any string or key."""
    try:
        json.dumps(x, ensure_ascii=False).encode("utf-8")
    except (UnicodeError, ValueError, TypeError):
        return False
    return True


def check_report(rep: Mapping[str, Any], state: RunState, markdown: str | None = None) -> None:
    """``ReportMismatch`` naming each way the report record ``rep`` differs from the checkpoint of its run ``state``.

    First, every field is compared with the report the run's records give now (``report.build`` without a pool),
    except two the pool gives, not the checkpoint: each pick's pool status and copy block (the block is checked
    below); ``written_at`` must be a time. Then the fields the brief and the copy block use are read again straight
    from the records, not through ``report.build``: the run, snapshot, budget and every count; the frozen ranking;
    the selection window and the first failures; each pick's hypothesis, attempt, variant, idea, source, reason,
    expression, settings, settings block, in-sample Sharpe and turnover, its recorded held-out dates, sessions,
    coverage, Sharpe and turnover, its pool entry and copy block; the run's holdout; and, given ``markdown``, that it
    is ``rep`` rendered. ``RunStateError`` when the run is not finished or has no frozen shortlist. Reads only."""
    import copy
    from collections import Counter

    from alphalab.search.holdout import ranked, shortlist
    from alphalab.search.run import _failure

    cfg = state.config
    if state.status != "finished":
        raise RunStateError(f"run {cfg.run_id} is {state.status}; only a finished run has a report to check")
    fail = f"the report of run {cfg.run_id} does not match its checkpoint: "
    if not isinstance(rep, Mapping):
        raise ReportMismatch(fail + "it is not a report record")
    written = rep.get("written_at")
    want = json.loads(json.dumps(report_module.build(state, None, written_at=written if _is_time(written) else
                                                     "not a time")))
    got = copy.deepcopy(dict(rep))
    for s in got.get("survivors") if isinstance(got.get("survivors"), list) else ():
        if isinstance(s, dict) and isinstance(s.get("pool"), dict):
            s["pool"]["status"] = None  # the pool's, not the checkpoint's
        if isinstance(s, dict) and isinstance(s.get("detail"), dict):
            s["detail"]["pool_export"] = None  # checked below
    if diff := _differences(got, want):
        raise ReportMismatch(fail + "these fields are not what the run's records give: " + ", ".join(diff[:8]) +
                             (f" and {len(diff) - 8} more" if len(diff) > 8 else ""))

    frozen, trials, done = shortlist(state), state.trials(), state.holdout()
    rows, gens = ranked(state), state.generations()
    eligible = [r for r in rows if r.rank is not None]
    per_hyp = Counter(r.candidate.hypothesis_id for r in eligible)
    bad: list[str] = []

    def same(what: str, got: Any, want: Any) -> None:  # as JSON values, types too: 21.0 is not 21, True is not 1
        got, want = (json.loads(json.dumps(x, default=_json_number)) for x in (got, want))
        if _differences(got, want):
            bad.append(f"{what}: the report has {got!r}, the checkpoint {want!r}")

    same("run", rep.get("run_id"), cfg.run_id)
    same("snapshot", (rep.get("snapshot_id"), rep.get("snapshot_key")), (cfg.snapshot.snapshot_id, cfg.snapshot.key()))
    status = Counter(t.status for t in trials)
    measured = [k for k in frozen.keys if k in done]
    counts = rep.get("counts") or {}
    for k, v in {"hypotheses": len(cfg.hypotheses), "budget": cfg.budget, "trials_charged": len(trials),
                 "attempts": len(gens), "hypotheses_generated": len({g["hypothesis_id"] for g in gens}),
                 "hypotheses_shortlisted": len({e.candidate.hypothesis_id for e in frozen.entries}),
                 "variants_declared": len(rows), "variants_eligible": len(eligible),
                 "variants_screened": status.get("done", 0), "variants_failed": status.get("failed", 0),
                 "survivors": len(frozen.entries), "measured": len(measured),
                 "short_coverage": sum(done[k]["held_out"]["coverage"] != "" for k in measured),
                 "not_measured": len(frozen.entries) - len(measured)}.items():
        same(f"count {k}", counts.get(k), v)
    same("selection window", rep.get("selection_window"), [cfg.settings.startDate, cfg.settings.endDate])
    same("first failures", rep.get("first_failures"),
         dict(sorted(Counter(f for f in (_failure(r) for r in rows) if f).items())))
    survivors = list(rep.get("survivors") or ())
    same("ranking", [(s.get("rank"), s.get("trial_key")) for s in survivors],
         [(e.rank, e.trial_key) for e in frozen.entries])
    same("empty", rep.get("empty"), not frozen.entries)
    for s, e in zip(survivors, frozen.entries):
        c, m, d, tag = e.candidate, e.screen.metrics, s.get("detail") or {}, f"pick {e.rank}"
        same(f"{tag} hypothesis, attempt and variant", (s.get("hypothesis_id"), s.get("attempt"), s.get("variant")),
             (c.hypothesis_id, c.attempt, c.variant))
        same(f"{tag} idea", d.get("statement"), cfg.hypothesis(c.hypothesis_id).statement)
        same(f"{tag} source", d.get("source"), c.attribution)
        same(f"{tag} reason", s.get("reason"), report_module._reason(e, per_hyp[c.hypothesis_id], len(eligible)))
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
        if block is not None and not (isinstance(block, str) and block.startswith(f"{rec['pool_id']}  ") and
                                      f"Expression:\n{c.expression}\nSettings:\n{c.settings.ui_block()}\n" in block):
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
        raise ReportMismatch(fail + "; ".join(bad[:8]) + (f"; and {len(bad) - 8} more" if len(bad) > 8 else ""))


# -- what a date's prefix holds --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Published:
    """A date's prefix as read (``read_date``): its status (None: nothing published, or not readable: ``problem``
    says), whether that status is complete with report files that match it, why a status is not trusted, the report
    record when it is complete, the bytes of ``status.json`` as read (None: there is none) and the key of the status's
    page when that page is there as its status names it and shows that record (``_page``; None otherwise)."""

    run_date: date
    status: dict | None
    complete: bool
    problem: str = ""
    report: dict | None = None
    raw: bytes | None = None
    page: str | None = None


def _count(x: Any, least: int = 0) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= least


def _is_day(x: Any) -> bool:
    if not isinstance(x, str) or len(x) != 10:
        return False
    try:
        date.fromisoformat(x)
    except ValueError:
        return False
    return True


def _is_file(x: Any, base: str) -> bool:
    """Whether ``x`` names an object directly under ``base`` with a size and a sha256."""
    return (isinstance(x, dict) and isinstance(x.get("key"), str) and x["key"].startswith(base)
            and bool(x["key"][len(base):]) and "/" not in x["key"][len(base):] and isinstance(x.get("sha256"), str)
            and _HEX.fullmatch(x["sha256"]) is not None and _count(x.get("bytes")))


def _is_window(x: Any, *extra: str) -> bool:
    return (isinstance(x, dict) and _is_day(x.get("first_session")) and _is_day(x.get("last_session"))
            and _count(x.get("scored_sessions")) and all(k in x for k in extra))


def _is_snapshot(x: Any) -> bool:
    return x is None or (isinstance(x, dict) and valid_id(x.get("snapshot_id")) is not None
                         and (x.get("date") is None or _is_day(x["date"]))
                         and (x.get("selection") is None or _is_window(x["selection"]))
                         and (x.get("holdout") is None or (_is_window(x["holdout"], "ready")
                                                           and isinstance(x["holdout"]["ready"], bool))))


def _is_step(x: Any, state: Any) -> bool:
    return x is None if state == "complete" else isinstance(x, str) and x in STAGES


def _is_attempt(a: Any) -> bool:
    return (isinstance(a, dict) and _count(a.get("attempt"), 1) and _is_time(a.get("started_at"))
            and _is_time(a.get("updated_at")) and a.get("state") in STATES and _is_step(a.get("stage"), a.get("state")))


def _status_problem(s: Any, run_date: date, base: str) -> str:
    """'' when ``s`` is a status record of ``run_date`` under ``base`` as ``Attempt.write`` writes them, else the
    first field that is not (its name only, never its value)."""
    if not isinstance(s, dict):
        return "not a record"
    complete = s.get("state") == "complete"
    rules: list[tuple[str, Callable[[], bool]]] = [
        ("text", lambda: _writable(s)),
        ("format", lambda: type(s.get("format")) is int and s["format"] == FORMAT),
        ("brief_id", lambda: s.get("brief_id") == brief_id_for(run_date)),
        ("run_date", lambda: s.get("run_date") == run_date.isoformat()),
        ("run_id", lambda: valid_id(s.get("run_id")) is not None),
        ("attempt_id", lambda: isinstance(s.get("attempt_id"), str) and _ATTEMPT.fullmatch(s["attempt_id"]) is not None),
        ("revision", lambda: _count(s.get("revision"), 1)),
        ("attempt", lambda: _count(s.get("attempt"), 1)),
        ("state", lambda: s.get("state") in STATES),
        ("stage", lambda: _is_step(s.get("stage"), s.get("state"))),
        ("reason", lambda: all(isinstance(s.get(k), str) for k in ("reason", "next_action", "detail"))),
        ("resume_at", lambda: s.get("resume_at") is None or _is_time(s["resume_at"])),
        ("started_at", lambda: _is_time(s.get("started_at")) and _is_time(s.get("updated_at"))),
        ("progress", lambda: s.get("progress") is None or (
            isinstance(s["progress"], dict)
            and all(_count(s["progress"].get(k)) for k in ("trials_charged", "budget", "hypotheses")))),
        ("snapshot", lambda: _is_snapshot(s.get("snapshot"))),
        ("attempts", lambda: isinstance(s.get("attempts"), list) and bool(s["attempts"])
         and all(_is_attempt(a) for a in s["attempts"])),
        ("last_complete", lambda: s.get("last_complete") is None or (
            isinstance(s["last_complete"], dict) and _is_day(s["last_complete"].get("run_date"))
            and isinstance(s["last_complete"].get("key"), str))),
        ("page", lambda: _is_file(s.get("page"), base)),
        ("report", lambda: (isinstance(s.get("report"), dict) and _is_file(s["report"].get("json"), base)
                            and _is_file(s["report"].get("markdown"), base)) if complete else s.get("report") is None),
        ("summary", lambda: isinstance(s.get("summary"), dict) if complete else s.get("summary") is None),
    ]
    return next((name for name, ok in rules if not ok()), "")


def _fetch(client: Any, f: Mapping[str, Any]) -> tuple[bytes | None, str]:
    """The object ``f`` names (``_is_file``) and '' when it is there with that size and sha256, else None and why."""
    name, data = f["key"].rsplit("/", 1)[1], client.get_bytes(f["key"])
    if data is None:
        return None, f"{name} is missing"
    if _digest(data) != {"sha256": f["sha256"], "bytes": f["bytes"]}:
        return None, f"{name} is not the file its status names"
    return data, ""


def _verified(client: Any, status: Mapping[str, Any], base: str) -> tuple[str, dict | None]:
    """Why the complete, well-formed ``status`` under ``base`` is not trusted ("" when it is), and its report record.
    Never fails: a report that cannot be read is not trusted."""
    js, why = _fetch(client, status["report"]["json"])
    if js is None:
        return why, None
    md, why = _fetch(client, status["report"]["markdown"])
    if md is None:
        return why, None
    if [status["report"][k]["key"] for k in ("json", "markdown")] != list(report_keys(base, status["attempt_id"], js)):
        return "the report files are not the ones its attempt wrote", None
    try:
        rep = json.loads(js)
        if not isinstance(rep, dict):
            raise TypeError("not a record")
        if report_module.render(rep).encode("utf-8") != md:
            return "the report's Markdown is not its JSON rendered", None
        if rep.get("run_id") != status["run_id"]:
            return "the report is of another run than its status", None
        if summarize(rep) != status["summary"]:
            return "the status's summary is not the report's", None
    except Exception as e:  # noqa: BLE001 - whatever the bytes hold, the report is only not trusted
        return f"the report's JSON is not a readable report ({type(e).__name__})", None
    return "", rep


def _page(client: Any, status: Mapping[str, Any], base: str) -> str | None:
    """The key of the page of the well-formed ``status`` when that page is there as its status names it and shows
    this very record: the page of its revision and attempt, its bytes ``render_status`` of it. Else None."""
    f = status["page"]
    data = _fetch(client, f)[0]
    if data is None or f["key"] != page_key(base, status["revision"], status["attempt_id"], data):
        return None
    try:
        return f["key"] if data == render_status(status).encode("utf-8") else None
    except Exception:  # noqa: BLE001 - a record its page cannot show has no page
        return None


def read_date(client: Any, run_date: date, prefix: str = PREFIX) -> Published:
    """What the dated prefix of ``run_date`` holds (see the module docstring); reads only, and never fails on what
    the prefix holds: a status that is not a well-formed record of the date is not readable (``problem``)."""
    base = date_prefix(run_date, prefix)
    raw = client.get_bytes(base + STATUS_JSON)
    if raw is None:
        return Published(run_date, None, False)
    try:
        status, why = json.loads(raw), ""
    except (ValueError, RecursionError):
        status, why = None, "not JSON"
    try:
        why = why or _status_problem(status, run_date, base)
    except Exception:  # noqa: BLE001 - a record the check cannot read is not readable
        why = "not a record"
    if why:
        return Published(run_date, None, False, f"{STATUS_JSON} is not a readable status of this date ({why})",
                         raw=raw)
    page = _page(client, status, base)
    if status["state"] != "complete":
        return Published(run_date, status, False, raw=raw, page=page)
    problem, rep = _verified(client, status, base)
    return Published(run_date, status, not problem, problem, rep, raw, page)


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


def brief_json(rec: Mapping[str, Any]) -> str:
    """The brief ``rec`` as ``alab search brief`` writes it: indented JSON, UTF-8 text as is."""
    return json.dumps(rec, indent=2, ensure_ascii=False) + "\n"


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
            name = p["idea"] or "its idea is in the report"
            out.append(f"- **Pick {p['rank']}:** {name} ({p['hypothesis_id'] or 'id in the report'}): "
                       f"{_held_text(p['held_out'])}.")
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


def _log(path: Path, clock: Callable[[], datetime], lines: Iterable[str]) -> None:
    """Append ``lines`` to the private log ``path``, each redacted (indentation kept) after the time."""
    stamp = _iso(clock())
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for ln in lines:
            lead = ln[:len(ln) - len(ln.lstrip())]
            f.write(f"{stamp} {lead}{_redact(ln, limit=4000)}\n")


class _Capture:
    """A step's standard output and error: each line goes, redacted, to the private log and is kept; nothing goes to
    the job's own output (a step names expressions and settings)."""

    encoding = "utf-8"

    def __init__(self, path: Path, clock: Callable[[], datetime]):
        self.path, self.clock, self.text, self.pending = path, clock, [], ""

    def write(self, s: str) -> int:
        self.text.append(s)
        *done, self.pending = (self.pending + s).split("\n")
        if done:
            _log(self.path, self.clock, done)
        return len(s)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def reconfigure(self, **kw: Any) -> None:
        pass

    def close(self) -> None:
        if self.pending:
            _log(self.path, self.clock, [self.pending])
            self.pending = ""

    def lines(self) -> list[str]:
        return "".join(self.text).splitlines()


@contextlib.contextmanager
def _captured(path: Path, clock: Callable[[], datetime]) -> Iterator[_Capture]:
    cap = _Capture(path, clock)
    try:
        with contextlib.redirect_stdout(cap), contextlib.redirect_stderr(cap):  # type: ignore[type-var]
            yield cap
    finally:
        cap.close()


def _said(lines: Sequence[str], *starts: str) -> str:
    """The last of ``lines`` starting with one of ``starts``, on one line and redacted (private detail only)."""
    hit = next((ln for ln in reversed(lines) if ln.strip().startswith(starts)), "")
    return _redact(hit.strip())


class Attempt:
    """One attempt for a run date: writes the date's status (its revision's page, then ``status.json``) at each step,
    each time after checking that ``status.json`` is still what this attempt last read (``previous``: the date's
    prefix as read before it, None: nothing there) or wrote, else ``Superseded``."""

    def __init__(self, client: Any, run_date: date, run_id: str, prefix: str, previous: Published | None,
                 fallback: Published | None, clock: Callable[[], datetime] = _now):
        self.client, self.run_date, self.run_id, self.prefix, self.clock = client, run_date, run_id, prefix, clock
        self.base = date_prefix(run_date, prefix)
        prev = dict((previous.status if previous is not None else None) or {})
        self.seen = None if previous is None else previous.raw
        self.attempt_id = uuid.uuid4().hex
        self.started = _iso(clock())
        self.attempts = [dict(a) for a in prev.get("attempts") or ()]
        self.number = len(self.attempts) + 1
        self.revision = int(prev.get("revision") or 0)
        self.first_started = prev.get("started_at") or self.started
        self.snapshot: dict = dict(prev.get("snapshot") or {})
        self.last = None if fallback is None else {
            "run_date": fallback.run_date.isoformat(), "key": fallback.status["report"]["markdown"]["key"]}
        self.stage = "setup"

    def opened(self, snapshot: Any) -> None:
        """Record the facts of the snapshot the run opened (``cmd_run``'s and ``cmd_report``'s ``opened``)."""
        self.snapshot = snapshot_facts(snapshot)

    def write(self, state: str, stage: str | None = None, *, reason: str = "", next_action: str = "", detail: str = "",
              resume_at: str | None = None, progress: Mapping[str, Any] | None = None,
              report: Mapping[str, Any] | None = None, summary: Mapping[str, Any] | None = None) -> dict:
        if self.client.get_bytes(self.base + STATUS_JSON) != self.seen:
            raise Superseded(f"another attempt wrote the status of {self.run_date} since this attempt last read it; "
                             f"that attempt owns the date now")
        if stage is not None:
            self.stage = stage
        self.revision += 1
        now = _iso(self.clock())
        mine = {"attempt": self.number, "attempt_id": self.attempt_id, "started_at": self.started, "updated_at": now,
                "state": state, "stage": None if state == "complete" else self.stage}
        status = {
            "format": FORMAT, "brief_id": brief_id_for(self.run_date), "run_date": self.run_date.isoformat(),
            "timezone": TIMEZONE.key, "run_id": self.run_id, "attempt_id": self.attempt_id, "revision": self.revision,
            "attempt": self.number, "state": state, "stage": mine["stage"], "reason": reason,
            "next_action": next_action, "detail": detail, "resume_at": resume_at,
            "progress": None if progress is None else dict(progress), "snapshot": self.snapshot or None,
            "started_at": self.first_started, "updated_at": now, "attempts": [*self.attempts, mine],
            "last_complete": self.last, "report": None if report is None else dict(report),
            "summary": None if summary is None else dict(summary)}
        page = render_status(status).encode("utf-8")
        status["page"] = {"key": page_key(self.base, self.revision, self.attempt_id, page), **_digest(page)}
        js = (json.dumps(status, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        self.client.put_bytes(page, status["page"]["key"])
        self.client.put_bytes(js, self.base + STATUS_JSON)
        self.seen = js
        return status

    def publish(self, rep: Mapping[str, Any], md: bytes, js: bytes, progress: Mapping[str, Any]) -> dict:
        """``running`` at ``publish``, the two report files (each read back), then ``complete`` naming both, read back
        as complete (``read_date``) and as this attempt wrote it."""
        self.write("running", "publish", progress=progress)
        files = {}
        for kind, key, data in zip(("json", "markdown"), report_keys(self.base, self.attempt_id, js), (js, md)):
            self.client.put_bytes(data, key)
            if self.client.get_bytes(key) != data:
                raise OSError(f"{key} reads back other bytes than were published")
            files[kind] = {"key": key, **_digest(data)}
        status = self.write("complete", progress=progress, summary=summarize(rep),
                            report={**files, "written_at": rep.get("written_at")})
        back = read_date(self.client, self.run_date, self.prefix)
        if back.raw != self.seen:
            raise Superseded(f"another attempt replaced the complete status of {self.run_date}; that attempt owns the "
                             f"date now")
        if not back.complete:
            raise OSError(f"the complete status of {self.run_date} does not read back as complete ({back.problem})")
        return status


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
        names = sorted(n for n in (call["detail"].get("providers") or {}) if public_name(n))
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
            report: Callable[..., int] | None = None, clock: Callable[[], datetime] = _now,
            locks: Path | None = None) -> int:
    """``alab search nightly`` (see the module docstring). ``search`` and ``report``: the steps (default ``alab
    search run`` and ``alab search report``, each called with its arguments and ``opened``); ``client``: the bucket
    (default ``LakeClient.from_env()``); ``clock``: now; ``locks``: the machine's date locks (default
    ``locks_dir()``). Exit status: 0 complete (now or before); 1 refused or failed; 3 stopped (no provider answered);
    130 interrupted. Every end after the date's first status is published, unless another attempt owns the date."""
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
        refuse_inside_git([run_dir, run_dir / LOCK, run_dir / LOG], "the run record",
                          ". Use the lake mirror (alphalab/search/runs) or another private folder.")
        if client is None:
            from alphalab.lake.client import LakeClient

            client = LakeClient.from_env()
    except ValueError as e:
        _out(f"refused: {e}")
        return EXIT_FAILED
    run_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(locks) if locks is not None else locks_dir()
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(date_lock(client, prefix, day, folder)), timeout=0):
            try:
                with FileLock(str(run_dir / LOCK), timeout=0):
                    return _attempt(args, client, day, run_id, prefix, search or search_cli.cmd_run,
                                    report or search_cli.cmd_report, clock)
            except Timeout:
                _out(f"refused: another attempt is using run {run_id}")
                return EXIT_FAILED
    except Timeout:
        _out(f"refused: another attempt for {day} under {prefix} is running")
        return EXIT_FAILED
    except Superseded as e:
        _out(f"refused: {e}")
        return EXIT_FAILED


def _attempt(args: argparse.Namespace, client: Any, day: date, run_id: str, prefix: str, search: Callable[..., int],
             report: Callable[..., int], clock: Callable[[], datetime]) -> int:
    from alphalab.search import cli as search_cli

    prev = read_date(client, day, prefix)
    if prev.status is None and prev.raw is not None:  # never overwritten blindly
        _out(f"refused: the status of {day} under {prefix} is not readable ({prev.problem}); an engineer looks at "
             f"it first")
        return EXIT_FAILED
    if prev.status is not None and prev.status["run_id"] != run_id:
        _out(f"refused: {day} is the date of run {prev.status['run_id']}, not {run_id}")
        return EXIT_FAILED
    if prev.complete:
        _out(f"{day}: complete since {prev.status['updated_at']} (run {run_id}, brief {prev.status['brief_id']}); "
             f"nothing to do")
        return 0
    att = Attempt(client, day, run_id, prefix, prev, last_complete(client, day, prefix), clock)
    runs_root, folder = args.runs_root, RunState.folder(run_id, args.runs_root)
    log = folder / LOG
    _out(f"{day}: attempt {att.number} of run {run_id}; the steps' output goes to the private log {log}")

    def progress() -> dict | None:
        p = _peek(run_id, runs_root)
        if p is None:
            return None
        cfg = p["config"]
        if not att.snapshot:
            att.snapshot = {"snapshot_id": cfg.snapshot.snapshot_id}
        return {"trials_charged": p["spent"], "budget": cfg.budget, "hypotheses": len(cfg.hypotheses)}

    def step(stage: str) -> None:
        att.write("running", stage, progress=progress())
        _out(f"{day}: {STAGES[stage]} (status revision {att.revision})")

    def failed(why: str, detail: str, nxt: str | None = None) -> int:
        att.write("failed", reason=why, next_action=nxt or _fix_and_rerun(day), detail=detail, progress=progress())
        _out(f"{day}: failed during {STAGES[att.stage]}: {why}. Status published under {att.base}")
        return EXIT_FAILED

    with search_cli._sigterm_as_interrupt():
        try:
            before = _peek(run_id, runs_root)
            if before is None or before["status"] != "finished":  # a finished search is never run again
                step("setup" if before is None else "search")
                ns = argparse.Namespace(**{**vars(args), "run_id": run_id, "resume": before is not None})
                with _captured(log, clock) as out:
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
            step("holdout" if _to_measure(run_id, runs_root) else "report")
            ns = argparse.Namespace(run_id=run_id, runs_root=runs_root, pool_root=args.pool_root, out=None,
                                    no_measure=False)
            with _captured(log, clock) as out:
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
            step("check")
            js, md = (folder / REPORT_JSON).read_bytes(), (folder / REPORT_MD).read_bytes()
            rep = json.loads(js)
            state = RunState.resume(run_id, runs_root)
            check_report(rep, state, md.decode("utf-8"))
            if not att.snapshot.get("date"):  # no step of any attempt opened the snapshot: date it now
                hold = rep.get("holdout") or {}
                if hold.get("last_session"):  # measured: the holdout's end, as the records hold it
                    att.snapshot = {**att.snapshot, "snapshot_id": rep["snapshot_id"], "date": hold["last_session"]}
                else:  # a finished run replayed: its snapshot opened as its records pinned it
                    snap = state.config.snapshot
                    try:
                        with _captured(log, clock):
                            att.opened(search_cli.open_snapshot(snap.snapshot_id, expect=dict(snap.inputs)))
                    except Exception as e:  # noqa: BLE001 - published as the check's failure
                        return failed("The run's snapshot could not be opened to date its report (the private run "
                                      "status says why)", _redact(f"{type(e).__name__}: {e}"))
            status = att.publish(rep, md, js, progress())
        except KeyboardInterrupt:
            with contextlib.suppress(Exception):
                att.write("stopped", reason=INTERRUPTED, progress=progress(),
                          next_action=f"Alpha Lab goes on from its checkpoint on the next attempt for this date "
                                      f"({_rerun(day)}).")
            _out(f"{day}: interrupted during {STAGES[att.stage]}")
            return EXIT_INTERRUPTED
        except Superseded:
            raise
        except Exception as e:  # noqa: BLE001 - every other end is published as a failure, then logged
            if isinstance(e, ReportMismatch):
                why, detail, nxt = ("The report does not match the run's checkpoint, so it was not published",
                                    _redact(str(e), limit=4000), None)  # its first mismatches first
            else:
                _log(log, clock, traceback.format_exc().splitlines())
                print(f"{day}: unexpected {type(e).__name__} during {STAGES[att.stage]}; its traceback is in the "
                      f"private log {log}", file=sys.stderr, flush=True)
                why = "An unexpected error stopped the run (the private run status says why)"
                detail = _redact(f"{type(e).__name__}: {e}")
                nxt = (f"Rerun this date to publish the report ({_rerun(day)}); nothing is searched or measured "
                       f"again." if att.stage == "publish" else None)
            try:
                return failed(why, detail, nxt)
            except Superseded:
                raise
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
    name = p["idea"] or f"Pick {p['rank']} (its idea is in the private report)"
    held = _held_text(p["held_out"])
    return f"**{name}** · {p['reason'][0].upper()}{p['reason'][1:]}. **{held[0].upper()}{held[1:]}.**"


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
    (1 to ``MAX_LINK_HOURS``). Reads only; signs links locally; never fails on what the prefix holds."""
    if isinstance(link_hours, bool) or not isinstance(link_hours, int) or not 1 <= link_hours <= MAX_LINK_HOURS:
        raise ValueError(f"links open for 1 to {MAX_LINK_HOURS} hours, got {link_hours!r}")
    now = now or _now()
    expires = _iso(now + timedelta(hours=link_hours))
    pub, fallback = read_date(client, run_date, prefix), last_complete(client, run_date, prefix)
    s = pub.status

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
                                "link": link(fallback.status["report"]["markdown"]["key"],
                                             "the last complete private report")}
    lines = out["lines"]
    if s is None:
        if pub.raw is None:
            out["reason"] = f"Nothing was published for {_long_date(run_date)}"
            out["next_action"] = (f"An engineer checks the nightly job and its schedule; a run for this date can still "
                                  f"be started ({_rerun(run_date)}).")
        else:
            out["reason"] = f"The run status published for {_long_date(run_date)} is not readable"
            out["next_action"] = (f"An engineer looks at {date_prefix(run_date, prefix)}{STATUS_JSON}; until then "
                                  f"no attempt for this date writes over it.")
        lines.append(f"**Alpha Lab · No run recorded for {_long_date(run_date)} · Picks pending**")
        lines.append(f"{out['reason']}. {out['next_action']}")
    else:
        snap, prog = s.get("snapshot"), s.get("progress")
        out.update(updated_at=s["updated_at"],
                   progress=None if not prog else {k: prog[k] for k in ("trials_charged", "budget", "hypotheses")},
                   snapshot=None if not snap else {"snapshot_id": snap["snapshot_id"], "date": snap.get("date")})
        if pub.complete:
            sm = summarize(pub.report)
            out.update(state="complete", outcome=sm["outcome"], holdout_coverage=sm["holdout_coverage"],
                       counts=sm["counts"], picks=sm["picks"], first_failures=sm["first_failures"],
                       link=link(s["report"]["markdown"]["key"], "the private report"))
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
            page = None if pub.page is None else link(pub.page, f"the private run status, revision {s['revision']}")
            out.update(state=state, stage=stage, stage_text=STAGES[stage], reason=reason or None,
                       next_action=nxt or None, resume_at=s.get("resume_at"), stale=stale, link=page)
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
            last = out["last_complete"]
            tail = (f"[the last complete report, dated {last['run_date_text']}]({last['link']['url']})" if last else
                    "there is no complete report yet")
            lines.append(f"[Open the private run status]({page['url']}) for progress; {tail}." if page else
                         f"The run status page of this revision is not available; {tail}.")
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
    text = brief_json(rec)
    if args.out is None:
        _out(text.rstrip("\n"))
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
        _out(f"brief {rec['brief_id']} ({rec['state']}) written (PRIVATE: signed links) to {args.out}")
    return 0
