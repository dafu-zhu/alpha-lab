"""The private report of a finished search run: what the search found worth reviewing (design spec section 6.5).
``alab search report`` (``alphalab.search.cli``) writes it on demand.

``build(state, pool)`` reads the run's records (``RunState``: its configuration, generations, trials, the frozen
shortlist and the held-out outcomes of ``alphalab.search.holdout``) and returns the report as a JSON-ready record;
``render`` writes that record as Markdown and ``write`` saves both, ``report.md`` and ``report.json``, in a private
folder (the command's default: beside the run's records, ``alphalab/search/runs/<run_id>/`` in the lake mirror).
The report holds:

- the run: its id, snapshot, selection window, the holdout it was measured on, when it started and finished (its
  first close, ``RunState.finished_at``), and when the report was written;
- counts from the records: hypotheses (declared, with a saved generation, on the shortlist), attempts (saved
  generations), variants (declared candidates, one per distinct trial), screened, failed to simulate and eligible,
  and the trials charged of the budget;
- per hypothesis: the search's outcome (from its report, when the search closed the run), attempts, trials charged,
  eligible variants and the first failures of the others;
- the survivors: the frozen shortlist in its order (ranked on the selection window alone; no held-out number changes
  it), each with a short reason (what it passed, its in-sample numbers, its place among the eligible), its held-out
  Sharpe and turnover with their coverage (the sessions with positions, first and last) and its pool entry;
- per survivor, the private detail: the citation and rationale, the expression, the settings, every check line with
  its value and cutoff, the gates, the adjacent variants and the pool's copy-paste block (``export.format_entry``;
  ``alab pool show <pool_id>`` prints it again).

Zero survivors are written out with the reason (the first failure of each declared candidate, counted). So is short
held-out coverage: a survivor with positions on fewer than ``holdout.MIN_SESSIONS`` held-out sessions, or without a
held-out run, is marked short with the reason recorded, the summary counts them, and a holdout too short for any
survivor to reach ``MIN_SESSIONS`` is said so. A survivor not measured yet is marked as such.

Pool ids are pool-local, so ``build`` reads entries only from the pool the run was measured into
(``holdout.check_pool``) and checks that each entry holds its survivor's alpha.

PRIVATE: the report holds expressions, settings, field ids and PnL-derived numbers; ``write`` refuses a folder inside
a git checkout (links followed) and writes through new staging files.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphalab.brain.pool.export import fmt, fmt_pct, format_entry, max_corr_to_submitted
from alphalab.brain.pool.registry import dedup_key
from alphalab.search.holdout import MIN_SESSIONS, HoldoutResult, Shortlisted, check_pool, ranked, results, shortlist
from alphalab.search.run import REPORT, _failure
from alphalab.search.run_state import IncompatibleCheckpoint, RunState, RunStateError, refuse_inside_git
from alphalab.search.snapshot import SELECTION_END, SELECTION_START

FORMAT = 1  # the report record's format
MARKDOWN, JSON = "report.md", "report.json"


def _clean(o: Any) -> Any:
    """``o`` as strict JSON: a float that is not finite becomes None."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, Mapping):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _first_failures(rows) -> dict[str, int]:
    return dict(sorted(Counter(f for f in (_failure(r) for r in rows) if f).items()))


# -- the record ------------------------------------------------------------------------------------------------------


def _held_out(r: HoldoutResult | None) -> dict | None:
    if r is None:
        return None
    h, d = r.held_out, r.held_out.to_dict()
    return {**{k: d[k] for k in ("first_session", "last_session", "start", "end", "sessions", "active_sessions")},
            "sharpe": h.sharpe, "turnover": h.turnover, "short": not h.sufficient, "coverage": h.coverage}


def _pool(e: Shortlisted, r: HoldoutResult | None, pool: Any) -> tuple[dict | None, str | None]:
    """The survivor's pool entry (None before it is measured) and its copy-paste block (None without ``pool``, the
    pool the run was measured into: ``build`` checks that first). ``IncompatibleCheckpoint`` when the pool lacks the
    entry or holds another alpha under its id."""
    if r is None:
        return None, None
    d = {"pool_id": r.pool_id, "admission": r.admission, "status": None, "max_corr": r.max_corr,
         "max_corr_id": r.max_corr_id, "existing": r.existing}
    if pool is None:
        return d, None
    c = e.candidate
    try:
        p = pool.get(r.pool_id)
    except KeyError:
        raise IncompatibleCheckpoint(f"survivor {e.rank} ({c.hypothesis_id}) was recorded as pool entry {r.pool_id}, "
                                     f"which the pool at {pool.root} lacks") from None
    if dedup_key(p.expression, p.settings) != dedup_key(c.expression, c.settings):
        raise IncompatibleCheckpoint(f"pool entry {r.pool_id} at {pool.root} holds another alpha than survivor "
                                     f"{e.rank} ({c.hypothesis_id}), which was recorded under it")
    return {**d, "status": p.status}, format_entry(p, max_corr_to_submitted(pool, p))


def _reason(e: Shortlisted, eligible_variants: int, eligible: int) -> str:
    """Why ``e`` survived, in one sentence."""
    if e.evidence.get("reasons"):  # frozen by another rule than the search's (``holdout.select``)
        return "frozen although not eligible: " + "; ".join(e.evidence["reasons"])
    m, n = e.screen.metrics, len(e.evidence.get("neighbours") or ())
    return (f"passed all {len(e.screen.lines)} check lines and the sign and years gates, and its {n} adjacent "
            f"variant(s) clear the ladder too; in-sample Sharpe {fmt(m.sharpe)}, fitness {fmt(m.fitness)}, turnover "
            f"{fmt_pct(m.turnover)}; the best of {eligible_variants} eligible variant(s) of its hypothesis, rank "
            f"{e.evidence.get('pool_rank')} of {eligible} eligible in the run")


def _survivor(state: RunState, e: Shortlisted, r: HoldoutResult | None, pool: Any, eligible_variants: int,
              eligible: int) -> dict:
    c, s = e.candidate, e.screen
    h = state.config.hypothesis(c.hypothesis_id)
    entry, block = _pool(e, r, pool)
    return {
        "rank": e.rank, "pool_rank": e.evidence.get("pool_rank"), "hypothesis_id": c.hypothesis_id,
        "attempt": c.attempt, "variant": c.variant, "provider": c.provider, "trial_key": c.trial_key,
        "reason": _reason(e, eligible_variants, eligible), "score": e.score, "trial_count": e.trial_count,
        "eligible_variants": eligible_variants,
        "in_sample": {k: getattr(s.metrics, k) for k in ("sharpe", "fitness", "turnover", "returns", "drawdown",
                                                           "margin_bps")},
        "held_out": _held_out(r), "pool": entry,
        "detail": {"statement": h.statement, "source": c.attribution, "rationale": c.rationale,
                   "expected_sign": c.expected_sign, "expression": c.expression, "settings": c.settings.to_brain(),
                   "settings_ui": c.settings.ui_block(), "checks": [asdict(ln) for ln in s.lines],
                   "check_status": s.status, "gates": list(e.evidence.get("gates") or ()),
                   "neighbours": list(e.evidence.get("neighbours") or ()), "pool_export": block},
    }


def build(state: RunState, pool: Any = None, *, written_at: str | None = None) -> dict:
    """The report of the finished run ``state`` (see the module docstring), as a strict-JSON record. ``pool``: the
    factor pool the run was measured into, for each survivor's current status and copy-paste block (None: the
    admission recorded with the outcome, no block). Reads only. Raises ``RunStateError`` when the run is not finished
    or has no frozen shortlist (``holdout.freeze``), and ``IncompatibleCheckpoint`` when ``pool`` is not the pool the
    run was measured into (``holdout.check_pool``) or does not hold a survivor's alpha under its recorded id."""
    run_id, config = state.config.run_id, state.config
    if state.status != "finished":
        raise RunStateError(f"run {run_id} is {state.status}; finish it (alab search run --resume) before its report")
    if pool is not None:
        check_pool(state, pool)
    frozen = shortlist(state)
    rows = ranked(state)
    measured = {r.trial_key: r for r in results(state)}
    trials = state.trials()
    gens = state.generations()
    search = state.record(REPORT) or {}  # the search's own report: absent when it did not close the run
    eligible = [r for r in rows if r.rank is not None]
    per_hyp = Counter(r.candidate.hypothesis_id for r in eligible)
    charged = Counter(t.hypothesis_id for t in trials)
    attempts = Counter(g["hypothesis_id"] for g in gens)
    on_list = {e.candidate.hypothesis_id for e in frozen.entries}
    screened = sum(r.result is not None for r in rows)

    survivors = [_survivor(state, e, measured.get(e.trial_key), pool, per_hyp[e.candidate.hypothesis_id],
                           len(eligible)) for e in frozen.entries]
    firsts = _first_failures(rows)
    reason = "" if survivors else (
        f"no candidate passed every check and gate: {screened} of {len(rows)} declared candidate(s) screened"
        + (f"; first failures: {', '.join(f'{s} {n}' for s, n in firsts.items())}" if firsts else ""))
    hypotheses = []
    for h in config.hypotheses:
        hid = h.hypothesis_id
        outcome = (search.get("hypotheses") or {}).get(hid, {}).get("outcome") or (
            "shortlisted" if hid in on_list else "no eligible candidate")
        hypotheses.append({"hypothesis_id": hid, "statement": h.statement, "source": h.source, "outcome": outcome,
                           "attempts": attempts[hid], "charged": charged[hid], "cap": h.trial_cap,
                           "eligible": per_hyp[hid], "shortlisted": hid in on_list,
                           "first_failures": _first_failures(r for r in rows if r.candidate.hypothesis_id == hid)})
    held = [s["held_out"] for s in survivors if s["held_out"] is not None]
    holdout = None if not held else {  # one holdout for the run (``RunState.bind_holdout``)
        "first_session": held[0]["first_session"], "last_session": held[0]["last_session"],
        "sessions": max(x["sessions"] for x in held), "holdout_key": next(iter(measured.values())).holdout_key}
    status = Counter(t.status for t in trials)
    counts = {"hypotheses": len(config.hypotheses), "hypotheses_generated": len(attempts),
              "hypotheses_shortlisted": len(on_list), "attempts": len(gens), "variants_declared": len(rows),
              "variants_screened": screened, "variants_failed": status.get("failed", 0),
              "variants_eligible": len(eligible), "trials_charged": len(trials), "budget": config.budget,
              "survivors": len(survivors), "measured": len(held), "short_coverage": sum(x["short"] for x in held),
              "not_measured": len(survivors) - len(held)}
    finished = state.finished_at  # None: closed before the time was recorded; its last write bounds it
    return _clean({
        "format": FORMAT, "run_id": run_id, "snapshot_id": config.snapshot.snapshot_id,
        "snapshot_key": config.snapshot.key(),
        "written_at": written_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "started_at": state.created_at, "finished_at": finished or state.updated_at,
        "finished_at_exact": finished is not None,
        "selection_window": [SELECTION_START.isoformat(), SELECTION_END.isoformat()], "holdout": holdout,
        "min_sessions": MIN_SESSIONS, "counts": counts, "empty": not survivors, "reason": reason,
        "first_failures": firsts, "hypotheses": hypotheses, "survivors": survivors,
    })


# -- Markdown ---------------------------------------------------------------------------------------------------------


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _coverage(h: Mapping[str, Any] | None) -> str:
    if h is None:
        return "not measured yet"
    if h["short"]:
        return f"**short**: {h['coverage']}"
    return f"{h['active_sessions']} of {h['sessions']} sessions with positions ({h['start']} to {h['end']})"


def _pool_text(p: Mapping[str, Any] | None) -> str:
    if p is None:
        return "not recorded yet"
    status = p["status"] or f"{p['admission']} when recorded"
    return f"{p['pool_id']} {status}" + (" (already in the pool from other evidence)" if p["existing"] else "")


def _sign(x: int) -> str:
    return "+1" if x > 0 else "-1"


def _when(iso: str) -> str:
    """An ISO-8601 time to the minute, in UTC."""
    try:
        return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        return str(iso)


def headline(rep: Mapping[str, Any]) -> list[str]:
    """The summary bullets: what a reader needs first. No expression, setting or field id."""
    c, hold = rep["counts"], rep["holdout"]
    finished = (f"finished {_when(rep['finished_at'])}" if rep["finished_at_exact"] else
                f"finished by {_when(rep['finished_at'])} (the exact time was not recorded)")
    out = [f"- **Run:** started {_when(rep['started_at'])}, {finished}, on snapshot {rep['snapshot_id']}.",
           f"- **Screened:** {c['hypotheses']} hypotheses ({c['hypotheses_generated']} got candidates) in "
           f"{c['attempts']} attempts; {c['variants_declared']} variants declared, {c['variants_screened']} screened, "
           f"{c['variants_failed']} failed to simulate, {c['variants_eligible']} eligible; {c['trials_charged']} of "
           f"{c['budget']} trials charged.",
           f"- **Selection window:** {rep['selection_window'][0]} to {rep['selection_window'][1]}. Survivors are "
           f"ranked on it alone; held-out numbers never change the order."]
    if rep["empty"]:
        out.append(f"- **Survivors: none.** {rep['reason'][0].upper()}{rep['reason'][1:]}.")
        return out
    out.append(f"- **Survivors:** {c['survivors']}, best first (the best eligible variant of each hypothesis).")
    if hold is None:
        out.append("- **Holdout:** not measured yet.")
    elif hold["first_session"] is None:
        out.append("- **Holdout:** the snapshot has none, so no survivor has a held-out run.")
    elif hold["sessions"] == 0:
        out.append(f"- **Holdout:** {hold['first_session']} to {hold['last_session']}, but no survivor could be run "
                   f"on it (each survivor's coverage says why).")
    else:
        out.append(f"- **Holdout:** {hold['first_session']} to {hold['last_session']}, {hold['sessions']} sessions.")
        if hold["sessions"] < rep["min_sessions"]:
            out.append(f"- **The holdout is short:** {hold['sessions']} sessions, fewer than the "
                       f"{rep['min_sessions']} a sufficient coverage needs, so no held-out number is reliable yet.")
    if c["short_coverage"]:
        out.append(f"- **Short held-out coverage: {c['short_coverage']} of {c['measured']}** measured survivor(s) "
                   f"held positions on fewer than {rep['min_sessions']} held-out sessions or have no held-out run; "
                   f"their held-out Sharpe and turnover are not reliable.")
    elif c["measured"]:
        out.append(f"- **Held-out coverage:** sufficient for all {c['measured']} measured survivor(s).")
    if c["not_measured"]:
        out.append(f"- **Not measured yet: {c['not_measured']}** survivor(s). Run `alab search report --run-id "
                   f"{rep['run_id']}` without `--no-measure` where the snapshot is (a server job for a real run).")
    return out


def render(rep: Mapping[str, Any]) -> str:
    """The report record as Markdown."""
    out = [f"# Search report: run {rep['run_id']}", "",
           "PRIVATE: expressions, settings, field ids and PnL-derived numbers. Keep it out of git and any public "
           "channel.", "", f"Written {_when(rep['written_at'])} from the run's saved records.", "",
           "## What the search found", "", *headline(rep), ""]
    if rep["survivors"]:
        out += ["## Survivors, best first", "",
                "| # | Hypothesis | Attempt / variant | In-sample Sharpe | Held-out Sharpe | Held-out turnover | "
                "Held-out coverage | Pool entry |", "|---:|---|---|---:|---:|---:|---|---|"]
        for s in rep["survivors"]:
            h = s["held_out"] or {}
            out.append(f"| {s['rank']} | {_cell(s['hypothesis_id'])} | {s['attempt']} / {s['variant']} | "
                       f"{fmt(s['in_sample']['sharpe'])} | {fmt(h.get('sharpe'))} | {fmt_pct(h.get('turnover'))} | "
                       f"{_cell(_coverage(s['held_out']))} | {_cell(_pool_text(s['pool']))} |")
        out += ["", "### Why each survived", ""]
        for s in rep["survivors"]:
            d = s["detail"]
            out.append(f"{s['rank']}. **{s['hypothesis_id']}** (attempt {s['attempt']}, variant {s['variant']}, from "
                       f"{s['provider']}): {s['reason']}. Idea: {d['statement']} ({d['source']})")
        out.append("")
    out += ["## Hypotheses", "", "| Hypothesis | Outcome | Attempts | Trials charged | Eligible variants | "
            "First failures of the others |", "|---|---|---:|---:|---:|---|"]
    for h in rep["hypotheses"]:
        firsts = ", ".join(f"{k} {n}" for k, n in h["first_failures"].items()) or "none"
        out.append(f"| {_cell(h['hypothesis_id'])} | {_cell(h['outcome'])} | {h['attempts']} | {h['charged']} of "
                   f"{h['cap']} | {h['eligible']} | {_cell(firsts)} |")
    out.append("")
    if rep["survivors"]:
        out += ["## Details (private)", ""]
    for s in rep["survivors"]:
        d, h, p = s["detail"], s["held_out"], s["pool"]
        out += [f"### {s['rank']}. {s['hypothesis_id']}, attempt {s['attempt']}, variant {s['variant']}", "",
                f"- Hypothesis: {d['statement']}", f"- Source: {d['source']}",
                f"- Rationale ({s['provider']}): {d['rationale']}", f"- Expected sign: {_sign(d['expected_sign'])}",
                f"- Score {fmt(s['score'], '.3f')} with {s['trial_count']} trial(s) charged to its hypothesis; "
                f"in-sample fitness {fmt(s['in_sample']['fitness'])}, returns {fmt_pct(s['in_sample']['returns'])}, "
                f"drawdown {fmt_pct(s['in_sample']['drawdown'])}, margin {fmt(s['in_sample']['margin_bps'], '.1f')} "
                f"bps",
                "- Held-out: " + ("not measured yet" if h is None else
                                  f"Sharpe {fmt(h['sharpe'])}, turnover {fmt_pct(h['turnover'])}; "
                                  f"{_coverage(h)}"),
                "- Pool entry: " + ("not recorded yet" if p is None else
                                    f"{_pool_text(p)}, max correlation {fmt(p['max_corr'])}"
                                    + (f" with {p['max_corr_id']}" if p["max_corr_id"] else "")
                                    + f"; inspect with `alab pool show {p['pool_id']}`"),
                "", "Expression:", "", "```", d["expression"], "```", "", "Settings:", "", "```", d["settings_ui"],
                "```", "", "Checks on the selection window"
                + (f" (status: {d['check_status']})" if d["check_status"] else " (all pass)") + ":", ""]
        for ln in d["checks"]:
            out.append(f"- {'PASS' if ln['passed'] else 'FAIL'} {ln['name']}: {ln['message']} (value "
                       f"{fmt(ln['value'], '.4g')}, cutoff {fmt(ln['cutoff'], '.4g')})")
        out += ["", "Gates:", ""] + [f"- {'PASS' if g['passed'] else 'FAIL'} {g['name']}: {g['message']}"
                                     for g in d["gates"]]
        out += ["", "Adjacent variants:", ""] + ([f"- {n['axis']} {n['value']}: {n['state']} (Sharpe "
                                                  f"{fmt(n['sharpe'])})" for n in d["neighbours"]] or ["- none"])
        if d["pool_export"]:
            out += ["", "Pool export (copy-paste for the BRAIN UI):", "", "```", d["pool_export"], "```"]
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"


def summary_lines(rep: Mapping[str, Any]) -> list[str]:
    """A few terminal lines: the counts and each survivor's numbers. No expression, setting or field id."""
    c = rep["counts"]
    head = (f"run {rep['run_id']}: {c['survivors']} survivor(s) from {c['variants_screened']} screened variant(s) of "
            f"{c['hypotheses']} hypotheses")
    if rep["empty"]:
        return [f"{head}. {rep['reason'][0].upper()}{rep['reason'][1:]}."]
    head += (f"; {c['short_coverage']} with short held-out coverage" if c["short_coverage"] else "")
    head += (f"; {c['not_measured']} not measured yet" if c["not_measured"] else "")
    out = [head]
    for s in rep["survivors"]:
        h = s["held_out"]
        held = ("not measured yet" if h is None else
                f"held-out Sharpe {fmt(h['sharpe'])}, turnover {fmt_pct(h['turnover'])}"
                + (" (short coverage)" if h["short"] else f", {h['active_sessions']} of {h['sessions']} sessions"))
        out.append(f"  {s['rank']}. {s['hypothesis_id']}: in-sample Sharpe {fmt(s['in_sample']['sharpe'])}; {held}; "
                   f"pool {_pool_text(s['pool'])}")
    return out


# -- files ------------------------------------------------------------------------------------------------------------


def private_folder(folder: Path | str) -> Path:
    """``folder``, refused (``ValueError``) when it or a report file in it, links followed, lies inside a git
    checkout: the report is private. Writes nothing."""
    folder = Path(folder)
    refuse_inside_git((folder, folder / MARKDOWN, folder / JSON), "the report",
                      ". Use the run's records folder (the default) or another private folder.")
    return folder


def _replace(path: Path, text: str) -> None:
    """Write ``text`` to a staging file created new (exclusively: never an existing file or link), then move it over
    ``path``, so a reader sees the old file or the new one whole."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write(folder: Path | str, rep: Mapping[str, Any]) -> tuple[Path, Path]:
    """Save ``rep`` (``build``) as ``report.md`` and ``report.json`` in ``folder`` (created; refused when it is
    private_folder's to refuse), each replaced whole through a new staging file, and return their paths."""
    folder = private_folder(folder)
    md_text = render(rep)  # both texts before either file is touched
    js_text = json.dumps(rep, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    md, js = folder / MARKDOWN, folder / JSON
    _replace(js, js_text)
    _replace(md, md_text)
    return md, js


def load(folder: Path | str) -> dict:
    """The report record saved in ``folder``."""
    return json.loads((Path(folder) / JSON).read_text(encoding="utf-8"))
