"""The private report of a finished search run: ``alphalab.search.report`` and ``alab search report``.

Synthetic fixtures only: made-up citations, expressions and catalog counts, fake providers, the synthetic snapshot of
``test_snapshot`` and fake simulations (``test_run``'s on the selection window, ``test_holdout``'s on the holdout).
Every report is checked against the run's saved records read straight from ``run.db``: the shortlist (keys, order,
ranks, screens), the counts (hypotheses, attempts, variants declared, screened, failed, trials charged), the
held-out outcomes and pool entries, the run's dates and, for a run the search closed, its own report. The end-to-end
test saves a report from a synthetic ``alab search run``; the property test does so for any held-out outcomes, on a
long, a short and a gapped holdout."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from alphalab import cli as alab
from alphalab.brain.pool.registry import Pool
from alphalab.search import cli as search_cli
from alphalab.search import report
from alphalab.search.holdout import MIN_SESSIONS, freeze, measure
from alphalab.search.run_state import RunState, RunStateError
from alphalab.search.snapshot import HOLDOUT_START, SearchSnapshot
from tests.unit.search.test_holdout import (
    HOLD_DAYS,
    OUTCOMES,
    PROPERTY,
    _outcomes,
    _seed,
    copy_run,
    fake,
    held_sim,
    long_holdout,
)
from tests.unit.search.test_holdout import search as screened_run
from tests.unit.search.test_run import CARDS, SMALL, WEAK, FakeProvider, Sim, router, sharpe_of
from tests.unit.search.test_snapshot import build, load

SHORT_IDLE = len(HOLD_DAYS) - 100  # idle held-out sessions that leave 100 with positions: short coverage
CODE = re.compile(r"\b(rank|ts_[a-z_]+)\(")  # what an expression looks like in a line


@pytest.fixture(scope="module")
def base(tmp_path_factory) -> SearchSnapshot:
    """The synthetic snapshot as loaded: its holdout has a few sessions of 2024."""
    root = tmp_path_factory.mktemp("lake")
    build(root)
    return load(root)


@pytest.fixture(scope="module")
def screened(base, tmp_path_factory) -> Path:
    """``test_holdout``'s finished, screened run (one hypothesis, six eligible variants, all frozen)."""
    root = tmp_path_factory.mktemp("screened")
    screened_run(base, root)
    return root / "runs"


# -- the saved records, read straight from run.db --------------------------------------------------------------------


def checkpoints(db: Path) -> dict:
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as c:
        config, status, resumes, created, updated = c.execute(
            "SELECT config, status, resumes, created_at, updated_at FROM run").fetchone()
        row = c.execute("SELECT record FROM shortlist").fetchone()
        search = c.execute("SELECT record FROM records WHERE name='report'").fetchone()
        return {"config": json.loads(config), "status": status, "resumes": resumes, "created_at": created,
                "updated_at": updated, "trials": [r[0] for r in c.execute("SELECT status FROM trials")],
                "generations": [(r[0], json.loads(r[1])) for r in
                                c.execute("SELECT hypothesis_id, record FROM generations")],
                "shortlist": None if row is None else json.loads(row[0]),
                "holdout": {k: json.loads(v) for k, v in c.execute("SELECT trial_key, record FROM holdout")},
                "search": None if search is None else json.loads(search[0])}


def _c(x):
    """A recorded number as the report writes it: None when absent or not finite."""
    return x if x is None or math.isfinite(x) else None


def assert_agrees(rep: dict, db: Path) -> None:
    """The report says what the run's records hold."""
    cp = checkpoints(db)
    sl = cp["shortlist"]["candidates"]
    survivors, counts = rep["survivors"], rep["counts"]
    assert rep["run_id"] == cp["config"]["run_id"] and cp["status"] == "finished"
    assert (rep["started_at"], rep["finished_at"]) == (cp["created_at"], cp["updated_at"])
    # the shortlist: the frozen keys, in the frozen order, with their ranks and screens
    assert [s["trial_key"] for s in survivors] == [e["candidate"]["trial_key"] for e in sl]
    assert [s["rank"] for s in survivors] == [e["rank"] for e in sl] == list(range(1, len(sl) + 1))
    assert [s["pool_rank"] for s in survivors] == [e["pool_rank"] for e in sl]
    for s, e in zip(survivors, sl):
        c, r = e["candidate"], e["result"]
        assert (s["hypothesis_id"], s["attempt"], s["variant"]) == (c["hypothesis_id"], c["attempt"], c["variant"])
        assert s["detail"]["expression"] == c["expression"] and s["detail"]["settings"] == c["settings"]
        assert s["detail"]["checks"] == r["lines"] and s["detail"]["gates"] == e["gates"]
        assert s["in_sample"] == {k: _c(r["metrics"][k]) for k in s["in_sample"]}
        assert s["score"] == _c(e["score"]) and s["trial_count"] == e["trial_count"]
    # the counts
    trials, gens = Counter(cp["trials"]), cp["generations"]
    assert counts["hypotheses"] == len(cp["config"]["hypotheses"]) and counts["budget"] == cp["config"]["budget"]
    assert counts["hypotheses_generated"] == len({h for h, _ in gens}) and counts["attempts"] == len(gens)
    assert counts["variants_declared"] == len({c["trial_key"] for _, g in gens for c in g["candidates"]})
    assert counts["variants_screened"] == trials["done"] and counts["variants_failed"] == trials["failed"]
    assert counts["trials_charged"] == len(cp["trials"]) and counts["survivors"] == len(sl)
    assert counts["hypotheses_shortlisted"] == len({e["candidate"]["hypothesis_id"] for e in sl})
    assert counts["variants_eligible"] >= max((e["pool_rank"] for e in sl), default=0)
    assert [h["hypothesis_id"] for h in rep["hypotheses"]] == [h["hypothesis_id"] for h in cp["config"]["hypotheses"]]
    for h in rep["hypotheses"]:
        assert h["attempts"] == sum(g == h["hypothesis_id"] for g, _ in gens)
    # the held-out outcomes and pool entries
    done = cp["holdout"]
    assert counts["measured"] == sum(s["trial_key"] in done for s in survivors)
    assert counts["not_measured"] == len(survivors) - counts["measured"]
    assert counts["short_coverage"] == sum(done[s["trial_key"]]["held_out"]["coverage"] != "" for s in survivors
                                           if s["trial_key"] in done)
    for s in survivors:
        r = done.get(s["trial_key"])
        if r is None:
            assert s["held_out"] is None and s["pool"] is None
            continue
        h, m = s["held_out"], r["held_out"]["metrics"] or {}
        keys = ("first_session", "last_session", "start", "end", "sessions", "active_sessions", "coverage")
        assert {k: h[k] for k in keys} == {k: r["held_out"][k] for k in keys}
        assert (h["sharpe"], h["turnover"]) == (_c(m.get("sharpe")), _c(m.get("turnover")))
        assert h["short"] == (r["held_out"]["coverage"] != "")
        p = s["pool"]
        assert (p["pool_id"], p["admission"], p["existing"]) == (r["pool_id"], r["admission"], r["existing"])
    # the search's own report, when the search closed the run
    if cp["search"] is not None:
        hyps = cp["search"]["hypotheses"]
        assert {h["hypothesis_id"]: h["outcome"] for h in rep["hypotheses"]} == {k: v["outcome"]
                                                                                for k, v in hyps.items()}
        assert counts["variants_eligible"] == sum(v["eligible"] for v in hyps.values())
        assert [h["charged"] for h in rep["hypotheses"]] == [hyps[h["hypothesis_id"]]["charged"]
                                                             for h in rep["hypotheses"]]
        assert rep["empty"] == cp["search"]["empty"] and rep["reason"] == cp["search"]["reason"]
        assert [s["trial_key"] for s in survivors] == [s["trial_key"] for s in cp["search"]["selected"]]


def no_bad_numbers(text: str) -> None:
    words = set(re.findall(r"[a-z]+", text.lower().replace("nan handling", "")))
    assert not words & {"nan", "inf", "infinity"}


# -- alab search run, then alab search report --------------------------------------------------------------------------


class Simulator:
    """``SearchSnapshot.simulate``: ``test_run``'s ``Sim`` on the selection window; on the holdout,
    ``outcome(expr, settings)`` -> (Sharpe, idle sessions at its start) over ``HOLD_DAYS`` through endDate. The
    ``stop_at``-th call raises ``KeyboardInterrupt``."""

    def __init__(self, outcome, sharpe=sharpe_of):
        self.selection, self.outcome, self.calls, self.stop_at = Sim(sharpe=sharpe), outcome, 0, None

    def __call__(self, snapshot, expr, settings=None, universe_override=None):
        self.calls += 1
        if self.calls == self.stop_at:
            raise KeyboardInterrupt("synthetic interruption")
        s = settings if settings is not None else snapshot.settings()
        if date.fromisoformat(s.startDate) >= HOLDOUT_START:
            end = date.fromisoformat(s.endDate)
            h_sharpe, idle = self.outcome(expr, s)
            return held_sim(h_sharpe, [d for d in HOLD_DAYS if d <= end], idle, _seed(expr, s.key(), "holdout"), s)
        return self.selection(snapshot, expr, s, universe_override)


def outcome(expr, settings):
    """H1's survivor (ts_mean of returns) does well on the full holdout; H2's (ts_rank of close) is short."""
    return (1.5, 0) if "ts_mean(returns" in expr else (0.7, SHORT_IDLE)


@pytest.fixture
def env(base, tmp_path, monkeypatch):
    """``alab search run`` and ``alab search report`` on the synthetic snapshot (with a long holdout), a fake
    provider and ``Simulator``; H1 and H2 qualify, H3 never does (``test_run.ANSWERS``)."""
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    sim = Simulator(outcome)
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: sim(self, *a, **k))
    ns = SimpleNamespace(base=base, sim=sim, opened=[], snapshot=long_holdout(base), provider=FakeProvider(),
                         runs=tmp_path / "runs", pool=tmp_path / "pool")
    monkeypatch.setattr(search_cli, "open_snapshot", lambda sid, expect=None: ns.opened.append(sid) or ns.snapshot)
    monkeypatch.setattr(search_cli, "make_router", lambda names: router(ns.provider))
    cards = tmp_path / "cards.json"
    cards.write_text(json.dumps([{k: v for k, v in c.to_dict().items() if k != "trial_cap"} for c in CARDS]),
                     encoding="utf-8")
    catalog = tmp_path / "fields.csv"
    catalog.write_text("id,description,type,alphaCount\nreturns,Daily returns,MATRIX,600\n"
                       "close,Daily close,MATRIX,9000\n", encoding="utf-8")

    def search(run_id, *extra):
        code = alab._run_subcommand(["search", "run", "--runs-root", str(ns.runs), "--run-id", run_id, "--snapshot",
                                     base.snapshot_id, "--hypotheses", str(cards), "--catalog", str(catalog),
                                     "--budget", "60", "--trial-cap", "12", "--variants", "3", "--no-pool", *extra])
        ns.opened.clear()  # ``opened``: the snapshots the report commands open
        return code

    def run_report(run_id, *extra):
        return alab._run_subcommand(["search", "report", "--runs-root", str(ns.runs), "--pool-root", str(ns.pool),
                                     "--run-id", run_id, *extra])

    ns.search, ns.report = search, run_report
    ns.db = lambda run_id: ns.runs / run_id / "run.db"
    return ns


def test_an_end_to_end_report_agrees_with_the_saved_checkpoints(env, capsys):
    assert env.search("e2e") == 0
    capsys.readouterr()
    assert env.report("e2e") == 0
    out = capsys.readouterr().out
    folder = env.runs / "e2e"  # beside the run's records by default
    rep = report.load(folder)
    assert_agrees(rep, env.db("e2e"))
    # what this synthetic run found: H1 and H2 survive, H3 does not; H2 is short on the holdout
    assert [s["hypothesis_id"] for s in rep["survivors"]] == ["H1", "H2"] and not rep["empty"]
    assert [h["outcome"] for h in rep["hypotheses"]] == ["qualified", "qualified", "revisions_used"]
    c = rep["counts"]
    assert (c["hypotheses"], c["trials_charged"], c["variants_screened"], c["survivors"]) == (3, 21, 21, 2)
    assert (c["measured"], c["short_coverage"], c["not_measured"]) == (2, 1, 0)
    h1, h2 = (s["held_out"] for s in rep["survivors"])
    assert (h1["short"], h1["active_sessions"], h1["sessions"]) == (False, len(HOLD_DAYS), len(HOLD_DAYS))
    assert (h1["start"], h1["end"]) == (HOLD_DAYS[0].isoformat(), HOLD_DAYS[-1].isoformat())
    assert h2["short"] and h2["active_sessions"] == 100 and h2["coverage"].startswith("insufficient coverage")
    assert rep["holdout"]["sessions"] == len(HOLD_DAYS) and env.opened == [env.snapshot.snapshot_id]
    pool = Pool(env.pool)
    for s in rep["survivors"]:
        e = pool.get(s["pool"]["pool_id"])
        assert e.status == s["pool"]["status"] and e.card_id == f"e2e/{s['hypothesis_id']}"
        assert s["detail"]["pool_export"].startswith(f"{e.pool_id}  score ")
    # the Markdown: the summary first, short coverage said plainly, the private detail last
    md = (folder / report.MARKDOWN).read_text(encoding="utf-8")
    no_bad_numbers(md)
    assert md.startswith("# Search report: run e2e\n\nPRIVATE:")
    assert "**Survivors:** 2, best first" in md and "**Short held-out coverage: 1 of 2**" in md
    assert md.count("**short**: insufficient coverage: positions on 100 of") == 2  # the table and the detail
    assert md.index("| 1 | H1 |") < md.index("| 2 | H2 |") < md.index("## Hypotheses") < md.index("## Details")
    assert "| H3 | revisions_used | 4 |" in md
    for s in rep["survivors"]:
        assert f"```\n{s['detail']['expression']}\n```" in md and f"alab pool show {s['pool']['pool_id']}" in md
        assert all(ln["message"] in md for ln in s["detail"]["checks"])
    assert md.index(rep["survivors"][0]["detail"]["expression"]) > md.index("## Details (private)")
    # the terminal gets the counts and numbers, no expression
    assert "run e2e: 2 survivor(s) from 21 screened variant(s) of 3 hypotheses; 1 with short held-out coverage" in out
    assert "measuring 2 shortlist entries on the holdout" in out and "report written (PRIVATE)" in out
    assert not CODE.search(out)
    # on demand again: nothing is measured twice and the report is the same
    calls = env.sim.calls
    assert env.report("e2e") == 0
    again = report.load(folder)
    assert env.sim.calls == calls and env.opened == [env.snapshot.snapshot_id]
    assert {**again, "written_at": None} == {**rep, "written_at": None}


def test_zero_survivors_are_explicit_and_nothing_is_measured(env, capsys):
    env.sim.selection.sharpe = lambda expr: WEAK  # every candidate fails the ladder
    assert env.search("none") == 0
    capsys.readouterr()
    calls = env.sim.calls
    assert env.report("none") == 0
    out = capsys.readouterr().out
    rep = report.load(env.runs / "none")
    assert_agrees(rep, env.db("none"))
    assert rep["empty"] and rep["survivors"] == [] and rep["holdout"] is None
    assert rep["reason"].startswith("no candidate passed every check and gate: 21 of 21 declared candidate(s) "
                                    "screened; first failures: ladder 21")
    assert env.sim.calls == calls and env.opened == []  # no snapshot opened, nothing simulated
    md = (env.runs / "none" / report.MARKDOWN).read_text(encoding="utf-8")
    assert "- **Survivors: none.** No candidate passed every check and gate: 21 of 21" in md
    assert "## Survivors" not in md and "## Details" not in md and "| H1 | revisions_used |" in md
    assert "run none: 0 survivor(s) from 21 screened variant(s) of 3 hypotheses. No candidate passed" in out
    assert not Pool(env.pool).members({"candidate", "pooled", "rejected"})


def test_a_short_holdout_and_a_holdout_without_runs_are_said_plainly(env):
    assert env.search("short") == 0
    env.snapshot = env.base  # the synthetic snapshot's own holdout: a few weeks of 2024
    assert env.report("short") == 0
    rep = report.load(env.runs / "short")
    assert_agrees(rep, env.db("short"))
    n = rep["holdout"]["sessions"]
    assert n < MIN_SESSIONS and all(s["held_out"]["short"] for s in rep["survivors"])
    md = (env.runs / "short" / report.MARKDOWN).read_text(encoding="utf-8")
    assert f"**The holdout is short:** {n} sessions, fewer than the {MIN_SESSIONS}" in md
    assert "**Short held-out coverage: 2 of 2**" in md
    # a holdout without the returns: H1 reads them and gets no held-out run, H2 reads close and does
    assert env.search("gaps") == 0
    env.snapshot = replace(long_holdout(env.base), holdout_gaps={"returns": "no year file for 2024"})
    assert env.report("gaps", "--pool-root", str(env.pool.parent / "other-pool")) == 0
    rep = report.load(env.runs / "gaps")
    assert_agrees(rep, env.db("gaps"))
    h1, h2 = (s["held_out"] for s in rep["survivors"])
    assert h1["short"] and h1["sharpe"] is None and h1["sessions"] == 0
    assert h1["coverage"] == "no held-out run: the holdout lacks returns (no year file for 2024)"
    assert (h2["sessions"], h2["active_sessions"]) == (len(HOLD_DAYS), 100) and h2["sharpe"] is not None
    md = (env.runs / "gaps" / report.MARKDOWN).read_text(encoding="utf-8")
    no_bad_numbers(md)
    assert "| 1 | H1 | 0 / 0 | 3.01 | n/a | n/a | **short**: no held-out run: the holdout lacks returns" in md
    assert "**Short held-out coverage: 2 of 2**" in md and "no survivor could be run on it" not in md
    assert "Local OS 2024–: no held-out run" in md  # H1's copy-paste block, from the pool export


def test_no_measure_reports_what_is_recorded_and_a_later_report_measures_the_rest(env, capsys):
    assert env.search("later") == 0
    calls = env.sim.calls
    assert env.report("later", "--no-measure") == 0
    rep = report.load(env.runs / "later")
    assert_agrees(rep, env.db("later"))
    assert env.sim.calls == calls and env.opened == []
    assert rep["counts"]["not_measured"] == 2 and all(s["held_out"] is None for s in rep["survivors"])
    md = (env.runs / "later" / report.MARKDOWN).read_text(encoding="utf-8")
    assert "**Not measured yet: 2** survivor(s)" in md and "- **Holdout:** not measured yet." in md
    assert md.count("not measured yet") >= 4
    assert "2 not measured yet" in capsys.readouterr().out
    assert env.report("later") == 0
    rep = report.load(env.runs / "later")
    assert_agrees(rep, env.db("later"))
    assert rep["counts"]["not_measured"] == 0 and rep["counts"]["measured"] == 2


def test_a_run_that_is_not_finished_is_refused_and_left_as_it_was(env, capsys):
    env.provider = FakeProvider(fail_from=3)
    assert env.search("open") == search_cli.EXIT_STOPPED
    before = checkpoints(env.db("open"))
    assert before["status"] == "stopped"
    capsys.readouterr()
    assert env.report("open") == search_cli.EXIT_REFUSED
    assert "refused: run open is stopped; finish it first with alab search run --run-id open --resume" in \
        capsys.readouterr().out
    after = checkpoints(env.db("open"))
    assert (after["status"], after["resumes"], after["updated_at"]) == ("stopped", before["resumes"],
                                                                       before["updated_at"])
    assert not (env.runs / "open" / report.MARKDOWN).exists()
    assert env.report("missing") == search_cli.EXIT_REFUSED
    assert "refused: no run missing under" in capsys.readouterr().out
    with pytest.raises(RunStateError, match="is running"):
        report.build(RunState.resume("open", env.runs))  # reopening it marks it running; build refuses that too


def test_an_output_folder_inside_a_git_checkout_is_refused_before_anything_is_measured(env, capsys):
    assert env.search("public") == 0
    capsys.readouterr()
    calls = env.sim.calls
    inside = Path(__file__).resolve().parents[3] / "eng259-report-must-not-exist"
    assert env.report("public", "--out", str(inside)) == search_cli.EXIT_REFUSED
    assert "refused: the report is private" in capsys.readouterr().out
    assert not inside.exists() and env.sim.calls == calls and checkpoints(env.db("public"))["holdout"] == {}
    with pytest.raises(ValueError, match="the report is private"):
        report.write(inside, {})


def test_an_interrupted_report_keeps_what_it_measured_and_the_same_command_finishes(env, capsys):
    assert env.search("ctrl-c") == 0
    env.sim.stop_at = env.sim.calls + 3  # the second entry's selection rerun
    capsys.readouterr()
    assert env.report("ctrl-c") == search_cli.EXIT_INTERRUPTED
    assert "interrupted: the held-out outcomes recorded so far are kept" in capsys.readouterr().out
    assert len(checkpoints(env.db("ctrl-c"))["holdout"]) == 1 and not (env.runs / "ctrl-c" / report.MARKDOWN).exists()
    assert env.report("ctrl-c") == 0
    rep = report.load(env.runs / "ctrl-c")
    assert_agrees(rep, env.db("ctrl-c"))
    assert rep["counts"]["measured"] == 2


# -- any held-out outcomes ----------------------------------------------------------------------------------------------

MODES = ("long", "short", "gaps")


@PROPERTY
@given(draws=OUTCOMES, mode=st.sampled_from(MODES))
@example(draws=[(1.0, 0)] * 6, mode="long")
@example(draws=[(0.0, len(HOLD_DAYS) - 1)] * 6, mode="short")  # no position at all: Sharpe not finite
def test_the_report_agrees_with_the_records_whatever_the_held_out_outcomes(base, screened, draws, mode):
    """Measured on any outcomes, on a long, a short or a gapped holdout: the report's survivors are the frozen
    shortlist in its order, its counts and held-out numbers are the records', short coverage is marked exactly where
    it is, and no number prints as nan or inf."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root = Path(tmp)
        state = copy_run(base, screened, root)
        frozen = freeze(state)
        hold = {"long": long_holdout(base), "short": base,
                "gaps": replace(long_holdout(base), holdout_gaps={"returns": "no year file for 2024"})}[mode]
        mp.setattr(SearchSnapshot, "simulate", fake(_outcomes(state, draws)))
        pool = Pool(root / "pool")
        out = measure(state, hold, pool)
        rep = report.build(state, pool)
        md, _ = report.write(root / "report", rep)
        assert report.load(root / "report") == rep
        assert_agrees(rep, state.path)
        assert [s["trial_key"] for s in rep["survivors"]] == list(frozen.keys) == [r.trial_key for r in out]
        short = [not r.held_out.sufficient for r in out]
        assert [s["held_out"]["short"] for s in rep["survivors"]] == short
        assert short == [r.held_out.active_sessions < MIN_SESSIONS for r in out]
        text = md.read_text(encoding="utf-8")
        no_bad_numbers(text)
        assert text.count("**short**: ") == 2 * sum(short)
        assert (f"**Short held-out coverage: {sum(short)} of 6**" in text) == any(short)
        assert ("**The holdout is short:**" in text) == (mode == "short")
        assert ("no survivor could be run on it" in text) == (mode == "gaps")
