"""The private report of a finished search run: ``alphalab.search.report`` and ``alab search report``.

Synthetic fixtures only: made-up citations, expressions and catalog counts, fake providers, the synthetic snapshot of
``test_snapshot`` and fake simulations (``test_run``'s on the selection window, ``test_holdout``'s on the holdout).
Every report is checked against the run's saved records read straight from ``run.db``: the shortlist (keys, order,
ranks, screens), the counts (hypotheses, attempts, variants declared, screened, failed, trials charged), the
held-out outcomes and pool entries, the run's dates and, for a run the search closed, its own report. The end-to-end
test saves a report from a synthetic ``alab search run``; the property test does so for any held-out outcomes, on a
long, a short and a gapped holdout.

Review 1 on PR #94 added: pool ids read and written only in the pool the run was measured into, whatever the
collisions and wherever a measure was interrupted (a property); every place the pool writes, links followed, checked
before the pool is opened, and a report alone never writing to the pool; the report staged in new files; and the
finish time kept at the first close, however often the run is closed again (a property)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import re
import shutil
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
from alphalab.brain.pool.registry import Pool, dedup_key
from alphalab.search import cli as search_cli
from alphalab.search import holdout as holdout_module
from alphalab.search import report
from alphalab.search import run_state as rs
from alphalab.search.holdout import MIN_SESSIONS, check_pool, freeze, measure
from alphalab.search.run_state import IncompatibleCheckpoint, RunState, RunStateError
from alphalab.search.snapshot import HOLDOUT_START, SearchSnapshot
from tests.unit.search.test_holdout import (
    ALL,
    HOLD_DAYS,
    OUTCOMES,
    PROPERTY,
    _config,
    _foreign,
    _outcomes,
    _pool_rows,
    _seed,
    copy_run,
    fake,
    held_sim,
    long_holdout,
    no_sim,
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
        config, status, resumes, created, updated, finished = c.execute(
            "SELECT config, status, resumes, created_at, updated_at, finished_at FROM run").fetchone()
        row = c.execute("SELECT record FROM shortlist").fetchone()
        search = c.execute("SELECT record FROM records WHERE name='report'").fetchone()
        return {"config": json.loads(config), "status": status, "resumes": resumes, "created_at": created,
                "updated_at": updated, "finished_at": finished,
                "trials": [r[0] for r in c.execute("SELECT status FROM trials")],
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
    assert (rep["started_at"], rep["finished_at"]) == (cp["created_at"], cp["finished_at"]) and rep["finished_at_exact"]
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


def files(root: Path) -> dict:
    """Every file under ``root`` with its bytes and modification time: what a read leaves as it was."""
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()}


def unrelated(pool: Pool, snapshot: SearchSnapshot, n: int) -> None:
    """``n`` pool entries of alphas no search run here proposes, so the pool's ids collide with another pool's."""
    for i in range(n):
        alpha = SimpleNamespace(expression=f"rank(ts_delta(close, {i + 2}))", settings=snapshot.settings())
        _foreign(pool, alpha, "pooled", "same", False)


def link(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as e:  # Windows without the right to create links
        pytest.skip(f"cannot create a link here: {e}")


GIT_CHECKOUT = Path(__file__).resolve().parents[3]  # this repo: a folder inside it is public


# -- alab search run, then alab search report --------------------------------------------------------------------------


class Simulator:
    """``SearchSnapshot.simulate``: ``test_run``'s ``Sim`` on the selection window; on the holdout,
    ``outcome(expr, settings)`` -> (Sharpe, idle sessions at its start) over ``HOLD_DAYS`` through endDate. The
    ``stop_at``-th call raises ``KeyboardInterrupt``."""

    def __init__(self, outcome, sharpe=sharpe_of):
        self.selection, self.outcome, self.calls, self.stop_at = Sim(sharpe=sharpe), outcome, 0, None

    def __call__(self, snapshot, expr, settings=None, universe_override=None, keep_weights=True):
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


# -- review 1 on PR #94 ---------------------------------------------------------------------------------------------------


def test_a_report_reads_pool_entries_only_from_the_pool_the_run_was_measured_into(env, capsys):
    """Finding 1: pool ids are pool-local. Another pool holding other alphas under the same ids is refused, with or
    without ``--no-measure`` and when an interrupted measure is continued, before anything in it is read or
    written; so is a pool folder that holds no pool."""
    other = env.pool.parent / "other-pool"
    unrelated(Pool(other), env.base, 1)  # shifts its ids: P000001 is an unrelated alpha there
    assert env.search("other") == 0 and env.report("other", "--pool-root", str(other)) == 0
    assert env.search("mine") == 0 and env.report("mine") == 0
    rep = report.load(env.runs / "mine")
    theirs = {e.pool_id: e for e in Pool(other).members(ALL)}
    for s in rep["survivors"]:  # the same ids, another alpha behind each
        e = theirs[s["pool"]["pool_id"]]
        assert e.expression != s["detail"]["expression"] or e.settings.to_brain() != s["detail"]["settings"]
    md = (env.runs / "mine" / report.MARKDOWN).read_bytes()
    before, calls = files(other), env.sim.calls
    capsys.readouterr()
    for extra in (("--no-measure",), ()):
        assert env.report("mine", "--pool-root", str(other), *extra) == search_cli.EXIT_REFUSED
        out = capsys.readouterr().out
        assert "refused: run mine is measured into the factor pool" in out and "--pool-root" in out
    assert files(other) == before and env.sim.calls == calls
    assert (env.runs / "mine" / report.MARKDOWN).read_bytes() == md
    nowhere = env.pool.parent / "no-pool"
    assert env.report("mine", "--no-measure", "--pool-root", str(nowhere)) == search_cli.EXIT_REFUSED
    assert "refused: no factor pool at" in capsys.readouterr().out and not nowhere.exists()
    # a measure interrupted after its first entry, continued with the other pool, then with its own
    assert env.search("cut") == 0
    env.sim.stop_at = env.sim.calls + 3  # the second entry's selection rerun
    assert env.report("cut") == search_cli.EXIT_INTERRUPTED
    env.sim.stop_at, calls, before = None, env.sim.calls, files(other)
    env.opened.clear()
    saved = checkpoints(env.db("cut"))["holdout"]
    assert len(saved) == 1
    assert env.report("cut", "--pool-root", str(other)) == search_cli.EXIT_REFUSED
    assert "refused: run cut is measured into the factor pool" in capsys.readouterr().out
    assert files(other) == before and env.sim.calls == calls and env.opened == []
    assert checkpoints(env.db("cut"))["holdout"] == saved and not (env.runs / "cut" / report.MARKDOWN).exists()
    assert env.report("cut") == 0
    rep = report.load(env.runs / "cut")
    assert_agrees(rep, env.db("cut"))
    pool = Pool(env.pool, readonly=True)
    for s in rep["survivors"]:
        e = pool.get(s["pool"]["pool_id"])
        assert (e.expression, e.settings.to_brain()) == (s["detail"]["expression"], s["detail"]["settings"])


@pytest.mark.parametrize("mode", ["measure", "report only"])
def test_a_pool_inside_a_git_checkout_is_refused_before_it_is_opened(env, capsys, mode):
    """Finding 2: the pool's places are checked before the pool is opened or created, whether the report measures
    or only reads what was measured."""
    assert env.search("public") == 0
    if mode == "report only":
        assert env.report("public") == 0
    calls, saved = env.sim.calls, checkpoints(env.db("public"))["holdout"]
    inside = GIT_CHECKOUT / "eng259-pool-must-not-exist"
    capsys.readouterr()
    extra = ("--no-measure",) if mode == "report only" else ()
    assert env.report("public", "--pool-root", str(inside), *extra) == search_cli.EXIT_REFUSED
    assert "refused: the pool is private" in capsys.readouterr().out
    assert not inside.exists() and env.sim.calls == calls and checkpoints(env.db("public"))["holdout"] == saved


def test_a_link_from_the_pool_into_a_git_checkout_is_refused(env, tmp_path, capsys):
    """Finding 2: the places the pool writes are checked with their links followed: a PnL folder that leads into a
    git checkout (measuring), and a PnL file that does (a report alone)."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pnl").mkdir()
    linked = tmp_path / "linked-pool"
    linked.mkdir()
    link(linked / "pnl", repo / "pnl")
    assert env.search("link") == 0
    calls = env.sim.calls
    capsys.readouterr()
    assert env.report("link", "--pool-root", str(linked)) == search_cli.EXIT_REFUSED
    out = capsys.readouterr().out
    assert "refused: the pool is private" in out and "it leads to" in out
    assert list((repo / "pnl").iterdir()) == [] and not (linked / "pool.db").exists() and env.sim.calls == calls
    assert checkpoints(env.db("link"))["holdout"] == {}
    assert env.report("link") == 0  # into its own pool
    link(env.pool / "pnl" / "P999999_IS.parquet", repo / "x.parquet")
    capsys.readouterr()
    assert env.report("link", "--no-measure") == search_cli.EXIT_REFUSED
    assert "refused: the pool is private" in capsys.readouterr().out and not (repo / "x.parquet").exists()


def test_a_report_alone_never_writes_to_the_pool(env, monkeypatch):
    """Finding 2: a report that measures nothing (everything measured, with or without ``--no-measure``, or
    ``--no-measure`` with entries left) opens the pool read-only only: its files, their times and the folder's
    listing stay as they were. Reopening a pool for writing changes no bytes when it has nothing to add, so every
    open's mode is recorded too."""
    modes: list[bool] = []
    init = Pool.__init__

    def spy(self, *a, readonly=False, **k):
        modes.append(readonly)
        init(self, *a, readonly=readonly, **k)

    monkeypatch.setattr(Pool, "__init__", spy)
    state = lambda: (files(env.pool), sorted(p.relative_to(env.pool) for p in env.pool.rglob("*")))  # noqa: E731
    assert env.search("ro") == 0 and env.report("ro") == 0
    assert False in modes  # measuring opens it for writing
    with closing(sqlite3.connect(env.pool / "pool.db")) as c:  # review 2: a pool kept in WAL mode
        assert c.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    before = state()
    for extra in (("--no-measure",), ()):
        modes.clear()
        assert env.report("ro", *extra) == 0
        assert modes and all(modes) and state() == before
    # measured in part (interrupted after the first entry), then reported without measuring the rest
    assert env.search("part") == 0
    env.sim.stop_at = env.sim.calls + 3  # the second entry's selection rerun
    assert env.report("part") == search_cli.EXIT_INTERRUPTED
    env.sim.stop_at, before, calls = None, state(), env.sim.calls
    modes.clear()
    assert env.report("part", "--no-measure") == 0
    assert modes and all(modes) and state() == before and env.sim.calls == calls
    assert report.load(env.runs / "part")["counts"]["not_measured"] > 0
    with pytest.raises(ValueError, match="open read-only"):
        measure(RunState.resume("ro", env.runs), env.snapshot, Pool(env.pool, readonly=True))


def tree(root: Path) -> dict:
    """Every path under ``root``, links not followed: a file's bytes or a link's target, and its modification time."""
    out = {}
    for d, dirs, names in os.walk(root):
        for n in dirs + names:
            p = Path(d) / n
            body = os.readlink(p) if p.is_symlink() else p.read_bytes() if p.is_file() else None
            out[p.relative_to(root).as_posix()] = (body, p.lstat().st_mtime_ns)
    return out


def make_legacy_wal(db: Path) -> None:
    """``run.db`` as written before ``finished_at`` existed, kept in WAL mode: opening it at all shows (reading gives
    it side files, reopening upgrades it)."""
    with closing(sqlite3.connect(db)) as c:
        c.execute("ALTER TABLE run DROP COLUMN finished_at")
        assert c.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"


RUN_FILES = ("run.db", "run.db-journal", "run.db-wal", "run.db-shm")
WRITE_PLACES = ("pool.db", "pool.db-journal", "pool.db-wal", "pool.db-shm", "pnl", "pnl/P000001_IS.parquet",
                "pnl/P000002_OS.parquet", "report.md", "report.json", *RUN_FILES)


@pytest.mark.parametrize("mode", ["measure", "report only"])
@pytest.mark.parametrize("place", WRITE_PLACES)
def test_every_place_the_command_writes_is_refused_when_it_leads_into_a_git_checkout(env, tmp_path, capsys,
                                                                                    monkeypatch, place, mode):
    """Reviews 2 and 3, every case: each place the command writes (the pool's database, its SQLite side files, the
    PnL folder and files, both report files, the run's ``run.db`` and its side files), made a link into a git
    checkout (to what was there, moved into the checkout, or to nothing yet), for a report that measures and one
    that only reads: refused before the run's records, the pool or a snapshot is opened or anything simulated, and
    nothing in the checkout, the pool or the run's folder changes. The run's ``run.db`` is an older one kept in WAL
    mode, so opening it at all would show: reading gives it side files, reopening upgrades it."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    assert env.search("w") == 0
    if mode == "report only":
        assert env.report("w") == 0  # everything measured: what follows only reads
    run = env.runs / "w"
    make_legacy_wal(run / "run.db")
    path = (run if place.startswith(("report", "run.db")) else env.pool) / place
    target = repo / place.replace("/", "-")
    if path.exists():
        path.rename(target)  # what was there now lives in the checkout
    path.parent.mkdir(parents=True, exist_ok=True)
    link(path, target)
    opens: list[bool] = []
    init = Pool.__init__
    monkeypatch.setattr(Pool, "__init__", lambda self, *a, **k: opens.append(True) or init(self, *a, **k))
    seen, calls = (tree(repo), tree(env.pool), tree(run)), env.sim.calls
    env.opened.clear()
    capsys.readouterr()
    for extra in ((), ("--no-measure",)) if mode == "report only" else ((),):
        assert env.report("w", *extra) == search_cli.EXIT_REFUSED
        out = capsys.readouterr().out
        assert "refused: the " in out and "is private" in out
    assert opens == [] and env.opened == [] and env.sim.calls == calls
    assert (tree(repo), tree(env.pool), tree(run)) == seen


@pytest.mark.parametrize("place", RUN_FILES)
def test_the_run_records_are_checked_before_run_db_is_opened(base, screened, tmp_path, place):
    """Review 3: ``run.db`` or a side file of it linked into a git checkout is refused by every way into a run's
    records (``open``, which ``alab search run`` uses, ``resume`` and ``recorded_status``) before ``run.db`` is
    opened, even to read it: an older ``run.db`` in WAL mode, which opening would upgrade or give side files, stays
    as it was."""
    state = copy_run(base, screened, tmp_path)
    run_id, runs, run = state.config.run_id, tmp_path / "runs", state.path.parent
    make_legacy_wal(state.path)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    path, target = run / place, repo / place
    if path.exists():
        path.rename(target)
    link(path, target)
    seen = tree(repo), tree(run)
    for way in (lambda: RunState.open(_config(base), root=runs), lambda: RunState.resume(run_id, runs),
                lambda: RunState.recorded_status(run_id, runs)):
        with pytest.raises(ValueError, match="the run record is private; .* is inside the git checkout"):
            way()
        assert (tree(repo), tree(run)) == seen


@pytest.mark.parametrize("mode", ["report only", "continue measuring"])
@pytest.mark.parametrize("where", ["git checkout", "pool"])
def test_the_read_only_pool_copy_never_goes_into_a_git_checkout_or_the_pool(env, tmp_path, capsys, monkeypatch,
                                                                           where, mode):
    """Review 3: with the temporary folder set to a git checkout or to the pool, a command that reads the pool (a
    report alone, or continuing an interrupted measure, which first checks the pool it was measured into) is
    refused before anything is copied, measured or written: nothing appears in the checkout or the pool, and the
    run's records stay as they were. Review 4: the run's ``run.db`` is an older one in WAL mode, so the folder is
    checked before the run is read or reopened (which would upgrade it)."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    assert env.search("t") == 0
    if mode == "report only":
        assert env.report("t") == 0
    else:
        env.sim.stop_at = env.sim.calls + 3  # the second entry's selection rerun
        assert env.report("t") == search_cli.EXIT_INTERRUPTED
        env.sim.stop_at = None
    run = env.runs / "t"
    make_legacy_wal(run / "run.db")
    monkeypatch.setattr(tempfile, "tempdir", str(repo if where == "git checkout" else env.pool))
    seen, calls = (tree(repo), tree(env.pool), tree(run)), env.sim.calls
    capsys.readouterr()
    for extra in ((), ("--no-measure",)):
        assert env.report("t", *extra) == search_cli.EXIT_REFUSED
        out = capsys.readouterr().out
        assert ("is private" if where == "git checkout" else "would go inside the pool") in out
    assert (tree(repo), tree(env.pool), tree(run)) == seen and env.sim.calls == calls


def test_a_report_that_needs_no_pool_runs_without_the_lake(env, capsys, monkeypatch):
    """Review 4: without ``--pool-root`` and with no lake set up (no ``LOCAL_STORAGE_PATH``), a report that needs
    no pool (nothing measured yet and ``--no-measure``, or no survivor to measure) is written, and one that needs
    the pool is refused for it before anything is measured, its records kept."""
    import alphalab.lake.client as lake

    def report_without_lake(run_id, *extra):
        return alab._run_subcommand(["search", "report", "--runs-root", str(env.runs), "--run-id", run_id, *extra])

    assert env.search("bare") == 0
    env.sim.selection.sharpe = lambda expr: WEAK  # every candidate fails the ladder
    assert env.search("none") == 0
    monkeypatch.delenv("LOCAL_STORAGE_PATH", raising=False)
    monkeypatch.setattr(lake, "load_dotenv", lambda *a, **k: False)  # no .env supplies it either
    calls = env.sim.calls
    capsys.readouterr()
    for run_id, extra in (("bare", ("--no-measure",)), ("none", ())):
        assert report_without_lake(run_id, *extra) == 0, capsys.readouterr().out
        rep = report.load(env.runs / run_id)
        assert rep["holdout"] is None and rep["empty"] == (run_id == "none")
    before = files(env.runs / "bare")
    capsys.readouterr()
    assert report_without_lake("bare") == search_cli.EXIT_REFUSED  # measuring needs the pool
    assert "LOCAL_STORAGE_PATH" in capsys.readouterr().out
    assert files(env.runs / "bare") == before and env.sim.calls == calls and env.opened == []


def with_lake(mp: pytest.MonkeyPatch, store: Path):
    """The lake set up at ``store`` (``LOCAL_STORAGE_PATH``), with no ``.env`` and no S3 session behind it."""
    import alphalab.lake.client as lake

    mp.setenv("LOCAL_STORAGE_PATH", str(store))
    mp.setattr(lake, "load_dotenv", lambda *a, **k: False)  # no .env changes the setting
    mp.setattr(lake.boto3, "Session", lambda **k: SimpleNamespace(client=lambda *a, **kw: None))
    return lake


REPORT_MODES = [(), ("--no-measure",)]


@pytest.mark.parametrize("mode", REPORT_MODES, ids=["measure", "report only"])
def test_a_lake_pool_linked_out_of_the_mirror_is_refused_before_the_run_is_opened(env, tmp_path, capsys, monkeypatch,
                                                                                 mode):
    """Review 5, the case found: with the lake set up, no ``--pool-root`` and the pool's folder a link to a private
    folder outside the mirror, the report is refused, measuring or not, before the run is read: an older ``run.db``
    in WAL mode stays as it was and no report is written."""
    store = tmp_path / "store"
    with_lake(monkeypatch, store)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (store / "lake" / "alphalab").mkdir(parents=True)
    link(store / "lake" / "alphalab" / "pool", elsewhere)
    assert env.search("lost") == 0
    run = env.runs / "lost"
    make_legacy_wal(run / "run.db")
    seen, calls = tree(run), env.sim.calls
    env.opened.clear()
    capsys.readouterr()
    code = alab._run_subcommand(["search", "report", "--runs-root", str(env.runs), "--run-id", "lost", *mode])
    out = capsys.readouterr().out
    assert code == search_cli.EXIT_REFUSED and "escapes mirror root" in out, out
    assert tree(run) == seen and env.sim.calls == calls and env.opened == []
    assert not (run / report.MARKDOWN).exists() and not (run / report.JSON).exists()


class _OddValueError(ValueError):
    """A validation error of a kind the command has never seen."""


LOOKUP_ERRORS = st.builds(lambda kind, text: kind(text), st.sampled_from([ValueError, UnicodeError, _OddValueError]),
                          st.text(st.characters(categories=("L", "N", "P", "S", "Zs")), min_size=1, max_size=40))


@PROPERTY
@given(error=LOOKUP_ERRORS, source=st.sampled_from(["lake setup", "pool lookup"]), mode=st.sampled_from(REPORT_MODES))
@example(error=ValueError("key escapes mirror root"), source="pool lookup", mode=("--no-measure",))  # review 5
@example(error=ValueError("bad endpoint"), source="lake setup", mode=())
def test_any_other_error_finding_the_lake_pool_refuses_before_the_run_is_read(base, screened, error, source, mode):
    """Review 5, the whole class: with no ``--pool-root``, only a missing ``LOCAL_STORAGE_PATH`` means "no pool
    known". Any other validation error, of any kind and text, raised while setting up the lake or finding the pool's
    folder in it, refuses the report, measuring or not, with that error, before the run's status is read, the run is
    reopened or its shortlist frozen: the run's folder stays as it was and no report is written."""
    reached: list[str] = []

    def forbidden(name):
        def call(*a, **k):
            reached.append(name)
            raise AssertionError(f"{name} reached after the pool lookup failed")
        return call

    def fail(*a, **k):
        raise error

    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root = Path(tmp)
        state = copy_run(base, screened, root)
        run = state.path.parent
        lake = with_lake(mp, root / "store")
        mp.setattr(lake.LakeClient, "__init__" if source == "lake setup" else "local_path", fail)
        mp.setattr(RunState, "recorded_status", forbidden("recorded_status"))
        mp.setattr(RunState, "resume", forbidden("resume"))
        mp.setattr(holdout_module, "freeze", forbidden("freeze"))
        seen = tree(run)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = alab._run_subcommand(["search", "report", "--runs-root", str(root / "runs"),
                                         "--run-id", state.config.run_id, *mode])
        assert reached == [] and code == search_cli.EXIT_REFUSED
        assert f"refused: {error}" in out.getvalue()
        assert tree(run) == seen and not (run / report.MARKDOWN).exists() and not (run / report.JSON).exists()


def test_the_report_is_staged_in_new_files(env, tmp_path, monkeypatch):
    """Finding 2: the report goes through staging files created new, never through a file or link already there,
    and a failed write leaves the previous report whole and no staging file behind."""
    assert env.search("stage") == 0 and env.report("stage", "--no-measure") == 0
    folder = env.runs / "stage"
    rep = report.build(RunState.resume("stage", env.runs))
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    planted = [folder / f".{report.MARKDOWN}.tmp", folder / f".{report.JSON}.tmp"]  # where the first version staged
    link(planted[0], outside)
    planted[1].write_text("keep", encoding="utf-8")
    report.write(folder, rep)
    assert outside.read_text(encoding="utf-8") == planted[1].read_text(encoding="utf-8") == "keep"
    assert sorted(folder.glob(".report*")) == sorted(planted) and report.load(folder) == rep
    old = {n: (folder / n).read_bytes() for n in (report.MARKDOWN, report.JSON)}

    def full(*a, **k):
        raise OSError("disk full")

    with monkeypatch.context() as mp, pytest.raises(OSError, match="disk full"):
        mp.setattr(report.os, "replace", full)
        report.write(folder, {**rep, "written_at": "2030-01-01T00:00:00+00:00"})
    assert {n: (folder / n).read_bytes() for n in old} == old and sorted(folder.glob(".report*")) == sorted(planted)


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


# -- review 1 on PR #94: properties -------------------------------------------------------------------------------------


@PROPERTY
@given(stop=st.integers(0, 6), foreign=st.integers(1, 6), older=st.integers(0, 6), draws=OUTCOMES)
@example(stop=6, foreign=1, older=6, draws=[(1.0, 0)] * 6)  # review 1: measured, then reported with a colliding pool
@example(stop=1, foreign=3, older=1, draws=[(1.0, 0)] * 6)  # interrupted after the first entry, continued elsewhere
@example(stop=0, foreign=1, older=0, draws=[(1.0, 0)] * 6)  # bound, the first pool write done, nothing recorded
@example(stop=1, foreign=1, older=0, draws=[(1.0, 0)] * 6)  # review 2: a backup from before the first entry
@example(stop=3, foreign=1, older=2, draws=[(1.0, 0)] * 6)  # a backup one recorded entry short
@example(stop=3, foreign=1, older=4, draws=[(1.0, 0)] * 6)  # a backup holding the unrecorded entry too
def test_pool_ids_are_read_and_written_only_in_the_pool_the_run_was_measured_into(base, screened, stop, foreign,
                                                                                 older, draws):
    """Measured into one pool up to any point (``stop`` outcomes recorded, the next entry written to the pool but
    not recorded), beside another pool holding ``foreign`` other alphas under colliding ids, and a backup of the
    run's pool (same identity) taken at any point of the measure: continuing the measure or building the report
    with the other pool, or with a backup that lacks a recorded entry, is refused before anything in it is read or
    written, and the run's records and both pools stay as they were; a backup holding every recorded entry gives
    the same report as the pool. Continuing with the run's own pool ends with the outcomes of a measure never
    stopped, and the report pairs each survivor with its own alpha's entry, status and copy-paste block, whether
    the pool is open read-only or not."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        root, hold = Path(tmp), long_holdout(base)
        ref = copy_run(base, screened, root / "ref")
        freeze(ref)
        mp.setattr(SearchSnapshot, "simulate", fake(_outcomes(ref, draws)))
        want = [r.to_dict() for r in measure(ref, hold, Pool(root / "ref" / "pool"))]

        state = copy_run(base, screened, root / "run")
        freeze(state)
        mine = Pool(root / "run" / "pool")
        recorded, copies = [0], []

        def backup() -> None:  # copy ``i`` holds the first ``i`` entries (and the pool's identity)
            copies.append(shutil.copytree(mine.root, root / "backups" / str(len(copies))))

        backup()

        def save(real):
            def wrapped(self, *a, **k):
                backup()  # the entry is in the pool, its outcome not recorded yet
                if recorded[0] == stop:
                    raise RuntimeError("interrupted")
                recorded[0] += 1
                return real(self, *a, **k)
            return wrapped

        with pytest.MonkeyPatch.context() as cut:
            cut.setattr(RunState, "save_holdout", save(RunState.save_holdout))
            try:
                measure(state, hold, mine)
            except RuntimeError:
                pass
        other = Pool(root / "other")
        unrelated(other, base, foreign)
        resumed = RunState.open(_config(base), root=root / "run" / "runs")
        assert len(resumed.holdout()) == stop
        ids = {r["pool_id"] for r in resumed.holdout().values()} | {e.pool_id for e in mine.members(ALL)}
        assert {"P000001"} <= ids & {e.pool_id for e in other.members(ALL)}  # the ids collide
        before, saved, rows = files(other.root), resumed.holdout(), _pool_rows(mine)
        with pytest.MonkeyPatch.context() as cut:
            cut.setattr(SearchSnapshot, "simulate", no_sim)
            for pool in (other, Pool(other.root, readonly=True)):
                with pytest.raises(IncompatibleCheckpoint, match="is measured into the factor pool"):
                    report.build(resumed, pool)
            with pytest.raises(IncompatibleCheckpoint, match="is measured into the factor pool"):
                measure(resumed, hold, other)
        assert files(other.root) == before and resumed.holdout() == saved and _pool_rows(mine) == rows

        held = older % len(copies)  # the backup holds the first ``held`` entries
        old = copies[held]
        before = files(old)
        if held < stop:  # it lacks a recorded entry: measuring into it would give that id to another alpha
            with pytest.MonkeyPatch.context() as cut:
                cut.setattr(SearchSnapshot, "simulate", no_sim)
                with pytest.raises(IncompatibleCheckpoint, match="an older copy of the pool"):
                    measure(resumed, hold, Pool(old))
                with pytest.raises(IncompatibleCheckpoint, match="an older copy of the pool"):
                    report.build(resumed, Pool(old, readonly=True))
        else:
            check_pool(resumed, Pool(old, readonly=True))
            assert (report.build(resumed, Pool(old, readonly=True), written_at="t")
                    == report.build(resumed, Pool(mine.root, readonly=True), written_at="t"))
        assert files(old) == before and resumed.holdout() == saved and _pool_rows(mine) == rows

        assert [r.to_dict() for r in measure(resumed, hold, mine)] == want
        rep = report.build(resumed, Pool(mine.root, readonly=True), written_at="t")
        assert rep == report.build(resumed, mine, written_at="t")
        for s, e in zip(rep["survivors"], freeze(resumed).entries, strict=True):
            p = mine.get(s["pool"]["pool_id"])
            assert dedup_key(p.expression, p.settings) == dedup_key(e.candidate.expression, e.candidate.settings)
            assert s["pool"]["status"] == p.status and s["detail"]["pool_export"].startswith(f"{p.pool_id}  score ")


def test_a_pool_entry_that_holds_another_alpha_or_a_binding_without_a_pool_is_refused(base, screened, tmp_path,
                                                                                    monkeypatch):
    """Finding 1, the per-entry check: within the run's own pool, an entry that holds another alpha than its
    survivor, or none, is refused; and a run bound to its holdout without its pool is measured into no pool."""
    state = copy_run(base, screened, tmp_path / "a")
    freeze(state)
    monkeypatch.setattr(SearchSnapshot, "simulate", fake())
    pool = Pool(tmp_path / "a" / "pool")
    measure(state, long_holdout(base), pool)
    with closing(sqlite3.connect(pool.db_path)) as c, c:
        c.execute("UPDATE alphas SET expression='rank(ts_delta(close, 2))' WHERE pool_seq=1")
    with pytest.raises(IncompatibleCheckpoint, match="pool entry P000001 .* holds another alpha than survivor 1"):
        report.build(state, pool)
    with closing(sqlite3.connect(pool.db_path)) as c, c:
        c.execute("DELETE FROM alphas WHERE pool_seq=1")
    with pytest.raises(IncompatibleCheckpoint, match="recorded as pool entry P000001, which the pool at .* lacks"):
        report.build(state, pool)
    legacy = copy_run(base, screened, tmp_path / "b")
    freeze(legacy)
    legacy.bind_holdout({"holdout_key": long_holdout(base).holdout_key()})
    monkeypatch.setattr(SearchSnapshot, "simulate", no_sim)
    fresh = Pool(tmp_path / "b" / "pool")
    with pytest.raises(IncompatibleCheckpoint, match="measured into the factor pool not recorded"):
        measure(legacy, long_holdout(base), fresh)
    assert fresh.members(ALL) == [] and legacy.holdout() == {}


STEPS = st.lists(st.sampled_from(("close", "log")), max_size=6)


@PROPERTY
@given(steps=STEPS, legacy=st.booleans())
@example(steps=["close"], legacy=False)  # finding 3: a close retried
@example(steps=["log", "close", "log"], legacy=True)
def test_the_finish_time_is_the_first_close_whatever_comes_after(base, steps, legacy):
    """A run closed, then closed again or logging provider calls (what a finished run still takes) in any order:
    its finish time stays the first close, in its records and its report. A run closed before the time was recorded
    (its folder had no such column) keeps none, whatever comes after, and its report gives its last write as a
    bound and says so."""
    clock = iter(f"2026-12-08T{i // 60:02d}:{i % 60:02d}:00+00:00" for i in range(1440))  # a minute a write
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setattr(rs, "_now", lambda: next(clock))
        runs = Path(tmp) / "runs"
        state = RunState.open(_config(base), root=runs)
        state.finish()
        first = state.finished_at
        assert first is not None and first > state.created_at
        if legacy:  # as a folder written before the column existed: reopening adds it, empty
            with closing(sqlite3.connect(state.path)) as c:
                c.execute("ALTER TABLE run DROP COLUMN finished_at")
            state = RunState.resume(_config(base).run_id, runs)
        freeze(state)  # no generations: an empty shortlist
        for step in steps:
            if step == "close":
                state.finish()
            else:
                state.record_provider_call("H1", 0, "fake", "limit")
        state = RunState.resume(_config(base).run_id, runs)
        rep = report.build(state)
        md = report.render(rep)
        if legacy:
            assert state.finished_at is None and not rep["finished_at_exact"]
            assert rep["finished_at"] == state.updated_at >= first
            assert f"finished by {report._when(state.updated_at)} (the exact time was not recorded)" in md
        else:
            assert state.finished_at == rep["finished_at"] == first and rep["finished_at_exact"]
            assert f"finished {report._when(first)}, on snapshot" in md
        assert rep["started_at"] == state.created_at
