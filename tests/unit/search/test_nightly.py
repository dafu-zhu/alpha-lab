"""One scheduled search date published to the private dated prefix: ``alphalab.search.nightly`` (``alab search
nightly`` and ``alab search brief``).

Synthetic fixtures only: ``test_report``'s synthetic ``alab search run`` and ``alab search report`` (made-up cards,
fake providers, the synthetic snapshot and fake simulations), a fake bucket (``Bucket``) that can fail or be
interrupted at any write, and a fixed clock. Every published report is checked against the run's checkpoint read
straight from ``run.db`` (``test_report.assert_agrees``) and against its own status (``read_date``); every brief is
checked to hold no expression, settings block or private detail.

The states the Reporter has to tell apart: a night with picks, zero picks, a stop (no provider) and its resume from
the same checkpoint, failures (refused at setup, an error during holdout measurement, a report that does not match its
checkpoint), partial holdout coverage, a night with nothing published, and a job that died while running. Properties:
wherever an attempt dies (a failed or interrupted write at any point, over several attempts), no complete status points
to a report that does not match it, the date keeps one brief, and every other date stays as it was; and any change to
a report's ranking, numbers, expressions, settings, copy block or coverage is caught by ``check_report``."""
from __future__ import annotations

import copy
import json
from dataclasses import replace
import re
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from filelock import FileLock
from hypothesis import example, given
from hypothesis import strategies as st

from alphalab import cli as alab
from alphalab.brain.pool.registry import Pool
from alphalab.lake import client as lake_client
from alphalab.lake.client import MAX_LINK_SECONDS, LakeClient
from alphalab.search import cli as search_cli
from alphalab.search import nightly
from alphalab.search import report as report_module
from alphalab.search.holdout import freeze, measure
from alphalab.search.run_state import RunState
from alphalab.search.snapshot import SearchSnapshot
from tests.unit.search.test_holdout import HOLD_DAYS, OUTCOMES, PROPERTY, RUN_ID, _outcomes, copy_run, fake, long_holdout
from tests.unit.search.test_report import CODE, SHORT_IDLE, Simulator, assert_agrees, base, outcome, screened  # noqa: F401
from tests.unit.search.test_run import CARDS, SMALL, WEAK, FakeProvider, router

UTC = timezone.utc
NIGHT = datetime(2027, 1, 12, 7, 0, tzinfo=UTC)  # 1:00 a.m. Central on January 12, 2027
DAY = date(2027, 1, 12)
SETTINGS_BLOCK = re.compile(r"Neutralization:|Truncation:|Pasteurization:")


class BucketDown(OSError):
    """The fake bucket's failure."""


class Bucket:
    """The private bucket as ``nightly`` uses it (``put_bytes``, ``get_bytes``, ``list_dirs``, ``presign``), in
    memory. ``fail_at``: the put of that number (1 = this bucket's next put) raises ``fault`` instead, once;
    ``garble_at``: that put stores other bytes than it was given, once."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.puts: list[str] = []
        self.fail_at: int | None = None
        self.fault: BaseException = BucketDown("synthetic bucket failure")
        self.garble_at: int | None = None
        self.signed: list[tuple[str, int, str | None]] = []

    def put_bytes(self, data: bytes, key: str) -> None:
        assert key.startswith("alphalab/") and isinstance(data, bytes)
        n = len(self.puts) + 1
        self.puts.append(key)
        if n == self.fail_at:
            self.fail_at = None
            raise self.fault
        if n == self.garble_at:
            self.garble_at, data = None, data + b" "
        self.objects[key] = bytes(data)

    def get_bytes(self, key: str) -> bytes | None:
        return self.objects.get(key)

    def list_dirs(self, prefix: str) -> list[str]:
        return sorted({k[len(prefix):].split("/", 1)[0] for k in self.objects if k.startswith(prefix)
                       and "/" in k[len(prefix):]})

    def presign(self, key: str, seconds: int, content_type: str | None = None) -> str:
        self.signed.append((key, seconds, content_type))
        return f"https://bucket.invalid/{quote(key)}?X-Amz-Expires={seconds}&X-Amz-Signature=synthetic"

    def under(self, day: date, prefix: str = nightly.PREFIX) -> dict[str, bytes]:
        base = nightly.date_prefix(day, prefix)
        return {k[len(base):]: v for k, v in self.objects.items() if k.startswith(base)}

    def status(self, day: date = DAY) -> dict | None:
        raw = self.objects.get(nightly.date_prefix(day) + nightly.STATUS_JSON)
        return None if raw is None else json.loads(raw)


def parse(*argv: str):
    return alab._build_parser().parse_args(["search", "nightly", *argv])


@pytest.fixture
def env(base, tmp_path, monkeypatch):
    """``test_report``'s synthetic search (H1 and H2 qualify, H3 never; H2 is short on the long holdout), run for a
    date through ``nightly`` into a fake bucket at a fixed clock."""
    monkeypatch.setattr(search_cli, "VariantGrid", lambda: SMALL)
    sim = Simulator(outcome)
    monkeypatch.setattr(SearchSnapshot, "simulate", lambda self, *a, **k: sim(self, *a, **k))
    ns = SimpleNamespace(base=base, sim=sim, snapshot=long_holdout(base), provider=FakeProvider(), now=NIGHT,
                         runs=tmp_path / "runs", pool=tmp_path / "pool", bucket=Bucket(), opened=[])
    monkeypatch.setattr(search_cli, "open_snapshot", lambda sid, expect=None: ns.opened.append(sid) or ns.snapshot)
    monkeypatch.setattr(search_cli, "make_router", lambda names: router(ns.provider))
    cards = tmp_path / "cards.json"
    cards.write_text(json.dumps([{k: v for k, v in c.to_dict().items() if k != "trial_cap"} for c in CARDS]),
                     encoding="utf-8")
    catalog = tmp_path / "fields.csv"
    catalog.write_text("id,description,type,alphaCount\nreturns,Daily returns,MATRIX,600\n"
                       "close,Daily close,MATRIX,9000\n", encoding="utf-8")
    ns.new = ["--snapshot", base.snapshot_id, "--hypotheses", str(cards), "--catalog", str(catalog), "--budget", "60",
              "--trial-cap", "12", "--variants", "3", "--no-pool"]

    def night(day: date = DAY, *extra: str, new: bool = True) -> int:
        argv = ["--date", day.isoformat(), "--runs-root", str(ns.runs), "--pool-root", str(ns.pool), *extra]
        return nightly.nightly(parse(*argv, *(ns.new if new else ())), client=ns.bucket, clock=lambda: ns.now)

    def brief(day: date = DAY, **kw) -> dict:
        rec = nightly.brief(ns.bucket, day, now=ns.now, **kw)
        private(rec, ns)
        return rec

    ns.night, ns.brief = night, brief
    ns.db = lambda day=DAY: ns.runs / nightly.run_id_for(day) / "run.db"
    return ns


def private(rec: dict, ns=None) -> None:
    """A brief holds no expression, settings block, private detail or source diagnostic, and it is strict JSON."""
    text = json.dumps(rec, allow_nan=False)
    assert not CODE.search(text) and not SETTINGS_BLOCK.search(text)
    for key in ("expression", "settings", "settings_ui", "detail", "pool_export", "checks", "gates", "coverage_why"):
        assert f'"{key}"' not in text
    if ns is not None:
        for day in {k.split("/")[2] for k in ns.bucket.objects if k.startswith("alphalab/reports/date=")}:
            s = json.loads(ns.bucket.objects.get(f"alphalab/reports/{day}/status.json", b"{}") or b"{}")
            if s.get("detail"):
                assert s["detail"] not in text


def published(ns, day: date = DAY) -> dict:
    """The date's report as published, checked: complete, matching its status and the run's checkpoint."""
    pub = nightly.read_date(ns.bucket, day)
    assert pub.complete, pub.problem
    files = ns.bucket.under(day)
    rep = json.loads(files["report.json"])
    assert files["report.md"].decode("utf-8") == report_module.render(rep)
    assert_agrees(rep, ns.runs / pub.status["run_id"] / "run.db")
    nightly.check_report(rep, RunState.resume(pub.status["run_id"], ns.runs), files["report.md"].decode("utf-8"))
    folder = ns.runs / pub.status["run_id"]  # the very files the report command wrote beside the records
    assert files["report.json"] == (folder / "report.json").read_bytes()
    assert files["report.md"] == (folder / "report.md").read_bytes()
    assert files["status.md"].decode("utf-8") == nightly.render_status(pub.status)
    return rep


# -- the nights ------------------------------------------------------------------------------------------------------------


def test_a_night_with_picks_publishes_its_report_and_a_complete_status(env, capsys):
    env.sim.outcome = lambda expr, s: (1.5, 0)  # both survivors do well on the whole holdout
    assert env.night() == 0
    rep = published(env)
    assert [s["hypothesis_id"] for s in rep["survivors"]] == ["H1", "H2"]
    assert set(env.bucket.under(DAY)) == {"report.md", "report.json", "status.md", "status.json"}
    s = env.bucket.status()
    assert (s["state"], s["run_id"], s["brief_id"], s["run_date"]) == ("complete", "nightly-2027-01-12",
                                                                      "alphalab-2027-01-12", "2027-01-12")
    assert s["snapshot"]["snapshot_id"] == env.snapshot.snapshot_id
    assert s["snapshot"]["date"] == HOLD_DAYS[-1].isoformat() != s["run_date"]  # the data's date, not the night's
    assert [a["state"] for a in s["attempts"]] == ["complete"] and s["summary"]["holdout_coverage"] == "full"
    assert "complete: 2 picks from" in capsys.readouterr().out
    b = env.brief()
    assert (b["state"], b["outcome"], b["holdout_coverage"]) == ("complete", "picks", "full")
    assert b["brief_id"] == "alphalab-2027-01-12" and b["revision"] == s["revision"]
    assert b["link"]["url"].startswith("https://bucket.invalid/alphalab/reports/date%3D2027-01-12/report.md")
    assert env.bucket.signed[-1] == ("alphalab/reports/date=2027-01-12/report.md", 24 * 3600, nightly.TEXT)
    assert b["link"]["expires_at"] == (NIGHT + timedelta(hours=24)).isoformat()
    assert [p["held_out"]["coverage"] for p in b["picks"]] == ["full", "full"]
    assert all(p["held_out"]["sharpe"] is not None and p["held_out"]["sessions"] == len(HOLD_DAYS) for p in b["picks"])
    assert b["lines"][0] == "**Alpha Lab · Complete · 2 picks from 21 variants across 3 hypotheses**"
    assert b["lines"][1].startswith(f"Retained U.S. stock snapshot {env.snapshot.snapshot_id} through June 30, 2025. "
                                    f"The search selected on 2014–2023 and measured the frozen shortlist on 2024–2025.")
    assert b["lines"][2].startswith("**Synthetic idea H1.** · Passed all ") and "Held-out Sharpe 1.50 · 20% daily " \
        "turnover · " in b["lines"][2]
    assert "copyable BRAIN expression and settings" in b["lines"][-1]
    # a retry of a complete night changes nothing and sends no second brief
    before = dict(env.bucket.objects)
    assert env.night() == 0 and env.bucket.objects == before
    assert "nothing to do" in capsys.readouterr().out


def test_every_step_is_said_before_it_runs_and_the_report_goes_up_before_the_complete_status(env):
    seen = []
    real = env.bucket.put_bytes

    def put(data, key):
        if key.endswith("status.json"):
            s = json.loads(data)
            seen.append((s["state"], s["stage"], s["revision"]))
        else:
            seen.append(key.rsplit("/", 1)[1])
        real(data, key)

    env.bucket.put_bytes = put
    assert env.night() == 0
    assert [x for x in seen if x != "status.md"] == [
        ("running", "setup", 1), ("running", "holdout", 2), ("running", "check", 3), ("running", "publish", 4),
        "report.json", "report.md", ("complete", None, 5)]


def test_zero_picks_are_complete_and_say_why(env):
    env.sim.selection.sharpe = lambda expr: WEAK  # every candidate fails the ladder
    assert env.night() == 0
    rep = published(env)
    assert rep["empty"] and env.opened == [env.snapshot.snapshot_id]  # opened once, by the search
    b = env.brief()
    assert (b["state"], b["outcome"], b["holdout_coverage"], b["picks"]) == ("complete", "zero_picks", None, [])
    assert b["lines"][0] == "**Alpha Lab · Complete · 0 picks from 21 variants across 3 hypotheses**"
    n_sel, n_hold = env.snapshot.selection.scored_sessions, env.snapshot.holdout.scored_sessions
    assert b["lines"][2] == (f"All 21 variants were screened. First failures: ladder 21. Zero candidates went to holdout "
                             f"measurement. The snapshot had {n_sel:,} scored selection sessions and {n_hold:,} "
                             f"available holdout sessions.")
    assert b["lines"][1].endswith("The search selected on 2014–2023.")


def test_partial_holdout_coverage_shows_short_and_unavailable_numbers_as_such(env):
    env.snapshot = replace(long_holdout(env.base), holdout_gaps={"returns": "no year file for 2024"})
    assert env.night() == 0
    published(env)
    b = env.brief()
    assert (b["state"], b["outcome"], b["holdout_coverage"]) == ("complete", "picks", "partial")
    h1, h2 = (p["held_out"] for p in b["picks"])
    assert (h1["coverage"], h1["sharpe"], h1["turnover"]) == ("unavailable", None, None)  # H1 reads the gap
    assert h2["coverage"] == "short" and h2["sharpe"] is not None and h2["active_sessions"] == 100
    assert b["lines"][0].endswith("across 3 hypotheses · partial holdout coverage**")
    assert "Held-out Sharpe and turnover unavailable (no held-out run).**" in b["lines"][2]
    assert f"positions on 100 of {len(HOLD_DAYS):,} sessions" in b["lines"][3] and "(short coverage" in b["lines"][3]
    assert "returns" not in " ".join(b["lines"][2:4])  # the gap's diagnostic stays in the private report


def test_a_stopped_night_resumes_from_its_one_checkpoint_and_updates_the_same_brief(env, capsys):
    env.sim.outcome = lambda expr, s: (1.5, 0)
    assert env.night(DAY - timedelta(days=1)) == 0  # the night before: complete, the fallback
    before = env.bucket.under(DAY - timedelta(days=1))
    env.provider = FakeProvider(fail_from=3)  # the subscription closes after two answers
    assert env.night() == search_cli.EXIT_STOPPED
    s = env.bucket.status()
    assert (s["state"], s["stage"], s["attempt"]) == ("stopped", "search", 1)
    assert s["reason"].startswith("The configured model provider was unavailable (fake) at ")
    assert s["next_action"].startswith("Alpha Lab resumes this run from its checkpoint on the next attempt")
    assert s["progress"]["trials_charged"] > 0 and s["progress"]["budget"] == 60
    assert s["last_complete"] == {"run_date": "2027-01-11", "key": "alphalab/reports/date=2027-01-11/report.md"}
    assert s["detail"].startswith("stopped: run nightly-2027-01-12 stopped: no provider can answer")
    assert "report.json" not in env.bucket.under(DAY) and not nightly.read_date(env.bucket, DAY).complete
    b = env.brief()
    assert (b["state"], b["stage"], b["outcome"]) == ("stopped", "search", None)
    assert b["lines"][0] == "**Alpha Lab · Stopped during candidate generation and screening · Picks pending**"
    assert f"The run saved its checkpoint after charging {s['progress']['trials_charged']} of 60 trials." in \
        b["lines"][1]
    assert b["link"]["url"].startswith("https://bucket.invalid/alphalab/reports/date%3D2027-01-12/status.md")
    assert b["last_complete"]["run_date"] == "2027-01-11"
    assert "[the last complete report, dated January 11, 2027](https://bucket.invalid/alphalab/reports/date%3D2027-01-11"\
           "/report.md" in b["lines"][-1]
    # the provider is back: the next attempt reopens the same checkpoint and completes the same brief
    resumes = RunState.peek("nightly-2027-01-12", env.runs)
    env.provider = FakeProvider()
    assert env.night(new=False) == 0  # the new-run options are not needed to resume
    rep = published(env)
    s2 = env.bucket.status()
    assert (s2["state"], s2["brief_id"], s2["attempt"]) == ("complete", s["brief_id"], 2)
    assert s2["revision"] > s["revision"] and [a["state"] for a in s2["attempts"]] == ["stopped", "complete"]
    assert s2["started_at"] == s["started_at"]
    assert RunState.resume("nightly-2027-01-12", env.runs).resumes >= 1 and resumes["status"] == "stopped"
    assert [x["hypothesis_id"] for x in rep["survivors"]] == ["H1", "H2"]
    assert env.bucket.under(DAY - timedelta(days=1)) == before  # the fallback date is untouched
    assert env.brief()["state"] == "complete"


def test_an_interrupted_search_is_a_stop_and_the_next_attempt_resumes_it(env):
    env.sim.stop_at = 8  # Ctrl-C (or SIGTERM) in the middle of the screen
    assert env.night() == search_cli.EXIT_INTERRUPTED
    s = env.bucket.status()
    assert (s["state"], s["stage"], s["reason"]) == ("stopped", "search", nightly.INTERRUPTED)
    assert RunState.recorded_status("nightly-2027-01-12", env.runs) == "stopped"
    env.sim.stop_at = None
    assert env.night() == 0
    published(env)
    assert [a["state"] for a in env.bucket.status()["attempts"]] == ["stopped", "complete"]


def test_a_night_refused_at_setup_fails_with_its_stage_next_action_and_the_last_complete_date(env, capsys):
    assert env.night(DAY - timedelta(days=2)) == 0
    assert env.night(new=False) == nightly.EXIT_FAILED  # a new run without its options
    s = env.bucket.status()
    assert (s["state"], s["stage"]) == ("failed", "setup")
    assert s["detail"].startswith("refused: a new run needs --snapshot, --budget, --trial-cap")
    assert s["next_action"].startswith("An engineer fixes the cause named in the private run status, then reruns "
                                       "this date (alab search nightly --date 2027-01-12)")
    assert s["progress"] is None and not env.db().exists()
    b = env.brief()
    assert (b["state"], b["stage"], b["last_complete"]["run_date"]) == ("failed", "setup", "2027-01-10")
    assert b["lines"][0] == "**Alpha Lab · Failed during setting up the run · Picks pending**"
    assert "a new run needs" not in json.dumps(b)  # the command's own words stay in the private status
    assert env.night() == 0 and published(env)
    assert [a["state"] for a in env.bucket.status()["attempts"]] == ["failed", "complete"]


def test_an_error_during_holdout_measurement_fails_there_and_a_rerun_measures_and_publishes(env, capsys):
    def broken(expr, s):
        raise OSError("synthetic disk error")

    env.sim.outcome = broken
    assert env.night() == nightly.EXIT_FAILED
    assert "OSError: synthetic disk error" in capsys.readouterr().err  # the traceback goes to the job's log
    s = env.bucket.status()
    assert (s["state"], s["stage"], s["detail"]) == ("failed", "holdout", "OSError: synthetic disk error")
    assert RunState.recorded_status("nightly-2027-01-12", env.runs) == "finished"
    b = env.brief()
    assert b["lines"][0] == "**Alpha Lab · Failed during holdout measurement · Picks pending**"
    assert "synthetic disk error" not in json.dumps(b)
    calls = env.sim.calls
    env.sim.outcome = outcome
    assert env.night() == 0
    rep = published(env)
    assert env.sim.calls > calls and rep["counts"]["measured"] == 2
    assert [a["stage"] for a in env.bucket.status()["attempts"]] == ["holdout", None]


def test_a_report_that_does_not_match_its_checkpoint_is_never_published(env, monkeypatch):
    real = report_module.build

    def doctored(state, pool=None, **kw):
        rep = real(state, pool, **kw)
        rep["survivors"] = rep["survivors"][::-1]  # the ranking turned around
        return rep

    monkeypatch.setattr(report_module, "build", doctored)
    assert env.night() == nightly.EXIT_FAILED
    s = env.bucket.status()
    assert (s["state"], s["stage"]) == ("failed", "check")
    assert "ranking" in s["detail"] and "report.json" not in env.bucket.under(DAY)
    monkeypatch.setattr(report_module, "build", real)
    assert env.night() == 0 and published(env)


def test_a_night_with_nothing_published_and_a_job_that_died_running_are_told_apart(env):
    assert env.night(DAY - timedelta(days=1)) == 0
    b = env.brief(DAY + timedelta(days=1))  # the morning after a night that never ran
    assert (b["state"], b["revision"], b["link"]) == ("missing", None, None)
    assert b["lines"][0] == "**Alpha Lab · No run recorded for January 13, 2027 · Picks pending**"
    assert b["last_complete"]["run_date"] == "2027-01-11" and "Open the last complete report" in b["lines"][-1]
    # a job killed outright leaves its last status running; three hours later the brief calls it stale
    att = nightly.Attempt(env.bucket, DAY, nightly.run_id_for(DAY), nightly.PREFIX, None, None, lambda: NIGHT)
    att.write("running", "search")
    env.now = NIGHT + timedelta(hours=1)
    b = env.brief()
    assert (b["state"], b["stale"]) == ("running", False)
    assert b["lines"][0] == "**Alpha Lab · Running · Candidate generation and screening · Picks pending**"
    env.now = NIGHT + timedelta(hours=4)
    b = env.brief()
    assert (b["state"], b["stale"]) == ("running", True)
    assert b["lines"][0] == "**Alpha Lab · No update since 1:00 a.m. Central · Picks pending**"


def test_a_complete_status_whose_report_changed_is_not_trusted_and_the_next_attempt_republishes(env):
    assert env.night() == 0
    key = nightly.date_prefix(DAY) + "report.md"
    env.bucket.objects[key] += b"\nedited by hand\n"
    pub = nightly.read_date(env.bucket, DAY)
    assert not pub.complete and pub.problem == "report.md is not the file its status names"
    b = env.brief()
    assert (b["state"], b["stage"]) == ("failed", "publish")
    assert nightly.last_complete(env.bucket, DAY + timedelta(days=1)) is None
    assert env.night() == 0 and published(env)  # nothing searched again: the finished run is only reported


def test_one_date_one_run_one_attempt_at_a_time(env, capsys):
    assert env.night() == 0
    before = dict(env.bucket.objects)
    assert env.night(DAY, "--run-id", "another-run") == nightly.EXIT_FAILED
    assert "refused: 2027-01-12 is the date of run nightly-2027-01-12, not another-run" in capsys.readouterr().out
    assert env.bucket.objects == before
    day = DAY - timedelta(days=3)
    folder = env.runs / nightly.run_id_for(day)
    folder.mkdir(parents=True)
    with FileLock(str(folder / nightly.LOCK)):
        assert env.night(day) == nightly.EXIT_FAILED
    assert "another attempt for 2027-01-09 (run nightly-2027-01-09) is running" in capsys.readouterr().out
    assert env.bucket.under(day) == {}


def test_refusals_before_anything_is_written(env, capsys, tmp_path):
    assert env.night(DAY + timedelta(days=1)) == nightly.EXIT_FAILED  # a night that has not come yet
    assert "is after today in Central time (2027-01-12)" in capsys.readouterr().out
    assert env.night(DAY, "--prefix", "data/reports") == nightly.EXIT_FAILED
    assert "the reports prefix must be a folder under alphalab/" in capsys.readouterr().out
    inside = Path(__file__).resolve().parents[3] / "runs-in-git"
    args = parse("--date", DAY.isoformat(), "--runs-root", str(inside), *env.new)
    assert nightly.nightly(args, client=env.bucket, clock=lambda: NIGHT) == nightly.EXIT_FAILED
    assert "the run record is private" in capsys.readouterr().out and not inside.exists()
    assert env.bucket.puts == []


def test_a_preview_prefix_keeps_production_dates_untouched(env):
    assert env.night(DAY, "--prefix", "alphalab/preview/reports") == 0
    assert env.bucket.under(DAY) == {}
    assert nightly.read_date(env.bucket, DAY, "alphalab/preview/reports").complete
    b = nightly.brief(env.bucket, DAY, prefix="alphalab/preview/reports", now=NIGHT)
    assert b["state"] == "complete" and "preview/reports/date%3D2027-01-12/report.md" in b["link"]["url"]


def test_central_dates_and_times():
    assert nightly.central_date(datetime(2027, 1, 12, 5, 59, tzinfo=UTC)) == date(2027, 1, 11)  # 11:59 p.m. CST
    assert nightly.central_date(datetime(2027, 1, 12, 6, 0, tzinfo=UTC)) == date(2027, 1, 12)
    assert nightly.central_date(datetime(2027, 7, 12, 4, 59, tzinfo=UTC)) == date(2027, 7, 11)  # CDT
    assert nightly._central_time("2027-01-12T08:14:00+00:00") == "2:14 a.m. Central"
    assert nightly._central_time("2027-07-12T17:00:00+00:00") == "12:00 p.m. Central"
    assert nightly._long_date("2027-01-02") == "January 2, 2027"


# -- the brief's links ---------------------------------------------------------------------------------------------------


def test_links_open_only_alphalab_objects_for_a_bounded_time(monkeypatch, tmp_path):
    import boto3

    session = boto3.Session(aws_access_key_id="AKIASYNTHETIC0000000", aws_secret_access_key="synthetic-secret",
                            region_name="fsn1")
    monkeypatch.setattr(lake_client.boto3, "Session", lambda profile_name=None: session)
    lake = LakeClient(bucket="b", profile="p", endpoint="https://objects.example", mirror_root=tmp_path)
    url = lake.presign("alphalab/reports/date=2027-01-12/report.md", 3600, nightly.TEXT)
    assert url.startswith("https://objects.example/b/alphalab/reports/date%3D2027-01-12/report.md?")
    for part in ("X-Amz-Algorithm=AWS4-HMAC-SHA256", "X-Amz-Expires=3600", "X-Amz-Signature=",
                 "response-content-type=text%2Fplain%3B%20charset%3Dutf-8"):
        assert part in url
    assert "synthetic-secret" not in url
    for key in ("data/raw/x.parquet", "alphalab/../data/x", "alphalab//x", "alphalab/reports/"):
        with pytest.raises(ValueError, match="links open objects under"):
            lake.presign(key, 60)
    for seconds in (0, MAX_LINK_SECONDS + 1, True, 1.5):
        with pytest.raises(ValueError, match="a link expires after"):
            lake.presign("alphalab/x.md", seconds)
    with pytest.raises(ValueError, match="links open for 1 to 168 hours"):
        nightly.brief(Bucket(), DAY, link_hours=169)


# -- the snapshot callback and the shared options of the merged commands ------------------------------------------------


def test_the_search_and_report_commands_tell_their_caller_which_snapshot_they_opened(env):
    got = []
    assert search_cli.cmd_run(alab._build_parser().parse_args(
        ["search", "run", "--run-id", "cb", "--runs-root", str(env.runs), *env.new]), opened=got.append) == 0
    assert search_cli.cmd_report(alab._build_parser().parse_args(
        ["search", "report", "--run-id", "cb", "--runs-root", str(env.runs), "--pool-root", str(env.pool)]),
        opened=got.append) == 0
    assert got == [env.snapshot, env.snapshot]  # the search's, then the one the holdout was measured on
    run = alab._build_parser().parse_args(["search", "run", "--run-id", "x", "--resume"])
    night = parse()
    shared = set(vars(run)) - {"run_id", "resume", "handler", "command", "group"}
    assert shared <= set(vars(night)) and {k: getattr(run, k) for k in shared} == {k: getattr(night, k) for k in shared}


def test_peek_reads_a_run_without_reopening_it(env):
    env.provider = FakeProvider(fail_from=3)
    assert env.night() == search_cli.EXIT_STOPPED
    db = env.db()
    before = db.read_bytes()
    p = RunState.peek("nightly-2027-01-12", env.runs)
    assert db.read_bytes() == before and p["status"] == "stopped"
    assert p["spent"] == len(RunState.resume("nightly-2027-01-12", env.runs).trials())
    assert (p["last_call"]["provider"], p["last_call"]["outcome"]) == ("router", "stopped")
    with pytest.raises(FileNotFoundError):
        RunState.peek("no-such-run", env.runs)


# -- properties ----------------------------------------------------------------------------------------------------------


def _measured(base, screened, root: Path, draws) -> Path:
    """``test_holdout``'s finished run (six survivors) measured on the long holdout with ``draws``; its runs root."""
    state = copy_run(base, screened, root)
    freeze(state)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SearchSnapshot, "simulate", fake(_outcomes(state, draws)))
        measure(state, long_holdout(base), Pool(root / "pool"))
    return root / "runs"


def _no_search(args, opened=None):
    raise AssertionError("a finished run is never searched again")


FAULTS = st.lists(st.tuples(st.integers(1, 14), st.sampled_from(["fail", "interrupt", "garble"])), max_size=4)


@PROPERTY
@given(draws=OUTCOMES, faults=FAULTS)
# a clean attempt on a finished, measured run writes: 1-6 the running statuses (status.md, status.json) at report,
# check and publish, 7 report.json, 8 report.md, 9-10 the complete status
@example(draws=[(1.0, 0)] * 6, faults=[(8, "fail")])  # report.json up, report.md refused
@example(draws=[(1.0, 0)] * 6, faults=[(8, "garble"), (9, "interrupt")])  # report.md stored wrong; then cut off
@example(draws=[(1.0, 0)] * 6, faults=[(10, "fail"), (10, "fail")])  # the complete status.json itself refused, twice
@example(draws=[(1.0, SHORT_IDLE)] * 6, faults=[(1, "interrupt"), (2, "fail"), (3, "garble")])
def test_wherever_an_attempt_dies_no_complete_status_points_to_another_report(base, screened, draws, faults):
    """Attempts for one date die at any write (a refused write, an interruption, a write stored wrong), one fault per
    attempt, then a clean attempt runs. After each: the date has one brief id and one run, its revision only grows, a
    complete status (and only one) names report files that match it, its report matches the run's checkpoint, and the
    dates before it are byte for byte as they were, the last complete one still the fallback."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs = _measured(base, screened, root, draws)
        bucket = Bucket()
        old = date(2027, 1, 5)  # a complete date published earlier (the same run replayed): the fallback
        common = ["--run-id", RUN_ID, "--runs-root", str(runs), "--pool-root", str(root / "pool")]
        assert nightly.nightly(parse("--date", old.isoformat(), *common), client=bucket, search=_no_search,
                               clock=lambda: NIGHT) == 0
        older = dict(bucket.objects)
        args = parse("--date", DAY.isoformat(), *common)
        seen: list[tuple[int, bytes]] = []  # each attempt's status: its revision and its bytes
        for at, kind in [*faults, (None, None)]:
            bucket.fail_at = bucket.garble_at = None
            if at is not None:
                start = len(bucket.puts)
                if kind == "garble":
                    bucket.garble_at = start + at
                else:
                    bucket.fail_at = start + at
                    bucket.fault = KeyboardInterrupt("synthetic") if kind == "interrupt" else BucketDown("synthetic")
            code = nightly.nightly(args, client=bucket, search=_no_search, clock=lambda: NIGHT)
            assert code in (0, nightly.EXIT_FAILED, nightly.EXIT_INTERRUPTED)
            assert {k: v for k, v in bucket.objects.items() if k in older} == older  # the old date as it was
            assert nightly.last_complete(bucket, DAY).run_date == old
            s = bucket.status()
            if s is None:
                continue
            assert (s["brief_id"], s["run_id"], s["run_date"]) == ("alphalab-2027-01-12", RUN_ID, "2027-01-12")
            raw = bucket.objects[nightly.date_prefix(DAY) + nightly.STATUS_JSON]
            if seen:  # a status that changed has a later revision; a complete date is left as it was
                assert s["revision"] > seen[-1][0] if raw != seen[-1][1] else s["revision"] == seen[-1][0]
            seen.append((s["revision"], raw))
            pub = nightly.read_date(bucket, DAY)
            assert pub.complete == (s["state"] == "complete")  # complete only with the report it names
            if pub.complete:
                files = bucket.under(DAY)
                rep = json.loads(files["report.json"])
                nightly.check_report(rep, RunState.resume(RUN_ID, runs), files["report.md"].decode("utf-8"))
            b = nightly.brief(bucket, DAY, now=NIGHT)
            private(b)
            assert (b["state"] == "complete") == pub.complete
            assert b["brief_id"] == "alphalab-2027-01-12"
        assert nightly.read_date(bucket, DAY).complete  # after the clean attempt
        assert nightly.nightly(args, client=bucket, search=_no_search, clock=lambda: NIGHT) == 0
        assert bucket.status()["revision"] == seen[-1][0]  # and again: nothing to do, no second brief


MUTATIONS = (
    ("count", lambda r, i: r["counts"].__setitem__("trials_charged", r["counts"]["trials_charged"] + 1)),
    ("count", lambda r, i: r["counts"].__setitem__("short_coverage", r["counts"]["short_coverage"] + 1)),
    ("ranking", lambda r, i: r["survivors"].insert((i + 1) % len(r["survivors"]), r["survivors"].pop(i))),
    ("ranking", lambda r, i: r["survivors"].pop(i)),
    ("expression", lambda r, i: r["survivors"][i]["detail"].__setitem__("expression", "rank(close)")),
    ("settings", lambda r, i: r["survivors"][i]["detail"]["settings"].__setitem__("decay", 99)),
    ("settings block", lambda r, i: r["survivors"][i]["detail"].__setitem__("settings_ui", "Decay: 99")),
    ("in-sample", lambda r, i: r["survivors"][i]["in_sample"].__setitem__("sharpe", 9.9)),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("sharpe", 9.9)),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("turnover", 0.99)),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("end", "2030-01-01")),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("short", not r["survivors"][i]["held_out"]
                                                                        ["short"])),
    ("held-out", lambda r, i: r["survivors"][i].__setitem__("held_out", None)),
    ("copy block", lambda r, i: r["survivors"][i]["detail"].__setitem__(
        "pool_export", r["survivors"][i]["detail"]["pool_export"].replace("Expression:\n", "Expression:\nrank(x) + "))),
    ("pool entry", lambda r, i: r["survivors"][i]["pool"].__setitem__("pool_id", "P999999")),
    ("holdout", lambda r, i: r["holdout"].__setitem__("sessions", r["holdout"]["sessions"] + 1)),
    ("run", lambda r, i: r.__setitem__("run_id", "other")),
    ("snapshot", lambda r, i: r.__setitem__("snapshot_key", "0" * 40)),
)


@PROPERTY
@given(draws=OUTCOMES, which=st.integers(0, len(MUTATIONS) - 1), pick=st.integers(0, 5))
@example(draws=[(1.0, 0)] * 6, which=2, pick=3)
def test_any_change_to_a_report_is_caught_against_its_checkpoint(base, screened, draws, which, pick):
    """The report as built matches its checkpoint (and its Markdown); any one change to its counts, ranking, a pick's
    expression, settings, numbers, coverage, pool entry or copy block, the run's holdout, run or snapshot does not."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs = _measured(base, screened, root, draws)
        state = RunState.resume(RUN_ID, runs)
        rep = json.loads(json.dumps(report_module.build(state, Pool(root / "pool", readonly=True))))
        nightly.check_report(rep, state, report_module.render(rep))
        what, change = MUTATIONS[which]
        bad = copy.deepcopy(rep)
        change(bad, pick)
        with pytest.raises(nightly.ReportMismatch):
            nightly.check_report(bad, state)
        if report_module.render(bad) != report_module.render(rep):  # a change the page shows (not the settings dict)
            with pytest.raises(nightly.ReportMismatch, match="the Markdown is not the report rendered"):
                nightly.check_report(rep, state, report_module.render(bad))
