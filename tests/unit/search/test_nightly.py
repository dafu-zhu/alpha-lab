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
wherever an attempt dies (a failed, interrupted or killed write, or one stored with other bytes, values or types, at any
point, over several attempts), no complete status points to a report that does not match it, the date keeps one brief,
and every other date stays as it was; two writers for one date (on one machine, or two) overlapping at any bucket
operation never leave a complete status naming other bytes, and a writer says complete only when it is; a status
record with any value or type corrupted never breaks a reader, and the last verified date stays the fallback; an idea
or source carrying a pick's expression, settings, coverage reason, a link or a secret never reaches the brief; and any
change to a report's counts, ranking, reasons, ideas, numbers, expressions, settings, copy block or coverage is caught
by ``check_report``, even when the report builder itself made it."""
from __future__ import annotations

import copy
import itertools
import json
import shutil
import sys
from dataclasses import replace
import re
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import pytest
from filelock import FileLock
from hypothesis import example, given, settings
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


class Killed(BaseException):
    """The job killed outright, mid-write: no handler of the attempt runs."""


class Bucket:
    """The private bucket as ``nightly`` uses it (``put_bytes``, ``get_bytes``, ``list_dirs``, ``presign``), in
    memory. ``fail_at``: the put of that number (1 = this bucket's first put) raises ``fault`` instead, once;
    ``garble_at``: that put stores ``garble(data)`` instead (default: a space appended), once, and its key goes into
    ``wrong`` until it is put as given; ``hook``: (n, f) calls f just before the n-th get or put (``ops``), once;
    ``check``: called after every put (an invariant)."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.puts: list[str] = []
        self.log: list[tuple[str, str]] = []  # ("get", key) and ("put", key) for each put stored, in order
        self.ops = 0
        self.fail_at: int | None = None
        self.fault: BaseException = BucketDown("synthetic bucket failure")
        self.garble_at: int | None = None
        self.garble = lambda data: data + b" "
        self.wrong: set[str] = set()
        self.hook: tuple[int, object] | None = None
        self.check = None
        self.signed: list[tuple[str, int, str | None]] = []

    def _op(self) -> None:
        self.ops += 1
        if self.hook is not None and self.ops >= self.hook[0]:
            _, f = self.hook
            self.hook = None
            f()

    def put_bytes(self, data: bytes, key: str) -> None:
        assert key.startswith("alphalab/") and isinstance(data, bytes)
        self._op()
        n = len(self.puts) + 1
        self.puts.append(key)
        if n == self.fail_at:
            self.fail_at = None
            raise self.fault
        stored = bytes(data)
        if n == self.garble_at:
            self.garble_at, stored = None, self.garble(stored)
        (self.wrong.add if stored != data else self.wrong.discard)(key)
        self.objects[key] = stored
        self.log.append(("put", key))
        if self.check is not None:
            self.check()

    def get_bytes(self, key: str) -> bytes | None:
        self._op()
        self.log.append(("get", key))
        return self.objects.get(key)

    def view(self) -> SimpleNamespace:
        """The same objects read without counting operations or calling hooks: what a reader sees right now."""
        return SimpleNamespace(get_bytes=self.objects.get, list_dirs=self.list_dirs)

    def list_dirs(self, prefix: str) -> list[str]:
        return sorted({k[len(prefix):].split("/", 1)[0] for k in self.objects if k.startswith(prefix)
                       and "/" in k[len(prefix):]})

    def presign(self, key: str, seconds: int, content_type: str | None = None) -> str:
        self.signed.append((key, seconds, content_type))
        return f"https://bucket.invalid/{quote(key)}?X-Amz-Expires={seconds}&X-Amz-Signature=synthetic"

    def under(self, day: date, prefix: str = nightly.PREFIX) -> dict[str, bytes]:
        base = nightly.date_prefix(day, prefix)
        return {k[len(base):]: v for k, v in self.objects.items() if k.startswith(base)}

    def names(self, day: date = DAY, prefix: str = nightly.PREFIX) -> set[str]:
        """The names under the date with each content id left out: report.json, report.md, status-r<n>.md, ..."""
        return {_plain(k) for k in self.under(day, prefix)}

    def status(self, day: date = DAY) -> dict | None:
        raw = self.objects.get(nightly.date_prefix(day) + nightly.STATUS_JSON)
        return None if raw is None else json.loads(raw)


def _plain(key: str) -> str:
    """A key's last part without its attempt and content ids: report-<attempt>-<id>.json -> report.json,
    status-r3-<attempt>-<id>.md -> status-r3.md."""
    return re.sub(r"-[0-9a-f]{32}-[0-9a-f]{16}(?=\.(?:json|md)$)", "", key.rsplit("/", 1)[-1])


def parse(*argv: str):
    return alab._build_parser().parse_args(["search", "nightly", *argv])


@pytest.fixture(autouse=True)
def machine_locks(tmp_path, monkeypatch):
    """The machine's date locks in the test's own folder, never the user's own (``~/.local/state``)."""
    monkeypatch.setattr(nightly, "LOCKS", tmp_path / "machine-locks")


# -- stored other bytes: a value or a type changed anywhere in a JSON record, or a file cut short --------------------

HOW = ("space", "truncate", "value", "drop", "bump")
TIMES = ("0001-01-01T00:00:00+00:00", "0001-01-01T05:50:35+00:00", "0001-01-01T05:50:36+00:00",
         "0001-01-01T00:00:00-05:00", "0001-01-02T00:00:00+05:00", "9999-12-31T23:59:59-05:00",
         "9999-12-31T23:59:59+00:00", "9999-12-31T18:00:00-05:00", "2027-01-12T07:00:00", "0001-01-01",
         "9999-12-31")  # each side of the first and last times UTC and Central can show, and no offset
BAD_TEXT = ("\ud800", "A synthetic stop \udfff", "\udc80\ud800", "Rerun it \ud83d")  # lone surrogates: not UTF-8
VALUES = st.one_of(st.none(), st.booleans(), st.integers(-3, 10 ** 13), st.floats(), st.text(max_size=12),
                   st.sampled_from([[], {}, [1], {"key": "alphalab/x"}, "complete", "running", "2027-01-12",
                                    "2027-01-12T07:00:00+00:00", "publish", "nightly-2027-01-12", "a" * 64,
                                    *TIMES, *BAD_TEXT]))


def _paths(x, at=()):
    yield at
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _paths(v, (*at, k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _paths(v, (*at, i))


def corrupt(data: bytes, how: str, i: int, value) -> bytes:
    """``data`` stored wrong: a space appended, cut in half, or (a JSON record) its ``i``-th node (in document order,
    the record itself first) given ``value``, dropped, or bumped (a number one more, a string one character longer:
    a record that still looks valid, e.g. another revision); a byte flipped in anything else."""
    if how == "space":
        return data + b" "
    if how == "truncate":
        return data[:len(data) // 2]
    try:
        doc = json.loads(data)
    except ValueError:
        j = i % max(len(data), 1)
        return data[:j] + bytes([data[j] ^ 0x20]) + data[j + 1:] if data else b"x"
    paths = list(_paths(doc))
    at = paths[i % len(paths)]
    if not at:
        return json.dumps(value).encode("utf-8")
    node = doc
    for p in at[:-1]:
        node = node[p]
    old = node[at[-1]]
    if how == "drop":
        del node[at[-1]]
    elif how == "bump" and isinstance(old, (int, float)) and not isinstance(old, bool):
        node[at[-1]] = old + 1
    elif how == "bump" and isinstance(old, str):
        node[at[-1]] = old + ("0" if old[-1:].isdigit() else "x")
    else:
        node[at[-1]] = value
    return json.dumps(doc).encode("utf-8")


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

    def night(day: date = DAY, *extra: str, new: bool = True, **kw) -> int:
        argv = ["--date", day.isoformat(), "--runs-root", str(ns.runs), "--pool-root", str(ns.pool), *extra]
        return nightly.nightly(parse(*argv, *(ns.new if new else ())), client=ns.bucket, clock=lambda: ns.now, **kw)

    def brief(day: date = DAY, **kw) -> dict:
        rec = nightly.brief(ns.bucket, day, now=ns.now, **kw)
        private(rec, ns)
        return rec

    ns.night, ns.brief = night, brief
    ns.db = lambda day=DAY: ns.runs / nightly.run_id_for(day) / "run.db"
    return ns


def private(rec: dict, ns=None, bucket: Bucket | None = None) -> None:
    """A brief holds no expression, settings block, private detail or source diagnostic, no idea or source that
    ``public_text`` refuses; it is strict JSON and writes as UTF-8."""
    text = json.dumps(rec, allow_nan=False)
    nightly.brief_json(rec).encode("utf-8")  # as ``alab search brief`` writes it
    assert not CODE.search(text) and not SETTINGS_BLOCK.search(text)
    for key in ("expression", "settings", "settings_ui", "detail", "pool_export", "checks", "gates", "coverage_why"):
        assert f'"{key}"' not in text
    bucket = ns.bucket if ns is not None else bucket
    if bucket is None:
        return
    for key, raw in bucket.objects.items():
        try:
            doc = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(doc, dict):
            continue
        if key.endswith("/status.json") and isinstance(doc.get("detail"), str) and doc["detail"]:
            # a short one ("x", "running") is in any brief, so look for it only when long enough to be the detail
            assert len(doc["detail"]) < 12 or json.dumps(doc["detail"])[1:-1] not in text
        for s in doc.get("survivors") or () if isinstance(doc.get("survivors"), list) else ():
            d = s.get("detail") if isinstance(s, dict) else None
            for k in ("statement", "source"):
                v = d.get(k) if isinstance(d, dict) else None
                if isinstance(v, str) and nightly.public_text(v, nightly._private(s)) is None:
                    assert json.dumps(v)[1:-1] not in text, f"the brief carries a private {k}"


def report_files(bucket: Bucket, pub: nightly.Published) -> tuple[dict, bytes, bytes]:
    """The report record, its JSON and its Markdown as the complete status ``pub`` names them."""
    r = pub.status["report"]
    js, md = bucket.objects[r["json"]["key"]], bucket.objects[r["markdown"]["key"]]
    return json.loads(js), js, md


def published(ns, day: date = DAY) -> dict:
    """The date's report as published, checked: complete, matching its status and the run's checkpoint; the
    status's page is its own revision rendered."""
    pub = nightly.read_date(ns.bucket, day)
    assert pub.complete, pub.problem
    rep, js, md = report_files(ns.bucket, pub)
    assert md.decode("utf-8") == report_module.render(rep)
    assert_agrees(rep, ns.runs / pub.status["run_id"] / "run.db")
    nightly.check_report(rep, RunState.resume(pub.status["run_id"], ns.runs), md.decode("utf-8"))
    folder = ns.runs / pub.status["run_id"]  # the very files the report command wrote beside the records
    assert js == (folder / "report.json").read_bytes() and md == (folder / "report.md").read_bytes()
    base = nightly.date_prefix(day, nightly.PREFIX)
    assert pub.status["report"]["json"]["key"] == (f"{base}report-{pub.status['attempt_id']}-"
                                                   f"{nightly._digest(js)['sha256'][:16]}.json")
    assert pub.page == pub.status["page"]["key"] and _plain(pub.page) == f"status-r{pub.status['revision']}.md"
    assert ns.bucket.objects[pub.page].decode("utf-8") == nightly.render_status(pub.status)
    return rep


# -- the nights ------------------------------------------------------------------------------------------------------------


def test_a_night_with_picks_publishes_its_report_and_a_complete_status(env, capsys):
    env.sim.outcome = lambda expr, s: (1.5, 0)  # both survivors do well on the whole holdout
    assert env.night() == 0
    rep = published(env)
    assert [s["hypothesis_id"] for s in rep["survivors"]] == ["H1", "H2"]
    assert env.bucket.names() == {"report.md", "report.json", "status.json", *(f"status-r{n}.md" for n in range(1, 6))}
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
    assert b["link"]["url"].startswith("https://bucket.invalid/alphalab/reports/date%3D2027-01-12/report-")
    assert env.bucket.signed[-1] == (s["report"]["markdown"]["key"], 24 * 3600, nightly.TEXT)
    assert [p["idea"] for p in b["picks"]] == ["Synthetic idea H1.", "Synthetic idea H2."]  # plain words: carried
    assert b["picks"][0]["source"] == "Doe and Roe (2001), card H1"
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
            assert env.bucket.objects[s["page"]["key"]].decode("utf-8") == nightly.render_status(s)  # its page first
        else:
            seen.append(_plain(key))
        real(data, key)

    env.bucket.put_bytes = put
    assert env.night() == 0
    assert [x for x in seen if not str(x).startswith("status-r")] == [
        ("running", "setup", 1), ("running", "holdout", 2), ("running", "check", 3), ("running", "publish", 4),
        "report.json", "report.md", ("complete", None, 5)]
    assert [x for x in seen if str(x).startswith("status-r")] == [f"status-r{n}.md" for n in range(1, 6)]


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
    fallback = nightly.read_date(env.bucket, DAY - timedelta(days=1)).status["report"]["markdown"]["key"]
    assert s["last_complete"] == {"run_date": "2027-01-11", "key": fallback}
    assert s["detail"].startswith("stopped: run nightly-2027-01-12 stopped: no provider can answer")
    assert "report.json" not in env.bucket.names() and not nightly.read_date(env.bucket, DAY).complete
    b = env.brief()
    assert (b["state"], b["stage"], b["outcome"]) == ("stopped", "search", None)
    assert b["lines"][0] == "**Alpha Lab · Stopped during candidate generation and screening · Picks pending**"
    assert f"The run saved its checkpoint after charging {s['progress']['trials_charged']} of 60 trials." in \
        b["lines"][1]
    assert env.bucket.signed[-1][0] == s["page"]["key"]  # the page of the revision the brief read
    assert b["link"]["url"].startswith(f"https://bucket.invalid/alphalab/reports/date%3D2027-01-12/status-r"
                                       f"{s['revision']}-")
    assert b["link"]["what"] == f"the private run status, revision {s['revision']}"
    assert b["last_complete"]["run_date"] == "2027-01-11"
    assert "[the last complete report, dated January 11, 2027](https://bucket.invalid/alphalab/reports/date%3D2027-01-11"\
           "/report-" in b["lines"][-1]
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
    err = capsys.readouterr().err  # the job's log names the error; its traceback goes to the private log
    assert "unexpected OSError during holdout measurement" in err and "synthetic disk error" not in err
    assert "OSError: synthetic disk error" in (env.runs / "nightly-2027-01-12" / nightly.LOG).read_text("utf-8")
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
    assert "ranking" in s["detail"] and "report.json" not in env.bucket.names()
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
    key = env.bucket.status()["report"]["markdown"]["key"]
    env.bucket.objects[key] += b"\nedited by hand\n"
    pub = nightly.read_date(env.bucket, DAY)
    assert not pub.complete and pub.problem == f"{key.rsplit('/', 1)[1]} is not the file its status names"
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
    with FileLock(str(folder / nightly.LOCK)):  # the run in use (by an attempt for another date)
        assert env.night(day) == nightly.EXIT_FAILED
    assert "refused: another attempt is using run nightly-2027-01-09" in capsys.readouterr().out
    # one writer per destination: an attempt for the date holds it, whatever run or runs root another one names
    lock = nightly.date_lock(env.bucket, nightly.PREFIX, day, nightly.locks_dir())
    assert lock.parent == env.runs.parent / "machine-locks"
    with FileLock(str(lock)):
        assert env.night(day, "--run-id", "other-run") == nightly.EXIT_FAILED
        args = parse("--date", day.isoformat(), "--runs-root", str(env.runs.parent / "other-runs"), *env.new)
        assert nightly.nightly(args, client=env.bucket, clock=lambda: NIGHT) == nightly.EXIT_FAILED
    assert capsys.readouterr().out.count("refused: another attempt for 2027-01-09 under alphalab/reports is "
                                         "running") == 2
    assert env.bucket.under(day) == {}
    # another destination (a preview prefix) is another lock
    assert nightly.date_lock(env.bucket, "alphalab/preview/reports", day, nightly.locks_dir()) != lock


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
    assert b["state"] == "complete" and "preview/reports/date%3D2027-01-12/report-" in b["link"]["url"]


def test_a_job_killed_between_a_status_page_and_its_record_leaves_the_brief_and_its_link_agreeing(env):
    """Killed after the complete status's page went up but before ``status.json`` named it: the brief reads running
    at publish and links that revision's own page, which says the same; the complete page is linked by nothing. The
    next attempt completes the same brief."""
    # a clean night puts 4 running revisions (page, then status.json), report.json, report.md, then the complete
    # revision's page (11) and its status.json (12)
    env.bucket.fail_at, env.bucket.fault = 12, Killed("synthetic kill")
    with pytest.raises(Killed):
        env.night()
    s = env.bucket.status()
    assert (s["state"], s["stage"], s["revision"]) == ("running", "publish", 4)
    assert sorted(n for n in env.bucket.names() if n.startswith("status-r")) == [f"status-r{n}.md" for n in range(1, 6)]
    b = env.brief()
    assert (b["state"], b["stage"], b["revision"]) == ("running", "publish", 4)
    key = env.bucket.signed[-1][0]
    assert key == s["page"]["key"] and _plain(key) == "status-r4.md" and quote(key) in b["link"]["url"]
    page = env.bucket.objects[key].decode("utf-8")
    assert "- **State:** running during publishing the report (revision 4, " in page and "complete:" not in page
    assert page == nightly.render_status(s)
    assert env.night() == 0 and published(env)
    assert [a["state"] for a in env.bucket.status()["attempts"]] == ["running", "complete"]


def test_a_malformed_status_never_breaks_the_brief_and_the_last_verified_date_stays_the_fallback(env, capsys):
    older, newer = DAY - timedelta(days=2), DAY - timedelta(days=1)
    assert env.night(older) == 0 and env.night(newer) == 0
    key = nightly.date_prefix(newer) + nightly.STATUS_JSON
    s = json.loads(env.bucket.objects[key])
    s["report"] = 5  # valid JSON with the right date and brief id, but no report manifest
    env.bucket.objects[key] = json.dumps(s).encode("utf-8")
    pub = nightly.read_date(env.bucket, newer)
    assert (pub.status, pub.complete) == (None, False) and pub.problem.endswith("(report)")
    assert nightly.last_complete(env.bucket, DAY).run_date == older
    b = env.brief()  # the morning after: nothing yet for DAY, the last verified date is the fallback
    assert b["state"] == "missing" and b["last_complete"]["run_date"] == older.isoformat()
    b = env.brief(newer)
    assert b["state"] == "missing" and b["reason"] == "The run status published for January 11, 2027 is not readable"
    before = dict(env.bucket.objects)
    assert env.night(newer) == nightly.EXIT_FAILED and env.bucket.objects == before  # never overwritten blindly
    assert "is not readable (status.json is not a readable status of this date (report))" in capsys.readouterr().out


def test_a_steps_output_and_errors_go_only_to_the_private_log_and_redacted(env, capsys):
    secret, expr = "sk-synthetic0SECRET0marker", "ts_rank(close, 20)"

    def noisy(args, opened=None):
        print(f"screening {expr} · Neutralization: SUBINDUSTRY · key {secret}")
        print(f"provider note: token={secret}", file=sys.stderr)
        raise RuntimeError(f"synthetic failure on {expr} with {secret}")

    assert env.night(search=noisy) == nightly.EXIT_FAILED
    out = capsys.readouterr()
    for text in (out.out, out.err):  # the job's own log
        assert expr not in text and "SECRET0marker" not in text and "Neutralization" not in text
    assert "unexpected RuntimeError during setting up the run; its traceback is in the private log" in out.err
    log = (env.runs / "nightly-2027-01-12" / nightly.LOG).read_text("utf-8")
    assert expr in log and "Neutralization: SUBINDUSTRY" in log and "Traceback" in log and "RuntimeError" in log
    assert "SECRET0marker" not in log and log.count("[redacted]") >= 3
    s = env.bucket.status()
    assert (s["state"], s["stage"]) == ("failed", "setup") and "SECRET0marker" not in json.dumps(s)
    private(env.brief(), env)


def test_an_idea_or_source_carrying_private_text_stays_in_the_private_report(env):
    path = Path(env.new[env.new.index("--hypotheses") + 1])
    cards = json.loads(path.read_text("utf-8"))
    cards[0]["statement"] = "Momentum as rank(ts_delta(close, 5)) under Neutralization: SUBINDUSTRY"
    cards[1]["source"] = "See https://example.invalid/paper for the details"
    path.write_text(json.dumps(cards), encoding="utf-8")
    assert env.night() == 0
    rep = published(env)
    assert rep["survivors"][0]["detail"]["statement"] == cards[0]["statement"]  # the private report keeps it
    b = env.brief()  # ``private`` checks that neither the statement nor the source is anywhere in it
    (p1, p2) = b["picks"]
    assert (p1["idea"], p1["source"]) == (None, "Doe and Roe (2001), card H1")
    assert (p2["idea"], p2["source"]) == ("Synthetic idea H2.", None)
    assert b["lines"][2].startswith("**Pick 1 (its idea is in the private report)** · Passed all ")
    assert b["lines"][3].startswith("**Synthetic idea H2.** · ")


def test_the_reviews_private_text_arithmetic_bare_links_and_short_values_stay_in_the_private_report(env):
    path = Path(env.new[env.new.index("--hypotheses") + 1])
    cards = json.loads(path.read_text("utf-8"))
    cards[0]["statement"] = "Trend in close + returns"  # arithmetic
    cards[0]["source"] = "See example.invalid/paper"  # a bare link
    path.write_text(json.dumps(cards), encoding="utf-8")
    assert env.night() == 0
    rep = published(env)
    s = rep["survivors"][0]
    assert s["detail"]["statement"] == cards[0]["statement"] and s["hypothesis_id"] == "H1"
    b = env.brief()
    assert (b["picks"][0]["idea"], b["picks"][0]["source"]) == (None, None)
    assert "close + returns" not in json.dumps(b) and "example.invalid" not in json.dumps(b)
    region = s["detail"]["settings"]["region"]  # a short settings value, and an expression of three characters
    assert nightly.public_text(f"Works in {region} stocks", nightly._private(s)) is None
    assert nightly.public_text("Buy low names", ["low"]) is None and nightly.public_text("Buy slow names", ["low"])
    synthetic = copy.deepcopy(s)  # the third review's: a numeric setting, a host with a one-letter label
    synthetic["detail"]["settings"]["truncation"] = 0.17
    for text in ("Use 0.17", "Use .17 of the book", "Read x.io", "Read x.io/paper", "See 10.0.0.1"):
        assert nightly.public_text(text, nightly._private(synthetic)) is None, text
    assert nightly.public_text("Use 17 names, e.g. in the U.S.", nightly._private(synthetic))
    fourth = copy.deepcopy(rep)  # the fourth review's: a setting of more than six significant digits, in the brief
    fourth["survivors"][0]["detail"]["settings"]["truncation"] = 0.1234567
    for idea, carried in (("Use .1234567 of the book.", False), ("Use 0.1234567 of the book.", False),
                          ("Use .123457 of the book.", False), ("Use .2234567 of the book.", True)):
        fourth["survivors"][0]["detail"]["statement"] = idea
        assert nightly.summarize(fourth)["picks"][0]["idea"] == (idea if carried else None), idea
    fifth = copy.deepcopy(rep)  # the fifth review's: one JSON writes in scientific notation (7.192834561e-07)
    fifth["survivors"][0]["detail"]["settings"]["truncation"] = 0.0000007192834561
    for idea, carried in (("Use .0000007192834561 of the book.", False), ("Use 0.0000007192834561 of it.", False),
                          ("Use 7.192834561e-07 of it.", False), ("Use .000000719283 of it.", False),
                          ("Use .0000008192834561 of the book.", True)):
        fifth["survivors"][0]["detail"]["statement"] = idea
        assert nightly.summarize(fifth)["picks"][0]["idea"] == (idea if carried else None), idea


def test_a_status_with_a_malformed_stage_time_or_text_or_a_long_valid_run_id(env, capsys):
    """A stage of another type (at the status or at one of its attempts), a time the readers cannot show in UTC and
    in Central (before Central's first hour or after UTC's last), or text that does not write as UTF-8 (a lone
    surrogate) makes the record not readable: no reader fails, the brief writes as UTF-8, the fallback holds, and no
    attempt writes over it. A 128-character run id the CLI accepts is readable."""
    env.sim.outcome = lambda expr, s: (1.5, 0)
    older = DAY - timedelta(days=2)
    assert env.night(older) == 0
    key = nightly.date_prefix(DAY) + nightly.STATUS_JSON
    att = nightly.Attempt(env.bucket, DAY, nightly.run_id_for(DAY), nightly.PREFIX, None, None, lambda: NIGHT)
    att.write("stopped", "search", reason="A synthetic stop", next_action="Rerun it")
    good = env.bucket.objects[key]
    changes = (lambda s: s.__setitem__("stage", ["search"]), lambda s: s.__setitem__("stage", {"a": 1}),
               lambda s: s["attempts"][0].__setitem__("stage", {"a": 1}),
               lambda s: s["attempts"][0].__setitem__("stage", ["search"]),
               # the third review's: a running status updated before Central's first hour, a lone surrogate
               lambda s: s.update(state="running", updated_at="0001-01-01T00:00:00+00:00"),
               lambda s: s.__setitem__("updated_at", "0001-01-01T05:50:35+00:00"),  # Central then: UTC-5:50:36
               lambda s: s["attempts"][0].__setitem__("started_at", "9999-12-31T23:59:59-05:00"),
               lambda s: s.__setitem__("resume_at", "0001-01-01T00:00:00+00:00"),
               lambda s: s.__setitem__("reason", "A synthetic stop \ud800"),
               lambda s: s.__setitem__("next_action", "\udfff"),
               lambda s: s["attempts"][0].__setitem__("\ud800", 1))
    for change in changes:
        s = json.loads(good)
        change(s)
        env.bucket.objects[key] = json.dumps(s).encode("utf-8")  # JSON escapes a lone surrogate: \ud800
        pub = nightly.read_date(env.bucket, DAY)
        assert pub.status is None and pub.problem.endswith(("(stage)", "(attempts)", "(text)", "(started_at)",
                                                            "(resume_at)"))
        b = env.brief()
        nightly.brief_json(b).encode("utf-8")
        assert b["state"] == "missing" and b["last_complete"]["run_date"] == older.isoformat()
        before = dict(env.bucket.objects)
        assert env.night(new=False) == nightly.EXIT_FAILED and env.bucket.objects == before
    assert capsys.readouterr().out.count("is not readable") == len(changes)
    s = json.loads(good)  # the last times UTC and Central can both show are readable
    s.update(updated_at="9999-12-31T18:00:00-05:00", resume_at="0001-01-01T05:50:36+00:00")
    env.bucket.objects[key] = json.dumps(s).encode("utf-8")
    assert nightly.read_date(env.bucket, DAY).status is not None
    nightly.brief_json(env.brief()).encode("utf-8")
    env.bucket.objects[key] = good
    long_id = "r" + "0123456789abcdef" * 7 + "x" * 15  # 128 characters, a run id the CLI accepts
    assert len(long_id) == 128 and nightly.valid_id(long_id) and nightly.public_name(long_id) is None  # "secret"
    day = DAY - timedelta(days=1)
    att = nightly.Attempt(env.bucket, day, long_id, nightly.PREFIX, None, None, lambda: NIGHT)
    att.write("stopped", "search", reason="A synthetic stop", next_action="Rerun it")
    pub = nightly.read_date(env.bucket, day)
    assert pub.status is not None and pub.status["run_id"] == long_id and pub.page is not None
    assert env.brief(day)["run_id"] == long_id


def test_the_brief_never_links_the_page_of_another_revision(env):
    att = nightly.Attempt(env.bucket, DAY, nightly.run_id_for(DAY), nightly.PREFIX, None, None, lambda: NIGHT)
    att.write("running", "search")
    key = nightly.date_prefix(DAY) + nightly.STATUS_JSON
    s = json.loads(env.bucket.objects[key])
    assert nightly.read_date(env.bucket, DAY).page == s["page"]["key"]
    s["revision"] = 2  # only status.json changed: its page is revision 1's
    env.bucket.objects[key] = json.dumps(s).encode("utf-8")
    pub = nightly.read_date(env.bucket, DAY)
    assert pub.status["revision"] == 2 and pub.page is None
    b = env.brief()
    assert (b["revision"], b["link"]) == (2, None)
    assert b["lines"][-1] == "The run status page of this revision is not available; there is no complete report yet."
    s["revision"] = 1  # the record's own bytes, but under the key of another revision or attempt: not its page
    page = env.bucket.objects[s["page"]["key"]]
    for revision, attempt_id in ((2, s["attempt_id"]), (1, "f" * 32)):
        s["page"]["key"] = nightly.page_key(nightly.date_prefix(DAY), revision, attempt_id, page)
        env.bucket.objects[s["page"]["key"]] = page
        env.bucket.objects[key] = json.dumps(s).encode("utf-8")
        pub = nightly.read_date(env.bucket, DAY)
        assert pub.status["revision"] == 1 and pub.page is None and env.brief()["link"] is None


def test_a_complete_status_naming_another_attempts_report_files_is_not_trusted(env):
    """Report files only their own attempt writes: a complete status naming files at another attempt's keys, even
    with their very bytes and hashes, is not trusted, since that attempt could still write over them."""
    assert env.night() == 0
    key = nightly.date_prefix(DAY) + nightly.STATUS_JSON
    s = json.loads(env.bucket.objects[key])
    other = "f" * 32
    for kind, moved in zip(("json", "markdown"), nightly.report_keys(nightly.date_prefix(DAY), other,
                                                                     env.bucket.objects[s["report"]["json"]["key"]])):
        env.bucket.objects[moved] = env.bucket.objects[s["report"][kind]["key"]]
        s["report"][kind]["key"] = moved
    env.bucket.objects[key] = json.dumps(s).encode("utf-8")
    pub = nightly.read_date(env.bucket, DAY)
    assert not pub.complete and pub.problem == "the report files are not the ones its attempt wrote"
    assert env.brief()["state"] == "failed"
    assert nightly.last_complete(env.bucket, DAY + timedelta(days=1)) is None
    assert env.night() == 0 and published(env)  # the next attempt publishes its own


def test_a_finished_run_replayed_for_a_date_keeps_its_snapshot_date(env, monkeypatch):
    env.sim.selection.sharpe = lambda expr: WEAK  # zero picks: the report measures nothing, so opens no snapshot
    earlier = DAY - timedelta(days=1)
    assert env.night(earlier) == 0
    replay = (DAY, "--run-id", nightly.run_id_for(earlier))

    def gone(sid, expect=None):
        raise FileNotFoundError("synthetic: the snapshot is not on this machine")

    monkeypatch.setattr(search_cli, "open_snapshot", gone)
    assert env.night(*replay, new=False, search=_no_search) == nightly.EXIT_FAILED
    s = env.bucket.status()
    assert (s["state"], s["stage"]) == ("failed", "check") and "report.json" not in env.bucket.names()
    assert s["reason"].startswith("The run's snapshot could not be opened to date its report")
    monkeypatch.setattr(search_cli, "open_snapshot", lambda sid, expect=None: env.opened.append(sid) or env.snapshot)
    opened = list(env.opened)
    assert env.night(*replay, new=False, search=_no_search) == 0
    assert env.opened == [*opened, env.snapshot.snapshot_id]  # opened once more, as the run's records pin it
    s = env.bucket.status()
    assert s["snapshot"]["date"] == HOLD_DAYS[-1].isoformat() and s["snapshot"]["selection"]["scored_sessions"] > 0
    b = env.brief()
    assert (b["state"], b["outcome"]) == ("complete", "zero_picks")
    assert b["snapshot"] == {"snapshot_id": env.snapshot.snapshot_id, "date": HOLD_DAYS[-1].isoformat()}
    assert b["lines"][1].startswith(f"Retained U.S. stock snapshot {env.snapshot.snapshot_id} through June 30, 2025.")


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


FAULTS = st.lists(st.tuples(st.integers(1, 14), st.sampled_from(["fail", "interrupt", "kill", "garble"]),
                            st.sampled_from(HOW), st.integers(0, 2000), VALUES), max_size=4)
CLEAN = (None, None, None, None, None)
FAULT = {"fail": lambda: BucketDown("synthetic"), "interrupt": lambda: KeyboardInterrupt("synthetic"),
         "kill": lambda: Killed("synthetic")}


def _complete_names_its_report(bucket: Bucket, day: date) -> None:
    """The invariant after every put: a status of ``day`` stored as an attempt wrote it that says complete is trusted
    by a reader, its report files matching it."""
    key = nightly.date_prefix(day) + nightly.STATUS_JSON
    raw = bucket.objects.get(key)
    if raw is None or key in bucket.wrong:
        return
    if json.loads(raw)["state"] == "complete":
        pub = nightly.read_date(bucket.view(), day)
        assert pub.complete, pub.problem


def _arm(bucket: Bucket, at: int | None, kind: str | None, how: str = "space", i: int = 0, value=None) -> None:
    """Make the ``at``-th put from now fail, be interrupted or killed, or be stored wrong (``corrupt``); None: none."""
    bucket.fail_at = bucket.garble_at = None
    if at is None:
        return
    n = len(bucket.puts) + at
    if kind == "garble":
        bucket.garble_at, bucket.garble = n, lambda data: corrupt(data, how, i, value)
    else:
        bucket.fail_at, bucket.fault = n, FAULT[kind]()


def _run(args, bucket: Bucket, **kw) -> int | None:
    """``nightly`` with no search step, at the fixed clock; None when the job was killed."""
    try:
        return nightly.nightly(args, client=bucket, search=_no_search, clock=kw.pop("clock", lambda: NIGHT), **kw)
    except Killed:
        return None


@PROPERTY
@given(draws=OUTCOMES, faults=FAULTS)
# a clean attempt on a finished, measured run puts: 1-6 the running statuses (each its page, then status.json) at
# report, check and publish, 7 report.json, 8 report.md, 9-10 the complete status
@example(draws=[(1.0, 0)] * 6, faults=[(8, "fail", "space", 0, None)])  # report.json up, report.md refused
@example(draws=[(1.0, 0)] * 6, faults=[(8, "garble", "space", 0, None), (9, "interrupt", "space", 0, None)])
@example(draws=[(1.0, 0)] * 6, faults=[(10, "fail", "space", 0, None), (10, "fail", "space", 0, None)])
@example(draws=[(1.0, 0)] * 6, faults=[(10, "kill", "space", 0, None)])  # killed between the complete page and record
@example(draws=[(1.0, 0)] * 6, faults=[(10, "garble", "value", 3, "running")])  # the record stored with a value changed
@example(draws=[(1.0, 0)] * 6, faults=[(6, "garble", "drop", 5, None)])  # the record stored with a field dropped
@example(draws=[(1.0, 0)] * 6, faults=[(10, "garble", "value", 40, 7)])  # the record stored with a type changed
@example(draws=[(1.0, SHORT_IDLE)] * 6, faults=[(1, "interrupt", "space", 0, None), (2, "fail", "space", 0, None),
                                                (3, "garble", "truncate", 0, None)])
def test_wherever_an_attempt_dies_no_complete_status_points_to_another_report(base, screened, draws, faults):
    """Attempts for one date die at any put (refused, interrupted, killed outright, or stored with other bytes: a
    value or a type changed or dropped anywhere in a record, a file cut short or with a space more), one fault per
    attempt, then a clean attempt runs. After every put, a complete status as written names report files that match
    it. After each attempt: one that exits 0 left the date complete; a status as written has the date's one brief id
    and run, it is the next revision of the record its attempt found, and it is trusted complete exactly when it says
    complete, its report matching the run's checkpoint; the brief never fails and says complete exactly then; and the
    date before stays byte for byte as it was, still the fallback. In the end the date is complete (and a rerun
    writes nothing), unless its status was stored wrong so that no reader can trust it: no attempt writes over that."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs = _measured(base, screened, root, draws)
        bucket = Bucket()
        old = date(2027, 1, 5)  # a complete date published earlier (the same run replayed): the fallback
        common = ["--run-id", RUN_ID, "--runs-root", str(runs), "--pool-root", str(root / "pool")]
        assert _run(parse("--date", old.isoformat(), *common), bucket) == 0
        older = dict(bucket.objects)
        bucket.check = lambda: _complete_names_its_report(bucket, DAY)
        args, key = parse("--date", DAY.isoformat(), *common), nightly.date_prefix(DAY) + nightly.STATUS_JSON
        last: tuple = (None, None)  # the date's record after the previous attempt: its revision (readable), its bytes
        code = None
        for at, kind, how, i, value in [*faults, CLEAN]:
            _arm(bucket, at, kind, how, i, value)
            code = _run(args, bucket)
            assert code in (None, 0, nightly.EXIT_FAILED, nightly.EXIT_INTERRUPTED)
            assert {k: v for k, v in bucket.objects.items() if k in older} == older  # the old date as it was
            assert nightly.last_complete(bucket, DAY).run_date == old
            pub, raw = nightly.read_date(bucket, DAY), bucket.objects.get(key)
            if code == 0:
                assert pub.complete
            if raw is not None and key not in bucket.wrong:  # the status as an attempt wrote it
                s = pub.status
                assert (s["brief_id"], s["run_id"], s["run_date"]) == ("alphalab-2027-01-12", RUN_ID, "2027-01-12")
                assert pub.complete == (s["state"] == "complete"), pub.problem
                if isinstance(last[0], int) and not isinstance(last[0], bool):
                    assert s["revision"] > last[0] if raw != last[1] else s["revision"] == last[0]
            if pub.complete:
                rep, _, md = report_files(bucket, pub)
                nightly.check_report(rep, RunState.resume(RUN_ID, runs), md.decode("utf-8"))
            last = (pub.status["revision"] if pub.status else None, raw)
            b = nightly.brief(bucket, DAY, now=NIGHT)
            private(b, bucket=bucket)
            assert (b["state"] == "complete") == pub.complete and b["brief_id"] == "alphalab-2027-01-12"
            if b["link"] is not None and not pub.complete:  # the page it links shows the revision it read
                assert bucket.signed[-1][0] == pub.page  # signed last, after the fallback's link
                assert bucket.objects[pub.page].decode("utf-8") == nightly.render_status(pub.status)
        final = nightly.read_date(bucket, DAY)
        if final.complete:
            puts = len(bucket.puts)
            assert _run(args, bucket) == 0 and len(bucket.puts) == puts  # and again: nothing to do, no second brief
        else:  # only a status stored wrong stops the date, and no attempt writes over it blindly
            assert code == nightly.EXIT_FAILED and key in bucket.wrong
            assert final.status is None or final.status["run_id"] != RUN_ID


WRITE_FAULT = st.one_of(st.none(), st.tuples(st.integers(1, 10), st.sampled_from(["fail", "interrupt", "kill", "garble"]),
                                             st.sampled_from(HOW), st.integers(0, 2000), VALUES))
WRITTEN = "2027-01-12T07:00:00+00:00"  # both writers' reports written "in the same second": identical bytes
ATTEMPT_ID = "3f2a9c0e7b1d4e8fa6c5b2d1e0f9a8b7"  # each attempt's id: this one with its k-th character changed


@PROPERTY
@given(draws=OUTCOMES, at=st.integers(1, 30), elsewhere=st.booleans(), fault=WRITE_FAULT, a_fault=WRITE_FAULT,
       shared=st.integers(0, 31))
# a clean attempt's operations: 1-5 reads, then each status write is a check (get), its page and status.json (puts);
# 15 report.json put, 16 its read-back, 17 report.md put, 18 its read-back, 19-21 the complete status, 22-25 read-back
@example(draws=[(1.0, 0)] * 6, at=21, elsewhere=True, fault=None, a_fault=None, shared=31)  # B just before A names it
@example(draws=[(1.0, 0)] * 6, at=21, elsewhere=True, fault=(9, "kill", "space", 0, None), a_fault=None, shared=31)
@example(draws=[(1.0, 0)] * 6, at=21, elsewhere=False, fault=None, a_fault=None, shared=31)
@example(draws=[(1.0, 0)] * 6, at=12, elsewhere=True, fault=(7, "interrupt", "space", 0, None), a_fault=None, shared=31)
@example(draws=[(1.0, 0)] * 6, at=1, elsewhere=True, fault=(3, "fail", "space", 0, None), a_fault=None, shared=31)
# the review's case: B completes while A's report.md upload (A's 8th put) is in flight; A's upload lands cut short
@example(draws=[(1.0, 0)] * 6, at=17, elsewhere=True, fault=None, a_fault=(8, "garble", "truncate", 0, None), shared=31)
# the third review's: the two attempts' ids share their first 12 characters
@example(draws=[(1.0, 0)] * 6, at=17, elsewhere=True, fault=None, a_fault=(8, "garble", "truncate", 0, None), shared=12)
@example(draws=[(1.0, 0)] * 6, at=15, elsewhere=True, fault=(8, "garble", "truncate", 0, None), a_fault=None, shared=31)
@example(draws=[(1.0, 0)] * 6, at=17, elsewhere=True, fault=(10, "garble", "bump", 3, None), a_fault=None, shared=31)
def test_two_writers_for_one_date_never_leave_a_complete_status_naming_other_bytes(base, screened, draws, at,
                                                                                    elsewhere, fault, a_fault, shared):
    """Writer A and writer B: attempts for the same date and run from two runs roots whose reports come out byte for
    byte the same, their attempt ids the same in their first ``shared`` characters, each perhaps failing,
    interrupted, killed or stored wrong (other bytes, values or types, cut short) at one of its puts. B runs in full
    just before A's ``at``-th bucket operation (after A, when A has fewer). On one machine, B is refused while A
    runs, and writes nothing. On two (no lock in common): after every put, a complete status as written names a
    report that matches it; a writer that exits 0 leaves the date complete as it returns; a writer that looks at the
    date after the other replaced its status writes no record over it; the date before is untouched and stays the
    fallback; and one more clean attempt leaves the date complete, its report matching the run's checkpoint, unless a
    status was stored so wrong that no reader can trust it: no attempt writes over that."""
    real_build = report_module.build
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        mp.setattr(report_module, "build", lambda state, pool=None, *, written_at=None: real_build(
            state, pool, written_at=WRITTEN))
        ids = (ATTEMPT_ID[:shared] + "0123456789abcdef"[k] + ATTEMPT_ID[shared + 1:] for k in itertools.count())
        mp.setattr(nightly, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=next(ids))))
        root = Path(tmp)
        runs = _measured(base, screened, root, draws)
        runs_b = root / "runs-b"
        shutil.copytree(runs, runs_b)  # the same run's records in another runs root
        bucket, old = Bucket(), date(2027, 1, 5)
        key = nightly.date_prefix(DAY) + nightly.STATUS_JSON

        def args(where: Path, day: date = DAY):
            return parse("--date", day.isoformat(), "--run-id", RUN_ID, "--runs-root", str(where), "--pool-root",
                         str(root / "pool"))

        here, there = root / "locks", root / ("locks-elsewhere" if elsewhere else "locks")
        assert _run(args(runs, old), bucket, locks=here) == 0
        older = dict(bucket.objects)
        bucket.check = lambda: _complete_names_its_report(bucket, DAY)
        b: dict = {}

        def writer_b() -> None:
            puts, start, during = len(bucket.puts), len(bucket.log), "a" not in b
            b["a_read"] = ("get", key) in bucket.log  # A had read the date's status (before B, only A reads it)
            last = bucket.log[-1] if bucket.log else ("", "")  # A's last operation before B: was A mid-write?
            b["mid_write"] = last == ("get", key) or (last[0] == "put" and _plain(last[1]).startswith("status-r"))
            pending = (bucket.fail_at, bucket.fault, bucket.garble_at, bucket.garble)  # A's own fault, if not yet hit
            _arm(bucket, *(fault or (None, None)))
            b["code"] = _run(args(runs_b), bucket, locks=there)
            n = len(bucket.puts) - puts
            bucket.fail_at, bucket.fault, bucket.garble_at, bucket.garble = pending
            bucket.fail_at = None if bucket.fail_at is None else bucket.fail_at + n  # still A's k-th put
            bucket.garble_at = None if bucket.garble_at is None else bucket.garble_at + n
            b["puts"], b["during"], b["end"] = n, during, len(bucket.log)
            b["records"] = bucket.log[start:].count(("put", key))  # the date's status records B stored
            if b["code"] == 0:
                assert nightly.read_date(bucket.view(), DAY).complete

        _arm(bucket, *(a_fault or (None, None)))
        bucket.hook = (bucket.ops + at, writer_b)
        b["a"] = a = _run(args(runs), bucket, locks=here)
        _arm(bucket, None, None)
        assert a in (None, 0, nightly.EXIT_FAILED, nightly.EXIT_INTERRUPTED)
        if a == 0:
            assert nightly.read_date(bucket.view(), DAY).complete
        if b.get("during") and b["a_read"] and b["records"] and not b["mid_write"]:
            # B replaced the status A had read, and A looks at the date next only after that: A stops, writing no
            # record over B's (mid-write, A's write in flight replaces B's record and A goes on as its owner)
            assert ("put", key) not in bucket.log[b["end"]:]
        if bucket.hook is not None:  # A was done first: B runs after it
            bucket.hook = None
            writer_b()
            _arm(bucket, None, None)
        if not elsewhere and b["during"]:  # one machine: one writer per destination
            assert (b["code"], b["puts"]) == (nightly.EXIT_FAILED, 0)
        assert b["code"] in (None, 0, nightly.EXIT_FAILED, nightly.EXIT_INTERRUPTED)
        reports = [r / RUN_ID / nightly.REPORT_JSON for r in (runs, runs_b)]
        if all(r.is_file() for r in reports):  # the case of the review: the same bytes from both writers
            assert reports[0].read_bytes() == reports[1].read_bytes()
        assert {k: v for k, v in bucket.objects.items() if k in older} == older
        assert nightly.last_complete(bucket, DAY).run_date == old
        code = _run(args(runs), bucket, locks=here)
        pub = nightly.read_date(bucket, DAY)
        if not pub.complete:  # only a status stored wrong stops the date, and no attempt writes over it blindly
            assert code == nightly.EXIT_FAILED and key in bucket.wrong
            assert pub.status is None or pub.status["run_id"] != RUN_ID
            return
        assert code == 0
        rep, _, md = report_files(bucket, pub)
        nightly.check_report(rep, RunState.resume(RUN_ID, runs), md.decode("utf-8"))
        rec = nightly.brief(bucket, DAY, now=NIGHT)
        private(rec, bucket=bucket)
        assert rec["state"] == "complete"


OLD, MID, NEXT = date(2027, 1, 5), DAY - timedelta(days=1), DAY + timedelta(days=1)


@pytest.fixture
def dates_published(base, screened, tmp_path):
    """The measured run published for OLD and MID (complete), DAY (stopped while reporting) and NEXT (failed there),
    the night after NEXT; ``run(day, bucket)``: an attempt for a date at that night."""
    runs = _measured(base, screened, tmp_path, [(1.0, 0)] * 6)
    common = ["--run-id", RUN_ID, "--runs-root", str(runs), "--pool-root", str(tmp_path / "pool")]
    night = NIGHT + timedelta(days=1)

    def run(day: date, bucket: Bucket, **kw) -> int | None:
        return _run(parse("--date", day.isoformat(), *common), bucket, clock=lambda: night, **kw)

    bucket = Bucket()
    assert run(OLD, bucket) == 0 and run(MID, bucket) == 0
    assert run(DAY, bucket, report=lambda a, opened=None: nightly.EXIT_INTERRUPTED) == nightly.EXIT_INTERRUPTED
    assert run(NEXT, bucket, report=lambda a, opened=None: nightly.EXIT_FAILED) == nightly.EXIT_FAILED
    return SimpleNamespace(objects=dict(bucket.objects), runs=runs, run=run, now=night + timedelta(hours=1))


@settings(PROPERTY, max_examples=200)
@given(target=st.sampled_from([MID, DAY, NEXT]), data=st.data())
def test_a_status_with_any_value_or_type_corrupted_never_breaks_a_reader(dates_published, target, data):
    """Any one node of a date's status record (any field, at the record or in one of its attempts, its page or report
    manifest, its summary) given another value or type, dropped or bumped to a valid-looking neighbour (another
    revision, attempt or count), or the record cut short or with a space more: reading the date, and the brief of
    every date, never fail and stay private; the date is trusted complete only with a report that matches it (its
    brief's picks are that report's); a page the brief links shows the very record the brief read; the latest
    verified date before each morning stays its fallback; and a record no reader can trust is never written over."""
    t = dates_published
    bucket = Bucket()
    bucket.objects = dict(t.objects)
    key = nightly.date_prefix(target) + nightly.STATUS_JSON
    paths = list(_paths(json.loads(bucket.objects[key])))
    how, i = data.draw(st.sampled_from(HOW), "how"), data.draw(st.integers(0, len(paths) - 1), "node")
    bucket.objects[key] = corrupt(bucket.objects[key], how, i, data.draw(VALUES, "value"))
    pub = nightly.read_date(bucket, target)
    for day in (OLD, MID, DAY, NEXT, NEXT + timedelta(days=1)):
        rec = nightly.brief(bucket, day, now=t.now)
        private(rec, bucket=bucket)
        assert rec["state"] in ("complete", "running", "stopped", "failed", "missing")
        want = max((d for d in (OLD, MID) if d < day and (d != target or pub.complete)), default=None)
        assert (rec["last_complete"] or {}).get("run_date") == (want.isoformat() if want else None)
    rec = nightly.brief(bucket, target, now=t.now)
    if pub.complete:
        rep, _, md = report_files(bucket, pub)
        assert pub.report == rep and pub.status["summary"] == nightly.summarize(rep)
        nightly.check_report(rep, RunState.resume(RUN_ID, t.runs), md.decode("utf-8"))
        assert rec["state"] == "complete" and rec["picks"] == nightly.summarize(rep)["picks"]
    elif pub.status is None:
        assert rec["state"] == "missing" and rec["reason"].endswith("is not readable") and rec["link"] is None
        before = dict(bucket.objects)
        assert t.run(target, bucket) == nightly.EXIT_FAILED and bucket.objects == before
    elif rec["link"] is not None:  # the page of the very record the brief read
        assert _last_signed(bucket) == pub.page == pub.status["page"]["key"]
        assert bucket.objects[pub.page].decode("utf-8") == nightly.render_status(pub.status)
        assert rec["revision"] == pub.status["revision"] and f"revision {rec['revision']}" in rec["link"]["what"]


@settings(PROPERTY, max_examples=30)
@given(change=st.one_of(
    st.integers(0, 1439).map(lambda n: ("updated_at", f"0001-01-01T00:00:00+{n // 60:02}:{n % 60:02}")),
    st.integers(1, 1439).map(lambda n: ("updated_at", f"9999-12-31T23:59:59-{n // 60:02}:{n % 60:02}")),
    st.tuples(st.sampled_from(["reason", "next_action", "detail"]),
              st.characters(min_codepoint=0xd800, max_codepoint=0xdfff).map(lambda ch: f"Before {ch} after")),
))
@example(change=("updated_at", "0001-01-01T00:00:00+00:00"))
@example(change=("reason", "\ud800"))
def test_an_unrenderable_status_keeps_the_last_complete_report(dates_published, change):
    """Timestamps that overflow during rendering and text that cannot be encoded make the status unreadable."""
    t = dates_published
    bucket = Bucket()
    bucket.objects = dict(t.objects)
    previous, fallback = nightly.read_date(bucket, DAY), nightly.last_complete(bucket, DAY)
    attempt = nightly.Attempt(bucket, DAY, RUN_ID, nightly.PREFIX, previous, fallback, lambda: t.now)
    status = attempt.write("running", "search")
    field, value = change
    status[field] = value
    key = nightly.date_prefix(DAY) + nightly.STATUS_JSON
    bucket.objects[key] = json.dumps(status).encode("utf-8")  # JSON can escape even a lone surrogate
    pub = nightly.read_date(bucket, DAY)
    rec = nightly.brief(bucket, DAY, now=t.now)
    json.dumps(rec, ensure_ascii=False).encode("utf-8")
    assert pub.status is None and rec["state"] == "missing" and rec["link"] is None
    assert rec["last_complete"]["run_date"] == MID.isoformat()
    before = dict(bucket.objects)
    assert t.run(DAY, bucket) == nightly.EXIT_FAILED and bucket.objects == before


HEX32 = st.text("0123456789abcdef", min_size=32, max_size=32)


@given(a=HEX32, b=HEX32, shared=st.integers(0, 31), revision=st.integers(1, 50), data=st.binary(max_size=8))
@example(a="0" * 32, b="0" * 31 + "1", shared=12, revision=1, data=b"same")  # the third review's
def test_two_attempts_never_share_a_report_or_page_key_whatever_their_ids_share(a, b, shared, revision, data):
    """Report and page keys are one-to-one in the attempt id: two attempts whose ids share any prefix (or are
    otherwise alike) never name the same object, even with the same revision and byte for byte the same files."""
    b = a[:shared] + b[shared:]
    if a == b:
        return
    base = nightly.date_prefix(DAY)
    assert not set(nightly.report_keys(base, a, data)) & set(nightly.report_keys(base, b, data))
    assert nightly.page_key(base, revision, a, data) != nightly.page_key(base, revision, b, data)


def _last_signed(bucket: Bucket) -> str:
    """The key of the brief's last signed link: the run status page's, signed after the fallback's."""
    return bucket.signed[-1][0]


@given(run_id=st.from_regex(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", fullmatch=True))
@example(run_id="r" + "0123456789abcdef" * 7 + "x" * 15)  # 128 characters, which look like a secret to the redactor
@example(run_id="a" * 40)
@example(run_id="Z")
def test_any_run_id_the_cli_accepts_is_a_readable_status(run_id):
    """Every run id ``alab search run`` accepts (``run_state._check_id``), of any length it allows, makes a status
    record readers accept and its attempt can go on writing; the brief carries it."""
    from alphalab.search.run_state import _check_id

    _check_id("run id", run_id)
    bucket = Bucket()
    att = nightly.Attempt(bucket, DAY, run_id, nightly.PREFIX, None, None, lambda: NIGHT)
    att.write("running", "search")
    att.write("stopped", reason="A synthetic stop", next_action="Rerun it")
    pub = nightly.read_date(bucket, DAY)
    assert pub.status is not None and pub.status["run_id"] == run_id and pub.page is not None, pub.problem
    assert nightly.brief(bucket, DAY, now=NIGHT)["run_id"] == run_id


# a pick's private detail (its expression and region drawn), and words an idea may hold
FIELDS = ("low", "cap", "vwap", "open", "adv20", "ts_rank(close, 20) - rank(volume)")
REGIONS = ("USA", "CHN", "EUR", "JPN", "KOR")
WORDS = ("Momentum", "in", "small", "firms", "reverses", "after", "earnings", "news,", "and", "value", "spreads",
         "widen", "Doe", "Roe", "(2001),", "card", "H1", "over", "20", "days.", "subindustry", "peers", "R&D",
         "mean-reversion", "2014-2023", "U.S.", "e.g.", "20%", "lower", "capital", "opened", "Is", "it", "real?")
TERMS = ("close", "returns", "volume", "x", "2", "rank")
OPS = ("+", "*", "/", "^", "<", ">", "==", "!=", ">=", "<=", "&&", "||", "-")
MARKERS = st.one_of(
    st.sampled_from(["SUBINDUSTRY", "TOP3000", "Region: USA", "Neutralization: Subindustry", "decay: 4",
                     "Returns has no year file for 2024", "https://example.invalid/p", "www.example.com",
                     "sk-synthetic0key0abcdef", "password=hunter22", "close_price", "{x}", "a <b>", "$5", "#3",
                     "me@example.com", "x|y", "a;b", "`x`", "A" * 44, "rank(volume)"]),
    st.builds(lambda a, op, b: f"{a} {op} {b}", st.sampled_from(TERMS), st.sampled_from(OPS),
              st.sampled_from(TERMS)),  # arithmetic
    st.builds(lambda a, op, b: f"{a}{op}{b}", st.sampled_from(TERMS), st.sampled_from(OPS[:-1]),
              st.sampled_from(TERMS)),
    st.builds(lambda a, b, c: f"{a} ? {b} : {c}", st.sampled_from(TERMS), st.sampled_from(TERMS),
              st.sampled_from(TERMS)),
    st.builds(lambda h, tld, p: f"{h}.{tld}{p}", st.sampled_from(["example", "arxiv", "ssrn", "my-site", "x2"]),
              st.sampled_from(["invalid", "org", "com", "io"]), st.sampled_from(["", "/paper", "/a/b?x=1"])),  # bare
    st.builds(lambda labels, tld, p: ".".join([*labels, tld]) + p,  # a host with labels of any length (x.io)
              st.lists(st.text("abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=6), min_size=1,
                       max_size=3),
              st.text("abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=6), st.sampled_from(["", "/paper", "."])),
    st.builds(lambda a: ".".join(map(str, a)), st.lists(st.integers(0, 255), min_size=4, max_size=4)),  # 10.0.0.1
)
# the significant digits of a decimal setting below one: 1 to 15 of them (more than ``:g``'s six, and few enough that
# the float writes back with these digits), the first and last not zero
DIGITS = st.from_regex(r"[1-9](?:[0-9]{0,13}[1-9])?", fullmatch=True)
# zeros after the point before them: up to 3 JSON writes the float in fixed point (0.0001234567), from 4 in scientific
# notation (1.234567e-05)
ZEROS = st.integers(0, 12)
# settings values of each type a pick may carry, none equal to a number the plain words hold (20, 2001, 2014, 2023)
SETTING_VALUES = st.one_of(st.integers(0, 512).filter(lambda n: n not in (20, 2001, 2014, 2023)),
                           st.integers(1, 99).map(lambda n: n / 100),
                           st.builds(lambda z, d: float(f"0.{'0' * z}{d}"), ZEROS, DIGITS),
                           st.booleans(), st.sampled_from(["ON", "OFF", "FAST", "TOP3000"]))


def _spellings(v) -> set[str]:
    """How a settings value reads in text, built here rather than by ``nightly._forms``: as JSON writes it
    (``0.1234567``, ``7.192834561e-07``, ``4``, ``true``, ``USA``), a decimal below one also written out in full
    (``0.0000007192834561``), and that without its leading zero (``.1234567``, ``.0000007192834561``)."""
    s = v if isinstance(v, str) else json.dumps(v)
    out = {s}
    if isinstance(v, float) and "e-" in s:  # 7.192834561e-07: the point moves 7 places left
        mantissa, places = s.split("e-")
        s = "0." + "0" * (int(places) - 1) + mantissa.replace(".", "")
        out.add(s)
    return out | {s[1:]} if s.startswith("0.") else out


@given(words=st.lists(st.sampled_from(WORDS), min_size=1, max_size=12), at=st.integers(0, 12), data=st.data())
def test_an_idea_with_any_private_text_in_it_is_never_carried(words, at, data):
    """Plain words (with a hyphen inside a word, R&D, 20%, e.g., U.S., a question) are carried as written; the same
    words with any of the pick's private detail anywhere in them are not: its expression, however short and in any
    case, a settings value of any type as it may be written however short (``USA``, ``4``, ``0.17``, ``.17``,
    ``true``), a settings line, its coverage reason; nor with arithmetic, a ternary, code, markup, a link or a bare
    host name with labels of any length (``x.io``), an address or a secret."""
    expr, region = data.draw(st.sampled_from(FIELDS), "expression"), data.draw(st.sampled_from(REGIONS), "region")
    decay, truncation, flag = (data.draw(SETTING_VALUES, name) for name in ("decay", "truncation", "flag"))
    pick = {"detail": {"expression": expr,
                       "settings": {"region": region, "universe": "TOP3000", "neutralization": "SUBINDUSTRY",
                                    "decay": decay, "truncation": truncation, "visualization": flag,
                                    "nanHandling": "ON"},
                       "settings_ui": f"Region: {region}\nUniverse: TOP3000\nNeutralization: Subindustry\nDecay: 4"},
            "held_out": {"coverage": "returns has no year file for 2024"}}
    items = nightly._private(pick)
    plain = " ".join(words)
    assert nightly.public_text(plain, items) == plain
    spelled = {w for v in (decay, truncation, flag) for w in _spellings(v)}  # built here, in full precision
    written = sorted(spelled | {w for v in (decay, truncation, flag) for w in nightly._forms(v)})
    marker = data.draw(st.one_of(MARKERS, st.sampled_from([expr, expr.upper(), expr.capitalize(), region, *written])),
                       "marker")
    host = data.draw(st.from_regex(r"[a-z0-9](?:[a-z0-9-]{0,10}[a-z0-9])?\.[a-z]{2,8}", fullmatch=True), "host")
    for fragment in (host, *written, marker):
        assert nightly.public_text(" ".join([*words[:at], fragment, *words[at:]]), items) is None, fragment
    assert nightly.public_text(plain + "\n" * 3 + "  ", items) == plain  # on one line
    assert nightly.public_text(None, items) is None and nightly.public_text("", items) is None


@given(zeros=ZEROS, digits=DIGITS, words=st.lists(st.sampled_from(WORDS), min_size=1, max_size=12),
       at=st.integers(0, 12))
@example(zeros=0, digits="1234567", words=["Use", "of", "the", "book."], at=1)  # the fourth review's: .1234567
@example(zeros=6, digits="7192834561", words=["Use", "of", "the", "book."], at=1)  # the fifth's: .0000007192834561
@example(zeros=3, digits="1234567", words=["Use", "of", "the", "book."], at=1)  # JSON's last fixed point
@example(zeros=4, digits="1234567", words=["Use", "of", "the", "book."], at=1)  # its first scientific notation
def test_a_decimal_setting_of_any_size_is_never_carried_in_any_spelling(zeros, digits, words, at):
    """A truncation below one with 1 to 15 significant digits after 0 to 12 zeros (``0.1234567``,
    ``0.0000007192834561``) is not carried in an idea as JSON writes it (fixed point or, from four zeros, scientific
    notation: ``7.192834561e-07``), written out in full, or that without its leading zero (``.0000007192834561``):
    the full spellings built here from its zeros and digits, not by the filter (``:g`` would round it to six
    digits). The same words with a decimal of another first digit in its place (``.0000009192834561``) are carried."""
    spelled = f"0.{'0' * zeros}{digits}"
    truncation = float(spelled)
    written = json.dumps(truncation)
    assert ("e-" in written) == (zeros >= 4)  # both sides of JSON's switch to scientific notation
    assert written.split("e")[0].replace(".", "").lstrip("0") == digits  # the float writes back with these digits
    pick = {"detail": {"expression": "rank(close)",
                       "settings": {"region": "USA", "truncation": truncation, "nanHandling": "ON"},
                       "settings_ui": f"Region: USA\nTruncation: {written}"},
            "held_out": {"coverage": "returns has no year file for 2024"}}
    items = nightly._private(pick)
    # another number of the same shape, its first digit neither this one's nor the one :g may round it up to
    first = "345678912"["123456789".index(digits[0])]
    other = f".{'0' * zeros}{first}{digits[1:]}"
    for fragment, carried in ((spelled, False), (spelled[1:], False), (written, False), (other, True)):
        text = " ".join([*words[:at], fragment, *words[at:]])
        assert nightly.public_text(text, items) == (text if carried else None), fragment


def _count(name: str):
    return lambda r, i: r["counts"].__setitem__(name, r["counts"][name] + 1)


def _not_from_the_pool(rep: dict) -> dict:
    """``rep`` as ``report.build`` gives it without the pool: no pool status, no copy block."""
    out = copy.deepcopy(rep)
    for s in out["survivors"]:
        if s.get("pool"):
            s["pool"]["status"] = None
        s["detail"]["pool_export"] = None
    return out


MUTATIONS = (  # (what, change, caught by the fields read straight from the run's records, whatever report.build says)
    ("count", _count("trials_charged"), True),
    ("count", _count("short_coverage"), True),
    ("count", _count("variants_declared"), True),
    ("count", _count("variants_eligible"), True),
    ("count", _count("variants_screened"), True),
    ("count", _count("attempts"), True),
    ("count", _count("hypotheses_generated"), True),
    ("count", _count("hypotheses_shortlisted"), True),
    ("count", _count("budget"), True),
    # a value of another type that compares equal (21.0 == 21, True == 1), even when the builder emits it
    ("count", lambda r, i: r["counts"].__setitem__("survivors", float(r["counts"]["survivors"])), True),
    ("count", lambda r, i: r["counts"].__setitem__("variants_declared", float(r["counts"]["variants_declared"])),
     True),
    ("count", lambda r, i: r["counts"].__setitem__("budget", float(r["counts"]["budget"])), True),
    ("rank", lambda r, i: r["survivors"][i].__setitem__("rank", float(r["survivors"][i]["rank"])), True),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__(
        "sessions", float(r["survivors"][i]["held_out"]["sessions"])), True),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__(
        "short", int(r["survivors"][i]["held_out"]["short"])), True),
    ("ranking", lambda r, i: r["survivors"].insert((i + 1) % len(r["survivors"]), r["survivors"].pop(i)), True),
    ("ranking", lambda r, i: r["survivors"].pop(i), True),
    ("reason", lambda r, i: r["survivors"][i].__setitem__("reason", "an invented reason"), True),
    ("idea", lambda r, i: r["survivors"][i]["detail"].__setitem__("statement", "An invented idea."), True),
    ("source", lambda r, i: r["survivors"][i]["detail"].__setitem__("source", "Nobody (2099)"), True),
    ("expression", lambda r, i: r["survivors"][i]["detail"].__setitem__("expression", "rank(close)"), True),
    ("settings", lambda r, i: r["survivors"][i]["detail"]["settings"].__setitem__("decay", 99), True),
    ("settings block", lambda r, i: r["survivors"][i]["detail"].__setitem__("settings_ui", "Decay: 99"), True),
    ("in-sample", lambda r, i: r["survivors"][i]["in_sample"].__setitem__("sharpe", 9.9), True),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("sharpe", 9.9), True),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("turnover", 0.99), True),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("end", "2030-01-01"), True),
    ("held-out", lambda r, i: r["survivors"][i]["held_out"].__setitem__("short", not r["survivors"][i]["held_out"]
                                                                        ["short"]), True),
    ("held-out", lambda r, i: r["survivors"][i].__setitem__("held_out", None), True),
    ("copy block", lambda r, i: r["survivors"][i]["detail"].__setitem__(
        "pool_export", r["survivors"][i]["detail"]["pool_export"].replace("Expression:\n", "Expression:\nrank(x) + ")),
     True),
    ("pool entry", lambda r, i: r["survivors"][i]["pool"].__setitem__("pool_id", "P999999"), True),
    ("holdout", lambda r, i: r["holdout"].__setitem__("sessions", r["holdout"]["sessions"] + 1), True),
    ("selection window", lambda r, i: r.__setitem__("selection_window", ["2010-01-04", r["selection_window"][1]]),
     True),
    ("first failures", lambda r, i: r.__setitem__("first_failures", {**r["first_failures"], "invented": 1}), True),
    ("run", lambda r, i: r.__setitem__("run_id", "other"), True),
    ("snapshot", lambda r, i: r.__setitem__("snapshot_key", "0" * 40), True),
    ("written at", lambda r, i: r.__setitem__("written_at", "yesterday"), False),
    ("a field", lambda r, i: r.__setitem__("note", "added"), False),
    ("a field", lambda r, i: r["survivors"][i].__setitem__("provider", "another"), False),
)


@PROPERTY
@given(draws=OUTCOMES, which=st.integers(0, len(MUTATIONS) - 1), pick=st.integers(0, 5))
@example(draws=[(1.0, 0)] * 6, which=2, pick=3)  # the review's wrong variants_declared
@example(draws=[(1.0, 0)] * 6, which=10, pick=0)  # the review's float variants_declared, emitted by the builder
@example(draws=[(1.0, 0)] * 6, which=17, pick=0)  # the review's invented reason
def test_any_change_to_a_report_is_caught_against_its_checkpoint(base, screened, draws, which, pick):
    """The report as built matches its checkpoint (and its Markdown); any one change to a field (a count or its type,
    the ranking, a pick's reason, idea, source, expression, settings, numbers, coverage, pool entry or copy block, the
    windows, the first failures, the run, the snapshot, the time it was written, a field added) does not. A change to
    a field the brief or the copy block uses is caught by the fields read straight from the run's records even when
    the report builder itself made it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        runs = _measured(base, screened, root, draws)
        state = RunState.resume(RUN_ID, runs)
        rep = json.loads(json.dumps(report_module.build(state, Pool(root / "pool", readonly=True))))
        nightly.check_report(rep, state, report_module.render(rep))
        what, change, from_records = MUTATIONS[which]
        bad = copy.deepcopy(rep)
        change(bad, pick)
        with pytest.raises(nightly.ReportMismatch):
            nightly.check_report(bad, state)
        if from_records:  # report.build itself wrong: the records still catch it
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(report_module, "build", lambda *a, **k: _not_from_the_pool(bad))
                with pytest.raises(nightly.ReportMismatch) as caught:
                    nightly.check_report(bad, state)
            assert "are not what the run's records give" not in str(caught.value)
        if report_module.render(bad) != report_module.render(rep):  # a change the page shows (not the settings dict)
            with pytest.raises(nightly.ReportMismatch, match="the Markdown is not the report rendered"):
                nightly.check_report(rep, state, report_module.render(bad))
