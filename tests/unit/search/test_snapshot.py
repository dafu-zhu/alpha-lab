"""load_snapshot on a small synthetic lake: windows, field eligibility, refusals, candidate gate, identity.

Calendar: 306 daily warm-up sessions in 2013, the 2nd and 16th of each month 2014-2023 (selection), four holdout
sessions in 2024, then one calendar session without data. Four securities. Field names are made up. ``fnd_vec`` is a
VECTOR field whose kind only 2024's meta JSON records (as in ENG-358).
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from alphalab.build.features_pv1 import FIELDS as PV1_FIELDS
from alphalab.build.universe import UniverseRule, rule_meta
from alphalab.fields.field_map import FieldSpec
from alphalab.lake.client import mirror_etag
from alphalab.search.snapshot import (
    HOLDOUT_START, SELECTION_END, SELECTION_START, UNIVERSES, MissingFields, SnapshotError, SnapshotMismatch,
    load_snapshot,
)
from alphalab.sim.engine import WARMUP_SESSIONS, simulate
from alphalab.sim.metrics import metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore, InputChanged, UnreadableInput
from tests.unit.sim.conftest import FakeLake, free_reads, programs, put_field, put_universe, render, write_calendar

WARMUP = [date(2013, 3, 1) + timedelta(days=i) for i in range(306)]  # through 2013-12-31
SELECTION = [date(y, m, d) for y in range(2014, 2024) for m in range(1, 13) for d in (2, 16)]
HOLDOUT = [date(2024, 1, 2), date(2024, 1, 16), date(2024, 2, 2), date(2024, 2, 16)]
CAL = WARMUP + SELECTION + HOLDOUT + [date(2024, 3, 4)]  # the last session has no data
DATA = CAL[:-1]
SECS = (1, 2, 3, 4)
GROUP_DTYPE = {f: pl.Int64 for f in ("sector", "industry", "subindustry", "exchange", "market", "country",
                                     "currency")}
CONV = replace(Conventions(), price_adjustment="raw")  # as configs/sim_conventions.yaml; back-adjusted is refused

# the fundamental published after its period end: sec 1's quarter ending 2015-12-31 is published on 2016-02-16
PERIOD_END, PUBLISHED = date(2015, 12, 31), date(2016, 2, 16)
EPS_RECORDS = [(s, date(2012, 12, 31), date(2013, 3, 1), float(s)) for s in SECS] + [(1, PERIOD_END, PUBLISHED, 10.0)]


def spec(fid, dataset, status, family="compustat_item", params=None):
    params = {"table": "q", "item": "x"} if params is None else params
    return FieldSpec(fid, dataset, "MATRIX", family, params, status)


FIELD_MAP = {
    "fnd_eps": spec("fnd_eps", "fundamental6", ("approximated",)),
    "fnd_old": spec("fnd_old", "fundamental6", ("approximated",)),  # discontinued: no file after 2017
    "fnd_brain": spec("fnd_brain", "fundamental6", ("brain_only",), "brain_only", {}),
    "fnd2_note": spec("fnd2_note", "fundamental2", ("replicated",), "xbrl_fact", {"freq": "q"}),
    "fnd2_spliced": spec("fnd2_spliced", "fundamental2", ("approximated",)),
    "anl_x": spec("anl_x", "analyst4", ("approximated",)),
    "fnd_vec": FieldSpec("fnd_vec", "fundamental6", "VECTOR", "compustat_item", {"table": "q", "item": "v"},
                         ("approximated",)),
}
EXCLUDE = {"fnd2_spliced": "two recipes in one series"}


def pv1_value(field, s, i):
    if field == "returns":
        return ((s * 7 + i * 3) % 11 - 5) / 1000
    if field in ("adjfactor", "_cumfacshr", "split", "market", "country", "currency", "exchange"):
        return 1
    if field in ("sector", "industry", "subindustry"):
        return 10 if s <= 2 else 20
    if field == "dividend":
        return 0.0
    if field in ("volume", "adv20"):
        return 1e6
    if field in ("cap", "sharesout"):
        return 1e8 * s
    return 10.0 * s + i / 100  # open, high, low, close, vwap, _vwap_all


def pit_rows(records, dates):
    """(date, sec, value) rows of point-in-time records (sec, period_end, published, value): a value is known from
    the first session on or after its publication, whatever its period end."""
    rows = []
    for s in SECS:
        mine = sorted((r for r in records if r[0] == s), key=lambda r: r[2])
        for d in dates:
            known = [r for r in mine if r[2] <= d]
            if known:
                rows.append((d, s, known[-1][3]))
    return rows


def build(root, cal=CAL):
    """The synthetic lake on calendar ``cal``: data on every session but the last."""
    data = cal[:-1]
    write_calendar(root, cal)
    for f in PV1_FIELDS:
        put_field(root, f, [(d, s, pv1_value(f, s, i)) for i, d in enumerate(data) for s in SECS],
                  GROUP_DTYPE.get(f, pl.Float64))
    put_field(root, "fnd_eps", pit_rows(EPS_RECORDS, data))
    put_field(root, "fnd_old", [(d, s, 1.0 * s) for d in data if d.year <= 2017 for s in SECS])
    put_field(root, "fnd_brain", [(d, s, 1.0 * s) for d in data for s in SECS])
    put_field(root, "fnd2_note", [(d, s, 2.0 * s) for d in data for s in SECS if s != 4])  # sparse is fine
    put_field(root, "fnd2_spliced", [(d, s, 1.0 * s) for d in data for s in SECS])
    for name, members in (("top3000", SECS), ("top1000", SECS[:3]), ("top500", SECS[:2])):
        put_universe(root, name, [(d, s) for d in data for s in members])
    put_sp500(root, [(d, s) for d in data for s in SECS[:2]], data[-1])
    put_vector(root, "fnd_vec", [(d, s, [float(s), float(i % 7), None][: 1 + (i + s) % 3]) for i, d in enumerate(data)
                                 for s in SECS])
    (root / "features" / "fnd_vec" / "year=2024.meta.json").write_text(json.dumps({"kind": "VECTOR"}))


def put_vector(root, field, rows) -> None:
    """Write VECTOR ``field`` from (date, sec_id, list) rows: one year file per calendar year with a list column per
    security, and no meta JSON."""
    by_year: dict = {}
    for d, s, v in rows:
        by_year.setdefault(d.year, {}).setdefault(d, {})[s] = v
    for y, days in by_year.items():
        dates, secs = sorted(days), sorted({s for row in days.values() for s in row})
        out = root / "features" / field / f"year={y}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"date": pl.Series(dates, dtype=pl.Date),
                      **{str(s): pl.Series([days[d].get(s) for d in dates], dtype=pl.List(pl.Float64)) for s in secs}}
                     ).write_parquet(out)


def put_sp500(root, rows, cover: date) -> None:
    """TOPSP500 member files (not ranked: no rule) whose meta records the source's coverage end."""
    put_universe(root, "topsp500", rows, rule=None)
    for p in (root / "universe" / "topsp500").glob("year=*.parquet"):
        p.with_name(p.name.replace(".parquet", ".meta.json")).write_text(json.dumps({"coverage_end": str(cover)}))


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    root = tmp_path_factory.mktemp("lake")
    build(root)
    return root


@pytest.fixture
def root(base, tmp_path):
    """A private copy of the lake, for tests that change it."""
    return shutil.copytree(base, tmp_path / "alphalab")


def load(root, snapshot_id="hist-test", **kw):
    return load_snapshot(snapshot_id, FeatureStore(root), CONV, field_map=FIELD_MAP, exclude=EXCLUDE, **kw)


@pytest.fixture(scope="module")
def snap(base):
    """The snapshot of the unchanged lake, shared by the tests that only read it."""
    return load(base)


def test_windows_are_explicit_and_report_the_covered_sessions(snap):
    sel, hold = snap.selection, snap.holdout
    assert (sel.start, sel.end) == (SELECTION_START, SELECTION_END) == (date(2014, 1, 1), date(2023, 12, 31))
    assert (sel.first_session, sel.last_session, sel.sessions) == (date(2014, 1, 2), date(2023, 12, 16), 240)
    assert sel.scored_sessions == 238  # less 2020-03-02 and 2020-03-16 (the conventions' excluded window)
    assert sel.warmup_start == CAL[CAL.index(date(2014, 1, 2)) - WARMUP_SESSIONS] == date(2013, 3, 7)
    assert (hold.start, hold.end) == (HOLDOUT_START, None)
    # the holdout ends on the last session with returns, not on the calendar's last session (2024-03-04)
    assert (hold.first_session, hold.last_session, hold.sessions, hold.scored_sessions) == (
        date(2024, 1, 2), date(2024, 2, 16), 4, 4)
    assert hold.warmup_start == CAL[CAL.index(date(2024, 1, 2)) - WARMUP_SESSIONS]
    assert sel.bound < hold.first_session  # no overlap
    assert snap.settings().startDate == "2014-01-01" and snap.settings().endDate == "2023-12-31"
    assert (snap.settings("holdout").startDate, snap.settings("holdout").endDate) == ("2024-01-01", "2024-02-16")


def test_search_fields_and_exclusion_reasons(snap):
    public = sorted(f for f in PV1_FIELDS if not f.startswith("_"))
    assert len(public) == 20
    assert snap.fields == tuple(sorted([*public, "fnd_eps", "fnd2_note", "fnd_vec"]))
    assert snap.excluded["fnd_old"] == "no year file for 2018-2023"
    assert snap.excluded["fnd_brain"] == "field map status brain_only"
    assert snap.excluded["fnd2_spliced"] == "two recipes in one series"
    assert snap.excluded["anl_x"] == "dataset analyst4 is not in this snapshot"
    assert snap.excluded["_vwap_all"] == snap.excluded["_cumfacshr"] == "a simulator input, not a search field"
    assert snap.universes == ("TOP3000", "TOP1000", "TOP500") and snap.universe == "TOP3000"
    assert snap.holdout_gaps == {} and snap.holdout_problems == ()  # the fixture's holdout is complete


def test_missing_field_stops_the_candidate_before_any_data_is_read(snap, monkeypatch):
    expr = "rank(fnd_old) - rank(close) + nope + _vwap_all"
    assert snap.missing(expr) == {
        "fnd_old": "no year file for 2018-2023",
        "nope": "not a known field",
        "_vwap_all": "a simulator input, not a search field",
    }
    assert snap.missing("rank(fnd_eps) - ts_mean(close, 5)") == {}

    def no_read(*a, **k):
        raise AssertionError("data was read")

    monkeypatch.setattr(snap.store, "load", no_read)
    with pytest.raises(MissingFields, match="3 field") as e:
        snap.simulate(expr)
    assert set(e.value.missing) == {"fnd_old", "nope", "_vwap_all"}


def test_reading_an_excluded_field_before_reassigning_it_is_stopped(snap, monkeypatch):
    expr = "fnd_brain = rank(fnd_brain); fnd_brain"  # reads the excluded field, then reuses its name
    assert snap.missing(expr) == {"fnd_brain": "field map status brain_only"}

    def no_read(*a, **k):
        raise AssertionError("data was read")

    monkeypatch.setattr(snap.store, "load", no_read)
    with pytest.raises(MissingFields, match="fnd_brain"):
        snap.simulate(expr)
    # a chain binds its first target only, so the second read of fnd_brain is the excluded field (ENG-308)
    chain = "scratch = fnd_brain = rank(open); rank(fnd_brain)"
    assert snap.missing(chain) == {"fnd_brain": "field map status brain_only"}
    with pytest.raises(MissingFields, match="fnd_brain"):
        snap.simulate(chain)


def test_a_local_named_like_an_excluded_field_runs_without_loading_it(snap, monkeypatch):
    loaded, load = [], snap.store.load

    def spy(field, *a, **k):
        loaded.append(field)
        return load(field, *a, **k)

    monkeypatch.setattr(snap.store, "load", spy)
    expr = "fnd_brain = rank(close); fnd_brain - 0.5"  # assigned before it is read: a local, not the field
    assert snap.missing(expr) == {}
    res = snap.simulate(expr)
    assert "close" in loaded and "fnd_brain" not in loaded and len(res.dates) == 238


GATE_NAMES = ("close", "fnd_eps", "fnd_brain", "fnd_old", "_vwap_all", "nope", "tmp")


@settings(max_examples=200, deadline=None)
@given(programs(GATE_NAMES))
def test_the_gate_names_every_read_of_a_field_the_snapshot_lacks(snap, program):
    src = render(program)
    assert set(snap.missing(src)) == free_reads(program) - set(snap.fields)


def test_fundamental_is_used_from_its_publication_not_its_period_end(snap):
    res = snap.simulate("fnd_eps", snap.settings(truncation=0.0))
    w = res.weights.select("date", "1")
    sign = {d: v for d, v in w.iter_rows()}
    # before publication sec 1 has the lowest value (short); with delay 1 the new value trades the session after
    for d in (date(2015, 12, 16), date(2016, 1, 2), date(2016, 1, 16), date(2016, 2, 2), PUBLISHED):
        assert sign[d] < 0, d
    for d in (date(2016, 3, 2), date(2016, 3, 16)):
        assert sign[d] > 0, d
    assert PERIOD_END not in sign  # not a session: the period end itself is never a trading signal date


@pytest.mark.parametrize("lag", [0, 1])
def test_a_selection_run_opens_no_holdout_file(root, monkeypatch, lag):
    """The simulator appends the first session after endDate to ``pnl_extended`` and, with zero PnL lag, evaluates
    the expression through it; for a run over the selection window that session is in the holdout (ENG-330)."""
    conv = replace(CONV, pnl_lag=lag)
    snap = load_snapshot("hist-test", FeatureStore(root), conv, field_map=FIELD_MAP, exclude=EXCLUDE)
    opened, real = [], snap.store._file
    monkeypatch.setattr(snap.store, "_file", lambda field, name: opened.append(name) or real(field, name))
    res = snap.simulate("rank(fnd_eps) - ts_mean(returns, 5)")
    assert opened and not [n for n in opened if n.startswith("year=2024")]
    assert res.pnl_extended["date"].to_list()[-1] == date(2023, 12, 16)


def test_selection_result_stops_before_the_holdout(snap):
    raw = simulate("rank(fnd_eps)", snap.settings(), snap.store, CONV)
    assert raw.pnl_extended["date"].to_list()[-1] == date(2024, 1, 2)  # the engine appends the first holdout day
    res = snap.simulate("rank(fnd_eps)")
    assert res.pnl_extended["date"].to_list() == res.pnl["date"].to_list() == res.dates
    assert res.dates[-1] == date(2023, 12, 16) and len(res.dates) == 238
    assert metrics(res) == metrics(res, extended=False)

    hold = snap.simulate("rank(fnd_eps)", snap.settings("holdout"))
    assert hold.dates == HOLDOUT and hold.pnl_extended["date"].to_list() == HOLDOUT  # 2024-03-04 has no data

    inner = snap.simulate("rank(fnd_eps)", SimSettings(startDate="2016-01-01", endDate="2016-06-30"))
    assert inner.pnl_extended["date"].to_list()[-1] == date(2016, 7, 2)  # inside selection: BRAIN-faithful


def test_settings_outside_the_snapshot_are_refused(snap):
    with pytest.raises(ValueError, match="not inside the selection window"):
        snap.simulate("rank(close)", SimSettings(startDate="2014-01-01", endDate="2024-02-16"))
    with pytest.raises(ValueError, match="not inside"):
        snap.simulate("rank(close)", SimSettings(startDate="2013-06-01", endDate="2014-06-30"))
    with pytest.raises(ValueError, match="come from the snapshot"):
        snap.settings(endDate="2024-02-16")
    with pytest.raises(ValueError, match="window must be"):
        snap.settings("all")
    with pytest.raises(ValueError, match="universe TOP1000 is not"):
        snap.simulate("rank(close)", SimSettings(universe="TOP1000"))
    with pytest.raises(ValueError, match="universe_override TOP200"):
        snap.simulate("rank(close)", universe_override="TOP200")
    sub = snap.simulate("rank(close)", universe_override="TOP500")
    assert set(sub.weights.columns[1:]) == {"1", "2", "3", "4"}
    assert not sub.weights.select("3", "4").to_numpy().any()  # positions only in TOP500 members


def test_back_adjusted_prices_are_refused(base):
    with pytest.raises(SnapshotError, match="price_adjustment must be 'raw'"):
        load_snapshot("hist-test", FeatureStore(base), Conventions(), field_map=FIELD_MAP, exclude=EXCLUDE)


def _same_selection(got, want):
    """What selection may use is the same: search fields, exclusions and the selection window."""
    assert got.fields == want.fields and dict(got.excluded) == dict(want.excluded) and got.selection == want.selection


HOLDOUT_DAYS = [d for d in DATA if d >= HOLDOUT_START]
EXPRS = ("rank(close)", "ts_delta(close, 3)", "rank(fnd_eps) - ts_mean(returns, 5)", "-ts_rank(vwap, 4)",
         "group_rank(open * volume, sector)", "ts_corr(close, adv20, 6) + rank(cap / sharesout)",
         "rank(dividend / close) + rank(split) + rank(adjfactor)", "rank(vec_avg(fnd_vec)) - rank(close)")
RUNS = (("close", 0), ("close", 1), ("close", 2), ("vwap", 1))  # (execution, pnl_lag); vwap needs lag 1


HOLDOUT_FIELDS = (*sorted(PV1_FIELDS), "fnd_eps")


def change_holdout(dst: Path, seed: int, mode: str, null_share: float, new_sec: bool) -> None:
    """Change the 2024 files of the lake at ``dst`` (hard links of the base lake: a changed file is unlinked first,
    so the base is untouched). Each pv1 field, fnd_eps and universe file is kept, rewritten or deleted: all
    rewritten (``mode`` "rewrite"), each deleted or kept ("delete") or any of the three ("mixed"), drawn from ``seed``.
    A rewritten field holds new values (a ``null_share`` of rows absent, returns always present; a fifth security
    with ``new_sec``); a rewritten TOP3000 holds new members (TOP1000's always among them); a rewritten TOPSP500
    records an earlier coverage end; a rewritten TOP1000 or TOP500 file is kept as it is. Then each 2024 meta JSON of
    a field (``fnd_vec``'s included) is kept, deleted or rewritten to record the other kind, or none (a
    metadata-only change). With ``mode`` "corrupt" (or "mixed"), a field or universe file may instead be truncated
    to an unreadable half; a meta JSON is then kept."""
    rng = np.random.default_rng(seed)
    secs = (*SECS, 5) if new_sec else SECS

    def action() -> str:
        if mode == "rewrite":
            return "rewrite"
        if mode == "delete":
            return "delete" if rng.random() < 0.5 else "keep"
        if mode == "corrupt":
            return "corrupt" if rng.random() < 0.5 else "keep"
        return ("keep", "rewrite", "delete", "corrupt")[int(rng.integers(4))]

    def corrupt(path: Path) -> None:
        body = path.read_bytes()
        path.unlink()  # a hard link of the base lake
        path.write_bytes(body[: len(body) // 2])

    for f in HOLDOUT_FIELDS:
        if (act := action()) == "keep":
            continue
        if act == "corrupt":
            corrupt(dst / "features" / f / "year=2024.parquet")
            continue
        for p in (dst / "features" / f).glob("year=2024.*"):
            p.unlink()
        if act == "delete":
            continue
        rows = []
        for d in HOLDOUT_DAYS:
            for s in secs:
                if f != "returns" and rng.random() < null_share:
                    continue
                v = (rng.normal(0, 0.05) if f == "returns" else int(rng.integers(1, 4)) * 10 if f in GROUP_DTYPE
                     else rng.uniform(0.1, 100.0))
                rows.append((d, s, v))
        put_field(dst, f, rows, GROUP_DTYPE.get(f, pl.Float64))
    for name in ("top3000", "top1000", "top500", "topsp500"):
        if (act := action()) == "keep" or (act == "rewrite" and name in ("top1000", "top500")):
            continue
        if act == "corrupt":
            corrupt(dst / "universe" / name / "year=2024.parquet")
            continue
        for p in (dst / "universe" / name).glob("year=2024.*"):
            p.unlink()
        if act == "rewrite" and name == "top3000":
            put_universe(dst, name, [(d, s) for d in HOLDOUT_DAYS
                                     for s in (*SECS[:3], *(s for s in secs[3:] if rng.random() < 0.5))])
        elif act == "rewrite":  # TOPSP500's source now ends inside the holdout
            put_sp500(dst, [(d, s) for d in HOLDOUT_DAYS for s in SECS[:2]], HOLDOUT_DAYS[int(rng.integers(3))])
    for meta in sorted((dst / "features").glob("*/year=2024.meta.json")):
        if (act := action()) in ("keep", "corrupt"):
            continue
        kind = json.loads(meta.read_text()).get("kind", "MATRIX")
        meta.unlink()
        if act == "rewrite":
            meta.write_text(json.dumps({"kind": "MATRIX" if kind == "VECTOR" else "VECTOR"} if rng.random() < 0.7
                                       else {}))


_BASE_SNAPS: dict = {}  # Conventions -> the unchanged lake's snapshot, or its refusal message


PROP_UNIVERSES = (*UNIVERSES, "TOPSP500")


def _snapshot(root: Path, conv: Conventions):
    try:
        return load_snapshot("hist-test", FeatureStore(root), conv, universes=PROP_UNIVERSES, field_map=FIELD_MAP,
                             exclude=EXCLUDE)
    except SnapshotError as e:
        return str(e)


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(adjust=st.sampled_from(("raw", "backadjusted")), run=st.sampled_from(RUNS),
       vwap_source=st.sampled_from(("rth", "all")), scope=st.sampled_from(("inputs", "operators")),
       expr=st.sampled_from(EXPRS), delay=st.sampled_from((0, 1)), decay=st.sampled_from((0, 4)),
       neutralization=st.sampled_from(("NONE", "MARKET", "SECTOR")), seed=st.integers(0, 2**32 - 1),
       mode=st.sampled_from(("rewrite", "delete", "corrupt", "mixed")), after_load=st.booleans(),
       null_share=st.sampled_from((0.0, 0.3)), new_sec=st.booleans())
def test_holdout_data_never_changes_a_selection_run(base, adjust, run, vwap_source, scope, expr, delay, decay,
                                                    neutralization, seed, mode, after_load, null_share, new_sec):
    """Under any conventions the snapshot accepts, the 2024 files may be rewritten or deleted (prices, factors,
    returns, fundamentals, groups, universe members and coverage, a new security, a field's meta JSON and the kind
    it records), or made unreadable, before the snapshot is loaded or
    between loading it and running: what selection may use (search fields, exclusions, the selection window), its
    identity (``inputs``, ``key()``: a recorded run resumes) and a selection-window run (dates, weights, PnL, traded
    dollars, position counts) stay the same. The holdout ends on the last session the returns files hold, an
    unreadable returns file leaves no holdout and a missing holdout universe file is a holdout problem. Conventions
    the snapshot refuses run nothing."""
    conv = replace(Conventions(), price_adjustment=adjust, execution=run[0], pnl_lag=run[1], vwap_source=vwap_source,
                   pasteurize_scope=scope)
    if conv not in _BASE_SNAPS:
        _BASE_SNAPS[conv] = _snapshot(base, conv)
    base_snap = _BASE_SNAPS[conv]
    if isinstance(base_snap, str):
        return
    variant = {"delay": delay, "decay": decay, "neutralization": neutralization}
    want = base_snap.simulate(expr, base_snap.settings(**variant))
    with tempfile.TemporaryDirectory() as tmp:
        dst = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)
        if after_load:
            snap = _snapshot(dst, conv)
            change_holdout(dst, seed, mode, null_share, new_sec)
        else:
            change_holdout(dst, seed, mode, null_share, new_sec)
            snap = _snapshot(dst, conv)
        assert not isinstance(snap, str), snap
        _same_selection(snap, base_snap)
        got = snap.simulate(expr, snap.settings(**variant))
        fresh = _snapshot(dst, conv) if after_load else snap  # a reload of the changed lake
        assert fresh.inputs == base_snap.inputs and fresh.key() == base_snap.key()
        rets = dst / "features" / "returns" / "year=2024.parquet"
        try:
            last = (pl.read_parquet(rets).filter(pl.any_horizontal(pl.exclude("date").is_not_null()))["date"].max()
                    if rets.exists() else None)
        except Exception:  # unreadable: no holdout, and a problem says why
            last = None
            assert any(p.startswith("the returns from 2024-01-01 cannot be read") for p in fresh.holdout_problems)
        assert (fresh.holdout.last_session if fresh.holdout else None) == last
        for name in ("top3000", "top1000", "top500", "topsp500"):
            if fresh.holdout and not (dst / "universe" / name / "year=2024.parquet").exists():
                assert f"universe {name.upper()} has no member file for 2024" in fresh.holdout_problems
        assert got.dates == want.dates
        for name in ("weights", "pnl", "pnl_extended"):
            assert getattr(got, name).equals(getattr(want, name)), name
        for name in ("traded", "long_count", "short_count"):
            assert getattr(got, name).equals(getattr(want, name)), name


def test_identity_is_stable_and_changes_are_named(root):
    a, b = load(root), load(root)
    assert a.key() == b.key() and a.to_dict() == b.to_dict()
    assert set(a.to_dict()) == {"snapshot_id", "inputs"}
    assert {"calendar", "conventions", "universe:TOP3000", "universe:TOP500", "fnd_eps", "_vwap_all"} <= set(a.inputs)
    assert "fnd_old" not in a.inputs and "anl_x" not in a.inputs
    assert load(root, "hist-other").key() != a.key()
    load(root, expect=a.inputs)  # same data: accepted

    put_field(root, "fnd_eps", [(d, s, 5.0 * s) for d in DATA if d.year == 2020 for s in SECS])  # rebuilt year
    with pytest.raises(SnapshotMismatch, match=r"changed fnd_eps"):
        load(root, expect=a.inputs)
    with pytest.raises(SnapshotMismatch, match=r"gone ghost"):
        load(root, expect={**load(root).inputs, "ghost": "x"})
    for bad in ("", "has space", "-lead", "x" * 129, None):
        with pytest.raises(SnapshotError, match="snapshot_id"):
            load(root, bad)


def test_an_input_rebuilt_after_loading_is_not_read(root):
    snap = load(root)
    put_field(root, "fnd_eps", [(d, s, 5.0 * s) for d in DATA if d.year == 2020 for s in SECS])
    with pytest.raises(InputChanged, match="features/fnd_eps/year=2020.parquet"):
        snap.simulate("rank(fnd_eps)")
    snap = load(root)  # loading again fingerprints the rebuilt year
    assert snap.simulate("rank(fnd_eps)").dates[-1] == date(2023, 12, 16)


def test_calendar_without_the_full_warmup_is_refused(root):
    write_calendar(root, CAL[10:])
    with pytest.raises(SnapshotError, match=f"296 sessions before .* warm-up needs {WARMUP_SESSIONS}"):
        load(root)


def test_calendar_without_a_holdout_leaves_the_selection_whole(root, snap):
    write_calendar(root, WARMUP + SELECTION)
    got = load(root)
    _same_selection(got, snap)
    assert got.holdout is None and got.holdout_problems == ("the calendar ends 2023-12-16: no session from 2024-01-01",)
    with pytest.raises(SnapshotError, match="the snapshot has no holdout: the calendar ends 2023-12-16"):
        got.settings("holdout")
    with pytest.raises(ValueError, match=r"or the holdout \(none: the calendar ends"):
        got.simulate("rank(close)", SimSettings(startDate="2024-01-01", endDate="2024-02-16"))
    assert got.simulate("rank(close)").weights.equals(snap.simulate("rank(close)").weights)


def test_universe_year_gap_is_refused(root):
    (root / "universe" / "top500" / "year=2019.parquet").unlink()
    with pytest.raises(SnapshotError, match="universe TOP500 has no member file for 2019"):
        load(root)


def test_universe_built_under_another_rule_is_refused(root):
    put_universe(root, "top1000", [(d, s) for d in DATA if d.year == 2016 for s in SECS[:3]],
                 rule=UniverseRule(lookback=99))
    with pytest.raises(ValueError, match="TOP1000 year=2016"):
        load(root)


def test_universe_without_members_at_the_selection_edge_is_refused(root):
    put_universe(root, "top500", [(d, s) for d in DATA if d.year == 2023 and d != date(2023, 12, 16)
                                  for s in SECS[:2]])
    with pytest.raises(SnapshotError, match="universe TOP500 has no members on 2023-12-16"):
        load(root)


def test_holdout_problems_are_reported_and_stop_only_holdout_runs(root, snap):
    """A holdout universe without members on its last session, a holdout universe year built under another rule
    and a missing holdout year of a pv1 field: the selection is untouched, no holdout run is made."""
    put_universe(root, "top500", [(d, s) for d in DATA if d.year == 2024 and d != date(2024, 2, 16)
                                  for s in SECS[:2]])
    put_universe(root, "top1000", [(d, s) for d in DATA if d.year == 2024 for s in SECS[:3]],
                 rule=UniverseRule(lookback=99))
    for p in (root / "features" / "split").glob("year=2024.*"):
        p.unlink()
    got = load(root)
    _same_selection(got, snap)
    assert got.holdout == snap.holdout and len(got.holdout_problems) == 3
    problems = " | ".join(got.holdout_problems)
    assert "TOP1000 year=2024" in problems and "universe TOP500 has no members on 2024-02-16" in problems
    assert "pv1 field split has no year file for 2024" in problems
    with pytest.raises(SnapshotError, match="the holdout cannot be run: .*split"):
        got.simulate("rank(close)", got.settings("holdout"))
    assert got.simulate("rank(close)").weights.equals(snap.simulate("rank(close)").weights)


def test_a_field_missing_a_holdout_year_is_a_search_field_with_a_holdout_gap(root, snap):
    for p in (root / "features" / "fnd_eps").glob("year=2024.*"):
        p.unlink()
    got = load(root)
    _same_selection(got, snap)  # fnd_eps stays a search field
    assert got.holdout_gaps == {"fnd_eps": "no year file for 2024"} and got.holdout_problems == ()
    assert got.missing("rank(fnd_eps)") == {}
    assert got.missing("rank(fnd_eps) + nope", "holdout") == {"fnd_eps": "no year file for 2024",
                                                               "nope": "not a known field"}
    with pytest.raises(MissingFields, match="fnd_eps: no year file for 2024"):
        got.simulate("rank(fnd_eps)", got.settings("holdout"))
    assert got.simulate("rank(close)", got.settings("holdout")).dates == HOLDOUT  # other holdout runs still run
    assert got.simulate("rank(fnd_eps)").weights.equals(snap.simulate("rank(fnd_eps)").weights)


def test_incomplete_price_panel_is_refused(root):
    (root / "features" / "split" / "year=2015.parquet").unlink()
    with pytest.raises(SnapshotError, match="pv1 field split has no year file for 2015"):
        load(root)


def test_a_holdout_only_rebuild_keeps_the_selection_identity(root, snap):
    """A run recorded on the selection resumes after any post-2023 change (ENG-344): new 2024 returns and a new
    calendar session in 2025 leave ``inputs`` and ``key()`` as they were; ``holdout_key()`` changes."""
    put_field(root, "returns", [(d, s, 0.002 * s) for d in HOLDOUT_DAYS for s in SECS])
    write_calendar(root, [*CAL, date(2025, 1, 2)])
    got = load(root, expect=snap.inputs)
    assert got.inputs == snap.inputs and got.key() == snap.key()
    assert got.holdout_key() != snap.holdout_key() and got.holdout_inputs["returns"] != snap.holdout_inputs["returns"]
    put_field(root, "returns", [(d, s, 0.002 * s) for d in DATA if d.year == 2023 for s in SECS])
    with pytest.raises(SnapshotMismatch, match="changed returns"):  # a selection year still counts
        load(root, expect=snap.inputs)


def test_the_holdout_extent_does_not_depend_on_the_universes(root):
    """The holdout ends on the last session with returns, whichever securities the universes hold (ENG-344)."""
    for p in (root / "universe" / "top3000").glob("year=2024.*"):
        p.unlink()
    got = load(root)
    assert got.holdout.last_session == date(2024, 2, 16)
    assert "universe TOP3000 has no member file for 2024" in got.holdout_problems
    write_calendar(root, [*CAL, date(2025, 1, 2)])
    put_field(root, "returns", [(date(2025, 1, 2), s, 0.001) for s in SECS])
    got = load(root)
    assert got.holdout.last_session == date(2025, 1, 2)
    assert "universe TOP3000 has no member file for 2024-2025" in got.holdout_problems


def test_a_holdout_coverage_error_is_a_holdout_problem(root, snap):
    """TOPSP500's source ends before the holdout does: only holdout runs are stopped (ENG-344)."""
    put_sp500(root, [(d, s) for d in HOLDOUT_DAYS for s in SECS[:2]], date(2024, 2, 2))
    got = load(root, universes=(*UNIVERSES, "TOPSP500"))
    _same_selection(got, snap)
    assert [p for p in got.holdout_problems if "TOPSP500" in p and "2024-02-02" in p]


def test_without_holdout_returns_there_is_no_holdout(root, snap):
    for p in (root / "features" / "returns").glob("year=2024.*"):
        p.unlink()
    got = load(root)
    _same_selection(got, snap)
    assert got.holdout is None and got.holdout_problems == (
        "no returns on a session from 2024-01-01 to the calendar's end 2024-03-04",)


def test_calendar_running_into_a_year_without_data_keeps_the_covered_holdout(root):
    write_calendar(root, [*CAL, date(2025, 1, 2)])  # a new year in the calendar, no data for it yet
    snap = load(root)
    assert (snap.holdout.last_session, snap.holdout.sessions) == (date(2024, 2, 16), 4)
    assert "fnd_eps" in snap.fields  # its years end where the covered holdout ends, not at the calendar's end


def test_a_stale_local_returns_copy_does_not_shorten_the_holdout(root):
    """S3 holds 2024 returns through 2024-02-16; the mirror holds an older copy that ends 2024-01-16."""
    key = "alphalab/features/returns/year=2024.parquet"
    lake = FakeLake(root.parent, {key: ((root / "features" / "returns" / "year=2024.parquet").read_bytes(), "e-new")})
    put_field(root, "returns", [(d, s, 0.001) for d in DATA if d.year == 2024 and d <= date(2024, 1, 16)
                                for s in SECS])
    stale = root / "features" / "returns" / "year=2024.parquet.etag"
    stale.write_text("e-old")
    snap = load_snapshot("hist-test", FeatureStore(root, lake), CONV, field_map=FIELD_MAP, exclude=EXCLUDE)
    assert (snap.holdout.last_session, snap.holdout.sessions) == (date(2024, 2, 16), 4)
    assert mirror_etag(lake.local_path(key)) == "e-new"  # replaced before it was read
    again = load_snapshot("hist-test", FeatureStore(root, lake), CONV, field_map=FIELD_MAP, exclude=EXCLUDE)
    assert again.inputs == snap.inputs and again.holdout == snap.holdout


# --- ENG-350: settled inputs before a fresh load ---
@pytest.mark.parametrize("cover", [date(2023, 12, 16), date(2023, 12, 20)])
def test_topsp500_covering_the_selections_last_session_runs_the_default_selection(root, snap, cover):
    """TOPSP500's source covers through the selection's last session (2023-12-16) or a non-session after it, but not
    through SELECTION_END (2023-12-31): the default selection run is not refused and gives the fully covered lake's
    result; the snapshot keeps its selection identity (ENG-350)."""
    universes = (*UNIVERSES, "TOPSP500")
    full = load(root, universes=universes)
    want = full.simulate("rank(close)", universe_override="TOPSP500")
    for p in (root / "universe" / "topsp500").glob("year=2024.*"):
        p.unlink()
    put_sp500(root, [(d, s) for d in DATA if d <= SELECTION_END for s in SECS[:2]], cover)
    got = load(root, universes=universes, expect=full.inputs)
    _same_selection(got, snap)
    assert got.key() == full.key()
    assert "universe TOPSP500 has no member file for 2024" in got.holdout_problems
    run = got.simulate("rank(close)", universe_override="TOPSP500")
    assert run.dates == want.dates and run.weights.equals(want.weights) and run.pnl.equals(want.pnl)


_POST = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 16), date(2024, 1, 20), date(2024, 2, 2),
         date(2024, 2, 16), date(2024, 2, 22), date(2024, 3, 4), date(2025, 1, 2)]  # candidate post-2023 dates


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(sessions=st.sets(st.sampled_from(_POST)), rets=st.dictionaries(st.sampled_from(_POST), st.booleans()))
def test_the_holdout_ends_on_the_last_calendar_session_with_returns(base, snap, sessions, rets):
    """The post-2023 calendar sessions and the dates of the post-2023 returns rows (valued or all null) are drawn on
    their own: the holdout ends on the last calendar session with a valued return and starts on the first calendar
    session from 2024-01-01; with no such session there is no holdout (a problem says why). A return dated off the
    calendar never extends the holdout or stops the load, and the selection is untouched (ENG-350)."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)  # unlink before rewriting
        for p in [dst / "master" / "calendar.parquet", *(dst / "features" / "returns").glob("year=202[45].*")]:
            p.unlink()
        write_calendar(dst, [*WARMUP, *SELECTION, *sorted(sessions)])
        put_field(dst, "returns", [(d, s, 0.001 * s if valued else None) for d, valued in rets.items() for s in SECS])
        got = load(dst)
        _same_selection(got, snap)
        assert got.key() == snap.key()
        cal = sorted(sessions)
        last = max((d for d in cal if rets.get(d)), default=None)
        if last is None:
            assert got.holdout is None and len(got.holdout_problems) == 1
            assert got.holdout_problems[0].startswith("the calendar ends 2023-12-16" if not cal else "no returns on")
        else:
            covered = [d for d in cal if d <= last]
            assert (got.holdout.first_session, got.holdout.last_session, got.holdout.sessions) == (
                cal[0], last, len(covered))


def _s3_of(lake: Path) -> dict[str, tuple[bytes, str]]:
    """S3 holding the lake at ``lake``: key -> (bytes, ETag)."""
    out = {}
    for p in sorted(lake.rglob("*")):
        if p.is_file() and not p.name.endswith(".etag"):
            body = p.read_bytes()
            out[f"alphalab/{p.relative_to(lake).as_posix()}"] = (body, hashlib.md5(body).hexdigest())
    return out


_DELETABLE = ("universe/top3000/year=2024", "universe/top1000/year=2024", "universe/topsp500/year=2024",
              "universe/top500/year=2016", "features/returns/year=2024", "features/fnd_eps/year=2024",
              "features/split/year=2024", "features/fnd_old/year=2016", "features/close/year=2015",
              # metadata only: the one meta JSON recording fnd_vec's kind, a matrix field's (ENG-358)
              "features/fnd_vec/year=2024.meta.json", "features/close/year=2024.meta.json")


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(gone=st.sets(st.sampled_from(_DELETABLE), min_size=1))
@example(gone={"universe/top3000/year=2024"})  # the reported cases (ENG-350, ENG-358)
@example(gone={"features/fnd_vec/year=2024.meta.json"})
def test_a_warm_mirror_loads_what_a_fresh_one_does(base, gone):
    """S3 holds the synthetic lake and a mirror holds a copy of every object (as after earlier runs). Whichever
    objects are then deleted from S3 (holdout or selection years of universes and fields, or only a field's meta
    JSON), loading through the warm mirror gives what loading through a fresh one does: the same search fields,
    exclusions, windows, identities, holdout problems and gaps and selection run (a VECTOR field's included), or the
    same refusal. A deleted holdout universe year is a holdout problem (ENG-350, ENG-358)."""
    remote = _s3_of(base)
    with tempfile.TemporaryDirectory() as tmp:
        warm, fresh = FakeLake(Path(tmp) / "warm", remote), FakeLake(Path(tmp) / "fresh", remote)
        for key, (body, etag) in remote.items():
            p = warm.local_path(key)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(body)
            p.with_name(p.name + ".etag").write_text(etag)
        for key in [k for k in remote if any(k == f"alphalab/{stem}" or k.startswith(f"alphalab/{stem}.")
                                             for stem in gone)]:
            del remote[key]

        def outcome(lake):
            try:
                got = load_snapshot("hist-test", FeatureStore(lake.local_path("alphalab"), lake), CONV,
                                    universes=PROP_UNIVERSES, field_map=FIELD_MAP, exclude=EXCLUDE)
            except SnapshotError as e:
                return str(e)
            try:
                run = got.simulate("rank(vec_avg(fnd_vec)) - rank(close)").weights
            except (MissingFields, ValueError) as e:
                run = str(e)
            return (got.fields, dict(got.excluded), got.selection, got.inputs, got.key(), got.holdout,
                    got.holdout_problems, dict(got.holdout_gaps), got.holdout_inputs, got.holdout_key()), run

        hot, cold = outcome(warm), outcome(fresh)
        assert isinstance(hot, str) == isinstance(cold, str)
        if isinstance(cold, str):
            assert hot == cold
            return
        assert hot[0] == cold[0]
        assert hot[1] == cold[1] if isinstance(cold[1], str) else hot[1].equals(cold[1])
        if cold[0][5] is not None:
            for stem in gone:
                kind, name, year = stem.split("/")
                if kind == "universe" and year == "year=2024":
                    assert f"universe {name.upper()} has no member file for 2024" in cold[0][6]


# --- ENG-358 ---
def test_a_vector_fields_kind_comes_from_the_files_a_selection_run_reads(root, snap):
    """fnd_vec's kind is recorded only in 2024's meta JSON: deleting that file or recording MATRIX there leaves the
    selection identity and a selection run of a VECTOR expression as they were (ENG-358)."""
    want = snap.simulate("rank(vec_avg(fnd_vec))")
    meta = root / "features" / "fnd_vec" / "year=2024.meta.json"
    for change in ("delete", "matrix"):
        meta.unlink(missing_ok=True)
        if change == "matrix":
            meta.write_text(json.dumps({"kind": "MATRIX"}))
        got = load(root, expect=snap.inputs)
        assert got.key() == snap.key()
        run = got.simulate("rank(vec_avg(fnd_vec))")
        assert run.dates == want.dates and run.weights.equals(want.weights), change
        with pytest.raises(ValueError, match="VECTOR field fnd_vec must be wrapped"):
            got.simulate("rank(fnd_vec)")


def test_topsp500_without_sessions_after_2021_runs_the_default_selection(root):
    """The calendar and TOPSP500's source both end 2021-12-16: the default selection run (endDate 2023-12-31) reads
    no member list for 2022 or 2023, which have no session, and matches a run ending on the last session (ENG-358)."""
    for p in [root / "master" / "calendar.parquet", *(root / "universe" / "topsp500").glob("year=*")]:
        p.unlink()
    write_calendar(root, [d for d in CAL if d <= date(2021, 12, 16)])
    put_sp500(root, [(d, s) for d in DATA if d <= date(2021, 12, 16) for s in SECS[:2]], date(2021, 12, 16))
    got = load(root, universes=(*UNIVERSES, "TOPSP500"))
    assert got.selection.last_session == date(2021, 12, 16) and got.holdout is None
    run = got.simulate("rank(close)", universe_override="TOPSP500")
    short = got.simulate("rank(close)", SimSettings(startDate="2014-01-01", endDate="2021-12-16"),
                         universe_override="TOPSP500")
    assert run.dates == short.dates and run.dates[-1] == date(2021, 12, 16) and run.weights.equals(short.weights)


# --- ENG-394 ---
def test_an_unreadable_holdout_file_is_a_holdout_problem(root, snap):
    """The 2024 returns file, then also the 2024 TOP3000 file, truncated: the snapshot loads with the recorded
    selection identity, a selection run is as before, and the holdout reports what it cannot read (ENG-394)."""
    want = snap.simulate("rank(close)")
    for rel in ("features/returns/year=2024.parquet", "universe/top3000/year=2024.parquet"):
        body = (root / rel).read_bytes()
        (root / rel).write_bytes(body[: len(body) // 2])
        got = load(root, expect=snap.inputs)
        _same_selection(got, snap)
        assert got.key() == snap.key() and got.simulate("rank(close)").weights.equals(want.weights)
        assert got.holdout is None and got.holdout_problems[0].startswith("the returns from 2024-01-01 cannot be read")
    rets = root / "features" / "returns" / "year=2024.parquet"
    put_field(root, "returns", [(d, s, 0.001) for d in HOLDOUT_DAYS for s in SECS])  # readable again
    got = load(root, expect=snap.inputs)
    assert got.holdout is not None and rets.exists()
    assert [p for p in got.holdout_problems if p.startswith("universe TOP3000 on 2024-01-02:")]


@pytest.mark.parametrize("change", ["other_members", "other_rule", "unreadable"])
def test_files_of_a_year_after_the_calendar_do_not_change_the_default_selection(root, change):
    """The calendar ends 2021-12-16; 2022 TOP3000, TOP1000 and close files hold another security, record another
    ranking rule or are unreadable. The default selection run (endDate 2023-12-31) opens none of them: it matches
    the run ending on the last session, and a reload keeps the selection key (ENG-394)."""
    (root / "master" / "calendar.parquet").unlink()
    write_calendar(root, [d for d in CAL if d <= date(2021, 12, 16)])
    first = load(root)
    day = date(2022, 6, 1)
    for rel in ("universe/top3000", "universe/top1000", "features/close"):
        for p in (root / rel).glob("year=2022.*"):
            p.unlink()
        if change == "unreadable":
            (root / rel / "year=2022.parquet").write_bytes(b"not a parquet file")
    if change != "unreadable":
        rule = UniverseRule(lookback=99) if change == "other_rule" else UniverseRule()
        put_universe(root, "top3000", [(day, 9)], rule=rule)
        put_universe(root, "top1000", [(day, 9)], rule=rule)
        put_field(root, "close", [(day, 9, 99.0)])
    got = load(root, expect=first.inputs)
    assert got.key() == first.key()
    for universe in (None, "TOP1000"):
        run = got.simulate("rank(close)", universe_override=universe)
        short = got.simulate("rank(close)", SimSettings(startDate="2014-01-01", endDate="2021-12-16"),
                             universe_override=universe)
        assert run.dates == short.dates and run.dates[-1] == date(2021, 12, 16)
        assert run.weights.equals(short.weights) and "9" not in run.weights.columns


# --- ENG-309 ---
_NAMES = ("TOP3000", "top3000", "Top3000", "TOP1000", "top1000", "TOP500", "TOPSP500", "topsp500")
_FULL: dict = {}  # the snapshot of the unchanged lake with every universe


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(names=st.lists(st.sampled_from(_NAMES), max_size=5))
@example(names=["TOP1000"])  # the reported case: a list without TOP3000
@example(names=["top1000", "TOP3000"])
@example(names=["top3000", "TOP1000", "TOP3000"])
def test_a_universe_list_loads_only_with_top3000_first(base, names):
    """Any universe list (any case, repeats, any order): unless TOP3000 comes first, nothing is synced and the snapshot
    is refused, saying TOP3000 must come first. With it first, the universe every window takes its securities from is
    synced, checked and fingerprinted: ``inputs`` are the full list's less the universes not given (ENG-309)."""
    if "full" not in _FULL:
        _FULL["full"] = load(base, universes=PROP_UNIVERSES)
    full = _FULL["full"]
    synced, real = [], FeatureStore.sync

    def spy(self, universes=("TOP3000",)):  # on the class: load_snapshot syncs its own view of the store
        synced.append(tuple(universes))
        return real(self, universes)

    wanted = tuple(dict.fromkeys(n.upper() for n in names))
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(FeatureStore, "sync", spy)
            got = load_snapshot("hist-test", FeatureStore(base), CONV, universes=names, field_map=FIELD_MAP,
                                exclude=EXCLUDE)
    except SnapshotError as e:
        assert synced == [] and (not wanted or wanted[0] != "TOP3000")
        assert ("no universe given" if not wanted else "TOP3000 must come first") in str(e)
        return
    assert wanted[0] == "TOP3000" and synced == [wanted]
    assert got.universes == wanted and got.universe == "TOP3000"
    assert got.inputs == {k: v for k, v in full.inputs.items()
                          if not k.startswith("universe:") or k.removeprefix("universe:") in wanted}
    assert got.fields == full.fields and got.selection == full.selection and got.holdout == full.holdout


_OTHER_RULES = (UniverseRule(lookback=99), UniverseRule(metric="cap"), None)  # None: no recorded rule
_EARLY = [date(y, m, 2) for y in (2010, 2011, 2012) for m in (3, 9)]  # calendar sessions before the warm-up


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(name=st.sampled_from(("top3000", "top1000", "top500")), year=st.integers(2010, 2025),
       rule=st.sampled_from(_OTHER_RULES), early_calendar=st.booleans())
@example(name="top1000", year=2010, rule=UniverseRule(lookback=99), early_calendar=True)  # the reported case
@example(name="top3000", year=2013, rule=UniverseRule(lookback=99), early_calendar=True)  # the warm-up's year
def test_the_universe_rule_is_checked_only_on_the_years_a_run_reads(base, snap, name, year, rule, early_calendar):
    """One universe year file records another ranking rule, or none; the calendar may also start in 2010, before the
    warm-up (from 2013-03-07). A year before the warm-up's or after the holdout's (2025): the snapshot loads with the
    same fingerprints (the calendar's aside when it starts earlier), windows and selection run, and no holdout
    problem. A year from the warm-up's through the selection's (2013-2023) refuses the snapshot; the holdout's (2024)
    is a holdout problem only (ENG-309)."""
    with tempfile.TemporaryDirectory() as tmp:
        dst = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)  # unlink before rewriting
        d = dst / "universe" / name
        meta = d / f"year={year}.meta.json"
        if (d / f"year={year}.parquet").exists():  # a year the lake holds: only its recorded rule changes
            meta.unlink(missing_ok=True)
            if rule is not None:
                meta.write_text(json.dumps({"rule": rule_meta(rule)}))
        else:  # a year file the lake did not hold
            put_universe(dst, name, [(date(year, 6, 1), s) for s in SECS[:2]], rule=rule)
        if early_calendar:
            (dst / "master" / "calendar.parquet").unlink()
            write_calendar(dst, [*_EARLY, *CAL])
        if 2013 <= year <= 2023:
            with pytest.raises(ValueError, match=f"universe {name.upper()} year={year} "):
                load(dst)
            return
        got = load(dst)
        assert got.selection == snap.selection and got.holdout == snap.holdout

        def drop_calendar(inputs):
            return {k: v for k, v in inputs.items() if k != "calendar" or not early_calendar}

        assert drop_calendar(got.inputs) == drop_calendar(snap.inputs)
        assert drop_calendar(got.holdout_inputs) == drop_calendar(snap.holdout_inputs)
        assert early_calendar or got.key() == snap.key()
        if year == 2024:
            assert len(got.holdout_problems) == 1 and f"universe {name.upper()} year=2024 " in got.holdout_problems[0]
            return
        assert got.holdout_problems == ()
        assert got.simulate("rank(close)", universe_override="TOP500").weights.equals(
            snap.simulate("rank(close)", universe_override="TOP500").weights)


PUBLIC_PV1 = tuple(sorted(f for f in PV1_FIELDS if not f.startswith("_")))
_STATUSES = (("replicated",), ("approximated",), ("brain_only",), ("unverified",))
# field-map entries named like pv1 fields (public or internal): pv1 id -> (dataset, status)
_PV1_ENTRIES = st.dictionaries(st.sampled_from(sorted(PV1_FIELDS)),
                               st.tuples(st.sampled_from(("pv1", "fundamental6", "analyst4")),
                                         st.sampled_from(_STATUSES)), max_size=8)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(kept_out=st.sets(st.sampled_from(PUBLIC_PV1), min_size=1), gap=st.sampled_from((None, 2015, 2024)),
       entries=_PV1_ENTRIES)
@example(kept_out={"close"}, gap=None, entries={})
@example(kept_out={"close"}, gap=None, entries={"close": ("pv1", ("brain_only",))})  # the reported case (ENG-439)
@example(kept_out={"open"}, gap=None, entries={"close": ("pv1", ("replicated",)), "_vwap_all": ("pv1", ("replicated",)),
                                               "volume": ("analyst4", ("approximated",))})
@example(kept_out={"returns", "volume"}, gap=2024, entries={})
@example(kept_out=set(PUBLIC_PV1), gap=2015, entries={})
def test_excluded_pv1_fields_leave_the_search_but_stay_simulator_inputs(base, snap, kept_out, gap, entries):
    """Any public pv1 fields excluded, each with its own reason: they leave the search fields, ``excluded`` gives
    the reason and a candidate reading one is stopped. They stay simulator inputs: the selection fingerprints are as
    before and so is a run of an expression that does not read them. The first of them losing a selection year (2015)
    still refuses the snapshot, losing a holdout year (2024) is still a holdout problem. Field-map entries named like
    pv1 fields, excluded or not, internal or public, of any dataset and status, change none of this: no reason is
    replaced, no field is listed twice or made a search field (ENG-309, ENG-439)."""
    exclude = {**EXCLUDE, **{f: f"kept out by hand ({f})" for f in kept_out}}
    field_map = {**FIELD_MAP, **{f: spec(f, ds, status) for f, (ds, status) in entries.items()}}
    victim = min(kept_out)
    with tempfile.TemporaryDirectory() as tmp:
        dst = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)
        for p in (dst / "features" / victim).glob(f"year={gap}.*") if gap else ():
            p.unlink()

        def reload():
            return load_snapshot("hist-test", FeatureStore(dst), CONV, field_map=field_map, exclude=exclude)

        if gap == 2015:
            with pytest.raises(SnapshotError, match=f"pv1 field {victim} has no year file for 2015"):
                reload()
            return
        got = reload()
        assert got.fields == tuple(f for f in snap.fields if f not in kept_out)
        assert dict(got.excluded) == {**snap.excluded, **{f: exclude[f] for f in kept_out}}
        assert got.inputs == snap.inputs and got.key() == snap.key()
        assert got.missing(f"rank({victim}) + rank(fnd_eps)") == {victim: exclude[victim]}
        with pytest.raises(MissingFields, match=re.escape(f"{victim}: kept out by hand ({victim})")):
            got.simulate(f"rank({victim})")
        assert got.simulate("rank(fnd_eps)").weights.equals(snap.simulate("rank(fnd_eps)").weights)
        if gap is None:
            assert got.holdout_inputs == snap.holdout_inputs and got.holdout_problems == ()
        elif victim == "returns":  # the holdout ends on the last session with returns
            assert got.holdout is None and got.holdout_problems == (
                "no returns on a session from 2024-01-01 to the calendar's end 2024-03-04",)
        else:
            assert got.holdout_problems == (f"pv1 field {victim} has no year file for 2024",)


@settings(max_examples=32, deadline=None)
@example(stage="after_windows", target="unused_returns", change=1)
@example(stage="after_windows", target="discovery_returns", change=1)
@given(
    stage=st.sampled_from(("before_windows", "after_windows", "during_universes")),
    target=st.sampled_from(("returns", "deleted_returns", "unused_returns", "discovery_returns",
                            "selection_calendar", "holdout_calendar", "later_calendar")),
    change=st.integers(1, 100),
)
def test_a_rebuild_during_load_cannot_change_pinned_inputs(base, stage, target, change):
    import alphalab.search.snapshot as loader

    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)
        caller = FeatureStore(root)

        def snapshot():
            return load_snapshot("hist-test", caller, CONV, field_map=FIELD_MAP, exclude=EXCLUDE)

        days = list(CAL)
        if target in ("unused_returns", "discovery_returns"):
            extra = date(2025, 1, 2)
            # Only a calendar session makes holdout discovery probe the all-null 2025 file.
            pl.DataFrame({"date": [extra], "1": pl.Series([None], dtype=pl.Float64)}).write_parquet(
                root / "features" / "returns" / "year=2025.parquet")
            if target == "discovery_returns":
                days.append(extra)
                (root / "master" / "calendar.parquet").unlink()
                write_calendar(root, days)
        before = snapshot()

        def rebuild():
            if target in ("returns", "deleted_returns", "unused_returns", "discovery_returns"):
                year = 2025 if target in ("unused_returns", "discovery_returns") else 2024
                path = root / "features" / "returns" / f"year={year}.parquet"
                if target == "deleted_returns":
                    path.unlink()
                else:
                    rebuilt = pl.read_parquet(path).with_columns(pl.lit(float(change)).alias("1"))
                    path.unlink()
                    rebuilt.write_parquet(path)
                return
            if target == "selection_calendar":
                days.remove(SELECTION[change])
            elif target == "holdout_calendar":
                days.append(date(2024, 1, 20))
            else:
                days.append(date(2025, 1, 1) + timedelta(days=change))
            (root / "master" / "calendar.parquet").unlink()
            write_calendar(root, days)

        name = "_check_universes" if stage == "during_universes" else "_windows"
        original = getattr(loader, name)

        def with_rebuild(*args):
            if stage == "before_windows":
                rebuild()
            result = original(*args)
            if stage != "before_windows":
                rebuild()
            return result

        patch.setattr(loader, name, with_rebuild)
        if target in ("returns", "deleted_returns", "discovery_returns"):
            year = 2025 if target == "discovery_returns" else 2024
            with pytest.raises(InputChanged, match=f"features/returns/year={year}"):
                snapshot()
            return

        loaded = snapshot()
        patch.undo()
        fresh = snapshot()
        assert loaded.selection == before.selection and loaded.holdout == before.holdout
        assert loaded.inputs == before.inputs and loaded.holdout_inputs == before.holdout_inputs
        assert loaded.store.sessions(date.min, loaded.holdout.bound).tolist() == DATA
        assert loaded.simulate("rank(close)").pnl.equals(before.simulate("rank(close)").pnl)
        assert (fresh.key() != before.key()) == (target == "selection_calendar")
        assert (fresh.holdout_key() != before.holdout_key()) == (
            target in ("selection_calendar", "holdout_calendar"))


@settings(max_examples=16, deadline=None)
@given(field=st.sampled_from(("fnd_eps", "returns", "close")),
       year=st.integers(2017, 2024), warm=st.booleans(), number=st.integers(101, 1000))
def test_reusing_a_store_keeps_the_first_snapshots_objects(base, field, year, warm, number):
    with tempfile.TemporaryDirectory() as tmp:
        root = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)
        store = FeatureStore(root)
        path = root / "features" / field / f"year={year}.parquet"
        original = pl.read_parquet(path)
        day = original["date"][0]
        expected = original["1"][0]
        first = load_snapshot("one", store, CONV, field_map=FIELD_MAP, exclude=EXCLUDE)
        if warm:
            assert first.store.load(field, day, day)["1"][0] == expected

        path.unlink()
        original.with_columns(pl.lit(float(number)).alias("1")).write_parquet(path)
        second = load_snapshot("two", store, CONV, field_map=FIELD_MAP, exclude=EXCLUDE)
        assert first.store is not second.store and first.store is not store and second.store is not store
        first_inputs = first.holdout_inputs if year == 2024 else first.inputs
        second_inputs = second.holdout_inputs if year == 2024 else second.inputs
        assert first_inputs[field] != second_inputs[field]
        assert second.store.load(field, day, day)["1"][0] == float(number)
        try:
            current = first.store.load(field, day, day)["1"][0]
        except InputChanged as exc:
            assert not warm
            assert f"features/{field}/year={year}.parquet" in str(exc)
        else:
            assert current == expected


@settings(max_examples=12, deadline=None)
@example(year=2016, delete=True, security=10)
@given(year=st.sampled_from((2010, 2012, 2016, 2024, 2025)), delete=st.booleans(), security=st.integers(10, 1000))
def test_universe_rebuild_during_load_matters_only_in_window_years(base, year, delete, security):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = shutil.copytree(base, Path(tmp) / "alphalab", copy_function=os.link)
        day = date(year, 1, 2)
        path = root / "universe" / "top3000" / f"year={year}.parquet"
        if year == 2016:
            (root / "master" / "calendar.parquet").unlink()
            write_calendar(root, [d for d in CAL if d.year != year])
        elif year != 2024:
            put_universe(root, "top3000", [(day, 1)])
        before = load(root)
        fingerprint = FeatureStore.universe_files
        updated = False

        def change_once(store, name, *args, **kwargs):
            nonlocal updated
            result = fingerprint(store, name, *args, **kwargs)
            if name == "TOP3000" and not updated:
                path.unlink()
                if not delete:
                    pl.DataFrame({"date": [day], "sec_id": [security]}).write_parquet(path)
                updated = True
            return result

        patch.setattr(FeatureStore, "universe_files", change_once)
        if year == 2024:
            with pytest.raises(InputChanged, match="universe/top3000/year=2024"):
                load(root)
        else:
            after = load(root)
            assert after.inputs == before.inputs and after.holdout_inputs == before.holdout_inputs
        assert updated


# --- ENG-420: a holdout of several years; calendar years without sessions ---
LONG_HOLDOUT = [*HOLDOUT, date(2025, 1, 2), date(2025, 6, 2), date(2025, 12, 1), date(2026, 1, 5), date(2026, 2, 2)]
LONG_CAL = [*WARMUP, *SELECTION, *LONG_HOLDOUT, date(2026, 3, 4)]  # the last session has no data
_HOLDOUT_YEARS = (2024, 2025, 2026)  # 2025 is an interior holdout year
# years of the holdout's warm-up (from 2013-11-02 on this calendar) that selection runs read too
_SHARED_YEARS = (2017, 2023)
# the files every holdout run reads: returns (the holdout's extent), simulator inputs and universes
_HOLDOUT_INPUTS = ("features/returns", "features/close", "features/_vwap_all", "features/sector", "universe/top3000",
                   "universe/top1000", "universe/top500")


@pytest.fixture(scope="module")
def long_base(tmp_path_factory):
    root = tmp_path_factory.mktemp("long")
    build(root, LONG_CAL)
    return root


@pytest.fixture(scope="module")
def long_snap(long_base):
    return load(long_base)


@pytest.fixture(scope="module")
def long_lake(long_base, tmp_path_factory):
    """The long lake in S3, a warm mirror of all of it (every copy with its ETag sidecar), and the snapshot loaded
    through a fresh mirror: the reference of a load through the lake client."""
    remote = _s3_of(long_base)
    warm = tmp_path_factory.mktemp("long_warm")
    for key, (body, etag) in remote.items():
        p = warm / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        p.with_name(p.name + ".etag").write_text(etag)
    fresh = FakeLake(tmp_path_factory.mktemp("long_fresh"), remote)
    ref = load_snapshot("hist-test", FeatureStore(fresh.local_path("alphalab"), fresh), CONV, field_map=FIELD_MAP,
                        exclude=EXCLUDE)
    return remote, warm, ref


def _spoil(path: Path, how: str) -> None:
    """Spoil the year file at ``path`` (a hard link of a base lake, as is its sidecar): ``truncated`` to half;
    ``sidecar``: an ETag sidecar that is not text. Valid Parquet the simulator cannot decode, in the column after
    ``date`` (a feature's first security, a universe's ``sec_id``): ``renamed`` to a name that is not a security id,
    ``text``: values that are not numbers, ``lists``: lists of two values."""
    if how == "truncated":
        body = path.read_bytes()
        path.unlink()
        path.write_bytes(body[: len(body) // 2])
    elif how in ("renamed", "text", "lists"):
        df = pl.read_parquet(path)
        col = df.columns[1]
        df = (df.rename({col: f"x{col}"}) if how == "renamed" else
              df.with_columns(pl.lit("n/a").alias(col)) if how == "text" else
              df.with_columns(pl.concat_list([pl.col(col), pl.col(col)]).alias(col)))
        path.unlink()
        df.write_parquet(path)
    else:
        side = path.with_name(path.name + ".etag")
        side.unlink(missing_ok=True)
        side.write_bytes(b"\xff\xfe not text")


_BAD = st.one_of(
    st.tuples(st.sampled_from(_HOLDOUT_INPUTS), st.sampled_from((*_SHARED_YEARS, *_HOLDOUT_YEARS)),
              st.sampled_from(("truncated", "sidecar", "renamed", "text", "lists"))),
    # a search field's holdout file is fingerprinted, not opened, at load (hundreds of fields): its sidecar only
    st.tuples(st.just("features/fnd_eps"), st.sampled_from((*_SHARED_YEARS, *_HOLDOUT_YEARS)), st.just("sidecar")),
)
_NAMED = r"((?:features|universe)/[^/\s]+/year=\d{4}\.parquet)(?:\.etag)? cannot be read"
_RUNS: dict = {}  # "local" / "client" -> the reference snapshot's selection run


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(bad=st.sets(_BAD, min_size=1, max_size=3), via=st.sampled_from(("local", "client")))
@example(bad={("features/returns", 2025, "truncated")}, via="local")  # the reported cases (ENG-420)
@example(bad={("features/close", 2025, "truncated")}, via="local")
@example(bad={("universe/top3000", 2025, "truncated")}, via="local")
@example(bad={("universe/top500", 2026, "sidecar")}, via="local")
@example(bad={("features/returns", 2025, "sidecar")}, via="local")
@example(bad={("features/fnd_eps", 2025, "sidecar")}, via="local")
@example(bad={("universe/top500", 2026, "sidecar")}, via="client")
@example(bad={("features/close", 2025, "sidecar")}, via="client")
@example(bad={("features/close", 2025, "truncated")}, via="client")
@example(bad={("features/close", 2023, "truncated")}, via="local")  # its re-check (ENG-595): the holdout's warm-up
@example(bad={("universe/top3000", 2017, "truncated")}, via="local")
# its re-check (ENG-603): a warm-up failure is found even when the holdout's returns cannot be read; valid Parquet
# whose columns the simulator cannot decode
@example(bad={("features/close", 2023, "truncated"), ("features/returns", 2025, "sidecar")}, via="local")
@example(bad={("features/close", 2025, "renamed")}, via="local")
@example(bad={("features/returns", 2026, "text")}, via="local")
@example(bad={("universe/top3000", 2025, "text")}, via="local")
@example(bad={("features/close", 2023, "text")}, via="client")
# its re-check (ENG-610): a column of lists, which the simulator decodes as a matrix in a later year of its window
@example(bad={("features/close", 2025, "lists")}, via="local")
@example(bad={("features/close", 2023, "lists"), ("features/returns", 2025, "sidecar")}, via="local")
def test_an_unreadable_file_of_any_holdout_year_is_reported_and_the_selection_loads(long_base, long_snap, long_lake,
                                                                                      bad, via):
    """A holdout of three years (2024-2026), loaded from the lake itself or through the lake client from a warm
    mirror of it. Any of the year files every holdout run reads (returns, a simulator input, a universe's member
    file) truncated, given an ETag sidecar that is not text, or rewritten as valid Parquet the simulator cannot
    decode (a column renamed, holding text or holding lists), in a holdout year or in a year of the holdout's warm-up
    that selection runs read too. The lake client repairs what it can: a universe copy (``sync`` downloads it again) and
    a feature copy whose sidecar is not text (downloaded again before it is read); these report nothing. A spoiled
    file of a warm-up year it cannot repair refuses the snapshot, naming a spoiled file of such a year, whatever else
    is spoiled: a selection run reads it too. Otherwise the snapshot loads with the recorded selection identity and
    the same selection run, and for every other spoiled file the holdout is not ready (no holdout when returns
    cannot be read). Every file a problem names as unreadable is a spoiled one, at least one is named, and a single
    one is named exactly (a check stops at the first file it cannot read). A search field's spoiled holdout sidecar
    is a holdout gap of that field; the other holdout runs still run (ENG-420, ENG-595, ENG-603, ENG-610)."""
    with tempfile.TemporaryDirectory() as tmp:
        if via == "local":
            ref, lake = long_snap, None
            dst = shutil.copytree(long_base, Path(tmp) / "alphalab", copy_function=os.link)
        else:
            remote, warm, ref = long_lake
            lake = FakeLake(shutil.copytree(warm, Path(tmp) / "m", copy_function=os.link), remote)
            dst = lake.local_path("alphalab")
        if via not in _RUNS:
            _RUNS[via] = ref.simulate("rank(close)")
        hows: dict = {}
        for rel, year, how in sorted(bad, key=lambda b: b[2] == "truncated"):  # a rewrite reads the file: first
            _spoil(dst / rel / f"year={year}.parquet", how)
            hows.setdefault((rel, year), set()).add(how)
        unhealed = {f for f, h in hows.items()
                    if via == "local" or (f[0].startswith("features/") and "sidecar" not in h)}
        shared = {f"{rel}/year={year}.parquet" for rel, year in unhealed if year in _SHARED_YEARS}
        if shared:
            with pytest.raises((SnapshotError, UnreadableInput)) as refused:
                load_snapshot("hist-test", FeatureStore(dst, lake), CONV, field_map=FIELD_MAP, exclude=EXCLUDE)
            named = set(re.findall(_NAMED, str(refused.value)))
            assert named and named <= shared, (str(refused.value), shared)
            return
        got = load_snapshot("hist-test", FeatureStore(dst, lake), CONV, field_map=FIELD_MAP, exclude=EXCLUDE,
                            expect=ref.inputs)
        _same_selection(got, ref)
        assert got.key() == ref.key() and got.simulate("rank(close)").weights.equals(_RUNS[via].weights)
        inputs = {rel for rel, _ in unhealed if rel in _HOLDOUT_INPUTS}
        spoiled = {f"{rel}/year={year}.parquet" for rel, year in unhealed if rel in _HOLDOUT_INPUTS}
        problems = " | ".join(got.holdout_problems)
        named = set(re.findall(_NAMED, problems))
        assert named <= spoiled, (named, spoiled)
        if got.holdout is None:
            assert "features/returns" in inputs and len(got.holdout_problems) == 1
            assert problems.startswith("the returns from 2024-01-01 cannot be read")
            assert named and all(n.startswith("features/returns/") for n in named)
            return
        gap = any(rel == "features/fnd_eps" for rel, _ in unhealed)
        if gap:
            assert "fnd_eps" in got.holdout_gaps and "fnd_eps" in got.missing("rank(fnd_eps)", "holdout")
        if not inputs:  # the holdout runs: every spoiled input was repaired, or only a search field is spoiled
            assert got.holdout_problems == ()
            if gap:
                with pytest.raises(MissingFields, match="fnd_eps"):
                    got.simulate("rank(fnd_eps)", got.settings("holdout"))
            else:
                assert got.holdout == ref.holdout and got.holdout_inputs == ref.holdout_inputs
            assert got.simulate("rank(close)", got.settings("holdout")).dates == LONG_HOLDOUT
            return
        assert named, problems
        if len(spoiled) == 1:
            assert named == spoiled, problems
        with pytest.raises(SnapshotError, match="the holdout cannot be run"):
            got.simulate("rank(close)", got.settings("holdout"))


@settings(max_examples=16, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(years=st.permutations(_HOLDOUT_YEARS).map(lambda p: tuple(p[:2])), delete=st.booleans(),
       stage=st.sampled_from(("_windows", "_check_universes")))
@example(years=(2024, 2025), delete=False, stage="_windows")  # the reported case (ENG-595)
def test_a_sidecar_that_cannot_be_read_never_hides_a_change_to_a_pinned_year(long_base, years, delete, stage):
    """The loader pins every holdout year's returns before it reads the windows. Then (after the windows, or after
    the universes) the returns of one holdout year are rebuilt or deleted, and another holdout year's sidecar is made
    not text: the load raises ``InputChanged`` naming the rebuilt file. The sidecar that cannot be read never stands
    in for the change as a holdout problem (ENG-420, ENG-595)."""
    import alphalab.search.snapshot as loader

    changed, spoiled = years
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = shutil.copytree(long_base, Path(tmp) / "alphalab", copy_function=os.link)
        returns = root / "features" / "returns"
        original = getattr(loader, stage)

        def then_rebuild(*args):
            result = original(*args)
            path = returns / f"year={changed}.parquet"
            if delete:
                path.unlink()
            else:
                rebuilt = pl.read_parquet(path).with_columns(pl.lit(9.0).alias("1"))
                path.unlink()
                rebuilt.write_parquet(path)
            _spoil(returns / f"year={spoiled}.parquet", "sidecar")
            return result

        patch.setattr(loader, stage, then_rebuild)
        with pytest.raises(InputChanged, match=f"features/returns/year={changed}"):
            load(root)


_SESSION_YEARS = tuple(range(2014, 2027))
_YEAR_INPUTS = ("universe/top3000", "universe/top500", "features/close", "features/returns", "features/fnd_eps",
                "features/fnd2_note")


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(gone=st.sets(st.sampled_from(_SESSION_YEARS), min_size=1).filter(lambda g: not set(range(2014, 2024)) <= g),
       data=st.data())
def test_a_year_without_sessions_needs_no_input_file(long_base, gone, data):
    """Every session of the ``gone`` years (selection or holdout years, interior or at an end) is removed from the
    calendar, then any input files of those years (universe member files, simulator inputs, search fields) are
    deleted. No run reads a year without a session, so the snapshot is exactly that of the same calendar with every
    file kept: search fields, exclusions, windows, identities, holdout problems and gaps. A selection run opens a
    field's files for exactly the years with a session in its read window (ENG-420; fixed on main by ENG-343)."""
    files = sorted((rel, y) for rel in _YEAR_INPUTS for y in sorted(gone))
    missing = data.draw(st.sets(st.sampled_from(files), min_size=1), label="missing")
    with tempfile.TemporaryDirectory() as tmp:
        ref = shutil.copytree(long_base, Path(tmp) / "ref" / "alphalab", copy_function=os.link)
        (ref / "master" / "calendar.parquet").unlink()
        write_calendar(ref, [d for d in LONG_CAL if d.year not in gone])
        dst = shutil.copytree(ref, Path(tmp) / "dst" / "alphalab", copy_function=os.link)
        for rel, year in missing:
            for p in (dst / rel).glob(f"year={year}.*"):
                p.unlink()

        def outcome(snap):
            return (snap.fields, dict(snap.excluded), snap.selection, snap.inputs, snap.key(), snap.holdout,
                    snap.holdout_problems, dict(snap.holdout_gaps), snap.holdout_inputs, snap.holdout_key())

        want, got = load(ref), load(dst)
        assert outcome(got) == outcome(want)
        opened, real = [], got.store._file
        got.store._file = lambda field, name: opened.append((field, name)) or real(field, name)
        expr = "rank(close) + rank(fnd_eps)"
        run = got.simulate(expr)
        sel = got.selection
        assert {int(n[5:9]) for f, n in opened if f == "close"} == {
            d.year for d in LONG_CAL if d.year not in gone and sel.warmup_start <= d <= sel.last_session}
        assert run.weights.equals(want.simulate(expr).weights)


def test_a_year_without_sessions_and_its_top3000_file_is_not_refused(root, snap):
    """The reported case: no 2020 session and no 2020 TOP3000 file (ENG-420)."""
    (root / "master" / "calendar.parquet").unlink()
    write_calendar(root, [d for d in CAL if d.year != 2020])
    want = load(root)
    for p in (root / "universe" / "top3000").glob("year=2020.*"):
        p.unlink()
    got = load(root)
    assert got.inputs == want.inputs and got.fields == want.fields == snap.fields
