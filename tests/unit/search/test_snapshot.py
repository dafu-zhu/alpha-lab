"""load_snapshot on a small synthetic lake: windows, field eligibility, refusals, candidate gate, identity.

Calendar: 306 daily warm-up sessions in 2013, the 2nd and 16th of each month 2014-2023 (selection), four holdout
sessions in 2024, then one calendar session without data. Four securities. Field names are made up.
"""

import os
import shutil
import tempfile
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from alphalab.build.features_pv1 import FIELDS as PV1_FIELDS
from alphalab.build.universe import UniverseRule
from alphalab.fields.field_map import FieldSpec
from alphalab.search.snapshot import (
    HOLDOUT_START, SELECTION_END, SELECTION_START, MissingFields, SnapshotError, SnapshotMismatch, load_snapshot,
)
from alphalab.sim.engine import WARMUP_SESSIONS, simulate
from alphalab.sim.metrics import metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore, InputChanged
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


def build(root):
    write_calendar(root, CAL)
    for f in PV1_FIELDS:
        put_field(root, f, [(d, s, pv1_value(f, s, i)) for i, d in enumerate(DATA) for s in SECS],
                  GROUP_DTYPE.get(f, pl.Float64))
    put_field(root, "fnd_eps", pit_rows(EPS_RECORDS, DATA))
    put_field(root, "fnd_old", [(d, s, 1.0 * s) for d in DATA if d.year <= 2017 for s in SECS])
    put_field(root, "fnd_brain", [(d, s, 1.0 * s) for d in DATA for s in SECS])
    put_field(root, "fnd2_note", [(d, s, 2.0 * s) for d in DATA for s in SECS if s != 4])  # sparse is fine
    put_field(root, "fnd2_spliced", [(d, s, 1.0 * s) for d in DATA for s in SECS])
    for name, members in (("top3000", SECS), ("top1000", SECS[:3]), ("top500", SECS[:2])):
        put_universe(root, name, [(d, s) for d in DATA for s in members])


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
    assert snap.fields == tuple(sorted([*public, "fnd_eps", "fnd2_note"]))
    assert snap.excluded["fnd_old"] == "no year file for 2018-2024"
    assert snap.excluded["fnd_brain"] == "field map status brain_only"
    assert snap.excluded["fnd2_spliced"] == "two recipes in one series"
    assert snap.excluded["anl_x"] == "dataset analyst4 is not in this snapshot"
    assert snap.excluded["_vwap_all"] == snap.excluded["_cumfacshr"] == "a simulator input, not a search field"
    assert snap.universes == ("TOP3000", "TOP1000", "TOP500") and snap.universe == "TOP3000"


def test_missing_field_stops_the_candidate_before_any_data_is_read(snap, monkeypatch):
    expr = "rank(fnd_old) - rank(close) + nope + _vwap_all"
    assert snap.missing(expr) == {
        "fnd_old": "no year file for 2018-2024",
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


HOLDOUT_DAYS = [d for d in DATA if d >= HOLDOUT_START]
EXPRS = ("rank(close)", "ts_delta(close, 3)", "rank(fnd_eps) - ts_mean(returns, 5)", "-ts_rank(vwap, 4)",
         "group_rank(open * volume, sector)", "ts_corr(close, adv20, 6) + rank(cap / sharesout)",
         "rank(dividend / close) + rank(split) + rank(adjfactor)")
RUNS = (("close", 0), ("close", 1), ("close", 2), ("vwap", 1))  # (execution, pnl_lag); vwap needs lag 1


def rewrite_holdout(base: Path, dst: Path, seed: int, null_share: float, members: bool, new_sec: bool) -> Path:
    """A copy of the lake whose every post-2023 value is new: each pv1 field and fnd_eps from ``seed`` (a share of
    rows absent, returns always present), TOP3000's 2024 members on each session drawn among the securities outside TOP1000
    (``members``), and a fifth security in 2024 only (``new_sec``). Files are hard links of ``base``; a rewritten
    one is unlinked first, so ``base`` is untouched."""
    shutil.copytree(base, dst, copy_function=os.link)
    rng = np.random.default_rng(seed)
    secs = (*SECS, 5) if new_sec else SECS
    for f in (*sorted(PV1_FIELDS), "fnd_eps"):
        for p in (dst / "features" / f).glob("year=2024.*"):
            p.unlink()
        rows = []
        for d in HOLDOUT_DAYS:
            for s in secs:
                if f != "returns" and rng.random() < null_share:
                    continue
                v = (rng.normal(0, 0.05) if f == "returns" else int(rng.integers(1, 4)) * 10 if f in GROUP_DTYPE
                     else rng.uniform(0.1, 100.0))
                rows.append((d, s, v))
        put_field(dst, f, rows, GROUP_DTYPE.get(f, pl.Float64))
    if members:
        for p in (dst / "universe" / "top3000").glob("year=2024.*"):
            p.unlink()
        put_universe(dst, "top3000", [(d, s) for d in HOLDOUT_DAYS  # TOP1000 (1-3) stays a subset
                                      for s in (*SECS[:3], *(s for s in secs[3:] if rng.random() < 0.5))])
    return dst


_BASE_SNAPS: dict = {}  # Conventions -> the unchanged lake's snapshot, or its refusal message


def _selection_run(root: Path, conv: Conventions, expr: str, variant: dict, cache: dict | None = None):
    """The selection-window result of ``expr``, or the refusal message when the snapshot refuses ``conv``."""
    snap = None if cache is None else cache.get(conv)
    if snap is None:
        try:
            snap = load_snapshot("hist-test", FeatureStore(root), conv, field_map=FIELD_MAP, exclude=EXCLUDE)
        except SnapshotError as e:
            snap = str(e)
        if cache is not None:
            cache[conv] = snap
    return snap if isinstance(snap, str) else snap.simulate(expr, snap.settings(**variant))


@settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(adjust=st.sampled_from(("raw", "backadjusted")), run=st.sampled_from(RUNS),
       vwap_source=st.sampled_from(("rth", "all")), scope=st.sampled_from(("inputs", "operators")),
       expr=st.sampled_from(EXPRS), delay=st.sampled_from((0, 1)), decay=st.sampled_from((0, 4)),
       neutralization=st.sampled_from(("NONE", "MARKET", "SECTOR")), seed=st.integers(0, 2**32 - 1),
       null_share=st.sampled_from((0.0, 0.3)), members=st.booleans(), new_sec=st.booleans())
def test_holdout_data_never_changes_a_selection_run(base, adjust, run, vwap_source, scope, expr, delay, decay,
                                                    neutralization, seed, null_share, members, new_sec):
    """Under any conventions the snapshot accepts, a selection-window run gives the same dates, weights, PnL,
    traded dollars and position counts whatever the post-2023 data holds (prices, corporate-action factors,
    returns, fundamentals, groups, universe members, a new security). Conventions it refuses run nothing."""
    conv = replace(Conventions(), price_adjustment=adjust, execution=run[0], pnl_lag=run[1], vwap_source=vwap_source,
                   pasteurize_scope=scope)
    variant = {"delay": delay, "decay": decay, "neutralization": neutralization}
    want = _selection_run(base, conv, expr, variant, _BASE_SNAPS)
    if isinstance(want, str):
        return
    with tempfile.TemporaryDirectory() as tmp:
        got = _selection_run(rewrite_holdout(base, Path(tmp) / "alphalab", seed, null_share, members, new_sec), conv,
                             expr, variant)
        assert not isinstance(got, str), got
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


def test_calendar_without_a_holdout_is_refused(root):
    write_calendar(root, WARMUP + SELECTION)
    with pytest.raises(SnapshotError, match="no holdout session"):
        load(root)


def test_universe_year_gap_is_refused(root):
    (root / "universe" / "top500" / "year=2019.parquet").unlink()
    with pytest.raises(SnapshotError, match="universe TOP500 has no member file for 2019"):
        load(root)


def test_universe_built_under_another_rule_is_refused(root):
    put_universe(root, "top1000", [(d, s) for d in DATA if d.year == 2016 for s in SECS[:3]],
                 rule=UniverseRule(lookback=99))
    with pytest.raises(ValueError, match="TOP1000 year=2016"):
        load(root)


def test_universe_without_members_at_a_window_edge_is_refused(root):
    put_universe(root, "top500", [(d, s) for d in DATA if d.year == 2024 and d != date(2024, 2, 16)
                                  for s in SECS[:2]])
    with pytest.raises(SnapshotError, match="universe TOP500 has no members on 2024-02-16"):
        load(root)


def test_incomplete_price_panel_is_refused(root):
    (root / "features" / "split" / "year=2015.parquet").unlink()
    with pytest.raises(SnapshotError, match="pv1 field split has no year file for 2015"):
        load(root)


def test_returns_missing_at_the_end_are_refused(root):
    for p in (root / "features" / "returns").glob("year=2024.*"):
        p.unlink()
    with pytest.raises(SnapshotError, match="no returns from 2024-01-01"):
        load(root)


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
    assert stale.read_text() == "e-new"  # replaced before it was read
    again = load_snapshot("hist-test", FeatureStore(root, lake), CONV, field_map=FIELD_MAP, exclude=EXCLUDE)
    assert again.inputs == snap.inputs and again.holdout == snap.holdout
