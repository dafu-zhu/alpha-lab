"""Calibration against BRAIN: acceptance thresholds, the grid, evaluation on a synthetic store, outputs."""

import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from alphalab.build.universe import UniverseRule
from alphalab.sim import calibrate
from alphalab.sim.calibrate import (
    ACCEPTANCE_BATCHES, GRID_BASE, UNIVERSE_RULES, AlphaFit, accept, conv_key, evaluate, finish, grid,
    load_brain, load_checkpoint, rank)
from alphalab.sim.engine import simulate
from alphalab.sim.metrics import metrics, yearly
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.calib_expressions import CALIB_EXPRESSIONS
from tests.unit.sim.conftest import put_field, put_matrix, put_universe, write_calendar

CALIB = Path("configs/brain_calibration")
NAN = math.nan


def F(aid, corr=0.9, s=0.0, t=0.0, f=0.0, y=5, missing=()) -> AlphaFit:
    return AlphaFit(aid, corr, s, t, f, y, missing)


SH = {"A": 1.0, "B": -0.8, "C": 0.5, "L": 0.3, "V": 1.7}  # C sits on the |Sharpe| = 0.5 edge; L is below it
BASE = [F("A", 0.9), F("B", 0.85), F("C", 0.70), F("L", 0.1)]  # median over A, B, C = 0.85; C = 0.70


def _with(aid, **kw) -> list[AlphaFit]:
    return [replace(f, **kw) if f.id == aid else f for f in BASE]


def test_accept_thresholds():
    assert accept(BASE, SH) == (True, [])  # every value on its bound passes; L's corr is not checked
    passing = [
        _with("A", sharpe_err=0.2), _with("A", sharpe_err=-0.2), _with("L", sharpe_err=0.2),
        _with("A", turnover_rel_err=0.15), _with("A", turnover_rel_err=-0.15),
        _with("A", fitness_err=0.2), _with("A", fitness_err=-0.2),
        _with("A", yearly_sign_match=4),
    ]
    for fits in passing:
        assert accept(fits, SH) == (True, []), fits
    failing = [
        (_with("C", pnl_corr=0.69), "C: pnl_corr 0.690"),  # median stays 0.85
        (_with("B", pnl_corr=0.84), "median pnl_corr 0.840"),  # each >= 0.70 still holds
        (_with("A", sharpe_err=0.21), "A: sharpe_err +0.210"),
        (_with("A", sharpe_err=-0.21), "A: sharpe_err -0.210"),
        (_with("L", sharpe_err=0.3), "L: sharpe_err +0.300"),  # Sharpe check covers every alpha
        (_with("A", turnover_rel_err=0.16), "A: turnover_rel_err +16.0%"),
        (_with("A", turnover_rel_err=-0.16), "A: turnover_rel_err -16.0%"),
        (_with("A", fitness_err=0.21), "A: fitness_err +0.210"),
        (_with("A", fitness_err=-0.21), "A: fitness_err -0.210"),
        (_with("A", yearly_sign_match=3), "A: yearly Sharpe sign matches 3"),
        (_with("A", pnl_corr=NAN), "A: pnl_corr nan"),
    ]
    for fits, msg in failing:
        ok, msgs = accept(fits, SH)
        assert not ok and any(m.startswith(msg) for m in msgs), (msg, msgs)


def test_accept_reports_not_evaluable_and_judges_the_rest():
    vwap = F("V", NAN, NAN, NAN, NAN, 0, missing=("vwap",))
    ok, msgs = accept([*BASE, vwap], SH)
    assert ok and msgs == ["V: not evaluable (missing data: vwap)"]
    ok, msgs = accept([vwap], SH)
    assert not ok and msgs[0] == "V: not evaluable (missing data: vwap)"
    assert any(m.startswith("no evaluable alphas") for m in msgs)


def test_grid_size_12():
    g = grid()
    assert len(g) == 12 and len(set(g)) == 12
    assert {c.vwap_source for c in g} == {"rth", "all"}
    assert {c.price_adjustment for c in g} == {"raw", "backadjusted"}
    assert {c.universe_rule for c in g} == set(UNIVERSE_RULES.values())
    assert UNIVERSE_RULES["adv20_monthly"] == UniverseRule()  # today's lake universes stay a candidate
    # batch 2 settled these: they are fixed, not searched
    assert (GRID_BASE.pnl_lag, GRID_BASE.truncation_mode, GRID_BASE.execution, GRID_BASE.pasteurize_inputs) == (
        1, "clip_once_pre_neutralize", "vwap", True)
    assert {replace(c, vwap_source=GRID_BASE.vwap_source, price_adjustment=GRID_BASE.price_adjustment,
                    universe_rule=GRID_BASE.universe_rule) for c in g} == {GRID_BASE}


def test_grid_smoke_size_2():
    g = grid("smoke")
    assert [c.price_adjustment for c in g] == ["raw", "backadjusted"]
    assert {replace(c, price_adjustment=GRID_BASE.price_adjustment) for c in g} == {GRID_BASE}
    with pytest.raises(ValueError, match="smoke"):
        grid("tiny")


def _four() -> list[Conventions]:
    """Four distinct conventions for the run_grid tests (task #2 is the third)."""
    return [replace(GRID_BASE, vwap_source=v, price_adjustment=a) for v in ("rth", "all") for a in ("raw", "backadjusted")]


def test_rank_by_median_corr_over_large_sharpe():
    ca, cb, cc, cd = (Conventions(pnl_lag=k) for k in range(4))
    a = [F("A", 0.9), F("B", 0.6), F("L", 0.99)]  # median over A, B = 0.75 (L's 0.99 does not count)
    b = [F("A", 0.8), F("B", 0.8), F("L", 0.0), F("V", NAN, missing=("vwap",))]  # 0.8; V is not evaluable
    c = [F("A", NAN), F("B", NAN)]  # a nan correlation counts as -1
    d = [F("L", 0.99)]  # no alpha with |BRAIN Sharpe| >= 0.5: score nan, last
    ranked = rank([(cd, d), (ca, a), (cc, c), (cb, b)], SH)
    assert [r[0] for r in ranked] == [cb, ca, cc, cd]
    assert [r[2] for r in ranked[:3]] == [pytest.approx(0.8), pytest.approx(0.75), -1.0] and math.isnan(ranked[3][2])


# --- evaluate() on a synthetic store against synthetic "BRAIN" files made from our own simulation ---

DAYS = [date(2020, 12, d) for d in (21, 22, 23, 24, 28, 29, 30, 31)] + [date(2021, 1, d) for d in (4, 5, 6, 7, 8, 11)]
SECS = (1, 2, 3, 4, 5, 6)
SETTINGS = SimSettings(startDate="2020-12-21", endDate="2021-01-08", truncation=0.3)
CONV = Conventions(booksize=1e6, excluded_windows=())


@pytest.fixture
def synth(tmp_path):
    root, calib = tmp_path / "store", tmp_path / "calib"
    rng = np.random.default_rng(7)
    write_calendar(root, DAYS)
    put_matrix(root, "sig", DAYS, rng.normal(size=(len(DAYS), len(SECS))).tolist(), SECS)
    put_matrix(root, "returns", DAYS, (0.02 * rng.normal(size=(len(DAYS), len(SECS)))).tolist(), SECS)
    put_field(root, "vwap", [(d, s, None) for d in DAYS for s in SECS])  # all null, like vwap before TAQ
    put_universe(root, "top3000", [(d, s) for d in DAYS for s in SECS])
    store = FeatureStore(root)
    res = simulate("sig", SETTINGS, store, CONV)
    m, y = metrics(res), yearly(res)
    cum = res.pnl.select("date", pnl=pl.col("pnl").cum_sum())
    # A1: BRAIN = us. A2: BRAIN Sharpe +0.3, turnover x1.25, fitness -0.1, PnL and yearly signs flipped.
    # A3: references the all-null vwap.
    brain = {
        "A1": ("sig", m.sharpe, m.turnover, m.fitness, cum, y["sharpe"]),
        "A2": ("sig", m.sharpe + 0.3, m.turnover * 1.25, m.fitness - 0.1, cum.with_columns(-pl.col("pnl")),
               -y["sharpe"]),
        "A3": ("rank(vwap - sig)", 1.0, 0.5, 0.5, cum, y["sharpe"]),
    }
    (calib / "pnl").mkdir(parents=True)
    pl.DataFrame([{"id": k, "expression": v[0], "sharpe": v[1], "turnover_pct": 100 * v[2], "fitness": v[3],
                   "returns_pct": 1.0} for k, v in brain.items()]).write_csv(calib / "summary.csv")
    pl.concat([pl.DataFrame({"id": k, "year": y["year"], "sharpe": v[5]}) for k, v in brain.items()]).write_csv(
        calib / "yearly.csv")
    settings = {f"settings.{k}": v for k, v in SETTINGS.to_brain().items()}
    pl.DataFrame([{"id": k, "alpha_id": f"x{k}", **settings} for k in brain]).write_csv(calib / "matched.csv")
    for k, v in brain.items():
        v[4].write_csv(calib / "pnl" / f"{k}.csv")
    return root, calib, res


def test_load_brain_synthetic(synth):
    root, calib, res = synth
    b = load_brain(calib)
    assert list(b) == ["A1", "A2", "A3"] and b["A3"].expression == "rank(vwap - sig)"
    assert b["A1"].settings == SETTINGS
    assert b["A1"].pnl["pnl"].to_list() == pytest.approx(res.pnl["pnl"].to_list())  # cumulative -> daily
    assert b["A1"].yearly_sharpe == dict(zip(*yearly(res).select("year", "sharpe")))


def test_unknown_fields_are_not_evaluable(synth):
    root, calib, res = synth
    b = load_brain(calib)["A1"]
    fit = calibrate._fit(replace(b, id="F", expression="rank(operating_income / sig)"), CONV, FeatureStore(root))
    assert fit.missing == ("operating_income",) and math.isnan(fit.pnl_corr)


def test_load_brain_reads_batch_dirs(synth):
    root, calib, res = synth
    cum = res.pnl.select("date", pnl=pl.col("pnl").cum_sum())
    s2 = replace(SETTINGS, decay=2, neutralization="NONE")
    bdir = calib / "batch9"
    for sub in ("pnl", "yearly-stats"):
        (bdir / sub).mkdir(parents=True)
    pl.DataFrame([{"id": "B1", "round": 1, "expression": "rank(sig)"}]).write_csv(calib / "batch9.csv")
    pl.DataFrame([{"id": "B1", "alpha_id": "xB1", "is.sharpe": 0.7, "is.fitness": 0.2, "is.turnover": 0.35,
                   **{f"settings.{k}": v for k, v in s2.to_brain().items()}}]).write_csv(bdir / "matched.csv")
    cum.write_csv(bdir / "pnl" / "B1.csv")
    pl.DataFrame({"year": [2020, 2021], "sharpe": [0.5, 0.9], "longCount": [3, 3]}).write_csv(
        bdir / "yearly-stats" / "B1.csv")
    pl.DataFrame({"x": [1]}).write_csv(calib / "notes.csv")  # a csv without a batch dir is not a manifest
    assert "B1" not in load_brain(calib, batches=("batch2",))  # only the listed batches
    b = load_brain(calib)
    assert list(b) == ["A1", "A2", "A3", "B1"]
    b1 = b["B1"]
    assert (b1.expression, b1.settings, b1.sharpe, b1.fitness, b1.turnover) == ("rank(sig)", s2, 0.7, 0.2, 0.35)
    assert b1.yearly_sharpe == {2020: 0.5, 2021: 0.9}
    assert b1.pnl["pnl"].to_list() == pytest.approx(res.pnl["pnl"].to_list())


def test_evaluate_synthetic(synth):
    root, calib, res = synth
    fits = {f.id: f for f in evaluate(CONV, FeatureStore(root), calib)}
    assert list(fits) == ["A1", "A2", "A3"]
    a1, a2, a3 = fits["A1"], fits["A2"], fits["A3"]
    assert a1.missing == () and a1.pnl_corr == pytest.approx(1.0)
    assert (a1.sharpe_err, a1.turnover_rel_err, a1.fitness_err) == (pytest.approx(0, abs=1e-12),) * 3
    assert a1.yearly_sign_match == 2  # both years (2020, 2021)
    assert a2.pnl_corr == pytest.approx(-1.0) and a2.sharpe_err == pytest.approx(-0.3)  # ours - BRAIN
    assert a2.turnover_rel_err == pytest.approx(1 / 1.25 - 1) and a2.fitness_err == pytest.approx(0.1)
    assert a2.yearly_sign_match == 0
    assert a3.missing == ("vwap",) and math.isnan(a3.pnl_corr) and a3.yearly_sign_match == 0
    assert [f.id for f in evaluate(CONV, FeatureStore(root), calib, ids=["A2"])] == ["A2"]


def test_worker_task_uses_rule_universe_file(synth, tmp_path):
    root, calib, _ = synth
    members = pl.DataFrame({"date": [d for d in DAYS for s in SECS[:4]], "sec_id": [s for _ in DAYS for s in SECS[:4]]},
                           schema={"date": pl.Date, "sec_id": pl.Int64})
    path = tmp_path / "top3000.parquet"
    members.write_parquet(path)
    rule = UniverseRule(rebalance="quarterly")
    conv = replace(CONV, universe_rule=rule)
    calibrate._init_worker(str(root), {rule: {"TOP3000": str(path)}}, str(calib))
    i, ids, fits, (rss_mb, commit_mb), seconds, pid = calibrate._evaluate_task(5, conv, ["A1"])
    assert (i, ids, pid) == (5, ["A1"], os.getpid()) and seconds >= 0
    assert rss_mb is None or rss_mb > 0
    expected = evaluate(conv, FeatureStore(root).with_universes({"TOP3000": members}), calib, ids=["A1"])
    assert fits == expected
    assert fits != evaluate(CONV, FeatureStore(root), calib, ids=["A1"])  # 4-name universe differs from the file
    with pytest.raises(ValueError, match="quarterly"):  # the files record the monthly rule: only views may differ
        evaluate(conv, FeatureStore(root), calib, ids=["A1"])


# --- finish(): ranking, acceptance, conventions yaml (unless dry run), report locally + upload ---


class FakeLake:
    def __init__(self, root: Path):
        self.root, self.puts = root, []

    def local_path(self, key: str) -> Path:
        return self.root / key

    def put_file(self, local: Path, key: str) -> None:
        self.puts.append((Path(local), key))


def _brain_stub():
    s = SimSettings(startDate="2019-01-01", endDate="2023-12-31")
    return {k: calibrate.BrainAlpha(k, "close", s, v, 0.5, 0.4, {}, pl.DataFrame()) for k, v in SH.items()}


@pytest.mark.parametrize("dry_run", [True, False])
def test_finish_writes_report_and_conventions(tmp_path, dry_run):
    yaml_path = tmp_path / "sim_conventions.yaml"
    Conventions().dump(yaml_path)
    before = yaml_path.read_text(encoding="utf-8")
    worse, better = Conventions(pnl_lag=1), Conventions(pnl_lag=0, price_adjustment="raw")
    vwap = F("V", NAN, NAN, NAN, NAN, 0, missing=("vwap",))
    results = [(worse, [F("A", 0.5), F("B", 0.5), vwap]), (better, [F("A", 0.9), F("B", 0.6, s=0.25), vwap])]
    lake = FakeLake(tmp_path / "lake")
    key = "alphalab/reports/calibration/2026-12-01-smoke.md"
    code = finish(results, _brain_stub(), dry_run=dry_run, conventions_path=yaml_path, client=lake,
                  report_key=key, meta={"runtime": "1 s"})
    assert code == 1  # B: corr 0.6 < 0.70 and sharpe_err 0.25
    if dry_run:
        assert yaml_path.read_text(encoding="utf-8") == before
    else:
        assert Conventions.load(yaml_path) == better
    report = lake.local_path(key)
    assert lake.puts == [(report, key)]
    text = report.read_text(encoding="utf-8")
    assert "Not evaluable" in text and "V | vwap" in text
    assert text.index("Not evaluable") < text.index("Per-alpha")  # listed prominently, before the tables
    assert "B: pnl_corr 0.600" in text and "B: sharpe_err +0.250" in text
    assert ("dry run" in text) == dry_run and "1 s" in text
    assert "| rank | vwap_source | price_adjustment | universe | median corr |" in text
    assert "| 1 | rth | raw | adv20_monthly | 0.750 | 0.600 | 3 |" in text  # best first


# --- local-only checks: BRAIN calibration files and the lake mirror ---


def test_load_brain_real():
    if not (CALIB / "pnl").is_dir():
        pytest.skip("configs/brain_calibration/ absent (local BRAIN data only)")
    b = load_brain(CALIB, batches=ACCEPTANCE_BATCHES)  # the diagnostic batches (3-5) hold near-empty probes
    b1 = {k: v for k, v in b.items() if k in CALIB_EXPRESSIONS}  # batch 1; later batches come from manifests
    assert sorted(b1) == sorted(CALIB_EXPRESSIONS)
    assert {k: v.expression for k, v in b1.items()} == CALIB_EXPRESSIONS
    for a in b1.values():
        assert a.settings.universe == "TOP3000"
    for a in b.values():
        assert (a.settings.delay, a.settings.startDate, a.settings.endDate) == (1, "2019-01-01", "2023-12-31")
        assert a.pnl.height == 1236 and a.pnl["date"].dtype == pl.Date
        assert a.pnl.filter(pl.col("date").is_between(date(2020, 3, 2), date(2020, 3, 31))).is_empty()
        assert sorted(a.yearly_sharpe) == [2019, 2020, 2021, 2022, 2023]


def _mirror_store() -> FeatureStore:
    from dotenv import dotenv_values  # read .env without changing os.environ for other tests

    base = os.getenv("LOCAL_STORAGE_PATH") or dotenv_values().get("LOCAL_STORAGE_PATH")
    if not base:
        pytest.skip("LOCAL_STORAGE_PATH unset (no lake mirror)")
    store = FeatureStore(Path(os.path.expanduser(base)) / "lake" / "alphalab")
    if not {"close", "adjfactor", "returns"} <= store.fields() or not (store.root / "master").is_dir():
        pytest.skip("lake mirror without features/master")
    return store


@pytest.mark.parametrize("ticker", ["AAPL", "TSLA"])
def test_real_split_continuity(ticker):
    store = _mirror_store()
    before, split = date(2020, 8, 28), date(2020, 8, 31)  # AAPL 4:1 and TSLA 5:1 splits, effective 08-31
    listings = pl.read_parquet(store.root / "master" / "listings.parquet")
    sid = listings.filter((pl.col("ticker") == ticker) & (pl.col("valid_from") <= before)
                          & (pl.col("valid_to").is_null() | (pl.col("valid_to") >= split)))["sec_id"].unique()
    assert sid.len() == 1, sid
    col = str(sid[0])
    lo, hi = date(2020, 8, 3), date(2020, 9, 30)
    adj = store.load("close", lo, hi, adjust="backadjusted").filter(pl.col("date").is_in([before, split]))[col]
    raw = store.load("close", lo, hi).filter(pl.col("date").is_in([before, split]))[col]
    ret = store.load("returns", lo, hi).filter(pl.col("date") == split)[col][0]
    step = math.log(adj[1] / adj[0])
    assert abs(math.log(raw[1] / raw[0])) > 1.0  # the raw series jumps by the split ratio
    assert abs(step - math.log1p(ret)) < 0.01  # back-adjusted step = the day's total return, no split jump
    if ticker == "AAPL":  # TSLA really rose 12.6% on 08-31 (CRSP return 0.1257): |log ratio| 0.118, so no < 0.1
        assert abs(step) < 0.1


def test_cli_sim_calibrate_args():
    from alphalab import cli

    args = cli._build_parser().parse_args(
        ["sim", "calibrate", "--grid-size", "smoke", "--dry-run", "--workers", "2", "--resume"])
    assert (args.grid_size, args.dry_run, args.workers, args.resume) == ("smoke", True, 2, True)
    assert args.handler is cli.SUBCOMMANDS["sim"]["calibrate"][1]
    d = cli._build_parser().parse_args(["sim", "calibrate"])
    assert (d.grid_size, d.dry_run, d.workers, d.resume) == ("full", False, None, False)  # None -> default_workers()
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["sim", "calibrate", "--grid-size", "tiny"])


@pytest.mark.parametrize("avail_gb, expected", [(100.0, 3), (15.0, 2), (14.5, 2), (14.0, 1), (2.0, 1)])
def test_default_workers_fit_budget_and_available_memory(monkeypatch, avail_gb, expected):
    psutil = pytest.importorskip("psutil")
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("VM", (), {"available": avail_gb * 2**30})())
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    # min(20 GB budget, available - 1.5 GB reserve) // 6.5 GB per worker, at least 1
    assert calibrate.default_workers() == expected


# --- fix round 1: post-gap step guard, psutil fallback, checkpoint / resume / retry ---

PINNED_DEFAULT_KEY = "2ca317948c099f8d"  # changes whenever Conventions gains a field  # conv_key(Conventions()) as of this commit
WEEKDAYS = [d for d in (date(2021, 3, 1) + timedelta(days=k) for k in range(90)) if d.weekday() < 5][:60]
HOLE = range(30, 40)  # sessions BRAIN omits (like 2020-03); WEEKDAYS[40] = 2021-04-26 follows the hole


def _write_gap_calib(root: Path, accumulate: bool) -> None:
    """One alpha G1 with daily PnL ±100 (+100 inside the hole). ``accumulate``: the cumulative series keeps the
    omitted days' PnL, so the post-gap step is 11 days' worth instead of one."""
    v = [100.0 * (-1) ** k if k not in HOLE else 100.0 for k in range(60)]
    cum = np.cumsum([0.0 if k in HOLE and not accumulate else x for k, x in enumerate(v)])
    kept = [k for k in range(60) if k not in HOLE]
    (root / "pnl").mkdir(parents=True)
    pl.DataFrame([{"id": "G1", "expression": "close", "sharpe": 1.0, "turnover_pct": 50.0, "fitness": 1.0,
                   "returns_pct": 1.0}]).write_csv(root / "summary.csv")
    pl.DataFrame({"id": ["G1"], "year": [2021], "sharpe": [1.0]}).write_csv(root / "yearly.csv")
    pl.DataFrame([{"id": "G1", **{f"settings.{k}": v for k, v in SETTINGS.to_brain().items()}}]).write_csv(
        root / "matched.csv")
    pl.DataFrame({"date": [WEEKDAYS[k] for k in kept], "pnl": cum[kept]}).write_csv(root / "pnl" / "G1.csv")


def test_gap_step_guard_passes_one_day_step(tmp_path):
    _write_gap_calib(tmp_path, accumulate=False)
    pnl = load_brain(tmp_path, sessions=WEEKDAYS)["G1"].pnl
    assert pnl.height == 50 and pnl.filter(pl.col("date") == WEEKDAYS[40])["pnl"].item() == 100.0


def test_gap_step_guard_raises_on_accumulated_step(tmp_path):
    _write_gap_calib(tmp_path, accumulate=True)  # step 1100 on 2021-04-26, ~11 x the daily std
    with pytest.raises(ValueError, match=r"G1: .*2021-04-26.*after 10 missing sessions"):
        load_brain(tmp_path, sessions=WEEKDAYS)


def test_gap_step_guard_non_strict_drops_with_warning_and_keeps_others(tmp_path, caplog):
    _write_gap_calib(tmp_path, accumulate=True)
    b6 = tmp_path / "batch6"
    (b6 / "pnl").mkdir(parents=True)
    (b6 / "yearly-stats").mkdir()
    pl.DataFrame({"id": ["P1", "P2"], "expression": ["close", "close"]}).write_csv(tmp_path / "batch6.csv")
    row = {f"settings.{k}": v for k, v in SETTINGS.to_brain().items()}
    pl.DataFrame([{"id": i, "is.sharpe": 1.0, "is.turnover": 0.5, "is.fitness": 1.0, **row} for i in ("P1", "P2")]
                 ).write_csv(b6 / "matched.csv")
    g = pl.read_csv(tmp_path / "pnl" / "G1.csv")  # accumulated: trips the check
    ok = pl.DataFrame({"date": WEEKDAYS, "pnl": np.cumsum([100.0 * (-1) ** k for k in range(60)])})
    g.write_csv(b6 / "pnl" / "P1.csv")
    ok.write_csv(b6 / "pnl" / "P2.csv")
    for i in ("P1", "P2"):
        pl.DataFrame({"year": [2021], "sharpe": [1.0]}).write_csv(b6 / "yearly-stats" / f"{i}.csv")
    with pytest.raises(ValueError, match="G1"):
        load_brain(tmp_path, sessions=WEEKDAYS, batches=("batch6",))
    dropped: list[str] = []
    with caplog.at_level("WARNING"):
        got = load_brain(tmp_path, sessions=WEEKDAYS, batches=("batch6",), strict=False, dropped=dropped)
    assert "G1" not in got and "P1" not in got and "P2" in got
    assert sorted(dropped) == ["G1", "P1"]
    assert sum("dropping P1" in r.message for r in caplog.records) == 1


def test_default_workers_without_psutil_is_1(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)  # import psutil -> ImportError
    assert calibrate.default_workers() == 1


def test_conv_key_stable_and_distinct():
    g = grid()
    assert len({conv_key(c) for c in g}) == 12
    assert conv_key(replace(Conventions(), pnl_lag=1)) == conv_key(Conventions())
    assert conv_key(Conventions()) == PINNED_DEFAULT_KEY  # sha1 of the sorted JSON: same in every process


def _fake_task(i, conv, ids):
    """Stand-in for _evaluate_task. CALIB_TEST_MODE=once: task #2 fails on its first call; always: on every call.
    Each successful call leaves a marker file (calls are visible across processes)."""
    d, mode = Path(os.environ["CALIB_TEST_DIR"]), os.environ.get("CALIB_TEST_MODE", "ok")
    if i == 2 and (mode == "always" or (mode == "once" and not (d / "failed-2").exists())):
        (d / "failed-2").write_text(str(os.getpid()))
        raise RuntimeError("boom")
    (d / f"call-{i}-{'_'.join(ids)}-{os.getpid()}").touch()
    return i, list(ids), [F(a, corr=0.5 + i / 10) for a in ids], (1.0, 2.0), 0.0, os.getpid()


def _calls(d: Path) -> set[tuple[int, str]]:
    return {(int(p.name.split("-")[1]), a) for p in d.glob("call-*") for a in p.name.split("-")[2].split("_")}


def _threads(made: list):
    def factory(**kw):
        made.append(ThreadPoolExecutor(**kw))
        return made[-1]

    return factory


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    d = tmp_path / "markers"
    d.mkdir()
    monkeypatch.setenv("CALIB_TEST_DIR", str(d))
    return d


def test_run_grid_resume_skips_finished_pairs(tmp_path, fake_env):
    convs, ids = _four(), ["A1", "A2"]
    run_file = tmp_path / "run.jsonl"
    finished = {(conv_key(convs[0]), "A1"): F("A1", corr=0.11), (conv_key(convs[0]), "A2"): F("A2", corr=0.12),
                (conv_key(convs[1]), "A2"): F("A2", corr=0.13)}
    made: list = []
    results, _ = calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 2, done=finished, checkpoint=run_file,
                                    task=_fake_task, executor=_threads(made))
    assert _calls(fake_env) == {(1, "A1"), (2, "A1"), (2, "A2"), (3, "A1"), (3, "A2")}  # 3 finished pairs skipped
    assert [[f.pnl_corr for f in fits] for _, fits in results] == [
        [0.11, 0.12], [pytest.approx(0.6), 0.13], [pytest.approx(0.7)] * 2, [pytest.approx(0.8)] * 2]
    saved = load_checkpoint(run_file)  # the new pairs are checkpointed, one JSON line each
    assert len(run_file.read_text().splitlines()) == 5
    assert set(saved) == {(conv_key(c), a) for c in convs for a in ids} - set(finished)
    assert saved[(conv_key(convs[1]), "A1")] == results[1][1][0]
    again, _ = calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 2, done={**finished, **saved},
                                  checkpoint=run_file, task=_fake_task, executor=_threads(made))
    assert again == results and len(made) == 1  # everything finished: no pool at all


def test_run_grid_retries_transient_failure_in_fresh_worker(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("CALIB_TEST_MODE", "once")
    convs, ids = _four(), ["A1"]
    results, _ = calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 1, checkpoint=tmp_path / "run.jsonl",
                                    task=_fake_task)  # real ProcessPoolExecutor
    assert [fits[0].pnl_corr for _, fits in results] == [pytest.approx(0.5 + i / 10) for i in range(4)]
    failed_pid = int((fake_env / "failed-2").read_text())
    retry_pid = int(next(fake_env.glob("call-2-*")).name.split("-")[3])
    assert retry_pid != failed_pid  # the retry ran in a fresh worker process
    assert len(load_checkpoint(tmp_path / "run.jsonl")) == 4


def test_run_grid_two_failures_fail_the_run(tmp_path, fake_env, monkeypatch):
    monkeypatch.setenv("CALIB_TEST_MODE", "always")
    convs, ids, made = _four(), ["A1"], []
    with pytest.raises(RuntimeError, match=r"#2 .*failed twice.*--resume"):
        calibrate.run_grid(convs, ids, tmp_path, {}, tmp_path, 2, checkpoint=tmp_path / "run.jsonl",
                           task=_fake_task, executor=_threads(made))
    assert len(made) == 2  # first round, then one retry round in a fresh pool
    assert {k[0] for k in load_checkpoint(tmp_path / "run.jsonl")} == {conv_key(convs[i]) for i in (0, 1, 3)}


def test_run_file_resume_picks_latest_and_drops_partial_line(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    fresh = calibrate.open_run_file(tmp_path / "a", "smoke", resume=False)
    assert fresh == tmp_path / "a" / f"{date.today().isoformat()}-smoke.jsonl" and fresh.read_text() == ""
    tmp_path = tmp_path / "b"
    old, new = tmp_path / "2026-11-30-smoke.jsonl", tmp_path / "2026-12-01-smoke.jsonl"
    line = json.dumps({"key": "k", "id": "A1", "conventions": {}, "fit": asdict(F("A1"))}) + "\n"
    old.write_text(line)
    new.write_text(line + '{"key": "k", "id": "A2", "fi')  # crash mid-write
    (tmp_path / "2026-12-02-full.jsonl").write_text(line)  # another grid size: ignored
    assert calibrate.open_run_file(tmp_path, "smoke", resume=True) == new
    assert new.read_text() == line and set(load_checkpoint(new)) == {("k", "A1")}


def test_fresh_run_rotates_todays_nonempty_run_file(tmp_path):
    today = tmp_path / f"{date.today().isoformat()}-smoke.jsonl"
    line = json.dumps({"key": "k", "id": "A1", "conventions": {}, "fit": asdict(F("A1"))}) + "\n"
    today.write_text(line)
    assert calibrate.open_run_file(tmp_path, "smoke", resume=False) == today
    assert today.read_text() == ""
    rotated = [p for p in tmp_path.glob("*.jsonl") if p != today]
    assert len(rotated) == 1 and rotated[0].read_text() == line
    assert re.fullmatch(rf"{today.stem}\.\d{{6}}\.jsonl", rotated[0].name)
    assert calibrate.open_run_file(tmp_path, "smoke", resume=True) == today  # --resume ignores rotated files
    today.write_text(line)
    calibrate.open_run_file(tmp_path, "smoke", resume=False)  # same second again: a second, distinct rotation
    assert len([p for p in tmp_path.glob("*.jsonl") if p != today]) == 2
    today.write_text("")
    calibrate.open_run_file(tmp_path, "smoke", resume=False)  # an empty file is not rotated
    assert len(list(tmp_path.glob("*.jsonl"))) == 3


def test_process_pools_use_spawn():
    import inspect

    with calibrate._spawn_pool(max_workers=1) as ex:
        assert ex._mp_context.get_start_method() == "spawn"
        assert ex.submit(os.getpid).result() != os.getpid()
    assert inspect.signature(calibrate.run_grid).parameters["executor"].default is calibrate._spawn_pool
    src = inspect.getsource(calibrate)
    assert src.count("ProcessPoolExecutor(") == 1  # only inside _spawn_pool (run's universe build uses it too)
    assert "_spawn_pool(max_workers=1)" in inspect.getsource(calibrate.run)


def test_empty_brain_pnl_loads_as_an_empty_daily_series():
    empty = pl.DataFrame({"date": [], "pnl": []}, schema={"date": pl.String, "pnl": pl.String})
    out = calibrate._daily("F001", empty, None)
    assert out.is_empty() and out.schema == {"date": pl.Date, "pnl": pl.Float64}
