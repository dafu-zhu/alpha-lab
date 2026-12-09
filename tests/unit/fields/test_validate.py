from __future__ import annotations

import math

import polars as pl
import pytest
import yaml
from hypothesis import HealthCheck, given, settings as hyp_settings
from hypothesis import strategies as st

from alphalab.fields.field_map import FieldSpec, dump_field_map, load_field_map
from alphalab.fields.validate import apply_statuses, probe_manifest, probe_notes, score_batch, score_probes
from alphalab.sim.calibrate import AlphaFit


def _spec(fid, family="compustat_item", dataset="fundamental6", kind="MATRIX", params=None, status=("unvalidated",)):
    if params is None:
        params = {"table": "q", "item": "x"} if family == "compustat_item" else {}
    return FieldSpec(fid, dataset, kind, family, params, status)


def _risk(fid, form):
    return _spec(fid, "risk", "model51", params={"kind": "beta", "window": 30, "form": form})


def _specs():
    s = [_spec(f"f{i}") for i in range(5)]
    s += [_spec("vec", dataset="analyst4", kind="VECTOR"), _spec("bo", "brain_only", params={}), _risk("rs", "share"),
          _risk("rv", "variance")]
    return {x.id: x for x in s}


def _catalog(tmp_path):
    rows = [("f0", 10), ("f1", 50), ("f2", 30), ("f3", 20), ("f4", 40), ("vec", 5), ("bo", 999), ("rs", 1), ("rv", 2)]
    p = tmp_path / "cat.csv"
    p.write_text("id,dataset.id,type,alphaCount\n" + "\n".join(f"{i},d,MATRIX,{n}" for i, n in rows),
                 encoding="utf-8")
    return p


def test_manifest_picks_top_fields_per_family_and_both_probes(tmp_path):
    m = probe_manifest(_specs(), _catalog(tmp_path), per_family=3)
    assert m.columns == ["id", "round", "group", "expression", "universe", "decay", "neutralization",
                         "truncation", "question", "field"]
    fields = set(m["field"])
    assert {"f1", "f4", "f2"} <= fields and not {"f3", "f0", "bo"} & fields  # top 3 by alphaCount; brain_only skipped
    assert {"rs", "rv"} <= fields  # risk split by form
    f1 = m.filter(pl.col("field") == "f1")
    assert f1["expression"].to_list() == ["rank(f1)", "-rank(ts_delta(f1, 63))"]
    assert set(m["universe"]) == {"TOP3000"} and set(m["neutralization"]) == {"MARKET"}
    assert set(m["decay"]) == {0} and set(m["truncation"]) == {0.08}
    assert m["id"][0] == "F001" and m["id"].n_unique() == m.height
    assert m["round"].max() == 2 and m.group_by("round").len()["len"].max() <= 10
    vec = m.filter(pl.col("field") == "vec")
    assert vec["expression"][0] == "rank(vec_avg(vec))"


def _fits(manifest, corr):
    return [AlphaFit(i, corr.get(i, 0.99), 0, 0, 0, 0) for i in manifest["id"]]


def _two(fid_corrs):
    rows = []
    for f, _ in fid_corrs:
        for k in (1, 2):
            rows.append({"id": f"{f}{k}", "field": f})
    return pl.DataFrame(rows)


def test_score_thresholds_and_worst_probe_wins():
    man = _two([("a", 0), ("b", 0), ("c", 0), ("d", 0), ("e", 0)])
    corr = {"a1": 0.99, "a2": 0.96, "b1": 0.99, "b2": 0.90, "c1": 0.80, "c2": 0.99, "d1": 0.99, "d2": 0.79,
            "e1": math.nan, "e2": 0.99}
    out = score_probes(_fits(man, corr), man)
    # e: a nan correlation (BRAIN's PnL flat/empty, or inputs missing) leaves the field unscored, it does not fail
    assert out == {"a": "replicated", "b": "approximated", "c": "approximated", "d": "fail"}


def test_score_writes_status_only_to_yaml(tmp_path):
    specs = {"a": _spec("a", status=("unvalidated",)), "b": _spec("b", status=("unvalidated", "history_only"),
             dataset="analyst4"), "c": _spec("c", status=("unvalidated",)), "z": _spec("z", "brain_only", params={},
             status=("brain_only",))}
    specs["b"] = _spec("b", "compustat_item", "analyst4", status=("history_only", "unvalidated"))
    # a, c same family: a replicated, c approximated -> family approximated; b alone replicated
    new = apply_statuses(specs, {"a": "replicated", "c": "approximated", "b": "replicated"})
    assert new["a"].status == ("approximated",) and new["c"].status == ("approximated",)
    assert set(new["b"].status) == {"history_only", "replicated"}
    assert new["z"].status == ("brain_only",)
    p = tmp_path / "fm.yaml"
    dump_field_map(new, p)
    text = p.read_text(encoding="utf-8")
    assert not any(isinstance(v, float) for v in _walk(yaml.safe_load(text)))
    assert load_field_map(p)["a"].status == ("approximated",)
    # failing family untouched
    kept = apply_statuses(specs, {"a": "fail", "c": "replicated"})
    assert kept["a"].status == ("unvalidated",) and kept["c"].status == ("unvalidated",)


def _walk(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)
    else:
        yield o


def test_only_a_finite_correlation_below_080_fails():
    man = _two([("a", 0), ("b", 0), ("c", 0), ("d", 0)])
    corr = {"a1": math.nan, "a2": math.nan, "b1": 0.79, "b2": math.nan, "c1": 0.99, "d1": 0.5}
    fits = [AlphaFit(i, corr[i], 0, 0, 0, 0) for i in corr]  # c2, d2 not simulated
    assert score_probes(fits, man) == {"b": "fail", "d": "fail"}  # a all nan, c half missing: unscored


def test_brain_only_status_never_gets_a_validity_status(tmp_path):
    specs = {"a": _spec("a"), "b": _spec("b", status=("brain_only",)),
             "h": _spec("h", status=("brain_only", "history_only"))}
    new = apply_statuses(specs, {"a": "replicated", "b": "replicated", "h": "replicated"})
    assert new["a"].status == ("replicated",)
    assert new["b"].status == ("brain_only",) and new["h"].status == ("brain_only", "history_only")
    # a family recipe with a brain_only status is not probed either
    cat = tmp_path / "cat.csv"
    cat.write_text("id,dataset.id,type,alphaCount\na,d,MATRIX,1\nb,d,MATRIX,9\nh,d,MATRIX,9\n", encoding="utf-8")
    assert set(probe_manifest(specs, cat)["field"]) == {"a"}


class _B:
    """A BrainAlpha stand-in: ``id`` and the daily ``pnl`` frame."""

    def __init__(self, pnl, pid=""):
        self.id = pid
        self.pnl = pl.DataFrame({"date": list(range(len(pnl))), "pnl": pnl}, schema={"date": pl.Int64, "pnl": pl.Float64})


def _batch(tmp_path):
    specs = {"a": _spec("a"), "c": _spec("c", dataset="analyst4")}  # two families
    fm = tmp_path / "field_map.yaml"
    dump_field_map(specs, fm)
    man = _two([("a", 0), ("c", 0)])
    return fm, man


def test_score_batch_without_any_scored_field_exits_1_and_keeps_the_yaml(tmp_path, capsys):
    fm, man = _batch(tmp_path)
    before = fm.read_bytes()
    report = tmp_path / "rep" / "batch6_scores.csv"
    # nothing simulated on BRAIN
    assert score_batch(man, {}, lambda b: None, fm, report) == 1
    assert fm.read_bytes() == before and "no field scored" in capsys.readouterr().out
    # every probe fitted, but BRAIN's PnL is flat (all zero) -> nan correlations -> unscored, not fail
    brain = {i: _B([0.0, 0.0, 0.0], i) for i in man["id"]}
    assert score_batch(man, brain, lambda b: AlphaFit(b.id, math.nan, 0, 0, 0, 0), fm, report) == 1
    assert fm.read_bytes() == before
    out = capsys.readouterr().out
    assert "no field scored" in out and "BRAIN PnL empty or flat" in out


def test_score_batch_writes_statuses_and_notes(tmp_path):
    fm, man = _batch(tmp_path)
    brain = {"a1": _B([1.0, -1.0, 2.0]), "a2": _B([1.0, 2.0, 0.5]), "c1": _B([0.0, 0.0, 0.0]), "c2": _B([1.0, 2.0])}
    corr = {"a1": 0.99, "a2": 0.97, "c1": math.nan, "c2": math.nan}
    missing = {"c2": ("y",)}
    ids = iter(man["id"])

    def fit(b):
        pid = next(ids)
        return AlphaFit(pid, corr[pid], 0, 0, 0, 0, missing.get(pid, ()))

    report = tmp_path / "batch6_scores.csv"
    assert score_batch(man, brain, fit, fm, report) == 0
    got = load_field_map(fm)
    assert got["a"].status == ("replicated",) and got["c"].status == ("unvalidated",)
    rep = pl.read_csv(report)
    assert rep["note"].fill_null("").to_list() == ["", "", "BRAIN PnL empty or flat", "missing local data: y"]
    assert rep["pnl_corr"].to_list()[:2] == [0.99, 0.97] and rep["pnl_corr"].null_count() == 2
    notes = probe_notes([], man, {})
    assert set(notes.values()) == {"not simulated"}


def test_score_batch_marks_gap_dropped_probe_unscored(tmp_path, capsys):
    fm, man = _batch(tmp_path)
    brain = {"a1": _B([1.0, -1.0, 2.0], "a1"), "c1": _B([1.0, 2.0, 0.5], "c1"), "c2": _B([1.0, 2.0, 0.7], "c2")}
    corr = {"a1": 0.99, "c1": 0.97, "c2": 0.98}
    report = tmp_path / "batch6_scores.csv"
    rc = score_batch(man, brain, lambda b: AlphaFit(b.id, corr[b.id], 0, 0, 0, 0), fm, report, gap_dropped={"a2"})
    assert rc == 0
    got = load_field_map(fm)
    assert got["a"].status == ("unvalidated",) and got["c"].status == ("replicated",)  # a keeps its status
    rep = pl.read_csv(report)
    assert rep["note"].fill_null("").to_list()[1] == "unscored: gap check"
    assert "unscored: gap check: 1" in capsys.readouterr().out


@hyp_settings(max_examples=8, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(batch_number=st.integers(min_value=1, max_value=999))
def test_field_commands_use_the_test_calibration_directory(tmp_path, batch_number):
    from alphalab import cli
    from alphalab.sim import calibrate

    batch = f"batch{batch_number}"
    default_dir = tmp_path / batch
    default_dir.mkdir(exist_ok=True)
    manifest = default_dir / f"{batch}.csv"
    contents = b"id,field\nF001,synthetic\n"
    manifest.write_bytes(contents)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calibrate, "CALIB_DIR", default_dir)
        assert calibrate.calibration_dir() == tmp_path / "brain_calibration"
        assert cli._run_subcommand(["fields", "score", "--batch", batch]) == 1

    assert list(default_dir.iterdir()) == [manifest]
    assert manifest.read_bytes() == contents


def test_cli_fields_score_without_a_manifest_exits_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ALPHALAB_CALIB_DIR", str(tmp_path))
    from alphalab import cli

    assert cli._run_subcommand(["fields", "score"]) == 1
    assert "batch6.csv not found" in capsys.readouterr().out


def test_cli_fields_score_passes_the_trading_calendar(tmp_path, monkeypatch):
    """The post-gap check must see market holidays as sessions that do not exist, not as missing ones."""
    from datetime import date

    from alphalab import cli
    from alphalab.fields import validate
    from alphalab.sim import calibrate, settings, store

    pl.DataFrame({"id": ["a1"]}).write_csv(tmp_path / "batch6.csv")
    cal = [date(2020, 5, 22), date(2020, 5, 26)]  # Memorial Day 2020-05-25 is not a session

    class _Store:
        def sessions(self, lo, hi):
            return cal

    seen = {}

    def _load(calib_dir, sessions=None, batches=None, strict=True, dropped=None):
        seen["sessions"], seen["strict"] = sessions, strict
        return {}

    monkeypatch.setenv("ALPHALAB_CALIB_DIR", str(tmp_path))
    monkeypatch.setattr(calibrate, "load_brain", _load)
    monkeypatch.setattr(store.FeatureStore, "from_env", classmethod(lambda cls: _Store()))
    monkeypatch.setattr(settings.Conventions, "load", classmethod(lambda cls: None))
    monkeypatch.setattr(validate, "score_batch", lambda *a, **k: 0)
    assert cli._run_subcommand(["fields", "score"]) == 0
    assert seen == {"sessions": cal, "strict": False}


def test_family_key_follows_the_recipe_sub_path():
    from alphalab.fields.validate import family_key

    def k(fid, family, dataset="fundamental6", vector=False, **params):
        return family_key(FieldSpec(fid, dataset, "VECTOR" if vector else "MATRIX", family, params, ("unvalidated",)))

    # fundamental6: table, and the YTD / cap-join / plain paths
    assert k("a", "compustat_item", table="q", item="atq") == ("fundamental6", "compustat_item", "q", "plain")
    assert k("b", "compustat_item", table="a", item="at") == ("fundamental6", "compustat_item", "a", "plain")
    assert k("c", "compustat_item", table="q", item="capxy")[2:] == ("q", "ytd")
    assert k("d", "compustat_expr", table="q", expr="oancfy")[2:] == ("q", "ytd")
    assert k("e", "compustat_expr", table="q", expr="cap_mm + dlttq + dlcq - cheq")[2:] == ("q", "cap")
    assert k("f", "compustat_expr", table="q", expr="dlttq + dlcq")[2:] == ("q", "plain")
    assert k("g", "compustat_expr", table="a", expr="ib + dp")[2:] == ("a", "plain")
    # a Compustat view prefix (fnd6_newqv1300_<item>) is its own family; plain fnd6_<item> keys are unchanged
    assert k("fnd6_newqv1300_atq", "compustat_item", table="q", item="atq")[2:] == ("q", "plain", "fnd6_newqv1300")
    assert k("fnd6_atq", "compustat_item", table="q", item="atq")[2:] == ("q", "plain")
    assert k("fnd6_newqeventv110_actq", "compustat_events", vector=True, table="q", item="actq")[2:] == (
        "q", "fnd6_newqeventv110")
    assert k("fnd6_eventv110_atq", "compustat_events", vector=True, table="q", item="atq")[3] == "fnd6_eventv110"
    # analyst4: horizon / stat / periodicity
    a4 = {"dataset": "analyst4"}
    assert k("s1", "ibes_stat", **a4, measure="EPS", fpi=1, stat="mean")[2:] == ("fpi1", "mean")
    assert k("s6", "ibes_stat", **a4, measure="EPS", fpi=6, stat="mean")[2:] == ("fpi6", "mean")
    assert k("s7", "ibes_stat", **a4, measure="SAL", fpi=1, stat="high")[2:] == ("fpi1", "high")
    assert k("v1", "ibes_actual", **a4, measure="EPS", pdicity="QTR")[2:] == ("QTR",)
    assert k("g1", "ibes_guidance", **a4, measure="EPS", pdicity="ANN", stat="mid")[2:] == ("ANN", "mid")
    assert k("x1", "ibes_flag", **a4, measure="EPS", fpi=1)[2:] == ("fpi1",)
    # model51: kind and form
    m51 = {"dataset": "model51"}
    assert k("r1", "risk", **m51, kind="beta", window=30, form="share")[2:] == ("beta", "share")
    assert k("r2", "risk", **m51, kind="correlation", window=90, form="share")[2:] == ("correlation", "share")
    assert k("r3", "risk", **m51, kind="beta", window=60, form="share") == k("r1", "risk", **m51, kind="beta",
                                                                              window=30, form="share")


def test_manifest_cap_takes_fewer_fields_per_family(tmp_path):
    specs = {}
    for fam in range(25):
        for j in range(3):
            fid = f"f{fam}_{j}"
            specs[fid] = _spec(fid, "ibes_stat", "analyst4", params={"measure": "EPS", "fpi": 1, "stat": f"s{fam}"})
    cat = tmp_path / "cat.csv"
    cat.write_text("id,dataset.id,type,alphaCount\n" + "\n".join(f"{f},d,MATRIX,{i}" for i, f in enumerate(specs)),
                   encoding="utf-8")
    # 25 families x 3 fields x 2 probes = 150 > 120 -> 2 per family = 100
    m = probe_manifest(specs, cat)
    assert m.height == 100 and m.group_by("group").agg(pl.col("field").n_unique())["field"].to_list() == [2] * 25
    assert set(m.filter(pl.col("group") == "analyst4:ibes_stat:fpi1:s0")["field"]) == {"f0_2", "f0_1"}  # top count
    # 2 per family still too many -> 1 per family
    assert probe_manifest(specs, cat, max_probes=60).height == 50
    # within the cap the requested per_family stands; below 1 it never goes
    assert probe_manifest(specs, cat, max_probes=150).height == 150
    assert probe_manifest(specs, cat, max_probes=10).height == 50


def test_manifest_only_listed_fields_with_prefix_and_supersedes(tmp_path):
    from alphalab.fields.validate import probe_manifest as pm

    m = pm(_specs(), _catalog(tmp_path), only=["f0", "rs"], prefix="G", supersedes="F001,F002")
    assert m["id"].to_list() == ["G001", "G002", "G003", "G004"]
    assert sorted(set(m["field"])) == ["f0", "rs"]  # every listed field, whatever per_family says
    assert m["supersedes"].to_list() == ["F001,F002"] * 4
    assert "supersedes" not in pm(_specs(), _catalog(tmp_path)).columns  # the batch-6 layout is unchanged
    for bad in ("bo", "zz"):  # brain_only (no recipe) and unknown ids are refused
        with pytest.raises(ValueError, match=bad):
            pm(_specs(), _catalog(tmp_path), only=[bad])


def test_combine_manifests_drops_superseded_probes():
    from alphalab.fields.validate import combine_manifests

    six = pl.DataFrame({"id": ["F1", "F2", "F3"], "field": ["a", "a", "b"]})
    seven = pl.DataFrame({"id": ["G1", "G2"], "field": ["c", "c"], "supersedes": ["F1, F2", "F1, F2"]})
    got = combine_manifests([six, seven])
    assert got["id"].to_list() == ["F3", "G1", "G2"]
    assert combine_manifests([six])["id"].to_list() == ["F1", "F2", "F3"]
    with pytest.raises(ValueError, match="F1"):
        combine_manifests([six, six])


def test_score_batch_final_turns_failing_families_brain_only(tmp_path, capsys):
    specs = {"a": _spec("a"), "a2": _spec("a2"),
             "c": _spec("c", dataset="analyst4", status=("unvalidated", "history_only")),
             "c2": _spec("c2", dataset="analyst4", status=("unvalidated", "history_only"))}
    fm = tmp_path / "field_map.yaml"
    dump_field_map(specs, fm)
    man = _two([("a", 0), ("c", 0)])
    corr = {"a1": 0.99, "a2": 0.97, "c1": 0.99, "c2": 0.5}
    brain = {i: _B([1.0, -1.0, 2.0], i) for i in man["id"]}
    fit = lambda b: AlphaFit(b.id, corr[b.id], 0, 0, 0, 0)  # noqa: E731
    report = tmp_path / "scores.csv"
    assert score_batch(man, brain, fit, fm, report) == 0  # not final: a failing family keeps its status
    assert load_field_map(fm)["c2"].status == ("unvalidated", "history_only")
    assert "FAILING family" in capsys.readouterr().out
    assert score_batch(man, brain, fit, fm, report, final=True) == 0
    got = load_field_map(fm)
    assert got["a"].status == got["a2"].status == ("replicated",)
    assert got["c"].status == got["c2"].status == ("brain_only", "history_only")  # the whole family
    assert (got["c"].family, got["c"].params) == (specs["c"].family, specs["c"].params)  # the recipe is kept
    assert "BRAIN-ONLY family (failed its fix round)" in capsys.readouterr().out


def test_cli_fields_score_reads_several_batches(tmp_path, monkeypatch):
    from alphalab import cli
    from alphalab.fields import validate
    from alphalab.sim import calibrate, settings, store

    pl.DataFrame({"id": ["F1", "F2"], "field": ["a", "a"]}).write_csv(tmp_path / "batch6.csv")
    pl.DataFrame({"id": ["G1"], "field": ["b"], "supersedes": ["F2"]}).write_csv(tmp_path / "batch7.csv")

    class _Store:
        def sessions(self, lo, hi):
            return []

    seen = {}

    def _load(calib_dir, sessions=None, batches=None, strict=True, dropped=None):
        seen["batches"] = batches
        return {}

    def _score(manifest, brain, fit, fm, report, gap_dropped=(), final=False):
        seen.update(ids=manifest["id"].to_list(), report=report.name, final=final)
        return 0

    monkeypatch.setenv("ALPHALAB_CALIB_DIR", str(tmp_path))
    monkeypatch.setattr(calibrate, "load_brain", _load)
    monkeypatch.setattr(store.FeatureStore, "from_env", classmethod(lambda cls: _Store()))
    monkeypatch.setattr(settings.Conventions, "load", classmethod(lambda cls: None))
    monkeypatch.setattr(validate, "score_batch", _score)
    assert cli._run_subcommand(["fields", "score", "--batch", "batch6", "--batch", "batch7", "--final"]) == 0
    assert seen == {"batches": ("batch6", "batch7"), "ids": ["F1", "G1"], "report": "fields_scores.csv",
                    "final": True}
    assert cli._run_subcommand(["fields", "score"]) == 0  # default: batch6 alone
    assert seen["batches"] == ("batch6",) and seen["report"] == "batch6_scores.csv" and seen["final"] is False


def test_family_status_is_the_median_of_its_fields_worst_probes():
    from alphalab.fields.validate import score_families

    specs = {f: _spec(f) for f in ("a", "b", "c")}  # one family (fundamental6 compustat_item q plain)
    specs |= {"d": _spec("d", dataset="analyst4"), "e": _spec("e", dataset="analyst4")}  # another
    specs["s"] = _spec("s", "risk", "model51", params={"kind": "beta", "window": 30, "form": "share"})  # alone
    specs["u"] = _spec("u")  # same family as a-c, but one probe unscored
    man = _two([(f, 0) for f in ("a", "b", "c", "d", "e", "s", "u")])
    corr = {"a1": 0.98, "a2": 0.85, "b1": 0.99, "b2": 0.85, "c1": 0.99, "c2": 0.73,  # median of worst = 0.85
            "d1": 0.99, "d2": 0.99, "e1": 0.50, "e2": 0.99,  # median (0.99 + 0.50) / 2 < 0.80
            "s1": 0.99, "s2": 0.79,  # a single field: its worst probe decides
            "u1": math.nan, "u2": 0.99}  # a nan probe: out of the median, takes its family's status
    got = score_families(specs, _fits(man, corr), man)
    assert {f: got[f] for f in ("a", "b", "c", "u")} == dict.fromkeys(("a", "b", "c", "u"), "approximated")
    assert got["d"] == got["e"] == "fail" and got["s"] == "fail"
    corr["u2"] = 0.10  # still out of the median either way (a nan probe is not complete evidence)
    assert score_families(specs, _fits(man, corr), man)["a"] == "approximated"
    # a family whose every field has a nan probe: each field decides alone (fail below 0.80, else undecided)
    specs |= {"v": _spec("v", dataset="model51"), "w": _spec("w", dataset="model51")}
    man = _two([("v", 0), ("w", 0)])
    got = score_families(specs, _fits(man, {"v1": math.nan, "v2": 0.5, "w1": math.nan, "w2": 0.99}), man)
    assert got == {"v": "fail"}


def test_a_failing_family_drops_a_stale_passing_status():
    specs = {"a": _spec("a", status=("approximated",)), "a2": _spec("a2", status=("approximated", "history_only"))}
    got = apply_statuses(specs, {"a": "fail"})
    assert got["a"].status == ("unvalidated",) and got["a2"].status == ("unvalidated", "history_only")


def test_combine_manifests_rejects_an_unknown_superseded_id():
    from alphalab.fields.validate import combine_manifests

    six = pl.DataFrame({"id": ["F001"], "field": ["a"]})
    seven = pl.DataFrame({"id": ["G001"], "field": ["c"], "supersedes": ["F57"]})
    with pytest.raises(ValueError, match="F57"):
        combine_manifests([six, seven])


def test_cli_fields_probes_never_overwrites_a_batch(tmp_path, monkeypatch, capsys):
    from alphalab import cli
    from alphalab.fields import field_map, validate

    monkeypatch.setenv("ALPHALAB_CALIB_DIR", str(tmp_path / "cal"))
    (tmp_path / "cal").mkdir()
    monkeypatch.setattr(field_map, "load_field_map", lambda *a, **k: {})
    made = pl.DataFrame({"id": ["G001"], "round": [1], "group": ["g"], "expression": ["rank(x)"], "field": ["x"]})
    monkeypatch.setattr(validate, "probe_manifest", lambda *a, **k: made)
    monkeypatch.setattr(validate, "probe_sheet", lambda *a, **k: "sheet")
    six = tmp_path / "cal" / "batch6.csv"
    six.write_text("id,field\nF001,a\n", encoding="utf-8")
    assert cli._run_subcommand(["fields", "probes"]) == 1  # batch6 exists: refused
    assert six.read_text(encoding="utf-8") == "id,field\nF001,a\n" and "exists" in capsys.readouterr().out
    assert cli._run_subcommand(["fields", "probes", "--fields", "x", "--batch", "batch8"]) == 1  # F prefix clash
    assert "--prefix" in capsys.readouterr().out and not (tmp_path / "cal" / "batch8.csv").exists()
    assert cli._run_subcommand(["fields", "probes", "--fields", "x", "--batch", "batch8", "--prefix", "H"]) == 0
    assert (tmp_path / "cal" / "batch8.csv").exists()
    assert cli._run_subcommand(["fields", "probes", "--force"]) == 0  # an explicit rewrite
    assert six.read_text(encoding="utf-8").startswith("id,round")
