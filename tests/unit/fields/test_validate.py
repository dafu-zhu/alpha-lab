from __future__ import annotations

import math

import polars as pl
import yaml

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


def test_cli_fields_score_without_a_manifest_exits_1(tmp_path, monkeypatch, capsys):
    from alphalab import cli
    from alphalab.sim import calibrate

    monkeypatch.setattr(calibrate, "CALIB_DIR", tmp_path)
    assert cli._run_subcommand(["fields", "score"]) == 1
    assert "batch6.csv not found" in capsys.readouterr().out
