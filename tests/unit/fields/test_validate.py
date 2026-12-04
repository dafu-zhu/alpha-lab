from __future__ import annotations

import math

import polars as pl
import yaml

from alphalab.fields.field_map import FieldSpec, dump_field_map, load_field_map
from alphalab.fields.validate import apply_statuses, probe_manifest, score_probes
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
    assert out == {"a": "replicated", "b": "approximated", "c": "approximated", "d": "fail", "e": "fail"}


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
