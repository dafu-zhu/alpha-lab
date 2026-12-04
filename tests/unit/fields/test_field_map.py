from __future__ import annotations

import pytest
import yaml

from alphalab.fields.field_map import FieldSpec, dump_field_map, load_field_map
from alphalab.fields.seed import IBES_MEASURES, seed_field_map

DESC = "SECRETDESCRIPTION text about the field"
ROWS = [
    ("fnd6_acdo", "fundamental6", "MATRIX"),
    ("fnd6_zzz", "fundamental6", "MATRIX"),
    ("assets", "fundamental6", "MATRIX"),
    ("mystery", "fundamental6", "MATRIX"),
    ("fnd6_newqevent_ibq", "fundamental6", "VECTOR"),
    ("fnd6_other", "fundamental6", "VECTOR"),
    ("est_eps", "analyst4", "MATRIX"),
    ("est_unknownm", "analyst4", "MATRIX"),
    ("anl4_capex_high", "analyst4", "MATRIX"),
    ("anl4_totassets_flag", "analyst4", "MATRIX"),
    ("anl4_eps_quarterly_value", "analyst4", "MATRIX"),
    ("anl4_netprofit_minguidance", "analyst4", "MATRIX"),
    ("anl4_vec_thing", "analyst4", "VECTOR"),
    ("country", "pv1", "GROUP"),
    ("close", "pv1", "MATRIX"),
    ("beta_last_30_days_spy", "model51", "MATRIX"),
    ("unsystematic_risk_last_360_days", "model51", "MATRIX"),
]


@pytest.fixture
def seeded(tmp_path):
    csv = tmp_path / "cat.csv"
    lines = ["id,description,dataset.id,type,alphaCount"]
    lines += [f"{i},{DESC},{d},{t},7" for i, d, t in ROWS]
    csv.write_text("\n".join(lines), encoding="utf-8")
    items = {"q": {"ibq", "atq"}, "a": {"acdo", "ib"}}
    return seed_field_map(csv, IBES_MEASURES, items)


def _spec(**kw):
    base = dict(id="x", dataset="d", kind="MATRIX", family="compustat_item",
                params={"table": "q", "item": "atq"}, status=("unvalidated",))
    base.update(kw)
    return FieldSpec(**base)


def test_load_rejects_unknown_family_and_bad_status(tmp_path):
    p = tmp_path / "m.yaml"
    dump_field_map({"x": _spec()}, p)
    assert "x" in load_field_map(p)
    for bad in (_spec(family="nope"), _spec(status=("weird",)), _spec(params={"table": "q"})):
        p.write_text(yaml.safe_dump({"x": {"dataset": bad.dataset, "kind": bad.kind, "family": bad.family,
                                           "params": bad.params, "status": list(bad.status)}}))
        with pytest.raises(ValueError, match="x"):
            load_field_map(p)


def test_roundtrip_is_stable(tmp_path, seeded):
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    dump_field_map(seeded, a)
    dump_field_map(load_field_map(a), b)
    assert a.read_bytes() == b.read_bytes()
    assert load_field_map(a) == seeded


def test_seed_assigns_compustat_item_by_table_columns(seeded):
    s = seeded["fnd6_acdo"]
    assert (s.family, s.params) == ("compustat_item", {"table": "a", "item": "acdo"})
    assert seeded["fnd6_zzz"].family == "brain_only"
    assert seeded["assets"].params == {"table": "q", "expr": "atq"}
    assert seeded["mystery"].family == "brain_only"
    e = seeded["fnd6_newqevent_ibq"]
    assert (e.family, e.params) == ("compustat_events", {"table": "q", "item": "ibq"})
    assert seeded["fnd6_other"].family == "brain_only"


def test_seed_maps_ibes_tokens_and_horizons(seeded):
    assert seeded["est_eps"].params == {"measure": "EPS", "fpi": 1, "stat": "mean"}
    assert seeded["est_eps"].status == ("unvalidated", "history_only")
    assert seeded["anl4_capex_high"].params == {"measure": "CPX", "fpi": 1, "stat": "high"}
    assert seeded["anl4_totassets_flag"].family == "brain_only"
    assert seeded["anl4_totassets_flag"].status == ("brain_only", "history_only")
    assert seeded["est_unknownm"].family == "brain_only"
    v = seeded["anl4_eps_quarterly_value"]
    assert (v.family, v.params) == ("ibes_actual", {"measure": "EPS", "pdicity": "QTR"})
    g = seeded["anl4_netprofit_minguidance"]
    assert g.params == {"measure": "NET", "pdicity": "ANN", "stat": "min"}


def test_seed_risk(seeded):
    assert seeded["beta_last_30_days_spy"].params == {"kind": "beta", "window": 30, "form": "share"}
    assert seeded["unsystematic_risk_last_360_days"].params["kind"] == "unsystematic"


def test_seed_writes_no_descriptions(tmp_path, seeded):
    p = tmp_path / "m.yaml"
    dump_field_map(seeded, p)
    text = p.read_text()
    assert "SECRET" not in text and "alphaCount" not in text
    assert yaml.safe_load(text)


def test_analyst4_vector_brain_only_keeps_history_only(seeded):
    assert seeded["anl4_vec_thing"].family == "brain_only"
    assert seeded["anl4_vec_thing"].status == ("brain_only", "history_only")


def test_plan_statuses(tmp_path):
    p = tmp_path / "m.yaml"
    ok = {"x": _spec(status=("replicated", "history_only")), "y": _spec(id="y", status=("approximated",))}
    dump_field_map(ok, p)
    assert load_field_map(p) == ok
    p.write_text(yaml.safe_dump({"x": {"dataset": "d", "kind": "MATRIX", "family": "compustat_item",
                                       "params": {"table": "q", "item": "atq"}, "status": ["validated"]}}))
    with pytest.raises(ValueError, match="x"):
        load_field_map(p)


def test_seed_skips_non_m3_datasets(seeded):
    assert "country" not in seeded and "close" not in seeded
    assert {s.dataset for s in seeded.values()} == {"fundamental6", "analyst4", "model51"}
