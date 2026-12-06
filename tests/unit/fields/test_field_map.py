from __future__ import annotations

import pytest
import yaml

from alphalab.fields.field_map import FieldSpec, dump_field_map, load_field_map
from alphalab.fields.validate import family_key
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
    ("systematic_risk_last_90_days", "model51", "MATRIX"),
    ("cashflow_op", "fundamental6", "MATRIX"),
    ("cashflow", "fundamental6", "MATRIX"),
    ("fnd6_newqv1300_atq", "fundamental6", "MATRIX"),
    ("fnd6_cptnewqv1300_ibq", "fundamental6", "MATRIX"),
    ("fnd6_newa2v1300_acdo", "fundamental6", "MATRIX"),
    ("fnd6_newa1v1300_zzz", "fundamental6", "MATRIX"),
    ("fnd6_cptmfmq_atq", "fundamental6", "MATRIX"),
    ("fn_liab_fair_val_l1_a", "fundamental2", "MATRIX"),
    ("fn_comp_opt_q", "fundamental2", "MATRIX"),
    ("fn_unmapped_a", "fundamental2", "MATRIX"),
    ("fn_comprehensive_income_net_of_tax_q", "fundamental2", "MATRIX"),
    ("pv13_h_min2_3000_sector", "pv13", "GROUP"),
    ("pv13_r2_min20_1000_sector", "pv13", "GROUP"),
    ("pv13_h_f1_sector", "pv13", "GROUP"),
    ("rel_ret_comp", "pv13", "MATRIX"),
    ("implied_volatility_call_120", "option8", "MATRIX"),
    ("parkinson_volatility_30", "option8", "MATRIX"),
    ("implied_volatility_mean_skew_30", "option8", "MATRIX"),
    ("pcr_oi_all", "option9", "MATRIX"),
    ("call_breakeven_10", "option9", "MATRIX"),
    ("rp_ess_earnings", "news18", "MATRIX"),
    ("fnd6_mfmq_ibq", "fundamental6", "MATRIX"),
    ("fnd6_mfma1_ib", "fundamental6", "MATRIX"),
    ("fnd6_mfma2_zzz", "fundamental6", "MATRIX"),
    ("fnd6_currencyqv1300_curcd", "fundamental6", "MATRIX"),
    ("cash", "fundamental6", "MATRIX"),
    ("cash_st", "fundamental6", "MATRIX"),
    ("ppent", "fundamental6", "MATRIX"),
    ("current_ratio", "fundamental6", "MATRIX"),
    ("inventory_turnover", "fundamental6", "MATRIX"),
    ("sales_growth", "fundamental6", "MATRIX"),
    ("anl4_ebit_value", "analyst4", "MATRIX"),
    ("anl4_cfo_value", "analyst4", "MATRIX"),
    ("anl4_fs_actuals_advanced_af_nd_ebit_value", "analyst4", "MATRIX"),
    ("ebit_reported_value", "analyst4", "MATRIX"),
    ("anl4_af_div_value", "analyst4", "MATRIX"),
]


@pytest.fixture
def seeded(tmp_path):
    csv = tmp_path / "cat.csv"
    lines = ["id,description,dataset.id,type,alphaCount"]
    lines += [f"{i},{DESC},{d},{t},7" for i, d, t in ROWS]
    csv.write_text("\n".join(lines), encoding="utf-8")
    items = {"q": {"ibq", "atq", "oiadpq", "oancfy"}, "a": {"acdo", "ib", "oiadp", "lqpl1"}}
    fnd2 = {"fn_liab_fair_val_l1_a": {"table": "a", "item": "lqpl1", "match": "name"},
            "fn_comp_opt_q": {"table": "q", "item": "zzzq", "match": "value"},
            "fn_comprehensive_income_net_of_tax_q": {"table": "q", "item": "ibq", "match": "value"}}
    return seed_field_map(csv, IBES_MEASURES, items, fnd2, {"fn_comprehensive_income_net_of_tax_q": "q"})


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
    # batch 6: BRAIN's systematic / unsystematic risk rank as variances, not the described R^2 shares
    assert seeded["systematic_risk_last_90_days"].params == {"kind": "systematic", "window": 90, "form": "variance"}
    assert seeded["unsystematic_risk_last_360_days"].params["form"] == "variance"


def test_seed_cash_flow_fields_are_annual(seeded):
    """batch 6: cashflow_op is annual oancf and cashflow is chech (change in cash), both annual."""
    assert seeded["cashflow_op"].params == {"table": "a", "expr": "oancf"}
    assert seeded["cashflow"].params == {"table": "a", "expr": "chech"}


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
    assert {s.dataset for s in seeded.values()} == {"fundamental6", "analyst4", "model51", "fundamental2", "option8",
                                                     "option9", "news18", "pv13"}


def _seed_rows(tmp_path, rows):
    """rows: (id, dataset, type, description); a synthetic catalog (descriptions with commas are quoted)."""
    import csv as _csv

    p = tmp_path / "cat2.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh)
        w.writerow(["id", "description", "dataset.id", "type", "alphaCount"])
        w.writerows([(i, desc, d, t, 1) for i, d, t, desc in rows])
    return seed_field_map(p, IBES_MEASURES, {"q": set(), "a": set()})


def test_seed_quarterly_marker_is_a_substring_and_guidance_values_are_guidance(tmp_path):
    s = _seed_rows(tmp_path, [
        ("anl4_qfv4_eps_mean", "analyst4", "MATRIX", "x"),
        ("anl4_fs_actual_1qf_v4_nd_ptp_value", "analyst4", "MATRIX", "x"),
        ("anl4_qfd1_netprofit_high", "analyst4", "MATRIX", "x"),
        ("anl4_fs_guidances_x_eps_value", "analyst4", "MATRIX", "x"),
        ("anl4_fs_guidances_basic_qf_nd_sales_value", "analyst4", "MATRIX", "x"),
        ("anl4_afv4_eps_mean", "analyst4", "MATRIX", "x"),
    ])
    # qf inside a token (qfv4, 1qf, qfd1) is quarterly: fpi 6 / QTR, not the FY1 / ANN of an unmarked id
    assert s["anl4_qfv4_eps_mean"].params == {"measure": "EPS", "fpi": 6, "stat": "mean"}
    assert (s["anl4_fs_actual_1qf_v4_nd_ptp_value"].family,
            s["anl4_fs_actual_1qf_v4_nd_ptp_value"].params) == ("ibes_actual", {"measure": "PRE", "pdicity": "QTR"})
    assert s["anl4_qfd1_netprofit_high"].params == {"measure": "NET", "fpi": 6, "stat": "high"}
    # a guidance id with the value stat is the guidance midpoint, not an actual
    g = s["anl4_fs_guidances_x_eps_value"]
    assert (g.family, g.params) == ("ibes_guidance", {"measure": "EPS", "pdicity": "ANN", "stat": "mid"})
    gq = s["anl4_fs_guidances_basic_qf_nd_sales_value"]
    assert (gq.family, gq.params) == ("ibes_guidance", {"measure": "SAL", "pdicity": "QTR", "stat": "mid"})
    assert s["anl4_afv4_eps_mean"].params == {"measure": "EPS", "fpi": 1, "stat": "mean"}  # annual marker: FY1


def test_seed_fy2_from_description(tmp_path):
    s = _seed_rows(tmp_path, [
        ("anl4_eps_median", "analyst4", "MATRIX", "Median estimate, FY2, of a synthetic measure"),
        ("anl4_capex_low", "analyst4", "MATRIX", "Lowest estimate for the next fiscal year"),
        ("est_sales", "analyst4", "MATRIX", "Sales consensus (fy2)"),
    ])
    assert s["anl4_eps_median"].params == {"measure": "EPS", "fpi": 2, "stat": "median"}
    assert s["anl4_capex_low"].params == {"measure": "CPX", "fpi": 1, "stat": "low"}
    assert s["est_sales"].params == {"measure": "SAL", "fpi": 2, "stat": "mean"}


def test_seed_maps_compustat_views_to_their_table(seeded):
    """fnd6_<view>v<n>_<item>: the item of the view's table (newq / cptnewq quarterly, newa1 / newa2 annual)."""
    assert seeded["fnd6_newqv1300_atq"].params == {"table": "q", "item": "atq"}
    assert seeded["fnd6_cptnewqv1300_ibq"].params == {"table": "q", "item": "ibq"}
    assert seeded["fnd6_newa2v1300_acdo"].params == {"table": "a", "item": "acdo"}
    assert seeded["fnd6_newa2v1300_acdo"].family == "compustat_item"
    assert seeded["fnd6_newa1v1300_zzz"].family == "brain_only"  # item not in the annual table
    assert seeded["fnd6_currencyqv1300_curcd"].family == "brain_only"  # a currency code, not a number


def test_seed_maps_mfm_views_to_their_table(seeded):
    """fnd6_<cptmfmq|mfmq|mfma1|mfma2>_<item> (no version number): quarterly cptmfmq / mfmq, annual mfma1 / mfma2."""
    assert seeded["fnd6_cptmfmq_atq"].params == {"table": "q", "item": "atq"}
    assert seeded["fnd6_mfmq_ibq"].params == {"table": "q", "item": "ibq"}
    assert seeded["fnd6_mfma1_ib"].params == {"table": "a", "item": "ib"}
    assert seeded["fnd6_mfma2_zzz"].family == "brain_only"  # item not in the annual table
    assert family_key(seeded["fnd6_cptmfmq_atq"])[-1] == "fnd6_cptmfmq"  # each view validated on its own


def test_seed_named_balance_sheet_and_ratio_fields(seeded):
    assert seeded["cash"].params == {"table": "q", "expr": "chq"}  # Cash; cash_st is cash and short-term investments
    assert seeded["cash_st"].params == {"table": "q", "expr": "cheq"}
    assert seeded["ppent"].params == {"table": "q", "expr": "ppentq"}
    assert seeded["current_ratio"].params == {"table": "q", "expr": "actq / lctq"}
    assert seeded["inventory_turnover"].params == {"table": "q", "expr": "saleq / invtq"}  # batch 8
    assert seeded["sales_growth"].family == "brain_only"  # needs a prior period: no recipe yet


def test_seed_keeps_statuses_of_unchanged_recipes():
    from alphalab.fields.seed import keep_statuses

    old = {"a": FieldSpec("a", "fundamental6", "MATRIX", "compustat_expr", {"table": "q", "expr": "atq"},
                          ("replicated",)),
           "c": FieldSpec("c", "fundamental6", "MATRIX", "compustat_expr", {"table": "q", "expr": "cheq"},
                          ("replicated",)),
           "x": FieldSpec("x", "analyst4", "MATRIX", "ibes_stat", {"measure": "EPS", "fpi": 1, "stat": "high"},
                          ("brain_only", "history_only"))}
    new = {"a": FieldSpec("a", "fundamental6", "MATRIX", "compustat_expr", {"table": "q", "expr": "atq"},
                          ("unvalidated",)),
           "c": FieldSpec("c", "fundamental6", "MATRIX", "compustat_expr", {"table": "q", "expr": "chq"},
                          ("unvalidated",)),
           "x": FieldSpec("x", "analyst4", "MATRIX", "ibes_stat", {"measure": "EPS", "fpi": 1, "stat": "high"},
                          ("unvalidated", "history_only")),
           "n": FieldSpec("n", "fundamental6", "MATRIX", "compustat_item", {"table": "q", "item": "invtq"},
                          ("unvalidated",))}
    got = keep_statuses(new, old)
    assert got["a"].status == ("replicated",) and got["x"].status == ("brain_only", "history_only")
    assert got["c"].status == ("unvalidated",)  # the recipe changed: its old status no longer holds
    assert got["n"].status == ("unvalidated",)


def test_seed_analyst4_actuals_come_from_compustat(seeded):
    """BRAIN's "announced financial value" fields track the latest reported quarter (batch 6: Compustat quarterly
    EBIT, not the IBES annual actual): Compustat recipes, quarterly unless the id is annual (af)."""
    e = seeded["anl4_ebit_value"]
    assert (e.family, e.params, e.status) == ("compustat_expr", {"table": "q", "expr": "oiadpq"}, ("unvalidated",))
    assert seeded["anl4_cfo_value"].params == {"table": "q", "expr": "oancfy"}  # differenced within the year
    assert seeded["anl4_fs_actuals_advanced_af_nd_ebit_value"].params == {"table": "a", "expr": "oiadp"}
    assert seeded["ebit_reported_value"].params == {"table": "q", "expr": "oiadpq"}
    # no Compustat item for the measure here: back to the IBES actual (or brain_only), history_only kept
    assert seeded["anl4_af_div_value"].status[-1] == "history_only"
    assert seeded["anl4_eps_quarterly_value"].family == "ibes_actual"  # epspxq not among this fixture's items


def test_seed_maps_fundamental2_fields_to_their_compustat_item(seeded):
    """fundamental2 (as-reported footnotes): ids in the crosswalk whose item is in the Snapshot table."""
    s = seeded["fn_liab_fair_val_l1_a"]
    assert (s.dataset, s.family, s.params) == ("fundamental2", "compustat_item", {"table": "a", "item": "lqpl1"})
    assert family_key(s)[:2] == ("fundamental2", "compustat_item")  # validated apart from fundamental6
    assert seeded["fn_comp_opt_q"].family == "brain_only"  # item not in the quarterly Snapshot table
    assert seeded["fn_unmapped_a"].family == "brain_only"


def test_seed_maps_xbrl_fundamental2_fields_ahead_of_compustat(seeded):
    s = seeded["fn_comprehensive_income_net_of_tax_q"]  # in both configs: the XBRL route wins
    assert (s.family, s.params) == ("xbrl_fact", {"freq": "q"})
    assert family_key(s) == ("fundamental2", "xbrl_fact", "q")


def test_seed_maps_pv13_sector_groups_and_nothing_else_of_pv13(seeded):
    from alphalab.fields.validate import _probes

    h, r2 = seeded["pv13_h_min2_3000_sector"], seeded["pv13_r2_min20_1000_sector"]
    assert (h.kind, h.family, h.params) == ("GROUP", "pv13_group",
                                            {"base": "gics_naics", "min": 2, "universe": "TOP3000"})
    assert family_key(r2) == ("pv13", "pv13_group", "gics") and r2.status == ("unvalidated",)
    assert _probes(h) == ["group_mean(ts_sum(returns, 63), 1, pv13_h_min2_3000_sector)"]
    assert seeded["pv13_h_f1_sector"].family == seeded["rel_ret_comp"].family == "brain_only"


def test_fnd2_xbrl_config_loads():
    from alphalab.fields.seed import load_fnd2_xbrl

    m = load_fnd2_xbrl()
    assert m and set(m.values()) <= {"a", "q"}


def test_fnd2_crosswalk_config_loads():
    from alphalab.fields.seed import load_fnd2_map

    m = load_fnd2_map()
    assert m and all(v["table"] in ("a", "q") and v["item"] for v in m.values())


def test_seed_maps_built_option_and_news_fields(seeded):
    iv = seeded["implied_volatility_call_120"]
    assert (iv.family, iv.params) == ("option_iv", {"side": "call", "tenor": 120})
    assert family_key(iv) == ("option8", "option_iv")  # call, put, mean: one family
    assert seeded["parkinson_volatility_30"].params == {"kind": "parkinson", "window": 30}
    skew = seeded["implied_volatility_mean_skew_30"]  # per-contract quotes end with the WRDS archive
    assert (skew.family, skew.params, skew.status) == ("option_skew", {"tenor": 30}, ("unvalidated", "history_only"))
    assert seeded["pcr_oi_all"].params == {"measure": "oi", "tenor": "all"}
    assert seeded["call_breakeven_10"].params == {"side": "call", "tenor": 10}  # option9 per-tenor (opprcd)
    rp = seeded["rp_ess_earnings"]
    assert (rp.family, rp.params, rp.status) == ("ravenpack", {"score": "ess", "group": "earnings"},
                                                ("unvalidated", "history_only"))
