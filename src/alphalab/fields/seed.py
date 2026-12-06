"""Seed the field map from the (local, git-ignored) BRAIN catalog. Only ids, dataset and type drive the recipe;
descriptions are read to detect the FY2 horizon and are never written."""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import replace
from pathlib import Path

from alphalab.fields.field_map import FIELD_MAP_PATH, FieldSpec, dump_field_map, load_field_map
from alphalab.sim.settings import CONFIG_DIR

IBES_MEASURES = {"EPS", "BPS", "CPS", "CPX", "CSH", "DPS", "EBI", "EBS", "EBT", "ENT", "FFO", "GPS", "GRM",
                 "NAV", "NDT", "NET", "OPR", "PRE", "ROA", "ROE", "SAL"}

M3_DATASETS = ("fundamental6", "analyst4", "model51", "fundamental2", "option8", "option9", "news18", "pv13")
FND2_MAP_PATH = CONFIG_DIR / "fnd2_compustat.yaml"


def load_fnd2_xbrl() -> dict[str, str]:
    """fundamental2 id -> freq (a | q) of the fields ``build/features_fnd2`` builds from SEC companyfacts."""
    from alphalab.build.features_fnd2 import load_config

    return {fid: r.freq for fid, r in load_config().items()}


def load_fnd2_map(path: Path = FND2_MAP_PATH) -> dict[str, dict]:
    """fundamental2 id -> {table, item, match}: the as-reported footnote fields that equal a Compustat item."""
    import yaml

    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

TOKEN_MAP = {"eps": "EPS", "epsr": "GPS", "ptp": "PRE", "netprofit": "NET", "ebit": "EBI", "ebitda": "EBT",
             "bvps": "BPS", "netdebt": "NDT", "capex": "CPX", "cfps": "CPS", "dps": "DPS", "sales": "SAL",
             "revenue": "SAL", "ent": "ENT", "ffo": "FFO", "grm": "GRM", "gric": "GRM", "nav": "NAV",
             "opr": "OPR", "roa": "ROA", "roe": "ROE"}

# named fundamental6 fields: id -> (table, expr)
NAMED_EXPR = {
    "assets": ("q", "atq"), "liabilities": ("q", "ltq"), "equity": ("q", "ceqq"), "sales": ("q", "saleq"),
    "revenue": ("q", "revtq"), "operating_income": ("q", "oiadpq"), "ebitda": ("q", "oibdpq"),
    "ebit": ("q", "oiadpq"), "income": ("q", "niq"), "eps": ("q", "epspxq"),
    "cash": ("q", "chq"), "cash_st": ("q", "cheq"),  # Cash vs Cash and Short-Term Investments
    "debt": ("q", "dlttq + dlcq"), "debt_lt": ("q", "dlttq"), "debt_st": ("q", "dlcq"),
    "assets_curr": ("q", "actq"), "liabilities_curr": ("q", "lctq"), "goodwill": ("q", "gdwlq"),
    "cogs": ("q", "cogsq"), "operating_expense": ("q", "xoprq"),
    # cash-flow fields are annual (batch 6: cashflow_op = annual oancf, not de-YTD'd oancfy; cashflow = chech,
    # the change in cash, not ib + dp); capex shares cashflow_op's recipe path
    "cashflow_op": ("a", "oancf"), "capex": ("a", "capx"), "cashflow": ("a", "chech"),
    "cashflow_fin": ("a", "fincf"), "cashflow_invst": ("a", "ivncf"), "cashflow_dividends": ("a", "dv"),
    # balance sheet / income statement: quarterly, like the replicated named fields
    "ppent": ("q", "ppentq"), "inventory": ("q", "invtq"), "receivable": ("q", "rectq"),
    "sga_expense": ("q", "xsgaq"), "retained_earnings": ("q", "req"), "pretax_income": ("q", "piq"),
    "income_tax": ("q", "txtq"), "income_beforeextra": ("q", "ibq"), "working_capital": ("q", "wcapq"),
    "invested_capital": ("q", "icaptq"), "depre_amort": ("q", "dpq"), "rd_expense": ("q", "xrdq"),
    "interest_expense": ("q", "xintq"), "employee": ("a", "emp"), "bookvalue_ps": ("a", "bkvlps"),
    # ratios on one quarter (first reading; probes decide)
    "return_equity": ("q", "niq / ceqq"), "return_assets": ("q", "niq / atq"), "current_ratio": ("q", "actq / lctq"),
    "inventory_turnover": ("q", "saleq / invtq"),  # batch 8: sales over inventory, not cogs over inventory
    "sales_ps": ("q", "saleq / cshoq"),
    "enterprise_value": ("q", "cap_mm + dlttq + dlcq - cheq"),
}

# analyst4 "announced financial value" (actual) fields: measure token -> (quarterly expr, annual expr). BRAIN's actuals
# track the latest REPORTED quarter (batch 6: anl4_ebit_value follows Compustat quarterly EBIT, not the IBES annual
# actual), so they come from Compustat: quarterly unless the id is annual (``_af_``); YTD cash-flow items (``...y``)
# are differenced within the fiscal year by the fundamental6 builder.
_ACTUAL = {
    "ebit": ("oiadpq", "oiadp"), "ebitda": ("oibdpq", "oibdp"),
    "cfo": ("oancfy", "oancf"), "operating_cashflow": ("oancfy", "oancf"),
    "capex": ("capxy", "capx"), "capital_expenditure": ("capxy", "capx"),
    "ptp": ("piq", "pi"), "ptpr": ("piq", "pi"), "pretax_income": ("piq", "pi"),
    "fcf": ("oancfy - capxy", "oancf - capx"), "free_cash_flow": ("oancfy - capxy", "oancf - capx"),
    "netprofit": ("niq", "ni"), "net_profit": ("niq", "ni"), "netprofita": ("ibq", "ib"),
    "gric": ("saleq - cogsq", "gp"), "grossincome": ("saleq - cogsq", "gp"), "gross_income": ("saleq - cogsq", "gp"),
    "eps": ("epspxq", "epspx"), "epsr": ("epspxq", "epspx"), "earnings_per_share": ("epspxq", "epspx"),
    "cfi": ("ivncfy", "ivncf"), "investing_cashflow": ("ivncfy", "ivncf"),
    "cff": ("fincfy", "fincf"), "financing_cashflow": ("fincfy", "fincf"),
    "totassets": ("atq", "at"), "total_assets": ("atq", "at"),
    "bvps": ("ceqq / cshoq", "ceq / csho"), "book_value_per_share": ("ceqq / cshoq", "ceq / csho"),
    "cfps": ("oancfy / cshoq", "oancf / csho"),
    "fcfps": ("(oancfy - capxy) / cshoq", "(oancf - capx) / csho"),
    "free_cash_flow_per_share": ("(oancfy - capxy) / cshoq", "(oancf - capx) / csho"),
    "netdebt": ("dlttq + dlcq - cheq", "dltt + dlc - che"), "net_debt": ("dlttq + dlcq - cheq", "dltt + dlc - che"),
    "sga": ("xsgaq", "xsga"), "selling_general_admin_expense": ("xsgaq", "xsga"),
    "rd_exp": ("xrdq", "xrd"), "research_development_expense": ("xrdq", "xrd"),
    "sh_equity": ("seqq", "seq"), "equity": ("seqq", "seq"), "shareholders_equity": ("seqq", "seq"),
    "totgw": ("gdwlq", "gdwl"), "total_goodwill": ("gdwlq", "gdwl"), "sales": ("saleq", "sale"),
}
_ACTUAL_PREFIXES = ("anl4_fs_actuals_advanced_af_nd_", "anl4_fs_actuals_advanced_qf_nd_", "anl4_fs_actuals_basic_af_nd_",
                    "anl4_fs_actuals_basic_qf_nd_", "anl4_fs_actual_1qf_v4_nd_", "anl4_af_", "anl4_")

_STATS = {"mean", "median", "high", "low", "std", "number", "up", "down"}
_GUIDE = {"guidance": "mid", "minguidance": "min", "maxguidance": "max"}
_RISK = re.compile(r"^(beta|correlation|systematic_risk|unsystematic_risk)_last_(30|60|90|360)_days(_spy)?$")
_RISK_KIND = {"beta": "beta", "correlation": "correlation", "systematic_risk": "systematic",
              "unsystematic_risk": "unsystematic"}
_FY2 = re.compile(r"\bFY2\b", re.I)
# Compustat views: fnd6_<view>v<n>_<item> (newqv1300, cptnewqv1300 quarterly; newa1v1300, newa2v1300 annual)
_VIEW = re.compile(r"^fnd6_(?:(newq|cptnewq|newa1|newa2)v\d+|(cptmfmq|mfmq|mfma1|mfma2))_([a-z0-9]+)$")
_VIEW_TABLE = {"newq": "q", "cptnewq": "q", "newa1": "a", "newa2": "a",
               "cptmfmq": "q", "mfmq": "q", "mfma1": "a", "mfma2": "a"}


def _measure(tokens: list[str], ibes_measures: set[str]) -> str | None:
    """IBES measure of the longest token-map key found as a contiguous `_`-joined run of ``tokens``."""
    for n in range(len(tokens), 0, -1):
        for i in range(len(tokens) - n + 1):
            m = TOKEN_MAP.get("_".join(tokens[i:i + n]))
            if m is not None and m in ibes_measures:
                return m
    return None


def _compustat_actual(fid: str, snap: dict[str, set[str]]) -> tuple[str, dict] | None:
    """Compustat recipe of an analyst4 actual-value id (``..._value``, not guidance), or None: the measure token after
    the vendor prefix (``_reported`` / ``_actual`` suffixes dropped), every item present in the table."""
    if not fid.endswith("_value") or "guidance" in fid:
        return None
    core = fid[: -len("_value")]
    for pre in _ACTUAL_PREFIXES:
        if core.startswith(pre):
            core = core[len(pre):]
            break
    for suf in ("_reported", "_actual"):
        if core.endswith(suf):
            core = core[: -len(suf)]
    exprs = _ACTUAL.get(core)
    if exprs is None:
        return None
    table = "a" if "_af_" in fid else "q"
    expr = exprs[0] if table == "q" else exprs[1]
    if not set(re.findall(r"[a-z_][a-z0-9_]*", expr)) <= snap.get(table, set()):
        return None
    return "compustat_expr", {"table": table, "expr": expr}


def _analyst(fid: str, desc: str, ibes_measures: set[str]) -> tuple[str, dict]:
    """Recipe of an analyst4 MATRIX id. Horizon: an id containing ``quarterly`` or ``qf`` anywhere (``qfv4``, ``1qf``,
    ``qfd1``, ``_qf_``) is quarterly (fpi 6, pdicity QTR); else a description naming FY2 gives fpi 2; else FY1 / ANN.
    A ``value`` id containing ``guidance`` is a guidance value (``ibes_guidance``, stat ``mid``), not an actual."""
    quarterly = "quarterly" in fid or "qf" in fid
    fpi = 6 if quarterly else (2 if _FY2.search(desc) else 1)
    pdicity = "QTR" if quarterly else "ANN"
    if fid.startswith("est_"):
        m = _measure([fid[4:]], ibes_measures)
        return ("brain_only", {}) if m is None else ("ibes_stat", {"measure": m, "fpi": fpi, "stat": "mean"})
    if not fid.startswith("anl4_"):
        return "brain_only", {}
    parts = fid[5:].split("_")
    if len(parts) < 2:
        return "brain_only", {}
    last, rest = parts[-1], parts[:-1]
    m = _measure(rest, ibes_measures)
    if m is None:
        return "brain_only", {}
    if last in _STATS:
        return "ibes_stat", {"measure": m, "fpi": fpi, "stat": last}
    if last == "value":
        if "guidance" in fid:
            return "ibes_guidance", {"measure": m, "pdicity": pdicity, "stat": "mid"}
        return "ibes_actual", {"measure": m, "pdicity": pdicity}
    if last in _GUIDE:
        return "ibes_guidance", {"measure": m, "pdicity": pdicity, "stat": _GUIDE[last]}
    if last in ("flag", "ft"):
        return "ibes_flag", {"measure": m, "fpi": fpi}
    return "brain_only", {}


def _fundamental(fid: str, kind: str, snap: dict[str, set[str]]) -> tuple[str, dict]:
    if kind == "VECTOR":
        if "event" in fid and "_" in fid:
            item = fid.rsplit("_", 1)[1]
            for t in ("q", "a"):
                if item in snap.get(t, set()):
                    return "compustat_events", {"table": t, "item": item}
        return "brain_only", {}
    if mv := _VIEW.match(fid):
        t, item = _VIEW_TABLE[mv.group(1) or mv.group(2)], mv.group(3)
        return ("compustat_item", {"table": t, "item": item}) if item in snap.get(t, set()) else ("brain_only", {})
    if fid.startswith("fnd6_"):
        x = fid[5:]
        for t in ("a", "q"):
            if x in snap.get(t, set()):
                return "compustat_item", {"table": t, "item": x}
        return "brain_only", {}
    if fid in NAMED_EXPR:
        t, e = NAMED_EXPR[fid]
        return "compustat_expr", {"table": t, "expr": e}
    return "brain_only", {}


_IV = re.compile(r"^implied_volatility_(call|put|mean)_(\d+)$")
_HV = re.compile(r"^(historical|parkinson)_volatility_(\d+)$")
_PCR = re.compile(r"^pcr_(oi|vol)_(all|\d+)$")
_RP = re.compile(r"^rp_(css|ess|nip)_([a-z0-9_]+)$")
_BE = re.compile(r"^(call|put|option)_breakeven_(\d+)$")
_FWD = re.compile(r"^forward_price_(\d+)$")
_SKEW = re.compile(r"^implied_volatility_mean_skew_(\d+)$")


def _pv13_recipe(fid: str) -> dict | None:
    from alphalab.build.features_pv13 import recipe

    return recipe(fid)


def _built_recipe(fid: str) -> tuple[str, dict] | None:
    """Recipe of an option8 / option9 / news18 id that its builder produces (None: not built yet)."""
    from alphalab.build.features_news18 import FIELDS as RP_FIELDS
    from alphalab.build.features_news18 import MEAN_FIELDS
    from alphalab.build.features_option8 import FIELDS as OPT_FIELDS
    from alphalab.build.features_option9 import FIELDS as OPT9_FIELDS

    if fid in OPT_FIELDS:
        if m := _IV.match(fid):
            return "option_iv", {"side": m.group(1), "tenor": int(m.group(2))}
        if m := _HV.match(fid):
            return "option_hv", {"kind": m.group(1), "window": int(m.group(2))}
        if m := _PCR.match(fid):
            return "option_pcr", {"measure": m.group(1), "tenor": m.group(2)}
        if m := _SKEW.match(fid):
            return "option_skew", {"tenor": int(m.group(1))}
    if fid in OPT9_FIELDS:
        if m := _PCR.match(fid):
            return "option_pcr", {"measure": m.group(1), "tenor": m.group(2)}
        if m := _BE.match(fid):
            return "option_breakeven", {"side": m.group(1), "tenor": int(m.group(2))}
        if m := _FWD.match(fid):
            return "option_forward", {"tenor": int(m.group(1))}
    if fid in RP_FIELDS:
        if m := _RP.match(fid):
            return "ravenpack", {"score": m.group(1), "group": m.group(2)}
        if fid in MEAN_FIELDS:
            return "ravenpack", {"score": "mean", "group": fid}
    return None


def seed_field_map(catalog_csv: Path, ibes_measures: set[str],
                   snapshot_items: dict[str, set[str]], fnd2_map: dict[str, dict] | None = None,
                   fnd2_xbrl: dict[str, str] | None = None) -> dict[str, FieldSpec]:
    fnd2 = load_fnd2_map() if fnd2_map is None else fnd2_map
    xbrl = load_fnd2_xbrl() if fnd2_xbrl is None else fnd2_xbrl
    out: dict[str, FieldSpec] = {}
    with open(catalog_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fid, ds, kind = row["id"], row["dataset.id"], row["type"]
            if ds not in M3_DATASETS:
                continue
            history: tuple[str, ...] = ("history_only",) if ds == "analyst4" else ()
            if ds == "fundamental6":
                family, params = _fundamental(fid, kind, snapshot_items)
            elif ds == "analyst4" and kind == "MATRIX" and (act := _compustat_actual(fid, snapshot_items)):
                family, params = act
                history = ()  # Compustat-backed, like fundamental6
            elif ds == "analyst4" and kind == "MATRIX":
                family, params = _analyst(fid, row.get("description") or "", ibes_measures)
            elif ds == "fundamental2" and kind == "MATRIX" and fid in xbrl:
                # the XBRL route wins over a Compustat match: BRAIN shows the as-reported value from its filing
                family, params = "xbrl_fact", {"freq": xbrl[fid]}
            elif ds == "fundamental2" and kind == "MATRIX" and (m := fnd2.get(fid)) \
                    and m["item"] in snapshot_items.get(m["table"], set()):
                family, params = "compustat_item", {"table": m["table"], "item": m["item"]}
            elif ds in ("option8", "option9", "news18") and (rec := _built_recipe(fid)):
                family, params = rec
                # RavenPack and the skew's per-contract quotes (2009 to 2025-08-29) end with the WRDS archive
                history = ("history_only",) if ds == "news18" or family == "option_skew" else ()
            elif ds == "pv13" and kind == "GROUP" and (rec := _pv13_recipe(fid)):
                family, params = "pv13_group", rec
            elif ds == "model51" and (mt := _RISK.match(fid)):
                family = "risk"
                kind_ = _RISK_KIND[mt.group(1)]
                # BRAIN's systematic / unsystematic risk rank as beta^2 var(SPY) / residual variance (batch 6),
                # not the R^2 shares their descriptions say
                params = {"kind": kind_, "window": int(mt.group(2)),
                          "form": "variance" if kind_ in ("systematic", "unsystematic") else "share"}
            else:
                family, params = "brain_only", {}
            head = "brain_only" if family == "brain_only" else "unvalidated"
            out[fid] = FieldSpec(fid, ds, kind, family, params, (head, *history))
    return out


def keep_statuses(new: dict[str, FieldSpec], old: dict[str, FieldSpec]) -> dict[str, FieldSpec]:
    """A re-seed keeps each field's earlier status when its recipe (dataset, kind, family, params) is unchanged; a
    new or changed recipe stays as seeded (its old status no longer holds)."""
    out = {}
    for fid, s in new.items():
        o = old.get(fid)
        same = o is not None and (o.dataset, o.kind, o.family, o.params) == (s.dataset, s.kind, s.family, s.params)
        out[fid] = replace(s, status=o.status) if same else s
    return out


def _columns(lake, prefix: str) -> set[str]:
    import pyarrow.parquet as pq

    part = next(Path(lake.mirror(prefix)).rglob("*.parquet"))
    return {n.lower() for n in pq.read_schema(part).names}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    from alphalab.lake.client import LakeClient

    lake = LakeClient.from_env()
    snap = {"q": _columns(lake, "data/wrds_us/comp_snapshot/wrds_csq_pit/"),
            "a": _columns(lake, "data/wrds_us/comp_snapshot/wrds_csa_pit/")}
    specs = seed_field_map(Path(argv[0]), IBES_MEASURES, snap)
    if FIELD_MAP_PATH.exists():  # keep validated statuses of recipes that did not change
        specs = keep_statuses(specs, load_field_map(FIELD_MAP_PATH))
    dump_field_map(specs, FIELD_MAP_PATH)
    print(f"{len(specs)} fields -> {FIELD_MAP_PATH}")


if __name__ == "__main__":
    main()
