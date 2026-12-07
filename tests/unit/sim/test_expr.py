import ast
import textwrap
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.dsl import AlphaParseError, compute, operators
from alphalab.sim.expr import (
    BRAIN_TO_LOCAL,
    brain_operators,
    SIGNATURES,
    TIME_PARAMS,
    called_operators,
    time_argument_problems,
    check_expression,
    non_brain_syntax,
    prepare,
    referenced_fields,
    unsupported_operators,
    variable_names,
)
from tests.unit.sim.calib_expressions import CALIB_EXPRESSIONS

KNOWN = {"open", "high", "low", "close", "volume", "vwap", "_vwap_all", "returns", "adv20", "cap", "sharesout",
         "adjfactor", "_cumfacshr", "dividend", "split", "sector", "industry", "subindustry", "exchange", "market",
         "country", "currency"}
DSL_OPS = set(operators.__all__)


def _dsl_parse(src: str) -> ast.AST:
    """The DSL's own parse procedure (alphalab.dsl.parser._evaluate): eval mode, else exec mode."""
    src = textwrap.dedent(src).strip()
    try:
        return ast.parse(src, mode="eval")
    except SyntaxError:
        return ast.parse(src, mode="exec")


def _panel(n: int = 40, k: int = 4) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(7)
    dates = [date(2021, 1, 4) + timedelta(days=i) for i in range(n)]

    def wide(a, dtype=pl.Float64):
        return pl.DataFrame({"date": dates, **{str(j): pl.Series(a[:, j], dtype=dtype) for j in range(k)}})

    base = rng.uniform(10, 20, (n, k))
    return {
        "open": wide(base), "close": wide(base * rng.uniform(0.98, 1.02, (n, k))),
        "high": wide(base * 1.03), "low": wide(base * 0.97), "vwap": wide(base * 1.001),
        "volume": wide(rng.uniform(1e5, 1e6, (n, k))), "adv20": wide(rng.uniform(1e5, 1e6, (n, k))),
        "returns": wide(rng.normal(0, 0.02, (n, k))), "cap": wide(rng.uniform(1e8, 1e9, (n, k))),
        "sector": wide(np.tile([10, 10, 20, 20], (n, 1)), pl.Int64),
    }


def test_calibration_set_is_the_20_ids():
    assert sorted(CALIB_EXPRESSIONS) == ["A002", "A003", "A005", "A006", "A007", "A008", "A009", "A012", "A013",
                                         "A014", "A018", "A020", "A033", "A041", "A042", "A053", "A054", "A056",
                                         "A058", "A101"]


@pytest.mark.parametrize("aid", sorted(CALIB_EXPRESSIONS))
def test_calibration_expressions_prepare_and_parse(aid):
    src = prepare(CALIB_EXPRESSIONS[aid])
    assert "ts_std_dev" not in src
    _dsl_parse(src)
    assert unsupported_operators(CALIB_EXPRESSIONS[aid], DSL_OPS) == []


@pytest.mark.parametrize("aid", sorted(CALIB_EXPRESSIONS))
def test_calibration_expressions_evaluate(aid):
    expr = CALIB_EXPRESSIONS[aid]
    panel = _panel()
    out = compute(prepare(expr), **{f: panel[f] for f in referenced_fields(expr, KNOWN)})
    assert out.columns == ["date", "0", "1", "2", "3"] and out.height == 40
    assert np.isfinite(out.drop("date").to_numpy()).any()


def test_prepare_maps_brain_names_in_call_position_only():
    assert BRAIN_TO_LOCAL["ts_std_dev"] == "ts_std"
    assert prepare("and(a, not(b)) + or(c, d) * ts_std_dev (x, 5)") == "and_(a, not_(b)) + or_(c, d) * ts_std (x, 5)"
    assert prepare("my_and(x) + ts_std_dev2(x) + ts_std(x, 3)") == "my_and(x) + ts_std_dev2(x) + ts_std(x, 3)"
    assert prepare("  rank(close)\n") == "rank(close)"


def test_variable_names_reads_every_free_name():
    assert variable_names("rank(operating_income / assets)") == {"operating_income", "assets"}
    assert variable_names("d = ts_delta(close, 1); if_else(d > 0, d, -d)") == {"close"}  # assigned names are not free
    assert variable_names("1") == set() and variable_names("2 * (3 - 1)") == set()
    assert variable_names("group_rank(x, sector)") == {"x", "sector"}  # function names are not variables


def test_referenced_fields_a058():
    assert referenced_fields(CALIB_EXPRESSIONS["A058"], KNOWN) == {"vwap", "sector", "volume"}


def test_referenced_fields_ignores_locals_unknown_and_calls():
    assert referenced_fields(CALIB_EXPRESSIONS["A009"], KNOWN) == {"close"}
    assert referenced_fields("rank(foo) + ts_std_dev(cap, 5) * and(open, returns)", KNOWN) == {"cap", "open", "returns"}


def test_unsupported_operators():
    assert unsupported_operators("foo(close)", {"rank"}) == ["foo"]
    # BRAIN names count as supported when their local alias is; result is ordered and de-duplicated
    assert unsupported_operators("bar(ts_std_dev(x, 5)) + foo(y) + bar(z) + rank(x)", {"ts_std", "rank"}) == [
        "bar", "foo"]


BRAIN_OPS = brain_operators(DSL_OPS)


def test_brain_operators_spells_local_aliases_as_brain_does():
    assert {"ts_std_dev", "and", "or", "not", "rank"} <= BRAIN_OPS
    assert not {"ts_std", "and_", "or_", "not_"} & BRAIN_OPS
    assert brain_operators(["custom_op"]) == {"custom_op"}


@pytest.mark.parametrize("aid", sorted(CALIB_EXPRESSIONS))
def test_check_expression_passes_the_calibration_set(aid):
    assert check_expression(CALIB_EXPRESSIONS[aid], KNOWN, BRAIN_OPS) == []


@pytest.mark.parametrize("expr, problem", [
    ("a if c else b", "conditional expression (use if_else)"),
    ("a > 0 and b > 0", "'and'/'or' keyword (use and(), or())"),
    ("not a", "'not' keyword (use not())"),
    ("a ** 2", "'**' (use power())"),
    ("a & b", "'&' (use and())"),
    ("a | b", "'|' (use or())"),
    ("a < b < c", "chained comparison"),
    ("x[0]", "subscript"),
    ("rank(a, 'x')", "constant 'x' (numbers only)"),
    ("True + a", "constant True (numbers only)"),
    ("f(**k)", "'**' argument unpacking"),
    ("a // 2", "operator FloorDiv"),
    ("a % 2", "operator Mod"),
    ("~a", "operator Invert"),
])
def test_non_brain_syntax_names_python_only_constructs(expr, problem):
    assert problem in non_brain_syntax(expr)


def test_non_brain_syntax_accepts_brain_forms():
    for expr in ("-a + (+b) * 2 / 3 - 1.5", "x = rank(a); y = -x; y >= 0", "and(a, not(b)) + or(c, d)",
                 "ts_regression(y, x, 20, lag=0, rettype=2)", "a != b", "1"):
        assert non_brain_syntax(expr) == [], expr


def test_check_expression_reports_each_failed_check_in_order():
    assert check_expression("rank(close", KNOWN, BRAIN_OPS)[0].startswith("Invalid expression syntax")
    assert len(check_expression("rank(close", KNOWN, BRAIN_OPS)) == 1
    got = check_expression("ts_std(foo, 5) if close > 0 else vec_sum(vv) + vv", KNOWN | {"vv"}, BRAIN_OPS, {"vv"})
    assert got == ["not BRAIN syntax: conditional expression (use if_else)", "unsupported operator(s): ts_std",
                   "unknown field(s): foo", "VECTOR field vv must be the whole first argument of vec_avg or vec_sum"]
    assert check_expression("ts_std_dev(close, 5)", KNOWN, BRAIN_OPS) == []
    assert check_expression("ts_std(close, 5)", KNOWN, DSL_OPS) == []  # local names allow both spellings
    assert check_expression("vec_avg(vv)", {"vv"}, BRAIN_OPS, {"vv"}) == []


_SPELLINGS = ("{op}(syn_a, 5)", "({op})(syn_a, 5)", "(({op}))(syn_a, 5)", "{op} (syn_a, 5)", "({op}\n(syn_a, 5))",
              "{op}(\n  syn_a, 5)", "rank({op}(syn_a, 5))", "x = ({op})(syn_a, 5); rank(x)",
              "rank(syn_a) + 2 * ({op})(syn_a, 5)")
_NAMES = ("rank", "ts_mean", "ts_sum", "ts_std_dev", "ts_std", "zscore", "scale", "made_up_op")


@hyp_settings(max_examples=200, deadline=None)
@given(op=st.sampled_from(_NAMES), spelling=st.sampled_from(_SPELLINGS),
       allowed=st.sets(st.sampled_from(("ts_mean", "ts_sum", "ts_std_dev", "zscore", "scale"))))
def test_property_every_spelling_of_a_call_is_checked_against_the_allowlist(op, spelling, allowed):
    allowed = allowed | {"rank"}
    expr = spelling.format(op=op)
    assert op in called_operators(expr)
    assert (op in unsupported_operators(expr, allowed)) == (op not in allowed and BRAIN_TO_LOCAL.get(op) not in allowed)
    assert (op in unsupported_operators(expr, set(DSL_OPS))) == (op == "made_up_op")


def test_called_operators_reads_keyword_operators_and_non_name_callees():
    assert called_operators("rank\n(syn_a, 5)") == []  # two statements (a name, a tuple), not a call
    assert check_expression("rank\n(syn_a, 5)", {"syn_a"}, BRAIN_OPS) == [
        "not BRAIN syntax: Tuple", "unknown field(s): rank"]
    assert called_operators("and(a, not(b)) + or (c, d)") == ["and", "not", "or"]
    assert unsupported_operators("and(a, b)", {"rank"}) == ["and"]
    assert unsupported_operators("and_(a, b)", BRAIN_OPS) == ["and_"]  # the local alias is not a BRAIN name
    assert unsupported_operators("and(a, not(b))", BRAIN_OPS) == []
    assert called_operators("ops.rank(a) + (rank)(b)") == ["ops.rank", "rank"]
    with pytest.raises(AlphaParseError):
        called_operators("rank(a")


_NON_TIME_INT_PARAMS = {("rank", "rate"), ("ts_regression", "rettype")}  # reviewed: whole numbers that are not time


def test_every_whole_number_parameter_of_an_operator_is_a_time_parameter_or_reviewed():
    """Guards the class: a new operator with a lookback under another name fails here instead of slipping by."""
    for op, sig in SIGNATURES.items():
        for name, param in sig.parameters.items():
            ann = str(param.annotation)
            if "int" in ann and "DataFrame" not in ann:
                assert name in TIME_PARAMS.get(op, {}) or (op, name) in _NON_TIME_INT_PARAMS, (op, name, ann)
    assert TIME_PARAMS["ts_delay"] == {"d": 0} and TIME_PARAMS["ts_regression"] == {"d": 1, "lag": 0}
    assert TIME_PARAMS["kth_element"] == {"d": 1, "k": 0} and TIME_PARAMS["ts_mean"] == {"d": 1}


@pytest.mark.parametrize("expr, problems", [
    ("if_else(a > 10, ts_delay(a, -1), a)", ["ts_delay: d=-1 is negative and reads later sessions"]),
    ("if_else(is_nan(ts_delay(a, -300)), a, ts_delay(a, -300))",
     ["ts_delay: d=-300 is negative and reads later sessions"]),
    ("d = -3; ts_delay(a, d)", ["ts_delay: d=d (= -3) is negative and reads later sessions"]),
    ("ts_delta(a, 2 - 5)", ["ts_delta: d=2 - 5 (= -3) is negative and reads later sessions"]),
    ("kth_element(a, 5, -1)", ["kth_element: k=-1 is negative and reads later sessions"]),
    ("ts_regression(a, b, 20, lag=-2)", ["ts_regression: lag=-2 is negative and reads later sessions"]),
    ("ts_std_dev(a, -5)", ["ts_std_dev: d=-5 is negative and reads later sessions"]),  # BRAIN spelling shown
    ("ts_delay(a, 5, a)", ["ts_delay: argument 'lookback' is not BRAIN's and can read later sessions"]),
    ("ts_delay(a, b)", ["ts_delay: d=b is not a constant (lookbacks and offsets must be fixed numbers)"]),
    ("d = b; ts_mean(a, d)", ["ts_mean: d=d is not a constant (lookbacks and offsets must be fixed numbers)"]),
    ("ts_mean(a, 0)", ["ts_mean: d=0 must be a whole number >= 1"]),
    ("ts_mean(a, 2.5)", ["ts_mean: d=2.5 must be a whole number >= 1"]),
    ("d = 3; ts_delay(a, d * 2) + ts_mean(a, 10 / 2) + ts_delta(a) + ts_delay(a, 0)", []),
    ("d = -3; d = 4; ts_delay(a, d)", []),  # the latest assignment counts
])
def test_time_argument_problems(expr, problems):
    assert time_argument_problems(expr) == problems


@pytest.mark.parametrize("aid", sorted(CALIB_EXPRESSIONS))
def test_time_argument_problems_passes_the_calibration_set(aid):
    assert time_argument_problems(CALIB_EXPRESSIONS[aid]) == []


_TIME_CALLS = {  # (operator, parameter): (positional call, keyword call)
    ("ts_delay", "d"): ("ts_delay(a, {o})", "ts_delay(a, d={o})"),
    ("ts_delta", "d"): ("ts_delta(a, {o})", "ts_delta(a, d={o})"),
    ("kth_element", "k"): ("kth_element(a, 5, {o})", "kth_element(a, 5, k={o})"),
    ("kth_element", "d"): ("kth_element(a, {o}, 1)", "kth_element(a, d={o}, k=1)"),
    ("ts_regression", "lag"): ("ts_regression(a, b, 20, {o}, 0)", "ts_regression(a, b, 20, lag={o})"),
    ("ts_regression", "d"): ("ts_regression(a, b, {o})", "ts_regression(a, b, d={o})"),
    ("ts_mean", "d"): ("ts_mean(a, {o})", "ts_mean(a, d={o})"),
    ("ts_corr", "d"): ("ts_corr(a, b, {o})", "ts_corr(a, b, d={o})"),
    ("group_backfill", "d"): ("group_backfill(a, g, {o})", "group_backfill(a, g, d={o})"),
}


@hyp_settings(max_examples=300, deadline=None)
@given(call=st.sampled_from(sorted(_TIME_CALLS)), value=st.integers(-100_000, 100_000), b=st.integers(-50, 50),
       how=st.sampled_from(["written", "computed", "named", "keyword"]),
       placement=st.sampled_from(["{e}", "if_else(a > 1000, {e}, a)", "if_else(is_nan({e}), a, {e})",
                                  "x = {e}; rank(x)", "rank(a) + 0 * {e}"]))
def test_property_a_time_argument_is_refused_exactly_below_its_least_value(call, value, b, how, placement):
    op, param = call
    if how == "computed":
        o = f"({value + b} - {b})"
    elif how == "named":
        o = "n_off"
    else:
        o = str(value)
    text = _TIME_CALLS[call][how == "keyword"].format(o=o)
    expr = ("n_off = %d; " % value if how == "named" else "") + placement.format(e=text)
    low = TIME_PARAMS[op][param]
    problems = time_argument_problems(expr)
    assert bool(problems) == (value < low), (expr, problems)
    assert all("reads later sessions" in m for m in problems) == (value < 0 or not problems)
