import ast
import textwrap
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.dsl import AlphaParseError, compute, operators
from alphalab.dsl.parser import SafeEvaluator, _evaluate
from alphalab.sim.expr import (
    BRAIN_TO_LOCAL,
    MAX_DEPTH,
    MAX_TIME_CONSTANT,
    brain_operators,
    SIGNATURES,
    TIME_PARAMS,
    called_operators,
    is_operator_name,
    renamed_operators,
    tree_depth,
    time_argument_problems,
    check_expression,
    non_brain_syntax,
    prepare,
    referenced_fields,
    result_fields,
    unsupported_operators,
    variable_names,
)
from tests.unit.sim.calib_expressions import CALIB_EXPRESSIONS
from tests.unit.sim.conftest import EVALUATED, free_reads, programs, render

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
    # statement order, as the evaluator runs it: a name read before its assignment is free
    assert variable_names("a = cap; cap = x; rank(a)") == {"cap", "x"}
    assert variable_names("n = n + 1; n") == {"n"}  # the value is read before the target is bound


def test_a_name_read_before_its_own_assignment_is_an_input():
    assert variable_names("x = rank(x); x") == {"x"}  # the right side reads the input x
    assert variable_names("x = rank(close); y = x + y; y") == {"close", "y"}
    assert variable_names("x += 1") == {"x"}
    assert referenced_fields("close = rank(close); close", KNOWN) == {"close"}
    assert referenced_fields("close = rank(vwap); rank(close)", KNOWN) == {"vwap"}  # close is a local here
    # the evaluator binds only the first target of a chain, and nothing for a tuple target
    assert variable_names("scratch = close = rank(open); rank(close)") == {"open", "close"}
    assert variable_names("a, close = rank(open); rank(close) + a") == {"open", "close", "a"}
    assert variable_names("rank((close := open))") == {"open", "close"}  # rejected by the evaluator: all reads


NAMES = ("x1", "x2", "close", "fnd")  # few names, so reads and assignments collide often


@hyp_settings(max_examples=300, deadline=None)
@given(programs(NAMES), st.sampled_from(("; ", chr(10))))  # statements split by ";" or by newlines
def test_variable_names_are_the_reads_before_assignment(program, sep):
    src = render(program, sep)
    assert variable_names(src) == free_reads(program)
    assert referenced_fields(src, {"close", "fnd"}) == free_reads(program) & {"close", "fnd"}


def _runs(src: str, inputs: set[str]) -> bool:
    """Whether the DSL evaluates ``src`` given only ``inputs`` (False on an unknown name)."""
    frame = pl.DataFrame({"date": [date(2024, 1, d) for d in (2, 3, 4)], "1": [1.0, 2.0, 3.0], "2": [3.0, 1.0, 2.0]})
    try:
        _evaluate(prepare(src), {n: frame for n in inputs}, ops=operators)
    except AlphaParseError as e:
        if "Unknown variable" in str(e):
            return False
        raise
    return True


@hyp_settings(max_examples=100, deadline=None)
@given(programs(NAMES, kinds=EVALUATED, min_reads=1))
def test_variable_names_are_exactly_what_the_evaluator_reads(program):
    src = render(program)
    free = variable_names(src)
    assert _runs(src, free)  # enough inputs
    for name in free:
        assert not _runs(src, free - {name}), name  # and each one is needed


def test_referenced_fields_a058():
    assert referenced_fields(CALIB_EXPRESSIONS["A058"], KNOWN) == {"vwap", "sector", "volume"}


def test_referenced_fields_ignores_locals_unknown_and_calls():
    assert referenced_fields(CALIB_EXPRESSIONS["A009"], KNOWN) == {"close"}
    assert referenced_fields("rank(foo) + ts_std_dev(cap, 5) * and(open, returns)", KNOWN) == {"cap", "open", "returns"}


@pytest.mark.parametrize("expr, fields", [
    ("rank(a + b)", {"a", "b"}),
    ("a = b; rank(a)", {"b"}),  # a field name rebound: the later read is the local
    ("a = a + b; rank(a)", {"a", "b"}),  # read on the right of its own rebinding
    ("x = a; rank(b)", {"b"}),  # read only into a name the result never uses
    ("x = a; y = x; rank(y)", {"a"}),  # followed through a chain
    ("x = a; x = b; rank(x)", {"b"}),  # the latest assignment counts
    ("x = rank(a)", {"a"}),  # an assignment's value is the result when it comes last
    ("if_else(c > 0, a, 0)", {"a", "c"}),  # a condition is read
    ("rank(foo) + ts_mean(a, 5)", {"a"}),  # only known names; function names are not reads
])
def test_result_fields(expr, fields):
    assert result_fields(expr, {"a", "b", "c"}) == fields


@pytest.mark.parametrize("aid", sorted(CALIB_EXPRESSIONS))
def test_result_fields_of_the_calibration_set_are_some_of_its_referenced_fields(aid):
    expr = CALIB_EXPRESSIONS[aid]
    assert result_fields(expr, KNOWN) and result_fields(expr, KNOWN) <= referenced_fields(expr, KNOWN)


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
        "not BRAIN syntax: Tuple", "operator name(s) assigned to or used as a value: rank", "unknown field(s): rank"]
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
    # whole numbers stay exact (as floats both sides of this are 2**53, and the difference would be 0)
    ("ts_delay(a, 999999 - 1000000)", ["ts_delay: d=999999 - 1000000 (= -1) is negative and reads later sessions"]),
    ("ts_delay(a, 9007199254740992 - 9007199254740993)",
     ["ts_delay: d=9007199254740992 - 9007199254740993 goes beyond ±1000000 or is not finite"]),
    ("big = 10000000; ts_delay(a, big - big)", ["ts_delay: d=big - big goes beyond ±1000000 or is not finite"]),
    ("ts_mean(a, " + "9" * 310 + ")", ["ts_mean: d=" + "9" * 57 + "... goes beyond ±1000000 or is not finite"]),
    ("ts_delay(a, 1e400 - 1e400)", ["ts_delay: d=1e309 - 1e309 goes beyond ±1000000 or is not finite"]),  # inf, nan
    ("ts_delay(a, 0.1 + 0.2 - 0.3)",  # float arithmetic, as the evaluator does it: not quite 0
     ["ts_delay: d=0.1 + 0.2 - 0.3 (= 5.55112e-17) must be a whole number >= 0"]),
    ("ts_delay(a, 1000000) + ts_mean(a, 2000 * 500)", []),  # the bound itself is in range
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


# -- numbers in time arguments: the evaluator's arithmetic, bounded ---------------------------------------------------

_INF = float("inf")


def _leaf(v: int | float) -> tuple[str, int | float, float]:
    """(source text, value, largest magnitude met): a number as an expression writes it."""
    return (f"({v!r})" if v < 0 else repr(v)), v, abs(v)


def _combine(op: str, a: tuple, b: tuple) -> tuple[str, int | float | None, float]:
    """``a op b`` with Python's arithmetic on the same values as the DSL evaluator; the value is None on a division
    by zero and the magnitude infinite when Python cannot represent the result."""
    text = f"({a[0]} {op} {b[0]})"
    if a[1] is None or b[1] is None:
        return text, None, max(a[2], b[2])
    try:
        v = {"+": a[1].__add__, "-": a[1].__sub__, "*": a[1].__mul__, "/": a[1].__truediv__}[op](b[1])
        if v is NotImplemented:  # int op float: Python's float fallback
            v = {"+": float.__radd__, "-": float.__rsub__, "*": float.__rmul__, "/": float.__rtruediv__}[op](
                float(b[1]), a[1])
    except ZeroDivisionError:
        return text, None, max(a[2], b[2])
    except OverflowError:
        return text, 0, _INF
    m = abs(v)
    return text, v, max(a[2], b[2], m if m == m else _INF)  # NaN counts as beyond the bound


_NUMBERS = st.one_of(
    st.integers(-20, 20),
    st.integers(MAX_TIME_CONSTANT - 30, MAX_TIME_CONSTANT + 30),
    st.integers(2**53 - 30, 2**53 + 30),  # where a float can no longer tell neighbouring whole numbers apart
    st.integers(-(10**320), 10**320),  # beyond any float
    st.floats(-1e7, 1e7, allow_nan=False),
    st.floats(allow_nan=False, allow_infinity=False),
)
_ARITH = st.recursive(
    _NUMBERS.map(_leaf),
    lambda inner: st.one_of(
        st.builds(_combine, st.sampled_from("+-*/"), inner, inner),
        inner.map(lambda t: (f"(-{t[0]})", None if t[1] is None else -t[1], t[2])),
    ),
    max_leaves=5,
)


@hyp_settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(call=st.sampled_from(sorted(_TIME_CALLS)), arith=_ARITH, keyword=st.booleans(), named=st.booleans(),
       placement=st.sampled_from(["{e}", "if_else(a > 1000, {e}, a)", "if_else(is_nan({e}), a, {e})"]))
def test_property_a_computed_time_argument_is_accepted_exactly_when_in_range(call, arith, keyword, named, placement):
    """A lookback or offset worked out from numbers (huge ones, ones near 2**53 where floats lose whole numbers,
    floats, any mix) is accepted exactly when every number on the way is within the bound, nothing divides by zero,
    and the result is a whole number at its least value or above; and then the DSL evaluator gets that same value.
    The checks never raise."""
    text, value, largest = arith
    op, param = call
    expr = (f"n_off = {text}; " if named else "") + placement.format(
        e=_TIME_CALLS[call][keyword].format(o="n_off" if named else text))
    problems = time_argument_problems(expr)
    low = TIME_PARAMS[op][param]
    in_range = value is not None and largest <= MAX_TIME_CONSTANT and value == int(value) and value >= low
    assert (problems == []) == in_range, (expr, problems)
    if not problems:
        assert SafeEvaluator({}, None).visit(ast.parse(text, mode="eval")) == value


@hyp_settings(max_examples=200, deadline=None)
@given(a=st.integers(2**53 - 1000, 2**53 + 1000), b=st.integers(2**53 - 1000, 2**53 + 1000),
       shift=st.integers(0, MAX_TIME_CONSTANT - 2000), how=st.sampled_from(["plain", "named", "scaled"]))
def test_property_cancellation_near_float_precision_is_never_misread(a, b, shift, how):
    """Two numbers near 2**53 that floats cannot tell apart: their difference is refused (beyond the bound), never
    read as 0. The same difference shifted inside the bound is worked out exactly: refused exactly when negative."""
    prefix, offset = {"plain": ("", f"{a} - {b}"), "named": (f"x = {a}; y = {b}; ", "x - y"),
                      "scaled": ("", f"({a} - {b}) * 1")}[how]
    problems = time_argument_problems(f"{prefix}if_else(c > 10, ts_delay(c, {offset}), c)")
    assert problems and all("goes beyond" in m for m in problems), problems
    lo, hi = shift + a - 2**53 + 1000, shift + b - 2**53 + 1000  # both in [shift, shift + 2000], inside the bound
    small = time_argument_problems(f"if_else(c > 10, ts_delay(c, {lo} - {hi}), c)")
    assert bool(small) == (lo < hi) and all("negative" in m for m in small)


# -- every call runs the operator it names -----------------------------------------------------------------------

@pytest.mark.parametrize("expr, fields, allowed, renamed", [
    ("rank = ts_delay; ts_delay = 0; if_else(a > 10, rank(a, -1), a)", {"a"}, {"rank", "if_else"},
     ["rank", "ts_delay"]),
    ("f = ts_delay; f(a, -1)", {"a"}, set(), ["ts_delay"]),
    ("abs = 3; rank(a)", {"a"}, set(), ["abs"]),  # an evaluator builtin
    ("ops = a; rank(ops)", {"a"}, set(), ["ops"]),  # the evaluator's namespace
    ("ts_std_dev = 3; rank(a)", {"a"}, set(), ["ts_std_dev"]),  # a BRAIN spelling
    ("my_op = 1; rank(a)", {"a"}, {"my_op"}, ["my_op"]),  # in the account's list, unknown to the DSL
    ("x = ts_mean(a, 5); rank(x)", {"a"}, set(), []),
    ("rank(a) + sign", {"a", "sign"}, set(), []),  # a field that shares an operator's name is read, not run
])
def test_renamed_operators(expr, fields, allowed, renamed):
    assert renamed_operators(expr, allowed, fields) == renamed


def test_is_operator_name():
    assert all(is_operator_name(n) for n in ("rank", "ts_delay", "abs", "log", "ops", "ts_std_dev", "ts_std"))
    assert not any(is_operator_name(n) for n in ("close", "x", "time_series", "group"))  # modules are not callable


_OFFSET_OPS = {"ts_delay": "{f}(a, {o})", "ts_delta": "{f}(a, {o})", "kth_element": "{f}(a, 5, {o})",
               "ts_regression": "{f}(a, b, 20, lag={o})"}
_ALIASES = ("rank", "zscore", "ts_mean", "if_else", "abs", "sign", "ts_std_dev", "ops", "fresh_name")
_REBINDINGS = (  # how the alias comes to hold the offset operator, hiding or not the operator's own name
    "{alias} = {op}; ",
    "{alias} = {op}; {op} = 0; ",
    "{alias} = {op}; {op} = a; ",
    "mid = {op}; {alias} = mid; {op} = 1; ",
    "{alias} = {op}; {op} = {alias}; ",
)


@hyp_settings(max_examples=300, deadline=None)
@given(alias=st.sampled_from(_ALIASES), op=st.sampled_from(sorted(_OFFSET_OPS)), rebind=st.sampled_from(_REBINDINGS),
       offset=st.integers(-500, 500), placement=st.sampled_from(["{e}", "if_else(a > 1000, {e}, a)",
                                                                 "if_else(is_nan({e}), a, {e})", "x = {e}; rank(x)"]))
def test_property_a_call_never_runs_another_operator_than_it_names(alias, op, rebind, offset, placement):
    """Whatever name an offset operator is reached through, how its own name is then reused and where the call sits,
    the expression is refused (even with the alias on the account's list), so the time-argument check, which reads
    the called name, always sees the operator that runs. The control, the direct call, is never refused for it."""
    call = _OFFSET_OPS[op].format(f=alias, o=offset)
    expr = rebind.format(alias=alias, op=op) + placement.format(e=call)
    allowed = BRAIN_OPS | {"fresh_name"}
    got = check_expression(expr, {"a", "b"}, allowed)
    assert any(m.startswith("operator name(s) assigned to or used as a value") for m in got), (expr, got)
    direct = check_expression(placement.format(e=_OFFSET_OPS[op].format(f=op, o=abs(offset))), {"a", "b"}, allowed)
    assert direct == [], direct


# -- size limits: refused, never a crash ---------------------------------------------------------------------------

def test_depth_is_measured_without_recursion_and_deep_expressions_are_refused():
    deep = "ts_delay(a, " + "+".join(["1"] * 980) + ")"
    assert tree_depth(deep) > MAX_DEPTH
    assert check_expression(deep, {"a"}, BRAIN_OPS) == [f"nested {tree_depth(deep)} levels deep (at most {MAX_DEPTH})"]
    assert tree_depth("rank(ts_mean(x, 5))") == 6  # module, statement, two calls, the name and its load context


_LONG = {  # an expression of size n, valid syntax at every size (nested calls hit Python's limit past 200)
    "sum in an offset": lambda n: "ts_delay(a, " + "+".join(["1"] * n) + ")",
    "negations in an offset": lambda n: "ts_delay(a, " + "-" * n + "1)",
    "product": lambda n: "a" + "*1" * n,
    "nested calls": lambda n: "rank(" * n + "a" + ")" * n,
    "nested parentheses in a lookback": lambda n: "ts_mean(a, " + "(" * n + "5" + ")" * n + ")",
}


@hyp_settings(max_examples=150, deadline=None)
@given(shape=st.sampled_from(sorted(_LONG)), n=st.integers(1, 990))
def test_property_check_expression_never_raises_on_long_or_deep_input(shape, n):
    """Long or deeply nested expressions of any size within the provider's 2000 characters give a list of
    problems, never an exception; one nested too deep gets that message alone, before any check that recurses."""
    expr = _LONG[shape](n)
    got = check_expression(expr, {"a"}, BRAIN_OPS)
    assert isinstance(got, list)
    if got and got[0].startswith("nested"):
        assert len(got) == 1
