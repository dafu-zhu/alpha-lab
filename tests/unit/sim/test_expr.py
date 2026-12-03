import ast
import textwrap
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import compute, operators
from alphalab.sim.expr import BRAIN_TO_LOCAL, prepare, referenced_fields, unsupported_operators, variable_names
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
