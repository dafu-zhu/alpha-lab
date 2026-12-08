"""Candidate generation: a cited hypothesis -> a checked base expression -> bounded, deterministic variants.

Synthetic fixture only: made-up fields, expressions and citations, and a scripted fake provider."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from itertools import product

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.dsl import compute
from alphalab.search.generation import (
    APPROVED_DECAYS,
    GenerationError,
    APPROVED_NEUTRALIZATIONS,
    APPROVED_WINDOWS,
    MAX_CANDIDATES,
    MAX_EXPRESSION_CHARS,
    RESPONSE_KEYS,
    SEED_IDEAS,
    WINDOW,
    FieldInfo,
    Generation,
    GenerationRequest,
    InvalidCandidate,
    InvalidResponse,
    ResearchIdea,
    VariantGrid,
    build_request,
    check_template,
    expand,
    fill_window,
    generate,
    generate_for_run,
    load_binding,
    load_catalog,
    load_names,
    parse_response,
    response_schema,
    same_values,
    seed_hypotheses,
    supported_operators,
)
from alphalab.search.run_state import (
    Hypothesis,
    ProviderCall,
    RunClosed,
    RunConfig,
    RunState,
    RunStateError,
    SnapshotRef,
    trial_key,
)
from alphalab.sim.expr import check_expression, prepare
from alphalab.sim.settings import SimSettings

BASE = SimSettings(decay=0, neutralization="MARKET", truncation=0.05, startDate="2014-01-01", endDate="2023-12-31")
GRID = VariantGrid()
SNAP = SnapshotRef("synthetic-2026-12", {f: f"etag-{f}" for f in
                                         ("syn_ret", "syn_px", "syn_vol", "syn_shr", "syn_grp", "syn_vec")})
CATALOG = {
    "syn_ret": FieldInfo("syn_ret", "Synthetic daily return", "MATRIX"),
    "syn_grp": FieldInfo("syn_grp", "Synthetic group code", "GROUP"),
    "syn_vec": FieldInfo("syn_vec", "Synthetic list per cell", "VECTOR"),
}
TEMPLATE = "-rank(ts_sum(syn_ret, WINDOW))"
GOOD = {"expression": TEMPLATE, "window": 5, "rationale": "Sells recent winners, buys recent losers.",
        "expected_sign": 1}
PROPERTY = hyp_settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _hyp(hid: str = "H1", **kw) -> Hypothesis:
    d = dict(hypothesis_id=hid, statement="Synthetic reversal over short horizons.",
             source="Doe and Roe (2001), Journal of Synthetic Finance 1(1)",
             rationale="Liquidity providers are paid to absorb temporary order imbalances.",
             expected_sign=-1, horizon_days=5, fields=("syn_ret",), family="price:reversal")
    d.update(kw)
    return Hypothesis(**d)


def _request(h: Hypothesis | None = None, **kw) -> GenerationRequest:
    return build_request(h or _hyp(), SNAP.fields, catalog=CATALOG, **kw)


class FakeProvider:
    """Scripted provider: returns its answers in order (a callable answer gets the request) and records each
    request; asking once more than scripted fails the test."""

    def __init__(self, *answers, name: str = "fake"):
        self.name = name
        self.answers = list(answers)
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest):
        self.requests.append(request)
        if not self.answers:
            raise AssertionError(f"provider {self.name} asked with no answer left")
        a = self.answers.pop(0)
        return a(request) if callable(a) else a


# -- seed ideas --------------------------------------------------------------------------------------------------


def test_seed_ideas_are_cited_and_cover_price_volume_and_fundamentals():
    ids = [i.idea_id for i in SEED_IDEAS]
    assert len(set(ids)) == len(ids)
    assert {i.family.split(":")[0] for i in SEED_IDEAS} == {"price", "volume", "fundamental"}
    for idea in SEED_IDEAS:
        assert idea.expected_sign in (1, -1) and idea.horizon_days > 0 and idea.inputs
        assert any(str(y) in idea.source for y in range(1980, 2026)), idea.source  # a dated citation
        assert idea.statement and idea.rationale


def test_seed_hypotheses_bind_inputs_and_report_what_is_missing():
    inputs = sorted({i for idea in SEED_IDEAS for i in idea.inputs})
    binding = {name: f"syn_{n}" for n, name in enumerate(inputs)}
    hyps, skipped = seed_hypotheses(binding)
    assert [h.hypothesis_id for h in hyps] == [i.idea_id for i in SEED_IDEAS] and skipped == {}
    first = hyps[0]
    assert first.fields == tuple(binding[i] for i in SEED_IDEAS[0].inputs)
    assert (first.source, first.expected_sign, first.trial_cap) == (SEED_IDEAS[0].source,
                                                                    SEED_IDEAS[0].expected_sign, 24)

    partial = {k: v for k, v in binding.items() if k != "volume"}
    hyps, skipped = seed_hypotheses(partial, available=set(partial.values()) - {binding["total_assets"]})
    assert all("volume" not in i.inputs and "total_assets" not in i.inputs
               for i in SEED_IDEAS if i.idea_id in {h.hypothesis_id for h in hyps})
    assert skipped and all(set(lack) <= {"volume", "total_assets"} for lack in skipped.values())

    idea = ResearchIdea("x1", "s", "Doe (2001)", "r", 1, 5, "price:test", ("a", "b"))
    with pytest.raises(KeyError, match="b"):
        idea.hypothesis({"a": "syn_a"})


# -- the request -------------------------------------------------------------------------------------------------


def test_request_lists_the_cards_fields_then_extras_with_catalog_descriptions():
    req = _request(extra_fields=("syn_grp", "syn_ret"))
    assert [f.field_id for f in req.fields] == ["syn_ret", "syn_grp"]
    assert req.fields[1].kind == "GROUP"
    assert build_request(_hyp(), SNAP.fields).fields == (FieldInfo("syn_ret"),)  # no catalog: MATRIX, no description
    with pytest.raises(ValueError, match="not in the snapshot"):
        _request(_hyp(fields=("syn_ret", "syn_missing")))
    with pytest.raises(ValueError, match="not in the snapshot"):
        _request(extra_fields=("syn_other",))


def test_request_operators_are_brain_spellings_narrowed_to_the_account():
    ops = supported_operators()
    assert "ts_std_dev" in ops and "ts_std" not in ops and "and" in ops and "and_" not in ops
    assert list(ops) == sorted(ops)
    assert _request(operators={"rank", "ts_sum", "brain_only_op"}).operators == ("rank", "ts_sum")
    with pytest.raises(ValueError, match="none of the account's operators"):
        _request(operators={"brain_only_op"})


def test_prompt_carries_the_card_fields_operators_rules_and_feedback():
    req = _request(extra_fields=("syn_vec",), operators={"rank", "ts_sum", "vec_avg"}, feedback="Turnover too high.")
    p = req.prompt()
    h = req.hypothesis
    for text in (h.hypothesis_id, h.statement, h.source, h.rationale, "Expected sign: -1", "about 5 trading days",
                 "- syn_ret [MATRIX]: Synthetic daily return", "- syn_vec [VECTOR]", "rank, ts_sum, vec_avg",
                 WINDOW, "5, 20, 60, 120, 252", "vec_avg or vec_sum", "Turnover too high.", "expected_sign"):
        assert text in p, text
    assert p == _request(extra_fields=("syn_vec",), operators={"vec_avg", "ts_sum", "rank"},
                         feedback="Turnover too high.").prompt()  # deterministic
    assert "VECTOR field only" not in _request().prompt() and "Feedback" not in _request().prompt()


def test_response_schema_requires_every_key_and_limits_window_to_the_grid():
    s = response_schema(GRID)
    assert s["required"] == ["expression", "window", "rationale", "expected_sign"]
    assert s["additionalProperties"] is False
    assert s["properties"]["window"]["enum"] == [5, 20, 60, 120, 252, None]
    assert s["properties"]["expected_sign"]["enum"] == [1, -1]
    assert _request().schema == s


# -- parsing the answer ----------------------------------------------------------------------------------------------


def test_parse_response_accepts_a_mapping_or_its_json_text():
    r = parse_response(GOOD, GRID)
    assert (r.expression, r.window, r.expected_sign) == (TEMPLATE, 5, 1)
    assert parse_response(json.dumps(GOOD), GRID) == r
    assert parse_response({**GOOD, "expression": "  rank(syn_ret) ", "window": 20}, GRID).window is None


@pytest.mark.parametrize("raw, match", [
    ("not json", "not JSON"),
    ("[1, 2]", "JSON object"),
    ({k: v for k, v in GOOD.items() if k != "window"}, "missing \\['window'\\]"),
    ({**GOOD, "confidence": 0.9}, "unexpected \\['confidence'\\]"),
    ({**GOOD, "expression": "  "}, "expression must be"),
    ({**GOOD, "rationale": 3}, "rationale must be"),
    ({**GOOD, "expression": "x" * (MAX_EXPRESSION_CHARS + 1)}, "longer than"),
    ({**GOOD, "expected_sign": True}, "expected_sign"),
    ({**GOOD, "expected_sign": 0}, "expected_sign"),
    ({**GOOD, "window": None}, "window is null"),
    ({**GOOD, "window": 10}, "window must be null or one of"),
    ({**GOOD, "window": True}, "window must be null or one of"),
    ({**GOOD, "window": 5.0}, "window must be null or one of"),
    ({**GOOD, "expression": "rank(syn_ret)", "window": "out-of-schema"}, "window must be null or one of"),
])
def test_parse_response_refuses_anything_off_schema(raw, match):
    with pytest.raises(InvalidResponse, match=match):
        parse_response(raw, GRID)


_BAD_WINDOWS = st.one_of(
    st.integers().filter(lambda w: w not in APPROVED_WINDOWS), st.floats(allow_nan=True), st.text(max_size=8),
    st.booleans(), st.lists(st.integers(), max_size=3), st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
    st.sampled_from([5.0, 20.0, "5", "20", [5]]))


@PROPERTY
@given(window=_BAD_WINDOWS, template=st.sampled_from([TEMPLATE, "rank(syn_ret)", "x = ts_delta(syn_ret, 3); rank(x)"]))
def test_property_an_off_schema_window_is_refused_with_or_without_the_placeholder(window, template):
    with pytest.raises(InvalidResponse, match="window must be null or one of"):
        parse_response({**GOOD, "expression": template, "window": window}, GRID)


@PROPERTY
@given(window=st.sampled_from([*APPROVED_WINDOWS, None]), with_placeholder=st.booleans())
def test_property_a_valid_window_is_kept_only_with_the_placeholder(window, with_placeholder):
    raw = {**GOOD, "expression": TEMPLATE if with_placeholder else "rank(syn_ret)", "window": window}
    if with_placeholder and window is None:
        with pytest.raises(InvalidResponse, match="window is null"):
            parse_response(raw, GRID)
    else:
        assert parse_response(raw, GRID).window == (window if with_placeholder else None)


# -- checking the expression -----------------------------------------------------------------------------------------


def test_check_template_passes_good_expressions():
    req = _request(extra_fields=("syn_grp", "syn_vec"))
    for t in (TEMPLATE, "rank(syn_ret)", "group_rank(ts_std_dev(syn_ret, WINDOW), syn_grp)",
              "x = ts_delta(syn_ret, WINDOW); if_else(x > 0, -rank(x), 0)", "ts_corr(syn_ret, vec_avg(syn_vec), 20)"):
        check_template(t, req)


@pytest.mark.parametrize("template, match", [
    ("rank(syn_ret", "Invalid expression syntax"),
    ("rank(syn_ret) if syn_ret > 0 else 0", "not BRAIN syntax: conditional expression"),
    ("ts_std(syn_ret, WINDOW)", "unsupported operator\\(s\\): ts_std"),  # the local alias, not BRAIN's name
    ("rank(syn_px)", "unknown field\\(s\\): syn_px"),  # in the snapshot but not in the request
    ("rank(syn_ret + WINDOW_2)", "unknown field\\(s\\): WINDOW_2"),
    ("rank(syn_vec)", "VECTOR field syn_vec"),
    ("rank(syn_grp)", "reads none of hypothesis H1's fields"),
    ("ts_mean(syn_ret, WINDOW, 3)", "dry run failed: TypeError"),
    ("rank(log(-syn_ret))", "no finite value"),
    ("ts_delay(syn_ret, -WINDOW)", "reads later sessions"),
    ("ts_delta(syn_ret, -WINDOW)", "reads later sessions"),
    ("kth_element(syn_ret, WINDOW, -1)", "reads later sessions"),
    ("rank(syn_ret + ts_delay(syn_ret, WINDOW - 300))", "reads later sessions"),  # negative after arithmetic
    ("if_else(syn_ret > 10, ts_delay(syn_ret, -1), syn_ret)", "reads later sessions"),  # branch the data never takes
    ("if_else(is_nan(ts_delay(syn_ret, -300)), syn_ret, ts_delay(syn_ret, -300))", "reads later sessions"),
    ("syn_ret + ts_delay(syn_ret, 5, syn_ret)", "argument 'lookback' is not BRAIN's"),
    ("syn_ret + ts_delay(syn_ret, syn_ret)", "is not a constant"),
])
def test_check_template_refuses_with_a_reason(template, match):
    req = _request(extra_fields=("syn_grp", "syn_vec"))
    with pytest.raises(InvalidCandidate, match=match) as e:
        check_template(template, req)
    if WINDOW in template and "WINDOW_2" not in template and "syntax" not in match and "300" not in template:
        assert [p.split(":")[0] for p in e.value.problems] == [f"{WINDOW}={w}" for w in GRID.windows]


def test_a_parenthesized_callee_is_checked_against_the_operator_list():
    req = _request(operators={"rank"})
    with pytest.raises(InvalidCandidate, match="unsupported operator\\(s\\): ts_mean"):
        check_template("(ts_mean)(syn_ret, WINDOW)", req)
    with pytest.raises(InvalidCandidate, match="unsupported operator\\(s\\): ts_mean"):
        generate(req, FakeProvider({**GOOD, "expression": "(ts_mean)(syn_ret, WINDOW)"}), BASE, SNAP)


def test_the_review_reproductions_of_hidden_forward_reads_yield_no_candidate():
    for expr in ("if_else(syn_ret > 10, ts_delay(syn_ret, -1), syn_ret)",
                 "if_else(is_nan(ts_delay(syn_ret, -300)), syn_ret, ts_delay(syn_ret, -300))"):
        with pytest.raises(InvalidCandidate, match="reads later sessions"):
            generate(_request(), FakeProvider({**GOOD, "expression": expr, "window": None}), BASE, SNAP)


@pytest.mark.parametrize("expr, operators, match", [
    # floats cannot tell these apart, but the evaluator subtracts the exact whole numbers and shifts by -1
    ("if_else(syn_ret > 10, ts_delay(syn_ret, 9007199254740992 - 9007199254740993), syn_ret)", None, "goes beyond"),
    ("syn_ret + ts_delay(syn_ret, " + "9" * 310 + ")", None, "goes beyond"),  # raised OverflowError before
    ("rank = ts_delay; ts_delay = 0; if_else(syn_ret > 10, rank(syn_ret, -1), syn_ret)", {"rank", "if_else"},
     "operator name\\(s\\) assigned to or used as a value: rank, ts_delay"),
])
def test_the_third_review_reproductions_yield_no_candidate(expr, operators, match):
    req = _request(operators=operators) if operators else _request()
    with pytest.raises(InvalidCandidate, match=match):
        generate(req, FakeProvider({**GOOD, "expression": expr, "window": None}), BASE, SNAP)


_OFFSET_CALLS = {  # an offset parameter of each operator that has one, in a call that reads syn_ret
    "ts_delay": "ts_delay(syn_ret, {o})",
    "ts_delta": "ts_delta(syn_ret, {o})",
    "kth_element": "kth_element(syn_ret, 5, {o})",
    "ts_regression": "ts_regression(syn_ret, syn_px, 20, lag={o})",
}
_PLACEMENTS = (  # where the read sits: plain, in a branch the dry data never takes, in a missing-value fallback
    "syn_ret + {e}",
    "if_else(syn_ret > 1000, {e}, syn_ret)",
    "if_else(syn_ret < 1000, syn_ret, {e})",
    "if_else(is_nan({e}), syn_ret, {e})",
    "x = {e}; if_else(is_nan(x), syn_ret, x)",
    "trade_when(syn_ret > 1000, {e}, -1) + syn_ret",
)


def _spell(offset: int, how: str, b: int) -> tuple[str, str]:
    """(prefix statement, offset text): the offset written, computed, or assigned to a name first."""
    if how == "computed":
        return "", f"({offset + b} - {b})"
    if how == "named":
        return f"lag_n = {offset}; ", "lag_n"
    return "", str(offset)


@PROPERTY
@given(op=st.sampled_from(sorted(_OFFSET_CALLS)), offset=st.integers(-1000, 1000), b=st.integers(0, 40),
       how=st.sampled_from(["written", "computed", "named"]), placement=st.sampled_from(_PLACEMENTS))
def test_property_a_forward_read_is_refused_in_any_branch_or_fallback(op, offset, b, how, placement):
    """A negative offset reads later sessions however it is written and wherever it sits, also beyond the dry-run
    panel (1000 > 260 sessions); a non-negative one (the control) is never refused for look-ahead."""
    prefix, o = _spell(offset, how, b)
    template = prefix + placement.format(e=_OFFSET_CALLS[op].format(o=o))
    req = _request(extra_fields=("syn_px",))
    try:
        check_template(template, req)
        problems = []
    except InvalidCandidate as e:
        problems = e.problems
    ahead = [p for p in problems if "later sessions" in p or "time argument" in p]
    if offset < 0:
        assert ahead, (template, problems)
    else:
        assert not ahead, (template, problems)


@PROPERTY
@given(op=st.sampled_from(["ts_mean", "ts_sum", "ts_rank", "ts_std_dev", "ts_delay"]),
       source=st.sampled_from(["syn_px", "rank(syn_px)", "if_else(syn_ret > 1, 5, 20)", "ts_count_nans(syn_ret, 5)"]))
def test_property_a_lookback_that_depends_on_data_is_refused(op, source):
    with pytest.raises(InvalidCandidate, match="is not a constant"):
        check_template(f"syn_ret + {op}(syn_ret, {source})", _request(extra_fields=("syn_px",)))


_REBINDINGS = (  # how an allowed name comes to hold the offset operator, hiding or not the operator's own name
    "{alias} = {op}; ",
    "{alias} = {op}; {op} = 0; ",
    "{alias} = {op}; {op} = syn_ret; ",
    "mid = {op}; {alias} = mid; {op} = 1; ",
)


@PROPERTY
@given(alias=st.sampled_from(["rank", "zscore", "ts_mean", "abs", "sign", "ts_std_dev"]),
       op=st.sampled_from(["ts_delay", "ts_delta", "kth_element"]), rebind=st.sampled_from(_REBINDINGS),
       offset=st.integers(-1000, -1), placement=st.sampled_from(_PLACEMENTS))
def test_property_a_forward_read_under_another_operators_name_yields_no_candidate(alias, op, rebind, offset,
                                                                                    placement):
    """An offset operator reached through an allowed operator's name, its own name reused or not, in a plain spot,
    a branch the dry data never takes or a missing-value fallback: refused, with only the alias and the branch
    operators on the account's list."""
    call = (f"{alias}(syn_ret, 5, {offset})" if op == "kth_element" else f"{alias}(syn_ret, {offset})")
    expr = rebind.format(alias=alias, op=op) + placement.format(e=call)
    req = _request(operators={alias, "if_else", "is_nan", "trade_when"})
    with pytest.raises(InvalidCandidate, match="operator name\\(s\\) assigned to or used as a value"):
        generate(req, FakeProvider({**GOOD, "expression": expr, "window": None}), BASE, SNAP)


def test_the_fourth_review_reproductions_yield_no_candidate():
    req = _request(extra_fields=("syn_px",))
    for expr in ("syn_ret = syn_px; rank(syn_ret)", "x = syn_ret; rank(syn_px)"):  # rebound; read but unused
        with pytest.raises(InvalidCandidate, match="result reads none of hypothesis H1's fields"):
            generate(req, FakeProvider({**GOOD, "expression": expr, "window": None}), BASE, SNAP)
    gen = generate(req, FakeProvider({**GOOD, "expression": "syn_ret = syn_ret + syn_px; rank(syn_ret)",
                                      "window": None}), BASE, SNAP)
    assert len(gen.candidates) == 9  # the control: read on the right of its own rebinding
    sign_text = json.dumps({**GOOD, "expected_sign": 0}).replace(": 0", ": " + "9" * 4400)
    deep_text = json.dumps({**GOOD, "rationale": 0}).replace(": 0", ": " + "[" * 10_000 + "]" * 10_000)
    for text in (sign_text, deep_text):  # raised ValueError and RecursionError before
        with pytest.raises(InvalidResponse, match="not JSON we can read"):
            generate(_request(), FakeProvider(text), BASE, SNAP)


@st.composite
def _rebinding_programs(draw) -> str:
    """Up to three assignments, to the card's field name or to locals, then the result. Each value reads the card's
    field (the field until it is rebound, then the local), the extra field or a local bound so far."""
    bound: list[str] = []

    def term() -> str:
        leaf = st.sampled_from(list(dict.fromkeys(["syn_ret", "syn_px", *bound])))
        return draw(st.one_of(leaf, st.builds("rank({})".format, leaf), st.builds("({} + {})".format, leaf, leaf),
                              st.builds("ts_mean({}, 3)".format, leaf)))

    statements = []
    for _ in range(draw(st.integers(0, 3))):
        target = draw(st.sampled_from(["syn_ret", "x", "y"]))
        statements.append(f"{target} = {term()}")  # the value is drawn before the target is bound
        bound.append(target)
    return "; ".join([*statements, f"rank({term()})"])


def _evaluated(expr: str, panel: dict[str, pl.DataFrame]) -> np.ndarray:
    return compute(prepare(expr), **panel).drop("date").to_numpy().astype(float)


@hyp_settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(program=_rebinding_programs())
def test_property_the_field_gate_counts_a_card_field_exactly_when_the_result_depends_on_it(program):
    """Whatever the first read, the rebinding order and reads on the right of an assignment: the gate refuses
    exactly when the result does not change with the card's field, checked by evaluating with another field."""
    try:
        check_template(program, _request(extra_fields=("syn_px",)))
        refused = False
    except InvalidCandidate as e:
        assert all("result reads none of hypothesis" in p for p in e.problems), (program, e.problems)
        refused = True
    panel = _independent_panel(60, seed=3)
    moved = {**panel, "syn_ret": _independent_panel(60, seed=4)["syn_ret"]}
    depends = not same_values(_evaluated(program, panel), _evaluated(program, moved))
    assert refused == (not depends), program


def _nested_list(n: int) -> list:
    v: list = []
    for _ in range(n):
        v = [v]
    return v


_ODD_JSON = st.one_of(  # JSON text for one value: numbers past Python's 4300-digit limit, nesting past the decoder's
    st.integers(1, 12_000).map(lambda n: "9" * n),
    st.integers(1, 12_000).map(lambda n: "-" + "9" * n),
    st.integers(1, 20_000).map(lambda n: "[" * n + "]" * n),
    st.integers(1, 20_000).map(lambda n: '{"a": ' * n + "1" + "}" * n),
    st.sampled_from(["1e400", "-1e400", "NaN", "Infinity", "1.0", "true", "null", '""', "[1, -1]"]),
)
_ODD_VALUES = st.one_of(  # the same as values of a mapping answer
    st.integers(4000, 6000).map(lambda n: 10**n), st.integers(1, 5000).map(_nested_list),
    st.floats(allow_nan=True), st.booleans(), st.none(),
)


@PROPERTY
@given(key=st.sampled_from(RESPONSE_KEYS), token=_ODD_JSON, value=_ODD_VALUES)
def test_property_an_odd_value_in_any_key_of_an_answer_is_refused_never_a_crash(key, token, value):
    """A text answer whose value for any key is an oversized number or nesting at any depth, and a mapping answer
    holding the same, or such a key: ``InvalidResponse``, nothing else."""
    text = json.dumps({**GOOD, key: 0}).replace(f'"{key}": 0', f'"{key}": {token}')
    for answer in (text, {**GOOD, key: value}, {**GOOD, 10**5000: 1}):
        with pytest.raises(InvalidResponse):
            generate(_request(), FakeProvider(answer), BASE, SNAP)


_ODD_NUMBERS = st.one_of(st.integers(-(10**400), 10**400), st.integers(2**53 - 5, 2**53 + 5),
                         st.floats(allow_nan=False, allow_infinity=False), st.integers(-3, 300))


@PROPERTY
@given(a=_ODD_NUMBERS, b=_ODD_NUMBERS, where=st.sampled_from([
    "syn_ret + ts_delay(syn_ret, {a} - {b})", "if_else(syn_ret > 10, ts_mean(syn_ret, {a} * {b}), syn_ret)",
    "n = {a} / {b}; syn_ret + ts_delta(syn_ret, n)", "rank(syn_ret * {a} + {b})", "syn_ret / ({a} - {b})"]))
def test_property_any_numbers_give_a_refusal_or_candidates_never_a_crash(a, b, where):
    """Numbers of any size (beyond floats, near 2**53, tiny or huge floats) in a lookback, an offset or a value:
    ``generate`` refuses with a reason or yields candidates, and raises nothing else."""
    expr = where.format(a=f"({a!r})" if a < 0 else repr(a), b=f"({b!r})" if b < 0 else repr(b))
    try:
        generate(_request(), FakeProvider({**GOOD, "expression": expr, "window": None}), BASE, SNAP)
    except GenerationError:
        pass


def _expressions() -> st.SearchStrategy[str]:
    look = st.integers(2, 9)
    off = st.one_of(st.integers(-6, 6), st.integers(-400, 400))  # also beyond both panels

    def extend(inner):
        return st.one_of(
            st.builds("rank({})".format, inner),
            st.builds("(-{})".format, inner),
            st.builds("ts_delay({}, {})".format, inner, off),
            st.builds("ts_delta({}, {})".format, inner, off),
            st.builds("kth_element({}, {}, {})".format, inner, look, off),
            st.builds("ts_mean({}, {})".format, inner, look),
            st.builds("ts_rank({}, {})".format, inner, look),
            st.builds("({} + {})".format, inner, inner),
            st.builds("ts_corr({}, {}, {})".format, inner, inner, look),
            st.builds("if_else({} > 1000, {}, {})".format, inner, inner, inner),  # a branch the data never takes
            st.builds("if_else(is_nan({0}), {1}, {0})".format, inner, inner),  # a missing-value fallback
        )

    return st.recursive(st.sampled_from(["syn_ret", "syn_px"]), extend, max_leaves=4)


def _independent_panel(rows: int, seed: int, level: float = 1.0) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [date(2010, 1, 4) + timedelta(days=i) for i in range(rows)]
    return {f: pl.DataFrame({"date": dates, **{c: rng.normal(level, 0.3 * level, rows) for c in ("a", "b", "c", "d")}})
            for f in ("syn_ret", "syn_px")}


@hyp_settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(expr=_expressions())
def test_property_an_accepted_expression_never_reads_later_sessions(expr):
    """Whatever passes the checks gives, on other panels (other length, values and cut points), the same values on
    earlier sessions whether or not later sessions exist; one panel's values lie above 1000, so the branches the
    dry-run data never takes are taken there."""
    try:
        check_template(expr, _request(extra_fields=("syn_px",)))
    except InvalidCandidate:
        return
    rows = 97
    for level in (1.0, 2000.0):
        panel = _independent_panel(rows, seed=11, level=level)
        whole = compute(prepare(expr), **panel).drop("date").to_numpy().astype(float)
        for cut in (rows - 1, rows - 5, 40):
            part = compute(prepare(expr), **{k: v.head(cut) for k, v in panel.items()})
            np.testing.assert_allclose(part.drop("date").to_numpy().astype(float), whole[:cut], rtol=1e-9,
                                       atol=1e-12, equal_nan=True, err_msg=f"{expr} (level {level})")


# -- variants ----------------------------------------------------------------------------------------------------


def _distance(p, q, grid=GRID) -> int:
    return (abs(grid.windows.index(p[0]) - grid.windows.index(q[0])) + abs(grid.decays.index(p[1])
            - grid.decays.index(q[1])) + abs(grid.neutralizations.index(p[2]) - grid.neutralizations.index(q[2])))


def test_grid_points_start_at_the_base_and_move_one_step_at_a_time():
    pts = GRID.points(20, 0, "MARKET")
    assert len(pts) == len(set(pts)) == GRID.size == 45
    assert pts[:5] == [(20, 0, "MARKET"), (5, 0, "MARKET"), (60, 0, "MARKET"), (20, 4, "MARKET"),
                       (20, 0, "INDUSTRY")]  # window moves, then decay, then neutralization
    assert [_distance(p, pts[0]) for p in pts] == sorted(_distance(p, pts[0]) for p in pts)


@pytest.mark.parametrize("kw, match", [
    (dict(windows=(20, 5)), "subsequence"), (dict(windows=()), "subsequence"), (dict(windows=(5, 6)), "subsequence"),
    (dict(decays=(-1, 0)), "subsequence"), (dict(decays=(0.0,)), "subsequence"),
    (dict(neutralizations=("MARKET", "MARKET")), "subsequence"), (dict(neutralizations=("SECTOR",)), "subsequence"),
    (dict(neutralizations=("INDUSTRY", "MARKET")), "subsequence"), (dict(cap=0), "positive"),
    (dict(cap=25), "at most 24"),
])
def test_grid_refuses_anything_beyond_the_approved_grid(kw, match):
    with pytest.raises(ValueError, match=match):
        VariantGrid(**kw)


@PROPERTY
@given(axis=st.sampled_from(["windows", "decays", "neutralizations"]), data=st.data())
def test_property_a_grid_value_outside_the_approved_grid_is_refused(axis, data):
    approved = {"windows": APPROVED_WINDOWS, "decays": APPROVED_DECAYS,
                "neutralizations": APPROVED_NEUTRALIZATIONS}[axis]
    other = st.text(max_size=12) if axis == "neutralizations" else st.integers(-10, 400)
    bad = data.draw(other.filter(lambda v: v not in approved))
    values = data.draw(st.permutations([*approved[:2], bad]))
    with pytest.raises(ValueError, match="subsequence"):
        VariantGrid(**{axis: tuple(values)})


@PROPERTY
@given(cap=st.integers(MAX_CANDIDATES + 1, 10_000))
def test_property_a_grid_cap_above_24_is_refused(cap):
    with pytest.raises(ValueError, match="at most 24"):
        VariantGrid(cap=cap)


def _subsequence(values: tuple) -> st.SearchStrategy[tuple]:
    return st.lists(st.sampled_from(values), min_size=1, unique=True).map(lambda v: tuple(sorted(v, key=values.index)))


@hyp_settings(max_examples=150, deadline=None)
@given(windows=_subsequence(APPROVED_WINDOWS), decays=_subsequence(APPROVED_DECAYS),
       neuts=_subsequence(APPROVED_NEUTRALIZATIONS), cap=st.integers(1, MAX_CANDIDATES), card_cap=st.integers(1, 100),
       with_placeholder=st.booleans(), data=st.data())
def test_property_every_candidate_is_in_the_approved_grid_and_under_both_caps(windows, decays, neuts, cap, card_cap,
                                                                             with_placeholder, data):
    grid = VariantGrid(windows, decays, neuts, cap)
    base_w, d, n = (data.draw(st.sampled_from(v)) for v in (windows, decays, neuts))
    template = TEMPLATE if with_placeholder else "rank(syn_ret)"
    out = expand(template, base_w, _hyp(trial_cap=card_cap), replace(BASE, decay=d, neutralization=n), SNAP, grid)
    distinct = (len(windows) if with_placeholder else 1) * len(decays) * len(neuts)
    assert len(out) == min(cap, card_cap, MAX_CANDIDATES, distinct)
    assert len({k for *_, k in out}) == len(out)
    for _, w, s, _ in out:
        assert (w in windows and w in APPROVED_WINDOWS) if with_placeholder else w is None
        assert s.decay in decays and s.decay in APPROVED_DECAYS
        assert s.neutralization in neuts and s.neutralization in APPROVED_NEUTRALIZATIONS


@pytest.mark.parametrize("template", [TEMPLATE, "rank(syn_ret)"])
def test_expand_is_bounded_distinct_nearest_first_and_deterministic_from_every_base(template):
    """Exhaustive over the approved grid: every base point and every limit up to the cap of 24."""
    h = _hyp()
    has_window = WINDOW in template
    distinct = GRID.size if has_window else len(GRID.decays) * len(GRID.neutralizations)
    for w, d, n in product(GRID.windows, GRID.decays, GRID.neutralizations):
        settings = replace(BASE, decay=d, neutralization=n)
        full = expand(template, w, h, settings, SNAP, GRID)
        assert full == expand(template, w, h, settings, SNAP, GRID)
        assert len(full) == min(24, distinct)
        keys = [k for *_, k in full]
        assert len(set(keys)) == len(keys)
        expr0, w0, s0, _ = full[0]
        assert (expr0, w0, s0) == (fill_window(template, w if has_window else None), w if has_window else None,
                                   settings)
        base = (w if has_window else GRID.windows[0], d, n)
        dist = [_distance((wi if has_window else GRID.windows[0], s.decay, s.neutralization), base)
                for _, wi, s, _ in full]
        assert dist == sorted(dist)
        for expr, wi, s, key in full:
            assert replace(s, decay=BASE.decay, neutralization=BASE.neutralization) == BASE  # nothing else varies
            assert key == trial_key(expr, s, SNAP)
            assert (wi in GRID.windows) if has_window else wi is None
        for limit in range(1, 25):
            assert expand(template, w, h, settings, SNAP, GRID, limit) == full[:limit]


def test_a_card_cap_above_24_still_yields_at_most_24():
    gen = generate(_request(_hyp(trial_cap=45)), FakeProvider(GOOD), BASE, SNAP)
    assert len(gen.candidates) == MAX_CANDIDATES == 24
    with pytest.raises(ValueError, match="above"):
        expand(TEMPLATE, 20, _hyp(trial_cap=45), BASE, SNAP, GRID, limit=25)


def test_expand_keeps_every_adjacent_neighbour_of_the_base_within_the_cap():
    out = expand(TEMPLATE, 20, _hyp(), BASE, SNAP, GRID)
    got = {(w, s.decay, s.neutralization) for _, w, s, _ in out}
    assert {(5, 0, "MARKET"), (60, 0, "MARKET"), (20, 4, "MARKET"), (20, 0, "INDUSTRY")} <= got


def test_expand_limit_and_base_settings_are_checked():
    assert len(expand(TEMPLATE, 20, _hyp(trial_cap=7), BASE, SNAP, GRID)) == 7  # the card's cap binds
    with pytest.raises(ValueError, match="above"):
        expand(TEMPLATE, 20, _hyp(), BASE, SNAP, GRID, limit=25)
    with pytest.raises(ValueError, match="positive"):
        expand(TEMPLATE, 20, _hyp(), BASE, SNAP, GRID, limit=0)
    with pytest.raises(ValueError, match="decay 2"):
        expand(TEMPLATE, 20, _hyp(), replace(BASE, decay=2), SNAP, GRID)
    with pytest.raises(ValueError, match="neutralization 'SECTOR'"):
        expand(TEMPLATE, 20, _hyp(), replace(BASE, neutralization="SECTOR"), SNAP, GRID)
    with pytest.raises(ValueError, match="no base window"):
        expand(TEMPLATE, None, _hyp(), BASE, SNAP, GRID)


# -- generation ----------------------------------------------------------------------------------------------------


def test_generate_saves_rationale_sign_and_attribution_with_each_candidate():
    provider = FakeProvider(GOOD)
    gen = generate(_request(), provider, BASE, SNAP)
    assert len(provider.requests) == 1 and len(gen.candidates) == 24
    assert gen.base.variant == 0 and gen.base.expression == "-rank(ts_sum(syn_ret, 5))"
    assert gen.base.settings == BASE
    h = _hyp()
    for i, c in enumerate(gen.candidates):
        assert (c.variant, c.hypothesis_id, c.attempt, c.provider) == (i, "H1", 0, "fake")
        assert (c.rationale, c.expected_sign) == (GOOD["rationale"], 1)
        assert (c.hypothesis_sign, c.attribution) == (h.expected_sign, h.source)
        assert check_expression(c.expression, {"syn_ret"}, supported_operators()) == []
    assert Generation.from_dict(json.loads(json.dumps(gen.to_dict()))) == gen


def test_generate_without_window_counts_duplicates_once():
    gen = generate(_request(), FakeProvider({**GOOD, "expression": "-rank(syn_ret)", "window": None}), BASE, SNAP)
    assert len(gen.candidates) == 9  # 3 decays x 3 neutralizations; the five windows collapse
    assert {c.window for c in gen.candidates} == {None}
    assert len({c.trial_key for c in gen.candidates}) == 9


def test_generate_refuses_bad_answers_before_any_candidate():
    with pytest.raises(InvalidResponse):
        generate(_request(), FakeProvider({**GOOD, "expected_sign": 2}), BASE, SNAP)
    with pytest.raises(InvalidCandidate, match="unknown field"):
        generate(_request(), FakeProvider({**GOOD, "expression": "rank(syn_ret + syn_px)", "window": None}),
                 BASE, SNAP)
    with pytest.raises(ValueError, match="no name"):
        generate(_request(), FakeProvider(GOOD, name=""), BASE, SNAP)


# -- with the run's records ----------------------------------------------------------------------------------------


def _config(**kw) -> RunConfig:
    d = dict(run_id="run-gen-001", snapshot=SNAP,
             hypotheses=(_hyp("H1"), _hyp("H2", expected_sign=1, horizon_days=20, family="price:momentum")),
             settings=BASE, budget=60)
    d.update(kw)
    return RunConfig(**d)


def test_generate_for_run_saves_once_and_a_resumed_run_does_not_ask_again(tmp_path):
    state = RunState.open(_config(), tmp_path)
    provider = FakeProvider(GOOD)
    gen = generate_for_run(state, "H1", provider, catalog=CATALOG)
    assert state.generation("H1") == gen.to_dict()
    assert [(g["hypothesis_id"], g["attempt"], g["provider"]) for g in state.generations()] == [("H1", 0, "fake")]
    state.stop()

    resumed = RunState.open(_config(), tmp_path)
    assert generate_for_run(resumed, "H1", FakeProvider()) == gen  # no answer scripted: asking would fail
    assert resumed.generation("H1", attempt=1) is None and resumed.generation("H2") is None


def test_candidates_claim_as_trials_and_duplicates_are_charged_once(tmp_path):
    state = RunState.open(_config(), tmp_path)
    g1 = generate_for_run(state, "H1", FakeProvider(GOOD))
    g2 = generate_for_run(state, "H2", FakeProvider({**GOOD, "window": 20}))  # same template, another base
    for c in g1.candidates:
        assert state.claim(c.hypothesis_id, c.expression, c.settings).key == c.trial_key
    charged_before = state.spent
    shared = {c.trial_key for c in g1.candidates} & {c.trial_key for c in g2.candidates}
    for c in g2.candidates:
        state.claim(c.hypothesis_id, c.expression, c.settings)
    assert charged_before == 24 and shared
    assert state.spent == 24 + len(g2.candidates) - len(shared)
    assert state.summary()["hypotheses"]["H1"]["charged"] == 24


def test_a_failed_answer_saves_nothing_and_a_retry_can_succeed(tmp_path):
    state = RunState.open(_config(), tmp_path)
    provider = FakeProvider({**GOOD, "expression": "rank(nope)", "window": None}, GOOD)
    with pytest.raises(InvalidCandidate):
        generate_for_run(state, "H1", provider)
    assert state.generations() == []
    assert generate_for_run(state, "H1", provider).base.expression == "-rank(ts_sum(syn_ret, 5))"


def test_save_generation_is_write_once(tmp_path):
    state = RunState.open(_config(), tmp_path)
    assert state.save_generation("H1", 0, "fake", {"a": 1}) is True
    assert state.save_generation("H1", 0, "fake", {"a": 1}) is False  # the same record again is a no-op
    # with its call's log entry (an overlapping call that gave the same answer): logged, but not as a second save
    late = ProviderCall("H1", 0, "fake", "accepted", {"closed_until": None})
    assert state.save_generation("H1", 0, "fake", {"a": 1}, call=late) is False
    assert [(c["provider"], c["outcome"]) for c in state.provider_calls()] == [("fake", "duplicate")]
    with pytest.raises(RunStateError, match="another record"):
        state.save_generation("H1", 0, "fake", {"a": 2})
    with pytest.raises(KeyError):
        state.save_generation("H9", 0, "fake", {"a": 1})
    with pytest.raises(ValueError, match="attempt"):
        state.save_generation("H1", -1, "fake", {"a": 1})
    state.save_generation("H2", 1, "other", {"b": 1})
    state.save_generation("H1", 1, "other", {"b": 2})
    assert [(g["hypothesis_id"], g["attempt"]) for g in state.generations()] == [("H1", 0), ("H1", 1), ("H2", 1)]
    assert [g["attempt"] for g in state.generations("H1")] == [0, 1]
    state.finish()
    with pytest.raises(RunClosed):
        state.save_generation("H2", 0, "fake", {"a": 1})


# -- private local inputs ------------------------------------------------------------------------------------------


def test_local_inputs_load(tmp_path):
    cat = tmp_path / "fields.csv"
    cat.write_text("id,description,type,alphaCount\nsyn_a,Synthetic A,MATRIX,10\nsyn_g,Synthetic group,GROUP,3\n"
                   "syn_u,Odd type,UNIVERSE,1\n", encoding="utf-8")
    assert load_catalog(cat) == {"syn_a": FieldInfo("syn_a", "Synthetic A", "MATRIX"),
                                 "syn_g": FieldInfo("syn_g", "Synthetic group", "GROUP"),
                                 "syn_u": FieldInfo("syn_u", "Odd type", "MATRIX")}

    (tmp_path / "allow.txt").write_text("# eligible\nsyn_a\n\nsyn_b  # note\n", encoding="utf-8")
    assert load_names(tmp_path / "allow.txt") == {"syn_a", "syn_b"}
    (tmp_path / "ops.json").write_text(json.dumps([{"name": "rank", "category": "x"}, {"name": "ts_sum"}]),
                                       encoding="utf-8")
    assert load_names(tmp_path / "ops.json") == {"rank", "ts_sum"}
    (tmp_path / "ops.yaml").write_text("- rank\n- ts_sum\n", encoding="utf-8")
    assert load_names(tmp_path / "ops.yaml") == {"rank", "ts_sum"}
    (tmp_path / "bad.json").write_text(json.dumps({"rank": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected a list"):
        load_names(tmp_path / "bad.json")

    (tmp_path / "binding.yaml").write_text("returns: syn_a\ntotal_assets: syn_b\n", encoding="utf-8")
    assert load_binding(tmp_path / "binding.yaml") == {"returns": "syn_a", "total_assets": "syn_b"}
    (tmp_path / "binding.json").write_text(json.dumps({"returns": ""}), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_binding(tmp_path / "binding.json")
