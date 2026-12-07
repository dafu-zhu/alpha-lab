"""Candidate generation: a cited hypothesis -> a checked base expression -> bounded, deterministic variants.

Synthetic fixture only: made-up fields, expressions and citations, and a scripted fake provider."""
from __future__ import annotations

import json
from dataclasses import replace
from itertools import product

import pytest

from alphalab.search.generation import (
    MAX_EXPRESSION_CHARS,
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
    seed_hypotheses,
    supported_operators,
)
from alphalab.search.run_state import (
    Hypothesis,
    RunClosed,
    RunConfig,
    RunState,
    RunStateError,
    SnapshotRef,
    trial_key,
)
from alphalab.sim.expr import check_expression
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
    ({**GOOD, "window": 10}, "window must be one of"),
    ({**GOOD, "window": True}, "window must be one of"),
])
def test_parse_response_refuses_anything_off_schema(raw, match):
    with pytest.raises(InvalidResponse, match=match):
        parse_response(raw, GRID)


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
])
def test_check_template_refuses_with_a_reason(template, match):
    req = _request(extra_fields=("syn_grp", "syn_vec"))
    with pytest.raises(InvalidCandidate, match=match) as e:
        check_template(template, req)
    if WINDOW in template and "WINDOW_2" not in template and "syntax" not in match:
        assert [p.split(":")[0] for p in e.value.problems] == [f"{WINDOW}={w}" for w in GRID.windows]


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
    (dict(windows=(20, 5)), "strictly increase"), (dict(windows=()), "integers"), (dict(decays=(-1, 0)), ">= 0"),
    (dict(neutralizations=("MARKET", "MARKET")), "distinct"), (dict(neutralizations=("COUNTRY",)), "distinct"),
    (dict(cap=0), "cap"),
])
def test_grid_refuses_bad_axes(kw, match):
    with pytest.raises(ValueError, match=match):
        VariantGrid(**kw)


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


def test_expand_covers_the_whole_grid_once_when_the_cap_allows():
    big = VariantGrid(cap=45)
    out = expand(TEMPLATE, 60, _hyp(trial_cap=45), BASE, SNAP, big)
    assert {(w, s.decay, s.neutralization) for _, w, s, _ in out} == set(product(big.windows, big.decays,
                                                                               big.neutralizations))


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
    state.save_generation("H1", 0, "fake", {"a": 1})
    state.save_generation("H1", 0, "fake", {"a": 1})  # the same record again is a no-op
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
