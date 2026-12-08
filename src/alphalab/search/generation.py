"""Candidate generation for the alpha search: a cited hypothesis -> a checked base expression -> a bounded,
deterministic set of variants (design spec section 6.4, steps 3 and 4).

PRIVATE inputs, read from local files and never committed (the repo is public): the BRAIN field catalog export
(``load_catalog``), the eligible field allowlist and the account's operator list (``load_names``), and the binding
of the seed ideas' inputs to field ids (``load_binding``). The seed ideas (``SEED_IDEAS``) are published research: a
citation, a mechanism, an expected sign and generic inputs ("returns", "total_assets"); no field ids, no expressions.

Per hypothesis:

1. ``build_request``: the card; the fields the expression may read (the card's, then ``extra_fields`` such as a
   group field), all of them in the run's snapshot, with their catalog description and kind; the operators it may
   call (BRAIN spellings of what the local DSL implements, narrowed to the account's list when given); the grid.
   ``GenerationRequest.prompt()`` renders it and ``response_schema`` is the answer's JSON schema.
2. A ``GenerationProvider`` (``name``, ``generate(request)``) answers with one JSON object: ``expression``, a FASTEXPR
   template that writes its main lookback as the name ``WINDOW``; ``window``, the base lookback, one of the grid's
   windows (null when the template has no ``WINDOW``); ``rationale``; ``expected_sign``, +1 when stocks with higher
   values of the expression should earn higher returns, else -1. Nothing a provider writes is trusted:
   ``parse_response`` checks the shape (raising ``InvalidResponse``), ``check_template`` the expressions.
3. ``check_template``: at every grid window (once without ``WINDOW``), ``sim.expr.check_expression`` (syntax and
   nesting depth, BRAIN syntax, operators from the parsed calls, no operator name assigned to or used as a value so
   every call runs the operator it names, fields in statement order, VECTOR use, and every lookback and offset a
   fixed non-negative whole number, worked out exactly as the evaluator does and within
   ``sim.expr.MAX_TIME_CONSTANT``, so no look-ahead in any branch whatever the data), at least one of the card's
   fields read by the result (``sim.expr.result_fields``: followed through assignments in statement order), then
   a dry run through the DSL evaluator on a small synthetic panel. A check that cannot finish on odd input refuses
   the expression. The dry run must return the panel's shape with some finite value and, as a second look-ahead
   guard, give on the panel cut after an earlier session exactly the values it gives on those sessions of the whole
   panel. Problems raise ``InvalidCandidate`` with every message, so ``generate`` raises only
   ``GenerationError`` whatever the answer.
4. ``expand``: the grid points nearest-first from the base point (the base window, the run settings' decay and
   neutralization, which must be in the grid): by total index distance, then fewest neutralization steps, then
   fewest decay steps (so at equal distance a window move comes first), then smaller values. Each point is the
   template at that window under the run settings with that decay and neutralization. Duplicates (same trial key,
   e.g. every window of a template without ``WINDOW``) count once; the list stops at ``limit``, by default the
   card's ``trial_cap``, and never goes above ``MAX_CANDIDATES`` (24) or the grid's cap. A grid may only narrow the
   approved values (``APPROVED_WINDOWS``, ``APPROVED_DECAYS``, ``APPROVED_NEUTRALIZATIONS``). Truncation stays the
   run's.
5. Each ``Candidate`` carries the provider's rationale and expected sign, the card's sign, the card's source as its
   attribution and the provider's name. ``generate_for_run`` saves the ``Generation`` with the run's records
   (``RunState.save_generation``) and, on a resumed run, returns the saved one without calling the provider.
"""
from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import polars as pl
import yaml

from alphalab.dsl import operators as dsl_operators
from alphalab.dsl.parser import _evaluate
from alphalab.search.run_state import (
    DEFAULT_TRIAL_CAP,
    Hypothesis,
    IncompatibleCheckpoint,
    RunState,
    SnapshotRef,
    trial_key,
)
from alphalab.sim.expr import brain_operators, check_expression, prepare, result_fields
from alphalab.sim.settings import SimSettings

WINDOW = "WINDOW"  # the name a template writes where its main lookback goes
# the approved variant grid (design spec 6.4 step 4) and its ceiling; a VariantGrid may only narrow these
APPROVED_WINDOWS = (5, 20, 60, 120, 252)
APPROVED_DECAYS = (0, 4, 8)
APPROVED_NEUTRALIZATIONS = ("MARKET", "INDUSTRY", "SUBINDUSTRY")
MAX_CANDIDATES = DEFAULT_TRIAL_CAP  # candidates per hypothesis, whatever the card's or the grid's cap (24)
MAX_EXPRESSION_CHARS = 2000
MAX_RATIONALE_CHARS = 2000
FIELD_KINDS = ("MATRIX", "VECTOR", "GROUP")
RESPONSE_KEYS = ("expression", "window", "rationale", "expected_sign")
_WINDOW = re.compile(rf"\b{WINDOW}\b")
_DRY_COLUMNS = 6  # securities in the dry-run panel; GROUP codes 1, 2, 3 twice
_DRY_PAD = 8  # sessions beyond the longest grid window


def _dry_cuts(rows: int) -> tuple[int, ...]:
    """Where the look-ahead check cuts the dry-run panel: after all but the last session, and halfway. A read k
    sessions ahead (1 <= k < rows) changes session rows - 1 - k of the first cut from missing to a value."""
    return (rows - 1, rows // 2)


class GenerationError(Exception):
    """A provider's answer cannot become candidates."""


class InvalidResponse(GenerationError):
    """The answer is not one JSON object of the response schema. ``field`` names what is wrong: ``json`` (not
    readable JSON), ``object`` (not an object), ``keys``, or one of ``RESPONSE_KEYS``. The message may quote the
    answer; ``field`` never does."""

    def __init__(self, message: str, field: str = ""):
        self.field = field
        super().__init__(message)


class InvalidCandidate(GenerationError):
    """The expression fails a check; ``problems`` lists every message."""

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _positive_int(kind: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{kind} must be a positive integer, got {value!r}")


def fill_window(template: str, window: int | None) -> str:
    """The template with every ``WINDOW`` name replaced by ``window`` (unchanged for None)."""
    return template if window is None else _WINDOW.sub(str(window), template)


def uses_window(template: str) -> bool:
    return _WINDOW.search(template) is not None


# -- the variant grid ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VariantGrid:
    """The variant grid and the cap on candidates per hypothesis: by default the approved grid (design spec 6.4
    step 4) and 24. A grid may narrow it, never widen it: each axis is a non-empty subsequence of the approved
    values (so neighbours in each tuple are adjacent: windows and decays increase, neutralizations run coarse to
    fine) and the cap is at most ``MAX_CANDIDATES``."""

    windows: tuple[int, ...] = APPROVED_WINDOWS
    decays: tuple[int, ...] = APPROVED_DECAYS
    neutralizations: tuple[str, ...] = APPROVED_NEUTRALIZATIONS
    cap: int = MAX_CANDIDATES

    def __post_init__(self) -> None:
        for name, approved in (("windows", APPROVED_WINDOWS), ("decays", APPROVED_DECAYS),
                               ("neutralizations", APPROVED_NEUTRALIZATIONS)):
            values = tuple(getattr(self, name))
            object.__setattr__(self, name, values)
            ok = bool(values) and all(type(v) is type(approved[0]) and v in approved for v in values)
            if not ok or any(approved.index(a) >= approved.index(b) for a, b in zip(values, values[1:])):
                raise ValueError(f"grid {name} must be a non-empty subsequence of the approved {approved}, "
                                 f"got {values!r}")
        _positive_int("grid cap", self.cap)
        if self.cap > MAX_CANDIDATES:
            raise ValueError(f"grid cap must be at most {MAX_CANDIDATES}, got {self.cap}")

    @property
    def size(self) -> int:
        return len(self.windows) * len(self.decays) * len(self.neutralizations)

    def points(self, window: int, decay: int, neutralization: str) -> list[tuple[int, int, str]]:
        """Every grid point as (window, decay, neutralization), nearest-first from the given base point (first)."""
        for name, value, values in (("window", window, self.windows), ("decay", decay, self.decays),
                                    ("neutralization", neutralization, self.neutralizations)):
            if value not in values:
                raise ValueError(f"{name} {value!r} is not in the variant grid's {values!r}")
        base = (self.windows.index(window), self.decays.index(decay), self.neutralizations.index(neutralization))

        def order(p: tuple[int, int, int]) -> tuple[int, ...]:
            dw, dd, dn = (abs(a - b) for a, b in zip(p, base))
            return (dw + dd + dn, dn, dd, *p)

        idx = product(range(len(self.windows)), range(len(self.decays)), range(len(self.neutralizations)))
        return [(self.windows[a], self.decays[b], self.neutralizations[c]) for a, b, c in sorted(idx, key=order)]

    def to_dict(self) -> dict:
        return {"windows": list(self.windows), "decays": list(self.decays),
                "neutralizations": list(self.neutralizations), "cap": self.cap}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> VariantGrid:
        return cls(tuple(d["windows"]), tuple(d["decays"]), tuple(d["neutralizations"]), d["cap"])


# -- the request -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldInfo:
    """A field an expression may read: its id, catalog description and kind (MATRIX, VECTOR or GROUP)."""

    field_id: str
    description: str = ""
    kind: str = "MATRIX"

    def __post_init__(self) -> None:
        if not isinstance(self.field_id, str) or not self.field_id:
            raise ValueError(f"field id is empty: {self.field_id!r}")
        if self.kind not in FIELD_KINDS:
            raise ValueError(f"field {self.field_id}: kind must be one of {FIELD_KINDS}, got {self.kind!r}")


def supported_operators(account: Iterable[str] | None = None) -> tuple[str, ...]:
    """BRAIN spellings of the operators the local DSL implements, narrowed to ``account`` (the account's operator
    list, BRAIN spellings) when given; sorted."""
    ops = brain_operators(dsl_operators.__all__)
    if account is not None:
        ops = ops & set(account)
    return tuple(sorted(ops))


def response_schema(grid: VariantGrid) -> dict:
    """JSON schema of a provider's answer (every key required; ``window`` null when the template has no lookback)."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(RESPONSE_KEYS),
        "properties": {
            "expression": {"type": "string", "minLength": 1, "maxLength": MAX_EXPRESSION_CHARS},
            "window": {"type": ["integer", "null"], "enum": [*grid.windows, None]},
            "rationale": {"type": "string", "minLength": 1, "maxLength": MAX_RATIONALE_CHARS},
            "expected_sign": {"type": "integer", "enum": [1, -1]},
        },
    }


@dataclass(frozen=True)
class GenerationRequest:
    """What a provider gets: the card, the fields and operators it may use, the grid, and feedback on an earlier
    attempt (empty for the base generation)."""

    hypothesis: Hypothesis
    fields: tuple[FieldInfo, ...]
    operators: tuple[str, ...]
    grid: VariantGrid = VariantGrid()
    feedback: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", tuple(self.fields))
        object.__setattr__(self, "operators", tuple(self.operators))
        ids = [f.field_id for f in self.fields]
        if len(set(ids)) != len(ids):
            raise ValueError(f"repeated field in {ids}")
        missing = [f for f in self.hypothesis.fields if f not in ids]
        if missing:
            raise ValueError(f"hypothesis {self.hypothesis.hypothesis_id}: request lacks its fields {missing}")
        if WINDOW in ids:
            raise ValueError(f"a field may not be named {WINDOW}")
        if not self.operators:
            raise ValueError("no operators")

    @property
    def field_ids(self) -> frozenset[str]:
        return frozenset(f.field_id for f in self.fields)

    @property
    def schema(self) -> dict:
        return response_schema(self.grid)

    def prompt(self) -> str:
        h = self.hypothesis
        windows = ", ".join(str(w) for w in self.grid.windows)
        lines = [
            "Write one WorldQuant BRAIN FASTEXPR expression that tests the research hypothesis below.",
            "",
            f"Hypothesis {h.hypothesis_id}: {h.statement}",
            f"Source: {h.source}",
            f"Mechanism: {h.rationale}",
            f"Expected sign: {h.expected_sign:+d} (stocks with higher values of the characteristic should earn "
            f"{'higher' if h.expected_sign > 0 else 'lower'} returns)",
            f"Holding horizon: about {h.horizon_days} trading days",
            "",
            "Fields you may read (id [kind]: description):",
            *(f"- {f.field_id} [{f.kind}]: {f.description or 'no description'}" for f in self.fields),
            "",
            f"Operators you may call: {', '.join(self.operators)}",
            "",
            "Rules:",
            "- Use only these fields and operators, numbers, arithmetic and comparisons.",
            f"- Write the main lookback as the name {WINDOW}: it will be set to each of {windows}. Give the base "
            f'lookback in "window" (one of these), or null if the expression has no lookback.',
            "- Do not choose decay, neutralization or truncation; they are varied separately.",
        ]
        if any(f.kind == "VECTOR" for f in self.fields):
            lines.append("- Read a VECTOR field only as the whole first argument of vec_avg or vec_sum.")
        lines += [
            '- "expected_sign": +1 if stocks with higher values of your expression should earn higher future '
            "returns, -1 if lower.",
            '- "rationale": one or two sentences on how the expression captures the mechanism.',
        ]
        if self.feedback:
            lines += ["", "Feedback on an earlier attempt:", self.feedback]
        lines += ["", f"Answer with one JSON object and nothing else, with the keys {', '.join(RESPONSE_KEYS)}."]
        return "\n".join(lines)


def build_request(
    hypothesis: Hypothesis,
    available: Iterable[str],
    *,
    catalog: Mapping[str, FieldInfo] | None = None,
    operators: Iterable[str] | None = None,
    extra_fields: Sequence[str] = (),
    grid: VariantGrid = VariantGrid(),
    feedback: str = "",
) -> GenerationRequest:
    """The request for ``hypothesis``: its fields then ``extra_fields`` (each in ``available``, the run's snapshot
    fields), described from ``catalog`` (MATRIX without a description when absent), and ``supported_operators``
    narrowed to ``operators`` (the account's list) when given."""
    avail = set(available)
    ids = list(dict.fromkeys([*hypothesis.fields, *extra_fields]))
    missing = [f for f in ids if f not in avail]
    if missing:
        raise ValueError(f"hypothesis {hypothesis.hypothesis_id}: fields not in the snapshot: {missing}")
    catalog = catalog or {}
    fields = tuple(catalog.get(f) or FieldInfo(f) for f in ids)
    ops = supported_operators(operators)
    if not ops:
        raise ValueError("none of the account's operators is implemented by the local DSL")
    return GenerationRequest(hypothesis, fields, ops, grid, feedback)


class GenerationProvider(Protocol):
    """Answers a ``GenerationRequest`` with one JSON object (a mapping or its text) of ``request.schema``."""

    name: str

    def generate(self, request: GenerationRequest) -> Mapping[str, Any] | str: ...


# -- the answer --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Response:
    expression: str  # the template
    window: int | None
    rationale: str
    expected_sign: int


def _show(value: Any, limit: int = 80) -> str:
    """A short ``repr`` for a message about a provider's value; never raises (a number past Python's
    integer-to-text limit, nesting past the recursion limit)."""
    try:
        text = repr(value)
    except (ValueError, RecursionError):
        text = f"<{type(value).__name__} too large to show>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def parse_response(raw: Mapping[str, Any] | str, grid: VariantGrid) -> Response:
    """The provider's answer, checked against ``response_schema(grid)``; raises ``InvalidResponse``, whatever the
    answer holds. The window is checked as given; a valid window for a template without ``WINDOW`` is then
    dropped."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError) as e:  # bad JSON, a number past the digit limit, nesting too deep
            raise InvalidResponse(f"answer is not JSON we can read: {type(e).__name__}: {str(e)[:200]}",
                                  "json") from e
    if not isinstance(raw, Mapping):
        raise InvalidResponse(f"answer must be a JSON object, got {type(raw).__name__}", "object")
    missing = [k for k in RESPONSE_KEYS if k not in raw]
    extra = sorted((k if isinstance(k, str) else _show(k))[:80] for k in raw if k not in RESPONSE_KEYS)
    if missing or extra:
        raise InvalidResponse(f"answer keys: missing {missing}, unexpected {extra}", "keys")
    texts = {}
    for key, limit in (("expression", MAX_EXPRESSION_CHARS), ("rationale", MAX_RATIONALE_CHARS)):
        value = raw[key]
        if not isinstance(value, str) or not value.strip():
            raise InvalidResponse(f"{key} must be a non-empty string, got {_show(value)}", key)
        if len(value) > limit:
            raise InvalidResponse(f"{key} is longer than {limit} characters", key)
        texts[key] = value.strip()
    sign = raw["expected_sign"]
    if type(sign) is not int or sign not in (1, -1):
        raise InvalidResponse(f"expected_sign must be 1 or -1, got {_show(sign)}", "expected_sign")
    window = raw["window"]
    if window is not None and (type(window) is not int or window not in grid.windows):
        raise InvalidResponse(f"window must be null or one of {list(grid.windows)}, got {_show(window)}",
                              "window")
    if not uses_window(texts["expression"]):
        window = None
    elif window is None:
        raise InvalidResponse(f"the expression uses {WINDOW} but window is null", "window")
    return Response(texts["expression"], window, texts["rationale"], int(sign))


def _dry_panel(fields: Sequence[FieldInfo], rows: int) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(0)
    dates = pl.Series("date", [date(2000, 1, 3) + timedelta(days=i) for i in range(rows)])
    cols = [str(j) for j in range(_DRY_COLUMNS)]
    out = {}
    for f in fields:
        if f.kind == "GROUP":
            series = [pl.Series(c, np.full(rows, j % 3 + 1), dtype=pl.Int64) for j, c in enumerate(cols)]
        elif f.kind == "VECTOR":
            series = [pl.Series(c, rng.lognormal(0.0, 0.5, (rows, 3)).tolist(), dtype=pl.List(pl.Float64))
                      for c in cols]
        else:
            series = [pl.Series(c, rng.lognormal(0.0, 0.5, rows)) for c in cols]
        out[f.field_id] = pl.DataFrame([dates, *series])
    return out


def _values(out: pl.DataFrame) -> np.ndarray:
    return out.drop("date").cast(pl.Float64, strict=False).to_numpy()


def same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Same shape, same missing cells, and the other cells equal up to float rounding."""
    if a.shape != b.shape:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    return bool((na == nb).all() and np.allclose(a[~na], b[~nb], rtol=1e-9, atol=1e-12))


def _dry_run(expr: str, fields: Sequence[FieldInfo], rows: int) -> str | None:
    """Evaluate through the DSL on a synthetic panel, whole and cut after earlier sessions; the problem, or None."""
    panel = _dry_panel(fields, rows)
    src = prepare(expr)
    try:
        out = _evaluate(src, dict(panel), ops=dsl_operators).data
        if out.height != rows or out.columns != ["date", *(str(j) for j in range(_DRY_COLUMNS))]:
            return f"dry run returned shape {out.shape}, not the panel's ({rows}, {_DRY_COLUMNS + 1})"
        whole = _values(out)
        if not np.isfinite(whole).any():
            return "dry run returned no finite value"
        for cut in _dry_cuts(rows):
            part = _values(_evaluate(src, {k: v.head(cut) for k, v in panel.items()}, ops=dsl_operators).data)
            if not same_values(part, whole[:cut]):
                return (f"reads later sessions (look-ahead): its values on the first {cut} sessions change when "
                        f"later sessions are added; a negative lookback or offset does this")
    except Exception as e:  # the evaluator and operators raise many types; any of them means "not runnable"
        return f"dry run failed: {type(e).__name__}: {e}"
    return None


def check_template(template: str, request: GenerationRequest) -> None:
    """Check the template at every grid window (once when it has no ``WINDOW``); raises ``InvalidCandidate``."""
    h = request.hypothesis
    allowed = request.field_ids
    vectors = {f.field_id for f in request.fields if f.kind == "VECTOR"}
    rows = max(request.grid.windows) + _DRY_PAD
    windows: Sequence[int | None] = request.grid.windows if uses_window(template) else (None,)
    problems = []
    for w in windows:
        expr = fill_window(template, w)
        at = "" if w is None else f"{WINDOW}={w}: "
        try:
            found = check_expression(expr, allowed, request.operators, vectors)
        except Exception as e:  # a check that cannot finish on odd input refuses the expression, never crashes a run
            found = [f"could not be checked: {type(e).__name__}: {e}"]
        if not found and not result_fields(expr, h.fields):
            found = [f"result reads none of hypothesis {h.hypothesis_id}'s fields {list(h.fields)}"]
        if not found and (dry := _dry_run(expr, request.fields, rows)) is not None:
            found = [dry]
        problems += [at + p for p in found]
    if problems:
        raise InvalidCandidate(problems)


# -- candidates ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """One expression under one settings for a hypothesis; ``variant`` 0 is the base, then nearest-first."""

    hypothesis_id: str
    attempt: int
    variant: int
    expression: str
    window: int | None
    settings: SimSettings
    trial_key: str
    rationale: str  # the provider's: how the expression captures the mechanism
    expected_sign: int  # the provider's, for the expression as written
    hypothesis_sign: int  # the card's, for the characteristic
    attribution: str  # the card's published source
    provider: str

    def to_dict(self) -> dict:
        return {"hypothesis_id": self.hypothesis_id, "attempt": self.attempt, "variant": self.variant,
                "expression": self.expression, "window": self.window, "settings": self.settings.to_brain(),
                "trial_key": self.trial_key, "rationale": self.rationale, "expected_sign": self.expected_sign,
                "hypothesis_sign": self.hypothesis_sign, "attribution": self.attribution, "provider": self.provider}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Candidate:
        return cls(**{**d, "settings": SimSettings.from_brain(d["settings"])})


def expand(
    template: str,
    window: int | None,
    hypothesis: Hypothesis,
    settings: SimSettings,
    snapshot: SnapshotRef,
    grid: VariantGrid = VariantGrid(),
    limit: int | None = None,
) -> list[tuple[str, int | None, SimSettings, str]]:
    """(expression, window, settings, trial key) for the base and its variants, nearest-first, distinct trial keys,
    at most ``limit`` (default ``min(MAX_CANDIDATES, grid.cap, hypothesis.trial_cap)``, which also bounds it)."""
    cap = min(MAX_CANDIDATES, grid.cap, hypothesis.trial_cap)
    if limit is None:
        limit = cap
    _positive_int("limit", limit)
    if limit > cap:
        raise ValueError(f"limit {limit} is above hypothesis {hypothesis.hypothesis_id}'s cap of {cap}")
    has_window = uses_window(template)
    if has_window and window is None:
        raise ValueError(f"the template uses {WINDOW} but no base window is given")
    base_window = window if has_window else grid.windows[0]
    out: list[tuple[str, int | None, SimSettings, str]] = []
    seen: set[str] = set()
    for w, decay, neut in grid.points(base_window, settings.decay, settings.neutralization):
        w_used = w if has_window else None
        expr = fill_window(template, w_used)
        s = replace(settings, decay=decay, neutralization=neut)
        key = trial_key(expr, s, snapshot)
        if key in seen:
            continue
        seen.add(key)
        out.append((expr, w_used, s, key))
        if len(out) == limit:
            break
    return out


@dataclass(frozen=True)
class Generation:
    """A provider's answer for a hypothesis, checked and expanded into candidates (base first)."""

    hypothesis_id: str
    attempt: int
    provider: str
    template: str
    window: int | None
    rationale: str
    expected_sign: int
    grid: VariantGrid
    candidates: tuple[Candidate, ...]

    @property
    def base(self) -> Candidate:
        return self.candidates[0]

    def to_dict(self) -> dict:
        return {"hypothesis_id": self.hypothesis_id, "attempt": self.attempt, "provider": self.provider,
                "template": self.template, "window": self.window, "rationale": self.rationale,
                "expected_sign": self.expected_sign, "grid": self.grid.to_dict(),
                "candidates": [c.to_dict() for c in self.candidates]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Generation:
        return cls(hypothesis_id=d["hypothesis_id"], attempt=d["attempt"], provider=d["provider"],
                   template=d["template"], window=d["window"], rationale=d["rationale"],
                   expected_sign=d["expected_sign"], grid=VariantGrid.from_dict(d["grid"]),
                   candidates=tuple(Candidate.from_dict(c) for c in d["candidates"]))


def generate(
    request: GenerationRequest,
    provider: GenerationProvider,
    settings: SimSettings,
    snapshot: SnapshotRef,
    *,
    limit: int | None = None,
    attempt: int = 0,
) -> Generation:
    """Ask ``provider`` once, check its answer and expand it; raises ``InvalidResponse`` or ``InvalidCandidate``."""
    name = getattr(provider, "name", "")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("provider has no name")
    h = request.hypothesis
    resp = parse_response(provider.generate(request), request.grid)
    check_template(resp.expression, request)
    points = expand(resp.expression, resp.window, h, settings, snapshot, request.grid, limit)
    cands = tuple(
        Candidate(hypothesis_id=h.hypothesis_id, attempt=attempt, variant=i, expression=expr, window=w, settings=s,
                  trial_key=key, rationale=resp.rationale, expected_sign=resp.expected_sign,
                  hypothesis_sign=h.expected_sign, attribution=h.source, provider=name)
        for i, (expr, w, s, key) in enumerate(points)
    )
    return Generation(h.hypothesis_id, attempt, name, resp.expression, resp.window, resp.rationale,
                      resp.expected_sign, request.grid, cands)


def generate_for_run(
    state: RunState,
    hypothesis_id: str,
    provider: GenerationProvider,
    *,
    catalog: Mapping[str, FieldInfo] | None = None,
    operators: Iterable[str] | None = None,
    extra_fields: Sequence[str] = (),
    grid: VariantGrid = VariantGrid(),
    limit: int | None = None,
    attempt: int = 0,
    feedback: str = "",
) -> Generation:
    """The saved generation ``attempt`` of ``hypothesis_id`` when the run has one (the provider is not called),
    else a new one on the run's snapshot and settings, saved before it is returned."""
    saved = state.generation(hypothesis_id, attempt)
    if saved is not None:
        gen = Generation.from_dict(saved)
        for c in gen.candidates:
            if trial_key(c.expression, c.settings, state.config.snapshot) != c.trial_key:
                raise IncompatibleCheckpoint(f"run {state.config.run_id}: saved candidate {c.variant} of hypothesis "
                                             f"{hypothesis_id} no longer matches its trial key")
        return gen
    request = build_request(state.config.hypothesis(hypothesis_id), state.config.snapshot.fields, catalog=catalog,
                            operators=operators, extra_fields=extra_fields, grid=grid, feedback=feedback)
    gen = generate(request, provider, state.config.settings, state.config.snapshot, limit=limit, attempt=attempt)
    state.save_generation(hypothesis_id, attempt, gen.provider, gen.to_dict())
    return gen


# -- seed ideas (published research) -------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResearchIdea:
    """A published idea, before it is bound to a snapshot: ``inputs`` are generic names that a private local
    binding maps to field ids. ``family`` is "<price|volume|fundamental>:<theme>"."""

    idea_id: str
    statement: str
    source: str
    rationale: str
    expected_sign: int
    horizon_days: int
    family: str
    inputs: tuple[str, ...]

    def hypothesis(self, binding: Mapping[str, str], trial_cap: int = DEFAULT_TRIAL_CAP) -> Hypothesis:
        missing = [i for i in self.inputs if i not in binding]
        if missing:
            raise KeyError(f"idea {self.idea_id}: no field bound to {missing}")
        return Hypothesis(hypothesis_id=self.idea_id, statement=self.statement, source=self.source,
                          rationale=self.rationale, expected_sign=self.expected_sign, horizon_days=self.horizon_days,
                          fields=tuple(binding[i] for i in self.inputs), family=self.family, trial_cap=trial_cap)


SEED_IDEAS: tuple[ResearchIdea, ...] = (
    ResearchIdea(
        "jegadeesh1990-reversal",
        "Stocks with the highest returns over the past week to month underperform over the next weeks.",
        "Jegadeesh, N. (1990). Evidence of Predictable Behavior of Security Returns. Journal of Finance 45(3), "
        "881-898.",
        "Short-term price pressure and overreaction reverse as liquidity providers are paid to absorb order "
        "imbalances.",
        -1, 5, "price:reversal", ("returns",)),
    ResearchIdea(
        "jegadeesh-titman1993-momentum",
        "Stocks with the highest returns over the past 3 to 12 months keep outperforming over the next months.",
        "Jegadeesh, N. and Titman, S. (1993). Returns to Buying Winners and Selling Losers: Implications for Stock "
        "Market Efficiency. Journal of Finance 48(1), 65-91.",
        "Investors underreact to firm-specific news, so prices drift in the direction of past returns.",
        1, 60, "price:momentum", ("returns",)),
    ResearchIdea(
        "ang2006-volatility",
        "Stocks with high recent return volatility earn lower subsequent returns.",
        "Ang, A., Hodrick, R. J., Xing, Y. and Zhang, X. (2006). The Cross-Section of Volatility and Expected "
        "Returns. Journal of Finance 61(1), 259-299.",
        "Lottery-seeking and leverage-constrained investors overpay for volatile stocks.",
        -1, 20, "price:volatility", ("returns",)),
    ResearchIdea(
        "amihud2002-illiquidity",
        "Stocks whose price moves most per dollar traded earn higher subsequent returns.",
        "Amihud, Y. (2002). Illiquidity and Stock Returns: Cross-Section and Time-Series Effects. Journal of "
        "Financial Markets 5(1), 31-56.",
        "Investors demand a premium for holding stocks that are costly to trade.",
        1, 20, "volume:illiquidity", ("returns", "close", "volume")),
    ResearchIdea(
        "datar1998-turnover",
        "Stocks with high share turnover earn lower subsequent returns.",
        "Datar, V. T., Naik, N. Y. and Radcliffe, R. (1998). Liquidity and Stock Returns: An Alternative Test. "
        "Journal of Financial Markets 1(2), 203-219.",
        "Liquid, heavily traded stocks carry a smaller liquidity premium.",
        -1, 20, "volume:turnover", ("volume", "shares_outstanding")),
    ResearchIdea(
        "novy-marx2013-gross-profitability",
        "Firms with high gross profits relative to assets earn higher subsequent returns.",
        "Novy-Marx, R. (2013). The Other Side of Value: The Gross Profitability Premium. Journal of Financial "
        "Economics 108(1), 1-28.",
        "Gross profit is a clean measure of economic productivity that the market underprices.",
        1, 60, "fundamental:profitability", ("gross_profit", "total_assets")),
    ResearchIdea(
        "cooper2008-asset-growth",
        "Firms that grow their total assets fastest earn lower subsequent returns.",
        "Cooper, M. J., Gulen, H. and Schill, M. J. (2008). Asset Growth and the Cross-Section of Stock Returns. "
        "Journal of Finance 63(4), 1609-1651.",
        "Investors extrapolate past growth and overvalue firms that invest aggressively.",
        -1, 60, "fundamental:investment", ("total_assets",)),
)


def seed_hypotheses(
    binding: Mapping[str, str],
    available: Iterable[str] | None = None,
    *,
    ideas: Sequence[ResearchIdea] = SEED_IDEAS,
    trial_cap: int = DEFAULT_TRIAL_CAP,
) -> tuple[list[Hypothesis], dict[str, list[str]]]:
    """Hypotheses for the ideas whose inputs are all bound (to fields in ``available`` when given), in idea order,
    and the skipped ideas with the inputs each lacks."""
    avail = None if available is None else set(available)
    out, skipped = [], {}
    for idea in ideas:
        lacking = [i for i in idea.inputs if i not in binding or (avail is not None and binding[i] not in avail)]
        if lacking:
            skipped[idea.idea_id] = lacking
        else:
            out.append(idea.hypothesis(binding, trial_cap))
    return out, skipped


# -- private local inputs --------------------------------------------------------------------------------------------


def load_catalog(path: str | Path) -> dict[str, FieldInfo]:
    """The BRAIN field catalog export (PRIVATE, local): a CSV with ``id``, ``description`` and ``type`` columns.
    A type outside ``FIELD_KINDS`` reads as MATRIX."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kind = (row.get("type") or "").strip().upper()
            fid = row["id"].strip()
            out[fid] = FieldInfo(fid, (row.get("description") or "").strip(), kind if kind in FIELD_KINDS else "MATRIX")
    return out


def load_names(path: str | Path) -> frozenset[str]:
    """A local list of names (the field allowlist, the account's operators): a ``.json`` / ``.yaml`` list of names
    or of objects with ``name`` or ``id`` (BRAIN's operator export), else one name per line, ``#`` comments."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".json", ".yaml", ".yml"):
        items = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
        if not isinstance(items, list):
            raise ValueError(f"{p}: expected a list, got {type(items).__name__}")
        names = [i.get("name", i.get("id")) if isinstance(i, Mapping) else i for i in items]
    else:
        names = [line.split("#", 1)[0].strip() for line in text.splitlines()]
        names = [n for n in names if n]
    bad = [n for n in names if not isinstance(n, str) or not n.strip()]
    if bad:
        raise ValueError(f"{p}: entries without a name: {bad[:5]}")
    return frozenset(n.strip() for n in names)


def load_binding(path: str | Path) -> dict[str, str]:
    """The binding of seed-idea inputs to field ids (PRIVATE, local): a YAML or JSON mapping input -> field id."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    d = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(d, Mapping) or any(not isinstance(k, str) or not isinstance(v, str) or not v
                                         for k, v in d.items()):
        raise ValueError(f"{p}: expected a mapping of input name -> field id")
    return dict(d)
