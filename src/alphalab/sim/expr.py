"""BRAIN FASTEXPR -> local DSL source, plus static checks (fields referenced, operators the DSL lacks).

BRAIN expressions are Python-syntax compatible except for operator names that are Python keywords (``and``,
``or``, ``not``) or that the local DSL spells differently; ``prepare`` renames those in call position only.
Anything else that is not Python syntax (e.g. ``?:``) fails loudly in the DSL parser rather than being guessed.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Iterable

from alphalab.dsl import AlphaParseError

BRAIN_TO_LOCAL = {"ts_std_dev": "ts_std", "and": "and_", "or": "or_", "not": "not_"}
LOCAL_TO_BRAIN = {local: brain for brain, local in BRAIN_TO_LOCAL.items()}

_CALL = re.compile(r"\b([A-Za-z_]\w*)(?=\s*\()")


def prepare(expr: str) -> str:
    """Return DSL source for a BRAIN expression: BRAIN operator names mapped via ``BRAIN_TO_LOCAL``."""
    src = textwrap.dedent(expr).strip()
    return _CALL.sub(lambda m: BRAIN_TO_LOCAL.get(m.group(1), m.group(1)), src)


def _tree(expr: str) -> ast.Module:
    try:
        return ast.parse(prepare(expr), mode="exec")
    except SyntaxError as e:
        raise AlphaParseError(f"Invalid expression syntax: {e}") from e


def referenced_fields(expr: str, known: set[str]) -> set[str]:
    """Names in ``known`` that the expression reads as variables (function names are not counted)."""
    tree = _tree(expr)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {
        n.id for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in calls and n.id in known
    }


def variable_names(expr: str) -> set[str]:
    """Every free name the expression reads (not function names, not names it assigns itself)."""
    tree = _tree(expr)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    names = [n for n in ast.walk(tree) if isinstance(n, ast.Name)]
    assigned = {n.id for n in names if isinstance(n.ctx, ast.Store)}
    return {n.id for n in names if isinstance(n.ctx, ast.Load) and id(n) not in calls and n.id not in assigned}


_KEYWORD_OPERATORS = frozenset({"and", "or", "not"})  # Python keywords BRAIN calls as operators
_KEYWORD_MARK = "__brain_keyword_"


def called_operators(expr: str) -> list[str]:
    """Every callee in the parsed expression, as written (BRAIN or local spelling), in source order, without
    duplicates. Parsed, not pattern-matched, so every spelling of a call counts (``(rank)(x)``, ``rank\\n(x)``); a
    callee that is not a plain name is given as its source text. Raises ``AlphaParseError`` on a syntax error."""
    src = textwrap.dedent(expr).strip()
    src = _CALL.sub(lambda m: _KEYWORD_MARK + m.group(1) if m.group(1) in _KEYWORD_OPERATORS else m.group(1), src)
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise AlphaParseError(f"Invalid expression syntax: {e}") from e
    calls = sorted((n.func for n in ast.walk(tree) if isinstance(n, ast.Call)),
                   key=lambda f: (f.lineno, f.col_offset))
    out: list[str] = []
    for f in calls:
        name = f.id.removeprefix(_KEYWORD_MARK) if isinstance(f, ast.Name) else ast.unparse(f)
        if name not in out:
            out.append(name)
    return out


def unsupported_operators(expr: str, allowed: set[str]) -> list[str]:
    """Callees (``called_operators``) that are neither in ``allowed`` nor map into it via ``BRAIN_TO_LOCAL``.

    Order of first appearance, without duplicates. Raises ``AlphaParseError`` on a syntax error.
    """
    return [n for n in called_operators(expr) if n not in allowed and BRAIN_TO_LOCAL.get(n) not in allowed]


VECTOR_OPERATORS = frozenset({"vec_avg", "vec_sum"})


def vector_misuse(expr: str, vector_fields: set[str]) -> str | None:
    """The first VECTOR field read anywhere but as the whole first positional argument of ``vec_avg`` / ``vec_sum``
    (in source order), else None."""
    tree = _tree(expr)
    allowed = {
        id(n.args[0]) for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in VECTOR_OPERATORS and n.args
    }
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    bad = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in vector_fields
        and id(n) not in calls and id(n) not in allowed
    ]
    bad.sort(key=lambda n: (n.lineno, n.col_offset))
    return bad[0].id if bad else None


_BRAIN_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_BRAIN_CMPOPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_OP_NODES = (ast.operator, ast.cmpop, ast.unaryop, ast.boolop, ast.expr_context)
_HINTS = {ast.IfExp: "conditional expression (use if_else)", ast.BoolOp: "'and'/'or' keyword (use and(), or())",
          ast.Not: "'not' keyword (use not())", ast.Pow: "'**' (use power())", ast.BitAnd: "'&' (use and())",
          ast.BitOr: "'|' (use or())", ast.Attribute: "attribute access", ast.Subscript: "subscript"}


def non_brain_syntax(expr: str) -> list[str]:
    """Constructs Python (so the DSL parser) reads but a BRAIN expression cannot use, in order of first appearance.

    BRAIN syntax here: names, numbers, ``+ - * /``, unary ``-``/``+``, one comparison at a time, calls by name
    (keyword arguments allowed) and ``name = ...;`` statements. Raises ``AlphaParseError`` on a syntax error.
    """
    out: list[str] = []

    def add(what: str) -> None:
        if what not in out:
            out.append(what)

    for n in ast.walk(_tree(expr)):
        if isinstance(n, (ast.Module, ast.Expr, ast.Name, ast.keyword, *_OP_NODES)):
            continue
        if isinstance(n, ast.Assign):
            if len(n.targets) != 1 or not isinstance(n.targets[0], ast.Name):
                add("assignment to anything but one name")
        elif isinstance(n, ast.Constant):
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
                add(f"constant {n.value!r} (numbers only)")
        elif isinstance(n, ast.BinOp):
            if not isinstance(n.op, _BRAIN_BINOPS):
                add(_HINTS.get(type(n.op), f"operator {type(n.op).__name__}"))
        elif isinstance(n, ast.UnaryOp):
            if not isinstance(n.op, (ast.USub, ast.UAdd)):
                add(_HINTS.get(type(n.op), f"operator {type(n.op).__name__}"))
        elif isinstance(n, ast.Compare):
            if len(n.ops) != 1:
                add("chained comparison")
            elif not isinstance(n.ops[0], _BRAIN_CMPOPS):
                add(f"comparison {type(n.ops[0]).__name__}")
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, ast.Name):
                add("call of anything but an operator name")
            if any(k.arg is None for k in n.keywords):
                add("'**' argument unpacking")
        else:
            add(_HINTS.get(type(n), type(n).__name__))
    return out


def brain_operators(local_names: Iterable[str]) -> frozenset[str]:
    """The BRAIN spelling of each local DSL operator name (``ts_std`` -> ``ts_std_dev``, ``and_`` -> ``and``)."""
    return frozenset(LOCAL_TO_BRAIN.get(n, n) for n in local_names)


def check_expression(
    expr: str, fields: Iterable[str], operators: Iterable[str], vector_fields: Iterable[str] = ()
) -> list[str]:
    """Why ``expr`` cannot go to simulation, one message per failed check in this order; empty when it passes.

    1. Syntax as the DSL reads it (``prepare``, then Python syntax). A syntax error is the only message.
    2. Python-only constructs a BRAIN expression cannot use (``non_brain_syntax``).
    3. Called names outside ``operators`` (``unsupported_operators``: give BRAIN spellings to also refuse the local
       aliases, e.g. ``ts_std``).
    4. Free names outside ``fields``.
    5. A VECTOR field (``vector_fields``) read anywhere but as the whole first argument of ``vec_avg`` / ``vec_sum``.

    Static only: wrong argument counts or types show only when the expression is evaluated.
    """
    try:
        syntax = non_brain_syntax(expr)
    except AlphaParseError as e:
        return [str(e)]
    problems = []
    if syntax:
        problems.append(f"not BRAIN syntax: {', '.join(syntax)}")
    if bad := unsupported_operators(expr, set(operators)):
        problems.append(f"unsupported operator(s): {', '.join(bad)}")
    known = set(fields)
    if unknown := sorted(variable_names(expr) - known):
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    if (vec := vector_misuse(expr, set(vector_fields) & known)) is not None:
        problems.append(f"VECTOR field {vec} must be the whole first argument of vec_avg or vec_sum")
    return problems
