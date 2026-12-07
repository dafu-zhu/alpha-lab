"""BRAIN FASTEXPR -> local DSL source, plus static checks (fields referenced, operators the DSL lacks).

BRAIN expressions are Python-syntax compatible except for operator names that are Python keywords (``and``,
``or``, ``not``) or that the local DSL spells differently; ``prepare`` renames those in call position only.
Anything else that is not Python syntax (e.g. ``?:``) fails loudly in the DSL parser rather than being guessed.
"""

from __future__ import annotations

import ast
import inspect
import math
import operator
import re
import textwrap
from collections.abc import Iterable

from alphalab.dsl import AlphaParseError, operators
from alphalab.dsl.parser import _BUILTINS

BRAIN_TO_LOCAL = {"ts_std_dev": "ts_std", "and": "and_", "or": "or_", "not": "not_"}
LOCAL_TO_BRAIN = {local: brain for brain, local in BRAIN_TO_LOCAL.items()}

# Time parameters of the DSL operators, by name: a lookback window (at least 1 session) or an offset (at least 0;
# negative reads later sessions). ``lookback`` is a local-only hook that prepends rows (BRAIN has no such argument).
TIME_PARAM_NAMES = frozenset({"d", "k", "lag"})
OFFSET_PARAMS = frozenset({("ts_delay", "d"), ("ts_delta", "d"), ("kth_element", "k"), ("ts_regression", "lag")})
LOCAL_ONLY_PARAMS = frozenset({"lookback"})
# The largest magnitude any number may have while a lookback or offset is worked out (literal, named or
# intermediate): far beyond any real lookback (decades of sessions), and small enough that the arithmetic stays
# cheap and finite. Anything beyond it, or not finite, refuses the argument.
MAX_TIME_CONSTANT = 10**6
# Syntax-tree levels an expression may have: far more than a real alpha needs (``rank(ts_mean(x, 5))`` has 6), and
# few enough that the recursive steps (``ast.unparse``, the time-argument arithmetic, the evaluator) stay well
# inside Python's recursion limit. Measured without recursion and checked before anything else.
MAX_DEPTH = 100


def _signatures() -> dict[str, inspect.Signature]:
    out = {}
    for name in operators.__all__:
        try:
            out[name] = inspect.signature(getattr(operators, name))
        except (TypeError, ValueError):
            continue
    return out


SIGNATURES = _signatures()
TIME_PARAMS: dict[str, dict[str, int]] = {  # operator -> {time parameter: least value}
    op: {p: 0 if (op, p) in OFFSET_PARAMS else 1 for p in sig.parameters if p in TIME_PARAM_NAMES}
    for op, sig in SIGNATURES.items() if TIME_PARAM_NAMES & set(sig.parameters)
}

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


def tree_depth(expr: str) -> int:
    """Levels of the parsed expression's syntax tree, counted without recursion. Raises ``AlphaParseError`` on a
    syntax error."""
    depth, stack = 0, [(_tree(expr), 1)]
    while stack:
        node, d = stack.pop()
        depth = max(depth, d)
        stack.extend((c, d + 1) for c in ast.iter_child_nodes(node))
    return depth


def referenced_fields(expr: str, known: set[str]) -> set[str]:
    """Names in ``known`` that the expression reads from its inputs: ``variable_names`` that are in ``known``.

    A known name the expression assigns before reading it is a local, not a field read (the evaluator's assignment
    replaces the input), so it is not counted: this is exactly what evaluation loads. ``result_fields`` gives the
    fields the result depends on.
    """
    return variable_names(expr) & set(known)


def variable_names(expr: str) -> set[str]:
    """Every name the expression reads before binding it itself, i.e. what its inputs must provide (not function
    names). It follows what the DSL evaluator (``SafeEvaluator``) binds.

    Statements are taken in order. The evaluator binds a name only through ``name = value`` (an ``Assign`` whose
    first target is a plain name), after evaluating ``value``: so ``x = rank(x)`` reads the input ``x``, ``a = b = v``
    binds ``a`` only and ``a, b = v`` binds nothing. Every other name in a statement counts as read (``x += 1``,
    ``:=``; the evaluator rejects those). A name bound by an earlier statement is a local from then on.
    """
    tree = _tree(expr)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}

    def names(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in calls}

    free: set[str] = set()
    bound: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            free |= names(stmt.value) - bound
            if isinstance(stmt.targets[0], ast.Name):
                bound.add(stmt.targets[0].id)
        else:
            free |= names(stmt) - bound
    return free


def result_fields(expr: str, known: Iterable[str]) -> set[str]:
    """Names in ``known`` that the expression's result depends on, followed through assignments in statement order,
    as the evaluator runs them. A name an earlier statement assigned stands for what that statement's value read;
    any other name read is a field read. The result is the last statement's value, so a field read only into a name
    the result never uses (``x = f; rank(g)``), or a field name read only after it was rebound
    (``f = g; rank(f)``), does not count; a read on the right of its own rebinding (``f = f + g``) does."""
    fields = set(known)
    tree = _tree(expr)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    reads_of: dict[str, frozenset[str]] = {}  # assigned name -> the fields its value depends on
    result: frozenset[str] = frozenset()
    for stmt in tree.body:
        value = stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else stmt
        reads: set[str] = set()
        for n in ast.walk(value):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in calls:
                reads |= reads_of[n.id] if n.id in reads_of else {n.id} & fields
        result = frozenset(reads)
        if isinstance(stmt, ast.Assign):  # the value is evaluated before any target is bound
            for target in stmt.targets:
                for n in ast.walk(target):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        reads_of[n.id] = result
    return set(result)


def is_operator_name(name: str) -> bool:
    """Whether the DSL evaluator resolves ``name``, when no variable holds it, to a function (a builtin such as
    ``abs``, the ``ops`` namespace, or a callable of the operators module: ``SafeEvaluator.visit_Name``), or it is
    a BRAIN spelling that ``prepare`` maps to one (``ts_std_dev``)."""
    return name in _BUILTINS or name == "ops" or name in BRAIN_TO_LOCAL or callable(getattr(operators, name, None))


def renamed_operators(expr: str, allowed: Iterable[str] = (), fields: Iterable[str] = ()) -> list[str]:
    """Operator names (``is_operator_name``, or in ``allowed``) the expression assigns to, or reads as a value when
    they are not one of ``fields``, in source order without duplicates. The evaluator looks a name up among the
    variables before the operators, so ``rank = ts_delay; rank(x, -1)`` runs ``ts_delay`` under the name ``rank``;
    with neither form present, every call runs the operator it names. Raises ``AlphaParseError`` on a syntax
    error."""
    reserved, known = set(allowed), set(fields)
    tree = _tree(expr)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    names = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in calls),
                   key=lambda n: (n.lineno, n.col_offset))
    out: list[str] = []
    for n in names:
        if n.id in out or not (n.id in reserved or is_operator_name(n.id)):
            continue
        if isinstance(n.ctx, ast.Store) or n.id not in known:
            out.append(n.id)
    return out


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


class _OutOfRange(Exception):
    """A number met while working out a time argument is beyond ``MAX_TIME_CONSTANT`` or not finite."""


_OUT_OF_RANGE = object()  # what ``env`` holds for a name assigned an out-of-range constant
_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _constant(node: ast.AST, env: dict[str, object]) -> int | float | None:
    """The node's value when it is a constant: numbers, unary +/-, ``+ - * /`` of constants, or a name assigned a
    constant by an earlier statement (``env``); else None. Worked out as the DSL evaluator does it, with Python's
    arithmetic on the same ``int`` and ``float`` values (whole numbers stay exact: ``2**53 - (2**53 + 1)`` is -1).
    Raises ``_OutOfRange`` when a number or any intermediate result is not within ``MAX_TIME_CONSTANT``."""
    v: int | float | None
    if isinstance(node, ast.Constant):
        v = node.value if type(node.value) in (int, float) else None
    elif isinstance(node, ast.Name):
        got = env.get(node.id)
        if got is _OUT_OF_RANGE:
            raise _OutOfRange
        v = got  # type: ignore[assignment]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        o = _constant(node.operand, env)
        v = None if o is None else (-o if isinstance(node.op, ast.USub) else +o)
    elif isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        a, b = _constant(node.left, env), _constant(node.right, env)
        if a is None or b is None or (isinstance(node.op, ast.Div) and b == 0):
            return None
        v = _ARITHMETIC[type(node.op)](a, b)
    else:
        return None
    if v is not None and not abs(v) <= MAX_TIME_CONSTANT:  # also NaN; compares ints exactly, never via float
        raise _OutOfRange
    return v


def _shorten(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _call_time_problems(call: ast.Call, env: dict[str, object]) -> list[str]:
    op = call.func.id  # type: ignore[attr-defined]
    sig = SIGNATURES.get(op)
    if sig is None:
        return []  # not a DSL operator: the operator check reports it
    try:
        bound = sig.bind(*call.args, **{k.arg: k.value for k in call.keywords if k.arg})
    except TypeError:
        return []  # wrong arguments: evaluating the expression reports them
    out = []
    shown = LOCAL_TO_BRAIN.get(op, op)
    for param, node in bound.arguments.items():
        if param in LOCAL_ONLY_PARAMS:
            out.append(f"{shown}: argument {param!r} is not BRAIN's and can read later sessions")
        low = TIME_PARAMS.get(op, {}).get(param)
        if low is None:
            continue
        written = _shorten(ast.unparse(node))  # type: ignore[arg-type]
        try:
            v = _constant(node, env)  # type: ignore[arg-type]
        except _OutOfRange:
            out.append(f"{shown}: {param}={written} goes beyond ±{MAX_TIME_CONSTANT} or is not finite")
            continue
        if v is not None and f"{v:g}" != written:
            written += f" (= {v:g})"
        if v is None:
            out.append(f"{shown}: {param}={written} is not a constant (lookbacks and offsets must be fixed numbers)")
        elif v < 0:
            out.append(f"{shown}: {param}={written} is negative and reads later sessions")
        elif not math.isfinite(v) or v != int(v) or v < low:
            out.append(f"{shown}: {param}={written} must be a whole number >= {low}")
    return out


def time_argument_problems(expr: str) -> list[str]:
    """Lookback and offset arguments that could read later sessions, found statically, so in every branch and
    whatever the data. Each time parameter of a DSL operator (``TIME_PARAMS``: ``d``, ``k``, ``lag``) must resolve to
    a constant (``_constant``) that is a whole number, at least 0 for an offset and 1 for a window, and no number
    on the way to it beyond ``MAX_TIME_CONSTANT``; a local-only argument (``lookback``) is refused. Messages in
    source order; raises ``AlphaParseError`` on a syntax error. Assumes the calls run the operators they name
    (``renamed_operators`` finds expressions where they would not)."""
    env: dict[str, object] = {}
    out: list[str] = []
    for stmt in _tree(expr).body:
        value = stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else None
        if value is not None:
            calls = sorted((n for n in ast.walk(value) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)),
                           key=lambda n: (n.lineno, n.col_offset))
            for c in calls:
                out += [m for m in _call_time_problems(c, env) if m not in out]
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                v: object = _constant(stmt.value, env)
            except _OutOfRange:
                v = _OUT_OF_RANGE
            if v is None:
                env.pop(stmt.targets[0].id, None)
            else:
                env[stmt.targets[0].id] = v
    return out


def brain_operators(local_names: Iterable[str]) -> frozenset[str]:
    """The BRAIN spelling of each local DSL operator name (``ts_std`` -> ``ts_std_dev``, ``and_`` -> ``and``)."""
    return frozenset(LOCAL_TO_BRAIN.get(n, n) for n in local_names)


def check_expression(
    expr: str, fields: Iterable[str], operators: Iterable[str], vector_fields: Iterable[str] = ()
) -> list[str]:
    """Why ``expr`` cannot go to simulation, one message per failed check in this order; empty when it passes.

    1. Syntax as the DSL reads it (``prepare``, then Python syntax), and at most ``MAX_DEPTH`` levels deep. Either
       failure is the only message.
    2. Python-only constructs a BRAIN expression cannot use (``non_brain_syntax``).
    3. Called names outside ``operators`` (``unsupported_operators``: give BRAIN spellings to also refuse the local
       aliases, e.g. ``ts_std``).
    4. Operator names assigned to or read as values (``renamed_operators``), so every call runs the operator it
       names and the checks below see the operator that runs.
    5. Free names outside ``fields``, in statement order (``variable_names``).
    6. A VECTOR field (``vector_fields``) read anywhere but as the whole first argument of ``vec_avg`` / ``vec_sum``.
    7. Lookbacks and offsets that are not fixed numbers in range, or local-only arguments (``time_argument_problems``):
       look-ahead in any branch.

    Static only: wrong argument counts or types show only when the expression is evaluated.
    """
    try:
        depth = tree_depth(expr)
    except AlphaParseError as e:
        return [str(e)]
    if depth > MAX_DEPTH:
        return [f"nested {depth} levels deep (at most {MAX_DEPTH})"]
    syntax = non_brain_syntax(expr)
    problems = []
    if syntax:
        problems.append(f"not BRAIN syntax: {', '.join(syntax)}")
    allowed = set(operators)
    if bad := unsupported_operators(expr, allowed):
        problems.append(f"unsupported operator(s): {', '.join(bad)}")
    known = set(fields)
    if renamed := renamed_operators(expr, allowed, known):
        problems.append(f"operator name(s) assigned to or used as a value: {', '.join(renamed)}")
    if unknown := sorted(variable_names(expr) - known):
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    if (vec := vector_misuse(expr, set(vector_fields) & known)) is not None:
        problems.append(f"VECTOR field {vec} must be the whole first argument of vec_avg or vec_sum")
    if timing := time_argument_problems(expr):
        problems.append(f"time argument(s): {'; '.join(timing)}")
    return problems
