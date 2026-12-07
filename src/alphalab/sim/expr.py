"""BRAIN FASTEXPR -> local DSL source, plus static checks (fields referenced, operators the DSL lacks).

BRAIN expressions are Python-syntax compatible except for operator names that are Python keywords (``and``,
``or``, ``not``) or that the local DSL spells differently; ``prepare`` renames those in call position only.
Anything else that is not Python syntax (e.g. ``?:``) fails loudly in the DSL parser rather than being guessed.
"""

from __future__ import annotations

import ast
import re
import textwrap

from alphalab.dsl import AlphaParseError

BRAIN_TO_LOCAL = {"ts_std_dev": "ts_std", "and": "and_", "or": "or_", "not": "not_"}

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
    """Names in ``known`` that the expression reads from its inputs: ``variable_names`` that are in ``known``.

    A known name the expression assigns before reading it is a local, not a field read (the evaluator's assignment
    replaces the input), so it is not counted.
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


def unsupported_operators(expr: str, allowed: set[str]) -> list[str]:
    """Called names, as written, that are neither in ``allowed`` nor map into it via ``BRAIN_TO_LOCAL``.

    Order of first appearance, without duplicates.
    """
    out: list[str] = []
    for name in _CALL.findall(expr):
        if name not in allowed and BRAIN_TO_LOCAL.get(name) not in allowed and name not in out:
            out.append(name)
    return out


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
