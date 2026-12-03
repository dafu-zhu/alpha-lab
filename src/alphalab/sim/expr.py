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


def unsupported_operators(expr: str, allowed: set[str]) -> list[str]:
    """Called names, as written, that are neither in ``allowed`` nor map into it via ``BRAIN_TO_LOCAL``.

    Order of first appearance, without duplicates.
    """
    out: list[str] = []
    for name in _CALL.findall(expr):
        if name not in allowed and BRAIN_TO_LOCAL.get(name) not in allowed and name not in out:
            out.append(name)
    return out
