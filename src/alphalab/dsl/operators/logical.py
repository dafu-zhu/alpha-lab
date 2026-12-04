"""Logical and comparison operators for wide tables.

All operators preserve the wide table structure:
- First column (date) is unchanged
- Operations applied column-wise to symbol columns
- Comparison operators return Boolean dtype; a null or NaN operand gives null (missing stays missing)
"""

import operator
from collections.abc import Callable

import polars as pl


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _ensure_df(
    x: pl.DataFrame | float | int,
    template: pl.DataFrame,
) -> pl.DataFrame:
    """Broadcast scalar to DataFrame matching template structure."""
    if isinstance(x, pl.DataFrame):
        return x
    date_col = template.columns[0]
    value_cols = _get_value_cols(template)
    return template.select(
        pl.col(date_col),
        *[pl.lit(x).alias(c) for c in value_cols],
    )


def _truth(e: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Boolean view of a value column: Boolean as is; numeric true where != 0; null and NaN -> null."""
    if dtype == pl.Boolean:
        return e
    return (e.fill_nan(None) if dtype.is_float() else e) != 0


def _logical(fn: Callable[..., pl.Expr], inputs: list[pl.DataFrame]) -> pl.DataFrame:
    """``fn`` of the inputs' truth values per column; null where any input is null or NaN.

    Float64 1/0 unless every input column is Boolean (then Boolean). Columns and dates follow ``inputs[0]``.
    """
    template = inputs[0]
    cols = _get_value_cols(template)
    schemas = [df.schema for df in inputs]  # built once: per-column lookups would rebuild it for every column
    numeric = any(sch[c] != pl.Boolean for sch in schemas for c in cols)

    def one(c: str) -> pl.Expr:
        vals = [_truth(pl.col(c) if i == 0 else pl.lit(df[c]), sch[c])
                for i, (df, sch) in enumerate(zip(inputs, schemas, strict=True))]
        out = pl.when(pl.any_horizontal(*[v.is_null() for v in vals])).then(None).otherwise(fn(*vals))
        return (out.cast(pl.Float64) if numeric else out).alias(c)

    return template.select(pl.col(template.columns[0]), *[one(c) for c in cols])


def and_(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Logical AND; null where either input is null or NaN (missing stays missing, no Kleene shortcut).

    Boolean inputs give Boolean; numeric inputs (e.g. the Float64 0/1 that comparisons return) count as true
    where != 0 and give Float64 1/0.
    """
    return _logical(operator.and_, [x, y])


def or_(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Logical OR; missing values and input/output types as ``and_``."""
    return _logical(operator.or_, [x, y])


def not_(x: pl.DataFrame) -> pl.DataFrame:
    """Logical NOT; missing values and input/output types as ``and_``."""
    return _logical(operator.invert, [x])


def if_else(
    cond: pl.DataFrame,
    then_: pl.DataFrame | float | int,
    else_: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Conditional selection.

    A Boolean condition selects as is. A non-Boolean condition (e.g. the Float64 0/1 that comparisons return) is
    true where non-null and != 0. A null or NaN condition counts as false, so the else branch is taken (IEEE NaN
    comparison semantics).

    Args:
        cond: Wide DataFrame with boolean or numeric values
        then_: Value(s) when condition is True (DataFrame or scalar)
        else_: Value(s) when condition is False (DataFrame or scalar)

    Returns:
        Wide DataFrame with selected values
    """
    then_df = _ensure_df(then_, cond)
    else_df = _ensure_df(else_, cond)

    date_col = cond.columns[0]
    value_cols = _get_value_cols(cond)
    schema = cond.schema  # built once: per-column lookups would rebuild it for every column
    return cond.select(
        pl.col(date_col),
        *[
            pl.when(_truthy(c, schema[c])).then(then_df[c]).otherwise(else_df[c]).alias(c)
            for c in value_cols
        ],
    )


def _truthy(col: str, dtype: pl.DataType) -> pl.Expr:
    """Boolean predicate for ``if_else``: null/NaN -> False, numeric non-zero -> True."""
    if dtype == pl.Boolean:
        return pl.col(col).fill_null(False)
    e = pl.col(col).fill_nan(None) if dtype.is_float() else pl.col(col)
    return (e != 0).fill_null(False)


def is_nan(x: pl.DataFrame) -> pl.DataFrame:
    """Check for NaN/null values.

    Detects both Polars null and floating-point NaN.

    Args:
        x: Wide DataFrame

    Returns:
        Wide DataFrame with boolean values (True where NaN/null)
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c).is_null() | pl.col(c).is_nan()).alias(c) for c in value_cols],
    )


def _compare(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
    op: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> pl.DataFrame:
    """Boolean ``op(x, y)`` per column; null where either operand is null or NaN (not polars' NaN-is-largest order)."""
    y_df = _ensure_df(y, x)

    def num(e: pl.Expr) -> pl.Expr:
        return e.cast(pl.Float64).fill_nan(None)

    cols = _get_value_cols(x)
    return x.select(pl.col(x.columns[0]), *[op(num(pl.col(c)), num(pl.lit(y_df[c]))).alias(c) for c in cols])


def lt(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Less than comparison: x < y.

    Args:
        x: Wide DataFrame
        y: Comparison value (DataFrame or scalar)

    Returns:
        Wide DataFrame with boolean values
    """
    return _compare(x, y, operator.lt)


def le(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Less than or equal comparison: x <= y.

    Args:
        x: Wide DataFrame
        y: Comparison value (DataFrame or scalar)

    Returns:
        Wide DataFrame with boolean values
    """
    return _compare(x, y, operator.le)


def gt(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Greater than comparison: x > y.

    Args:
        x: Wide DataFrame
        y: Comparison value (DataFrame or scalar)

    Returns:
        Wide DataFrame with boolean values
    """
    return _compare(x, y, operator.gt)


def ge(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Greater than or equal comparison: x >= y.

    Args:
        x: Wide DataFrame
        y: Comparison value (DataFrame or scalar)

    Returns:
        Wide DataFrame with boolean values
    """
    return _compare(x, y, operator.ge)


def eq(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Equality comparison: x == y.

    Args:
        x: Wide DataFrame
        y: Comparison value (DataFrame or scalar)

    Returns:
        Wide DataFrame with boolean values
    """
    return _compare(x, y, operator.eq)


def ne(
    x: pl.DataFrame,
    y: pl.DataFrame | float | int,
) -> pl.DataFrame:
    """Not equal comparison: x != y.

    Args:
        x: Wide DataFrame
        y: Comparison value (DataFrame or scalar)

    Returns:
        Wide DataFrame with boolean values
    """
    return _compare(x, y, operator.ne)
