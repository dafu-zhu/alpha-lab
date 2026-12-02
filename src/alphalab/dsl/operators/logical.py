"""Logical and comparison operators for wide tables.

All operators preserve the wide table structure:
- First column (date) is unchanged
- Operations applied column-wise to symbol columns
- Comparison operators return Boolean dtype
"""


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


def _as_bool(s: pl.Series) -> pl.Series:
    """Boolean view of a value column: Boolean as is; numeric true where != 0, null/NaN -> null (unknown)."""
    if s.dtype == pl.Boolean:
        return s
    if s.dtype.is_float():
        s = s.fill_nan(None)
    return s != 0


def _logical(out: dict[str, pl.Series], inputs: list[pl.DataFrame], template: pl.DataFrame) -> pl.DataFrame:
    """Rebuild a wide frame from Boolean results; Float64 1/0 unless every input column was Boolean."""
    numeric = any(df.schema[c] != pl.Boolean for df in inputs for c in out)
    return template.select(pl.col(template.columns[0])).with_columns(
        *[(v.cast(pl.Float64) if numeric else v).alias(c) for c, v in out.items()])


def and_(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Logical AND (Kleene: null & False = False, null & True = null).

    Boolean inputs give Boolean; numeric inputs (e.g. the Float64 0/1 that comparisons return) count as true
    where != 0 (null/NaN unknown) and give Float64 1/0.
    """
    cols = _get_value_cols(x)
    return _logical({c: _as_bool(x[c]) & _as_bool(y[c]) for c in cols}, [x, y], x)


def or_(x: pl.DataFrame, y: pl.DataFrame) -> pl.DataFrame:
    """Logical OR (Kleene: null | True = True, null | False = null); input/output types as ``and_``."""
    cols = _get_value_cols(x)
    return _logical({c: _as_bool(x[c]) | _as_bool(y[c]) for c in cols}, [x, y], x)


def not_(x: pl.DataFrame) -> pl.DataFrame:
    """Logical NOT (null stays null); input/output types as ``and_``."""
    cols = _get_value_cols(x)
    return _logical({c: ~_as_bool(x[c]) for c in cols}, [x], x)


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
    y_df = _ensure_df(y, x)
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) < y_df[c]).alias(c) for c in value_cols],
    )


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
    y_df = _ensure_df(y, x)
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) <= y_df[c]).alias(c) for c in value_cols],
    )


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
    y_df = _ensure_df(y, x)
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) > y_df[c]).alias(c) for c in value_cols],
    )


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
    y_df = _ensure_df(y, x)
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) >= y_df[c]).alias(c) for c in value_cols],
    )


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
    y_df = _ensure_df(y, x)
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) == y_df[c]).alias(c) for c in value_cols],
    )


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
    y_df = _ensure_df(y, x)
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    return x.select(
        pl.col(date_col),
        *[(pl.col(c) != y_df[c]).alias(c) for c in value_cols],
    )
