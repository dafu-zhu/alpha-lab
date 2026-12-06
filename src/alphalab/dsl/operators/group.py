"""Group operators for wide tables.

All operators work on groups defined by a separate group DataFrame:
- First column (date) is unchanged
- Operations applied within groups across symbols at each date

Uses numba-optimized row-wise operations for performance. Non-finite inputs (+-inf) in values and weights are
missing, like null/NaN: excluded from the group statistics and NaN where a missing input gives NaN.
"""

import numpy as np
import polars as pl

from alphalab.dsl.operators.cross_sectional import finite_values
from alphalab.dsl.operators._numba_kernels import (
    group_backfill_kernel,
    group_mean_rows,
    group_neutralize_rows,
    group_rank_rows,
    group_scale_rows,
    group_zscore_rows,
)


def _get_value_cols(df: pl.DataFrame) -> list[str]:
    """Get value columns (all except first which is date)."""
    return df.columns[1:]


def _dense_codes(group: pl.DataFrame) -> np.ndarray:
    """Group ids as dense int32 codes 0..K-1 (null/NaN -> -1).

    The kernels size their per-row buffers by the largest code, so raw ids (8-digit GICS codes) are factorized
    first: allocation then scales with the number of distinct groups, not the code values.
    """
    if any(dt in (pl.Utf8, pl.Categorical) or isinstance(dt, pl.Enum) for dt in group.dtypes):
        raw = group.select(pl.all().cast(pl.Utf8)).to_numpy().astype(object)
        valid = np.not_equal(raw, None)
    else:
        raw = group.select(pl.all().cast(pl.Float64)).to_numpy()
        valid = np.isfinite(raw)  # null/NaN and +-inf codes: no group
    codes = np.full(raw.shape, -1, dtype=np.int32)
    if valid.any():
        codes[valid] = np.unique(raw[valid], return_inverse=True)[1]
    return codes


def _align_and_extract(
    x: pl.DataFrame,
    group: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str, list[str]]:
    """Align ``group`` to ``x``'s columns (absent -> null) and return values plus dense integer group codes."""
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)
    values = finite_values(x, value_cols)
    have = set(_get_value_cols(group))
    key = group.columns[0]  # selected so the frame keeps group.height even when every column is a null literal
    aligned = group.select(
        pl.col(key), *[pl.col(c) if c in have else pl.lit(None).alias(c) for c in value_cols]
    ).drop(key)
    return values, _dense_codes(aligned), date_col, value_cols


def _rebuild_dataframe(
    result: np.ndarray,
    x: pl.DataFrame,
    date_col: str,
    value_cols: list[str],
) -> pl.DataFrame:
    """Rebuild DataFrame from numpy result array."""
    return pl.DataFrame({
        date_col: x[date_col],
        **{col: result[:, j] for j, col in enumerate(value_cols)}
    })


def group_neutralize(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Subtract group mean from each value.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group-neutralized values
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_neutralize_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_zscore(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Z-score within groups: (x - group_mean) / group_std.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group z-scored values
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_zscore_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_scale(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Min-max scale within groups to [0, 1].

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group-scaled values in [0, 1]
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_scale_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_rank(x: pl.DataFrame, group: pl.DataFrame) -> pl.DataFrame:
    """Rank within groups, normalized to [0, 1].

    Single-member groups return 0.5.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with group rank values in [0, 1]
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_rank_rows(values, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_mean(
    x: pl.DataFrame,
    weight: pl.DataFrame | float,
    group: pl.DataFrame,
) -> pl.DataFrame:
    """Weighted mean within groups.

    Computes sum(x * weight) / sum(weight) for each group.

    Args:
        x: Wide DataFrame with date + symbol columns
        weight: Wide DataFrame with weights (same shape as x), or a constant (BRAIN's ``group_mean(x, 1, g)``)
        group: Wide DataFrame with group assignments (same shape as x)

    Returns:
        Wide DataFrame with weighted group means (broadcast to all members)
    """
    date_col = x.columns[0]
    value_cols = _get_value_cols(x)

    # Extract aligned arrays
    values = finite_values(x, value_cols)
    if isinstance(weight, (int, float)):
        weights = np.full(values.shape, float(weight) if np.isfinite(weight) else np.nan)
    else:
        weights = finite_values(weight, value_cols)

    # Get group IDs (reuse alignment logic)
    _, groups, _, _ = _align_and_extract(x, group)

    result = group_mean_rows(values, weights, groups)
    return _rebuild_dataframe(result, x, date_col, value_cols)


def group_backfill(
    x: pl.DataFrame,
    group: pl.DataFrame,
    d: int,
    std: float = 4.0,
) -> pl.DataFrame:
    """Fill NaN with winsorized group mean over d days.

    For each NaN, looks back up to d days and computes the winsorized
    mean of non-NaN group values. If all values in the lookback window
    are NaN, keeps NaN.

    Args:
        x: Wide DataFrame with date + symbol columns
        group: Wide DataFrame with group assignments (same shape as x)
        d: Number of days to look back
        std: Number of standard deviations for winsorization (default: 4.0)

    Returns:
        Wide DataFrame with NaN values filled
    """
    values, groups, date_col, value_cols = _align_and_extract(x, group)
    result = group_backfill_kernel(values, groups, d, std)

    # Convert NaN back to null (preserves Polars null semantics)
    return pl.DataFrame({
        date_col: x[date_col],
        **{col: pl.Series(result[:, j]).fill_nan(None) for j, col in enumerate(value_cols)}
    })
