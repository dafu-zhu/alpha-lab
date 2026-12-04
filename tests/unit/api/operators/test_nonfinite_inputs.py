"""Cross-sectional and group operators treat +-inf inputs as missing (NaN): same output as a NaN in that cell."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import operators as op

DATES = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
BASE = np.array([[1.0, 2.0, 3.0, 4.0, 7.0, 6.0],
                 [3.0, 5.0, 1.0, 2.0, 5.0, 8.0],
                 [2.0, 4.0, 6.0, 1.0, 3.0, 9.0]])
HOLES = [(0, 2, np.inf), (1, 1, -np.inf), (2, 4, np.inf)]  # (row, col, non-finite value)
COLS = [f"s{j}" for j in range(BASE.shape[1])]


def _frame(m: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({"date": DATES, **{c: m[:, j] for j, c in enumerate(COLS)}})


def _with(fill_inf: bool) -> pl.DataFrame:
    m = BASE.copy()
    for i, j, v in HOLES:
        m[i, j] = v if fill_inf else np.nan
    return _frame(m)


GROUP = pl.DataFrame({"date": DATES, **{c: [g] * len(DATES) for c, g in zip(COLS, (1, 1, 1, 2, 2, 2), strict=True)}})
WEIGHT = _frame(np.ones_like(BASE))

OPS = {
    "rank": op.rank,
    "zscore": op.zscore,
    "scale": op.scale,
    "scale_longshort": lambda x: op.scale(x.with_columns(pl.col(COLS) - 4.0), longscale=2.0, shortscale=1.0),
    "normalize": lambda x: op.normalize(x, useStd=True, limit=1.5),
    "quantile": op.quantile,
    "winsorize": lambda x: op.winsorize(x, std=1.0),
    "bucket": lambda x: op.bucket(x, "0,10,2"),
    "group_neutralize": lambda x: op.group_neutralize(x, GROUP),
    "group_zscore": lambda x: op.group_zscore(x, GROUP),
    "group_scale": lambda x: op.group_scale(x, GROUP),
    "group_rank": lambda x: op.group_rank(x, GROUP),
    "group_mean": lambda x: op.group_mean(x, WEIGHT, GROUP),
    "group_backfill": lambda x: op.group_backfill(x, GROUP, 2),
}
MISSING_STAYS_MISSING = set(OPS) - {"group_mean", "group_backfill"}  # these two fill missing cells by design


def _values(df: pl.DataFrame) -> np.ndarray:
    return df.select(COLS).cast(pl.Float64).fill_null(np.nan).to_numpy()


@pytest.mark.parametrize("name", sorted(OPS))
def test_inf_input_behaves_as_missing(name):
    fn = OPS[name]
    got, want = _values(fn(_with(fill_inf=True))), _values(fn(_with(fill_inf=False)))
    np.testing.assert_allclose(got, want, equal_nan=True, err_msg=name)
    if name in MISSING_STAYS_MISSING:
        assert all(np.isnan(got[i, j]) for i, j, _ in HOLES), name
    assert np.isfinite(got).sum() >= got.size - len(HOLES), name  # the other cells keep finite values


def test_group_mean_inf_weight_is_missing():
    w = BASE.copy() * 0 + 1.0
    w[0, 0] = np.inf
    w_nan = w.copy()
    w_nan[0, 0] = np.nan
    x = _frame(BASE)
    got = _values(op.group_mean(x, _frame(w), GROUP))
    want = _values(op.group_mean(x, _frame(w_nan), GROUP))
    np.testing.assert_allclose(got, want, equal_nan=True)
    assert np.isfinite(got).all()
