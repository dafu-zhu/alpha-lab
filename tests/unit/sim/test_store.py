from datetime import date

import polars as pl
import pytest

from alphalab.build.features_pv1 import write_wide
from alphalab.sim.store import FeatureStore

D = [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 5)]


def _long(field, rows):
    return pl.DataFrame(
        {"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows], field: [r[2] for r in rows]},
        schema={"date": pl.Date, "sec_id": pl.Int64, field: pl.Float64},
    )


def _put(root, field, rows):
    df = _long(field, rows)
    for y in sorted(df["date"].dt.year().unique().to_list()):
        write_wide(df.filter(pl.col("date").dt.year() == y), field, root / "features")


def _universe(root, name, rows):
    df = pl.DataFrame(
        {"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows]},
        schema={"date": pl.Date, "sec_id": pl.Int64},
    )
    for y in sorted(df["date"].dt.year().unique().to_list()):
        p = root / "universe" / name / f"year={y}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.filter(pl.col("date").dt.year() == y).write_parquet(p)


@pytest.fixture
def root(tmp_path):
    cal = tmp_path / "master" / "calendar.parquet"
    cal.parent.mkdir(parents=True)
    pl.DataFrame({"date": D, "source": "x"}).write_parquet(cal)
    _put(tmp_path, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(D) for s in (1, 2) if not (s == 2 and d == D[0])])
    _universe(tmp_path, "top3000", [(d, 1) for d in D] + [(d, 2) for d in D[1:]] + [(D[3], 3)])
    _universe(tmp_path, "top1000", [(d, 1) for d in D])
    return tmp_path


def test_load_spans_years(root):
    df = FeatureStore(root).load("close", D[0], D[3])
    assert df.columns == ["date", "1", "2", "3"]
    assert df["date"].to_list() == D
    assert df["1"].to_list() == [10.0, 11.0, 12.0, 13.0]
    assert df["2"].to_list() == [None, 21.0, 22.0, 23.0]  # absent row -> null


def test_frames_align_columns(root):
    _put(root, "open", [(D[1], 1, 5.0)])
    s = FeatureStore(root)
    a, b = s.load("close", D[1], D[3]), s.load("open", D[1], D[3])
    assert a.columns == b.columns == ["date", "1", "2", "3"] == s.universe("TOP3000", D[1], D[3]).columns
    assert a["date"].to_list() == b["date"].to_list()
    assert b.schema["3"] == pl.Float64 and b["3"].null_count() == 3
    assert s.columns(D[1], D[2]) == ["1", "2"]


def test_universe_mask(root):
    m = FeatureStore(root).universe("TOP1000", D[0], D[3])
    assert m.columns == ["date", "1", "2", "3"]
    assert m.schema["1"] == pl.Boolean
    assert m["1"].to_list() == [True] * 4 and m["2"].to_list() == [False] * 4


def test_unknown_field_raises_keyerror(root):
    s = FeatureStore(root)
    with pytest.raises(KeyError):
        s.load("nope", D[0], D[3])
    assert s.fields() == {"close"}


def test_split_continuity_synthetic(root):
    # 2-for-1 split between D[1] and D[2]: raw close 100 -> 50, adjfactor 2 -> 1, cumfacshr 2 -> 1
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([100.0, 100.0, 50.0, 50.0]))
    _put(root, "adjfactor", rows([2.0, 2.0, 1.0, 1.0]))
    _put(root, "_cumfacshr", rows([2.0, 2.0, 1.0, 1.0]))
    _put(root, "volume", rows([1000.0, 1000.0, 2000.0, 2000.0]))
    _put(root, "returns", rows([0.0, 0.0, 0.0, 0.0]))
    s = FeatureStore(root)
    raw = s.load("close", D[0], D[3])
    assert raw["1"].to_list() == [100.0, 100.0, 50.0, 50.0]
    adj = s.load("close", D[0], D[3], adjust="backadjusted")
    assert adj["1"].to_list() == [50.0] * 4  # raw_t / adjfactor_t * adjfactor_end
    vol = s.load("volume", D[0], D[3], adjust="backadjusted")
    assert vol["1"].to_list() == [2000.0] * 4  # volume * cumfacshr_t / cumfacshr_end
    assert s.load("returns", D[0], D[3], adjust="backadjusted")["1"].to_list() == [0.0] * 4
    assert s.load("adjfactor", D[0], D[3], adjust="backadjusted")["1"].to_list() == [2.0, 2.0, 1.0, 1.0]


def test_end_factor_uses_last_non_null_in_window(root):
    # sec 1 delisted after D[1]: its own last factor (2.0) is the end factor
    _put(root, "close", [(D[0], 1, 100.0), (D[1], 1, 100.0), (D[2], 2, 5.0), (D[3], 2, 5.0)])
    _put(root, "adjfactor", [(D[0], 1, 4.0), (D[1], 1, 2.0), (D[2], 2, 1.0), (D[3], 2, 1.0)])
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [50.0, 100.0, None, None]


def test_bad_adjust_raises(root):
    with pytest.raises(ValueError):
        FeatureStore(root).load("close", D[0], D[3], adjust="x")


def test_null_factor_is_filled_not_dropped(root):
    # factor null mid-window and leading: ffill, then bfill leading; price must survive
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[1], 1, 2.0), (D[3], 1, 2.0)])
    _put(root, "volume", [(d, 1, 10.0) for d in D])
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [100.0] * 4  # factor constant 2.0 after fill -> ratio 1


def test_null_factor_mid_window_changes_ratio(root):
    _put(root, "close", [(d, 1, 100.0) for d in D])
    rows = [(D[0], 1, 4.0), (D[3], 1, 2.0)]  # D[1], D[2] null -> carry 4.0
    _put(root, "adjfactor", rows)
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [50.0, 50.0, 50.0, 100.0]


def test_no_factor_in_window_is_unadjusted(root):
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[0], 2, 3.0)])  # only sec 2 has a factor
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [100.0] * 4


def test_unknown_universe_raises_keyerror(root):
    with pytest.raises(KeyError, match="TOP3000"):
        FeatureStore(root).universe("TOP999", D[0], D[3])
