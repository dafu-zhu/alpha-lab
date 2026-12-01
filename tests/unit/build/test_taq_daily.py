import datetime as dt

import pyarrow as pa
import pytest

from alphalab.build.taq_daily import aggregate_day, years_to_build

D = dt.date(2015, 6, 1)


def bars(rows):
    """rows: (root, suffix, mod, n, vol, dv, o, c)"""
    cols = list(zip(*rows))
    return pa.table({
        "sym_root": pa.array(cols[0], pa.string()), "sym_suffix": pa.array(cols[1], pa.string()),
        "mod": pa.array(cols[2], pa.int16()), "n": pa.array(cols[3], pa.int32()),
        "vol": pa.array(cols[4], pa.int64()), "dv": pa.array(cols[5], pa.float64()),
        "lo": pa.array([min(a, b) for a, b in zip(cols[6], cols[7])], pa.float64()),
        "hi": pa.array([max(a, b) for a, b in zip(cols[6], cols[7])], pa.float64()),
        "o": pa.array(cols[6], pa.float64()), "c": pa.array(cols[7], pa.float64()),
        "date": pa.array([D] * len(rows), pa.date32()),
    })


def one(t, root="AAA"):
    return next(r for r in t.to_pylist() if r["sym_root"] == root)


def test_rth_bounds():
    t = aggregate_day(bars([("AAA", None, m, 1, 10, 100.0, 1.0, 1.0) for m in (569, 570, 959, 960)]))
    r = one(t)
    assert (r["vol_all"], r["n_all"], r["dv_all"]) == (40, 4, 400.0)
    assert (r["vol_rth"], r["n_rth"], r["dv_rth"]) == (20, 2, 200.0)
    assert t.column_names == ["date", "sym_root", "sym_suffix", "vol_all", "dv_all", "n_all", "vol_rth", "dv_rth",
                              "n_rth", "open_rth", "close_rth", "vwap_rth", "vwap_all"]
    assert r["date"] == D


def test_vwap():
    r = one(aggregate_day(bars([("AAA", None, 600, 1, 100, 1000.0, 10.0, 10.0),
                                ("AAA", None, 601, 1, 300, 3300.0, 11.0, 11.0)])))
    assert r["vwap_rth"] == pytest.approx(10.75)
    assert r["vwap_all"] == pytest.approx(10.75)


def test_open_close_rth_order():
    # unsorted input; premarket (500) and after-hours (1000) bars must not set open/close
    r = one(aggregate_day(bars([("AAA", None, 700, 1, 1, 1.0, 5.0, 6.0), ("AAA", None, 500, 1, 1, 1.0, 1.0, 2.0),
                                ("AAA", None, 570, 1, 1, 1.0, 3.0, 4.0), ("AAA", None, 959, 1, 1, 1.0, 7.0, 8.0),
                                ("AAA", None, 1000, 1, 1, 1.0, 9.0, 9.5)])))
    assert r["open_rth"] == 3.0
    assert r["close_rth"] == 8.0


def test_symbol_without_rth_trades_has_null_rth():
    t = aggregate_day(bars([("AAA", None, 600, 1, 10, 100.0, 1.0, 1.0), ("BBB", "A", 500, 2, 20, 200.0, 2.0, 2.0)]))
    r = one(t, "BBB")
    assert r["sym_suffix"] == "A"
    assert r["vol_all"] == 20 and r["vwap_all"] == 10.0
    for k in ("vol_rth", "dv_rth", "n_rth", "open_rth", "close_rth", "vwap_rth"):
        assert r[k] is None
    assert one(t)["sym_suffix"] is None and one(t)["vol_rth"] == 10


def test_suffix_separates_groups():
    t = aggregate_day(bars([("AAA", None, 600, 1, 10, 100.0, 1.0, 1.0), ("AAA", "A", 600, 1, 5, 50.0, 1.0, 1.0)]))
    assert t.num_rows == 2


def test_years_to_build():
    d = lambda y, m: dt.date(y, m, 2)  # noqa: E731
    taq = {2015: {d(2015, 1), d(2015, 2)}, 2016: {d(2016, 1)}, 2017: {d(2017, 1)}, 2018: set()}
    recorded = {2015: {d(2015, 1), d(2015, 2)}, 2016: set(), 2018: {d(2018, 1)}}
    # 2015 identical -> skip; 2016 differs; 2017 missing manifest -> build; 2018 no TAQ dates -> skip
    assert years_to_build(taq, recorded) == [2016, 2017]
    assert years_to_build({2015: {d(2015, 1), d(2015, 2), d(2015, 3)}}, {2015: {d(2015, 1), d(2015, 2)}}) == [2015]


def test_zero_volume_gives_null_vwap_not_nan():
    r = one(aggregate_day(bars([("AAA", None, 600, 1, 0, 0.0, 1.0, 1.0), ("AAA", None, 500, 1, 0, 5.0, 1.0, 1.0)])))
    assert r["vol_rth"] == 0 and r["vol_all"] == 0
    assert r["vwap_rth"] is None and r["vwap_all"] is None
