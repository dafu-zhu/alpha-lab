from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from alphalab.build.features_option9 import at_tenor, forward_fields, per_expiry

D = dt.date(2022, 3, 1)


def _agg(rows):
    return pl.DataFrame(rows, schema=["sec_id", "date", "exdate", "cp_flag", "oi", "vol", "oi_quoted",
                                      "oi_x_strike_plus_mid", "oi_x_strike_minus_mid"], orient="row")


def test_per_expiry_ratios_and_breakevens():
    e = per_expiry(_agg([
        (1, D, D + dt.timedelta(days=30), "C", 100.0, 10.0, 100.0, 100.0 * 55.0, 0.0),
        (1, D, D + dt.timedelta(days=30), "P", 50.0, 20.0, 50.0, 0.0, 50.0 * 45.0),
        (1, D, D + dt.timedelta(days=60), "C", 0.0, 0.0, 0.0, 0.0, 0.0),  # no call OI -> ratio null
        (1, D, D, "C", 9.0, 9.0, 9.0, 9.0, 9.0),  # expiring today: dropped
    ])).sort("dte")
    r = e.row(0, named=True)
    assert r["dte"] == 30 and r["pcr_oi"] == pytest.approx(0.5) and r["pcr_vol"] == pytest.approx(2.0)
    assert r["call_breakeven"] == pytest.approx(55.0) and r["put_breakeven"] == pytest.approx(45.0)
    assert r["option_breakeven"] == pytest.approx((5500 + 2250) / 150)
    assert e.row(1, named=True)["pcr_oi"] is None and e.height == 2


def test_at_tenor_interpolates_between_bracketing_expiries_and_falls_back_to_one_side():
    e = pl.DataFrame({"sec_id": [1, 1, 2], "date": [D] * 3, "dte": [20, 40, 50], "pcr_oi": [1.0, 2.0, 3.0]})
    t = {r["sec_id"]: r["pcr_oi_30"] for r in at_tenor(e, 30, ("pcr_oi",)).iter_rows(named=True)}
    assert t[1] == pytest.approx(1.5) and t[2] == pytest.approx(3.0)  # sec 2: only an expiry beyond 30 days


def test_forward_fields_tenor_map():
    std = pl.DataFrame({"sec_id": [1] * 4, "date": [D] * 4, "days": [10.0, 30.0, 122.0, 730.0], "cp_flag": ["C"] * 4,
                        "forward_price": [100.0, 102.0, 105.0, 110.0]})
    r = forward_fields(std).row(0, named=True)
    assert r["forward_price_120"] == 105.0 and r["forward_price_20"] == pytest.approx(101.0) and r["forward_price_1080"] == 110.0
