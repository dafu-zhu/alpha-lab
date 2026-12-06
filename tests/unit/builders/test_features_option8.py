from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from alphalab.build.features_option8 import (
    HV_WINDOWS,
    IV_FIELDS,
    hv_fields,
    iv_fields,
    map_secid,
    optionable,
    pcr_fields,
)

D = dt.date


def test_map_secid_is_point_in_time_and_keeps_the_lower_secid():
    id_map = pl.DataFrame({
        "sec_id": [1, 2, 1], "id_type": ["om_secid"] * 3, "id_value": ["100", "100", "90"],
        "valid_from": [D(2020, 1, 1), D(2021, 1, 1), D(2020, 1, 1)],
        "valid_to": [D(2020, 12, 31), None, None],
    })
    df = pl.DataFrame({"secid": [100.0, 100.0, 90.0, 77.0], "date": [D(2020, 6, 1), D(2021, 6, 1), D(2020, 6, 1), D(2020, 6, 1)],
                       "v": [1.0, 2.0, 3.0, 4.0]})
    out = map_secid(df, id_map).sort("sec_id", "date")
    # 2020-06-01: secids 90 and 100 both reach sec_id 1 -> the lower (90) wins; 2021: secid 100 is sec_id 2; 77 unlinked
    assert out.select("sec_id", "date", "v").rows() == [(1, D(2020, 6, 1), 3.0), (2, D(2021, 6, 1), 2.0)]


def _std(rows):
    return pl.DataFrame(rows, schema=["sec_id", "date", "days", "cp_flag", "impl_volatility"], orient="row")


def test_iv_fields_tenor_map_flat_fill_interpolation_and_mean():
    d = D(2022, 3, 1)
    rows = [(1, d, float(days), cp, iv) for cp, base in (("C", 0.2), ("P", 0.3))
            for days, iv in ((10, base), (30, base + 0.1), (60, base + 0.2), (91, base + 0.3), (122, base + 0.4),
                             (152, base + 0.5), (182, base + 0.6))]  # no LEAPS: 273+ missing
    out = iv_fields(_std(rows))
    assert set(IV_FIELDS) <= set(out.columns)
    r = out.row(0, named=True)
    assert r["implied_volatility_call_90"] == pytest.approx(0.5)
    assert r["implied_volatility_call_270"] == pytest.approx(0.8)  # flat from 182
    assert r["implied_volatility_call_1080"] == pytest.approx(0.8)
    assert r["implied_volatility_call_20"] == pytest.approx(np.sqrt((0.2 ** 2 * 10 + 0.3 ** 2 * 30) / 40))
    assert r["implied_volatility_mean_30"] == pytest.approx((0.3 + 0.4) / 2)


def test_iv_mean_needs_both_sides():
    d = D(2022, 3, 1)
    out = iv_fields(_std([(1, d, 30.0, "C", 0.25)]))
    r = out.row(0, named=True)
    assert r["implied_volatility_call_30"] == pytest.approx(0.25)
    assert r["implied_volatility_put_30"] is None and r["implied_volatility_mean_30"] is None


def test_pcr_null_without_calls_zero_without_puts():
    d = D(2022, 3, 1)
    opv = pl.DataFrame({
        "sec_id": [1, 1, 2, 3, 3], "date": [d] * 5, "cp_flag": ["C", "P", "C", "C", "P"],
        "volume": [10.0, 5.0, 4.0, 0.0, 3.0], "open_interest": [100.0, 50.0, 40.0, 20.0, 10.0],
    })
    out = {r["sec_id"]: r for r in pcr_fields(opv).iter_rows(named=True)}
    assert out[1]["pcr_oi_all"] == pytest.approx(0.5) and out[1]["pcr_vol_all"] == pytest.approx(0.5)
    assert out[2]["pcr_oi_all"] == 0.0 and out[2]["pcr_vol_all"] == 0.0  # calls, no puts
    assert out[3]["pcr_vol_all"] is None and out[3]["pcr_oi_all"] == pytest.approx(0.5)  # zero call volume


def test_hv_fields_calendar_window_matches_direct_std_and_parkinson():
    dates = [D(2022, 1, 3) + dt.timedelta(days=i) for i in range(60)]
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.02, (60, 2))
    high, low = np.full((60, 2), 11.0), np.full((60, 2), 10.0)
    rows = np.arange(40, 60)
    out = hv_fields(dates, ret, high, low, rows, windows=(10,))
    i = 50  # window (d - 10 days, d] = rows 41..50 (one row per calendar day here)
    want = np.std(np.log1p(ret[41:51, 0]), ddof=1) * np.sqrt(252)
    assert out["historical_volatility_10"][i - 40, 0] == pytest.approx(want)
    assert out["parkinson_volatility_10"][i - 40, 0] == pytest.approx(np.sqrt(np.log(1.1) ** 2 / (4 * np.log(2)) * 252))
    assert set(f"historical_volatility_{w}" for w in HV_WINDOWS) >= {"historical_volatility_10"}


def test_hv_null_while_window_reaches_before_history_or_too_few_sessions():
    dates = [D(2022, 1, 3) + dt.timedelta(days=i) for i in range(30)]
    ret = np.full((30, 1), 0.01)
    ret[20:29, 0] = np.nan  # 9 of the 10 sessions of the last window missing
    out = hv_fields(dates, ret, np.full((30, 1), 2.0), np.full((30, 1), 1.0), np.arange(30), windows=(10,))
    hv = out["historical_volatility_10"][:, 0]
    assert np.isnan(hv[:10]).all()  # (d - 10, d] starts before the first row
    assert np.isnan(hv[28])  # 1 valid session < 5 needed
    assert hv[15] == pytest.approx(0.0, abs=1e-6)  # constant returns (cumulative-sum rounding only)


def test_optionable_window_and_carry_after_last_opvold_date():
    dates = [D(2022, 1, 1) + dt.timedelta(days=i) for i in range(100)]
    seen = pl.DataFrame({"sec_id": [1, 2], "date": [D(2022, 1, 10), D(2022, 2, 20)]})
    m = optionable(dates, [1, 2], seen)
    i = {d: k for k, d in enumerate(dates)}
    assert m[i[D(2022, 1, 10)], 0] and m[i[D(2022, 2, 8)], 0] and not m[i[D(2022, 2, 9)], 0]
    assert not m[i[D(2022, 2, 19)], 1] and m[i[D(2022, 2, 20)], 1]
    assert m[i[D(2022, 4, 10)], 1]  # after the last opvold date (2022-02-20): carried
    assert not m[i[D(2022, 4, 10)], 0]
