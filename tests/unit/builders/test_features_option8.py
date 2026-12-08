from __future__ import annotations

import datetime as dt
import io
import os
import subprocess
import sys
from unittest import mock

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from alphalab.build.features_option8 import (
    HV_WINDOWS,
    IV_FIELDS,
    OM_PREFIX,
    SKEW_FIELDS,
    _BKEYS,
    build_features_option8,
    combine_brackets,
    hv_fields,
    iv_fields,
    map_secid,
    optionable,
    pcr_fields,
    skew_brackets,
    skew_fields,
    skew_year,
    spot_prices,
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


def _opt(rows):
    """rows: (secid, date, exdate, cp, strike, iv[, ss_flag]) -> an ``opprcd_slim`` slice (strikes x 1000)."""
    rows = [r if len(r) == 7 else (*r, "0") for r in rows]
    return pl.DataFrame([(float(s), d, e, cp, k * 1000.0, iv, ss) for s, d, e, cp, k, iv, ss in rows],
                        schema=["secid", "date", "exdate", "cp_flag", "strike_price", "impl_volatility", "ss_flag"],
                        orient="row")


def _spot(rows):
    return pl.DataFrame(rows, schema=["secid", "date", "spot"], orient="row")


def _chain(d, e, cp, smile, secid=1):
    return [(secid, d, e, cp, k, iv) for k, iv in smile]


def test_skew_brackets_and_strike_interpolation_with_edge_and_filters():
    d, e = D(2021, 3, 1), D(2021, 3, 31)  # dte 30
    rows = (_chain(d, e, "C", [(85, 0.40), (95, 0.30), (105, 0.26), (115, 0.24)])
            + [(1, d, e, "C", 95, 0.34)]  # a second quote at 95: averaged with 0.30
            + [(1, d, e, "C", 90, 9.0, "1"), (1, d, e, "C", 110, None)]  # non-standard settlement / no IV: dropped
            + _chain(d, e, "P", [(70, 0.50), (80, 0.45)])  # puts: all strikes below both targets
            + _chain(d, d, "C", [(90, 9.0), (110, 9.0)]))  # expiring today (dte 0): dropped
    spot = _spot([(1, d, 100.0)])
    b = skew_brackets(_opt(rows), spot)
    got = {(r["cp_flag"], r["m"], r["side"]): (r["strike"], r["iv"]) for r in b.iter_rows(named=True)}
    assert got[("C", 0.9, "lo")] == (85.0, pytest.approx(0.40)) and got[("C", 0.9, "hi")] == (95.0, pytest.approx(0.32))
    assert got[("C", 1.1, "lo")] == (105.0, pytest.approx(0.26)) and got[("C", 1.1, "hi")] == (115.0, pytest.approx(0.24))
    assert ("P", 0.9, "hi") not in got and got[("P", 1.1, "lo")] == (80.0, pytest.approx(0.45))
    assert set(b["exdate"].to_list()) == {e}
    out = skew_fields(b, spot, tenors=(30,)).row(0, named=True)
    call90, call110 = 0.40 + (0.32 - 0.40) * (90 - 85) / 10, 0.26 + (0.24 - 0.26) * (110 - 105) / 10
    put90 = put110 = 0.45  # nearest strike when every strike lies on one side
    assert out["iv_0.9_30"] == pytest.approx((call90 + put90) / 2)
    assert out["implied_volatility_mean_skew_30"] == pytest.approx((call90 + put90) / 2 - (call110 + put110) / 2)


def test_skew_tenor_interpolation_is_linear_in_days_with_nearest_expiry_at_the_edges():
    d = D(2021, 3, 1)
    e1, e2, e3 = d + dt.timedelta(days=20), d + dt.timedelta(days=50), d + dt.timedelta(days=400)
    rows = []
    for e, lvl in ((e1, 0.2), (e2, 0.3), (e3, 0.5)):
        for cp in ("C", "P"):  # flat smiles: IV(90%) = lvl + 0.1, IV(110%) = lvl
            rows += _chain(d, e, cp, [(90, lvl + 0.1), (110, lvl)])
    spot = _spot([(1, d, 100.0)])
    out = skew_fields(skew_brackets(_opt(rows), spot), spot, tenors=(10, 30, 360, 1080)).row(0, named=True)
    assert out["iv_0.9_10"] == pytest.approx(0.3)  # below the first expiry: the nearest (20 days)
    assert out["iv_0.9_30"] == pytest.approx(0.3 + (0.4 - 0.3) * (30 - 20) / 30)
    assert out["iv_1.1_360"] == pytest.approx(0.3 + (0.5 - 0.3) * (360 - 50) / 350)
    assert out["iv_1.1_1080"] == pytest.approx(0.5)  # beyond the last expiry: the nearest (400 days)
    for n in (10, 30, 360, 1080):
        assert out[f"implied_volatility_mean_skew_{n}"] == pytest.approx(0.1)


def test_skew_mean_needs_both_sides_and_ignores_other_dates():
    d, d2, e = D(2021, 3, 1), D(2021, 3, 2), D(2021, 4, 1)
    rows = (_chain(d, e, "C", [(90, 0.3), (110, 0.2)]) + _chain(d, e, "P", [(90, 0.35), (110, 0.25)])
            + _chain(d, e, "C", [(90, 0.3), (110, 0.2)], secid=2))  # secid 2: calls only
    spot = _spot([(1, d, 100.0), (2, d, 100.0), (1, d2, 100.0)])
    one = skew_fields(skew_brackets(_opt(rows), spot), spot, tenors=(30,))
    later = _chain(d2, e, "C", [(90, 0.9), (110, 0.1)]) + _chain(d2, e, "P", [(90, 0.9), (110, 0.1)])
    two = skew_fields(skew_brackets(_opt(rows + later), spot), spot, tenors=(30,))
    r = {(x["secid"], x["date"]): x["implied_volatility_mean_skew_30"] for x in two.iter_rows(named=True)}
    assert r[(1, d)] == pytest.approx(0.1) and r[(2, d)] is None and r[(1, d2)] == pytest.approx(0.8)
    assert two.filter(pl.col("date") == d).equals(one)  # point in time: a later day's quotes change nothing before it


def test_combined_brackets_of_split_slices_equal_the_whole():
    d, e1, e2 = D(2021, 3, 1), D(2021, 3, 19), D(2021, 4, 16)
    rng = np.random.default_rng(1)
    rows = [(s, d, e, cp, float(k), float(rng.uniform(0.2, 0.6)))
            for s in (1, 2) for e in (e1, e2) for cp in ("C", "P") for k in range(70, 135, 5)]
    rows += [(1, d, e1, "C", 90.0, 0.9), (1, d, e1, "C", 90.0, 0.1)]  # a strike quoted several times
    order = rng.permutation(len(rows))
    spot = _spot([(1, d, 101.0), (2, d, 97.5)])
    whole = skew_brackets(_opt(rows), spot)
    parts = [skew_brackets(_opt([rows[i] for i in idx]), spot) for idx in np.array_split(order, 3)]
    split = combine_brackets(pl.concat(parts))
    key = ["secid", "date", "exdate", "cp_flag", "m", "side"]
    assert_frame_equal(split.sort(key), whole.sort(key))
    a = skew_fields(split, spot).sort("secid")
    assert a.height == 2 and a["implied_volatility_mean_skew_30"].null_count() == 0


def test_combined_brackets_average_a_strike_quoted_in_several_slices_by_quote_count():
    d, e = D(2021, 3, 1), D(2021, 3, 31)
    spot = _spot([(1, d, 100.0)])
    s1 = [(1, d, e, "C", 95, 0.30), (1, d, e, "C", 95, 0.30), (1, d, e, "C", 85, 0.50)]
    s2 = [(1, d, e, "C", 95, 0.60)]  # the same winning strike, in another part of the archive
    whole = skew_brackets(_opt(s1 + s2), spot)
    split = combine_brackets(pl.concat([skew_brackets(_opt(s1), spot), skew_brackets(_opt(s2), spot)]))
    key = ["secid", "date", "exdate", "cp_flag", "m", "side"]
    assert_frame_equal(split.sort(key), whole.sort(key))
    got = {(r["m"], r["side"]): (r["strike"], r["iv"], r["n"]) for r in split.iter_rows(named=True)}
    assert got[(0.9, "hi")] == (95.0, pytest.approx(0.40), 3)  # all three quotes, not the winning slice's two
    assert got[(0.9, "lo")] == (85.0, pytest.approx(0.50), 1)


def test_non_finite_implied_volatility_strike_and_close_are_dropped():
    d, e = D(2021, 3, 1), D(2021, 3, 31)
    nan, inf = float("nan"), float("inf")
    closes = pl.DataFrame([(1.0, d, -7.5), (2.0, d, nan), (3.0, d, inf), (4.0, d, 0.0)],
                          schema=["secid", "date", "close"], orient="row")
    assert spot_prices(closes).rows() == [(1, d, 7.5)]  # |close|; NaN, inf and 0 are not prices
    e2 = D(2021, 4, 30)
    rows = (_chain(d, e, "C", [(85, 0.40), (95, nan), (105, inf), (115, 0.24)])
            + [(1, d, e, "C", inf, 0.30)]  # a non-finite strike
            + _chain(d, e, "P", [(85, 0.45), (115, 0.30)])
            + _chain(d, e2, "C", [(0, 0.90), (-5, 0.80), (120, 0.30)]))  # strikes 0 and -5 are not strikes
    b = skew_brackets(_opt(rows), _spot([(1, d, 100.0)]))
    got = {(r["exdate"], r["cp_flag"], r["m"], r["side"]): r["strike"] for r in b.iter_rows(named=True)}
    assert got[(e, "C", 0.9, "hi")] == 115.0 and got[(e, "C", 1.1, "lo")] == 85.0  # 95, 105 and inf are gone
    assert (e2, "C", 0.9, "lo") not in got and got[(e2, "C", 0.9, "hi")] == 120.0  # no strike at or below 90 left
    assert b["iv"].is_finite().all() and (b["strike"] > 0).all()


def test_a_part_cut_into_row_slices_gives_the_whole_part_brackets():
    d, e1, e2 = D(2021, 3, 1), D(2021, 3, 19), D(2021, 4, 16)
    rng = np.random.default_rng(3)
    # every strike quoted twice, in adjacent rows, so odd slice sizes cut a strike's quotes across slices
    rows = [(s, d, e, cp, float(k), float(rng.uniform(0.2, 0.6)))
            for s in (1, 2, 3) for e in (e1, e2) for cp in ("C", "P") for k in range(70, 135, 5) for _ in range(2)]
    opt, spot = _opt(rows), _spot([(1, d, 101.0), (2, d, 97.5), (3, d, 100.0)])
    whole = skew_brackets(opt, spot).sort(_BKEYS)
    for chunk in (1, 3, 7, 50, opt.height - 1, opt.height):
        slices = [skew_brackets(opt.slice(r0, chunk), spot) for r0 in range(0, opt.height, chunk)]
        assert_frame_equal(combine_brackets(pl.concat(slices)).sort(_BKEYS), whole)


class _Key:
    def __init__(self, key: str, size: int, etag: str):
        self.key, self.size, self.etag = key, size, etag


class _BytesLake:
    """In-memory lake: ``list_keys`` / ``get_bytes`` / ``get_range`` over parquet blobs (ranged reads are logged)."""

    def __init__(self, frames: dict[str, pl.DataFrame], row_group_size: int | None = None):
        self.blobs = {}
        self.ranges: list[tuple[str, int, int]] = []
        for k, df in frames.items():
            buf = io.BytesIO()
            df.write_parquet(buf, row_group_size=row_group_size)
            self.blobs[k] = buf.getvalue()

    def list_keys(self, prefix: str) -> list[_Key]:
        return [_Key(k, len(self.blobs[k]), f"v-{k}") for k in sorted(self.blobs) if k.startswith(prefix)]

    def get_bytes(self, key: str) -> bytes:
        return self.blobs[key]

    def get_range(self, key: str, start: int, end: int, etag: str) -> bytes:
        assert etag == f"v-{key}"  # every ranged read is pinned to the listed version
        self.ranges.append((key, start, end))
        return self.blobs[key][start:end]


def _year_lake():
    """A 2021 archive in two parts sharing a basename, a close repeated across ``secprd`` parts, its id_map, and the
    skew fields computed from all rows at once."""
    d, e1, e2 = D(2021, 3, 1), D(2021, 3, 19), D(2021, 4, 16)
    rng = np.random.default_rng(7)
    rows = [(s, d, e, cp, float(k), float(rng.uniform(0.2, 0.6)))
            for s in (1, 2) for e in (e1, e2) for cp in ("C", "P") for k in range(70, 135, 5)]
    half = len(rows) // 2
    closes = pl.DataFrame([(1.0, d, 101.0), (2.0, d, -97.5)], schema=["secid", "date", "close"], orient="row")
    slim = f"{OM_PREFIX}opprcd_slim2021/"
    lake = _BytesLake({
        slim + "a/part-0000.parquet": _opt(rows[:half]),  # two parts with one basename
        slim + "b/part-0000.parquet": _opt(rows[half:]),
        f"{OM_PREFIX}secprd2021/part-0000.parquet": closes,
        f"{OM_PREFIX}secprd2021/part-0001.parquet": closes.head(1),  # secid 1's close again, in another part
    })
    id_map = pl.DataFrame({"sec_id": [10, 20], "id_type": ["om_secid"] * 2, "id_value": ["1", "2"],
                           "valid_from": [D(2000, 1, 1)] * 2, "valid_to": [None, None]},
                          schema_overrides={"valid_to": pl.Date})
    spot = _spot([(1, d, 101.0), (2, d, 97.5)])
    want = map_secid(skew_fields(skew_brackets(_opt(rows), spot), spot), id_map).sort("date", "sec_id")
    return lake, id_map, want


def test_skew_year_streams_parts_sharing_a_basename_and_a_close_repeated_across_parts():
    lake, id_map, want = _year_lake()
    got = skew_year(lake, 2021, id_map, workers=2)
    assert got.height == 2 and got[SKEW_FIELDS[0]].null_count() == 0
    assert_frame_equal(got.select(want.columns), want)
    assert skew_year(lake, 2022, id_map) is None  # no archive for the year


@pytest.mark.parametrize("workers,chunk_rows,buckets", [(1, 1, 1), (2, 7, 3), (3, 40, 16), (1, 10 ** 6, 5)])
def test_skew_year_memory_settings_do_not_change_values(workers, chunk_rows, buckets):
    lake, id_map, want = _year_lake()
    got = skew_year(lake, 2021, id_map, workers=workers, chunk_rows=chunk_rows, buckets=buckets)
    assert_frame_equal(got.select(want.columns), want)


def test_skew_year_rejects_a_non_positive_memory_setting():
    lake, id_map, _ = _year_lake()
    with pytest.raises(ValueError, match="must be >= 1"):
        skew_year(lake, 2021, id_map, chunk_rows=0)


def test_cli_passes_the_skew_memory_settings_to_option8_only():
    from alphalab import cli

    with mock.patch("alphalab.build.features_option8.build_features_option8", return_value=[]) as build,          mock.patch("alphalab.lake.client.LakeClient.from_env", return_value="client"),          mock.patch.object(cli, "_tidy_cache"):
        cli._run_subcommand(["build", "features", "--dataset", "option8", "--years", "2021",
                             "--workers", "1", "--skew-buckets", "32", "--skew-chunk-rows", "500000"])
        build.assert_called_once_with("client", range(2021, 2022), None, workers=1, skew_buckets=32,
                                      skew_chunk_rows=500000)
        build.reset_mock()
        cli._run_subcommand(["build", "features", "--dataset", "option8", "--years", "2021"])
        build.assert_called_once_with("client", range(2021, 2022), None)  # the module defaults apply
    with pytest.raises(SystemExit):
        cli._run_subcommand(["build", "features", "--dataset", "pv1", "--workers", "1"])


@pytest.mark.parametrize("bad", [{"workers": 0}, {"skew_buckets": 0}, {"skew_chunk_rows": 0}])
def test_build_rejects_a_non_positive_memory_setting_before_reading_anything(bad):
    client = mock.Mock()
    with pytest.raises(ValueError, match="must be >= 1"):  # even when no skew field is asked for
        build_features_option8(client, range(2021, 2022), {IV_FIELDS[0]}, **bad)
    client.mirror.assert_not_called()


@pytest.mark.parametrize("shell,dotenv,want", [
    (None, None, None),  # the CLI default
    (None, "background_thread:false", "background_thread:false"),  # .env can set it
    ("dirty_decay_ms:5", "background_thread:false", "dirty_decay_ms:5"),  # a shell or systemd value beats .env
])
def test_cli_sets_the_allocator_option_before_polars_loads(tmp_path, shell, dotenv, want):
    # jemalloc reads _RJEM_MALLOC_CONF once, when polars loads: the CLI module must set it without importing polars.
    # Under ``python -c`` load_dotenv looks for .env from the working directory, so tmp_path stands in for the repo.
    env = {k: v for k, v in os.environ.items() if k != "_RJEM_MALLOC_CONF"}
    if shell is not None:
        env["_RJEM_MALLOC_CONF"] = shell
    if dotenv is not None:
        (tmp_path / ".env").write_text(f"_RJEM_MALLOC_CONF={dotenv}\n")
    code = "import os, sys; import alphalab.cli; print('polars' in sys.modules, os.environ['_RJEM_MALLOC_CONF'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env,
                         cwd=tmp_path).stdout.split()
    assert out[0] == "False"
    if want is None:  # muzzy_decay_ms:0 turns off polars' default of keeping freed memory forever; a short dirty
        # decay lets freed pages be reused for about a second instead of faulting in fresh ones (ENG-516)
        assert {"dirty_decay_ms:1000", "muzzy_decay_ms:0"} <= set(out[1].split(","))
    else:
        assert out[1] == want
