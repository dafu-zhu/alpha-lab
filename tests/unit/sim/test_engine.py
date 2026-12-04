"""simulate() on a 4-stock × 6-session synthetic store; expected numbers are computed by hand in the comments."""

from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest

from alphalab.sim.engine import SimResult, simulate
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

D = [date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6), date(2021, 1, 7), date(2021, 1, 8), date(2021, 1, 11)]
SECS = (1, 2, 3, 4)
B = 100.0
CONV = Conventions(booksize=B, excluded_windows=())
N = None
ALT = [[1, -1, N, N], [1, 1, N, N]] * 3  # sec2 alternates sign -> weights [50,-50] on even days, [50,50] on odd
ALT_RET = [[0.01, 0.02, 0.5, N]] * 3 + [[0.01, N, 0.5, N]] + [[0.01, 0.02, 0.5, N]] * 2  # sec2 return null on D[3]
RAMP = [[k + 1, 1, N, N] for k in range(6)]  # sec1 = 1..6, sec2 = 1


def S(**kw) -> SimSettings:
    base = dict(startDate="2021-01-04", endDate="2021-01-11", delay=0, truncation=1.0, neutralization="NONE")
    return SimSettings(**{**base, **kw})


@pytest.fixture
def make(tmp_path):
    def build(fields: dict, universe=None, dtypes=None) -> FeatureStore:
        write_calendar(tmp_path, D)
        fields = {"returns": [[0.0] * 4] * 6, **fields}
        for name, mat in fields.items():
            put_matrix(tmp_path, name, D, mat, SECS, (dtypes or {}).get(name, pl.Float64))
        for name, rows in {"top3000": [(d, s) for d in D for s in SECS], **(universe or {})}.items():
            put_universe(tmp_path, name, rows)
        return FeatureStore(tmp_path)

    return build


def W(res: SimResult, i: int) -> list[float]:
    return list(res.weights.row(i)[1:])


def approx(x, tol=1e-9):
    return pytest.approx(x, abs=tol)


def test_market_neutral_sums_zero(make):
    store = make({"sig": [[1, 2, 3, 4], [1, N, 3, 5], [4, 3, 2, 1]] + [[1, 2, 3, 4]] * 3})
    res = simulate("sig", S(neutralization="MARKET"), store, CONV)
    assert res.dates == D and res.weights.columns == ["date", "1", "2", "3", "4"]
    assert res.weights["date"].to_list() == D and res.settings.neutralization == "MARKET" and res.conventions == CONV
    assert W(res, 0) == approx([-37.5, -12.5, 12.5, 37.5])  # x - 2.5 = [-1.5,-.5,.5,1.5], Σ|.| = 4
    assert W(res, 1) == approx([-50, 0, 0, 50])  # mean of non-null (1,3,5) = 3 -> [-2, null, 0, 2]
    assert W(res, 2) == approx([37.5, 12.5, -12.5, -37.5])
    assert res.weights.drop("date").sum_horizontal().to_list() == approx([0.0] * 6)
    assert res.long_count.to_list()[:2] == [2, 1] and res.short_count.to_list()[:2] == [2, 1]


def test_scale_to_booksize(make):
    store = make({"sig": [[1, -3, 2, N], [N] * 4, [0, 0, 0, 0]] + [[1, 1, 1, 1]] * 3})
    res = simulate("sig", S(), store, Conventions(excluded_windows=()))  # default book $20M
    assert W(res, 0) == approx([20e6 / 6, -10e6, 20e6 / 3, 0.0], 1e-6)
    assert W(res, 1) == [0.0] * 4  # all null -> 0
    assert W(res, 2) == [0.0] * 4  # all zero -> 0
    assert W(res, 3) == approx([5e6] * 4, 1e-6)
    gross = res.weights.drop("date").select(pl.all().abs()).sum_horizontal().to_list()
    assert gross == approx([20e6, 0, 0, 20e6, 20e6, 20e6], 1e-6)


def test_truncation_caps_weights(make):
    store = make({"sig": [[1, 1, 1, 7]] * 6})  # scaled [10,10,10,70]
    res = simulate("sig", S(truncation=0.4), store, CONV)  # cap 40: clip+rescale converges to 3a + 40 = 100
    w = res.weights.drop("date").to_numpy()
    assert W(res, 0) == approx([20, 20, 20, 40], 1e-6)
    assert np.abs(w).max() <= 40 + 1e-9 and np.abs(w).sum(1) == approx([B] * 6)
    once = simulate("sig", S(truncation=0.4), store, replace(CONV, truncation_mode="clip_once"))
    assert W(once, 0) == approx([10, 10, 10, 40])  # clipped, not rescaled
    off = simulate("sig", S(truncation=0.0), store, CONV)
    assert W(off, 0) == approx([10, 10, 10, 70])  # truncation 0 = off


PRE = replace(CONV, truncation_mode="clip_once_pre_neutralize")


def test_pre_neutralize_truncation_clips_once_then_rescales(make):
    store = make({"sig": [[1, 1, 1, 7]] * 5 + [[5, N, N, N]]})
    res = simulate("sig", S(truncation=0.4), store, PRE)
    # scaled [10,10,10,70] -> clipped at 40 -> [10,10,10,40], Σ 70 -> rescaled to the book: the cap is not kept
    assert W(res, 0) == approx([100 / 7, 100 / 7, 100 / 7, 400 / 7])
    assert W(res, 5) == approx([100, 0, 0, 0])  # a lone name takes the whole book (BRAIN)


def test_pre_neutralize_truncation_clips_before_market_neutralizing(make):
    store = make({"sig": [[1, 2, 3, 10]] * 5 + [[2, N, 1, 1]]})
    res = simulate("sig", S(truncation=0.4, neutralization="MARKET"), store, PRE)
    # scaled [6.25,12.5,18.75,62.5] -> clipped [6.25,12.5,18.75,40] -> minus mean 19.375 ->
    # [-13.125,-6.875,-0.625,20.625], Σ|.| 41.25 -> × 100/41.25
    assert W(res, 0) == approx([-1312.5 / 41.25, -687.5 / 41.25, -62.5 / 41.25, 50.0])
    assert W(res, 5) == approx([50, 0, -25, -25])  # a null stays unpositioned and out of the mean
    assert res.weights.drop("date").sum_horizontal().to_list() == approx([0.0] * 6)


def test_pre_neutralize_truncation_needs_decay_before_neutralize(make):
    store = make({"sig": RAMP})
    with pytest.raises(ValueError, match="decay_stage"):
        simulate("sig", S(decay=2), store, replace(PRE, decay_stage="after_neutralize"))


def test_vwap_execution_marks_todays_trades_to_close(make):
    # weights [50,50] on day 0, [25,75] from day 1 on; returns 0, so only the execution term moves the PnL
    store = make({"sig": [[1, 1, N, N]] + [[1, 3, N, N]] * 5, "close": [[10, 10, N, N]] * 6,
                  "vwap": [[N] * 4] + [[8, 12.5, N, N]] * 5})
    s = S()
    assert simulate("sig", s, store, replace(CONV, pnl_lag=1)).pnl["pnl"].to_list() == approx([0.0] * 6)
    res = simulate("sig", s, store, replace(CONV, pnl_lag=1, execution="vwap"))
    # day 1 trades -25 of sec1 at 8 and +25 of sec2 at 12.5, marked to close 10: -25*(10/8-1) + 25*(10/12.5-1)
    assert res.pnl["pnl"].to_list() == approx([0.0, -11.25, 0.0, 0.0, 0.0, 0.0])  # day 0: null vwap -> at close


def test_vwap_execution_adds_to_held_pnl(make):
    store = make({"sig": [[1, 1, N, N]] + [[1, 3, N, N]] * 5, "close": [[10, 10, N, N]] * 6,
                  "vwap": [[N] * 4] + [[8, 12.5, N, N]] * 5, "returns": [[0.1, 0.0, N, N]] * 6})
    res = simulate("sig", S(), store, replace(CONV, pnl_lag=1, execution="vwap"))
    # day 1: held [50,50] earns 50*0.1 = 5, plus the -11.25 execution term; day 2: held [25,75] earns 2.5
    assert res.pnl["pnl"].to_list()[:3] == approx([0.0, 5 - 11.25, 2.5])


def test_vwap_execution_needs_pnl_lag_1(make):
    store = make({"sig": RAMP})
    with pytest.raises(ValueError, match="execution"):
        simulate("sig", S(), store, replace(CONV, pnl_lag=0, execution="vwap"))


def test_unknown_field_raises_before_constant_handling(make):
    store = make({"close": [[1, 2, 3, 4]] * 6})
    with pytest.raises(KeyError, match="operating_income"):
        simulate("rank(operating_income / close)", S(), store, CONV)
    with pytest.raises(KeyError, match="assets"):
        simulate("rank(assets)", S(), store, CONV)  # no known field at all: still not a constant


def test_constant_expression_weights_every_member(make):
    store = make({"close": [[1, N, 3, 4]] * 6}, universe={"top3000": [(d, s) for d in D for s in (1, 2, 3)]})
    res = simulate("1", S(), store, CONV)
    assert res.weights.columns == ["date", "1", "2", "3"]  # window columns are the universe's
    assert W(res, 0) == approx([100 / 3] * 3)  # every member gets the constant, also sec 2 with no close


def test_truncation_unreachable_cap_stays_clipped(make):
    # 4 names < 1/0.1: cap 10 can never sum to 100 -> stop after 50 iterations, leave clipped (Σ|w| = 40 < book)
    store = make({"sig": [[1, 2, 3, 4]] * 6})
    res = simulate("sig", S(truncation=0.1), store, CONV)
    assert W(res, 0) == approx([10, 10, 10, 10])
    assert np.abs(res.weights.drop("date").to_numpy()).max() <= 10.0


def test_decay_weights_3_2_1(make):
    store = make({"sig": RAMP})
    res = simulate("sig", S(decay=3), store, CONV)
    # sec2 decays to 1; sec1 on day t = (3x_t + 2x_{t-1} + x_{t-2}) / 6, renormalised over the values available
    assert W(res, 0) == approx([50, 50, 0, 0])  # only today
    assert W(res, 1) == approx([100 * 1.6 / 2.6, 100 / 2.6, 0, 0])  # (3*2 + 2*1) / 5 = 1.6
    assert W(res, 2) == approx([70, 30, 0, 0])  # (9 + 4 + 1) / 6 = 14/6 -> 14/20
    assert W(res, 3) == approx([100 * 20 / 26, 100 * 6 / 26, 0, 0])  # (12 + 6 + 2) / 6 = 20/6
    assert W(res, 5) == approx([100 * 32 / 38, 100 * 6 / 38, 0, 0])  # (18 + 10 + 4) / 6 = 32/6


def test_decay_null_today_is_flat(make):
    store = make({"sig": [r if k != 4 else [5, N, N, N] for k, r in enumerate(RAMP)]})
    res = simulate("sig", S(decay=3), store, CONV)
    assert W(res, 4) == approx([100, 0, 0, 0])  # sec2 null today -> no carried position
    assert W(res, 5) == approx([100 * 32 / 38, 100 * 6 / 38, 0, 0])  # sec2 (3*1 + 1*1) / (3 + 1) = 1


def test_decay_stage_switch(make):
    store = make({"sig": RAMP})
    after_scale = simulate("sig", S(decay=2), store, replace(CONV, decay_stage="after_scale"))
    # scaled day1 = [200/3, 100/3], day2 = [75, 25]; (2*day2 + day1) / 3 = [650/9, 250/9]
    assert W(after_scale, 2) == approx([650 / 9, 250 / 9, 0, 0])
    before = simulate("sig", S(decay=2), store, CONV)
    assert W(before, 2) == approx([100 * 8 / 11, 100 * 3 / 11, 0, 0])  # (2*3 + 2) / 3 = 8/3 vs 1


def test_decay_after_neutralize(make):
    store = make({"sig": [[2, 0, N, N]] + [[2, 0, 4, N]] * 5})
    s = S(decay=2, neutralization="MARKET")
    before = simulate("sig", s, store, CONV)
    assert W(before, 1) == approx([0, -50, 50, 0])  # decayed raw [2, 0, 4] -> demeaned [0, -2, 2]
    after = simulate("sig", s, store, replace(CONV, decay_stage="after_neutralize"))
    # neutralised day0 [1, -1, null], day1 [0, -2, 2] -> decayed [1/3, -5/3, 2], Σ|.| = 4
    assert W(after, 1) == approx([25 / 3, -125 / 3, 50, 0])


def test_delay_shift(make):
    store = make({"sig": RAMP, "returns": [[0.01 * (k + 1), 0, 0, 0] for k in range(6)]})
    d1 = simulate("sig", S(delay=1), store, replace(CONV, pnl_lag=0))
    assert W(d1, 0) == [0.0] * 4  # no data before the first session
    assert W(d1, 1) == approx([50, 50, 0, 0])  # uses day0's [1, 1]
    assert W(d1, 2) == approx([200 / 3, 100 / 3, 0, 0])  # uses day1's [2, 1]
    assert W(d1, 5) == approx([500 / 6, 100 / 6, 0, 0])
    assert d1.pnl["pnl"][2] == approx(2.0)  # returns are not shifted: 200/3 * 0.03
    d0 = simulate("sig", S(delay=0), store, CONV)
    assert W(d0, 1) == approx([200 / 3, 100 / 3, 0, 0])


def test_pnl_lag(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    lag0 = simulate("sig", S(), store, replace(CONV, pnl_lag=0))
    assert lag0.pnl.columns == ["date", "pnl"] and lag0.pnl["date"].to_list() == D
    assert lag0.pnl["pnl"].to_list() == approx([-0.5, 1.5, -0.5, 0.5, -0.5, 1.5])  # w_t · r_t, null r = 0
    lag1 = simulate("sig", S(), store, CONV)
    assert lag1.pnl["pnl"].to_list() == approx([0.0, -0.5, 1.5, 0.5, 1.5, -0.5])  # w_{t-1} · r_t
    assert lag1.traded.to_list() == approx([0.0] + [100.0] * 5)  # the book held on day 0 is flat
    assert lag0.traded.to_list() == approx([100.0] * 6)


@pytest.mark.parametrize("lag", [0, 1])
def test_turnover_counts_the_initial_build_not_warmup(make, lag):
    # constant weights traded through the warm-up: the first in-window row counts the whole build, then nothing
    store = make({"sig": [[1, 1, 1, 1]] * 6})
    res = simulate("sig", S(startDate="2021-01-06"), store, replace(CONV, pnl_lag=lag))
    assert res.dates == D[2:]
    assert res.traded.to_list() == approx([100.0, 0.0, 0.0, 0.0])


def test_excluded_window_dropped(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    res = simulate("sig", S(), store, replace(CONV, excluded_windows=(("2021-01-06", "2021-01-07"),)))
    keep = [D[0], D[1], D[4], D[5]]
    assert res.dates == keep and res.weights["date"].to_list() == keep and res.pnl["date"].to_list() == keep
    assert res.pnl["pnl"].to_list() == approx([0.0, -0.5, 1.5, -0.5])  # 01-08 is one day's PnL, not accumulated
    assert res.traded.len() == res.long_count.len() == res.short_count.len() == 4
    assert res.long_count.to_list() == [1, 2, 1, 2] and res.short_count.to_list() == [1, 0, 1, 0]


def test_pnl_extended_adds_next_session(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    full = simulate("sig", S(), store, CONV)  # endDate 01-11 is the calendar's last session: nothing to add
    assert full.pnl_extended.equals(full.pnl)
    res = simulate("sig", S(endDate="2021-01-08"), store, CONV)
    assert res.dates == D[:5] and res.pnl["date"].to_list() == D[:5]
    assert res.pnl_extended["date"].to_list() == D and res.pnl_extended.head(5).equals(res.pnl)
    assert res.pnl_extended["pnl"][5] == approx(-0.5)  # w(01-08) = [50, -50] earns r(01-11) = [.01, .02]
    assert res.weights.equals(full.weights.head(5)) and res.traded.equals(full.traded.head(5))
    assert res.long_count.equals(full.long_count.head(5)) and res.short_count.equals(full.short_count.head(5))
    no_next = replace(CONV, excluded_windows=(("2021-01-11", "2021-01-11"),))
    skip = simulate("sig", S(endDate="2021-01-08"), store, no_next)
    assert skip.pnl_extended.equals(skip.pnl)  # the next session is excluded: nothing to add


def test_pnl_extended_lag0_uses_next_session_weights(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    lag0 = replace(CONV, pnl_lag=0)
    res = simulate("sig", S(endDate="2021-01-08"), store, lag0)
    assert res.pnl_extended["pnl"][5] == approx(1.5)  # w(01-11) = [50, 50] earns r(01-11) = [.01, .02]
    assert res.pnl_extended["pnl"][5] == approx(simulate("sig", S(), store, lag0).pnl["pnl"][5])


def test_split_on_next_session_leaves_window_unchanged(make):
    # sec1 2-for-1 split on 01-11 (after endDate). Back-adjustment is anchored at the store's last calendar session
    # (01-11), not at the window end, so the in-window rows are the same whether the window ends on 01-08 or 01-11
    close, adj = [[100, 100, N, N]] * 5 + [[50, 100, N, N]], [[2, 1, N, N]] * 5 + [[1, 1, N, N]]
    store = make({"close": close, "adjfactor": adj})
    res = simulate("close", S(endDate="2021-01-08"), store, CONV)
    assert all(W(res, i) == approx([100 / 3, 200 / 3, 0, 0]) for i in range(5))  # sec1 adjusted close 50, sec2 100
    assert res.weights.equals(simulate("close", S(), store, CONV).weights.head(5))
    assert res.pnl_extended.height == 6


def test_next_session_joiner_stays_out_of_window(make):
    # sec4 joins TOP3000 only on 01-11, the session after endDate: it must not enter the unpasteurized rank
    uni = [(d, s) for d in D[:5] for s in (1, 2, 3)] + [(D[5], s) for s in SECS]
    store = make({"sig": [[1, 2, 3, 0]] * 6}, universe={"top3000": uni})
    res = simulate("rank(sig)", S(endDate="2021-01-08", pasteurization="OFF"), store, CONV)
    assert res.weights.columns == ["date", "1", "2", "3"] and res.pnl_extended.height == res.pnl.height + 1
    assert W(res, 0) == approx([0, 100 / 3, 200 / 3])  # rank over (1, 2, 3); with sec4's 0: [1/3, 2/3, 1] -> 50 max


def test_trim_uses_warmup_history(make):
    store = make({"sig": ALT, "returns": ALT_RET})
    s = S(startDate="2021-01-05", endDate="2021-01-08")
    res = simulate("sig", s, store, CONV)
    assert res.dates == D[1:5]
    assert res.pnl["pnl"].to_list() == approx([-0.5, 1.5, 0.5, 1.5])  # day 01-05 earns on 01-04's weights
    delta = simulate("ts_delta(sig, 1)", s, store, CONV)
    assert W(delta, 0) == approx([0, 100, 0, 0])  # delta on 01-05 needs 01-04 from the warm-up


def test_pasteurize_masks_non_members(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[3:]]}
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    on = simulate("sig", S(neutralization="MARKET"), store, CONV)
    assert W(on, 0) == approx([-50, 0, 50, 0])  # sec4 not a member -> null -> mean of (1,2,3)
    assert W(on, 3) == approx([-37.5, -12.5, 12.5, 37.5])
    off = simulate("sig", S(neutralization="MARKET", pasteurization="OFF"), store, CONV)
    assert W(off, 0) == approx([-50, 0, 50, 0])  # the universe mask on positions applies whatever pasteurization says


def test_pasteurize_inputs_rank_sees_members_only(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}  # sec2 joins on the last day
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    on = simulate("rank(sig)", S(), store, CONV)
    assert CONV.pasteurize_inputs is True
    assert W(on, 0) == approx([0, 0, 100 / 3, 200 / 3])  # rank over (1, 3, 4) = [0, .5, 1]
    off = simulate("rank(sig)", S(), store, replace(CONV, pasteurize_inputs=False))
    assert W(off, 0) == approx([0, 0, 40, 60])  # rank over all four = [0, 1/3, 2/3, 1], sec2 masked after
    unpasteurized = simulate("rank(sig)", S(pasteurization="OFF"), store, CONV)
    assert W(unpasteurized, 0) == approx([0, 0, 40, 60])  # OFF: inputs unmasked, positions still members only


def test_pasteurize_inputs_never_masks_group_fields(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[1:]]}  # sec4 joins on day 1
    store = make({"sig": [[1, 1, 1, 1]] * 6, "sector": [[10, 10, 20, 20]] * 6}, universe=uni,
                 dtypes={"sector": pl.Int64})
    # day 1 reads day 0's inputs: sec4's sig was masked (non-member), its sector was not
    assert W(simulate("ts_delay(sig, 1)", S(), store, CONV), 1) == approx([100 / 3] * 3 + [0])
    off = replace(CONV, pasteurize_inputs=False)
    assert W(simulate("ts_delay(sig, 1)", S(), store, off), 1) == approx([25] * 4)
    assert W(simulate("ts_delay(sector, 1)", S(), store, CONV), 1) == approx([50 / 3, 50 / 3, 100 / 3, 100 / 3])


OPS = replace(CONV, pasteurize_scope="operators")


def test_pasteurize_operators_ts_ops_read_unmasked_history(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[1:]]}  # sec4 joins on day 1
    store = make({"sig": [[1, 1, 1, 1]] * 6}, universe=uni)
    # BRAIN (calibration batch 4, D02): a time-series operator reads the history from before the stock joined
    assert W(simulate("ts_delay(sig, 1)", S(), store, OPS), 1) == approx([25] * 4)
    assert W(simulate("ts_delay(sig, 1)", S(), store, CONV), 1) == approx([100 / 3] * 3 + [0])


def test_pasteurize_operators_rank_masks_each_row_to_its_members(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}  # sec2 joins on the last day
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    assert W(simulate("rank(sig)", S(), store, OPS), 0) == approx([0, 0, 100 / 3, 200 / 3])  # rank over (1, 3, 4)
    d02 = "if_else(abs(ts_delay(rank(sig), 1) - rank(ts_delay(sig, 1))) > 0.0000001, 1, 0)"
    # last day: yesterday's rank was among (1, 3, 4); today's rank of yesterday's values is among (1, 2, 3, 4)
    assert W(simulate(d02, S(), store, OPS), 5) == approx([0, 0, 100, 0])  # sec3: 0.5 vs 2/3
    assert W(simulate(d02, S(), store, CONV), 5) == approx([0, 0, 0, 0])  # masked inputs: one set both times


def test_pasteurize_operators_group_ops_mask_each_row(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 3, 4)] + [(D[5], 2)]}
    store = make({"sig": [[1, 2, 3, 4]] * 6, "sector": [[10, 10, 10, 10]] * 6}, universe=uni,
                 dtypes={"sector": pl.Int64})
    for conv in (CONV, OPS):  # group_rank within the sector over the members (1, 3, 4) only
        assert W(simulate("group_rank(sig, sector)", S(), store, conv), 0) == approx([0, 0, 100 / 3, 200 / 3])


def test_pasteurize_scope_validated(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6})
    with pytest.raises(ValueError, match="pasteurize_scope"):
        simulate("sig", S(), store, replace(CONV, pasteurize_scope="everything"))


def test_universe_override_applies_without_pasteurization(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe={"top1000": [(d, s) for d in D for s in (1, 2)]})
    s_off = S(neutralization="MARKET", pasteurization="OFF")
    sub = simulate("sig", s_off, store, CONV, universe_override="TOP1000")
    assert all(W(sub, i) == approx([-50, 50, 0, 0]) for i in range(6))  # positions only in TOP1000 members
    full = simulate("sig", s_off, store, CONV)
    assert W(full, 0) == approx([-37.5, -12.5, 12.5, 37.5])


def test_non_member_never_weighted_without_pasteurization(make):
    uni = {"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(d, 4) for d in D[3:]]}  # sec4 joins on day 3
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe=uni)
    for expr in ("sig", "rank(sig)", "ts_mean(sig, 3)"):
        res = simulate(expr, S(pasteurization="OFF"), store, CONV)
        assert res.weights["4"].to_list()[:3] == [0.0] * 3, expr
        assert all(x > 0 for x in res.weights["4"].to_list()[3:]), expr


def test_rank_ties_flat_book_under_market(make):
    store = make({"sig": [[7, 7, 7, 7]] * 3 + [[1, 2, 2, 3]] * 3})
    res = simulate("rank(sig)", S(neutralization="MARKET"), store, CONV)
    assert all(W(res, i) == [0.0] * 4 for i in range(3))  # rank(constant) = 0.5 everywhere -> no book
    assert W(res, 3) == approx([-50, 0, 0, 50])  # ranks [0, .5, .5, 1]: the tied pair sits at the mean


def test_universe_override(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6}, universe={"top1000": [(d, s) for d in D for s in (1, 2)]})
    res = simulate("sig", S(neutralization="MARKET"), store, CONV, universe_override="TOP1000")
    assert res.weights.columns == ["date", "1", "2", "3", "4"]
    assert all(W(res, i) == approx([-50, 50, 0, 0]) for i in range(6))


def test_nan_day_zero_weight(make):
    store = make({"close": [[1, 1, 1, 1]] * 2 + [[N, 1, 1, 1]] + [[1, 1, 1, 1]] * 3})  # sec1 halted on day 2
    res = simulate("close", S(), store, CONV)
    assert W(res, 1) == approx([25] * 4)
    assert W(res, 2) == approx([0, 100 / 3, 100 / 3, 100 / 3])
    assert W(res, 3) == approx([25] * 4)
    # the held book (one session behind): entry, exit (25 + 3*25/3), re-entry
    assert res.traded.to_list() == approx([0, 100, 0, 50, 50, 0])


def test_inf_treated_as_nan(make):
    store = make({"a": [[1, -1, 1, 1]] * 6, "b": [[1, 1, 1, 1], [0, 0, 1, 2]] + [[1, 1, 1, 1]] * 4})
    res = simulate("a / b", S(neutralization="MARKET"), store, CONV)
    # day1: a/b = [inf, -inf, 1, 0.5] -> [null, null, 1, 0.5] -> mean 0.75 -> [0, 0, .25, -.25]
    assert W(res, 1) == approx([0, 0, 50, -50])
    assert W(res, 0) == approx([50 / 3, -50, 50 / 3, 50 / 3])  # [1,-1,1,1] - 0.5, Σ|.| = 3
    assert np.isfinite(res.weights.drop("date").to_numpy()).all()


@pytest.mark.parametrize("op", ["rank({})", "zscore({})", "scale({})", "group_neutralize({}, sector)"])
def test_zero_denominator_is_missing_only_for_that_stock(make, op):
    # sec3's denominator is 0 on every day: a / b = +inf there. The operator must treat it as missing, exactly as a
    # null b: sec3 gets no position and the other stocks' statistics ignore it
    store = make({"a": [[1, 2, 3, 4]] * 6, "b": [[1, 1, 0, 1]] * 6, "b_null": [[1, 1, N, 1]] * 6,
                  "sector": [[10, 10, 10, 20]] * 6}, dtypes={"sector": pl.Int64})
    inf = simulate(op.format("a / b"), S(), store, CONV)
    null = simulate(op.format("a / b_null"), S(), store, CONV)
    assert inf.weights.equals(null.weights)
    assert inf.weights["3"].to_list() == [0.0] * 6
    assert all(np.abs(np.array(W(inf, i))).sum() == approx(B) for i in range(6))
    if op.startswith("rank"):
        assert W(inf, 0) == approx([0, 100 / 3, 0, 200 / 3])  # rank over (1, 2, 4) = [0, .5, 1]
    if op.startswith("group"):
        assert W(inf, 0) == approx([-50, 50, 0, 0])  # sector 10 mean over (1, 2) = 1.5; sec4 alone -> 0


@pytest.mark.parametrize("lag", [0, 1])
def test_inf_returns_earn_nothing(make, lag):
    # a non-finite return earns 0 (like a null one), not +-1.8e308; also on the extended session (lag 0: 2nd pass)
    ret = [[0.01, 0.02, N, N]] * 6
    bad = [r if k not in (2, 5) else [np.inf, 0.02, N, N] for k, r in enumerate(ret)]
    bad[4] = [-np.inf, 0.02, N, N]
    zero = [r if k not in (2, 4, 5) else [0.0, 0.02, N, N] for k, r in enumerate(ret)]
    conv = replace(CONV, pnl_lag=lag)
    s = S(endDate="2021-01-08")
    got = simulate("sig", s, make({"sig": ALT, "returns": bad}), conv)
    want = simulate("sig", s, make({"sig": ALT, "returns": zero}), conv)
    assert np.isfinite(got.pnl_extended["pnl"].to_numpy()).all()
    assert got.pnl_extended["pnl"].to_list() == approx(want.pnl_extended["pnl"].to_list())


def test_delisted_position_goes_flat(make):
    sig = [[1, 1, 1, 1]] * 3 + [[1, 1, 1, N]] * 3  # sec4's last data on day 2; still a universe member after
    ret = [[0.01] * 4, [0.01] * 4, [0.01, 0.01, 0.01, -0.5]] + [[0.01, 0.01, 0.01, N]] * 3
    res = simulate("sig", S(), make({"sig": sig, "returns": ret}), CONV)
    assert res.weights["4"].to_list() == approx([25, 25, 25, 0, 0, 0])
    assert res.weights.null_count().sum_horizontal().item() == 0
    assert W(res, 3) == approx([100 / 3] * 3 + [0])
    # delisting return -0.5 earned on day 2 by day-1 weights; day 3 earns w_2 · r_3 with sec4's null return = 0
    assert res.pnl["pnl"].to_list() == approx([0.0, 1.0, 0.75 - 12.5, 0.75, 1.0, 1.0])
    assert res.traded[4] == approx(50.0)  # held book: day-3 weights are held on day 4


def test_group_neutralize_by_sector(make):
    sector = [[10, 10, 20, 20], [10, 10, 20, N]] + [[10, 10, 20, 20]] * 4
    industry = [[101010, 201010, 101010, 201010]] * 6
    store = make({"sig": [[1, 3, 10, 20]] * 6, "sector": sector, "industry": industry},
                 dtypes={"sector": pl.Int64, "industry": pl.Int64})
    res = simulate("sig", S(neutralization="SECTOR"), store, CONV)
    assert W(res, 0) == approx([-25 / 3, 25 / 3, -125 / 3, 125 / 3])  # means 2, 15 -> [-1, 1, -5, 5]
    assert W(res, 1) == approx([-50, 50, 0, 0])  # sec4 has no sector -> 0; sec3 alone in its group -> 0
    ind = simulate("sig", S(neutralization="INDUSTRY"), store, CONV)
    assert W(ind, 0) == approx([-450 / 26, -850 / 26, 450 / 26, 850 / 26])  # means 5.5, 11.5


def test_vwap_source_all(make):
    store = make({"vwap": [[1, 2, 3, 4]] * 6, "_vwap_all": [[4, 3, 2, 1]] * 6})
    assert W(simulate("vwap", S(), store, CONV), 0) == approx([10, 20, 30, 40])
    assert W(simulate("vwap", S(), store, replace(CONV, vwap_source="all")), 0) == approx([40, 30, 20, 10])


def test_price_adjustment_switch(make):
    # sec1 2-for-1 split on day 2: raw close 100 -> 50, adjfactor 2 -> 1; sec2 +1 on day 2
    close = [[100, 10, N, N]] * 2 + [[50, 11, N, N]] * 4
    adj = [[2, 1, N, N]] * 2 + [[1, 1, N, N]] * 4
    store = make({"close": close, "adjfactor": adj})
    raw = simulate("ts_delta(close, 1)", S(), store, replace(CONV, price_adjustment="raw"))
    assert W(raw, 2) == approx([-100 * 50 / 51, 100 / 51, 0, 0])
    back = simulate("ts_delta(close, 1)", S(), store, CONV)
    assert W(back, 2) == approx([0, 100, 0, 0])  # back-adjusted close is flat across the split


def test_store_frames_not_mutated(make):
    store = make({"close": [[1, N, 3, 4]] * 6, "sector": [[1, 1, 2, 2]] * 6}, dtypes={"sector": pl.Int64},
                 universe={"top3000": [(d, s) for d in D for s in (1, 2, 3)] + [(D[5], 4)]})
    lo, hi = D[0], D[5]
    frames = [store.load("close", lo, hi, adjust="backadjusted"), store.load("returns", lo, hi),
              store.load("sector", lo, hi), store.universe("TOP3000", lo, hi)]
    before = [f.clone() for f in frames]
    first = simulate("close", S(neutralization="SECTOR"), store, CONV)  # delay 0: the DSL returns the cached frame
    again = simulate("close", S(neutralization="SECTOR"), store, CONV)
    assert all(f.equals(b) for f, b in zip(frames, before, strict=True))
    assert first.weights.equals(again.weights) and first.pnl.equals(again.pnl)


def test_invalid_settings_raise(make):
    store = make({"sig": [[1, 2, 3, 4]] * 6})
    with pytest.raises(ValueError, match="neutralization"):
        simulate("sig", S(neutralization="COUNTRY"), store, CONV)
    with pytest.raises(ValueError, match="decay_stage"):
        simulate("sig", S(), store, replace(CONV, decay_stage="later"))
    with pytest.raises(ValueError, match="truncation_mode"):
        simulate("sig", S(), store, replace(CONV, truncation_mode="clip"))
    with pytest.raises(ValueError, match="vwap_source"):
        simulate("sig", S(), store, replace(CONV, vwap_source="ext"))
    with pytest.raises(NotImplementedError, match="nanHandling"):
        simulate("sig", S(nanHandling="ON"), store, CONV)
    with pytest.raises(ValueError, match="no sessions"):
        simulate("sig", S(startDate="2022-01-03", endDate="2022-01-31"), store, CONV)


def test_universe_built_under_other_rule_raises(make):
    from alphalab.build.universe import UniverseRule

    store = make({"sig": [[1, 2, 3, 4]] * 6})  # universe files record the default (monthly) rule
    assert simulate("sig", S(), store, CONV).weights.height == 6
    quarterly = replace(CONV, universe_rule=UniverseRule(rebalance="quarterly"))
    with pytest.raises(ValueError, match=r"TOP3000.*quarterly"):
        simulate("sig", S(), store, quarterly)
