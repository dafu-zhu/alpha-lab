"""BRAIN metric set: hand-computed series, and BRAIN's own numbers reproduced from BRAIN's own PnL (local only)."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics, compute_metrics, metrics, pct, yearly
from alphalab.sim.settings import Conventions, SimSettings

CALIB = Path("configs/brain_calibration")
YEARLY_COLS = ["year", "sharpe", "turnover_pct", "fitness", "returns_pct", "drawdown_pct", "margin_bps",
               "long_count", "short_count"]
AFTER_END = date(2024, 1, 2)  # first session after the calibration endDate (2023-12-31)


def _frame(pnl) -> pl.DataFrame:
    days = pl.Series([date(2021, 1, 1) + timedelta(days=i) for i in range(len(pnl))], dtype=pl.Date)
    return pl.DataFrame({"date": days, "pnl": [float(v) for v in pnl]})


def M(pnl, traded=None, longs=None, shorts=None, booksize=100.0, annualization=4, ext=None) -> Metrics:
    n = len(pnl)
    return compute_metrics(
        _frame(pnl),
        pl.Series("traded", [float(v) for v in (traded or [0.0] * n)]),
        pl.Series("long_count", longs or [0] * n),
        pl.Series("short_count", shorts or [0] * n),
        booksize,
        annualization,
        pnl_extended=None if ext is None else _frame(ext),
    )


def test_fitness_floor_0125():
    # pnl [1, 3]: mean 2, std(ddof 1) √2 -> sharpe √4·2/√2 = 2√2; returns 2·4/(100/2) = 0.16
    low = M([1, 3], traded=[5, 5])  # turnover 5/100 = 0.05 -> floored at 0.125
    assert low.sharpe == pytest.approx(2 * math.sqrt(2)) and low.returns == pytest.approx(0.16)
    assert low.turnover == pytest.approx(0.05)
    assert low.fitness == pytest.approx(3.2)  # 2√2·√(0.16/0.125) = 2·√2.56
    high = M([1, 3], traded=[50, 50])  # turnover 0.5 > 0.125
    assert high.fitness == pytest.approx(1.6)  # 2√2·√(0.16/0.5) = 2·√0.64
    neg = M([-1, -3], traded=[5, 5])  # |returns| under the root, sign from sharpe
    assert neg.returns == pytest.approx(-0.16) and neg.fitness == pytest.approx(-3.2)


def test_drawdown_on_known_series():
    # cum 10,-20,-15,25,-25,-5; running max 10,10,10,25,25,25 -> worst gap 50, on booksize/2 = 100
    assert M([10, -30, 5, 40, -50, 20], booksize=200.0).drawdown == pytest.approx(0.5)
    # no zero anchor: cum -10,-15,5,-3 -> running max starts at -10 -> gaps 0,5,0,8 (a zero anchor would give 15)
    assert M([-10, -5, 20, -8], booksize=200.0).drawdown == pytest.approx(0.08)
    assert M([1, 2, 3], booksize=200.0).drawdown == 0.0


def test_margin_bps():
    m = M([3, -1, 2], traded=[100, 200, 100], booksize=1000.0)
    assert m.margin_bps == pytest.approx(100.0)  # Σpnl 4 / Σtraded 400 · 1e4
    assert m.turnover == pytest.approx(400 / 3 / 1000)
    assert M([0, 0], traded=[0, 0]).margin_bps == 0.0  # nothing traded


def test_counts_days_flat_and_pct():
    m = M([2, 2, 2], longs=[3, 4, 5], shorts=[1, 1, 4])
    assert (m.long_count, m.short_count, m.days) == (4.0, 2.0, 3)
    assert m.sharpe == 0.0 and m.returns == pytest.approx(2 * 4 / 50)  # zero std -> Sharpe 0, not nan
    assert pct(0.1234) == pytest.approx(12.34)
    with pytest.raises(ValueError, match="empty"):
        M([])
    with pytest.raises(ValueError, match="lengths differ"):
        M([1, 2], traded=[1])
    with pytest.raises(ValueError, match="shorter"):
        M([1, 2], ext=[1])


def test_overall_on_extended_series():
    # in-window [1, 3]; extended [1, 3, -1]: mean 1, std 2 -> sharpe √4·1/2 = 1, returns 1·4/50 = 0.08
    m = M([1, 3], traded=[5, 5], longs=[1, 3], shorts=[2, 2], ext=[1, 3, -1])
    assert m.sharpe == pytest.approx(1.0) and m.returns == pytest.approx(0.08)
    assert m.fitness == pytest.approx(0.8)  # turnover 0.05 floored: 1·√(0.08/0.125)
    assert m.drawdown == pytest.approx(0.02)  # cum 1, 4, 3 -> 1/50 (in-window alone: 0)
    assert m.turnover == pytest.approx(0.05)  # in-window traded
    assert m.margin_bps == pytest.approx(3000.0)  # extended Σpnl 3 / in-window Σtraded 10 · 1e4
    assert (m.long_count, m.short_count, m.days) == (2.0, 2.0, 2)
    assert M([1, 3], traded=[5, 5], ext=[1, 3]) == M([1, 3], traded=[5, 5])


def test_brain_annualization_is_250():
    # pinned by test_brain_series_reproduced (local BRAIN data): BRAIN annualizes with 250, not 252
    assert Conventions().annualization == Conventions.load().annualization == 250


def _result(days: list[date], pnl: list[float], traded: list[float], longs, shorts, conv: Conventions,
            ext: tuple[date, float] | None = None) -> SimResult:
    """``ext``: the (session after endDate, pnl) row appended to ``pnl_extended``."""
    d = pl.Series("date", days, dtype=pl.Date)
    pnl_df = pl.DataFrame({"date": d, "pnl": pnl})
    extra = pl.DataFrame({"date": [ext[0]], "pnl": [ext[1]]}) if ext else pnl_df.clear()
    return SimResult(
        dates=days, weights=pl.DataFrame({"date": d}), pnl=pnl_df, pnl_extended=pl.concat([pnl_df, extra]),
        traded=pl.Series("traded", traded), long_count=pl.Series("long_count", longs),
        short_count=pl.Series("short_count", shorts), settings=SimSettings(), conventions=conv,
    )


def test_metrics_wrapper_uses_result_conventions_and_extended_pnl():
    conv = Conventions(booksize=200.0, annualization=4)
    days = [date(2021, 1, 4), date(2021, 1, 5)]
    res = _result(days, [1.0, 3.0], [5.0, 5.0], [1, 3], [2, 2], conv, ext=(date(2021, 1, 6), -1.0))
    m = metrics(res)
    assert m == compute_metrics(res.pnl, res.traded, res.long_count, res.short_count, 200.0, 4,
                                pnl_extended=res.pnl_extended)
    # extended [1, 3, -1]: mean 1, std 2 -> sharpe √4·1/2 = 1, returns 1·4/100 = 0.04, cum 1,4,3 -> drawdown 1/100
    assert (m.sharpe, m.returns, m.drawdown) == (pytest.approx(1.0), pytest.approx(0.04), pytest.approx(0.01))
    assert m.turnover == pytest.approx(0.025) and m.margin_bps == pytest.approx(3000.0)  # 5/200; 3/10·1e4
    assert m.days == 2 and yearly(res)["year"].to_list() == [2021]  # the extra session is in no year


def test_metrics_in_window_only_when_not_extended():
    conv = Conventions(booksize=200.0, annualization=4)
    days = [date(2021, 1, 4), date(2021, 1, 5)]
    res = _result(days, [1.0, 3.0], [5.0, 5.0], [1, 3], [2, 2], conv, ext=(date(2021, 1, 6), -1.0))
    m = metrics(res, extended=False)
    assert m == compute_metrics(res.pnl, res.traded, res.long_count, res.short_count, 200.0, 4)
    # in-window [1, 3]: mean 2, std √2 -> sharpe √4·2/√2 = 2√2; returns 2·4/100 = 0.08; margin 4/10·1e4
    assert (m.sharpe, m.returns, m.margin_bps) == (pytest.approx(2 * math.sqrt(2)), pytest.approx(0.08),
                                                   pytest.approx(4000.0))
    assert metrics(res, extended=True) == metrics(res) != m


def test_yearly_splits_calendar_years():
    conv = Conventions(booksize=200.0, annualization=4)
    days = [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 5), date(2021, 1, 6)]
    pnl, traded = [1.0, 3.0, -10.0, -5.0, 20.0], [10.0, 30.0, 0.0, 40.0, 20.0]
    out = yearly(_result(days, pnl, traded, [1, 3, 2, 2, 2], [0, 2, 1, 1, 4], conv))
    assert out.columns == YEARLY_COLS and out["year"].to_list() == [2020, 2021]
    assert out.schema["year"] == pl.Int64 and all(out.schema[c] == pl.Float64 for c in YEARLY_COLS[1:])
    y20 = M(pnl[:2], traded[:2], [1, 3], [0, 2], booksize=200.0)
    y21 = M(pnl[2:], traded[2:], [2, 2, 2], [1, 1, 4], booksize=200.0)
    for row, m in zip(out.iter_rows(named=True), (y20, y21), strict=True):
        assert row["sharpe"] == pytest.approx(m.sharpe) and row["fitness"] == pytest.approx(m.fitness)
        assert row["returns_pct"] == pytest.approx(100 * m.returns)
        assert row["turnover_pct"] == pytest.approx(100 * m.turnover)
        assert row["drawdown_pct"] == pytest.approx(100 * m.drawdown)
        assert row["margin_bps"] == pytest.approx(m.margin_bps)
        assert (row["long_count"], row["short_count"]) == (m.long_count, m.short_count)
    # 2021 restarts: cum -10,-15,5, running max -10,-10,5 -> 5/100 = 5% (zero anchor or 2020's peak carried: 15%)
    assert out.row(1, named=True)["drawdown_pct"] == pytest.approx(5.0)


# --- BRAIN's own numbers from BRAIN's own PnL (configs/brain_calibration/, git-ignored; absent in CI) ---


def _brain():
    if not (CALIB / "pnl").is_dir():
        pytest.skip("configs/brain_calibration/ absent (local BRAIN data only)")
    summary = pl.read_csv(CALIB / "summary.csv")
    by_year = pl.read_csv(CALIB / "yearly.csv")
    out = []
    for f in sorted((CALIB / "pnl").glob("*.csv")):
        rec = pl.read_csv(f, try_parse_dates=True)  # cumulative dollars
        daily = rec.select("date", pnl=pl.col("pnl").diff().fill_null(pl.col("pnl")).cast(pl.Float64))
        raw = sorted(CALIB.glob(f"raw/*/alpha_{f.stem}_*.json"))
        if not raw:
            pytest.skip(f"raw BRAIN alpha JSON for {f.stem} absent")
        is_pnl = json.loads(raw[-1].read_text(encoding="utf-8"))["is"]["pnl"]
        out.append((f.stem, daily, rec["pnl"][-1], is_pnl, summary.filter(pl.col("id") == f.stem).row(0, named=True),
                    by_year.filter(pl.col("id") == f.stem).sort("year")))
    assert len(out) == 20
    return out


def _overall(daily: pl.DataFrame, last_cum: float, is_pnl: float, turnover_pct: float, conv: Conventions) -> Metrics:
    """In-window = the recordset; extended = the recordset plus the session after endDate, whose PnL is BRAIN's IS
    total (raw alpha JSON ``is.pnl``) minus the recordset's last cumulative value."""
    n = daily.height
    ext = pl.concat([daily, pl.DataFrame({"date": [AFTER_END], "pnl": [float(is_pnl - last_cum)]})])
    traded = pl.Series("traded", [turnover_pct / 100 * conv.booksize] * n)
    return compute_metrics(daily, traded, pl.Series([0] * n), pl.Series([0] * n), conv.booksize, conv.annualization,
                           pnl_extended=ext)


def _assert_close(m: Metrics, s: dict):
    assert abs(pct(m.drawdown) - s["drawdown_pct"]) <= 0.01, s["id"]
    assert abs(m.sharpe - s["sharpe"]) <= 0.02, s["id"]
    assert abs(pct(m.returns) - s["returns_pct"]) <= 0.10, s["id"]


def test_brain_series_reproduced():
    """Overall: BRAIN's IS stats cover the recordset plus the session after endDate. Yearly: the recordset only."""
    conv = Conventions.load()
    for aid, daily, last_cum, is_pnl, s, by_year in _brain():
        m = _overall(daily, last_cum, is_pnl, s["turnover_pct"], conv)
        _assert_close(m, s)
        assert abs(m.fitness - s["fitness"]) <= 0.02, aid
        assert abs(m.margin_bps - s["margin_bps"]) <= 0.01, aid

        turnover = dict(zip(by_year["year"], by_year["turnover_pct"], strict=True))
        traded = [turnover[d.year] / 100 * conv.booksize for d in daily["date"]]
        n = daily.height
        got = yearly(_result(daily["date"].to_list(), daily["pnl"].to_list(), traded, [0] * n, [0] * n, conv))
        assert got["year"].to_list() == by_year["year"].to_list(), aid
        for g, b in zip(got.iter_rows(named=True), by_year.iter_rows(named=True), strict=True):
            assert abs(g["sharpe"] - b["sharpe"]) <= 0.02, (aid, b["year"])
            assert abs(g["returns_pct"] - b["returns_pct"]) <= 0.10, (aid, b["year"])
            assert abs(g["drawdown_pct"] - b["drawdown_pct"]) <= 0.01, (aid, b["year"])
            assert abs(g["fitness"] - b["fitness"]) <= 0.02, (aid, b["year"])
            assert abs(g["margin_bps"] - b["margin_bps"]) <= 0.01, (aid, b["year"])

