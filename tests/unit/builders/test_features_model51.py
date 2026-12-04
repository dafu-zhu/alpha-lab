import datetime as dt
import json

import numpy as np
import polars as pl

from alphalab.build import features_model51 as f
from alphalab.fields.field_map import FieldSpec

SPY = 100
STOCK = 200


def spec(kind, window, form="share"):
    return FieldSpec(
        id=f"{kind}_{window}_{form}", dataset="model51", kind="MATRIX", family="risk",
        params={"kind": kind, "window": window, "form": form}, status=("unvalidated",),
    )


def sessions(n, start=dt.date(2019, 1, 1)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def make(spy_ret, stock_ret, extra=None):
    cols = {"date": sessions(len(spy_ret)), str(SPY): spy_ret, str(STOCK): stock_ret, **(extra or {})}
    return pl.DataFrame(cols, schema_overrides={"date": pl.Date})


def run(df, specs, tmp_path, year=2020):
    names = f.build_model51(df, SPY, specs, tmp_path, range(year, year + 1))
    out = {n: pl.read_parquet(tmp_path / n / f"year={year}.parquet") for n in names}
    return names, out


def synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    spy = rng.normal(0, 0.01, n)
    stock = 1.5 * spy + rng.normal(0, 0.01, n)
    return spy, stock


def test_beta_and_correlation_match_numpy_on_synthetic(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist())
    specs = [spec("beta", 60), spec("correlation", 60), spec("beta", 360)]
    _, out = run(df, specs, tmp_path)
    x, y = np.log1p(spy), np.log1p(stock)
    dates = df["date"].to_list()
    last = max(i for i, d in enumerate(dates) if d.year == 2020)
    row = out["beta_60_share"].filter(pl.col("date") == dates[last])
    xs, ys = x[last - 59:last + 1], y[last - 59:last + 1]
    assert abs(row[str(STOCK)][0] - np.cov(xs, ys)[0, 1] / np.var(xs, ddof=1)) < 1e-9
    c = out["correlation_60_share"].filter(pl.col("date") == dates[last])[str(STOCK)][0]
    assert abs(c - np.corrcoef(xs, ys)[0, 1]) < 1e-9
    b360 = out["beta_360_share"].filter(pl.col("date") == dates[last])[str(STOCK)][0]
    xs, ys = x[last - 359:last + 1], y[last - 359:last + 1]
    assert abs(b360 - np.cov(xs, ys)[0, 1] / np.var(xs, ddof=1)) < 1e-9
    assert 1.0 < b360 < 2.0


def test_min_pairs_rule(tmp_path):
    spy, stock = synthetic(300)
    dates = sessions(300)
    stock = stock.tolist()
    last = max(i for i, d in enumerate(dates) if d.year == 2019)  # a 2019 session; build year 2019
    # window 30 ending at `last`: leave only 14 non-null pairs in that window
    for i in range(last - 29, last + 1 - 14):
        stock[i] = None
    df = make(spy.tolist(), stock)
    _, out = run(df, [spec("beta", 30)], tmp_path, year=2019)
    col = out["beta_30_share"]
    assert col[str(STOCK)][last] is None
    # one more pair -> 15 = window // 2 -> defined
    stock[last - 14] = float(np.float64(0.001))
    df = make(spy.tolist(), stock)
    _, out = run(df, [spec("beta", 30)], tmp_path, year=2019)
    assert out["beta_30_share"][str(STOCK)][last] is not None


def test_share_and_variance_forms(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist())
    specs = [
        spec("systematic", 90, "share"), spec("systematic", 90, "variance"),
        spec("unsystematic", 90, "share"), spec("unsystematic", 90, "variance"),
        spec("correlation", 90), spec("beta", 90),
    ]
    _, out = run(df, specs, tmp_path)
    dates = df["date"].to_list()
    last = max(i for i, d in enumerate(dates) if d.year == 2020)
    x, y = np.log1p(spy)[last - 89:last + 1], np.log1p(stock)[last - 89:last + 1]
    r = np.corrcoef(x, y)[0, 1]
    beta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    row = last - min(i for i, d in enumerate(dates) if d.year == 2020)
    at = lambda k: out[k][str(STOCK)][row]  # noqa: E731
    assert abs(at("systematic_90_share") - r**2) < 1e-9
    assert abs(at("unsystematic_90_share") - (1 - r**2)) < 1e-9
    assert abs(at("systematic_90_variance") - beta**2 * np.var(x, ddof=1)) < 1e-12
    assert abs(at("unsystematic_90_variance") - (np.var(y, ddof=1) - beta**2 * np.var(x, ddof=1))) < 1e-12
    assert abs(at("systematic_90_variance") + at("unsystematic_90_variance") - np.var(y, ddof=1)) < 1e-12


def test_spy_itself_has_beta_one(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist())
    names, out = run(df, [spec("beta", 30), spec("correlation", 30), spec("unsystematic", 30)], tmp_path)
    last = out["beta_30_share"].height - 1
    assert abs(out["beta_30_share"][str(SPY)][last] - 1) < 1e-9
    assert abs(out["correlation_30_share"][str(SPY)][last] - 1) < 1e-9
    assert abs(out["unsystematic_30_share"][str(SPY)][last]) < 1e-9


def test_layout_meta_and_columns(tmp_path):
    spy, stock = synthetic()
    df = make(spy.tolist(), stock.tolist(), extra={"300": [None] * len(spy)})
    names, out = run(df, [spec("beta", 30)], tmp_path)
    wide = out["beta_30_share"]
    assert wide.columns == ["date", str(SPY), str(STOCK)]  # all-null security omitted
    assert wide.schema[str(STOCK)] == pl.Float64
    assert all(d.year == 2020 for d in wide["date"])
    meta = json.loads((tmp_path / "beta_30_share" / "year=2020.meta.json").read_text())
    assert meta["dataset"] == "model51" and meta["kind"] == "MATRIX"
    assert meta["rule"]["params"]["window"] == 30
    assert {"git_commit", "built_at", "inputs", "field", "year", "rows", "columns"} <= set(meta)


def test_spy_sec_id_from_id_map():
    im = pl.DataFrame({
        "id_type": ["ticker", "ticker", "ticker"], "id_value": ["SPY", "SPY", "QQQ"], "sec_id": [1, 84398, 5],
        "valid_from": [dt.date(2000, 1, 1), dt.date(2010, 1, 1), dt.date(2000, 1, 1)],
        "valid_to": [dt.date(2009, 12, 31), None, None],
    })
    assert f._spy_sec_id(im, dt.date(2026, 12, 4)) == 84398


def test_minus_one_return_is_missing_not_poison(tmp_path):
    spy, stock = synthetic()
    stock = stock.tolist()
    dates = sessions(len(stock))
    first = min(i for i, d in enumerate(dates) if d.year == 2020)
    bad = first + 10
    stock[bad] = -1.0
    df = make(spy.tolist(), stock)
    _, out = run(df, [spec("beta", 30)], tmp_path)
    col = out["beta_30_share"][str(STOCK)]
    i = bad + 40 - first  # window of 30 no longer contains the bad row
    x, y = np.log1p(spy), np.log1p(np.array(stock))
    xs, ys = x[bad + 11:bad + 41], y[bad + 11:bad + 41]
    assert col[i] is not None
    assert abs(col[i] - np.cov(xs, ys)[0, 1] / np.var(xs, ddof=1)) < 1e-9
    assert col[bad - first] is not None  # 29 good pairs remain in the window containing it
