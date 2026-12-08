"""The fast option8 skew path (sort-and-count bracket pick, combine and tenor step; column-only ranged reads) against
the group_by formulation it replaced, which built the published 2009-2025 skew fields. Equality is bit for bit."""
from __future__ import annotations

import datetime as dt
import io

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from alphalab.build import features_option8 as m
from alphalab.build.features_option8 import _BKEYS, combine_brackets, read_columns, skew_brackets, skew_fields

D0 = dt.date(2021, 3, 1)


# --- the replaced implementation (main before ENG-516), kept as the reference --------------------------------------
def _ref_pick(lazy: pl.LazyFrame) -> pl.LazyFrame:
    order = pl.when(pl.col("side") == "lo").then(-pl.col("strike")).otherwise(pl.col("strike"))
    hit = pl.col("_ord") == pl.col("_ord").min()
    return (lazy.with_columns(order.alias("_ord")).group_by(_BKEYS)
            .agg(pl.col("strike").filter(hit).first(),
                 (pl.col("iv").filter(hit) * pl.col("n").filter(hit)).sum().alias("_sum"),
                 pl.col("n").filter(hit).sum())
            .select(*_BKEYS, "strike", (pl.col("_sum") / pl.col("n")).alias("iv"), "n"))


def _ref_brackets(opt: pl.DataFrame, spot: pl.DataFrame, moneyness=m.SKEW_MONEYNESS) -> pl.DataFrame:
    iv, k = pl.col("impl_volatility"), pl.col("strike_price")
    x = (opt.lazy()
         .filter(iv.is_finite() & (iv > 0) & k.is_finite() & (k > 0) & (pl.col("ss_flag") == "0")
                 & ((pl.col("exdate") - pl.col("date")).dt.total_days() >= 1))
         .select(pl.col("secid").cast(pl.Int64), "date", "exdate", "cp_flag", (k / 1000).alias("strike"),
                 "impl_volatility")
         .group_by("secid", "date", "exdate", "cp_flag", "strike")
         .agg(pl.col("impl_volatility").mean().alias("iv"), pl.len().alias("n"))
         .join(spot.lazy(), on=["secid", "date"], how="inner"))
    parts = []
    for mm in moneyness:
        target = pl.col("spot") * mm
        for side, keep in (("lo", pl.col("strike") <= target), ("hi", pl.col("strike") >= target)):
            parts.append(x.filter(keep).select("secid", "date", "exdate", "cp_flag", pl.lit(mm).alias("m"),
                                               pl.lit(side).alias("side"), "strike", "iv", "n"))
    return _ref_pick(pl.concat(parts)).collect()


def _ref_combine(parts: pl.DataFrame) -> pl.DataFrame:
    return _ref_pick(parts.lazy()).collect()


def _ref_skew_fields(brackets, spot, tenors=m.IV_TENORS, moneyness=m.SKEW_MONEYNESS) -> pl.DataFrame:
    keys = ["secid", "date", "exdate", "cp_flag", "m"]
    w = (brackets.join(spot, on=["secid", "date"], how="inner")
         .pivot(on="side", index=[*keys, "spot"], values=["strike", "iv"], aggregate_function="first"))
    for c in ("strike_lo", "strike_hi", "iv_lo", "iv_hi"):
        if c not in w.columns:
            w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    k_lo, k_hi, v_lo, v_hi = pl.col("strike_lo"), pl.col("strike_hi"), pl.col("iv_lo"), pl.col("iv_hi")
    target = pl.col("spot") * pl.col("m")
    per_exp = w.select(
        "secid", "date", "cp_flag", "m", (pl.col("exdate") - pl.col("date")).dt.total_days().alias("dte"),
        pl.when(v_lo.is_null()).then(v_hi).when(v_hi.is_null()).then(v_lo).when(k_hi == k_lo).then(v_lo)
        .otherwise(v_lo + (v_hi - v_lo) * (target - k_lo) / (k_hi - k_lo)).alias("iv")).lazy()
    g = ["secid", "date", "cp_flag", "m"]
    out = per_exp.select(g).unique()
    for n in tenors:
        lo = per_exp.filter(pl.col("dte") <= n).group_by(g).agg(
            pl.col("dte").max().alias("d_lo"), pl.col("iv").sort_by("dte").last().alias("v_lo"))
        hi = per_exp.filter(pl.col("dte") >= n).group_by(g).agg(
            pl.col("dte").min().alias("d_hi"), pl.col("iv").sort_by("dte").first().alias("v_hi"))
        d_lo, d_hi, a, b = pl.col("d_lo"), pl.col("d_hi"), pl.col("v_lo"), pl.col("v_hi")
        val = (pl.when(a.is_null()).then(b).when(b.is_null()).then(a).when(d_hi == d_lo).then(a)
               .otherwise(a + (b - a) * (n - d_lo) / (d_hi - d_lo)))
        out = (out.join(lo, on=g, how="left").join(hi, on=g, how="left")
               .with_columns(val.alias(f"t{n}")).drop("d_lo", "v_lo", "d_hi", "v_hi"))
    side = out.collect().pivot(on="cp_flag", index=["secid", "date", "m"], values=[f"t{n}" for n in tenors],
                               aggregate_function="first")
    cols = []
    for n in tenors:
        c, p = (f"t{n}_C", f"t{n}_P") if len(tenors) > 1 else ("C", "P")
        for name in (c, p):
            if name not in side.columns:
                side = side.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
        cols.append(((pl.col(c) + pl.col(p)) / 2).alias(f"t{n}"))
    mean = side.select("secid", "date", "m", *cols)
    res = None
    for mm in moneyness:
        part = mean.filter(pl.col("m") == mm).select(
            "secid", "date", *[pl.col(f"t{n}").alias(f"iv_{mm:g}_{n}") for n in tenors])
        res = part if res is None else res.join(part, on=["secid", "date"], how="full", coalesce=True)
    lo_m, hi_m = f"{moneyness[0]:g}", f"{moneyness[-1]:g}"
    return res.with_columns([(pl.col(f"iv_{lo_m}_{n}") - pl.col(f"iv_{hi_m}_{n}"))
                             .alias(f"implied_volatility_mean_skew_{n}") for n in tenors]).sort("date", "secid")


# --- random option chains --------------------------------------------------------------------------------------------
@st.composite
def chains(draw):
    """A slice of quotes: a few secids and dates, expiries 0 to 5000 days out (0 is dropped; past 4095 the packed
    sort key no longer fits), strikes on a coarse grid so duplicates and exact hits on the 90% / 110% targets occur,
    the odd non-standard settlement, cp flag outside C/P, non-finite IV, plus the spot prices."""
    n = draw(st.integers(1, 120))
    secids = draw(st.lists(st.sampled_from([1, 2, 7, 2 ** 33 + 5]), min_size=n, max_size=n))
    days = draw(st.lists(st.integers(0, 2), min_size=n, max_size=n))
    dte = draw(st.lists(st.sampled_from([0, 1, 5, 10, 20, 30, 45, 91, 400, 730, 1080, 5000]), min_size=n, max_size=n))
    cps = draw(st.lists(st.sampled_from(["C", "P", "C", "P", "X"]), min_size=n, max_size=n))
    strikes = draw(st.lists(st.sampled_from([70.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 130.0, 92.5]),
                            min_size=n, max_size=n))
    ivs = draw(st.lists(st.one_of(st.floats(0.01, 2.0), st.sampled_from([float("nan"), 0.0, float("inf")])),
                        min_size=n, max_size=n))
    ss = draw(st.lists(st.sampled_from(["0", "0", "0", "1"]), min_size=n, max_size=n))
    rows = [(float(s), D0 + dt.timedelta(days=d), D0 + dt.timedelta(days=d + e), cp, k * 1000.0, v, f)
            for s, d, e, cp, k, v, f in zip(secids, days, dte, cps, strikes, ivs, ss)]
    opt = pl.DataFrame(rows, schema=m.SLIM_COLUMNS, orient="row")
    spot_px = draw(st.sampled_from([100.0, 97.5, 101.0, 92.5 / 0.9]))
    spot = pl.DataFrame([(s, D0 + dt.timedelta(days=d), spot_px) for s in (1, 2, 7, 2 ** 33 + 5) for d in range(3)],
                        schema=["secid", "date", "spot"], orient="row")
    cuts = sorted(draw(st.lists(st.integers(0, n), max_size=4)))
    return opt, spot, cuts


def _slices(opt: pl.DataFrame, cuts: list[int]) -> list[pl.DataFrame]:
    edges = [0, *cuts, opt.height]
    return [opt.slice(a, b - a) for a, b in zip(edges, edges[1:])]


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(chains())
def test_brackets_combine_and_tenor_step_match_the_reference_bit_for_bit(case):
    opt, spot, cuts = case
    assert_frame_equal(skew_brackets(opt, spot).sort(_BKEYS), _ref_brackets(opt, spot).sort(_BKEYS), check_exact=True)
    pieces = _slices(opt, cuts)
    pieces += pieces[:1]  # one slice twice: its winning strikes pool with themselves, as split quotes do
    new = combine_brackets(pl.concat([skew_brackets(p, spot) for p in pieces]))
    ref = _ref_combine(pl.concat([_ref_brackets(p, spot) for p in pieces]))
    assert_frame_equal(new.sort(_BKEYS), ref.sort(_BKEYS), check_exact=True)
    if ref.height:
        assert_frame_equal(skew_fields(new, spot), _ref_skew_fields(ref, spot), check_exact=True)
        assert_frame_equal(skew_fields(new, spot, tenors=(30,)), _ref_skew_fields(ref, spot, tenors=(30,)),
                           check_exact=True)


def test_the_fallback_paths_are_taken():
    # a second quote at a strike, a cp flag outside C/P and a 5000-day expiry each leave the packed-key fast path
    d, e = D0, D0 + dt.timedelta(days=30)
    base = [(1.0, d, e, "C", 90_000.0, 0.3, "0"), (1.0, d, e, "C", 110_000.0, 0.2, "0")]
    spot = pl.DataFrame([(1, d, 100.0)], schema=["secid", "date", "spot"], orient="row")
    for extra in [(1.0, d, e, "C", 90_000.0, 0.5, "0"), (1.0, d, e, "X", 90_000.0, 0.5, "0"),
                  (1.0, d, d + dt.timedelta(days=5000), "C", 90_000.0, 0.5, "0")]:
        opt = pl.DataFrame(base + [extra], schema=m.SLIM_COLUMNS, orient="row")
        assert_frame_equal(skew_brackets(opt, spot).sort(_BKEYS), _ref_brackets(opt, spot).sort(_BKEYS),
                           check_exact=True)


class _Lake:
    def __init__(self, blob: bytes):
        self.blob, self.ranges = blob, []

    def get_range(self, key, start, end):
        self.ranges.append((start, end))
        return self.blob[start:end]


@pytest.mark.parametrize("footer_read", [16, 8192])
def test_read_columns_fetches_only_the_used_column_chunks(monkeypatch, footer_read):
    rng = np.random.default_rng(5)
    n = 20_000
    df = pl.DataFrame({"secid": rng.integers(0, 50, n).astype(float), "best_bid": rng.normal(size=n),
                       "impl_volatility": rng.uniform(0.1, 1, n), "delta": rng.normal(size=n),
                       "ss_flag": rng.choice(["0", "1"], n)})
    buf = io.BytesIO()
    df.write_parquet(buf, row_group_size=3_000)  # several row groups, the used columns not adjacent
    blob = buf.getvalue()
    monkeypatch.setattr(m, "_FOOTER_READ", footer_read)  # 16: the footer needs a second read; 8192: one read
    monkeypatch.setattr(m, "_RANGE_GAP", 1024)  # this file's column chunks are far smaller than the real 64 KB gap
    lake = _Lake(blob)
    cols = ["secid", "impl_volatility", "ss_flag"]
    assert_frame_equal(read_columns(lake, "k", len(blob), cols), pl.read_parquet(io.BytesIO(blob), columns=cols))
    fetched = sum(b - a for a, b in lake.ranges)
    assert fetched < 0.75 * len(blob)  # best_bid and delta (random floats, most of the bytes) stay behind
    with pytest.raises(ValueError, match="not a Parquet file"):
        read_columns(_Lake(b"x" * 100), "k", 100, cols)
