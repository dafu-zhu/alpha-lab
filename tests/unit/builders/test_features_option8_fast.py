"""The fast option8 skew path (sort-and-count bracket pick, combine and tenor step) against
the group_by formulation it replaced, which built the published 2009-2025 skew fields. Equality is bit for bit.
Also the parallel ranged download of an archive part."""
from __future__ import annotations

import datetime as dt
import io
import threading

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from alphalab.build import features_option8 as m
from alphalab.build.features_option8 import (
    _BKEYS,
    combine_brackets,
    fetch_parallel,
    map_secid,
    skew_brackets,
    skew_fields,
    skew_year,
)
from alphalab.lake.client import InputChanged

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
    the odd non-standard settlement, cp flag outside C/P or null, a null secid, non-finite IV, plus the spot prices.
    Secid 2^32 packs to a key above 2^53, where a float64 column (what a null in the packed column would force)
    can no longer tell calls from puts."""
    n = draw(st.integers(1, 120))
    secids = draw(st.lists(st.sampled_from([1, 2, 7, 2 ** 32, 2 ** 33 + 5, None]), min_size=n, max_size=n))
    days = draw(st.lists(st.integers(0, 2), min_size=n, max_size=n))
    dte = draw(st.lists(st.sampled_from([0, 1, 5, 10, 20, 30, 45, 91, 400, 730, 1080, 5000]), min_size=n, max_size=n))
    cps = draw(st.lists(st.sampled_from(["C", "P", "C", "P", "X", None]), min_size=n, max_size=n))
    strikes = draw(st.lists(st.sampled_from([70.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 130.0, 92.5]),
                            min_size=n, max_size=n))
    ivs = draw(st.lists(st.one_of(st.floats(0.01, 2.0), st.sampled_from([float("nan"), 0.0, float("inf")])),
                        min_size=n, max_size=n))
    ss = draw(st.lists(st.sampled_from(["0", "0", "0", "1"]), min_size=n, max_size=n))
    rows = [(None if s is None else float(s), D0 + dt.timedelta(days=d), D0 + dt.timedelta(days=d + e), cp, k * 1000.0, v, f)
            for s, d, e, cp, k, v, f in zip(secids, days, dte, cps, strikes, ivs, ss)]
    opt = pl.DataFrame(rows, schema=m.SLIM_COLUMNS, orient="row")
    spot_px = draw(st.sampled_from([100.0, 97.5, 101.0, 92.5 / 0.9]))
    spot = pl.DataFrame([(s, D0 + dt.timedelta(days=d), spot_px) for s in (1, 2, 7, 2 ** 32, 2 ** 33 + 5)
                         for d in range(3)],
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


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(3, 6), st.data())
def test_a_strike_quoted_in_several_slices_pools_like_the_reference(k, data):
    # every bracket's nearest strike is quoted in each of k slices, with its own IVs and quote counts: the pooled
    # mean must be the reference's float sum bit for bit, not just close
    d, e = D0, D0 + dt.timedelta(days=data.draw(st.sampled_from([10, 30, 45])))
    iv = st.floats(0.01, 2.0)
    pieces = []
    for _ in range(k):
        rows = [(1.0, d, e, cp, strike * 1000.0, data.draw(iv), "0")
                for cp in ("C", "P") for strike in (85.0, 95.0, 105.0, 115.0)
                for _ in range(data.draw(st.integers(1, 3)))]  # 1 to 3 quotes of a strike within the slice
        pieces.append(pl.DataFrame(rows, schema=m.SLIM_COLUMNS, orient="row"))
    spot = pl.DataFrame([(1, d, 100.0)], schema=["secid", "date", "spot"], orient="row")
    new = combine_brackets(pl.concat([skew_brackets(p, spot) for p in pieces]))
    ref = _ref_combine(pl.concat([_ref_brackets(p, spot) for p in pieces]))
    assert (ref["n"] >= k).all()  # every bracket pooled across all k slices
    assert_frame_equal(new.sort(_BKEYS), ref.sort(_BKEYS), check_exact=True)
    assert_frame_equal(skew_fields(new, spot), _ref_skew_fields(ref, spot), check_exact=True)


class _PartsLake:
    """In-memory archive for ``skew_year``: parquet blobs listed with a size and an ETag."""

    def __init__(self, frames: dict[str, pl.DataFrame]):
        self.blobs = {}
        for key, df in frames.items():
            buf = io.BytesIO()
            df.write_parquet(buf)
            self.blobs[key] = buf.getvalue()

    def list_keys(self, prefix):
        return [type("K", (), {"key": k, "size": len(b), "etag": f"v-{k}"}) for k, b in sorted(self.blobs.items())
                if k.startswith(prefix)]

    def get_bytes(self, key):
        return self.blobs[key]

    def get_range(self, key, start, end, etag):
        assert etag == f"v-{key}"
        return self.blobs[key][start:end]


def test_a_call_strike_quoted_in_three_parts_keeps_the_published_skew():
    # review of PR #93: three parts quoting the 95 call at 0.2, 0.4 and 0.6 gave 0.10000000000000003 on main and
    # 0.09999999999999998 with the pooled sum taken outside the original aggregation
    d, e = D0, D0 + dt.timedelta(days=30)
    other = [(1.0, d, e, "C", 85_000.0, 0.5, "0"), (1.0, d, e, "C", 115_000.0, 0.3, "0"),
             (1.0, d, e, "P", 85_000.0, 0.55, "0"), (1.0, d, e, "P", 95_000.0, 0.45, "0"),
             (1.0, d, e, "P", 115_000.0, 0.35, "0")]
    parts = [pl.DataFrame(([(1.0, d, e, "C", 95_000.0, v, "0")] + (other if i == 0 else [])), schema=m.SLIM_COLUMNS,
                          orient="row") for i, v in enumerate((0.2, 0.4, 0.6))]
    closes = pl.DataFrame([(1.0, d, 100.0)], schema=["secid", "date", "close"], orient="row")
    slim = f"{m.OM_PREFIX}opprcd_slim2021/"
    lake = _PartsLake({**{f"{slim}part-{i:04d}.parquet": p for i, p in enumerate(parts)},
                       f"{m.OM_PREFIX}secprd2021/part-0000.parquet": closes})
    id_map = pl.DataFrame({"sec_id": [10], "id_type": ["om_secid"], "id_value": ["1"],
                           "valid_from": [dt.date(2000, 1, 1)], "valid_to": [None]},
                          schema_overrides={"valid_to": pl.Date})
    spot = pl.DataFrame([(1, d, 100.0)], schema=["secid", "date", "spot"], orient="row")
    want = map_secid(_ref_skew_fields(_ref_combine(pl.concat([_ref_brackets(p, spot) for p in parts])), spot),
                     id_map).sort("date", "sec_id")
    got = skew_year(lake, 2021, id_map)
    assert_frame_equal(got.select(want.columns), want, check_exact=True)


def test_the_fallback_paths_are_taken():
    # a second quote at a strike, a cp flag outside C/P, a null cp flag next to an in-range secid that packs above
    # 2^53, and a 5000-day expiry each leave the packed-key fast path
    d, e = D0, D0 + dt.timedelta(days=30)
    base = [(1.0, d, e, "C", 90_000.0, 0.3, "0"), (1.0, d, e, "C", 110_000.0, 0.2, "0")]
    spot = pl.DataFrame([(1, d, 100.0)], schema=["secid", "date", "spot"], orient="row")
    big = [(float(2 ** 32), d, e, cp, k, v, "0") for cp in ("C", "P") for k, v in ((90_000.0, 0.3), (110_000.0, 0.2))]
    spot = spot.vstack(pl.DataFrame([(2 ** 32, d, 100.0)], schema=["secid", "date", "spot"], orient="row"))
    for extra in [(1.0, d, e, "C", 90_000.0, 0.5, "0"), (1.0, d, e, "X", 90_000.0, 0.5, "0"),
                  (1.0, d, e, None, 90_000.0, 0.5, "0"), (1.0, d, d + dt.timedelta(days=5000), "C", 90_000.0, 0.5, "0")]:
        opt = pl.DataFrame(base + big + [extra], schema=m.SLIM_COLUMNS, orient="row")
        ref = _ref_brackets(opt, spot)
        assert_frame_equal(skew_brackets(opt, spot).sort(_BKEYS, nulls_last=True), ref.sort(_BKEYS, nulls_last=True),
                           check_exact=True)
        assert_frame_equal(skew_fields(skew_brackets(opt, spot), spot), _ref_skew_fields(ref, spot), check_exact=True)


class _Lake:
    """One object whose version can be replaced (same size or not) after a given number of ranged reads; a read
    pinned to an ETag that is no longer current fails as S3's If-Match does."""

    def __init__(self, blob: bytes, replacement: bytes | None = None, replace_after: int = 0):
        self.versions = [blob] if replacement is None else [blob, replacement]
        self.current, self.calls, self.replace_after, self.ranges = 0, 0, replace_after, []
        self.lock = threading.Lock()

    def get_range(self, key, start, end, etag):
        with self.lock:
            if self.calls == self.replace_after and len(self.versions) > 1:
                self.current = 1
            self.calls += 1
            if etag != f"v{self.current}":
                raise InputChanged(f"{key} changed after it was listed with ETag {etag}")
            self.ranges.append((start, end))
            return self.versions[self.current][start:end]


@settings(max_examples=60, deadline=None)
@given(st.binary(max_size=64), st.integers(1, 9))
def test_fetch_parallel_returns_the_whole_object_in_order(blob, streams):
    lake = _Lake(blob, replace_after=-1)
    assert fetch_parallel(lake, "k", len(blob), "v0", streams) == blob
    assert sum(b - a for a, b in lake.ranges) == len(blob)  # every byte read once


@settings(max_examples=100, deadline=None)
@given(st.binary(min_size=1, max_size=64), st.data(), st.integers(1, 9))
def test_fetch_parallel_never_joins_two_versions_of_an_object(blob, data, streams):
    # a same-size replacement landing before any one of the ranged reads (or after all): the read fails or returns
    # the listed version, never a mix
    other = data.draw(st.binary(min_size=len(blob), max_size=len(blob)))
    lake = _Lake(blob, other, replace_after=data.draw(st.integers(0, streams)))
    try:
        got = fetch_parallel(lake, "k", len(blob), "v0", streams)
    except InputChanged:
        return
    assert got == blob


def test_fetch_parallel_refuses_a_short_read():
    lake = _Lake(b"x" * 100, replace_after=-1)
    with pytest.raises(ValueError, match="changed during the read"):
        fetch_parallel(lake, "k", 120, "v0", 4)
