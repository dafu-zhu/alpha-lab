"""ENG-640: a screen's three simulations share one window's data and keep it once, with every number unchanged.

The reference is ``main``'s formulation (before ENG-640), restated here: the inputs shifted, then masked, as two
frames; the PnL returns and the vwap fill ratios converted from the store's frames on every run; steps 10-11 over
whole matrices. The new path must give the same bits for random stores, expressions, universes, settings and
conventions, from a cold store or one warmed by the other runs of the window, and keep a lean store's caches to the
window's own data however many securities the universe holds.
"""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, example, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from alphalab.sim import engine as E
from alphalab.sim.engine import simulate
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

SLOW = dict(deadline=None, suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])


def _bits(a) -> np.ndarray:
    """Bit patterns, NaN canonical: equal arrays are the same numbers bit for bit (-0.0 is not 0.0)."""
    a = np.asarray(a, dtype=np.float64)
    return np.where(np.isnan(a), np.nan, a).view(np.int64)


def _same(a, b) -> bool:
    return np.shape(a) == np.shape(b) and np.array_equal(_bits(a), _bits(b))


# -- main's formulation ---------------------------------------------------------------------------------------------


def _old_shift_mask(df: pl.DataFrame, n: int, member: pl.DataFrame) -> pl.DataFrame:
    shifted = df if n == 0 else df.select(pl.col("date"), pl.exclude("date").shift(n))
    return shifted.select(pl.col("date"), *[pl.when(member[c]).then(pl.col(c)).alias(c) for c in shifted.columns[1:]])


def _old_book(w, ret, fill, lag, first):
    held = np.zeros_like(w)
    if lag < len(w):
        held[lag:] = w[: len(w) - lag]
    pnl = np.einsum("ij,ij->i", held, ret[: len(w)])
    if fill is not None:
        pnl = pnl + np.einsum("ij,ij->i", np.diff(w, axis=0, prepend=0.0), fill)
    book = held.copy()
    book[:first] = 0.0
    return pnl, np.abs(np.diff(book, axis=0, prepend=0.0)).sum(axis=1)


def _old_simulate(expr, settings, store, conv, universe_override=None, read_until=None):
    """``main``'s ``simulate`` steps 10-13 (its own conversions of the store's frames) on the weights of steps 1-9."""
    start, end = date.fromisoformat(settings.startDate), date.fromisoformat(settings.endDate)
    cal = store.sessions(date.min, end)
    i0 = int(np.searchsorted(cal, np.datetime64(start, "D")))
    sess = cal[max(0, i0 - E.WARMUP_SESSIONS):]
    lo, universe, lag = sess[0].item(), universe_override or settings.universe, conv.pnl_lag
    cols, w = E._weights(expr, settings, store, conv, universe, lo, end)
    nxt = store.sessions(end + timedelta(days=1), read_until or date.max)[:1]
    rets = store.load("returns", lo, nxt[0].item() if len(nxt) else end)
    ret = E._finite_or_zero(E._matrix(rets, cols))
    fill = None
    if conv.execution == "vwap":
        px = E._matrix(store.load("_vwap_all" if conv.vwap_source == "all" else "vwap", lo, end), cols)
        with np.errstate(divide="ignore", invalid="ignore"):
            fill = E._finite_or_zero(E._matrix(store.load("close", lo, end), cols) / px - 1.0)
    pnl, traded = _old_book(w, ret, fill, lag, int(np.searchsorted(sess, np.datetime64(start, "D"))))
    keep = E._kept(sess, start, conv.excluded_windows)
    ext_days, ext_pnl = sess[keep], pnl[keep]
    if len(nxt) and E._kept(nxt, start, conv.excluded_windows)[0]:
        if lag == 0:
            cols_n, w_n = E._weights(expr, settings, store, conv, universe, lo, nxt[0].item())
            extra = float(w_n[-1] @ E._finite_or_zero(E._matrix(rets, cols_n)[-1]))
        else:
            extra = float(w[len(w) - lag] @ ret[-1]) if lag <= len(w) else 0.0
        ext_days, ext_pnl = np.append(ext_days, nxt), np.append(ext_pnl, extra)
    w = w[keep]
    return {"dates": sess[keep], "weights": w, "pnl": pnl[keep], "ext_days": ext_days, "ext_pnl": ext_pnl,
            "traded": traded[keep], "long": (w > 0).sum(axis=1), "short": (w < 0).sum(axis=1), "cols": cols}


def _same_run(new, old, weights=True) -> bool:
    ok = (np.array_equal(np.array(new.dates, dtype="datetime64[D]"), old["dates"])
          and _same(new.pnl["pnl"].to_numpy(), old["pnl"]) and _same(new.traded.to_numpy(), old["traded"])
          and np.array_equal(new.pnl_extended["date"].to_numpy(), old["ext_days"])
          and _same(new.pnl_extended["pnl"].to_numpy(), old["ext_pnl"])
          and np.array_equal(new.long_count.to_numpy(), old["long"])
          and np.array_equal(new.short_count.to_numpy(), old["short"]))
    if weights:
        return ok and new.weights.columns[1:] == old["cols"] and _same(new.weights.drop("date").to_numpy(),
                                                                         old["weights"])
    return ok and new.weights.columns == ["date"] and new.weights.height == len(old["dates"])


# -- random stores --------------------------------------------------------------------------------------------------


def _sessions(n: int) -> list[date]:
    out, d = [], date(2020, 12, 1)
    while len(out) < n:  # weekdays across a year boundary: two year files per field
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


@st.composite
def stores(draw, max_secs=7):
    n_days, n_secs = draw(st.integers(25, 45)), draw(st.integers(2, max_secs))
    seed = draw(st.integers(0, 2**31 - 1))
    return n_days, n_secs, seed


def _build(root, n_days, n_secs, seed, fields=("returns", "close", "vwap", "_vwap_all")) -> tuple[FeatureStore, list]:
    rng = np.random.default_rng(seed)
    days, secs = _sessions(n_days), tuple(range(1, n_secs + 1))
    write_calendar(root, days)

    def mat(scale, positive=False, null=0.15):
        v = rng.standard_normal((n_days, n_secs)) * scale
        v = np.abs(v) + 1.0 if positive else v
        v[rng.random((n_days, n_secs)) < 0.02] = 0.0  # exact zeros: signs of zero products
        # the first security is never null: every field has a file for every year of the calendar
        return [[None if j and rng.random() < null else float(x) for j, x in enumerate(row)] for row in v]

    for f in fields:
        put_matrix(root, f, days, mat(0.02) if f == "returns" else mat(10.0, positive=True), secs)
    put_matrix(root, "sector", days, [[int(s % 3) for s in secs]] * n_days, secs, pl.Int64)
    member = {"top3000": 0.8, "top1000": 0.5, "top500": 0.3}
    for name, p in member.items():
        rows = [(d, s) for d in days for s in secs if rng.random() < p]
        put_universe(root, name, rows or [(days[0], secs[0])])
    return FeatureStore(root), days


EXPRESSIONS = ("rank(-ts_sum(returns, 5))", "-returns", "ts_mean(close, 3) / close", "zscore(ts_delta(close, 2))",
               "rank(vwap) - rank(close)", "group_neutralize(returns, sector)", "1")


@st.composite
def runs(draw):
    s = SimSettings(startDate="2020-12-15", endDate="2021-01-20", delay=draw(st.sampled_from((0, 1))),
                    decay=draw(st.integers(0, 3)),
                    neutralization=draw(st.sampled_from(("NONE", "MARKET", "SECTOR"))),
                    truncation=draw(st.sampled_from((0.0, 0.3, 0.6))),
                    pasteurization=draw(st.sampled_from(("ON", "OFF"))))
    execution = draw(st.sampled_from(("close", "vwap")))
    mode = draw(st.sampled_from(E.TRUNCATION_MODES))
    conv = Conventions(booksize=1000.0, excluded_windows=draw(st.sampled_from(((), (("2021-01-04", "2021-01-06"),)))),
                       execution=execution, pnl_lag=1 if execution == "vwap" else draw(st.sampled_from((0, 1))),
                       truncation_mode=mode, decay_stage="before_neutralize" if mode == "clip_once_pre_neutralize"
                       else draw(st.sampled_from(E.DECAY_STAGES)),
                       pasteurize_scope=draw(st.sampled_from(E.PASTEURIZE_SCOPES)),
                       vwap_source=draw(st.sampled_from(E.VWAP_SOURCES)), price_adjustment="raw")
    read_until = draw(st.sampled_from((None, date(2021, 1, 20), date(2021, 1, 22))))
    return draw(st.sampled_from(EXPRESSIONS)), s, conv, read_until


@hyp_settings(max_examples=30, **SLOW)
@given(data=stores(), run=runs(), lean=st.booleans())
def test_a_screens_runs_give_mains_numbers_cold_or_warm(tmp_path_factory, data, run, lean):
    """Each run of a screen (the universe, then each sub-universe, sharing the store's window data) gives the numbers
    of ``main``'s formulation on a fresh store, bit for bit; a run without weights keeps every other series."""
    expr, s, conv, read_until = run
    store, _ = _build(tmp_path_factory.mktemp("s"), *data)
    store.lean = lean
    for u in (None, "TOP1000", "TOP500", None):  # the last one reads only what the store has cached
        ref, _ = _build(tmp_path_factory.mktemp("r"), *data)
        keep = u is None
        try:
            old = _old_simulate(expr, s, ref, conv, u, read_until)
        except Exception as e:  # main refuses it: so must the new path, the same way
            with pytest.raises(type(e)):
                simulate(expr, s, store, conv, u, read_until, keep_weights=keep)
            continue
        new = simulate(expr, s, store, conv, u, read_until, keep_weights=keep)
        assert _same_run(new, old, weights=keep), (expr, s, conv, u)


def _rows(q_max: int = 2):
    """Row counts around whole blocks: q blocks of ``_BOOK_ROWS`` plus a remainder of 0-5 rows (a lone last row)."""
    return st.builds(lambda q, r: max(1, q * E._BOOK_ROWS + r), st.integers(0, q_max), st.integers(0, 5))


WIDE = (8193, 9001, 16385)  # rows wider than numpy's 8192-element buffer: a lone row is reduced in another order


@hyp_settings(max_examples=80, deadline=None)
@given(n=st.one_of(st.integers(1, 700), _rows()), k=st.one_of(st.integers(1, 40), st.sampled_from(WIDE)),
       seed=st.integers(0, 2**31 - 1), lag=st.integers(0, 3), first=st.integers(0, 720), vwap=st.booleans())
@example(n=600, k=9001, seed=7, lag=1, first=300, vwap=True)  # several blocks, rows wider than numpy's buffers
@example(n=257, k=9001, seed=7, lag=1, first=256, vwap=True)  # review of PR #99: a one-row last block
@example(n=513, k=16385, seed=1, lag=0, first=0, vwap=False)
@example(n=257, k=3, seed=1, lag=0, first=0, vwap=False)
def test_book_blocks_are_the_whole_matrix_formulas(n, k, seed, lag, first, vwap):
    if k in WIDE and n > 2 * E._BOOK_ROWS + 5:  # keep the wide cases small: two blocks and a remainder
        n = E._BOOK_ROWS + n % 6
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, k)) * (rng.random((n, k)) < 0.6)
    w[rng.random((n, k)) < 0.05] = -0.0
    rows = n + int(rng.integers(0, 2))  # with the session after endDate, or not
    ret = rng.standard_normal((rows, k)) * 0.01
    ret[rng.random((rows, k)) < 0.1] = 0.0
    fill = rng.standard_normal((n, k)) * 0.001 if vwap else None
    new = E._book(w, ret, fill, lag, min(first, n))
    old = _old_book(w, ret, fill, lag, min(first, n))
    assert _same(new[0], old[0]) and _same(new[1], old[1])


@given(n=st.one_of(st.integers(1, 3 * E._BOOK_ROWS + 3), _rows(3)), size=st.integers(2, 300))
def test_blocks_cover_every_row_once_and_never_leave_a_lone_row(n, size):
    blocks = E._blocks(n, size)
    assert [a for a, _ in blocks] == [0] + [b for _, b in blocks[:-1]] and blocks[-1][1] == n
    assert all(1 <= b - a <= size + 1 for a, b in blocks)
    assert all(b - a >= 2 for a, b in blocks) or n == 1


@hyp_settings(max_examples=30, **SLOW)
@given(data=stores(), delay=st.integers(0, 3), dtype=st.sampled_from((pl.Float64, pl.Int64)))
def test_one_pass_shift_and_mask_is_shift_then_mask(tmp_path_factory, data, delay, dtype):
    store, days = _build(tmp_path_factory.mktemp("m"), *data, fields=("returns", "close"))
    lo, hi = days[0], days[-1]
    member = store.universe("TOP1000", lo, hi)
    frame = store.load("sector" if dtype == pl.Int64 else "close", lo, hi)
    assert E._mask(frame, member, delay).equals(_old_shift_mask(frame, delay, member))


@hyp_settings(max_examples=30, **SLOW)
@given(data=stores(), cut=st.integers(0, 20), pick=st.integers(0, 2**31 - 1), lean=st.booleans())
def test_store_matrix_is_the_frames_conversion(tmp_path_factory, data, cut, pick, lean):
    """``matrix`` gives the numbers of converting ``load``'s frame (C order, so row sums group alike), read-only."""
    store, days = _build(tmp_path_factory.mktemp("x"), *data, fields=("returns", "close"))
    store.lean = lean
    lo, hi = days[cut % len(days)], days[-1]
    cols = store.columns(lo, hi)
    rng = np.random.default_rng(pick)
    some = [c for c in cols if rng.random() < 0.7] or cols
    for field in ("returns", "sector"):
        for want in (None, some):
            got = store.matrix(field, lo, hi, want)
            ref = E._matrix(store.load(field, lo, hi), cols if want is None else want)
            assert _same(got, ref) and got.flags["C_CONTIGUOUS"] and not got.flags["WRITEABLE"]


def _cached_bytes(store: FeatureStore) -> dict[str, int]:
    def size(v):
        parts = v if isinstance(v, tuple) else (v,)
        return sum(getattr(x, "nbytes", 0) or (x.estimated_size() if isinstance(x, pl.DataFrame) else 0)
                   for x in parts)

    return {name: sum(size(v) for v in getattr(store, name).values())
            for name in ("_years", "_uyears", "_arrays", "_frames", "_derived")}


@hyp_settings(max_examples=6, **SLOW)
@given(n_secs=st.sampled_from((4, 16, 64)), seed=st.integers(0, 2**31 - 1))
def test_a_lean_screen_keeps_one_windows_data_whatever_the_universe_size(tmp_path_factory, n_secs, seed):
    """After a screen on a lean store, the store holds no year files, member lists or frame arrays, and what it keeps
    is a fixed number of window matrices: the PnL returns, the fill ratios, the input frames and the masks."""
    store, days = _build(tmp_path_factory.mktemp("b"), 45, n_secs, seed, fields=("returns", "close", "vwap"))
    store.lean = True
    s = SimSettings(startDate="2020-12-15", endDate="2021-01-20", delay=1, neutralization="MARKET")
    conv = Conventions(booksize=1000.0, excluded_windows=(), execution="vwap", pnl_lag=1,
                       truncation_mode="clip_once_pre_neutralize")
    for u in (None, "TOP1000", "TOP500"):
        simulate("rank(-ts_sum(returns, 5))", s, store, conv, u, keep_weights=u is None)
    held = _cached_bytes(store)
    rows, cols = len(store.sessions(days[0], date(2021, 1, 20))), len(store.columns(days[0], date(2021, 1, 20)))
    one = (rows + 1) * cols * 8  # a window matrix, with the session after endDate the PnL returns hold
    assert held["_years"] == held["_uyears"] == held["_arrays"] == 0
    assert held["_derived"] <= 2 * one  # the PnL returns and the fill ratios
    assert held["_frames"] <= 3 * one  # the returns input frame (values and validity) and three Boolean masks
    assert len(store._derived) == 2


def test_with_universes_view_of_a_lean_store_is_lean(tmp_path):
    store, _ = _build(tmp_path, 25, 3, 1)
    store.lean = True
    assert store.with_universes({}).lean and not FeatureStore(tmp_path).lean


REFRESHED = ("returns", "close", "vwap")  # the PnL returns and the fill ratios are computed from these
PATHS = ("first listing", "pin after listing", "sync")


def _lake_store(tmp_path_factory, data, seed, path):
    """A lake-backed store whose mirror holds version A of ``REFRESHED`` (stale values: another seed), and a plain
    store holding version B (``data``'s values), with the same calendar, universes and other fields. ``path`` sets
    where B comes from once the store drops its reads: "first listing", S3 holds B and the mirror stale copies of
    it; "pin after listing", the A files are local-only, rebuilt as B by ``refresh``; "sync", S3 holds A until
    ``refresh`` publishes B. Returns (store, B store, refresh)."""
    from tests.unit.sim.conftest import FakeLake

    b_root, a_root, lake_root = (tmp_path_factory.mktemp(n) for n in ("b", "a", "lake"))
    b_store, _ = _build(b_root, *data)
    _build(a_root, data[0], data[1], seed)  # other values for every field, same dates and securities
    files = sorted(f.relative_to(b_root).as_posix() for f in b_root.rglob("*") if f.is_file())
    refreshed = [r for r in files if r.split("/")[0] == "features" and r.split("/")[1] in REFRESHED
                 and r.endswith(".parquet")]
    assert all((a_root / r).is_file() for r in refreshed)  # the fixture holds every year file on both sides
    etag = {r: f"e-{r.replace('/', '-')}" for r in files}
    remote = {f"alphalab/{r}": ((b_root / r).read_bytes(), etag[r]) for r in files
              if r.startswith("features/") and r.endswith(".parquet") and (path != "pin after listing"
                                                                       or r not in refreshed)}
    if path == "sync":  # S3 holds A for now
        remote.update({f"alphalab/{r}": ((a_root / r).read_bytes(), "a" + etag[r]) for r in refreshed})
    lake = FakeLake(lake_root, remote)
    mirror = lake.local_path("alphalab")
    for r in files:  # calendar and universes local-only; features as mirror copies, A for the refreshed fields
        dst = mirror / r
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(((a_root if r in refreshed else b_root) / r).read_bytes())
        if f"alphalab/{r}" in remote:
            tag = {"first listing": "e-old", "sync": "a" + etag[r]}.get(path) if r in refreshed else etag[r]
            dst.with_name(dst.name + ".etag").write_text(tag)

    def refresh():
        if path == "pin after listing":  # a local rebuild of the local-only files
            for r in refreshed:
                (mirror / r).write_bytes((b_root / r).read_bytes())
        elif path == "sync":  # B published in S3
            remote.update({f"alphalab/{r}": ((b_root / r).read_bytes(), etag[r]) for r in refreshed})

    return FeatureStore(mirror, lake), b_store, refresh


@hyp_settings(max_examples=15, **SLOW)
@given(data=stores(max_secs=5), seed=st.integers(0, 2**31 - 1), lean=st.booleans(), path=st.sampled_from(PATHS),
       sub=st.booleans())
@example(data=(25, 2, 0), seed=872, lean=False, path="first listing", sub=False)  # re-check of PR #99: a null year
def test_no_cached_value_outlives_the_feature_data_it_was_computed_from(tmp_path_factory, data, seed, lean, path,
                                                                        sub):
    """A store warmed on version A of the PnL returns, close and vwap inputs, whose inputs then become version B and
    which then drops its cached reads, by each path independently (its first S3 listing; a fingerprint of the
    rebuilt files after a listing; ``sync`` after S3 changed), runs as a store that only ever saw B: no PnL
    return, fill ratio, array or frame of A is reused (review of PR #99: the first listing left the PnL returns
    and fill ratios cached)."""
    store, b_store, refresh = _lake_store(tmp_path_factory, data, seed, path)
    store.lean = lean
    if path != "first listing":
        store.year_files("returns", [1999])  # the listing first: only the path under test can drop the reads
    s = SimSettings(startDate="2020-12-15", endDate="2021-01-20", delay=1, neutralization="MARKET")
    conv = Conventions(booksize=1000.0, excluded_windows=(), execution="vwap", pnl_lag=1,
                       truncation_mode="clip_once_pre_neutralize")
    expr, u = "rank(-ts_sum(returns, 5))", "TOP1000" if sub else None
    simulate(expr, s, store, conv, u)  # reads A and caches it, the PnL returns and fill ratios included
    assert len(store._derived) == 2
    refresh()
    if path == "first listing":
        store.year_files("returns", [1999])  # takes the listing, pins nothing
    elif path == "pin after listing":
        for f in REFRESHED:
            store.year_files(f)
    else:
        store.sync()
    got, want = simulate(expr, s, store, conv, u), simulate(expr, s, b_store, conv, u)
    assert _same(got.pnl["pnl"].to_numpy(), want.pnl["pnl"].to_numpy())
    assert _same(got.pnl_extended["pnl"].to_numpy(), want.pnl_extended["pnl"].to_numpy())
    assert _same(got.traded.to_numpy(), want.traded.to_numpy())
    assert _same(got.weights.drop("date").to_numpy(), want.weights.drop("date").to_numpy())
