"""BRAIN-style simulation of one FASTEXPR expression on the local FeatureStore.

Steps 4-12 run as numpy operations on the aligned sessions × sec_id matrix (the store's window columns):

 1. Load the referenced fields for [start - 300 sessions, end], clipped at the first calendar session, with
    ``conv.price_adjustment`` (back-adjusted levels are as of the store's last session: a look-ahead in levels,
    as in BRAIN); ``vwap`` is read from ``_vwap_all`` when ``conv.vwap_source == "all"``.
 2. Shift every input by ``settings.delay`` sessions (rows). The neutralization group field is an input too and is
    shifted; the universe mask is not (membership on a session is already point-in-time for that session).
 3. Evaluate ``prepare(expr)`` with the DSL. VECTOR fields (list per cell, ``store.load_vector``) are shifted and
    masked like any input but may only appear as the whole first argument of ``vec_avg`` / ``vec_sum``. With pasteurization ON and ``conv.pasteurize_inputs``, the universe
    mask of each (shifted) row applies by ``conv.pasteurize_scope``: "inputs" nulls every non-group input (not in
    ``GROUP_INPUTS``) outside its row's members before the DSL, so time-series operators see no history from before
    a stock joined; "operators" (BRAIN, calibration batch 4) leaves the inputs whole and nulls, row by row, what the
    cross-sectional and group operators (``MASKED_OPERATORS``) receive, so ``ts_delay(close, 20)`` reads pre-entry
    history while ``rank`` still ranks only that row's members. Group fields are never masked. This mask is the only
    thing ``settings.pasteurization`` controls.
 4. +-inf -> null.
 5. Universe mask, always applied: null outside ``universe_override`` or else ``settings.universe``, so positions
    exist only in universe members (also with pasteurization OFF and in sub-universe runs). A file-backed universe
    must have been built under ``conv.universe_rule`` (its meta's rule), else ``ValueError``.
 6. Linear decay ``n = settings.decay > 0`` at ``conv.decay_stage``: weights n, n-1, ..., 1 over today and the
    previous n-1 values, renormalised over the non-null ones; a null today stays null (no carried position).
    Stages: "before_neutralize" (on the alpha), "after_neutralize", "after_scale" (on the booksize-scaled
    weights, which are then scaled again).
 7. Neutralize: MARKET subtracts the row mean of non-null values; SECTOR/INDUSTRY/SUBINDUSTRY subtract the group
    mean using the group field (a null group code -> null); NONE does nothing.
 8. Scale each row to sum|w| = booksize; an all-null or all-zero row gets weights 0. Null -> weight 0 from here
    on (nanHandling OFF).
 9. Truncate at cap = truncation × booksize (truncation <= 0: off). "clip_rescale_iter" clips and rescales to
    booksize until max|w| <= cap + 1e-9, at most 50 times; when the cap cannot be met (fewer than 1/truncation
    names) the row is left clipped (max|w| <= cap) with sum|w| < booksize. "clip_once" clips without rescaling.
    "clip_once_pre_neutralize" (BRAIN, batch-2 calibration) moves the cap before step 7: the decayed alpha is
    scaled to booksize, clipped once at the cap, neutralized (nulls stay null and out of the mean) and scaled to
    booksize again, with no second clip; so a name can end above the cap (a lone name takes the whole book).
10. pnl_t = sum_i w_{t-pnl_lag,i} · returns_{t,i}, ``returns`` unshifted and unadjusted, null and +-inf returns -> 0.
    With ``conv.execution == "vwap"`` (BRAIN, batch-2 calibration; needs pnl_lag 1) the session's trades fill at its
    vwap (``conv.vwap_source``) and are marked to its close: pnl_t += sum_i (w_{t,i} - w_{t-1,i}) · (close_{t,i} /
    vwap_{t,i} - 1), unshifted raw prices; a null or non-finite ratio counts as a fill at the close (0). The
    extended session (step 13) carries no execution term.
11. traded_t = sum|h_t - h_{t-1}|, the change in the book held on row t (h_t = w_{t-pnl_lag}), starting flat:
    h is 0 before startDate, so the first in-window row counts the whole initial build and warm-up trading is
    never counted (BRAIN: its IS turnover is the build plus its daily turnover recordset, over the PnL days).
12. Trim to [startDate, endDate] and drop ``conv.excluded_windows`` (inclusive): rows removed, PnL not carried.
13. ``pnl_extended`` = ``pnl`` plus the first calendar session after endDate (BRAIN's overall IS stats include
    it), unless that session is excluded, the calendar ends at endDate or the session is after ``read_until``. Its PnL is the held weights times that
    session's returns: the in-window weights row ``pnl_lag`` sessions back, or for ``pnl_lag = 0`` the session's own
    weights from a second pass of steps 1-9 through it (so a ``pnl_lag = 0`` run costs about 2.5x a lag-1 run).
    Inputs for the in-window rows are still loaded through endDate only; back-adjustment is anchored at the
    store's last calendar session (``FeatureStore`` docstring), not at the window end, so every in-window row is
    exactly what it was and the same whatever endDate is.

unitHandling is not checked (warn-only in the spec); nanHandling ON is not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl

from alphalab.dsl import compute, operators
from alphalab.dsl.parser import _evaluate
from alphalab.sim.expr import prepare, referenced_fields, variable_names, vector_misuse
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore

WARMUP_SESSIONS = 300
MAX_TRUNCATION_ITER = 50
CAP_TOL = 1e-9
GROUP_FIELDS = {"SECTOR": "sector", "INDUSTRY": "industry", "SUBINDUSTRY": "subindustry"}
# group-code fields (features_pv1 GROUPS + exchange + CONSTANTS): never pasteurized as inputs
GROUP_INPUTS = frozenset({"sector", "industry", "subindustry", "exchange", "market", "country", "currency"})
NEUTRALIZATIONS = ("NONE", "MARKET", *GROUP_FIELDS)
DECAY_STAGES = ("before_neutralize", "after_neutralize", "after_scale")
TRUNCATION_MODES = ("clip_rescale_iter", "clip_once", "clip_once_pre_neutralize")
VWAP_SOURCES = ("rth", "all")
EXECUTIONS = ("close", "vwap")
PASTEURIZE_SCOPES = ("inputs", "operators")
# operators whose first argument is masked to each row's universe members under pasteurize_scope "operators"
MASKED_OPERATORS = frozenset({
    "rank", "zscore", "scale", "normalize", "quantile", "winsorize", "bucket",
    "group_neutralize", "group_zscore", "group_scale", "group_rank", "group_mean", "group_backfill",
})


def _member_ops(member: pl.DataFrame) -> SimpleNamespace:
    """The DSL operator namespace with ``MASKED_OPERATORS`` seeing only each row's universe members.

    Built once per evaluation with stable function objects: the DSL evaluator registers the namespace's callables
    (``dir(ops)``) to know which calls take DataFrames.
    """

    def masked(f):
        def g(x, *args, **kwargs):
            if isinstance(x, pl.DataFrame) and x.height == member.height:
                x = _mask(x, member)
            return f(x, *args, **kwargs)

        return g

    ns = {n: getattr(operators, n) for n in dir(operators) if not n.startswith("_")}
    return SimpleNamespace(**{n: masked(f) if n in MASKED_OPERATORS else f for n, f in ns.items()})


@dataclass(frozen=True, eq=False)
class SimResult:
    """Daily series over [startDate, endDate] minus the excluded windows, all aligned with ``dates``."""

    dates: list[date]
    weights: pl.DataFrame  # date + str(sec_id) columns, dollars; 0.0 where there is no position
    pnl: pl.DataFrame  # date, pnl (daily dollars, not cumulative)
    pnl_extended: pl.DataFrame  # pnl plus the first session after endDate, when the calendar has it
    traded: pl.Series  # dollars traded
    long_count: pl.Series
    short_count: pl.Series
    settings: SimSettings
    conventions: Conventions


def _validate(s: SimSettings, c: Conventions) -> None:
    for name, val, ok in [
        ("neutralization", s.neutralization, NEUTRALIZATIONS),
        ("pasteurization", s.pasteurization, ("ON", "OFF")),
        ("decay_stage", c.decay_stage, DECAY_STAGES),
        ("truncation_mode", c.truncation_mode, TRUNCATION_MODES),
        ("vwap_source", c.vwap_source, VWAP_SOURCES),
        ("execution", c.execution, EXECUTIONS),
        ("pasteurize_scope", c.pasteurize_scope, PASTEURIZE_SCOPES),
        ("region", s.region, ("USA",)),
    ]:
        if val not in ok:
            raise ValueError(f"{name} must be one of {ok}, got {val!r}")
    if s.nanHandling != "OFF":
        raise NotImplementedError(f"nanHandling {s.nanHandling!r} is not implemented (OFF only)")
    if min(s.delay, s.decay, c.pnl_lag) < 0:
        raise ValueError("delay, decay and pnl_lag must be >= 0")
    if c.execution == "vwap" and c.pnl_lag != 1:
        raise ValueError("execution 'vwap' needs pnl_lag 1 (a row's weights are traded on that row's session)")
    if c.truncation_mode == "clip_once_pre_neutralize" and c.decay_stage != "before_neutralize":
        raise ValueError("truncation_mode 'clip_once_pre_neutralize' needs decay_stage 'before_neutralize'")


def _shift(df: pl.DataFrame, n: int) -> pl.DataFrame:
    return df if n == 0 else df.select(pl.col("date"), pl.exclude("date").shift(n))


def _mask(df: pl.DataFrame, member: pl.DataFrame, shift: int = 0) -> pl.DataFrame:
    """Null ``df`` (out of place) where the aligned Boolean ``member`` frame is False; ``shift``: of
    ``_shift(df, shift)``, in the same pass (the mask itself is not shifted)."""
    def col(c: str) -> pl.Expr:
        return pl.col(c).shift(shift) if shift else pl.col(c)

    return df.select(pl.col("date"), *[pl.when(member[c]).then(col(c)).alias(c) for c in df.columns[1:]])


def _matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Fresh writable float64 sessions × cols array (null -> NaN); never a view of a cached store frame."""
    return np.array(df.select(pl.col(cols).cast(pl.Float64)).to_numpy(), dtype=np.float64, order="C")


def _finite_or_zero(a: np.ndarray) -> np.ndarray:
    """Null, NaN and +-inf -> 0 (a non-finite return earns nothing)."""
    return np.where(np.isfinite(a), a, 0.0)


def _decay(a: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return a
    ok = ~np.isnan(a)
    v = np.where(ok, a, 0.0)
    num, den = n * v, n * ok.astype(np.float64)
    for k in range(1, n):
        num[k:] += (n - k) * v[:-k]
        den[k:] += (n - k) * ok[:-k]
    return np.divide(num, den, out=np.full_like(a, np.nan), where=ok)


def _neutralize(a: np.ndarray, groups: np.ndarray | None) -> np.ndarray:
    """Subtract the mean of the non-null values of each row, or of each (row, group) when ``groups`` is given."""
    ok = ~np.isnan(a)
    if groups is None:
        cnt = ok.sum(axis=1)
        mean = np.divide(np.where(ok, a, 0.0).sum(axis=1), cnt, out=np.full(len(a), np.nan), where=cnt > 0)
        return a - mean[:, None]
    ok &= ~np.isnan(groups)
    vals, codes = a[ok], groups[ok]
    uniq = np.unique(codes)
    key = np.nonzero(ok)[0] * len(uniq) + np.searchsorted(uniq, codes)  # (row, group) cell id
    size = len(a) * len(uniq)
    mean = np.bincount(key, weights=vals, minlength=size) / np.maximum(np.bincount(key, minlength=size), 1)
    out = np.full_like(a, np.nan)
    out[ok] = vals - mean[key]
    return out


def _scale(a: np.ndarray, booksize: float) -> np.ndarray:
    gross = np.nansum(np.abs(a), axis=1)
    return a * np.divide(booksize, gross, out=np.zeros_like(gross), where=gross > 0)[:, None]


def _truncate(w: np.ndarray, cap: float, booksize: float, mode: str) -> np.ndarray:
    """Cap |w| in place (``w`` has no NaN); see module docstring step 9."""
    if cap <= 0:
        return w
    if mode == "clip_once":
        return np.clip(w, -cap, cap, out=w)
    idx = np.flatnonzero(np.abs(w).max(axis=1, initial=0.0) > cap + CAP_TOL)
    for _ in range(MAX_TRUNCATION_ITER):
        if idx.size == 0:
            return w
        sub = np.clip(w[idx], -cap, cap)
        sub *= (booksize / np.abs(sub).sum(axis=1))[:, None]  # > 0: each active row holds a name at the cap
        w[idx] = sub
        idx = idx[np.abs(sub).max(axis=1) > cap + CAP_TOL]
    w[idx] = np.clip(w[idx], -cap, cap)  # cap unreachable: leave clipped, sum|w| < booksize
    return w


_BOOK_ROWS = 256  # rows per block in _book


def _blocks(n: int, size: int) -> list[tuple[int, int]]:
    """[a, b) row ranges of ``size`` rows covering ``n`` rows; a lone last row is added to the range before it, so
    a range has one row only when ``n`` is 1."""
    out = [(a, min(a + size, n)) for a in range(0, n, size)]
    if len(out) > 1 and out[-1][1] - out[-1][0] == 1:
        out[-2:] = [(out[-2][0], n)]
    return out


def _book(w: np.ndarray, ret: np.ndarray, fill: np.ndarray | None, lag: int, first: int
          ) -> tuple[np.ndarray, np.ndarray]:
    """Steps 10-11 on the weights ``w`` (sessions x columns, NaN-free): the PnL of each row, the held book h_t =
    w_{t-lag} (0 on the first ``lag`` rows) times ``ret``'s row t, plus with ``fill`` the vwap term (w_t - w_{t-1}) x
    fill_t (w_{-1} = 0); and the dollars traded, sum |b_t - b_{t-1}| of the book b = h, flat before row ``first``
    (b_{-1} = 0). Computed in blocks of rows, each row with the same numpy reduction as over the whole matrices,
    so the numbers are those of the whole-matrix formulas without their full-size temporaries. No block has a single
    row unless the matrix has one: numpy reduces a lone row (its row axis dropped) in another order than a row of a
    larger array once rows are wider than its buffer, so a lone last row joins the block before it."""
    n, k = w.shape
    pnl, traded = np.empty(n), np.empty(n)

    def held(a: int, b: int, flat_before: int = 0) -> np.ndarray:  # rows a..b-1 of h, 0 before row flat_before
        out = np.zeros((b - a, k))
        s = max(a, lag, flat_before)
        if s < b:
            out[s - a:] = w[s - lag: b - lag]
        return out

    for a, b in _blocks(n, _BOOK_ROWS):
        pnl[a:b] = np.einsum("ij,ij->i", held(a, b), ret[a:b])
        if fill is not None:
            dw = np.diff(w[a - 1:b], axis=0) if a else np.diff(w[:b], axis=0, prepend=0.0)
            pnl[a:b] = pnl[a:b] + np.einsum("ij,ij->i", dw, fill[a:b])
        db = np.diff(held(a - 1, b, first), axis=0) if a else np.diff(held(0, b, first), axis=0, prepend=0.0)
        traded[a:b] = np.abs(db).sum(axis=1)
    return pnl, traded


def _kept(days: np.ndarray, start: date, windows: tuple[tuple[str, str], ...]) -> np.ndarray:
    ok = days >= np.datetime64(start, "D")
    for a0, b0 in windows:
        ok &= ~((days >= np.datetime64(a0, "D")) & (days <= np.datetime64(b0, "D")))
    return ok


def _weights(
    expr: str, settings: SimSettings, store: FeatureStore, conv: Conventions, universe: str, lo: date, hi: date
) -> tuple[list[str], np.ndarray]:
    """Steps 1-9 on the store window [lo, hi]: its columns and the truncated dollar weights (NaN-free)."""
    rows, delay, book = len(store.sessions(lo, hi)), settings.delay, conv.booksize
    cols = store.columns(lo, hi)
    member = store.universe(universe, lo, hi, rule=conv.universe_rule)
    pasteurize = settings.pasteurization == "ON" and conv.pasteurize_inputs
    mask_inputs = pasteurize and conv.pasteurize_scope == "inputs"
    ops = _member_ops(member) if pasteurize and conv.pasteurize_scope == "operators" else operators

    def field(name: str) -> pl.DataFrame:
        src = "_vwap_all" if name == "vwap" and conv.vwap_source == "all" else name
        raw = store.load_vector(src, lo, hi) if src in vectors else store.load(src, lo, hi, adjust=conv.price_adjustment)
        return _mask(raw, member, delay) if mask_inputs and name not in GROUP_INPUTS else _shift(raw, delay)

    known = store.fields()
    unknown = sorted(variable_names(expr) - known)
    if unknown:
        raise KeyError(f"unknown field(s) {', '.join(unknown)} in {expr!r}")
    used = sorted(referenced_fields(expr, known))
    vectors = {f for f in used if store.kind(f, lo, hi) == "VECTOR"}  # from the files the window reads
    if (bad := vector_misuse(expr, vectors)) is not None:
        raise ValueError(f"VECTOR field {bad} must be wrapped in vec_avg or vec_sum")
    if used:
        out = _evaluate(prepare(expr), {f: field(f) for f in used}, ops=ops).data
    else:  # constant expression ("1"): the constant for every universe member, as BRAIN does
        if ";" in expr or "\n" in expr.strip():
            raise ValueError(f"constant multi-statement expressions are not supported: {expr!r}")
        frame = _shift(store.load("close", lo, hi), delay)
        ones = frame.with_columns(pl.lit(1.0).alias(c) for c in frame.columns if c != "date")
        out = compute(f"({prepare(expr)}) * unit_", unit_=ones)
    if out.height != rows or out.columns[1:] != cols:
        raise ValueError(f"expression output {out.shape} is not aligned with the store window ({rows} rows)")
    a = _matrix(out, cols)
    a[~np.isfinite(a)] = np.nan
    a[~member.select(cols).to_numpy()] = np.nan  # positions only in universe members, whatever pasteurization

    n, stage, neut = settings.decay, conv.decay_stage, settings.neutralization
    if stage == "before_neutralize":
        a = _decay(a, n)
    group = GROUP_FIELDS.get(neut)

    def neutralized(x: np.ndarray) -> np.ndarray:
        if neut == "NONE":
            return x
        return _neutralize(x, _matrix(_shift(store.load(group, lo, hi), delay), cols) if group else None)

    if conv.truncation_mode == "clip_once_pre_neutralize":
        cap, null = settings.truncation * book, np.isnan(a)
        w = np.nan_to_num(_scale(a, book), copy=False, nan=0.0)
        del a
        if cap > 0:
            np.clip(w, -cap, cap, out=w)
        w[null] = np.nan  # nulls stay out of the neutralization mean
        del null
        return cols, np.nan_to_num(_scale(neutralized(w), book), copy=False, nan=0.0)
    a = neutralized(a)
    if stage == "after_neutralize":
        a = _decay(a, n)
    w = _scale(a, book)
    if stage == "after_scale" and n > 0:
        w = _scale(_decay(w, n), book)
    w = np.nan_to_num(w, copy=False, nan=0.0)
    return cols, _truncate(w, settings.truncation * book, book, conv.truncation_mode)


def simulate(
    expr: str,
    settings: SimSettings,
    store: FeatureStore,
    conv: Conventions | None = None,
    universe_override: str | None = None,
    read_until: date | None = None,
    *,
    keep_weights: bool = True,
) -> SimResult:
    """Simulate ``expr`` (BRAIN FASTEXPR) under ``settings``; the steps are in the module docstring.

    ``conv`` defaults to ``Conventions.load()`` (configs/sim_conventions.yaml). ``universe_override`` replaces
    ``settings.universe`` for both universe masks (sub-universe runs). ``read_until``: no data of a later session is
    read (a selection window that must not see its holdout): the session after endDate is then appended to
    ``pnl_extended`` only when it is on or before ``read_until``; endDate after ``read_until`` is a ``ValueError``.
    ``keep_weights=False``: ``weights`` holds only the ``date`` column (a run whose PnL, turnover and counts are all
    that is read, as a screen's sub-universe runs); every other series is the same.

    The PnL returns and the vwap fill ratios of a window do not depend on the expression or the universe: the store
    keeps them (``FeatureStore.derived``), so the other runs of a window (a screen's sub-universes, the next
    candidate) reuse them.
    """
    conv = Conventions.load() if conv is None else conv
    _validate(settings, conv)
    start, end = date.fromisoformat(settings.startDate), date.fromisoformat(settings.endDate)
    if read_until is not None and end > read_until:
        raise ValueError(f"endDate {end} is after read_until {read_until}")
    cal = store.sessions(date.min, end)
    i0 = int(np.searchsorted(cal, np.datetime64(start, "D")))
    if i0 >= len(cal):
        raise ValueError(f"no sessions in [{start}, {end}]")
    sess = cal[max(0, i0 - WARMUP_SESSIONS):]  # warm-up rows, clipped at the first calendar session
    lo, universe, lag = sess[0].item(), universe_override or settings.universe, conv.pnl_lag
    cols, w = _weights(expr, settings, store, conv, universe, lo, end)

    nxt = store.sessions(end + timedelta(days=1), read_until or date.max)[:1]  # first session after endDate, if any
    ret_end = nxt[0].item() if len(nxt) else end  # unadjusted returns: in-window rows as through end

    def returns() -> np.ndarray:  # the window's columns; the same for every expression and universe of the window
        r = _finite_or_zero(store.matrix("returns", lo, ret_end, cols))
        r.setflags(write=False)
        return r

    ret = store.derived(("pnl_returns", lo, end, ret_end), returns)
    fill = None
    if conv.execution == "vwap":  # step 10: today's trades fill at today's vwap, marked to today's close

        def ratios() -> np.ndarray:
            px = store.matrix("_vwap_all" if conv.vwap_source == "all" else "vwap", lo, end)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = _finite_or_zero(store.matrix("close", lo, end) / px - 1.0)
            f.setflags(write=False)
            return f

        fill = store.derived(("fill_ratio", conv.vwap_source, lo, end), ratios)
    pnl, traded = _book(w, ret, fill, lag, int(np.searchsorted(sess, np.datetime64(start, "D"))))

    keep = _kept(sess, start, conv.excluded_windows)
    ext_days, ext_pnl = sess[keep], pnl[keep]
    if len(nxt) and _kept(nxt, start, conv.excluded_windows)[0]:
        if lag == 0:  # the next session's own weights: steps 1-9 through it
            cols_n, w_n = _weights(expr, settings, store, conv, universe, lo, nxt[0].item())
            extra = float(w_n[-1] @ _finite_or_zero(store.matrix("returns", lo, ret_end, cols_n)[-1]))
        else:
            extra = float(w[len(w) - lag] @ ret[-1]) if lag <= len(w) else 0.0
        ext_days, ext_pnl = np.append(ext_days, nxt), np.append(ext_pnl, extra)
    w, days = w[keep], pl.Series("date", sess[keep])
    return SimResult(
        dates=sess[keep].tolist(),
        weights=(pl.DataFrame(w, schema=cols, orient="row").insert_column(0, days) if keep_weights
                 else pl.DataFrame([days])),
        pnl=pl.DataFrame({"date": days, "pnl": pnl[keep]}),
        pnl_extended=pl.DataFrame({"date": pl.Series("date", ext_days), "pnl": ext_pnl}),
        traded=pl.Series("traded", traded[keep]),
        long_count=pl.Series("long_count", (w > 0).sum(axis=1)),
        short_count=pl.Series("short_count", (w < 0).sum(axis=1)),
        settings=settings,
        conventions=conv,
    )
