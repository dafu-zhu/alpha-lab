"""TAQ 1-minute bars -> one row per (symbol, day). pyarrow only: it runs inside the datalake server image."""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pyarrow.compute as pc

RTH_OPEN, RTH_CLOSE = 570, 959  # mod = minute of day ET: 09:30 .. 15:59 inclusive
KEYS = ["sym_root", "sym_suffix"]


def _vwap(dv: pa.ChunkedArray, vol: pa.ChunkedArray) -> pa.ChunkedArray:
    """dv/vol, null (not NaN/inf) when volume is 0 or null."""
    ratio = pc.divide(dv, pc.cast(vol, pa.float64()))
    return pc.if_else(pc.fill_null(pc.equal(vol, 0), True), pa.scalar(None, pa.float64()), ratio)


def aggregate_day(bars: pa.Table) -> pa.Table:
    """Aggregate one session's 1-minute bars (columns as in taq_bars_server.py) to per-symbol daily stats.

    `*_all` covers every bar (04:00-20:00 ET); `*_rth` only mod 570..959. Symbols without regular-session trades have
    null `*_rth`, `open_rth`, `close_rth`.
    """
    dates = bars.column("date").unique()
    if len(dates) != 1:
        raise ValueError(f"expected one session date, got {len(dates)}")
    # null suffix -> "" so group_by/join treat it as an ordinary key
    t = bars.select(KEYS + ["mod", "n", "vol", "dv", "o", "c"])
    t = t.set_column(1, "sym_suffix", pc.fill_null(t["sym_suffix"], ""))
    t = t.sort_by([("sym_root", "ascending"), ("sym_suffix", "ascending"), ("mod", "ascending")])

    allg = t.group_by(KEYS, use_threads=False).aggregate([("vol", "sum"), ("dv", "sum"), ("n", "sum")])
    allg = allg.rename_columns(KEYS + ["vol_all", "dv_all", "n_all"])
    rth = t.filter(pc.and_(pc.greater_equal(t["mod"], RTH_OPEN), pc.less_equal(t["mod"], RTH_CLOSE)))
    rthg = rth.group_by(KEYS, use_threads=False).aggregate(
        [("vol", "sum"), ("dv", "sum"), ("n", "sum"), ("o", "first"), ("c", "last")])  # ordered by mod (sorted above)
    rthg = rthg.rename_columns(KEYS + ["vol_rth", "dv_rth", "n_rth", "open_rth", "close_rth"])

    out = allg.join(rthg, keys=KEYS, join_type="left outer").sort_by([("sym_root", "ascending"),
                                                                       ("sym_suffix", "ascending")])
    n = out.num_rows
    suffix = pc.if_else(pc.equal(out["sym_suffix"], ""), pa.scalar(None, pa.string()), out["sym_suffix"])
    out = out.set_column(out.schema.get_field_index("sym_suffix"), "sym_suffix", suffix)
    out = out.append_column("date", pa.array([dates[0].as_py()] * n, pa.date32()))
    out = out.append_column("vwap_rth", _vwap(out["dv_rth"], out["vol_rth"]))
    out = out.append_column("vwap_all", _vwap(out["dv_all"], out["vol_all"]))
    return out.select(["date", "sym_root", "sym_suffix", "vol_all", "dv_all", "n_all", "vol_rth", "dv_rth", "n_rth",
                       "open_rth", "close_rth", "vwap_rth", "vwap_all"])


def years_to_build(taq_dates_by_year: dict[int, set[dt.date]], recorded: dict[int, set[dt.date]]) -> list[int]:
    """Years whose TAQ session dates differ from those recorded in the output manifest (missing manifest = differs).
    Years with no TAQ sessions are skipped."""
    return sorted(y for y, ds in taq_dates_by_year.items() if ds and ds != recorded.get(y))
