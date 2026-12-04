import datetime as dt
import json

import polars as pl
import pytest

from alphalab.build import features_pv1 as f

D = dt.date

NUMERIC = [
    "open", "high", "low", "close", "volume", "vwap_rth", "vwap_all", "returns", "sharesout", "cap",
    "cumfacpr", "cumfacshr", "dividend", "split",
]
DEFAULTS = {
    "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0, "volume": 100.0, "vwap_rth": 10.5, "vwap_all": 10.4,
    "returns": 0.01, "sharesout": 5.0, "cap": 50.0, "cumfacpr": 1.0, "cumfacshr": 1.0, "dividend": 0.0,
    "split": 1.0, "exchange": "N",
}


def sessions(start: dt.date, n: int) -> list[dt.date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = sessions(D(2019, 12, 2), 60)  # spans the 2019/2020 boundary


def make_panel(rows_by_sec: dict, dates_by_sec: dict | None = None) -> pl.LazyFrame:
    """rows_by_sec: sec_id -> {column: scalar | callable(i, date)}. One row per session."""
    rows = []
    for sec, spec in rows_by_sec.items():
        for i, d in enumerate((dates_by_sec or {}).get(sec, CAL)):
            row = {"date": d, "sec_id": sec, "security_type": "STK", "security_subtype": "COM"}
            for name, default in DEFAULTS.items():
                x = spec.get(name, default)
                row[name] = x(i, d) if callable(x) else x
            rows.append(row)
    schema = {c: pl.Float64 for c in NUMERIC} | {
        "date": pl.Date, "sec_id": pl.Int64, "exchange": pl.String,
        "security_type": pl.String, "security_subtype": pl.String,
    }
    return pl.DataFrame(rows, schema=schema).lazy()


def make_class(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema=["sec_id", "date_from", "date_to", "sector", "industry", "subindustry"], orient="row",
        schema_overrides={"sec_id": pl.Int64, "date_from": pl.Date, "date_to": pl.Date},
    )


CLS = make_class([
    (30, D(2009, 1, 1), None, "45", "451020", "45102010"),
    (4, D(2009, 1, 1), D(2020, 1, 15), "40", "401010", "40101010"),
    (4, D(2020, 1, 16), None, "35", "351010", "35101010"),
])


def build(tmp_path, panel, years=range(2020, 2021), cls=CLS):
    return f.build_pv1(panel, cls, tmp_path, years)


def read(tmp_path, field, year=2020):
    return pl.read_parquet(tmp_path / field / f"year={year}.parquet")


def test_wide_layout_and_column_order(tmp_path):
    panel = make_panel({30: {}, 4: {}, 200: {}}, {200: CAL[40:]})
    names = build(tmp_path, panel)
    assert {"close", "adv20", "sector", "_vwap_all", "_cumfacshr", "market", "country", "currency"} <= set(names)
    w = read(tmp_path, "close")
    assert w.columns == ["date", "4", "30", "200"]
    assert w.schema["date"] == pl.Date
    assert all(w.schema[c] == pl.Float64 for c in w.columns[1:])
    assert w["date"].dt.year().unique().to_list() == [2020]
    assert w["date"].is_sorted()
    assert not (tmp_path / "close" / "year=2019.parquet").exists()  # only requested years are written


def test_columns_only_secs_with_rows_in_year(tmp_path):
    panel = make_panel({1: {}, 2: {}}, {1: CAL, 2: CAL[:10]})  # sec 2 only trades in 2019
    build(tmp_path, panel, years=range(2019, 2021))
    assert read(tmp_path, "close", 2019).columns == ["date", "1", "2"]
    assert read(tmp_path, "close", 2020).columns == ["date", "1"]


def test_adv20_window(tmp_path):
    panel = make_panel({1: {"volume": lambda i, d: float(i + 1)}})
    build(tmp_path, panel, years=range(2019, 2021))
    s = pl.concat([read(tmp_path, "adv20", 2019), read(tmp_path, "adv20", 2020)]).sort("date")["1"].to_list()
    assert all(x is None for x in s[:10])  # fewer than 10 earlier observations
    assert s[10] == pytest.approx(5.5)  # min 10 obs: mean(1..10), the sessions before day 10
    assert s[20] == pytest.approx(10.5)  # mean(1..20): excludes the current day's volume 21 (BRAIN batch 4)
    assert s[21] == pytest.approx(11.5)  # mean(2..21)
    assert s[59] == pytest.approx(sum(range(40, 60)) / 20)


def _adv_at(tmp_path, missing: set[int], day: int = 40) -> float | None:
    """adv20 on CAL[day] for a sec with volume i+1 and no row on the sessions in ``missing``."""
    dates = [d for i, d in enumerate(CAL) if i not in missing]
    vol = {d: float(i + 1) for i, d in enumerate(CAL)}
    panel = make_panel({1: {"volume": lambda i, d: vol[d]}, 2: {}}, {1: dates})  # sec 2: every session exists
    build(tmp_path, panel, years=range(2019, 2021))
    w = pl.concat([read(tmp_path, "adv20", 2019), read(tmp_path, "adv20", 2020)])
    return w.filter(pl.col("date") == CAL[day])["1"].item()


def test_adv20_one_missing_session_uses_other_19(tmp_path):
    got = _adv_at(tmp_path, {30})  # window of day 40 = indices 20..39 (values 21..40)
    assert got == pytest.approx((sum(range(21, 41)) - 31) / 19)


def test_adv20_excludes_current_day(tmp_path):
    # day 40's window is the 20 sessions before it (values 21..40), whether or not day 40 itself has a volume
    full = sum(range(21, 41)) / 20
    assert _adv_at(tmp_path, set()) == pytest.approx(full)
    assert _adv_at(tmp_path / "b", {40}) == pytest.approx(full)


def test_adv20_min_obs_ten(tmp_path):
    assert _adv_at(tmp_path, set(range(20, 29))) == pytest.approx(sum(range(30, 41)) / 11)  # 9 missing, 11 left
    assert _adv_at(tmp_path / "b", set(range(20, 30))) == pytest.approx(sum(range(31, 41)) / 10)  # 10 left: ok
    assert _adv_at(tmp_path / "c", set(range(20, 31))) is None  # 11 missing -> 9 left -> null


def test_adv20_uses_prior_year_warmup(tmp_path):
    panel = make_panel({1: {"volume": lambda i, d: float(i + 1)}})
    build(tmp_path, panel, years=range(2020, 2021))  # 2019 rows only as warm-up
    i = CAL.index(D(2020, 1, 2))
    first = read(tmp_path, "adv20").filter(pl.col("date") == D(2020, 1, 2))["1"].item()
    assert first == pytest.approx(sum(range(i - 19, i + 1)) / 20)  # the 20 sessions before 2020-01-02
    assert not (tmp_path / "adv20" / "year=2019.parquet").exists()


SPLIT_AT = 30  # CAL index of a 4:1 split's first session (2020-01-13)


def _split_panel() -> pl.LazyFrame:
    """Constant turnover across a 4:1 split: raw volume 100 -> 400 shares, close 40 -> 10, CRSP factors 4 -> 1."""
    pre = lambda i: i < SPLIT_AT  # noqa: E731
    return make_panel({1: {
        "volume": lambda i, d: 100.0 if pre(i) else 400.0,
        "close": lambda i, d: 40.0 if pre(i) else 10.0,
        "sharesout": lambda i, d: 5.0 if pre(i) else 20.0,
        "cap": 200.0,
        "cumfacshr": lambda i, d: 4.0 if pre(i) else 1.0,
        "cumfacpr": lambda i, d: 4.0 if pre(i) else 1.0,
    }})


def test_adv20_in_day_t_share_basis_across_split(tmp_path):
    build(tmp_path, _split_panel(), years=range(2019, 2021))
    adv = pl.concat([read(tmp_path, "adv20", 2019), read(tmp_path, "adv20", 2020)]).sort("date")["1"].to_list()
    vol = pl.concat([read(tmp_path, "volume", 2019), read(tmp_path, "volume", 2020)]).sort("date")["1"].to_list()
    assert all(a is None for a in adv[:10])  # the min-10 rule counts the sessions before the day
    ratios = [v / a for v, a in zip(vol, adv, strict=True) if a is not None]
    assert len(ratios) == len(CAL) - 10 and ratios == pytest.approx([1.0] * len(ratios))
    assert adv[SPLIT_AT - 1] == pytest.approx(100.0) and adv[SPLIT_AT + 5] == pytest.approx(400.0)
    assert adv[SPLIT_AT] == pytest.approx(400.0)  # split day: the pre-split window in the new share basis


def test_adv20_null_factor_is_filled(tmp_path):
    # cumfacshr null on some sessions: carried within the security, so the window keeps every volume value
    panel = make_panel({1: {"volume": lambda i, d: 100.0 if i < SPLIT_AT else 400.0,
                            "cumfacshr": lambda i, d: None if i % 7 == 3 else (4.0 if i < SPLIT_AT else 1.0)}})
    build(tmp_path, panel, years=range(2020, 2021))
    vol, adv = read(tmp_path, "volume")["1"].to_list(), read(tmp_path, "adv20")["1"].to_list()
    assert [v / a for v, a in zip(vol, adv, strict=True)] == pytest.approx([1.0] * len(vol))


def test_adv20_and_volume_consistent_in_store_both_modes(tmp_path):
    from alphalab.sim.store import FeatureStore
    from tests.unit.sim.conftest import put_universe, write_calendar

    build(tmp_path / "features", _split_panel(), years=range(2019, 2021))
    write_calendar(tmp_path, CAL)
    put_universe(tmp_path, "top3000", [(d, 1) for d in CAL])
    store = FeatureStore(tmp_path)
    for mode in ("raw", "backadjusted"):
        vol = store.load("volume", CAL[0], CAL[-1], adjust=mode)["1"].to_list()
        adv = store.load("adv20", CAL[0], CAL[-1], adjust=mode)["1"].to_list()
        ratios = [v / a for v, a in zip(vol, adv, strict=True) if a is not None]
        assert len(ratios) == len(CAL) - 10 and ratios == pytest.approx([1.0] * len(ratios)), mode


def test_group_codes_stable_across_years(tmp_path):
    build(tmp_path, make_panel({30: {}, 4: {}}), years=range(2019, 2021))
    for fld, code in [("sector", 45), ("industry", 451020), ("subindustry", 45102010)]:
        a, b = read(tmp_path, fld, 2019), read(tmp_path, fld, 2020)
        assert a.schema["30"] == pl.Int64 and b.schema["30"] == pl.Int64
        assert set(a["30"]) == {code} and set(b["30"]) == {code}


def test_group_codes_as_of_date(tmp_path):
    build(tmp_path, make_panel({4: {}}))
    s = read(tmp_path, "sector")
    assert s.filter(pl.col("date") == D(2020, 1, 15))["4"].item() == 40
    assert s.filter(pl.col("date") == D(2020, 1, 16))["4"].item() == 35


def test_group_null_without_classification(tmp_path):
    build(tmp_path, make_panel({999: {}}))
    w = read(tmp_path, "sector")
    assert w["999"].null_count() == w.height


def test_adjfactor_and_cumfacshr_match_panel(tmp_path):
    panel = make_panel({1: {"cumfacpr": lambda i, d: 2.0 if i < 30 else 1.0, "cumfacshr": lambda i, d: 3.0 + i}})
    build(tmp_path, panel)
    src = panel.filter(pl.col("date").dt.year() == 2020).collect().sort("date")
    assert read(tmp_path, "adjfactor")["1"].to_list() == src["cumfacpr"].to_list()
    assert read(tmp_path, "_cumfacshr")["1"].to_list() == src["cumfacshr"].to_list()


def test_passthrough_fields_and_constants(tmp_path):
    panel = make_panel({1: {"exchange": "Q"}, 2: {"exchange": "X"}})
    build(tmp_path, panel)
    src = panel.filter(pl.col("date").dt.year() == 2020).collect().sort("date")
    one = src.filter(pl.col("sec_id") == 1)
    for fld, col in [("vwap", "vwap_rth"), ("_vwap_all", "vwap_all"), ("open", "open"), ("returns", "returns"),
                     ("cap", "cap"), ("sharesout", "sharesout"), ("dividend", "dividend"), ("split", "split")]:
        assert read(tmp_path, fld)["1"].to_list() == one[col].to_list(), fld
    for fld in ("market", "country", "currency"):
        w = read(tmp_path, fld)
        assert w.schema["1"] == pl.Int64 and set(w["1"]) == {1}
    ex = read(tmp_path, "exchange")
    assert ex.schema["1"] == pl.Int64
    assert set(ex["1"]) == {f.EXCHANGE_CODES["Q"]} and set(ex["2"]) == {f.EXCHANGE_OTHER}


def test_exchange_codes_distinct():
    assert len(set(f.EXCHANGE_CODES.values())) == len(f.EXCHANGE_CODES)
    assert f.EXCHANGE_OTHER not in f.EXCHANGE_CODES.values()


def test_null_close_stays_null(tmp_path):
    build(tmp_path, make_panel({1: {"close": lambda i, d: None if i == 50 else 10.0}}))
    assert read(tmp_path, "close").filter(pl.col("date") == CAL[50])["1"].item() is None


def test_meta_written(tmp_path):
    build(tmp_path, make_panel({1: {}, 2: {}}))
    meta = json.loads((tmp_path / "close" / "year=2020.meta.json").read_text())
    assert meta["field"] == "close" and meta["year"] == 2020
    assert meta["columns"] == 2 and meta["rows"] == read(tmp_path, "close").height
    assert {"rule", "git_commit", "built_at", "inputs"} <= set(meta)
    ex = json.loads((tmp_path / "exchange" / "year=2020.meta.json").read_text())
    assert ex["codes"]["N"] == f.EXCHANGE_CODES["N"]


def test_write_wide_public(tmp_path):
    long = pl.DataFrame(
        {"date": [D(2021, 1, 4), D(2021, 1, 4), D(2021, 1, 5)], "sec_id": [20, 3, 3], "x": [1.0, 2.0, 3.0]}
    )
    p = f.write_wide(long, "x", tmp_path)
    assert p == tmp_path / "x" / "year=2021.parquet"
    w = pl.read_parquet(p)
    assert w.columns == ["date", "3", "20"]
    assert w["3"].to_list() == [2.0, 3.0] and w["20"].to_list() == [1.0, None]
    f.write_wide(long, "x", tmp_path, columns=[3, 7, 20])
    assert pl.read_parquet(p).columns == ["date", "3", "7", "20"]


def test_cli_configure_hook():
    from alphalab import cli

    entry = cli.SUBCOMMANDS["build"]["features"]
    assert len(entry) == 3
    args = cli._build_parser().parse_args(["build", "features", "--dataset", "pv1", "--years", "2010-2012"])
    assert args.dataset == "pv1" and args.years == "2010-2012" and args.handler is entry[1]
    assert cli._build_parser().parse_args(["build", "master"]).handler is cli._cmd_build_master  # 2-tuples work
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["build", "features", "--dataset", "nope"])


def test_rewrite_drops_stale_etag_sidecars(tmp_path):
    for name in ("year=2020.parquet", "year=2020.meta.json"):
        p = tmp_path / "close" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_name(name + ".etag").write_text("stale")
    build(tmp_path, make_panel({1: {}}))
    assert not list((tmp_path / "close").glob("*.etag"))
