import datetime as dt
import logging

import polars as pl

from alphalab.build.fundamentals_pit import build_fundamentals_pit, items_from_field_map
from alphalab.fields.field_map import FieldSpec

D = dt.date


def _cal() -> list[dt.date]:
    out, d = [], D(2020, 1, 1)
    while d <= D(2021, 12, 31):
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = _cal()
ITEMS = {"q": ["atq"], "a": ["at"]}
ID_MAP = pl.DataFrame(
    {
        "sec_id": [1],
        "id_type": ["gvkey"],
        "id_value": ["001690"],
        "valid_from": [D(2000, 1, 1)],
        "valid_to": [None],
        "source": ["t"],
        "available_at": [None],
    },
    schema_overrides={"valid_to": pl.Date, "valid_from": pl.Date, "available_at": pl.Datetime("us", "UTC")},
)


def snap_q(rows: list[dict]) -> pl.LazyFrame:
    base = {"gvkey": "001690", "datadate": D(2020, 3, 31), "fyearq": 2020, "fqtr": 1, "curcdq": "USD",
            "pitdate2": None, "rdq": D(2020, 4, 30), "atq": 100.0}
    schema = {"pitdate1": pl.Date, "pitdate2": pl.Date, "gvkey": pl.String, "datadate": pl.Date, "fyearq": pl.Int64,
              "fqtr": pl.Int64, "curcdq": pl.String, "rdq": pl.Date, "atq": pl.Float64, "ltq": pl.Float64}
    return pl.DataFrame([{**base, **r} for r in rows], schema=schema).lazy()


def empty_snap_a() -> pl.LazyFrame:
    return pl.DataFrame(
        schema={"pitdate1": pl.Date, "pitdate2": pl.Date, "gvkey": pl.String, "datadate": pl.Date,
                "fyear": pl.Int64, "curcd": pl.String, "at": pl.Float64}).lazy()


def fundq(rows: list[dict]) -> pl.LazyFrame:
    base = {"gvkey": "001690", "datadate": D(2020, 3, 31), "fyearq": 2020, "fqtr": 1, "curcdq": "USD",
            "rdq": D(2020, 4, 30), "atq": 100.0}
    schema = {"datadate": pl.Date, "rdq": pl.Date, "atq": pl.Float64, "gvkey": pl.String,
              "fyearq": pl.Int64, "fqtr": pl.Int64, "curcdq": pl.String}
    return pl.DataFrame([{**base, **r} for r in rows], schema=schema).lazy()


def empty_funda() -> pl.LazyFrame:
    return pl.DataFrame(
        schema={"gvkey": pl.String, "datadate": pl.Date, "fyear": pl.Int64, "curcd": pl.String, "at": pl.Float64}
    ).lazy()


def build(sq=None, fq=None, id_map=ID_MAP) -> pl.DataFrame:
    return build_fundamentals_pit(
        sq if sq is not None else snap_q([]), empty_snap_a(), fq if fq is not None else fundq([]),
        empty_funda(), id_map, ITEMS, CAL,
    )


def test_snapshot_version_visible_from_pitdate1():
    out = build(snap_q([{"pitdate1": D(2020, 5, 1)}]))
    assert out.height == 1
    r = out.row(0, named=True)
    assert r["valid_from"] == D(2020, 5, 1) and r["valid_to"] is None
    assert (r["table"], r["item"], r["value"], r["source"], r["sec_id"]) == ("q", "atq", 100.0, "compustat_snapshot", 1)
    assert (r["datadate"], r["fyear"], r["fqtr"]) == (D(2020, 3, 31), 2020, 1)
    # 2020-05-01 00:00 EDT = 04:00 UTC
    assert r["available_at"] == dt.datetime(2020, 5, 1, 4, 0, tzinfo=dt.timezone.utc)


def test_restatement_visible_only_from_its_pitdate1():
    out = build(snap_q([
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "atq": 100.0},
        {"pitdate1": D(2020, 8, 4), "atq": 90.0},
    ])).sort("valid_from")
    assert out["value"].to_list() == [100.0, 90.0]
    assert out["valid_from"].to_list() == [D(2020, 5, 1), D(2020, 8, 4)]
    assert out["valid_to"].to_list() == [D(2020, 8, 3), None]


def test_fallback_only_where_snapshot_missing():
    sq = snap_q([{"pitdate1": D(2020, 5, 1)}])
    fq = fundq([
        {"datadate": D(2020, 3, 31), "atq": 999.0},  # snapshot present -> dropped
        {"datadate": D(2020, 6, 30), "fqtr": 2, "rdq": D(2020, 7, 31), "atq": 110.0},  # Friday -> Monday
        {"datadate": D(2020, 9, 30), "fqtr": 3, "rdq": None, "atq": 120.0},
    ])
    out = build(sq, fq).sort("datadate")
    assert out["datadate"].to_list() == [D(2020, 3, 31), D(2020, 6, 30), D(2020, 9, 30)]
    assert out["source"].to_list() == ["compustat_snapshot", "compustat_fundq", "compustat_fundq"]
    assert out["value"].to_list() == [100.0, 110.0, 120.0]
    assert out["valid_from"].to_list() == [D(2020, 5, 1), D(2020, 8, 3), D(2020, 9, 30) + dt.timedelta(days=90)]
    assert out["valid_to"].to_list() == [None, None, None]


def links(*rows) -> pl.DataFrame:
    """rows: (sec_id, link_from, link_to)"""
    return pl.DataFrame(
        {
            "sec_id": [r[0] for r in rows],
            "id_type": ["gvkey"] * len(rows),
            "id_value": ["001690"] * len(rows),
            "valid_from": [r[1] for r in rows],
            "valid_to": [r[2] for r in rows],
            "source": ["t"] * len(rows),
            "available_at": [None] * len(rows),
        },
        schema_overrides={"valid_from": pl.Date, "valid_to": pl.Date, "available_at": pl.Datetime("us", "UTC")},
    )


def test_gvkey_maps_to_all_linked_sec_ids_clipped_to_link():
    id_map = links((1, D(2000, 1, 1), D(2020, 12, 31)), (2, D(2020, 6, 1), None), (3, D(2021, 1, 1), None))
    out = build(snap_q([{"pitdate1": D(2020, 8, 4)}]), id_map=id_map).sort("sec_id")
    assert out["sec_id"].to_list() == [1, 2, 3]
    assert out["valid_from"].to_list() == [D(2020, 8, 4), D(2020, 8, 4), D(2021, 1, 1)]  # sec 3: link starts later
    assert out["valid_to"].to_list() == [D(2020, 12, 31), None, None]
    assert out["available_at"][2] == dt.datetime(2021, 1, 1, 5, 0, tzinfo=dt.timezone.utc)  # follows clipped start
    # other id types ignored
    other = id_map.with_columns(id_type=pl.lit("cusip"))
    assert build(snap_q([{"pitdate1": D(2020, 8, 4)}]), id_map=other).is_empty()


def test_link_boundaries_inclusive():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3)}])
    # link starts on the last visible day -> one-day row; the day after -> dropped
    one = build(sq, id_map=links((1, D(2020, 8, 3), None)))
    assert (one["valid_from"].to_list(), one["valid_to"].to_list()) == ([D(2020, 8, 3)], [D(2020, 8, 3)])
    assert build(sq, id_map=links((1, D(2020, 8, 4), None))).is_empty()
    # link ends on the first visible day -> one-day row; the day before -> dropped
    end = build(sq, id_map=links((1, D(2000, 1, 1), D(2020, 5, 1))))
    assert (end["valid_from"].to_list(), end["valid_to"].to_list()) == ([D(2020, 5, 1)], [D(2020, 5, 1)])
    assert build(sq, id_map=links((1, D(2000, 1, 1), D(2020, 4, 30)))).is_empty()
    # open link and open version stay open; closed version is not extended by an open link
    assert build(sq, id_map=links((1, D(2000, 1, 1), None)))["valid_to"].to_list() == [D(2020, 8, 3)]
    assert build(snap_q([{"pitdate1": D(2020, 5, 1)}]), id_map=links((1, D(2000, 1, 1), None)))["valid_to"].to_list() == [None]


def test_gvkey_zero_padding_normalized():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "gvkey": "1690"}])
    assert build(sq)["sec_id"].to_list() == [1]


def test_non_usd_dropped():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "curcdq": "CAD"}])
    fq = fundq([{"datadate": D(2020, 6, 30), "curcdq": "EUR"}])
    assert build(sq, fq).is_empty()


def test_null_values_dropped_and_other_items_ignored():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "atq": None, "ltq": 7.0}, {"pitdate1": D(2020, 5, 1), "datadate": D(2020, 6, 30), "ltq": 8.0}])
    out = build(sq)
    assert out["item"].to_list() == ["atq"]  # ltq not requested; the null atq row is dropped
    assert out["datadate"].to_list() == [D(2020, 6, 30)]


def snap_a(rows: list[dict]) -> pl.LazyFrame:
    base = {"gvkey": "001690", "datadate": D(2019, 12, 31), "fyear": 2019, "curcd": "USD", "pitdate2": None, "at": 50.0}
    schema = {"pitdate1": pl.Date, "pitdate2": pl.Date, "gvkey": pl.String, "datadate": pl.Date, "fyear": pl.Int64,
              "curcd": pl.String, "at": pl.Float64}
    return pl.DataFrame([{**base, **r} for r in rows], schema=schema).lazy()


def funda(rows: list[dict]) -> pl.LazyFrame:
    base = {"gvkey": "001690", "datadate": D(2019, 12, 31), "fyear": 2019, "curcd": "USD", "at": 50.0}
    schema = {"gvkey": pl.String, "datadate": pl.Date, "fyear": pl.Int64, "curcd": pl.String, "at": pl.Float64}
    return pl.DataFrame([{**base, **r} for r in rows], schema=schema).lazy()


def test_annual_snapshot_and_funda_fallback():
    sa = snap_a([{"pitdate1": D(2020, 3, 2), "pitdate2": D(2020, 9, 1)}, {"pitdate1": D(2020, 9, 2), "at": 55.0}])
    fa = funda([
        {"at": 999.0},  # snapshot present -> dropped
        {"datadate": D(2020, 12, 31), "fyear": 2020, "at": 60.0},
        {"datadate": D(2020, 6, 30), "fyear": 2020, "curcd": "CAD", "at": 1.0},
    ])
    out = build_fundamentals_pit(snap_q([]), sa, fundq([]), fa, ID_MAP, ITEMS, CAL).sort("datadate", "valid_from")
    assert out["table"].unique().to_list() == ["a"]
    assert out["item"].unique().to_list() == ["at"]
    assert out["value"].to_list() == [50.0, 55.0, 60.0]
    assert out["source"].to_list() == ["compustat_snapshot", "compustat_snapshot", "compustat_funda"]
    assert out["valid_from"].to_list() == [D(2020, 3, 2), D(2020, 9, 2), D(2020, 12, 31) + dt.timedelta(days=90)]
    assert out["valid_to"].to_list() == [D(2020, 9, 1), None, None]
    assert out["fqtr"].null_count() == 3 and out["fyear"].to_list() == [2019, 2019, 2020]


def test_fallback_rdq_past_calendar_end_dropped():
    fq = fundq([{"datadate": D(2021, 12, 31), "rdq": D(2021, 12, 31)}, {"datadate": D(2021, 9, 30), "rdq": D(2021, 10, 29)}])
    out = build(fq=fq)  # CAL ends Fri 2021-12-31: no session after that rdq
    assert out["datadate"].to_list() == [D(2021, 9, 30)]


def test_datadate_range_slices_are_independent():
    sq = snap_q([{"pitdate1": D(2020, 5, 1)}, {"pitdate1": D(2021, 5, 3), "datadate": D(2021, 3, 31)}])
    one = build_fundamentals_pit(sq, empty_snap_a(), fundq([]), empty_funda(), ID_MAP, ITEMS, CAL,
                                 datadate_range=(D(2021, 1, 1), D(2021, 12, 31)))
    assert one["datadate"].to_list() == [D(2021, 3, 31)]


def test_missing_items_warned(caplog):
    items = {"q": ["atq", "zzq"], "a": ["at", "yy"]}
    with caplog.at_level(logging.WARNING, logger="alphalab.build.fundamentals_pit"):
        build_fundamentals_pit(snap_q([]), empty_snap_a(), fundq([]), empty_funda(), ID_MAP, items, CAL)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("table=q" in m and "zzq" in m and "atq" not in m for m in msgs)
    assert any("table=a" in m and "yy" in m for m in msgs)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="alphalab.build.fundamentals_pit"):
        build()
    assert not caplog.records


def test_items_from_field_map():
    def spec(fid, family, **params):
        return FieldSpec(fid, "d", "MATRIX", family, params, ("unvalidated",))

    specs = {
        "a": spec("a", "compustat_item", table="q", item="atq"),
        "b": spec("b", "compustat_expr", table="q", expr="cap_mm + dlttq + dlcq - cheq"),
        "c": spec("c", "compustat_expr", table="a", expr="ib + dp"),
        "d": spec("d", "compustat_events", table="q", item="actq"),
        "e": spec("e", "risk", kind="beta", window=30, form="share"),
        "f": spec("f", "compustat_item", table="a", item="ib"),
    }
    assert items_from_field_map(specs) == {
        "q": ["actq", "atq", "cheq", "dlcq", "dlttq"],
        "a": ["dp", "ib"],
    }


def test_spill_and_publish_per_table_year(tmp_path):
    from alphalab.build.fundamentals_pit import _publish_parts, _write_parts

    class FakeClient:
        def __init__(self):
            self.put = []

        def local_path(self, key):
            return tmp_path / "mirror" / key

        def put_file(self, local, key):
            self.put.append(key)

    sq = snap_q([{"pitdate1": D(2020, 5, 1)}, {"pitdate1": D(2021, 5, 3), "datadate": D(2021, 3, 31)}])
    parts = tmp_path / "parts"
    for tag, rng in (("a", (D(2020, 1, 1), D(2020, 12, 31))), ("b", (D(2021, 1, 1), D(2021, 12, 31)))):
        df = build_fundamentals_pit(sq, empty_snap_a(), fundq([]), empty_funda(), ID_MAP, ITEMS, CAL, datadate_range=rng)
        _write_parts(df, parts, tag)
    client = FakeClient()
    paths = _publish_parts(parts, client, {}, ITEMS)
    assert [p.name for p in paths] == ["year=2020.parquet", "year=2021.parquet"]
    assert sorted(client.put) == [f"alphalab/fundamentals_pit/table=q/year={y}.{x}" for y in (2020, 2021) for x in ("meta.json", "parquet")]
    assert pl.read_parquet(paths[1]).height == 1


def test_unchanged_versions_coalesced_changed_value_starts_new_row():
    out = build(snap_q([
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "atq": 100.0},
        {"pitdate1": D(2020, 8, 4), "pitdate2": D(2020, 11, 2), "atq": 100.0},  # unchanged, contiguous
        {"pitdate1": D(2020, 11, 3), "atq": 90.0},
    ])).sort("valid_from")
    assert out["value"].to_list() == [100.0, 90.0]
    assert out["valid_from"].to_list() == [D(2020, 5, 1), D(2020, 11, 3)]
    assert out["valid_to"].to_list() == [D(2020, 11, 2), None]
    assert out["available_at"][0] == dt.datetime(2020, 5, 1, 4, 0, tzinfo=dt.timezone.utc)


def test_coalesce_open_end_and_overlap():
    out = build(snap_q([
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "atq": 100.0},
        {"pitdate1": D(2020, 8, 4), "atq": 100.0},  # open
    ]))
    assert (out["valid_from"].to_list(), out["valid_to"].to_list()) == ([D(2020, 5, 1)], [None])
    ov = build(snap_q([
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 9, 1), "atq": 100.0},
        {"pitdate1": D(2020, 8, 1), "pitdate2": D(2020, 8, 10), "atq": 100.0},  # inside the first
    ]))
    assert (ov["valid_from"].to_list(), ov["valid_to"].to_list()) == ([D(2020, 5, 1)], [D(2020, 9, 1)])


def test_gap_with_same_value_stays_two_rows():
    out = build(snap_q([
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "atq": 100.0},
        {"pitdate1": D(2020, 8, 5), "atq": 100.0},  # 08-04 not covered
    ])).sort("valid_from")
    assert out["valid_from"].to_list() == [D(2020, 5, 1), D(2020, 8, 5)]
    assert out["valid_to"].to_list() == [D(2020, 8, 3), None]


def test_item_batches_equal_unbatched_and_stats():
    from alphalab.build.fundamentals_pit import iter_fundamentals_pit

    items = {"q": ["atq", "ltq"], "a": ["at"]}
    sq = snap_q([
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "atq": 100.0, "ltq": 5.0},
        {"pitdate1": D(2020, 8, 4), "atq": 100.0, "ltq": 6.0},
    ])
    args = (sq, empty_snap_a(), fundq([]), empty_funda(), ID_MAP, items, CAL)
    stats: dict = {}
    batches = list(iter_fundamentals_pit(*args, batch_size=1, stats=stats))
    whole = build_fundamentals_pit(*args)
    assert len(batches) == 3  # q: two item batches, a: one (empty)
    key = ["table", "item", "valid_from"]
    assert pl.concat(batches).sort(key).equals(whole.sort(key))
    assert stats == {"before": 4, "after": 3}


def _snap_q_fyr(rows: list[dict]) -> pl.LazyFrame:
    """snap_q rows plus the Snapshot's ``fyr`` column (default 12)."""
    return snap_q(rows).with_columns(pl.Series("fyr", [r.get("fyr", 12) for r in rows], dtype=pl.Int64))


def test_fyr_carried_null_where_the_input_has_none():
    out = build(_snap_q_fyr([{"pitdate1": D(2020, 5, 1), "fyr": 6}]))
    assert out.schema["fyr"] == pl.Int64 and out["fyr"].to_list() == [6]
    fq = fundq([{"datadate": D(2020, 6, 30), "fqtr": 2, "rdq": D(2020, 7, 31)}]).with_columns(
        pl.lit(9, dtype=pl.Int16).alias("fyr"))
    assert build(fq=fq)["fyr"].to_list() == [9]
    # annual Snapshot has no fyr column: null
    sa = snap_a([{"pitdate1": D(2020, 3, 2)}])
    out = build_fundamentals_pit(snap_q([]), sa, fundq([]), empty_funda(), ID_MAP, ITEMS, CAL)
    assert out["fyr"].to_list() == [None] and out.columns[:7] == ["sec_id", "table", "item", "datadate", "fyear",
                                                                   "fqtr", "fyr"]


def test_duplicate_versions_keep_the_larger_fyr_in_any_input_order():
    # the same (gvkey, datadate, pitdate1) under two fiscal-year ends (Snapshot has such pairs): one row survives
    rows = [
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "fyr": 6, "fyearq": 2020, "fqtr": 3, "atq": 101.0},
        {"pitdate1": D(2020, 5, 1), "pitdate2": D(2020, 8, 3), "fyr": 12, "fyearq": 2020, "fqtr": 1, "atq": 100.0},
        {"pitdate1": D(2020, 8, 4), "fyr": 12, "fyearq": 2020, "fqtr": 1, "atq": 100.0},
    ]
    a = build(_snap_q_fyr(rows)).sort("valid_from")
    b = build(_snap_q_fyr(rows[::-1])).sort("valid_from")
    assert a.equals(b)
    assert a.height == 1  # the fyr-12 version, coalesced with its unchanged successor
    r = a.row(0, named=True)
    assert (r["fyr"], r["fqtr"], r["value"], r["valid_from"], r["valid_to"]) == (12, 1, 100.0, D(2020, 5, 1), None)


def test_build_fundamentals_mirrors_id_map_and_calendar(tmp_path):
    from alphalab.build import fundamentals_pit as fp

    class Lake:
        def __init__(self):
            self.mirrored, self.put = [], []

        def local_path(self, key):
            return tmp_path / key

        def mirror(self, prefix):
            self.mirrored.append(prefix)
            return self.local_path(prefix)

        def put_file(self, local, key):
            self.put.append(key)

    lake = Lake()
    frames = {fp.SNAP_Q_PREFIX: _snap_q_fyr([{"pitdate1": D(2020, 5, 1)}]), fp.SNAP_A_PREFIX: empty_snap_a(),
              fp.FUNDQ_PREFIX: fundq([]), fp.FUNDA_PREFIX: empty_funda()}
    for prefix, lf in frames.items():
        (tmp_path / prefix).mkdir(parents=True, exist_ok=True)
        lf.collect().write_parquet(tmp_path / prefix / "part-0.parquet")
    for key, df in ((fp.ID_MAP_KEY, ID_MAP), (fp.CALENDAR_KEY, pl.DataFrame({"date": CAL}))):
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(tmp_path / key)
    counts, paths = fp.build_fundamentals(lake, ITEMS)
    assert fp.ID_MAP_KEY in lake.mirrored and fp.CALENDAR_KEY in lake.mirrored
    assert counts == {"q": 1, "a": 0} and pl.read_parquet(paths[0])["fyr"].to_list() == [12]
