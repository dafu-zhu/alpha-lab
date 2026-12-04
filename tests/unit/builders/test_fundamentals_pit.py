import datetime as dt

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
    schema = {"pitdate1": pl.Date, "pitdate2": pl.Date, "datadate": pl.Date, "rdq": pl.Date, "atq": pl.Float64}
    return pl.DataFrame([{**base, **r} for r in rows], schema_overrides=schema).lazy()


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


def test_gvkey_maps_to_all_linked_sec_ids_within_validity():
    id_map = pl.DataFrame(
        {
            "sec_id": [1, 2, 3],
            "id_type": ["gvkey", "gvkey", "gvkey"],
            "id_value": ["001690", "001690", "001690"],
            "valid_from": [D(2000, 1, 1), D(2020, 6, 1), D(2021, 1, 1)],
            "valid_to": [D(2020, 12, 31), None, None],
            "source": ["t"] * 3,
            "available_at": [None] * 3,
        },
        schema_overrides={"available_at": pl.Datetime("us", "UTC")},
    )
    out = build(snap_q([{"pitdate1": D(2020, 8, 4)}]), id_map=id_map)
    assert sorted(out["sec_id"].to_list()) == [1, 2]  # sec 3 starts after valid_from of the row
    # other id types ignored
    other = id_map.with_columns(id_type=pl.lit("cusip"))
    assert build(snap_q([{"pitdate1": D(2020, 8, 4)}]), id_map=other).is_empty()


def test_gvkey_zero_padding_normalized():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "gvkey": "1690"}])
    assert build(sq)["sec_id"].to_list() == [1]


def test_non_usd_dropped():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "curcdq": "CAD"}])
    fq = fundq([{"datadate": D(2020, 6, 30), "curcdq": "EUR"}])
    assert build(sq, fq).is_empty()


def test_null_values_dropped_and_other_items_ignored():
    sq = snap_q([{"pitdate1": D(2020, 5, 1), "atq": None}])
    assert build(sq).is_empty()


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
