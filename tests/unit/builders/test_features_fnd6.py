import datetime as dt
import json

import polars as pl
import pytest

from alphalab.build import features_fnd6 as f
from alphalab.fields.field_map import FieldSpec

D = dt.date


def _cal(start=D(2020, 1, 1), end=D(2021, 12, 31)) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = _cal()


def row(item, datadate, value, valid_from, valid_to=None, sec=1, table="q", fyear=None, fqtr=None, fyr=12):
    fyear = fyear if fyear is not None else datadate.year
    if fqtr is None and table == "q":
        fqtr = (datadate.month - 1) // 3 + 1
    return {"sec_id": sec, "table": table, "item": item, "datadate": datadate, "fyear": fyear, "fqtr": fqtr,
            "fyr": fyr, "value": value, "valid_from": valid_from, "valid_to": valid_to, "source": "t",
            "available_at": None}


def pit(rows) -> pl.LazyFrame:
    schema = {"sec_id": pl.Int64, "table": pl.String, "item": pl.String, "datadate": pl.Date, "fyear": pl.Int64,
              "fqtr": pl.Int64, "fyr": pl.Int64, "value": pl.Float64, "valid_from": pl.Date, "valid_to": pl.Date,
              "source": pl.String, "available_at": pl.Datetime("us", "UTC")}
    return pl.DataFrame(rows, schema=schema).lazy()


def spec(fid, expr, table="q", family="compustat_expr"):
    key = "expr" if family == "compustat_expr" else "item"
    return FieldSpec(fid, "fundamental6", "MATRIX", family, {"table": table, key: expr}, ("unvalidated",))


def build(tmp_path, rows, specs, cap=None, years=range(2020, 2021)):
    return f.build_fnd6(pit(rows), specs, CAL, cap, tmp_path, years)


def read(tmp_path, field, year=2020) -> pl.DataFrame:
    return pl.read_parquet(tmp_path / field / f"year={year}.parquet")


def at(df, d, sec=1):
    return df.filter(pl.col("date") == d)[str(sec)].item()


def test_latest_period_wins_and_carries_forward(tmp_path):
    rows = [row("atq", D(2019, 12, 31), 100.0, D(2020, 1, 1)), row("atq", D(2020, 3, 31), 120.0, D(2020, 5, 1))]
    build(tmp_path, rows, [spec("assets", "atq")])
    df = read(tmp_path, "assets")
    assert at(df, D(2020, 3, 2)) == 100.0
    assert at(df, D(2020, 4, 30)) == 100.0
    assert at(df, D(2020, 5, 1)) == 120.0
    assert at(df, D(2020, 12, 31)) == 120.0
    assert df.height == len([d for d in CAL if d.year == 2020])
    meta = json.loads((tmp_path / "assets" / "year=2020.meta.json").read_text())
    assert meta["kind"] == "MATRIX" and meta["dataset"] == "fundamental6"
    assert meta["rule"]["params"] == {"table": "q", "expr": "atq"}


def test_restated_value_switches_on_its_valid_from(tmp_path):
    rows = [
        row("atq", D(2019, 12, 31), 100.0, D(2020, 1, 1), D(2020, 6, 14)),
        row("atq", D(2019, 12, 31), 90.0, D(2020, 6, 15)),
    ]
    build(tmp_path, rows, [spec("assets", "atq")])
    df = read(tmp_path, "assets")
    assert at(df, D(2020, 6, 12)) == 100.0
    assert at(df, D(2020, 6, 15)) == 90.0


def test_value_visible_before_year_start_carries_in(tmp_path):
    rows = [row("atq", D(2019, 9, 30), 80.0, D(2019, 11, 1))]
    build(tmp_path, rows, [spec("assets", "atq")])
    assert at(read(tmp_path, "assets"), D(2020, 1, 2)) == 80.0


def test_ytd_to_quarter_resets_at_fiscal_q1_and_fy_change(tmp_path):
    def y(dd, v, fyear, fqtr, vf):
        return row("capxy", dd, v, vf, fyear=fyear, fqtr=fqtr)

    rows = [
        y(D(2019, 12, 31), 400.0, 2019, 4, D(2020, 1, 1)),   # Q4 = 400 - Q3 YTD 300
        y(D(2019, 9, 30), 300.0, 2019, 3, D(2019, 11, 1)),
        y(D(2020, 3, 31), 50.0, 2020, 1, D(2020, 4, 20)),    # Q1 = YTD
        y(D(2020, 6, 30), 130.0, 2020, 2, D(2020, 7, 20)),   # Q2 = 130 - 50
        y(D(2020, 9, 30), 210.0, 2020, 4, D(2020, 10, 20)),  # fiscal gap (no fqtr 3): not differenced -> null
    ]
    build(tmp_path, rows, [spec("capex", "capxy")])
    df = read(tmp_path, "capex")
    assert at(df, D(2020, 1, 2)) == 100.0
    assert at(df, D(2020, 4, 21)) == 50.0
    assert at(df, D(2020, 7, 21)) == 80.0
    assert at(df, D(2020, 10, 21)) is None


def test_ytd_not_differenced_across_a_fiscal_year_end_change(tmp_path):
    """fyr 12 -> 6 mid-history (Review Focus 2): the (fyear, fqtr) labels of the new calendar line up with an
    old-calendar quarter 91 days earlier, but YTD is differenced only within one (fyear, fyr) sequence."""
    def y(dd, v, fyear, fqtr, fyr, vf):
        return row("capxy", dd, v, vf, fyear=fyear, fqtr=fqtr, fyr=fyr)

    rows = [
        y(D(2019, 12, 31), 400.0, 2019, 4, 12, D(2020, 1, 15)),
        y(D(2019, 9, 30), 300.0, 2019, 3, 12, D(2019, 11, 1)),   # Q4 (fyr 12) = 400 - 300
        y(D(2020, 3, 31), 50.0, 2020, 1, 12, D(2020, 4, 20)),    # fiscal Q1 of the old calendar = YTD
        y(D(2020, 6, 30), 130.0, 2020, 2, 6, D(2020, 7, 20)),    # new FYE June: (2020, 1) exists only under fyr 12
        y(D(2020, 9, 30), 40.0, 2021, 1, 6, D(2020, 10, 20)),    # new calendar's fiscal Q1 = YTD
        y(D(2020, 12, 31), 100.0, 2021, 2, 6, D(2021, 1, 20)),   # same fyr sequence: 100 - 40
    ]
    build(tmp_path, rows, [spec("capex", "capxy")], years=range(2020, 2022))
    df20, df21 = read(tmp_path, "capex", 2020), read(tmp_path, "capex", 2021)
    assert at(df20, D(2020, 1, 15)) == 100.0
    assert at(df20, D(2020, 4, 20)) == 50.0
    assert at(df20, D(2020, 7, 20)) is None  # 130 - 50 would difference across the fyr break
    assert at(df20, D(2020, 10, 20)) == 40.0
    assert at(df21, D(2021, 1, 20)) == 60.0
    # without the fyr break the same rows difference as before
    same = [{**r, "fyr": 12} for r in rows]
    build(tmp_path / "same", same, [spec("capex", "capxy")])
    assert at(read(tmp_path / "same", "capex"), D(2020, 7, 20)) == 80.0


def test_tied_versions_resolve_the_same_in_any_row_order(tmp_path):
    # two versions of one (item, datadate) with the same valid_from (e.g. two fiscal-year ends): larger fyr wins
    rows = [row("atq", D(2019, 12, 31), 100.0, D(2020, 2, 3), fyr=6), row("atq", D(2019, 12, 31), 90.0, D(2020, 2, 3)),
            row("atq", D(2020, 3, 31), 7.0, D(2020, 5, 1), fyr=None), row("atq", D(2020, 3, 31), 8.0, D(2020, 5, 1))]
    build(tmp_path / "a", rows, [spec("assets", "atq")])
    build(tmp_path / "b", rows[::-1], [spec("assets", "atq")])
    da, db = read(tmp_path / "a", "assets"), read(tmp_path / "b", "assets")
    assert da.equals(db)
    assert at(da, D(2020, 2, 3)) == 90.0 and at(da, D(2020, 5, 1)) == 8.0  # fyr 12 > 6; a null fyr loses


def test_pit_without_fyr_is_rejected(tmp_path):
    old = pit([row("atq", D(2019, 12, 31), 1.0, D(2020, 1, 1))]).drop("fyr")
    with pytest.raises(ValueError, match="fyr"):
        f.build_fnd6(old, [spec("assets", "atq")], CAL, None, tmp_path, range(2020, 2021))


def test_ytd_uses_the_previous_quarter_version_valid_on_the_session(tmp_path):
    rows = [
        row("capxy", D(2020, 3, 31), 50.0, D(2020, 4, 20), D(2020, 8, 31)),
        row("capxy", D(2020, 3, 31), 60.0, D(2020, 9, 1)),
        row("capxy", D(2020, 6, 30), 130.0, D(2020, 7, 20)),
    ]
    build(tmp_path, rows, [spec("capex", "capxy")])
    df = read(tmp_path, "capex")
    assert at(df, D(2020, 8, 3)) == 80.0
    assert at(df, D(2020, 9, 2)) == 70.0


def test_stale_after_450_days_is_null(tmp_path):
    rows = [row("atq", D(2019, 12, 31), 100.0, D(2020, 2, 1))]
    build(tmp_path, rows, [spec("assets", "atq")], years=range(2020, 2022))
    d0 = D(2019, 12, 31)
    assert at(read(tmp_path, "assets", 2020), D(2020, 6, 1)) == 100.0
    last_ok = max(d for d in CAL if (d - d0).days <= 450)
    first_bad = min(d for d in CAL if (d - d0).days > 450)
    df = read(tmp_path, "assets", 2021)
    assert at(df, last_ok) == 100.0
    assert at(df, first_bad) is None


def test_expr_fields_combine_items_on_the_same_period(tmp_path):
    rows = [
        row("dlttq", D(2020, 3, 31), 10.0, D(2020, 5, 1)), row("dlcq", D(2020, 3, 31), 5.0, D(2020, 5, 1)),
        # newer period carries only dlttq: debt must not mix periods -> null
        row("dlttq", D(2020, 6, 30), 20.0, D(2020, 8, 1)),
        row("dlttq", D(2020, 3, 31), 1.0, D(2020, 5, 1), sec=2), row("dlcq", D(2020, 3, 31), 2.0, D(2020, 5, 1), sec=2),
    ]
    build(tmp_path, rows, [spec("debt", "dlttq + dlcq")])
    df = read(tmp_path, "debt")
    assert at(df, D(2020, 5, 4)) == 15.0
    assert at(df, D(2020, 8, 3)) is None
    assert at(df, D(2020, 8, 3), sec=2) == 3.0
    assert at(df, D(2020, 2, 3)) is None


def test_expr_precedence_and_division(tmp_path):
    rows = [row("a", D(2020, 3, 31), 8.0, D(2020, 5, 1)), row("b", D(2020, 3, 31), 2.0, D(2020, 5, 1)),
            row("c", D(2020, 3, 31), 0.0, D(2020, 5, 1))]
    build(tmp_path, rows, [spec("x", "a + b * 3 - (a - b) / 2"), spec("z", "a / c")])
    assert at(read(tmp_path, "x"), D(2020, 5, 4)) == 8 + 6 - 3
    assert at(read(tmp_path, "z"), D(2020, 5, 4)) is None


def test_expr_rejects_unsafe_tokens():
    with pytest.raises(ValueError):
        f.parse_expr("__import__('os')")


def test_enterprise_value_uses_session_cap(tmp_path):
    rows = [row("dlttq", D(2020, 3, 31), 10.0, D(2020, 5, 1)), row("dlcq", D(2020, 3, 31), 5.0, D(2020, 5, 1)),
            row("cheq", D(2020, 3, 31), 3.0, D(2020, 5, 1))]
    days = [d for d in CAL if d.year == 2020]
    cap = pl.DataFrame({"date": days, "1": [100.0 + i for i in range(len(days))], "2": [None] * len(days)},
                       schema_overrides={"2": pl.Float64})
    build(tmp_path, rows, [spec("enterprise_value", "cap_mm + dlttq + dlcq - cheq")], cap=cap)
    df = read(tmp_path, "enterprise_value")
    assert df.columns == ["date", "1", "2"]  # columns follow cap
    i4, i5 = days.index(D(2020, 5, 4)), days.index(D(2020, 5, 5))
    assert at(df, D(2020, 5, 4)) == 100.0 + i4 + 12.0
    assert at(df, D(2020, 5, 5)) == 100.0 + i5 + 12.0
    assert at(df, D(2020, 5, 4), sec=2) is None


def test_enterprise_value_skipped_without_cap(tmp_path):
    rows = [row("dlttq", D(2020, 3, 31), 10.0, D(2020, 5, 1))]
    names = build(tmp_path, rows, [spec("enterprise_value", "cap_mm + dlttq")])
    assert names == []


def test_annual_item_field(tmp_path):
    rows = [row("at", D(2019, 12, 31), 7.0, D(2020, 3, 1), table="a")]
    build(tmp_path, rows, [spec("assets_a", "at", table="a", family="compustat_item")])
    assert at(read(tmp_path, "assets_a"), D(2020, 3, 3)) == 7.0


def test_field_without_rows_logs_a_warning_and_writes_nothing(tmp_path, caplog):
    rows = [row("atq", D(2019, 12, 31), 1.0, D(2020, 1, 1))]
    with caplog.at_level("WARNING", logger="alphalab.build.features_fnd6"):
        names = build(tmp_path, rows, [spec("assets", "atq"), spec("goodwill", "gdwlq")])
    assert names == ["assets"]
    assert not (tmp_path / "goodwill").exists()
    assert any("goodwill" in r.message and "2020" in r.message for r in caplog.records)


def test_security_batches_give_the_same_result(tmp_path, monkeypatch):
    monkeypatch.setattr(f, "SEC_BATCH", 2)
    rows = [row("atq", D(2020, 3, 31), float(s), D(2020, 5, 1), sec=s) for s in range(1, 6)]
    build(tmp_path, rows, [spec("assets", "atq")])
    df = read(tmp_path, "assets")
    assert [at(df, D(2020, 5, 4), sec=s) for s in range(1, 6)] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_batches_with_mixed_items_equal_the_unbatched_run(tmp_path, monkeypatch):
    # batch 1 = secs 1, 2 (atq only: no ltq at all in the batch); batch 2 = secs 3, 4 (atq and ltq)
    rows = [
        row("atq", D(2020, 3, 31), 5.0, D(2020, 5, 1), sec=1),
        row("atq", D(2020, 3, 31), 6.0, D(2020, 5, 1), sec=2),
        row("atq", D(2020, 3, 31), 8.0, D(2020, 5, 1), sec=3), row("ltq", D(2020, 3, 31), 3.0, D(2020, 5, 1), sec=3),
        row("atq", D(2020, 3, 31), 9.0, D(2020, 5, 1), sec=4), row("ltq", D(2020, 3, 31), 4.0, D(2020, 5, 1), sec=4),
    ]
    sp = [spec("equity_x", "atq - ltq")]
    a, b = tmp_path / "unbatched", tmp_path / "batched"
    build(a, rows, sp)
    monkeypatch.setattr(f, "SEC_BATCH", 2)
    build(b, rows, sp)
    da, db = read(a, "equity_x"), read(b, "equity_x")
    assert da.equals(db)
    assert [at(db, D(2020, 5, 4), sec=s) for s in (1, 2, 3, 4)] == [None, None, 5.0, 5.0]


def test_state_of_no_rows_is_empty_with_the_batch_schema():
    empty = pit([]).collect()
    st = f._state(empty.select("sec_id", "item", "datadate", "fyear", "fqtr", "fyr", "value", "valid_from", "valid_to"),
                  ["atq", "ltq"], "q", D(2020, 1, 1), D(2020, 12, 31))
    assert st.schema["sec_id"] == empty.schema["sec_id"]
    assert st.is_empty() and st.columns == ["sec_id", "e", "datadate", "atq", "ltq"]


def test_compustat_recipes_of_any_dataset_are_built_here():
    from alphalab.build.features_fnd6 import compustat_specs
    from alphalab.fields.field_map import FieldSpec

    specs = {
        "a": FieldSpec("a", "fundamental6", "MATRIX", "compustat_item", {"table": "q", "item": "atq"}, ("replicated",)),
        "e": FieldSpec("e", "analyst4", "MATRIX", "compustat_expr", {"table": "q", "expr": "oiadpq"}, ("unvalidated",)),
        "s": FieldSpec("s", "analyst4", "MATRIX", "ibes_stat", {"measure": "EPS", "fpi": 1, "stat": "mean"},
                       ("approximated",)),
        "v": FieldSpec("v", "fundamental6", "VECTOR", "compustat_events", {"table": "q", "item": "atq"}, ("brain_only",)),
    }
    assert [x.id for x in compustat_specs(specs)] == ["a", "e"]
    assert [x.id for x in compustat_specs(specs, {"e"})] == ["e"]


def test_as_reported_dataset_treats_a_compustat_zero_as_missing(tmp_path):
    from dataclasses import replace

    rows = [row("cicurr", D(2019, 12, 31), 0.0, D(2020, 3, 1), table="a"),
            row("cicurr", D(2019, 12, 31), 5.0, D(2020, 3, 1), table="a", sec=2)]
    fnd2 = replace(spec("fn_fx_a", "cicurr", table="a", family="compustat_item"), dataset="fundamental2")
    fnd6 = spec("fnd6_cicurr", "cicurr", table="a", family="compustat_item")
    build(tmp_path, rows, [fnd2, fnd6])
    assert at(read(tmp_path, "fn_fx_a"), D(2020, 3, 3)) is None and at(read(tmp_path, "fn_fx_a"), D(2020, 3, 3), sec=2) == 5.0
    assert at(read(tmp_path, "fnd6_cicurr"), D(2020, 3, 3)) == 0.0  # fundamental6 keeps Compustat's zero
