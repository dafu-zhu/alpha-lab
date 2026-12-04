import datetime as dt
import json

import polars as pl

from alphalab.build import features_vector as f
from alphalab.fields.field_map import FieldSpec

D = dt.date


def _cal(start=D(2020, 1, 1), end=D(2021, 12, 31)):
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = _cal()


def row(item, datadate, value, valid_from, valid_to=None, sec=1, table="q"):
    return {"sec_id": sec, "table": table, "item": item, "datadate": datadate, "fyear": datadate.year,
            "fqtr": (datadate.month - 1) // 3 + 1, "value": value, "valid_from": valid_from, "valid_to": valid_to,
            "source": "t", "available_at": None}


def pit(rows) -> pl.LazyFrame:
    schema = {"sec_id": pl.Int64, "table": pl.String, "item": pl.String, "datadate": pl.Date, "fyear": pl.Int64,
              "fqtr": pl.Int64, "value": pl.Float64, "valid_from": pl.Date, "valid_to": pl.Date,
              "source": pl.String, "available_at": pl.Datetime("us", "UTC")}
    return pl.DataFrame(rows, schema=schema).lazy()


SPEC = FieldSpec("fnd6_x_atq", "fundamental6", "VECTOR", "compustat_events", {"table": "q", "item": "atq"}, ("unvalidated",))


def at(df, d, sec=1):
    return df.filter(pl.col("date") == d)[str(sec)].item().to_list()


def test_compustat_events_lists_versions_oldest_first(tmp_path):
    rows = [
        row("atq", D(2019, 12, 31), 100.0, D(2020, 1, 10), D(2020, 3, 9)),   # original
        row("atq", D(2019, 12, 31), 90.0, D(2020, 3, 10), D(2020, 5, 19)),   # restated
        row("atq", D(2019, 12, 31), 100.0, D(2020, 5, 20)),                  # changed back: separate row
        row("atq", D(2019, 9, 30), 70.0, D(2019, 11, 1)),                    # older period: never shown
        row("atq", D(2020, 3, 31), 120.0, D(2020, 6, 1)),                    # newer period takes over
        row("atq", D(2019, 12, 31), 5.0, D(2020, 1, 10), sec=2, table="a"),  # other table: ignored
    ]
    done = f.build_vector(pit(rows), [SPEC], CAL, tmp_path, range(2020, 2021))
    assert done == ["fnd6_x_atq"]
    df = pl.read_parquet(tmp_path / "fnd6_x_atq" / "year=2020.parquet")
    assert df.schema["1"] == pl.List(pl.Float64) and df.columns == ["date", "1"]
    assert df.height == len([d for d in CAL if d.year == 2020])
    assert at(df, D(2020, 1, 9)) == [70.0]          # only the older period visible
    assert at(df, D(2020, 1, 10)) == [100.0]
    assert at(df, D(2020, 3, 10)) == [100.0, 90.0]
    assert at(df, D(2020, 5, 20)) == [100.0, 90.0, 100.0]
    assert at(df, D(2020, 6, 1)) == [120.0]
    assert at(df, D(2020, 12, 31)) == [120.0]
    meta = json.loads((tmp_path / "fnd6_x_atq" / "year=2020.meta.json").read_text())
    assert meta["kind"] == "VECTOR" and meta["dataset"] == "fundamental6"
    assert meta["rule"]["params"] == {"table": "q", "item": "atq"}


def test_multi_sec_different_availability_and_missing_item(tmp_path):
    rows = [
        row("atq", D(2019, 12, 31), 1.0, D(2020, 2, 3), sec=1),
        row("atq", D(2019, 12, 31), 2.0, D(2020, 4, 1), sec=2),
        row("atq", D(2019, 12, 31), 2.5, D(2020, 4, 20), sec=2),
        row("ltq", D(2019, 12, 31), 9.0, D(2020, 1, 2), sec=3),  # other item only
    ]
    f.build_vector(pit(rows), [SPEC], CAL, tmp_path, range(2020, 2021))
    df = pl.read_parquet(tmp_path / "fnd6_x_atq" / "year=2020.parquet")
    assert df.columns == ["date", "1", "2"]  # sec 3 has no atq: no column
    assert df.filter(pl.col("date") == D(2020, 1, 2))["1"].item() is None
    assert at(df, D(2020, 2, 3)) == [1.0]
    assert df.filter(pl.col("date") == D(2020, 3, 31))["2"].item() is None
    assert at(df, D(2020, 4, 1), 2) == [2.0] and at(df, D(2020, 4, 20), 2) == [2.0, 2.5]
    assert at(df, D(2020, 12, 31), 1) == [1.0]


def test_every_row_stale_writes_no_file_and_warns(tmp_path, caplog):
    rows = [row("atq", D(2017, 12, 31), 1.0, D(2018, 2, 1))]  # stale from 2019-03-27 on
    with caplog.at_level("WARNING"):
        done = f.build_vector(pit(rows), [SPEC], CAL, tmp_path, range(2020, 2021))
    assert done == [] and not (tmp_path / "fnd6_x_atq").exists()
    assert "no fundamentals_pit list" in caplog.text


def test_staleness_cuts_the_list_inside_the_year(tmp_path):
    rows = [row("atq", D(2019, 1, 31), 1.0, D(2019, 3, 1))]  # shown through datadate + 450d = 2020-04-26
    f.build_vector(pit(rows), [SPEC], CAL, tmp_path, range(2020, 2021))
    df = pl.read_parquet(tmp_path / "fnd6_x_atq" / "year=2020.parquet")
    assert at(df, D(2020, 4, 24)) == [1.0]
    assert df.filter(pl.col("date") == D(2020, 4, 28))["1"].item() is None
