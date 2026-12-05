import datetime as dt
import json
from zoneinfo import ZoneInfo

import polars as pl

from alphalab.build import features_anl4 as f
from alphalab.fields.field_map import FieldSpec

D = dt.date
NY, UTC = ZoneInfo("America/New_York"), dt.timezone.utc


def _cal(start=D(2019, 1, 1), end=D(2021, 12, 31)) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = _cal()


def avail(key: dt.date) -> dt.datetime:
    d = key + dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return dt.datetime(d.year, d.month, d.day, tzinfo=NY).astimezone(UTC)


def frame(rows, schema, key):
    rows = [{**r, "source": "ibes", "available_at": avail(r[key])} for r in rows]
    full = {**schema, "source": pl.String, "available_at": pl.Datetime("us", "UTC")}
    return pl.DataFrame(rows, schema=full).lazy()


def cons(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "fpi": pl.String, "statpers": pl.Date, "fpedats": pl.Date,
              "meanest": pl.Float64, "medest": pl.Float64, "highest": pl.Float64, "lowest": pl.Float64,
              "stdev": pl.Float64, "numest": pl.Int64, "numup": pl.Int64, "numdown": pl.Int64}
    return frame([{"sec_id": 1, "measure": "EPS", **r} for r in rows], schema, "statpers")


def acts(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "pdicity": pl.String, "pends": pl.Date,
              "anndats": pl.Date, "value": pl.Float64}
    return frame([{"sec_id": 1, "measure": "EPS", "pdicity": "ANN", **r} for r in rows], schema, "anndats")


def guid(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "pdicity": pl.String, "prd_yr": pl.Int64,
              "prd_mon": pl.Int64, "anndats": pl.Date, "val_1": pl.Float64, "val_2": pl.Float64}
    return frame([{"sec_id": 1, "measure": "EPS", "pdicity": "ANN", "val_2": None, **r} for r in rows], schema, "anndats")


def det(*rows):
    schema = {"sec_id": pl.Int64, "measure": pl.String, "fpi": pl.String, "analys": pl.String,
              "estimator": pl.String, "anndats": pl.Date, "fpedats": pl.Date, "value": pl.Float64}
    return frame([{"sec_id": 1, "measure": "EPS", "fpi": "1", "estimator": "BRK", "fpedats": D(2020, 12, 31), **r}
                  for r in rows], schema, "anndats")


def empty(name):
    return {"consensus": cons, "actuals": acts, "guidance": guid, "detail": det}[name]()


def est(**tables):
    return {n: tables.get(n, empty(n)) for n in ("consensus", "actuals", "guidance", "detail")}


def spec(fid, family, **params):
    return FieldSpec(fid, "analyst4", "MATRIX", family, params, ("unvalidated",))


def build(tmp_path, e, specs, years=range(2020, 2022)):
    return f.build_anl4(e, specs, CAL, tmp_path, years)


def read(tmp_path, field, year) -> pl.DataFrame:
    return pl.read_parquet(tmp_path / field / f"year={year}.parquet")


def at(df, d, sec=1):
    return df.filter(pl.col("date") == d)[str(sec)].item()


def test_consensus_carries_forward_and_goes_stale(tmp_path):
    e = est(consensus=cons(
        {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 1.5, "numest": 4},
        {"fpi": "1", "statpers": D(2020, 5, 21), "fpedats": D(2020, 12, 31), "meanest": 1.7, "numest": 5},
    ))
    out = build(tmp_path, e, [spec("est_eps", "ibes_stat", measure="EPS", fpi=1, stat="mean"),
                              spec("est_n", "ibes_stat", measure="EPS", fpi=1, stat="number")], years=range(2020, 2021))
    assert out == ["est_eps", "est_n"]
    df = read(tmp_path, "est_eps", 2020)
    assert at(df, D(2020, 3, 19)) is None  # usable from the next session
    assert at(df, D(2020, 3, 20)) == 1.5
    assert at(df, D(2020, 5, 21)) == 1.5
    assert at(df, D(2020, 5, 22)) == 1.7
    # statpers 2020-05-21 + 120 days = 2020-09-18 (a Friday): last day shown
    assert at(df, D(2020, 9, 18)) == 1.7
    assert at(df, D(2020, 9, 21)) is None
    assert at(read(tmp_path, "est_n", 2020), D(2020, 6, 1)) == 5.0
    meta = json.loads((tmp_path / "est_eps" / "year=2020.meta.json").read_text())
    assert meta["kind"] == "MATRIX" and meta["dataset"] == "analyst4" and "rule" in meta


def test_fy1_rolls_after_actual(tmp_path):
    e = est(
        consensus=cons(
            {"fpi": "1", "statpers": D(2020, 12, 17), "fpedats": D(2020, 12, 31), "meanest": 1.0},
            {"fpi": "2", "statpers": D(2020, 12, 17), "fpedats": D(2021, 12, 31), "meanest": 2.0},
            # security 2: no actual; FY1 rolls at fpedats + 120 days (2021-04-30)
            {"sec_id": 2, "fpi": "1", "statpers": D(2021, 2, 1), "fpedats": D(2020, 12, 31), "meanest": 3.0},
            {"sec_id": 2, "fpi": "2", "statpers": D(2021, 2, 1), "fpedats": D(2021, 12, 31), "meanest": 4.0},
        ),
        actuals=acts({"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9}),
    )
    build(tmp_path, e, [spec("est_eps", "ibes_stat", measure="EPS", fpi="1", stat="mean")], years=range(2021, 2022))
    df = read(tmp_path, "est_eps", 2021)
    assert at(df, D(2021, 2, 10)) == 1.0
    assert at(df, D(2021, 2, 11)) == 2.0  # actual announced 2021-02-10, usable 2021-02-11
    assert at(df, D(2021, 3, 1), sec=2) == 3.0
    assert at(df, D(2021, 4, 29), sec=2) == 3.0
    assert at(df, D(2021, 4, 30), sec=2) == 4.0


def test_actual_carries_until_400_days(tmp_path):
    e = est(actuals=acts({"pends": D(2019, 12, 31), "anndats": D(2020, 2, 10), "value": 0.9},
                         {"pends": D(2020, 12, 31), "anndats": D(2021, 2, 9), "value": 1.2}))
    build(tmp_path, e, [spec("act_eps", "ibes_actual", measure="EPS", pdicity="ANN")])
    assert at(read(tmp_path, "act_eps", 2020), D(2020, 6, 1)) == 0.9
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 2, 9)) == 0.9
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 2, 10)) == 1.2
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 12, 31)) == 1.2


def test_actual_expires_after_400_days(tmp_path):
    e = est(actuals=acts({"pends": D(2019, 12, 31), "anndats": D(2020, 2, 10), "value": 0.9}))
    build(tmp_path, e, [spec("act_eps", "ibes_actual", measure="EPS", pdicity="ANN")])
    # anndats 2020-02-10 + 400 days = 2021-03-16 (2020 is a leap year)
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 3, 16)) == 0.9
    assert at(read(tmp_path, "act_eps", 2021), D(2021, 3, 17)) is None


def test_guidance_mid_min_max(tmp_path):
    e = est(
        guidance=guid(
            {"prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.0, "val_2": 2.0},
            {"sec_id": 2, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 1.0},
            # security 3: nearest period wins although the later one was announced afterwards
            {"sec_id": 3, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 2, 10), "val_1": 5.0},
            {"sec_id": 3, "prd_yr": 2021, "prd_mon": 12, "anndats": D(2020, 6, 10), "val_1": 7.0},
        ),
        actuals=acts({"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9},
                     {"sec_id": 3, "pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9}),
    )
    out = build(tmp_path, e, [spec("g_mid", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid"),
                              spec("g_min", "ibes_guidance", measure="EPS", pdicity="ANN", stat="min"),
                              spec("g_max", "ibes_guidance", measure="EPS", pdicity="ANN", stat="max")])
    assert out == ["g_mid", "g_min", "g_max"]
    d = D(2020, 6, 1)
    assert (at(read(tmp_path, "g_mid", 2020), d), at(read(tmp_path, "g_min", 2020), d),
            at(read(tmp_path, "g_max", 2020), d)) == (1.5, 1.0, 2.0)
    assert (at(read(tmp_path, "g_mid", 2020), d, 2), at(read(tmp_path, "g_min", 2020), d, 2),
            at(read(tmp_path, "g_max", 2020), d, 2)) == (1.0, 1.0, 1.0)
    assert at(read(tmp_path, "g_mid", 2020), D(2020, 6, 1), 3) == 5.0
    g21 = read(tmp_path, "g_mid", 2021)
    assert at(g21, D(2021, 2, 10)) == 1.5
    assert at(g21, D(2021, 2, 11)) is None  # the period's actual is announced
    assert at(g21, D(2021, 2, 11), 3) == 7.0  # carried on to the next period's guidance


def test_flag_codes_new_revision_reiteration(tmp_path):
    e = est(detail=det(
        {"analys": "A", "anndats": D(2020, 2, 3), "value": 1.0},
        {"analys": "A", "anndats": D(2020, 3, 2), "value": 1.1},
        {"analys": "A", "anndats": D(2020, 4, 1), "value": 1.1},
        # security 2: the analyst's first estimate was made as FY2 in 2019 -> same value as FY1 is a reiteration
        {"sec_id": 2, "fpi": "2", "analys": "B", "anndats": D(2019, 11, 4), "value": 2.0},
        {"sec_id": 2, "analys": "B", "anndats": D(2020, 2, 3), "value": 2.0},
    ))
    out = build(tmp_path, e, [spec("flag", "ibes_flag", measure="EPS", fpi=1)], years=range(2020, 2021))
    assert out == ["flag"]
    df = read(tmp_path, "flag", 2020)
    assert at(df, D(2020, 2, 3)) is None
    assert at(df, D(2020, 2, 4)) == 1.0
    assert at(df, D(2020, 3, 3)) == 2.0
    assert at(df, D(2020, 4, 2)) == 3.0
    # event 2020-04-01 + 90 days = 2020-06-30
    assert at(df, D(2020, 6, 30)) == 3.0
    assert at(df, D(2020, 7, 1)) is None
    assert at(df, D(2020, 2, 4), sec=2) == 3.0


def test_family_without_table_files_is_skipped_with_one_warning(tmp_path, caplog):
    e = est(consensus=cons(
        {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 1.5, "numest": 4},
    ))
    del e["detail"]
    specs = [spec("flag1", "ibes_flag", measure="EPS", fpi=1), spec("flag2", "ibes_flag", measure="EPS", fpi=2),
             spec("est_eps", "ibes_stat", measure="EPS", fpi=1, stat="mean")]
    with caplog.at_level("WARNING"):
        out = build(tmp_path, e, specs, years=range(2020, 2022))
    assert out == ["est_eps"]
    assert [r for r in caplog.records if "ibes_flag" in r.getMessage()].__len__() == 1
    assert not (tmp_path / "flag1").exists()


def test_no_rows_year_writes_nothing(tmp_path):
    out = build(tmp_path, est(), [spec("est_eps", "ibes_stat", measure="EPS", fpi="1", stat="mean")],
                years=range(2020, 2021))
    assert out == []
    assert not (tmp_path / "est_eps").exists()


def test_new_fy1_row_replaces_bridged_fy2_and_bridge_goes_stale(tmp_path):
    fy1 = {"fpi": "1", "statpers": D(2020, 12, 17), "fpedats": D(2020, 12, 31), "meanest": 1.0}
    fy2 = {"fpi": "2", "statpers": D(2020, 12, 17), "fpedats": D(2021, 12, 31), "meanest": 2.0}
    actual = {"pends": D(2020, 12, 31), "anndats": D(2021, 2, 10), "value": 0.9}
    e = est(
        consensus=cons(
            fy1, fy2,
            # the next fiscal year's own FY1 row arrives later (security 1 only)
            {"fpi": "1", "statpers": D(2021, 3, 18), "fpedats": D(2021, 12, 31), "meanest": 5.0},
            {**fy1, "sec_id": 2}, {**fy2, "sec_id": 2},
        ),
        actuals=acts(actual, {**actual, "sec_id": 2}),
    )
    build(tmp_path, e, [spec("est_eps", "ibes_stat", measure="EPS", fpi="1", stat="mean")], years=range(2021, 2022))
    df = read(tmp_path, "est_eps", 2021)
    assert at(df, D(2021, 2, 11)) == 2.0  # bridged FY2 value after the roll
    assert at(df, D(2021, 3, 18)) == 2.0
    assert at(df, D(2021, 3, 19)) == 5.0  # the new FY1 row (usable from the session after statpers) takes over
    assert at(df, D(2021, 6, 1)) == 5.0
    # security 2 never gets a new FY1 row: the bridged value lasts until its statpers + 120 days (2021-04-16)
    assert at(df, D(2021, 4, 16), sec=2) == 2.0
    assert at(df, D(2021, 4, 19), sec=2) is None


def test_guidance_without_actual_ends_400_days_after_period_end(tmp_path):
    e = est(guidance=guid(
        # period 2019-12 never gets an actual: ends 2019-12-31 + 400 days = 2021-02-03 (exclusive)
        {"prd_yr": 2019, "prd_mon": 12, "anndats": D(2019, 6, 10), "val_1": 1.0},
        # security 2: a live past period, then a future period announced later wins while both are live
        {"sec_id": 2, "prd_yr": 2019, "prd_mon": 12, "anndats": D(2019, 6, 10), "val_1": 1.0},
        {"sec_id": 2, "prd_yr": 2020, "prd_mon": 12, "anndats": D(2020, 3, 2), "val_1": 9.0},
    ))
    build(tmp_path, e, [spec("g_mid", "ibes_guidance", measure="EPS", pdicity="ANN", stat="mid")])
    g20, g21 = read(tmp_path, "g_mid", 2020), read(tmp_path, "g_mid", 2021)
    assert at(g20, D(2020, 6, 1)) == 1.0  # past period, still live
    assert at(g21, D(2021, 2, 2)) == 1.0
    assert at(g21, D(2021, 2, 3)) is None
    assert at(g20, D(2020, 3, 3), sec=2) == 9.0  # future period beats the past one
    assert at(g20, D(2020, 3, 2), sec=2) == 1.0  # before the future guidance is usable
    assert at(g20, D(2020, 6, 1), sec=2) == 9.0
    # in 2021 both are past periods: the most recent one wins, the 2019 one still being live on 2021-02-02
    assert at(g21, D(2021, 2, 2), sec=2) == 9.0 and at(g21, D(2021, 2, 3), sec=2) == 9.0


def test_quarterly_fpi_and_other_stat_columns(tmp_path):
    e = est(consensus=cons(
        {"fpi": "6", "statpers": D(2020, 3, 19), "fpedats": D(2020, 6, 30), "meanest": 0.4, "stdev": 0.3, "numest": 7},
        {"fpi": "1", "statpers": D(2020, 3, 19), "fpedats": D(2020, 12, 31), "meanest": 1.5, "stdev": 0.9, "numest": 4},
    ))
    out = build(tmp_path, e, [spec("q_n", "ibes_stat", measure="EPS", fpi=6, stat="number"),
                              spec("q_std", "ibes_stat", measure="EPS", fpi="6", stat="std"),
                              spec("fy_std", "ibes_stat", measure="EPS", fpi=1, stat="std")], years=range(2020, 2021))
    assert out == ["q_n", "q_std", "fy_std"]
    assert at(read(tmp_path, "q_n", 2020), D(2020, 3, 20)) == 7.0
    assert at(read(tmp_path, "q_std", 2020), D(2020, 3, 20)) == 0.3
    assert at(read(tmp_path, "fy_std", 2020), D(2020, 3, 20)) == 0.9
    # no roll for quarters: only the 120-day staleness (2020-03-19 + 120 = 2020-07-17)
    assert at(read(tmp_path, "q_n", 2020), D(2020, 7, 17)) == 7.0
    assert at(read(tmp_path, "q_n", 2020), D(2020, 7, 20)) is None
