import datetime as dt

import polars as pl
import pytest

from alphalab.build.estimates import build_estimates

D = dt.date


def _cal() -> list[dt.date]:
    out, d = [], D(2020, 1, 1)
    while d <= D(2021, 12, 31):
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = _cal()


def _id_map(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sec_id": [r[0] for r in rows], "id_type": ["ibes_ticker"] * len(rows), "id_value": [r[1] for r in rows],
            "valid_from": [r[2] for r in rows], "valid_to": [r[3] for r in rows], "source": ["t"] * len(rows),
            "available_at": [None] * len(rows),
        },
        schema_overrides={"valid_from": pl.Date, "valid_to": pl.Date, "available_at": pl.Datetime("us", "UTC")},
    )


ID_MAP = _id_map([(1, "AAPL", D(2000, 1, 1), None)])


def statsum(rows: list[dict]) -> pl.LazyFrame:
    base = {"ticker": "AAPL", "statpers": D(2020, 3, 19), "measure": "EPS", "fpi": "1", "fpedats": D(2020, 9, 30),
            "curcode": "USD", "numest": 5, "numup": 1, "numdown": 0, "medest": 1.0, "meanest": 1.1,
            "stdev": 0.1, "highest": 1.5, "lowest": 0.5, "available_at": "pull", "captured_at_utc": "pull"}
    return pl.DataFrame([{**base, **r} for r in rows]).lazy()


def test_available_at_is_session_after_statpers():
    # 2020-03-20 is a Friday: next session Monday 2020-03-23, 00:00 America/New_York (EDT, UTC-4)
    out = build_estimates({"statsum_epsus": statsum([{"statpers": D(2020, 3, 20)}])}, ID_MAP, CAL)["consensus"]
    assert out.height == 1
    row = out.row(0, named=True)
    assert row["available_at"] == dt.datetime(2020, 3, 23, 4, 0, tzinfo=dt.timezone.utc)
    assert row["sec_id"] == 1 and row["source"] == "ibes" and row["statpers"] == D(2020, 3, 20)
    assert row["meanest"] == 1.1 and row["numest"] == 5


def test_ticker_reuse_maps_by_validity():
    idm = _id_map([(1, "ABC", D(2000, 1, 1), D(2020, 6, 30)), (2, "ABC", D(2020, 7, 1), None)])
    raw = {"statsum_epsus": statsum([
        {"ticker": "ABC", "statpers": D(2020, 3, 19)}, {"ticker": "ABC", "statpers": D(2020, 8, 20)},
    ])}
    out = build_estimates(raw, idm, CAL)["consensus"].sort("statpers")
    assert out["sec_id"].to_list() == [1, 2]
    # a ticker linked to two sec_ids on the same date maps to each
    both = _id_map([(1, "ABC", D(2000, 1, 1), None), (2, "ABC", D(2000, 1, 1), None)])
    out = build_estimates({"statsum_epsus": statsum([{"ticker": "ABC"}])}, both, CAL)["consensus"]
    assert sorted(out["sec_id"].to_list()) == [1, 2]
    # unlinked ticker and key date outside link validity are dropped
    out = build_estimates({"statsum_epsus": statsum([{"ticker": "ZZZ"}])}, idm, CAL)["consensus"]
    assert out.is_empty()


def test_par_measures_and_non_usd_dropped():
    raw = {"statsum_epsus": statsum([
        {"measure": "EPS"}, {"measure": "EPSPAR"}, {"measure": "SAL", "curcode": "EUR"},
    ])}
    out = build_estimates(raw, ID_MAP, CAL)["consensus"]
    assert out["measure"].to_list() == ["EPS"]

    det = pl.DataFrame({
        "ticker": ["AAPL"] * 3, "anndats": [D(2020, 3, 19)] * 3, "measure": ["EPS", "EPSPAR", "EPS"],
        "curr": ["USD", "USD", "CAD"], "analys": [1, 1, 1], "estimator": [9, 9, 9], "fpi": ["1"] * 3,
        "fpedats": [D(2020, 9, 30)] * 3, "value": [1.0, 2.0, 3.0],
    }).lazy()
    out = build_estimates({"det_epsus": det}, ID_MAP, CAL)["detail"]
    assert out["value"].to_list() == [1.0]


def test_detail_currency_from_report_curr_then_curr():
    det = pl.DataFrame({
        "ticker": ["AAPL"] * 5, "anndats": [D(2020, 3, 19)] * 5, "measure": ["EPS"] * 5,
        "curr": [None, None, None, "USD", "EUR"], "report_curr": ["USD", "EUR", None, None, "USD"],
        "analys": [1, 2, 3, 4, 5], "estimator": [9] * 5, "fpi": ["1"] * 5,
        "fpedats": [D(2020, 9, 30)] * 5, "value": [1.0, 2.0, 3.0, 4.0, 5.0],
    }).lazy()
    out = build_estimates({"det_epsus": det}, ID_MAP, CAL)["detail"]
    assert sorted(out["value"].to_list()) == [1.0, 4.0, 5.0]  # report_curr wins; curr is the fallback


def test_eps_and_xeps_consensus_union_without_duplicates():
    eps = statsum([{"meanest": 1.0}, {"statpers": D(2020, 4, 16), "meanest": 2.0}])
    xeps = statsum([{"meanest": 9.0}, {"statpers": D(2020, 5, 21), "meanest": 3.0}])
    out = build_estimates({"statsum_epsus": eps, "statsum_xepsus": xeps}, ID_MAP, CAL)["consensus"].sort("statpers")
    assert out["statpers"].to_list() == [D(2020, 3, 19), D(2020, 4, 16), D(2020, 5, 21)]
    assert out["meanest"].to_list() == [1.0, 2.0, 3.0]  # the shared key keeps the eps row


def test_other_tables_and_year_slice():
    rec = pl.DataFrame({"ticker": ["AAPL", "AAPL"], "statpers": [D(2020, 3, 19), D(2021, 3, 18)], "meanrec": [2.0, 1.5],
                        "medrec": [2.0, 1.5], "stdev": [0.1, 0.2], "numrec": [10, 11], "numup": [1, 1],
                        "numdown": [0, 0]}).lazy()
    ptg = pl.DataFrame({"ticker": ["AAPL"], "statpers": [D(2020, 3, 19)], "curr": ["USD"], "meanptg": [150.0],
                        "medptg": [149.0], "stdev": [5.0], "ptghigh": [170.0], "ptglow": [120.0],
                        "numest": [12]}).lazy()
    act = pl.DataFrame({"ticker": ["AAPL"], "anndats": [D(2020, 4, 30)], "measure": ["EPS"], "pdicity": ["QTR"],
                        "pends": [D(2020, 3, 31)], "curr_act": ["USD"], "value": [0.64]}).lazy()
    raw = {"recdsum": rec, "ptgsum": ptg, "act_xepsus": act}
    out = build_estimates(raw, ID_MAP, CAL, year=2020)
    assert out["recs"]["statpers"].to_list() == [D(2020, 3, 19)]
    assert out["targets"]["meanptg"].to_list() == [150.0]
    assert out["actuals"]["value"].to_list() == [0.64]
    assert out["guidance"].is_empty() and out["surprise"].is_empty()
    assert set(out["recs"].columns) == {"sec_id", "source", "available_at", "statpers", "meanrec", "medrec", "stdev",
                                        "numrec", "numup", "numdown"}


def test_guidance_surprise_detail_recs_targets_with_rows():
    ann = D(2020, 4, 30)  # Thursday -> next session Friday 2020-05-01 (EDT, UTC-4)
    avail = dt.datetime(2020, 5, 1, 4, 0, tzinfo=dt.timezone.utc)
    guid = pl.DataFrame({"ticker": ["AAPL"], "anndats": [ann], "measure": ["EPS"], "pdicity": ["QTR"], "curr": ["USD"],
                         "prd_yr": [2020], "prd_mon": [6], "val_1": [1.0], "val_2": [1.2]}).lazy()
    surp = pl.DataFrame({"ticker": ["AAPL"], "anndats": [ann], "measure": ["EPS"], "fiscalp": ["QTR"],
                         "pyear": [2020], "pmon": [3], "actual": [0.64], "surpmean": [0.1], "surpstdev": [0.02],
                         "suescore": [2.5]}).lazy()
    det = pl.DataFrame({"ticker": ["AAPL"], "anndats": [ann], "measure": ["EPS"], "curr": ["USD"], "fpi": ["6"],
                        "analys": [7], "estimator": [3], "fpedats": [D(2020, 6, 30)], "value": [0.7]}).lazy()
    rec = pl.DataFrame({"ticker": ["AAPL"], "statpers": [ann], "meanrec": [2.0], "medrec": [2.0], "stdev": [0.1],
                        "numrec": [10], "numup": [1], "numdown": [0]}).lazy()
    ptg = pl.DataFrame({"ticker": ["AAPL"], "statpers": [ann], "curr": ["USD"], "meanptg": [150.0], "medptg": [149.0],
                        "stdev": [5.0], "ptghigh": [170.0], "ptglow": [120.0], "numest": [12]}).lazy()
    out = build_estimates({"det_guidance": guid, "surpsum": surp, "det_epsus": det, "recdsum": rec, "ptgsum": ptg},
                          ID_MAP, CAL)
    expect = {
        "guidance": {"measure": "EPS", "pdicity": "QTR", "prd_yr": 2020, "prd_mon": 6, "anndats": ann,
                     "val_1": 1.0, "val_2": 1.2},
        "surprise": {"measure": "EPS", "fiscalp": "QTR", "pyear": 2020, "pmon": 3, "anndats": ann, "actual": 0.64,
                     "surpmean": 0.1, "surpstdev": 0.02, "suescore": 2.5},
        "detail": {"measure": "EPS", "fpi": "6", "analys": "7", "estimator": "3", "anndats": ann,
                   "fpedats": D(2020, 6, 30), "value": 0.7},
        "recs": {"statpers": ann, "meanrec": 2.0, "medrec": 2.0, "stdev": 0.1, "numrec": 10, "numup": 1, "numdown": 0},
        "targets": {"statpers": ann, "meanptg": 150.0, "medptg": 149.0, "stdev": 5.0, "ptghigh": 170.0,
                    "ptglow": 120.0, "numest": 12},
    }
    for name, want in expect.items():
        df = out[name]
        assert df.height == 1, name
        row = df.row(0, named=True)
        assert row.pop("sec_id") == 1 and row.pop("source") == "ibes" and row.pop("available_at") == avail, name
        assert row == want, name
    assert out["guidance"].schema["prd_yr"] == pl.Int64 and out["surprise"].schema["pmon"] == pl.Int64
    assert out["surprise"].schema["fiscalp"] == pl.String and out["guidance"].schema["pdicity"] == pl.String
    assert out["guidance"].schema["val_1"] == pl.Float64 and out["recs"].schema["numrec"] == pl.Int64


def test_links_ending_on_the_link_table_end_are_open():
    # no link is open: the latest valid_to (2020-12-31) is the link table's last date, not a real end
    idm = _id_map([(1, "AAA", D(2000, 1, 1), D(2020, 12, 31)), (2, "BBB", D(2000, 1, 1), D(2020, 6, 30)),
                   (3, "CCC", D(2000, 1, 1), D(2020, 12, 31))])
    raw = {"statsum_epsus": statsum([
        {"ticker": "AAA", "statpers": D(2021, 3, 18)}, {"ticker": "BBB", "statpers": D(2020, 8, 20)},
        {"ticker": "BBB", "statpers": D(2020, 6, 18)}, {"ticker": "CCC", "statpers": D(2021, 5, 20)},
    ])}
    out = build_estimates(raw, idm, CAL)["consensus"].sort("statpers")
    assert list(zip(out["sec_id"], out["statpers"])) == [(2, D(2020, 6, 18)), (1, D(2021, 3, 18)), (3, D(2021, 5, 20))]
    # with an open link present the table marks open links itself: a closed link stays closed
    idm = _id_map([(1, "AAA", D(2000, 1, 1), D(2020, 12, 31)), (2, "BBB", D(2000, 1, 1), None)])
    out = build_estimates({"statsum_epsus": statsum([{"ticker": "AAA", "statpers": D(2021, 3, 18)}])}, idm, CAL)
    assert out["consensus"].is_empty()


def test_year_slice_compares_the_raw_date_type():
    from alphalab.build.estimates import _in_year

    df = pl.DataFrame({"d": [D(2019, 12, 31), D(2020, 1, 1), D(2020, 12, 31), D(2021, 1, 1)]})
    for frame in (df, df.with_columns(pl.col("d").cast(pl.Datetime)), df.with_columns(pl.col("d").cast(pl.String))):
        got = frame.filter(_in_year(frame.schema["d"], "d", 2020))["d"]
        got = (got.str.to_date() if got.dtype == pl.String else got.cast(pl.Date)).to_list()  # polars 2: no str cast
        assert got == [D(2020, 1, 1), D(2020, 12, 31)], frame.schema
    # a string key date slices the same as a Date one
    raw = {"statsum_epsus": statsum([{"statpers": D(2020, 3, 19)}, {"statpers": D(2021, 3, 18)}]).with_columns(
        pl.col("statpers").cast(pl.String))}
    assert build_estimates(raw, ID_MAP, CAL, year=2021)["consensus"]["statpers"].to_list() == [D(2021, 3, 18)]


class _FakeLake:
    """LakeClient stand-in over a local directory: records mirrored prefixes and uploads."""

    def __init__(self, root):
        self.root, self.mirrored, self.put = root, [], []

    def local_path(self, key):
        return self.root / key

    def mirror(self, prefix):
        self.mirrored.append(prefix)
        return self.local_path(prefix)

    def put_file(self, local, key):
        self.put.append(key)


def _lake(tmp_path, rec_dates):
    from alphalab.build.estimates import CALENDAR_KEY, ID_MAP_KEY, RAW_PREFIXES

    lake = _FakeLake(tmp_path)
    for key, df in ((ID_MAP_KEY, ID_MAP), (CALENDAR_KEY, pl.DataFrame({"date": _cal_from(D(2009, 1, 2))}))):
        lake.local_path(key).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(lake.local_path(key))
    rec = pl.DataFrame({"ticker": "AAPL", "statpers": rec_dates, "meanrec": 2.0, "medrec": 2.0, "stdev": 0.1,
                        "numrec": 10, "numup": 1, "numdown": 0})
    d = lake.local_path(RAW_PREFIXES["recdsum"]) / "part-0.parquet"
    d.parent.mkdir(parents=True, exist_ok=True)
    rec.write_parquet(d)
    ptg = pl.DataFrame({"ticker": ["AAPL"], "statpers": [D(2010, 3, 18)], "curr": ["USD"], "meanptg": [150.0],
                        "medptg": [149.0], "stdev": [5.0], "ptghigh": [170.0], "ptglow": [120.0], "numest": [12]})
    d = lake.local_path(RAW_PREFIXES["ptgsum"]) / "part-0.parquet"
    d.parent.mkdir(parents=True, exist_ok=True)
    ptg.write_parquet(d)
    return lake


def _cal_from(start, end=D(2011, 12, 30)) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def test_lake_build_years_start_two_years_before_the_calendar(tmp_path):
    from alphalab.build.estimates import CALENDAR_KEY, ID_MAP_KEY, build_estimates_lake

    # calendar starts 2009-01-02: 1990 and 2006 are not built, 2007/2008 are (available on the first session)
    lake = _lake(tmp_path, [D(1990, 3, 15), D(2006, 3, 16), D(2007, 3, 15), D(2008, 12, 30), D(2010, 3, 18)])
    counts, paths = build_estimates_lake(lake, ["recs"])
    assert counts == {"recs": 3}
    assert [p.name for p in paths] == ["year=2007.parquet", "year=2008.parquet", "year=2010.parquet"]
    first = pl.read_parquet(paths[0])
    assert first["available_at"].to_list() == [dt.datetime(2009, 1, 2, 5, 0, tzinfo=dt.timezone.utc)]
    assert ID_MAP_KEY in lake.mirrored and CALENDAR_KEY in lake.mirrored  # read after mirroring, like the builders
    assert not any("targets" in k for k in lake.put)  # only the tables asked for
    with pytest.raises(ValueError, match="nope"):
        build_estimates_lake(lake, ["nope"])


def test_cli_build_estimates_tables(monkeypatch):
    from unittest import mock

    from alphalab import cli

    args = cli._build_parser().parse_args(["build", "estimates", "--tables", "recs, targets"])
    assert args.tables == ["recs", "targets"] and args.handler is cli._cmd_build_estimates
    assert cli._build_parser().parse_args(["build", "estimates"]).tables is None
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["build", "estimates", "--tables", "recs,bogus"])
    with mock.patch("alphalab.build.estimates.build_estimates_lake", return_value=({}, [])) as b, \
         mock.patch("alphalab.lake.client.LakeClient.from_env", return_value="client"):
        assert cli._run_subcommand(["build", "estimates", "--tables", "recs"]) == 0
    b.assert_called_once_with("client", ["recs"])
