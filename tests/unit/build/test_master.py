import datetime as dt

import polars as pl
import pytest

from alphalab.build import master as m

D = dt.date


def _perm(*v):
    return pl.Series(v, dtype=pl.Int64)


def test_sec_id_uses_lake_id_when_permno_known():
    lake = pl.DataFrame({"sec_id": [5, 7], "permno": [100, None]}, schema={"sec_id": pl.Int64, "permno": pl.Int64})
    out = m.resolve_sec_ids(lake, _perm(100))
    assert out.to_dicts() == [{"permno": 100, "sec_id": 5, "predecessor": False}]


def test_sec_id_prefers_lake_id_map():
    lake = pl.DataFrame({"sec_id": [5], "permno": [100]})
    idm = pl.DataFrame({"key_type": ["permno", "cusip"], "key": ["150", "x"], "sec_id": [5, 5]})
    out = m.resolve_sec_ids(lake, _perm(100, 150), idm).sort("permno")
    assert out["sec_id"].to_list() == [5, 5]
    assert out["predecessor"].to_list() == [False, True]


def test_sec_id_falls_back_to_permno():
    lake = pl.DataFrame({"sec_id": [5], "permno": [100]})
    out = m.resolve_sec_ids(lake, _perm(100, 200)).sort("permno")
    assert out.select("permno", "sec_id").to_dicts() == [{"permno": 100, "sec_id": 5}, {"permno": 200, "sec_id": 200}]


def test_sec_id_collision_raises():
    # lake-generated sec_id (null permno) equals a CRSP permno of some other security
    lake = pl.DataFrame({"sec_id": [200], "permno": [None]}, schema={"sec_id": pl.Int64, "permno": pl.Int64})
    with pytest.raises(m.MasterBuildError, match="200"):
        m.resolve_sec_ids(lake, _perm(200, 300))


def test_predecessor_permno_maps_to_lake_sec_id():
    # WKEY (CRSP permno 19147) became WQEY (permno 29907); the lake keeps sec_id 19147
    lake = pl.DataFrame({"sec_id": [19147], "permno": [29907]})
    out = m.resolve_sec_ids(lake, _perm(19147, 29907)).sort("permno")
    assert out.to_dicts() == [
        {"permno": 19147, "sec_id": 19147, "predecessor": True},
        {"permno": 29907, "sec_id": 19147, "predecessor": False},
    ]


def _crsp_names():
    return pl.DataFrame(
        {
            "permno": [10, 10],
            "permco": [1, 1],
            "namedt": [D(2018, 1, 1), D(2020, 6, 1)],
            "nameenddt": [D(2020, 5, 31), D(2022, 12, 31)],
            "cusip": ["AAAAAAAA", "BBBBBBBB"],
            "ticker": ["OLD", "NEW"],
            "issuernm": ["Old Co", "New Co"],
            "primaryexch": ["Q", "N"],
            "shareclass": [None, None],
            "securitytype": ["EQTY", "EQTY"],
            "securitysubtype": ["COM", "COM"],
            "available_at": [dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc)] * 2,
        },
        schema_overrides={"permno": pl.Int32, "permco": pl.Int32, "shareclass": pl.String},
    )


def test_boundary_continuity():
    lake = pl.DataFrame(
        {
            "sec_id": [5],
            "valid_from": [D(2021, 1, 4)],
            "valid_to": [None],  # open
            "ticker": ["NEW"],
            "exchange": ["NYSE"],
            "source": ["taq"],
            "available_at": [dt.datetime(2021, 1, 4, 14, 30, tzinfo=dt.timezone.utc)],
        },
        schema_overrides={"valid_to": pl.Date},
    )
    sec_map = pl.DataFrame({"permno": [10], "sec_id": [5]})
    out = m.build_listings(_crsp_names().lazy(), lake.lazy(), sec_map.lazy()).sort("valid_from")
    assert out["sec_id"].unique().to_list() == [5]
    assert out["valid_from"].to_list() == [D(2018, 1, 1), D(2020, 6, 1), D(2021, 1, 4)]
    # inclusive valid_to; each row starts the day after the previous one ends
    assert out["valid_to"].to_list() == [D(2020, 5, 31), D(2021, 1, 3), None]
    m.assert_no_overlap(out)


def test_lake_half_open_valid_to_becomes_inclusive():
    lake = pl.DataFrame(
        {
            "sec_id": [5, 5],
            "valid_from": [D(2021, 1, 4), D(2022, 3, 1)],
            "valid_to": [D(2022, 3, 1), None],
            "ticker": ["A", "B"],
            "exchange": ["NYSE", "NYSE"],
            "source": ["taq", "taq"],
            "available_at": [dt.datetime(2021, 1, 4, tzinfo=dt.timezone.utc)] * 2,
        }
    )
    out = m.build_listings(
        _crsp_names().clear().lazy(), lake.lazy(), pl.DataFrame({"permno": [10], "sec_id": [5]}).lazy()
    ).sort("valid_from")
    assert out["valid_to"].to_list() == [D(2022, 2, 28), None]
    m.assert_no_overlap(out)


def test_assert_no_overlap_raises():
    bad = pl.DataFrame(
        {
            "sec_id": [1, 1],
            "valid_from": [D(2020, 1, 1), D(2020, 6, 1)],
            "valid_to": [D(2020, 6, 1), None],
        }
    )
    with pytest.raises(m.MasterBuildError):
        m.assert_no_overlap(bad)


def test_gics_via_ccm_respects_link_dates():
    hgic = pl.DataFrame(
        {
            "gvkey": ["001", "001", "002"],
            "indtype": ["GICS", "GICS", "SIC"],
            "gsector": ["20", "25", "99"],
            "gind": ["201010", "251010", "990000"],
            "gsubind": ["20101010", "25101010", "99000000"],
            "indfrom": [D(2000, 1, 1), D(2016, 1, 1), D(2000, 1, 1)],
            "indthru": [D(2015, 12, 31), None, None],
        }
    )
    ccm = pl.DataFrame(
        {
            "gvkey": ["001", "001", "001"],
            "linktype": ["LU", "LC", "NU"],
            "linkprim": ["P", "C", "P"],
            "lpermno": [10.0, 10.0, 11.0],
            "linkdt": [D(2010, 1, 1), D(2017, 1, 1), D(2000, 1, 1)],
            "linkenddt": [D(2016, 12, 31), None, None],
        }
    )
    sec_map = pl.DataFrame({"permno": [10, 11], "sec_id": [5, 6]})
    out = m.gics_via_ccm(hgic.lazy(), ccm.lazy(), sec_map.lazy()).sort("date_from")
    assert out.columns == ["sec_id", "date_from", "date_to", "sector", "industry", "subindustry"]
    rows = out.select("sec_id", "date_from", "date_to", "sector", "industry").rows()
    assert rows == [
        (5, D(2010, 1, 1), D(2015, 12, 31), "20", "201010"),
        (5, D(2016, 1, 1), D(2016, 12, 31), "25", "251010"),
        (5, D(2017, 1, 1), None, "25", "251010"),
    ]  # NU link and non-GICS rows excluded; nothing before linkdt


def test_taq_symbol_format():
    taq = pl.DataFrame(
        {
            "date": [D(2020, 1, 2), D(2020, 1, 3), D(2020, 1, 6), D(2020, 1, 2), D(2020, 1, 8)],
            "sym_root": ["BRK", "BRK", "BRK", "AAPL", "AAPL"],
            "sym_suffix": ["B", "B", "B", None, None],
            "permno": [10, 10, 10, 20, 20],
        }
    )
    out = m.taq_ranges(taq.lazy()).sort("id_value", "valid_from").collect()
    assert out["id_value"].to_list() == ["AAPL", "AAPL", "BRK.B"]
    # 01-06 follows 01-03 in the table's own trading days (weekend gap) -> one range;
    # AAPL 01-08 comes after 01-03/01-06 trading days were skipped -> separate range
    assert out["valid_from"].to_list() == [D(2020, 1, 2), D(2020, 1, 8), D(2020, 1, 2)]
    assert out["valid_to"].to_list() == [D(2020, 1, 2), D(2020, 1, 8), D(2020, 1, 6)]


def test_collapse_ranges_merges_touching_and_open():
    df = pl.DataFrame(
        {
            "sec_id": [1, 1, 1, 2],
            "id_value": ["X", "X", "X", "X"],
            "valid_from": [D(2020, 1, 1), D(2020, 3, 1), D(2021, 1, 1), D(2020, 1, 1)],
            "valid_to": [D(2020, 2, 29), D(2020, 12, 31), None, D(2020, 5, 1)],
        }
    )
    out = m.collapse_ranges(df.lazy(), ["sec_id", "id_value"]).sort("sec_id").collect()
    assert out.rows() == [(1, "X", D(2020, 1, 1), None), (2, "X", D(2020, 1, 1), D(2020, 5, 1))]


def test_cli_registers_build_master():
    from alphalab import cli

    assert cli.SUBCOMMANDS["build"]["master"][1] is cli._cmd_build_master
