import datetime as dt

import polars as pl
import pytest

from alphalab.build import equity_daily as ed

D = dt.date


def dsf(**over):
    base = dict(
        permno=10, dlycaldt=D(2015, 3, 2), dlyopen=9.0, dlyhigh=11.0, dlylow=8.5, dlyclose=10.0, dlyprc=10.0, dlyprcflg="TR",
        dlyvol=1000, dlyret=0.01, shrout=5000, dlycap=50000.0, dlycumfacpr=1.0, dlycumfacshr=1.0,
        dlyorddivamt=0.0, dlyfacprc=1.0, primaryexch="Q", securitytype="EQTY", securitysubtype="COM",
    )
    base.update(over)
    return pl.DataFrame([base]) if not isinstance(base["permno"], list) else pl.DataFrame(base)


def rows(*rs):
    return pl.concat([dsf(**r) for r in rs], how="vertical_relaxed")


def idm(*entries):
    """(sec_id, id_type, id_value, valid_from, valid_to)"""
    return pl.DataFrame(
        {
            "sec_id": [e[0] for e in entries],
            "id_type": [e[1] for e in entries],
            "id_value": [e[2] for e in entries],
            "valid_from": [e[3] for e in entries],
            "valid_to": [e[4] for e in entries],
        },
        schema={"sec_id": pl.Int64, "id_type": pl.String, "id_value": pl.String, "valid_from": pl.Date, "valid_to": pl.Date},
    )


def taq(*rs):
    """(date, sym_root, sym_suffix, vwap_rth, vwap_all)"""
    return pl.DataFrame(
        {
            "date": [r[0] for r in rs],
            "sym_root": [r[1] for r in rs],
            "sym_suffix": [r[2] for r in rs],
            "vwap_rth": [r[3] for r in rs],
            "vwap_all": [r[4] for r in rs],
        },
        schema={"date": pl.Date, "sym_root": pl.String, "sym_suffix": pl.String, "vwap_rth": pl.Float64, "vwap_all": pl.Float64},
    )


PERMNO = idm((7, "permno", "10", D(2009, 1, 1), None))


def build(d, ids=PERMNO, t=None, listings=None):
    out, stats = ed.build_year(d.lazy(), ids, None if t is None else t.lazy(), listings)
    return out, stats


def test_units_cap_sharesout():
    out, _ = build(dsf(shrout=5000, dlycap=50000.0))
    r = out.row(0, named=True)
    assert r["sharesout"] == 5.0 and r["cap"] == 50.0
    assert r["sec_id"] == 7 and r["date"] == D(2015, 3, 2)
    assert r["volume"] == 1000 and r["returns"] == 0.01
    assert r["source"] == "crsp_ciz" and r["vwap_rth"] is None
    # 2015-03-02 18:00 EST = 23:00 UTC
    assert r["available_at"] == dt.datetime(2015, 3, 2, 23, tzinfo=dt.timezone.utc)
    assert out.schema["available_at"] == pl.Datetime("us", "UTC")


def test_split_is_factor_when_event():
    out, _ = build(rows({"dlyfacprc": 1.0}, {"dlycaldt": D(2015, 3, 3), "dlyfacprc": 7.0}))
    assert out.sort("date")["split"].to_list() == [1.0, 7.0]


def test_vwap_join_uses_symbol_valid_on_date():
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), None),
        (7, "taq_symbol", "OLD", D(2009, 1, 1), D(2015, 3, 2)),
        (7, "taq_symbol", "NEW", D(2015, 3, 3), None),
        (8, "taq_symbol", "OLD", D(2015, 3, 3), None),  # symbol recycled by another security later
    )
    d = rows({}, {"dlycaldt": D(2015, 3, 3)})
    t = taq(
        (D(2015, 3, 2), "OLD", None, 10.1, 10.2),
        (D(2015, 3, 3), "NEW", "", 10.9, 11.2),
        (D(2015, 3, 3), "OLD", None, 99.0, 99.0),  # belongs to sec 8, not in the panel
    )
    out, _ = build(d, ids, t)
    out = out.sort("date")
    assert out["vwap_rth"].to_list() == [10.1, 10.9]
    assert out["vwap_all"].to_list() == [10.2, 11.2]
    assert out["source"].to_list() == ["crsp_ciz+taq"] * 2


def test_vwap_null_when_symbol_ambiguous_on_date():
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), None),
        (7, "taq_symbol", "AB", D(2009, 1, 1), None),
        (9, "taq_symbol", "AB", D(2009, 1, 1), None),
    )
    out, _ = build(dsf(), ids, taq((D(2015, 3, 2), "AB", None, 5.0, 5.0)))
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


def test_vwap_null_when_sec_gets_two_taq_rows():
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), None),
        (7, "taq_symbol", "AB", D(2009, 1, 1), None),
        (7, "taq_symbol", "AB C", D(2009, 1, 1), None),
    )
    t = taq((D(2015, 3, 2), "AB", None, 5.0, 5.0), (D(2015, 3, 2), "AB", "C", 6.0, 6.0))
    out, _ = build(dsf(), ids, t)
    assert out.height == 1 and out["vwap_rth"][0] is None and out["source"][0] == "crsp_ciz"


VWAP_IDS = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "taq_symbol", "AB", D(2009, 1, 1), None))
VWAP_TAQ = taq((D(2015, 3, 2), "AB", None, 10.0, 10.1))  # inside the dsf() day range 8.5..11.0


@pytest.mark.parametrize("flag", ["DA", "DP", "DM"])
def test_vwap_null_on_delisting_pseudo_row(flag):
    # a TAQ row under a recycled/stale symbol must not price a delisting pseudo-row
    # volume set so that only the flag can drive the nulling
    out, _ = build(dsf(dlyclose=None, dlyprc=0.0, dlyprcflg=flag, dlyvol=1000, dlyret=-0.3), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"
    assert r["returns"] == -0.3


def test_vwap_null_when_crsp_volume_null():
    # IGT 2015-04-07 case: CRSP has no volume for the security, TAQ quotes the symbol for another issuer
    out, _ = build(dsf(dlyvol=None), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


def test_vwap_null_when_crsp_close_null():
    # CIZ 'MP' (missing price) rows: volume 0, no close; a TAQ print under the symbol is not this security's
    out, _ = build(dsf(dlyclose=None, dlyprc=None, dlyprcflg="MP", dlyvol=0), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


def test_vwap_null_when_outside_crsp_day_range():
    # day range 8.5..11.0; a vwap of 30 means the TAQ symbol is another security (or bad prints): drop both
    t = taq((D(2015, 3, 2), "AB", None, 30.0, 29.0))
    out, _ = build(dsf(), VWAP_IDS, t)
    r = out.row(0, named=True)
    assert r["vwap_rth"] is None and r["vwap_all"] is None and r["source"] == "crsp_ciz"


@pytest.mark.parametrize("v", [11.05, 8.46])  # within 0.5% of high 11.0 / low 8.5
def test_vwap_kept_within_range_tolerance(v):
    out, _ = build(dsf(), VWAP_IDS, taq((D(2015, 3, 2), "AB", None, v, 9.0)))
    assert out["vwap_rth"][0] == v and out["vwap_all"][0] == 9.0


def test_vwap_kept_on_trading_row():
    out, _ = build(dsf(), VWAP_IDS, VWAP_TAQ)
    r = out.row(0, named=True)
    assert (r["vwap_rth"], r["vwap_all"], r["source"]) == (10.0, 10.1, "crsp_ciz+taq")


def test_dm_pseudo_row_never_beats_real_row_in_dedup():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    d = rows({"permno": 10, "dlyclose": None, "dlyprc": None, "dlyprcflg": "DM", "dlyret": -0.9}, {"permno": 11})
    out, _ = build(d, ids)
    assert out.height == 1 and out["close"][0] == 10.0 and out["returns"][0] == 0.01


def test_null_volume_row_never_beats_traded_row_in_dedup():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    d = rows({"permno": 10, "dlyvol": None, "dlyclose": 3.0}, {"permno": 11})
    out, _ = build(d, ids)
    assert out.height == 1 and out["close"][0] == 10.0 and out["volume"][0] == 1000


def test_no_duplicate_keys():
    # two permnos of one security (predecessor) both report on the same date
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    out, stats = build(rows({}, {"permno": 11}), ids)
    assert out.select(["sec_id", "date"]).is_duplicated().sum() == 0
    assert out.height == 1 and stats["duplicate_keys_dropped"] == 1


def test_delisting_return_kept():
    d = rows({}, {"dlycaldt": D(2015, 3, 3), "dlyret": -0.35, "dlyclose": None, "dlyprc": -2.0})
    ids = idm((7, "permno", "10", D(2009, 1, 1), D(2015, 3, 3)))
    out, _ = build(d, ids)
    assert out.sort("date")["returns"].to_list() == [0.01, -0.35]


def test_close_fallback_only_for_positive_bid_ask_midpoint():
    out, _ = build(dsf(dlyclose=None, dlyprc=12.5, dlyprcflg="BA"))
    assert out["close"][0] == 12.5
    out2, _ = build(dsf(dlyclose=10.0, dlyprc=12.5, dlyprcflg="BA"))
    assert out2["close"][0] == 10.0
    out3, _ = build(dsf(dlyclose=None, dlyprc=None, dlyprcflg="BA"))
    assert out3["close"][0] is None


def test_delisting_pseudo_row_close_null_returns_kept():
    out, _ = build(dsf(dlyclose=None, dlyprc=0.0, dlyprcflg="DA", dlyret=-0.4))
    assert out["close"][0] is None and out["returns"][0] == -0.4


def test_pseudo_row_never_beats_real_row_in_dedup():
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "permno", "11", D(2009, 1, 1), None))
    d = rows({"dlyclose": None, "dlyprc": 0.0, "dlyprcflg": "DA", "dlyret": -0.9}, {"permno": 11})
    out, stats = build(d, ids)
    assert out.height == 1 and out["close"][0] == 10.0 and out["returns"][0] == 0.01
    assert stats["duplicate_keys_dropped"] == 1


def test_predecessor_handoff_merges_delisting_return():
    # predecessor permno 10 range ends 03-02; its delisting row lands on 03-03, the successor's
    # first date, where the successor (permno 11) has no return
    ids = idm(
        (7, "permno", "10", D(2009, 1, 1), D(2015, 3, 2)),
        (7, "permno", "11", D(2015, 3, 3), None),
    )
    d = rows(
        {},
        {"dlycaldt": D(2015, 3, 3), "dlyclose": None, "dlyprc": 0.0, "dlyprcflg": "DA", "dlyret": -0.35},
        {"permno": 11, "dlycaldt": D(2015, 3, 3), "dlyret": None, "dlyclose": 8.0},
    )
    out, stats = build(d, ids)
    out = out.sort("date")
    assert out["returns"].to_list() == [0.01, -0.35]
    assert out["close"].to_list() == [10.0, 8.0]
    assert stats["handoff_merged"] == 1 and stats["dropped_unmapped"] == 0


def test_successor_return_wins_over_predecessor():
    ids = idm((7, "permno", "10", D(2009, 1, 1), D(2015, 3, 2)), (7, "permno", "11", D(2015, 3, 3), None))
    d = rows(
        {},
        {"dlycaldt": D(2015, 3, 3), "dlyprcflg": "DA", "dlyret": -0.35},
        {"permno": 11, "dlycaldt": D(2015, 3, 3), "dlyret": 0.02},
    )
    out, _ = build(d, ids)
    assert out.sort("date")["returns"].to_list() == [0.01, 0.02]


def test_unmapped_not_adjacent_to_range_end_is_dropped():
    # range ended 03-02 but a session (03-03) lies between it and the unmapped row on 03-04
    ids = idm((7, "permno", "10", D(2009, 1, 1), D(2015, 3, 2)), (7, "permno", "11", D(2015, 3, 3), None))
    d = rows({}, {"permno": 11, "dlycaldt": D(2015, 3, 3)}, {"dlycaldt": D(2015, 3, 4), "dlyret": -0.5},
             {"permno": 11, "dlycaldt": D(2015, 3, 4), "dlyret": 0.02})
    out, stats = build(d, ids)
    assert stats["handoff_merged"] == 0 and stats["dropped_unmapped"] == 1
    assert out.sort("date")["returns"].to_list() == [0.01, 0.01, 0.02]


def _vwap_setup():
    d = dsf()
    t = taq((D(2015, 3, 2), "AB", None, 9.5, 9.6))  # inside the dsf() day range 8.5..11.0
    return d, t


def test_listings_fallback_fills_symbol_without_link_row():
    d, t = _vwap_setup()
    lst = pl.DataFrame({"sec_id": [7], "ticker": ["AB"], "valid_from": [D(2009, 1, 1)], "valid_to": [None]},
                       schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date})
    out, _ = build(d, PERMNO, t, lst)
    assert out["vwap_rth"][0] == 9.5 and out["source"][0] == "crsp_ciz+taq"
    out2, _ = build(d, PERMNO, t, None)
    assert out2["vwap_rth"][0] is None


def test_link_row_beats_conflicting_listings_row():
    d, t = _vwap_setup()
    ids = idm((7, "permno", "10", D(2009, 1, 1), None), (7, "taq_symbol", "AB", D(2009, 1, 1), None))
    lst = pl.DataFrame({"sec_id": [9], "ticker": ["AB"], "valid_from": [D(2009, 1, 1)], "valid_to": [None]},
                       schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date})
    out, _ = build(d, ids, t, lst)
    assert out["vwap_all"][0] == 9.6


def test_ambiguity_within_chosen_priority_gives_null():
    d, t = _vwap_setup()
    lst = pl.DataFrame({"sec_id": [7, 9], "ticker": ["AB", "AB"], "valid_from": [D(2009, 1, 1)] * 2, "valid_to": [None, None]},
                       schema={"sec_id": pl.Int64, "ticker": pl.String, "valid_from": pl.Date, "valid_to": pl.Date})
    out, _ = build(d, PERMNO, t, lst)
    assert out["vwap_rth"][0] is None


def test_unmapped_permno_dropped_and_counted():
    ids = idm((7, "permno", "10", D(2015, 3, 3), None))  # valid only from the 3rd
    out, stats = build(rows({}, {"dlycaldt": D(2015, 3, 3)}, {"permno": 99}), ids)
    assert out["date"].to_list() == [D(2015, 3, 3)]
    assert stats["dropped_unmapped"] == 2
