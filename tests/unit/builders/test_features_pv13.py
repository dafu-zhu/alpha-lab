from datetime import date

import polars as pl

from alphalab.build.features_pv13 import FIELDS, assign, naics_links, recipe

D1, D2 = date(2021, 1, 4), date(2021, 1, 5)


def _codes(rows):
    return pl.DataFrame(rows, schema={"date": pl.Date, "sec_id": pl.Int64, "sub": pl.Int64, "naics6": pl.Int64},
                        orient="row")


def _groups(out):
    return {(r["date"], r["sec_id"]): r["group"] for r in out.iter_rows(named=True)}


def test_recipe_parses_every_field_and_nothing_else():
    assert recipe("pv13_h_min2_3000_sector") == {"base": "gics_naics", "min": 2, "universe": "TOP3000"}
    assert recipe("pv13_r2_min20_1000_sector") == {"base": "gics", "min": 20, "universe": "TOP1000"}
    assert recipe("pv13_h_min52_1k_sector")["universe"] == "TOP1000"
    assert recipe("pv13_h_min10_all_sector")["universe"] == "ALL"
    assert recipe("pv13_h_min2_focused_pureplay_3000_sector") is None
    assert all(recipe(f) for f in FIELDS)


def test_gics_rolls_up_until_the_group_is_big_enough():
    # sub 45102010 has 2 names, 45102020 one; both in industry 451020; sector 45 also holds 451030 (one name)
    codes = _codes([(D1, 1, 45102010, None), (D1, 2, 45102010, None), (D1, 3, 45102020, None),
                    (D1, 4, 45103010, None)])
    g = _groups(assign(codes, None, "gics", 2))
    assert g[(D1, 1)] == g[(D1, 2)] == 45102010
    assert g[(D1, 3)] == 451020 and g[(D1, 4)] == 4510  # 451030 alone -> industry group 4510 (all four)
    g3 = _groups(assign(codes, None, "gics", 3))
    assert g3[(D1, 1)] == 451020 and g3[(D1, 4)] == 4510


def test_gics_naics_cells_first_and_only_universe_members_count():
    codes = _codes([(D1, 1, 45102010, 541512), (D1, 2, 45102010, 541512), (D1, 3, 45102010, 511210),
                    (D1, 4, 45102010, None), (D2, 1, 45102010, 541512), (D2, 2, 45102010, 541512)])
    g = _groups(assign(codes, None, "gics_naics", 2))
    assert g[(D1, 1)] == g[(D1, 2)] == 45102010 * 1_000_000 + 541512
    assert g[(D1, 3)] == g[(D1, 4)] == 45102010  # singleton cell / no NAICS -> sub-industry (4 names)
    members = pl.DataFrame({"date": [D2, D2], "sec_id": [1, 3]})
    gm = _groups(assign(codes, members, "gics_naics", 2))
    assert set(gm) == {(D2, 1)}  # name 2 is outside the universe on D2: null, and not counted
    assert gm[(D2, 1)] == 45  # alone in every level -> sector


def test_naics_links_pad_and_keep_validity():
    id_map = pl.DataFrame({"sec_id": [7, 7, 8], "id_type": ["gvkey", "cik", "gvkey"], "id_value": ["1234", "99", "55"],
                           "valid_from": [date(2010, 1, 1)] * 3, "valid_to": [None, None, date(2015, 1, 1)]},
                          schema_overrides={"valid_to": pl.Date})
    company = pl.DataFrame({"gvkey": ["001234", "000055"], "naics": ["5112", None]})
    out = naics_links(id_map, company)
    assert out.select("sec_id", "naics6").rows() == [(7, 511200)]
    assert out["hi"][0] == date(9999, 12, 31)
