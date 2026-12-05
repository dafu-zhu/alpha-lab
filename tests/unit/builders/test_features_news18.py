from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import polars as pl
import pytest

from alphalab.build import features_news18 as n18
from alphalab.lake.client import KeyInfo

D, T = dt.date, dt.datetime
# Oct/Nov 2022: Thu 27, Fri 28, Mon 31, Tue 1; DST ends Sun Nov 6; Thanksgiving Thu Nov 24 is no session
SESSIONS = [D(2022, 10, 27), D(2022, 10, 28), D(2022, 10, 31), D(2022, 11, 1), D(2022, 11, 7), D(2022, 11, 8),
            D(2022, 11, 23), D(2022, 11, 25)]


def _ts(rows):
    return pl.DataFrame({"i": list(range(len(rows))), "timestamp_utc": rows},
                        schema={"i": pl.Int64, "timestamp_utc": pl.Datetime("us")})


def test_after_close_weekend_holiday_and_dst_roll_to_the_next_session():
    ev = _ts([
        T(2022, 10, 27, 20, 30),  # Thu 16:30 EDT, after the close -> Fri
        T(2022, 10, 28, 19, 59),  # Fri 15:59 EDT -> Fri
        T(2022, 10, 28, 20, 0),  # Fri 16:00:00 EDT, at the close -> Fri
        T(2022, 10, 28, 20, 1),  # Fri 16:01 EDT -> Mon
        T(2022, 10, 29, 15, 0),  # Saturday -> Mon
        T(2022, 11, 7, 20, 30),  # Mon 15:30 EST (after DST ends) -> same day
        T(2022, 11, 7, 21, 30),  # Mon 16:30 EST -> Tue
        T(2022, 11, 24, 15, 0),  # Thanksgiving -> Fri
        T(2022, 11, 25, 22, 0),  # after the last session -> dropped
    ])
    out = n18.assign_sessions(ev, SESSIONS).sort("i")
    assert out["session"].to_list() == [D(2022, 10, 28), D(2022, 10, 28), D(2022, 10, 28), D(2022, 10, 31),
                                        D(2022, 10, 31), D(2022, 11, 7), D(2022, 11, 8), D(2022, 11, 25)]


def test_cutoff_variants_utc_date_and_lazy_frames():
    ev = _ts([T(2022, 10, 28, 23, 0), T(2022, 10, 29, 1, 0), T(2022, 11, 1, 13, 0), T(2022, 11, 1, 14, 0)])
    utc = n18.assign_sessions(ev, SESSIONS, cutoff=None, tz="UTC").sort("i")
    assert utc["session"].to_list() == [D(2022, 10, 28), D(2022, 10, 31), D(2022, 11, 1), D(2022, 11, 1)]
    # 09:30 ET cutoff: 09:00 EDT -> same day, 10:00 EDT -> next session; LazyFrame in, LazyFrame out
    q = n18.assign_sessions(ev.lazy(), SESSIONS, cutoff=dt.time(9, 30))
    assert isinstance(q, pl.LazyFrame)
    assert q.collect().sort("i")["session"].to_list()[2:] == [D(2022, 11, 1), D(2022, 11, 7)]


def _id_map(rows):
    return pl.DataFrame(rows, schema=["sec_id", "id_type", "id_value", "valid_from", "valid_to"], orient="row")


def _entity_map(rows):
    return pl.DataFrame(rows, schema=["rp_entity_id", "data_type", "data_value", "range_start", "range_end"],
                        orient="row")


def test_entity_mapping_is_point_in_time_with_us_listing_fallback():
    em = _entity_map([
        ("E1", "CUSIP", "11111111X", D(2020, 1, 1), D(2021, 1, 1)),  # range_end exclusive
        ("E1", "CUSIP", "22222222Y", D(2021, 1, 1), None),
        ("E1", "LISTING", "XNAS:OTHR", D(2000, 1, 1), None),  # ignored: E1 has a CUSIP link
        ("E2", "LISTING", "XNYS:BRK.B", D(2000, 1, 1), None),  # no CUSIP: US listing -> ticker
        ("E2", "TICKER", "ZZZ", D(2000, 1, 1), None),  # bare tickers are never used
        ("E3", "LISTING", "XLON:ABC", D(2000, 1, 1), None),  # non-US listing: no link
        ("E4", "CUSIP", "33333333Z", D(2000, 1, 1), None),  # CUSIP known, id_map row expired
    ])
    idm = _id_map([
        (1, "cusip8", "11111111", D(2019, 1, 1), D(2020, 12, 31)),
        (2, "cusip8", "22222222", D(2021, 1, 1), None),
        (9, "ticker", "OTHR", D(2000, 1, 1), None),
        (3, "ticker", "BRK B", D(2000, 1, 1), None),
        (8, "ticker", "ZZZ", D(2000, 1, 1), None),
        (5, "ticker", "ABC", D(2000, 1, 1), None),
        (4, "cusip8", "33333333", D(2000, 1, 1), D(2019, 12, 31)),
    ])
    pairs = pl.DataFrame({"rp_entity_id": ["E1", "E1", "E1", "E2", "E3", "E4"],
                          "date": [D(2020, 6, 1), D(2020, 12, 31), D(2021, 1, 1), D(2020, 6, 1), D(2020, 6, 1),
                                   D(2020, 6, 1)]})
    out = n18.map_entities(pairs, em, idm).sort("rp_entity_id", "date")
    assert out.select("rp_entity_id", "date", "sec_id", "how").rows() == [
        ("E1", D(2020, 6, 1), 1, "cusip8"), ("E1", D(2020, 12, 31), 1, "cusip8"), ("E1", D(2021, 1, 1), 2, "cusip8"),
        ("E2", D(2020, 6, 1), 3, "ticker"),
    ]


def _events(rows):
    return pl.DataFrame(rows, schema=["sec_id", "session", "rp_story_id", "topic", "group", "css",
                                      "event_sentiment_score", "nip", "relevance"], orient="row")


S1 = D(2022, 10, 28)
EVENTS = _events([
    (1, S1, "a", "business", "earnings", 0.5, 0.8, 0.3, 100.0),
    (1, S1, "a", "business", "earnings", 0.5, 0.4, 0.3, 100.0),  # second event of story a
    (1, S1, "b", "business", "revenues", -0.2, -0.6, 0.1, 50.0),
    (1, S1, "c", "society", "legal", 0.0, -0.5, -0.4, 90.0),
    (1, S1, "d", None, None, 0.9, None, 0.2, 20.0),  # unclassified: only in the mean_* fields
    (2, S1, "e", "business", "earnings", -0.4, -0.2, -0.1, 100.0),
])


def test_group_filter_and_daily_means():
    fields = ["rp_css_earnings", "rp_ess_earnings", "rp_ess_business", "rp_nip_society", "rp_css_revenue",
              "mean_composite_sentiment_score", "mean_event_sentiment_score", "mean_entity_relevance_score"]
    out = n18.daily_fields(EVENTS, fields)
    val = {f: dict(zip(df["sec_id"].to_list(), df[f].to_list())) for f, df in out.items()}
    assert val["rp_css_earnings"] == {1: pytest.approx(0.5), 2: pytest.approx(-0.4)}
    assert val["rp_ess_earnings"][1] == pytest.approx(0.6)  # only the earnings events
    assert val["rp_ess_business"][1] == pytest.approx((0.8 + 0.4 - 0.6) / 3)  # topic: every business group
    assert val["rp_nip_society"] == {1: pytest.approx(-0.4)}
    assert val["rp_css_revenue"] == {1: pytest.approx(-0.2)}
    assert val["mean_composite_sentiment_score"][1] == pytest.approx((0.5 + 0.5 - 0.2 + 0.0 + 0.9) / 5)
    assert val["mean_event_sentiment_score"][1] == pytest.approx((0.8 + 0.4 - 0.6 - 0.5) / 4)  # nulls skipped
    assert val["mean_entity_relevance_score"][1] == pytest.approx(72.0)
    assert out["rp_css_earnings"].columns == ["date", "sec_id", "rp_css_earnings"]
    assert out["rp_css_earnings"]["date"].unique().to_list() == [S1]


def test_story_unit_and_drop_zero_knobs():
    by_story = n18.daily_fields(EVENTS, ["rp_ess_business"], unit="stories")["rp_ess_business"]
    assert by_story.filter(pl.col("sec_id") == 1)["rp_ess_business"][0] == pytest.approx((0.6 - 0.6) / 2)
    nz = n18.daily_fields(EVENTS, ["mean_composite_sentiment_score"], drop_zero=True)["mean_composite_sentiment_score"]
    assert nz.filter(pl.col("sec_id") == 1)["mean_composite_sentiment_score"][0] == pytest.approx(1.7 / 4)
    assert set(n18.daily_fields(EVENTS, ["rp_css_technical"])) == set()  # no events in the group: no field


def test_to_wide_all_sessions_and_forward_fill_with_warmup():
    long = pl.DataFrame({"date": [D(2021, 12, 30), D(2022, 1, 4), D(2022, 1, 4)], "sec_id": [7, 3, 7],
                         "f": [1.0, 2.0, 3.0]})
    sessions = [D(2022, 1, 3), D(2022, 1, 4), D(2022, 1, 5), D(2022, 1, 6)]
    plain = n18.to_wide(long, "f", sessions)
    assert plain.columns == ["date", "3", "7"] and plain["date"].to_list() == sessions
    assert plain["7"].to_list() == [None, 3.0, None, None]
    filled = n18.to_wide(long, "f", sessions, ffill=2, warmup=[D(2021, 12, 30), D(2021, 12, 31)])
    assert filled["7"].to_list() == [1.0, 3.0, 3.0, 3.0]  # the 12-30 value lasts 2 sessions (12-31, 01-03)
    assert filled["3"].to_list() == [None, 2.0, 2.0, 2.0]
    filled1 = n18.to_wide(long, "f", sessions, ffill=1, warmup=[D(2021, 12, 31)])
    assert filled1["7"].to_list() == [None, 3.0, 3.0, None]


class FakeClient:
    def __init__(self, root: Path):
        self.root, self.uploaded = root, []

    def local_path(self, key: str) -> Path:
        return self.root / key

    def list_keys(self, prefix: str) -> list[KeyInfo]:
        base = self.root / prefix
        files = sorted(base.rglob("*")) if base.is_dir() else ([base] if base.is_file() else [])
        return [KeyInfo(p.relative_to(self.root).as_posix(), p.stat().st_size, "x") for p in files if p.is_file()]

    def mirror(self, prefix: str, suffixes=(".parquet", ".json")) -> Path:
        return self.local_path(prefix)

    def put_file(self, local: Path, key: str) -> None:
        assert key.startswith("alphalab/features/") and Path(local).exists()
        self.uploaded.append(key)


def _lake(root: Path) -> FakeClient:
    def put(key: str, df: pl.DataFrame) -> None:
        p = root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(p)

    cal = [D(2021, 12, 30), D(2021, 12, 31), D(2022, 1, 3), D(2022, 1, 4), D(2022, 1, 5)]
    put(n18.CALENDAR_KEY, pl.DataFrame({"date": cal}))
    put(n18.ID_MAP_KEY, _id_map([(10, "cusip8", "11111111", D(2000, 1, 1), None),
                                 (20, "cusip8", "22222222", D(2000, 1, 1), None)]))
    put(n18.ENTITY_MAP_PREFIX + "part-0000.parquet", _entity_map([
        ("US1", "CUSIP", "111111110", D(2000, 1, 1), None), ("NU1", "CUSIP", "222222229", D(2000, 1, 1), None)]))

    def ev(rows):
        return pl.DataFrame(rows, schema={"timestamp_utc": pl.Datetime("us"), "rp_entity_id": pl.String,
                                          "rp_story_id": pl.String, "relevance": pl.Float64, "topic": pl.String,
                                          "group": pl.String, "css": pl.Float64, "event_sentiment_score": pl.Float64,
                                          "nip": pl.Float64, "peq": pl.Float64, "bee": pl.Float64,
                                          "bmq": pl.Float64, "bam": pl.Float64, "bca": pl.Float64}, orient="row")

    def row(ts, ent, rel, ess):
        return (ts, ent, f"s{ts:%d%H}", rel, "business", "earnings", ess, ess, ess, 0.0, 0.0, 0.0, 0.0, 0.0)

    put(n18.RP_PREFIX + "rpa_djpr_equities_2021/part-0000.parquet",
        ev([row(T(2021, 12, 31, 22, 0), "US1", 100.0, 0.4)]))  # Fri after close -> Mon 2022-01-03
    put(n18.RP_PREFIX + "rpa_djpr_equities_2022/part-0000.parquet",
        ev([row(T(2022, 1, 3, 15, 0), "US1", 50.0, -0.8), row(T(2022, 1, 4, 15, 0), "US1", 95.0, 0.2)]))
    put(n18.RP_PREFIX + "rpa_djpr_equities_2022_nonus/part-0000.parquet",
        ev([row(T(2022, 1, 4, 16, 0), "NU1", 100.0, 0.6)]))
    return FakeClient(root)


def _built(client: FakeClient, field: str) -> pl.DataFrame:
    return pl.read_parquet(client.local_path(f"alphalab/features/{field}/year=2022.parquet"))


def test_build_unites_editions_rolls_the_year_boundary_and_applies_relevance(tmp_path):
    client = _lake(tmp_path)
    names = n18.build_features_news18(client, range(2022, 2023), {"rp_ess_earnings", "rp_css_technical"})
    assert names == ["rp_ess_earnings"]  # technical has no events: no file
    w = _built(client, "rp_ess_earnings")
    assert w.columns == ["date", "10", "20"] and w["date"].to_list() == [D(2022, 1, 3), D(2022, 1, 4), D(2022, 1, 5)]
    assert w["10"].to_list() == [pytest.approx(-0.2), pytest.approx(0.2), None]  # 2021-12-31 event joins 01-03
    assert w["20"].to_list() == [None, pytest.approx(0.6), None]  # from the _nonus edition
    assert sorted(client.uploaded) == ["alphalab/features/rp_ess_earnings/year=2022.meta.json",
                                       "alphalab/features/rp_ess_earnings/year=2022.parquet"]
    meta = json.loads(client.local_path("alphalab/features/rp_ess_earnings/year=2022.meta.json").read_text())
    assert meta["rule"]["min_relevance"] is None and meta["rule"]["filter"] == {"column": "group", "value": "earnings"}

    n18.build_features_news18(client, range(2022, 2023), {"rp_ess_earnings"}, min_relevance=90, ffill=1)
    w = _built(client, "rp_ess_earnings")
    assert w["10"].to_list() == [pytest.approx(0.4), pytest.approx(0.2), pytest.approx(0.2)]  # relevance 50 gone


def test_unknown_and_unbuilt_fields_raise(tmp_path):
    with pytest.raises(ValueError, match="novelty"):
        n18.build_features_news18(_lake(tmp_path), range(2022, 2023), {"mean_event_novelty_score"})
    with pytest.raises(ValueError, match="not a news18 field"):
        n18.build_features_news18(_lake(tmp_path), range(2022, 2023), {"rp_css_nope"})


def test_field_list():
    assert len(n18.GROUP_FIELDS) == 61 and len(n18.MEAN_FIELDS) == 9
    assert "rp_ess_inverstor" not in n18.FIELDS and "rp_nip_inverstor" in n18.FIELDS
    assert n18.GROUP_FIELDS["rp_css_mna"] == ("css", "group", "acquisitions-mergers")
    assert n18.GROUP_FIELDS["rp_nip_business"] == ("nip", "topic", "business")
