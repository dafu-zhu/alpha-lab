import tempfile
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from alphalab.build.universe import UniverseRule
from alphalab.lake import client as lake_client
from alphalab.lake.client import _PENDING_ETAG, mirror_etag
from alphalab.sim.store import FeatureStore, InputChanged, UnreadableInput
from tests.unit.sim.conftest import FakeLake
from tests.unit.sim.conftest import put_field as _put
from tests.unit.sim.conftest import put_universe as _universe
from tests.unit.sim.conftest import write_calendar

D = [date(2020, 12, 30), date(2020, 12, 31), date(2021, 1, 4), date(2021, 1, 5)]


@pytest.fixture
def root(tmp_path):
    write_calendar(tmp_path, D)
    _put(tmp_path, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(D) for s in (1, 2) if not (s == 2 and d == D[0])])
    _universe(tmp_path, "top3000", [(d, 1) for d in D] + [(d, 2) for d in D[1:]] + [(D[3], 3)])
    _universe(tmp_path, "top1000", [(d, 1) for d in D])
    return tmp_path


@pytest.mark.parametrize("target", ("calendar", "members", "rule", "coverage", "kind", "feature", "fingerprints"))
@settings(max_examples=12, deadline=None)
@given(year=st.integers(min_value=1990, max_value=2050), present=st.booleans(),
       marker=st.sampled_from((b"", _PENDING_ETAG)))
def test_standalone_store_rejects_pending_inputs_before_reading_them(target, year, present, marker):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        day = date(year, 1, 2)
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _universe(root, "topsp500", [(day, 1)], rule=None)
        coverage = root / f"universe/topsp500/year={year}.meta.json"
        coverage.write_text('{"coverage_end": "' + day.isoformat() + '"}')
        _put(root, "example", [(day, 1, 1.0)])
        field = root / f"features/example/year={year}.meta.json"
        field.write_text('{"kind": "VECTOR"}')
        members = root / f"universe/top3000/year={year}.parquet"
        path = {
            "calendar": root / "master/calendar.parquet",
            "members": members,
            "rule": members.with_suffix(".meta.json"),
            "coverage": coverage,
            "kind": field,
            "feature": field.with_name(f"year={year}.parquet"),
            "fingerprints": members,
        }[target]
        if not present:
            path.unlink()
        sidecar = path.with_name(path.name + ".etag")
        sidecar.write_bytes(marker)
        store = FeatureStore(root)
        calls = {
            "calendar": lambda: store.sessions(day, day),
            "members": lambda: store.columns(day, day),
            "rule": lambda: store.universe("TOP3000", day, day, rule=UniverseRule()),
            "coverage": lambda: store.universe("TOPSP500", day, day),
            "kind": lambda: store.kind("example"),
            "feature": lambda: store.load("example", day, day),
            "fingerprints": lambda: store.universe_files("TOP3000"),
        }
        with pytest.raises(InputChanged, match="incomplete mirror publication") as err:
            calls[target]()
        assert path.name in str(err.value)
        if target == "fingerprints":
            assert store.universe_files("TOP3000", fingerprint_years={year + 1}) == {}


@settings(max_examples=12, deadline=None)
@given(offset=st.integers(min_value=0, max_value=25), suffix=st.sampled_from(("parquet", "meta.json")),
       present=st.booleans())
def test_universe_preflight_includes_failed_keys_without_local_files(offset, suffix, present):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        lake_root = Path(tmp)
        root = lake_root / "alphalab"
        older = date(1990 + offset, 1, 2)
        newer = date(older.year + 1, 1, 2)
        write_calendar(root, [older, newer])
        _universe(root, "top3000", [(older, 1), (newer, 2)])
        rel = f"universe/top3000/year={newer.year}.{suffix}"
        dest = root / rel
        lake = FakeLake(lake_root, {f"alphalab/{rel}": (dest.read_bytes(), "newer")})
        if not present:
            dest.unlink()
        real_replace = lake_client._replace_file

        def deny(path, target, **kwargs):
            if target == dest:
                raise PermissionError("open in another process")
            return real_replace(path, target, **kwargs)

        patch.setattr(lake_client, "_replace_file", deny)
        store = FeatureStore(root, lake)
        store.sync()
        assert set(store.universe_files("TOP3000", fingerprint_years={older.year})) == {older.year}
        store.sync(())
        with pytest.raises(UnreadableInput, match="open in another process"):
            store.universe_files("TOP3000")
        with pytest.raises(UnreadableInput, match="open in another process"):
            store.universe_files("TOP3000", rule=UniverseRule(), fingerprint_years={older.year})
        (root / f"universe/top3000/year={older.year}.meta.json").write_text("invalid JSON")
        with pytest.raises(UnreadableInput, match="open in another process"):
            store.universe("TOP3000", older, newer, rule=UniverseRule())
        patch.undo()
        store.sync()
        assert set(store.universe_files("TOP3000")) == {older.year, newer.year}


@settings(max_examples=12, deadline=None)
@given(year=st.integers(min_value=1980, max_value=2050), remove=st.booleans(),
       years=st.sampled_from(("default", "explicit", "fingerprint")))
def test_pinned_membership_change_takes_precedence_over_unreadable_metadata(year, remove, years):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        day = date(year, 1, 2)
        _universe(root, "top3000", [(day, 1)])
        data = root / f"universe/top3000/year={year}.parquet"
        sidecar = data.with_suffix(".meta.json.etag")
        store = FeatureStore(root)
        store.universe_files("TOP3000")
        if remove:
            data.unlink()
        else:
            _universe(root, "top3000", [(day, 2)])
        sidecar.write_text("etag")
        stat = Path.stat

        def deny(path, *args, **kwargs):
            if path == sidecar:
                raise PermissionError("unreadable metadata sidecar")
            return stat(path, *args, **kwargs)

        patch.setattr(Path, "stat", deny)
        kwargs = {"default": {}, "explicit": {"years": [year]}, "fingerprint": {"fingerprint_years": {year}}}[years]
        with pytest.raises(InputChanged, match=data.name):
            store.universe_files("TOP3000", rule=UniverseRule(), **kwargs)


def test_load_spans_years(root):
    df = FeatureStore(root).load("close", D[0], D[3])
    assert df.columns == ["date", "1", "2", "3"]
    assert df["date"].to_list() == D
    assert df["1"].to_list() == [10.0, 11.0, 12.0, 13.0]
    assert df["2"].to_list() == [None, 21.0, 22.0, 23.0]  # absent row -> null


def test_frames_align_columns(root):
    _put(root, "open", [(D[1], 1, 5.0)])
    s = FeatureStore(root)
    a, b = s.load("close", D[1], D[3]), s.load("open", D[1], D[3])
    assert a.columns == b.columns == ["date", "1", "2", "3"] == s.universe("TOP3000", D[1], D[3]).columns
    assert a["date"].to_list() == b["date"].to_list()
    assert b.schema["3"] == pl.Float64 and b["3"].null_count() == 3
    assert s.columns(D[1], D[2]) == ["1", "2"]


def test_universe_mask(root):
    m = FeatureStore(root).universe("TOP1000", D[0], D[3])
    assert m.columns == ["date", "1", "2", "3"]
    assert m.schema["1"] == pl.Boolean
    assert m["1"].to_list() == [True] * 4 and m["2"].to_list() == [False] * 4


def test_unknown_field_raises_keyerror(root):
    s = FeatureStore(root)
    with pytest.raises(KeyError):
        s.load("nope", D[0], D[3])
    assert s.fields() == {"close"}


def test_split_continuity_synthetic(root):
    # 2-for-1 split between D[1] and D[2]: raw close 100 -> 50, adjfactor 2 -> 1, cumfacshr 2 -> 1
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([100.0, 100.0, 50.0, 50.0]))
    _put(root, "adjfactor", rows([2.0, 2.0, 1.0, 1.0]))
    _put(root, "_cumfacshr", rows([2.0, 2.0, 1.0, 1.0]))
    _put(root, "volume", rows([1000.0, 1000.0, 2000.0, 2000.0]))
    _put(root, "returns", rows([0.0, 0.0, 0.0, 0.0]))
    s = FeatureStore(root)
    raw = s.load("close", D[0], D[3])
    assert raw["1"].to_list() == [100.0, 100.0, 50.0, 50.0]
    adj = s.load("close", D[0], D[3], adjust="backadjusted")
    assert adj["1"].to_list() == [50.0] * 4  # raw_t / adjfactor_t * adjfactor_end
    vol = s.load("volume", D[0], D[3], adjust="backadjusted")
    assert vol["1"].to_list() == [2000.0] * 4  # volume * cumfacshr_t / cumfacshr_end
    assert s.load("returns", D[0], D[3], adjust="backadjusted")["1"].to_list() == [0.0] * 4
    assert s.load("adjfactor", D[0], D[3], adjust="backadjusted")["1"].to_list() == [2.0, 2.0, 1.0, 1.0]


def test_sharesout_and_dividend_follow_split_adjustment(root):
    # 4:1 split between D[1] and D[2]: close 40 -> 10, sharesout 5 -> 20, volume 100 -> 400, factors 4 -> 1
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([40.0, 40.0, 10.0, 10.0]))
    _put(root, "sharesout", rows([5.0, 5.0, 20.0, 20.0]))
    _put(root, "cap", rows([200.0] * 4))
    _put(root, "volume", rows([100.0, 100.0, 400.0, 400.0]))
    _put(root, "dividend", rows([0.4, 0.0, 0.1, 0.0]))
    _put(root, "adjfactor", rows([4.0, 4.0, 1.0, 1.0]))
    _put(root, "_cumfacshr", rows([4.0, 4.0, 1.0, 1.0]))
    s = FeatureStore(root)
    for mode in ("raw", "backadjusted"):
        get = lambda f: s.load(f, D[0], D[3], adjust=mode)["1"].to_numpy()  # noqa: E731
        assert (get("close") * get("sharesout")).tolist() == pytest.approx(get("cap").tolist()), mode
        assert (get("volume") / get("sharesout")).tolist() == pytest.approx([20.0] * 4), mode
        assert get("cap").tolist() == [200.0] * 4, mode  # cap is never adjusted
    adj = lambda f: s.load(f, D[0], D[3], adjust="backadjusted")["1"].to_list()  # noqa: E731
    assert adj("sharesout") == [20.0] * 4  # sharesout * cumfacshr_t / cumfacshr_anchor
    assert adj("dividend") == pytest.approx([0.1, 0.0, 0.1, 0.0])  # dividend / adjfactor_t * adjfactor_anchor
    assert s.load("dividend", D[0], D[3])["1"].to_list() == [0.4, 0.0, 0.1, 0.0]  # raw unchanged


def _split_on_last_day(root):
    # sec 1: 2-for-1 split on D[3] (the calendar's last session), in the next calendar year than D[0..1]
    rows = lambda vals: [(d, 1, v) for d, v in zip(D, vals)]  # noqa: E731
    _put(root, "close", rows([100.0, 100.0, 100.0, 50.0]))
    _put(root, "volume", rows([10.0, 10.0, 10.0, 20.0]))
    _put(root, "adjfactor", rows([2.0, 2.0, 2.0, 1.0]))
    _put(root, "_cumfacshr", rows([2.0, 2.0, 2.0, 1.0]))


def test_backadjusted_value_independent_of_window_end(root):
    _split_on_last_day(root)
    s = FeatureStore(root)
    for field, want in (("close", 50.0), ("volume", 20.0)):
        by_end = [s.load(field, D[0], end, adjust="backadjusted")["1"][0] for end in D]
        assert by_end == [want] * 4, field  # anchored at the store's last calendar session, whatever the window end


def test_anchor_reads_factors_after_window(root):
    _split_on_last_day(root)
    out = FeatureStore(root).load("close", D[0], D[1], adjust="backadjusted")  # window in 2020, split in 2021
    assert out["1"].to_list() == [50.0, 50.0]


def test_leading_null_factor_backfilled_from_after_window(root):
    # no factor until D[2]: the leading nulls take the first later factor even when the window ends before it
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[2], 1, 4.0), (D[3], 1, 2.0)])
    s = FeatureStore(root)
    short = s.load("close", D[0], D[1], adjust="backadjusted")["1"].to_list()
    assert short == [50.0, 50.0] == s.load("close", D[0], D[3], adjust="backadjusted")["1"].to_list()[:2]


def test_end_factor_uses_last_non_null_in_window(root):
    # sec 1 delisted after D[1]: its own last factor (2.0) is the anchor factor
    _put(root, "close", [(D[0], 1, 100.0), (D[1], 1, 100.0), (D[2], 2, 5.0), (D[3], 2, 5.0)])
    _put(root, "adjfactor", [(D[0], 1, 4.0), (D[1], 1, 2.0), (D[2], 2, 1.0), (D[3], 2, 1.0)])
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [50.0, 100.0, None, None]


def test_bad_adjust_raises(root):
    with pytest.raises(ValueError):
        FeatureStore(root).load("close", D[0], D[3], adjust="x")


def test_null_factor_is_filled_not_dropped(root):
    # factor null mid-window and leading: ffill, then bfill leading; price must survive
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[1], 1, 2.0), (D[3], 1, 2.0)])
    _put(root, "volume", [(d, 1, 10.0) for d in D])
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [100.0] * 4  # factor constant 2.0 after fill -> ratio 1


def test_null_factor_mid_window_changes_ratio(root):
    _put(root, "close", [(d, 1, 100.0) for d in D])
    rows = [(D[0], 1, 4.0), (D[3], 1, 2.0)]  # D[1], D[2] null -> carry 4.0
    _put(root, "adjfactor", rows)
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [50.0, 50.0, 50.0, 100.0]


def test_no_factor_in_window_is_unadjusted(root):
    _put(root, "close", [(d, 1, 100.0) for d in D])
    _put(root, "adjfactor", [(D[0], 2, 3.0)])  # only sec 2 has a factor
    out = FeatureStore(root).load("close", D[0], D[3], adjust="backadjusted")
    assert out["1"].to_list() == [100.0] * 4


def test_unknown_universe_raises_keyerror(root):
    with pytest.raises(KeyError, match="TOP3000"):
        FeatureStore(root).universe("TOP999", D[0], D[3])


def _members(rows) -> pl.DataFrame:
    return pl.DataFrame({"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows]},
                        schema={"date": pl.Date, "sec_id": pl.Int64})


def test_with_universes_serves_memory_membership_and_columns(root):
    s = FeatureStore(root)
    view = s.with_universes({"top3000": _members([(d, 1) for d in D] + [(D[2], 4)])})
    assert view.columns(D[0], D[3]) == ["1", "4"]  # window columns from the in-memory TOP3000
    m = view.universe("TOP3000", D[0], D[3])
    assert m.columns == ["date", "1", "4"]
    assert m["1"].to_list() == [True] * 4 and m["4"].to_list() == [False, False, True, False]
    close = view.load("close", D[0], D[3])
    assert close.columns == ["date", "1", "4"] and close["1"].to_list() == [10.0, 11.0, 12.0, 13.0]
    assert close["4"].null_count() == 4
    # names not given come from files; the base store is unchanged
    assert view.universe("TOP1000", D[0], D[3])["1"].to_list() == [True] * 4
    assert s.columns(D[0], D[3]) == ["1", "2", "3"]
    assert s.universe("TOP3000", D[0], D[3]).columns == ["date", "1", "2", "3"]


def test_with_universes_shares_feature_year_cache(root):
    s = FeatureStore(root)
    s.load("close", D[0], D[3])
    for p in (root / "features" / "close").glob("*.parquet"):
        p.unlink()  # from now on only the shared year cache can serve close
    view = s.with_universes({"TOP3000": _members([(d, 2) for d in D])})
    assert view.load("close", D[0], D[3])["2"].to_list() == [None, 21.0, 22.0, 23.0]


def test_with_universes_rejects_unknown_name(root):
    with pytest.raises(KeyError, match="TOP3000"):
        FeatureStore(root).with_universes({"TOP999": _members([(D[0], 1)])})


def test_universe_rule_checked_against_file_meta(root):
    from alphalab.build.universe import UniverseRule

    s = FeatureStore(root)
    assert s.universe("TOP1000", D[0], D[3], rule=UniverseRule())["1"].to_list() == [True] * 4  # meta matches
    with pytest.raises(ValueError, match=r"TOP1000.*rebalance.*quarterly.*alab build universe"):
        s.universe("TOP1000", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))
    assert s.universe("TOP1000", D[0], D[3])["1"].to_list() == [True] * 4  # no rule given: not checked


def test_universe_meta_without_buffer_counts_as_zero(root):
    import json

    from alphalab.build.universe import UniverseRule

    meta = root / "universe" / "top1000" / "year=2021.meta.json"
    d = json.loads(meta.read_text())
    d["rule"].pop("buffer", None)
    meta.write_text(json.dumps(d))
    assert FeatureStore(root).universe("TOP1000", D[0], D[3], rule=UniverseRule())["1"].to_list() == [True] * 4
    with pytest.raises(ValueError, match="buffer"):
        FeatureStore(root).universe("TOP1000", D[0], D[3], rule=UniverseRule(buffer=0.1))


def test_universe_file_without_meta_fails_the_rule_check(root):
    from alphalab.build.universe import UniverseRule

    (root / "universe" / "top1000" / "year=2021.meta.json").unlink()
    with pytest.raises(ValueError, match=r"TOP1000.*year=2021.*no recorded rule"):
        FeatureStore(root).universe("TOP1000", D[0], D[3], rule=UniverseRule())


def test_in_memory_universe_exempt_from_rule_check(root):
    from alphalab.build.universe import UniverseRule

    view = FeatureStore(root).with_universes({"TOP3000": _members([(d, 1) for d in D])})
    m = view.universe("TOP3000", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))
    assert m["1"].to_list() == [True] * 4
    with pytest.raises(ValueError, match="TOP1000"):  # names not served from memory are still checked
        view.universe("TOP1000", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))


def test_universe_file_extra_columns_ignored(root):
    p = root / "universe" / "top1000" / "year=2021.parquet"
    df = pl.read_parquet(p)
    df.with_columns(source=pl.lit("alphalab_universe"), available_at=pl.lit(None, dtype=pl.Datetime("us", "UTC"))
                    ).write_parquet(p)
    assert FeatureStore(root).universe("TOP1000", D[0], D[3])["1"].to_list() == [True] * 4


def _sp500(root, cover="2021-01-05", rows=None):
    import json

    _universe(root, "topsp500", rows or [(d, 2) for d in D], rule=None)
    for p in (root / "universe" / "topsp500").glob("year=*.parquet"):
        p.with_name(p.name.replace(".parquet", ".meta.json")).write_text(json.dumps({"coverage_end": cover}))


def test_topsp500_mask_is_exempt_from_the_rule_check(root):
    from alphalab.build.universe import UniverseRule

    _sp500(root)
    m = FeatureStore(root).universe("TOPSP500", D[0], D[3], rule=UniverseRule(rebalance="quarterly"))
    assert m["2"].to_list() == [True] * 4 and m["1"].to_list() == [False] * 4


def test_topsp500_window_past_coverage_raises(root):
    _sp500(root, cover="2021-01-04")
    assert FeatureStore(root).universe("TOPSP500", D[0], D[2])["2"].to_list() == [True] * 3
    with pytest.raises(ValueError, match=r"TOPSP500.*2021-01-05.*through 2021-01-04"):
        FeatureStore(root).universe("TOPSP500", D[0], D[3])


def test_topsp500_missing_year_uses_the_previous_years_last_members(root, caplog):
    import logging

    # no 2021 file (nor meta); 2020's meta covers the window. 2020's last session (D[1]) has members 2 and 3
    _sp500(root, rows=[(D[0], 1), (D[0], 2), (D[1], 2), (D[1], 3)])
    with caplog.at_level(logging.WARNING, logger="alphalab.sim.store"):
        m = FeatureStore(root).universe("TOPSP500", D[0], D[3])
        tail = FeatureStore(root).universe("TOPSP500", D[2], D[3])  # the stand-in year lies before the window
    assert m["1"].to_list() == [True, False, False, False]
    assert m["2"].to_list() == [True] * 4 and m["3"].to_list() == [False, True, True, True]
    assert tail["1"].to_list() == [False, False] and tail["3"].to_list() == [True, True]
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 2 and all("TOPSP500 has no member list for 2021" in w and "2020-12-31" in w for w in warned)


def test_topsp500_missing_year_past_coverage_still_raises(root):
    _sp500(root, cover="2020-12-31", rows=[(d, 2) for d in D[:2]])  # no 2021 file: coverage comes from 2020's meta
    with pytest.raises(ValueError, match=r"TOPSP500.*2021-01-05.*through 2020-12-31"):
        FeatureStore(root).universe("TOPSP500", D[0], D[3])


def test_topsp500_two_missing_years_in_a_row_raise(root):
    _sp500(root)
    for y in (2020, 2021):
        (root / "universe" / "topsp500" / f"year={y}.parquet").unlink()  # 2020's meta (the coverage) stays
    with pytest.raises(ValueError, match="TOPSP500 has no member list for 2020, nor one for 2019"):
        FeatureStore(root).universe("TOPSP500", D[0], D[3])


_DAYS = [date(2020, 12, 26) + timedelta(days=i) for i in range(14)]  # 2020-12-26 -> 2021-01-08
_CALENDARS = st.sets(st.sampled_from(_DAYS), min_size=2).filter(lambda c: {d.year for d in c} == {2020, 2021})
# window bounds: around the sessions, or in a year without sessions or member files before or after them
_BOUNDS = (date(2018, 6, 1), date(2019, 12, 31), *_DAYS, date(2021, 12, 31), date(2022, 6, 30), date(2023, 12, 31))


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cal=_CALENDARS, bounds=st.tuples(st.sampled_from(_BOUNDS), st.sampled_from(_BOUNDS)),
       cover=st.sampled_from(_DAYS))
def test_topsp500_coverage_is_checked_through_the_windows_last_session(cal, bounds, cover):
    """Whatever the calendar, the window and the source's coverage end (each drawn on its own): the TOPSP500 mask is
    refused exactly when a session of the window lies after the coverage end; a window end date after its last
    session (a weekend, a holiday, SELECTION_END) is not a session and needs no coverage (ENG-350). Years of the
    window without a session need no member list either, before or after the sessions (ENG-358)."""
    (lo, hi), days = sorted(bounds), sorted(cal)
    inside = [d for d in days if lo <= d <= hi]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        _sp500(root, cover=str(cover), rows=[(d, 1) for d in days])
        try:
            m = FeatureStore(root).universe("TOPSP500", lo, hi)
        except ValueError as e:
            assert inside and inside[-1] > cover, e
            assert f"last session is {inside[-1]}" in str(e) and f"through {cover}" in str(e)
        else:
            assert not inside or inside[-1] <= cover
            assert m["date"].to_list() == inside  # no session, no column
            assert not inside or m["1"].to_list() == [True] * len(inside)


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cal=_CALENDARS, rows=st.dictionaries(st.sampled_from(_DAYS), st.sampled_from(("both", "sec2", "none"))),
       lo=st.sampled_from(_DAYS), span=st.integers(0, 13))
def test_last_valued_is_the_last_calendar_session_with_a_value(cal, rows, lo, span):
    """Calendar dates and data dates drawn on their own: ``last_valued`` is the last calendar session in the window on
    which any security has a value, also one outside the universes (TOP3000 holds only security 1 here), and None
    when there is none. A row dated off the calendar, or holding only nulls, never counts (ENG-350)."""
    hi, days = lo + timedelta(days=span), sorted(cal)
    value = {"both": (1.0, 2.0), "sec2": (None, 2.0), "none": (None, None)}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        _put(root, "returns", [(d, s, v) for d, kind in rows.items() for s, v in zip((1, 2), value[kind])])
        want = max((d for d in days if lo <= d <= hi and rows.get(d, "none") != "none"), default=None)
        assert FeatureStore(root).last_valued("returns", lo, hi) == want


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cal=_CALENDARS, bounds=st.tuples(st.sampled_from(_BOUNDS), st.sampled_from(_BOUNDS)),
       empty=st.dictionaries(st.sampled_from((2018, 2019, 2022, 2023)),
                             st.sampled_from(("other_members", "other_rule", "unreadable"))))
def test_a_year_without_a_session_is_never_read(cal, bounds, empty):
    """Sessions only in 2020-2021; years of the window around them may hold TOP3000, TOP1000 and field files with
    other securities, under another ranking rule, or unreadable bytes. Every read of the window (its columns, a
    universe mask with its rule check, a field, its kind, its last value) gives what the window clipped to its
    sessions gives: a year without a session is never opened (ENG-394)."""
    (lo, hi), days = sorted(bounds), sorted(cal)
    inside = [d for d in days if lo <= d <= hi]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days] + [(d, 2) for d in days[1:]])
        _universe(root, "top1000", [(d, 1) for d in days])
        _put(root, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(days) for s in (1, 2)])
        for y, how in empty.items():
            day = date(y, 6, 1)
            if how == "unreadable":
                for f in ("universe/top3000", "universe/top1000", "features/close"):
                    (root / f / f"year={y}.parquet").write_bytes(b"not a parquet file")
            else:
                rule = UniverseRule(lookback=99) if how == "other_rule" else UniverseRule()
                _universe(root, "top3000", [(day, 9)], rule=rule)
                _universe(root, "top1000", [(day, 9)], rule=rule)
                _put(root, "close", [(day, 9, 99.0)])
        s = FeatureStore(root)

        def reads(a, b):
            return (s.columns(a, b), s.universe("TOP1000", a, b, rule=UniverseRule()).rows(),
                    s.universe("TOP3000", a, b, rule=UniverseRule()).rows(), s.load("close", a, b).rows(),
                    s.kind("close", a, b), s.last_valued("close", a, b))

        got = reads(lo, hi)
        if inside:
            assert got == reads(inside[0], inside[-1])
        else:
            assert got[0] == [] and got[1] == got[3] == [] and got[4:] == ("MATRIX", None)


_KINDS = ("matrix", "vector", "no_security", "absent")
_METAS = ("absent", "MATRIX", "VECTOR", "no_kind")


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(files=st.tuples(*[st.sampled_from(_KINDS)] * 3), metas=st.tuples(*[st.sampled_from(_METAS)] * 3),
       bounds=st.tuples(st.sampled_from(range(3)), st.sampled_from(range(3))), in_s3=st.booleans(),
       cal_years=st.sets(st.sampled_from((2020, 2021, 2022)), min_size=1))
def test_a_windows_kind_comes_from_the_year_files_it_reads(files, metas, bounds, in_s3, cal_years):
    """Per year (2020-2022), the year file holds list columns, numbers, no security or is absent, the meta JSON
    records VECTOR, MATRIX, nothing or is absent, and the calendar has a session or not, each drawn on its own; the
    files may be in S3 (read through a mirror) or local. ``kind`` on a window is VECTOR exactly when the first year
    file holding a security, among the window's years with a session, has list columns: no meta JSON, no year
    outside the window and no year without a session decides it (ENG-358, ENG-394)."""
    import json

    years = (2020, 2021, 2022)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src"
        for y, kind, meta in zip(years, files, metas):
            d = src / "features" / "x"
            d.mkdir(parents=True, exist_ok=True)
            day = date(y, 6, 1)
            if kind == "vector":
                pl.DataFrame({"date": [day], "1": pl.Series([[1.0, 2.0]], dtype=pl.List(pl.Float64))}).write_parquet(
                    d / f"year={y}.parquet")
            elif kind == "matrix":
                pl.DataFrame({"date": [day], "1": [1.0]}).write_parquet(d / f"year={y}.parquet")
            elif kind == "no_security":
                pl.DataFrame({"date": [day]}).write_parquet(d / f"year={y}.parquet")
            if meta != "absent":
                (d / f"year={y}.meta.json").write_text(json.dumps({} if meta == "no_kind" else {"kind": meta}))
        if in_s3:
            remote = {f"alphalab/{p.relative_to(src).as_posix()}": (p.read_bytes(), f"e{i}")
                      for i, p in enumerate(sorted(src.rglob("*.*")))}
            lake = FakeLake(tmp / "lake", remote)
            s = FeatureStore(lake.local_path("alphalab"), lake)
        else:
            s = FeatureStore(src)
        write_calendar(s.root, sorted(date(y, 6, 1) for y in cal_years))
        lo, hi = sorted(bounds)
        held = [k for y, k in zip(years[lo:hi + 1], files[lo:hi + 1]) if k in ("matrix", "vector") and y in cal_years]
        want = "VECTOR" if held and held[0] == "vector" else "MATRIX"
        assert s.kind("x", date(years[lo], 1, 1), date(years[hi], 12, 31)) == want


def test_with_universes_accepts_topsp500_without_coverage_meta(root):
    view = FeatureStore(root).with_universes({"TOPSP500": _members([(d, 1) for d in D])})
    assert view.universe("TOPSP500", D[0], D[3])["1"].to_list() == [True] * 4


# --- the files behind a read, with fingerprints (search snapshots) ---
def _frame_bytes(tmp_path, day, value):
    p = tmp_path / f"v{day}-{value}.parquet"
    pl.DataFrame({"date": [day], "1": [value]}).write_parquet(p)
    return p.read_bytes()


def _parquet_bytes(tmp_path, value):
    return _frame_bytes(tmp_path, date(2021, 1, 4), value)


def test_year_files_local_only_are_hashed(root):
    s = FeatureStore(root)
    files = s.year_files("close")
    assert list(files) == [2020, 2021] and all(fp.startswith("sha1:") for fp in files.values())
    assert FeatureStore(root).year_files("close") == files  # same bytes, same fingerprint
    _put(root, "close", [(D[2], 1, 99.0)])  # 2021 rebuilt
    again = FeatureStore(root).year_files("close")
    assert again[2020] == files[2020] and again[2021] != files[2021]
    assert s.year_files("nope") == {}


def test_year_files_with_client_use_s3_etags_and_replace_stale_copies(tmp_path):
    new, old = _parquet_bytes(tmp_path, 2.0), _parquet_bytes(tmp_path, 1.0)
    remote = {f"alphalab/features/x/year={y}.parquet": (new, f"e{y}") for y in (2021, 2022)}
    lake = FakeLake(tmp_path / "lake", remote)
    feats = lake.local_path("alphalab/features/x")
    feats.mkdir(parents=True)
    (feats / "year=2020.parquet").write_bytes(old)  # local-only: no ETag recorded
    (feats / "year=2021.parquet").write_bytes(old)  # a stale mirror copy
    (feats / "year=2021.parquet.etag").write_text("e-old")
    (feats / "year=2022.parquet").write_bytes(new)  # current
    (feats / "year=2022.parquet.etag").write_text("e2022")
    s = FeatureStore(lake.local_path("alphalab"), lake)
    assert s._year("x", 2021)[2][0, 0] == 1.0  # no listing yet: the stale copy is read (and cached)
    files = s.year_files("x")
    assert files[2020].startswith("sha1:") and (files[2021], files[2022]) == ("e2021", "e2022")
    assert s._year("x", 2021)[2][0, 0] == 2.0  # the listing dropped the cache; the stale copy is downloaded again
    assert mirror_etag(feats / "year=2021.parquet") == "e2021"
    assert s._year("x", 2022)[2][0, 0] == 2.0 and s._year("x", 2020)[2][0, 0] == 1.0  # current, local-only
    assert lake.mirrored == ["alphalab/features/x/year=2021."]
    s.year_files("x"), s.year_files("y")
    assert lake.listed.count("alphalab/features/") == 1  # one S3 listing of the feature files per store


_STATES = ("absent", "current", "stale", "local_only")


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.tuples(st.sampled_from(_STATES), st.sampled_from(_STATES)), st.booleans(),
       st.sampled_from(("sync", "other_field", "same_field")), st.tuples(st.booleans(), st.booleans()))
def test_after_the_listing_every_read_is_the_object_fingerprinted(states, read_before, listing_by, in_s3):
    """Whatever the mirror holds per year (nothing, the current copy, a stale copy, a local-only file), whether S3
    still holds the year's object or it was deleted (``in_s3``), whatever was read before and however the S3 listing
    was taken: from then on ``load`` returns what ``year_files`` fingerprints, S3's object for an ETag and the local
    file for a local-only hash, whether read before or after the fingerprints. The mirror copy of a deleted object is
    dropped, not read: a warm mirror reads what a fresh one would (ENG-350)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        days = [date(2020, 12, 31), date(2021, 1, 4)]
        put = {y: (lambda v, d=d: _frame_bytes(tmp, d, v)) for y, d in zip((2020, 2021), days)}
        remote = {f"alphalab/features/x/year={y}.parquet": (put[y](float(y)), f"e{y}")
                  for y, held in zip((2020, 2021), in_s3) if held}
        lake = FakeLake(tmp / "lake", remote)
        root = lake.local_path("alphalab")
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        feats = root / "features" / "x"
        feats.mkdir(parents=True)
        expect = {}
        for (y, state), d, held in zip(zip((2020, 2021), states), days, in_s3):
            p = feats / f"year={y}.parquet"
            if state == "current":
                p.write_bytes(put[y](float(y)))
                p.with_name(p.name + ".etag").write_text(f"e{y}")
            elif state == "stale":
                p.write_bytes(put[y](-1.0))
                p.with_name(p.name + ".etag").write_text("e-old")
            elif state == "local_only":
                p.write_bytes(put[y](-2.0))
            expect[d] = -2.0 if state == "local_only" else float(y) if held else None
        s = FeatureStore(root, lake)
        if read_before:
            s.load("x", days[0], days[1])
        {"sync": s.sync, "other_field": lambda: s.year_files("y"), "same_field": lambda: s.year_files("x")}[listing_by]()
        first = s.load("x", days[0], days[1])["1"].to_list()
        files = s.year_files("x")
        assert first == s.load("x", days[0], days[1])["1"].to_list() == [expect[d] for d in days]
        for y, state, held in zip((2020, 2021), states, in_s3):
            if state == "local_only":
                assert files[y].startswith("sha1:")
            elif held:
                assert files[y] == f"e{y}"
            else:  # deleted in S3: no year, and no copy left in the mirror
                assert y not in files and not (feats / f"year={y}.parquet").exists()


_CHANGES = ("none", "s3", "local")


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.tuples(st.sampled_from(_STATES), st.sampled_from(_STATES)),
       st.tuples(st.sampled_from(_CHANGES), st.sampled_from(_CHANGES)), st.booleans(), st.booleans(), st.booleans())
def test_a_read_is_of_the_fingerprinted_object_or_raises(states, changes, sync_first, read_before, rebuilt):
    """``year_files`` fingerprints a field; before that the store may have taken its S3 listing (``sync_first``) and
    read the field (``read_before``), and the 2020 file may have been rebuilt locally after that read (``rebuilt``:
    rewritten without an ETag, as a local build does). After the fingerprint, each year's S3 object may be replaced
    (``s3``) or its local file rebuilt (``local``).

    A read then returns exactly the fingerprinted objects, never data cached from an earlier object, or raises
    ``InputChanged``, never other data. It raises exactly when a year it reads is no longer its fingerprinted object:
    a local rebuild, or a new S3 object for a year not held locally when fingerprinted (absent or a stale copy). A
    current mirror copy and a local-only file are still the fingerprinted objects after S3 changes."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        days = [date(2020, 12, 31), date(2021, 1, 4)]
        put = {y: (lambda v, d=d: _frame_bytes(tmp, d, v)) for y, d in zip((2020, 2021), days)}
        key = {y: f"alphalab/features/x/year={y}.parquet" for y in (2020, 2021)}
        lake = FakeLake(tmp / "lake", {key[y]: (put[y](float(y)), f"e{y}") for y in (2020, 2021)})
        root = lake.local_path("alphalab")
        write_calendar(root, days)
        _universe(root, "top3000", [(d, 1) for d in days])
        feats = root / "features" / "x"
        feats.mkdir(parents=True)
        value = {2020: 2020.0, 2021: 2021.0}  # what each year holds when fingerprinted
        for y, state in zip((2020, 2021), states):
            p = feats / f"year={y}.parquet"
            if state == "current":
                p.write_bytes(lake.remote[key[y]][0])
                p.with_name(p.name + ".etag").write_text(f"e{y}")
            elif state == "stale":
                p.write_bytes(put[y](-1.0))
                p.with_name(p.name + ".etag").write_text("e-old")
            elif state == "local_only":
                p.write_bytes(put[y](-2.0))
                value[y] = -2.0
        s = FeatureStore(root, lake)
        if sync_first:
            s.sync()
        if read_before:  # mirrors the absent years; with the listing taken, it replaces the stale copies too
            s.load("x", days[0], days[1])
            states = tuple("current" if st_ == "absent" or (st_ == "stale" and sync_first) else st_ for st_ in states)
        if rebuilt:
            p = feats / "year=2020.parquet"
            p.write_bytes(put[2020](55.0))
            p.with_name(p.name + ".etag").unlink(missing_ok=True)
            states, value[2020] = ("local_only", states[1]), 55.0
        s.year_files("x")
        for y, change in zip((2020, 2021), changes):
            p = feats / f"year={y}.parquet"
            if change == "s3":
                lake.remote[key[y]] = (put[y](99.0), "e-changed")
            elif change == "local":
                p.write_bytes(put[y](77.0))
                p.with_name(p.name + ".etag").unlink(missing_ok=True)
        broken = any(c == "local" or (c == "s3" and st_ in ("absent", "stale")) for st_, c in zip(states, changes))
        try:
            got = s.load("x", days[0], days[1])["1"].to_list()
        except InputChanged:
            assert broken
        else:
            assert not broken and got == [value[2020], value[2021]]


def test_calendar_or_universe_changed_after_its_fingerprint_is_not_read(root):
    s = FeatureStore(root)
    s.calendar_fingerprint()
    write_calendar(root, D[:3])
    with pytest.raises(InputChanged, match="master/calendar.parquet"):
        s.sessions(D[0], D[3])
    s = FeatureStore(root)
    assert list(s.universe_files("TOP3000")) == [2020, 2021]
    _universe(root, "top3000", [(D[0], 1)])  # rewrites the 2020 member file
    with pytest.raises(InputChanged, match="universe/top3000/year=2020"):
        s.universe("TOP3000", D[0], D[3])
    (root / "universe" / "top3000" / "year=2021.parquet").unlink()
    s = FeatureStore(root)
    s.universe_files("TOP3000")
    assert s.universe("TOP3000", D[0], D[1])["1"].to_list() == [True, False]  # unchanged 2020: read as before


def test_universe_files_and_their_rule(root):
    s = FeatureStore(root)
    files = s.universe_files("top3000", rule=UniverseRule())
    assert list(files) == [2020, 2021] and all(fp.startswith("sha1:") for fp in files.values())
    with pytest.raises(ValueError, match="TOP3000 year=2020"):
        s.universe_files("TOP3000", rule=UniverseRule(lookback=99))
    assert s.universe_files("TOP500") == {}
    with pytest.raises(KeyError):
        s.universe_files("TOP7")


def test_sync_refreshes_calendar_and_universes_from_s3(root, tmp_path):
    s = FeatureStore(root)
    s.sync(["TOP3000"])  # no client: nothing to do
    assert s.sessions(D[0], D[3]).tolist() == D
    with pytest.raises(KeyError):
        s.sync(["TOP7"])

    cal = tmp_path / "cal.parquet"
    pl.DataFrame({"date": D[:2], "source": "x"}).write_parquet(cal)
    lake = FakeLake(tmp_path / "lake", {"alphalab/master/calendar.parquet": (cal.read_bytes(), "c1")})
    s = FeatureStore(lake.local_path("alphalab"), lake)
    s.sync(["top1000"])
    assert lake.mirrored == ["alphalab/master/calendar.parquet", "alphalab/universe/top1000/"]
    assert s.sessions(D[0], D[3]).tolist() == D[:2] and s.calendar_fingerprint() == "c1"
    pl.DataFrame({"date": D, "source": "x"}).write_parquet(cal)
    lake.remote["alphalab/master/calendar.parquet"] = (cal.read_bytes(), "c2")
    s.sync()
    assert s.sessions(D[0], D[3]).tolist() == D and s.calendar_fingerprint() == "c2"  # the cached calendar is gone


@settings(max_examples=18, deadline=None)
@given(
    stage=st.sampled_from(("unchanged", "before_list", "after_list")),
    delete=st.booleans(),
    value=st.integers(1, 10000),
)
def test_lazy_mirror_reads_only_the_listed_object(stage, delete, value):
    key = "alphalab/features/x/year=2020.parquet"
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        temp = Path(tmp)
        root = temp / "alphalab"
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _put(temp / "original", "x", [(day, 1, float(value))])
        _put(temp / "rebuilt", "x", [(day, 1, float(-value))])
        original = (temp / "original" / "features/x/year=2020.parquet").read_bytes()
        rebuilt = (temp / "rebuilt" / "features/x/year=2020.parquet").read_bytes()
        lake = FakeLake(temp, {key: (original, "original")})
        store = FeatureStore(root, lake)
        assert store.year_files("x") == {2020: "original"}
        assert "x" in store.fields()

        def change():
            if delete:
                del lake.remote[key]
            else:
                lake.remote[key] = (rebuilt, "rebuilt")

        if stage == "before_list":
            change()
        elif stage == "after_list":
            list_keys = lake.list_keys

            def list_then_change(prefix):
                listed = list_keys(prefix)
                if prefix == key.removesuffix("parquet"):
                    change()
                return listed

            patch.setattr(lake, "list_keys", list_then_change)

        path = lake.local_path(key)
        sidecar = path.with_name(path.name + ".etag")
        if stage == "unchanged":
            assert store.load("x", day, day)["1"][0] == float(value)
            assert path.read_bytes() == original and mirror_etag(path) == "original"
        else:
            with pytest.raises(InputChanged, match="features/x/year=2020.parquet"):
                store.load("x", day, day)
            if stage == "after_list" or delete:
                assert not path.exists() and not sidecar.exists()
            else:
                assert path.read_bytes() == rebuilt and mirror_etag(path) == "rebuilt"


@settings(max_examples=10, deadline=None)
@given(value=st.integers(1, 10000), schema=st.booleans())
def test_replacing_a_pinned_feature_during_its_read_raises(value, schema):
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _put(root, "x", [(day, 1, float(value))])
        store = FeatureStore(root)
        store.year_files("x")
        if not schema:
            store.kind("x", day, day)  # Cache the schema so the replacement happens before reading values.

        real_file = store._file

        def file_then_replace(field, name):
            path = real_file(field, name)
            _put(root, "x", [(day, 1, float(-value))])
            return path

        patch.setattr(store, "_file", file_then_replace)
        with pytest.raises(InputChanged, match="features/x/year=2020.parquet"):
            store.load("x", day, day)


@settings(max_examples=12, deadline=None)
@given(value=st.integers(1, 10000), schema=st.booleans())
def test_republishing_the_pinned_etag_cannot_hide_a_different_parquet_read(value, schema):
    key = "alphalab/features/x/year=2020.parquet"
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        temp = Path(tmp)
        root = temp / "alphalab"
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        original = pl.DataFrame({"date": [day], "1": [float(value)]})
        newer = pl.DataFrame({"date": [day], "1": [[-float(value)]] if schema else [-float(value)]})
        old_bytes, new_bytes = BytesIO(), BytesIO()
        original.write_parquet(old_bytes)
        newer.write_parquet(new_bytes)
        first = FakeLake(temp, {key: (old_bytes.getvalue(), "original")})
        second = FakeLake(temp, {key: (new_bytes.getvalue(), "newer")})
        path = first.local_path(key)
        first.mirror(key)
        store = FeatureStore(root, first)
        store.year_files("x")
        if not schema:
            store.kind("x", day, day)

        decoder = "read_parquet_schema" if schema else "read_parquet"
        decode = getattr(pl, decoder)
        observed = []

        def publish_around_read(source, **kwargs):
            if source != path:
                return decode(source, **kwargs)
            second.mirror(key)
            result = decode(source, **kwargs)
            observed.append(result)
            first.mirror(key)
            return result

        patch.setattr(pl, decoder, publish_around_read)
        with pytest.raises(InputChanged, match="replaced during the read"):
            store.load("x", day, day)
        assert mirror_etag(path) == "original"
        assert len(observed) == 1
        if schema:
            assert observed[0]["1"] == pl.List(pl.Float64)
        else:
            assert observed[0]["1"][0] == -float(value)


@pytest.mark.parametrize("schema", [False, True], ids=["values", "schema"])
@settings(max_examples=12, deadline=None)
@given(value=st.integers(1, 10000))
def test_local_parquet_decodes_the_pinned_bytes_across_a_temporary_rewrite(schema, value):
    day = D[0]
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        write_calendar(root, [day])
        _universe(root, "top3000", [(day, 1)])
        _put(root, "x", [(day, 1, float(value))])
        path = root / "features" / "x" / "year=2020.parquet"
        original = path.read_bytes()
        replacement = BytesIO()
        pl.DataFrame({"date": [day], "1": [[-float(value)]] if schema else [-float(value)]}).write_parquet(replacement)

        store = FeatureStore(root)
        assert store.year_files("x")[2020].startswith("sha1:")
        store.columns(day, day)
        if not schema:
            store.kind("x", day, day)

        decoder = "read_parquet_schema" if schema else "read_parquet"
        decode = getattr(pl, decoder)
        reads = 0

        def rewrite_around_decode(source, **kwargs):
            nonlocal reads
            reads += 1
            path.write_bytes(replacement.getvalue())
            try:
                return decode(source, **kwargs)
            finally:
                path.write_bytes(original)

        patch.setattr(pl, decoder, rewrite_around_decode)
        if schema:
            assert store.kind("x", day, day) == "MATRIX"
        else:
            assert store.load("x", day, day)["1"][0] == float(value)
        assert reads == 1
        assert path.read_bytes() == original


# --- ENG-420 (its re-checks ENG-603, ENG-610): the load's year check refuses exactly what ``load`` cannot read ---

_CHECK_DAYS = [date(2020, 6, 1), date(2020, 6, 2), date(2021, 6, 1), date(2021, 6, 2), date(2022, 6, 1),
               date(2022, 6, 2)]


def _rewrite(path: Path, how: str) -> None:
    """Rewrite the year file at ``path``: ``truncated`` to half; or valid Parquet with security column ``1`` renamed,
    holding text, lists of two values or of one value (``list1``), or integers (``int``, which ``load`` reads);
    ``intact`` leaves it as it is."""
    if how == "intact":
        return
    if how == "truncated":
        path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
        return
    df = pl.read_parquet(path)
    one = pl.col("1")
    df = (df.rename({"1": "x1"}) if how == "renamed" else
          df.with_columns(pl.lit("n/a").alias("1")) if how == "text" else
          df.with_columns(pl.concat_list([one, one]).alias("1")) if how == "lists" else
          df.with_columns(pl.concat_list([one]).alias("1")) if how == "list1" else
          df.with_columns(one.cast(pl.Int64)))
    df.write_parquet(path)


@settings(max_examples=60, deadline=None)
@given(how=st.sampled_from(("intact", "int", "truncated", "renamed", "text", "lists", "list1")),
       year=st.sampled_from((2020, 2021, 2022)), first=st.sampled_from((2020, 2021, 2022)))
def test_the_year_check_refuses_exactly_what_load_cannot_read(how, year, first):
    """A scalar field over three years with one year file rewritten. Over a window from ``first`` to the end,
    ``check_years`` (the snapshot loader's check of the simulator's inputs) raises ``UnreadableInput`` naming that
    file exactly when ``load`` over the same window fails, whether the file is the window's first (``load`` takes the
    field's kind from it) or a later one; and only when the window reads the file (ENG-420, ENG-603, ENG-610)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_calendar(root, _CHECK_DAYS)
        _put(root, "close", [(d, s, 10.0 * s + i) for i, d in enumerate(_CHECK_DAYS) for s in (1, 2)])
        _universe(root, "top3000", [(d, s) for d in _CHECK_DAYS for s in (1, 2)])
        _rewrite(root / "features" / "close" / f"year={year}.parquet", how)
        start, end = date(first, 1, 1), _CHECK_DAYS[-1]
        try:
            FeatureStore(root).check_years("close", start, end)
            refused = None
        except UnreadableInput as e:
            refused = e
        try:
            FeatureStore(root).load("close", start, end)
            failed = None
        except Exception as e:
            failed = e
        assert (refused is None) == (failed is None), (refused, failed)
        if refused is not None:
            assert year >= first and f"features/close/year={year}.parquet" in str(refused), refused
