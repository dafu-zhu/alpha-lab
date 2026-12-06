import datetime as dt

import polars as pl

from alphalab.build.universe import UniverseRule, build_universes

D = dt.date


def sessions(start: dt.date, end: dt.date) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


CAL = sessions(D(2014, 12, 1), D(2015, 3, 31))
RULE = UniverseRule(lookback=2)  # min 1 observation


def panel(spec: dict, subtype: dict | None = None, last: dict | None = None) -> pl.LazyFrame:
    """spec: sec_id -> (close, volume); a row on every session up to last[sec_id] (default: all)."""
    rows = []
    for sec, (close, vol) in spec.items():
        for d in CAL:
            if last and sec in last and d > last[sec]:
                continue
            c = close(d) if callable(close) else close
            rows.append((d, sec, c, vol, 1000.0, (subtype or {}).get(sec, "COM")))
    return pl.DataFrame(
        rows, schema=["date", "sec_id", "close", "volume", "cap", "security_subtype"], orient="row"
    ).lazy()


def members(u: pl.DataFrame, d: dt.date) -> set[int]:
    return set(u.filter(pl.col("date") == d)["sec_id"])


def test_rank_uses_prior_data_only():
    # sec 2 jumps to a huge dollar volume exactly on 2015-02-02; ranking that day must not see it
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 1e6, 1000)})
    u = build_universes(p, CAL, sizes=(1,), rule=RULE)[1]
    assert members(u, D(2015, 2, 2)) == {1}
    assert members(u, D(2015, 2, 20)) == {1}  # still held, no reranking until March
    assert members(u, D(2015, 3, 2)) == {2}  # March rebalance sees February data


def test_membership_held_between_rebalances():
    p = panel({1: (10.0, 1000), 2: (5.0, 1000), 3: (1.0, 1000)})
    u = build_universes(p, CAL, sizes=(2,), rule=RULE)[2]
    feb = [d for d in CAL if d.month == 2]
    assert all(members(u, d) == {1, 2} for d in feb)
    # no rows before the first rebalance that has prior data (first session has no previous session)
    assert members(u, CAL[0]) == set()
    assert members(u, D(2015, 1, 1)) == {1, 2}


def test_delisted_leaves_universe():
    p = panel({1: (10.0, 1000), 2: (5.0, 1000)}, last={1: D(2015, 2, 10)})
    u = build_universes(p, CAL, sizes=(1,), rule=RULE)[1]
    assert members(u, D(2015, 2, 10)) == {1}
    assert members(u, D(2015, 2, 11)) == set()  # left after its last panel row
    assert members(u, D(2015, 3, 2)) == {2}


def test_eligibility_filter():
    p = panel({1: (100.0, 1000), 2: (10.0, 1000), 3: (1.0, 1000)}, subtype={1: "ETF", 2: "CEF", 3: "COM"})
    u = build_universes(p, CAL, sizes=(3,), rule=RULE)[3]
    assert set(u["sec_id"]) == {3}


def test_nested_sizes():
    spec = {i: (float(i), 1000) for i in range(1, 8)}
    out = build_universes(panel(spec), CAL, sizes=(5, 3, 1), rule=RULE)
    for d in CAL:
        assert members(out[1], d) <= members(out[3], d) <= members(out[5], d)
    assert members(out[3], D(2015, 3, 2)) == {5, 6, 7}


def test_min_observations_and_null_close():
    # lookback 20 -> needs >= 10 valid sessions. At 2015-02-02 the window holds all Jan sessions.
    p = panel({1: (10.0, 1000), 2: (lambda d: 50.0 if d >= D(2015, 1, 26) else None, 1000)})
    u = build_universes(p, CAL, sizes=(2,), rule=UniverseRule())[2]
    assert members(u, D(2015, 2, 2)) == {1}  # sec 2 has only 5 valid sessions
    assert members(u, D(2015, 3, 2)) == {1, 2}  # 20 valid sessions by end of Feb


def test_cap_metric_and_quarterly_rebalance():
    p = panel({1: (1.0, 1), 2: (1.0, 1)}).with_columns(
        pl.when(pl.col("sec_id") == 1).then(10.0).otherwise(20.0).alias("cap")
    )
    u = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(metric="cap", rebalance="quarterly"))[1]
    assert set(u["sec_id"]) == {2}
    assert members(u, D(2015, 3, 31)) == {2}  # one rebalance, held through the quarter


def test_daily_rebalance_reranks_each_session():
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 1e6, 1000)})
    u = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(lookback=1, rebalance="daily"))[1]
    assert members(u, D(2015, 2, 2)) == {1}
    assert members(u, D(2015, 2, 3)) == {2}


def test_cli_build_universe_uses_conventions_rule(monkeypatch):
    from alphalab import cli
    from alphalab.build import universe as u
    from alphalab.lake import client as lake_client
    from alphalab.sim import settings

    rule = UniverseRule(rebalance="quarterly", lookback=10)
    seen = {}
    monkeypatch.setattr(settings.Conventions, "load", classmethod(lambda cls, path=None: cls(universe_rule=rule)))
    monkeypatch.setattr(lake_client.LakeClient, "from_env", classmethod(lambda cls: object()))

    def fake_build(client, rule=None, **kw):
        seen["rule"] = rule
        return {}, []

    monkeypatch.setattr(u, "build_universe", fake_build)
    assert cli._run_subcommand(["build", "universe"]) == 0
    assert seen["rule"] == rule


def test_rule_meta_round_trip():
    from alphalab.build.universe import rule_meta

    r = UniverseRule(metric="cap", eligible_subtypes=frozenset({"ETF", "COM"}))
    assert rule_meta(r) == {"metric": "cap", "lookback": 20, "rebalance": "monthly", "eligible_subtypes": ["COM", "ETF"], "buffer": 0.0}


def test_outputs_carry_source_and_available_at():
    p = panel({1: (10.0, 1000), 2: (5.0, 1000), 3: (1.0, 1000)})
    out = build_universes(p, CAL, sizes=(2, 1), rule=RULE)
    for u in out.values():
        assert u.columns == ["date", "sec_id", "source", "available_at"]
        assert u.schema["available_at"] == pl.Datetime("us", "UTC") and u.schema["source"] == pl.String
        assert set(u["source"]) == {"alphalab_universe"}
    feb20 = out[2].filter(pl.col("date") == D(2015, 2, 20))
    # membership period starting at the 2015-02-02 rebalance: 00:00 America/New_York (EST) = 05:00 UTC
    assert set(feb20["available_at"]) == {dt.datetime(2015, 2, 2, 5, tzinfo=dt.timezone.utc)}
    summer = sessions(D(2015, 6, 1), D(2015, 7, 31))
    rows = pl.DataFrame({"date": summer, "sec_id": 1, "close": 10.0, "volume": 1000.0, "cap": 1.0,
                         "security_subtype": "COM"}).lazy()
    jul = build_universes(rows, summer, (1,), RULE)[1]
    assert set(jul.filter(pl.col("date") == D(2015, 7, 15))["available_at"]) == {
        dt.datetime(2015, 7, 1, 4, tzinfo=dt.timezone.utc)}  # EDT
    empty = build_universes(p, CAL[:1], sizes=(2,), rule=RULE)[2]
    assert empty.is_empty() and empty.columns == ["date", "sec_id", "source", "available_at"]


def test_write_universes_drops_stale_sidecars_before_writing(tmp_path):
    from alphalab.build.universe import write_universes

    class Lake:
        def __init__(self):
            self.puts = []

        def local_path(self, key):
            return tmp_path / key

        def put_file(self, local, key):
            assert not local.with_name(local.name + ".etag").exists()  # gone before the upload
            self.puts.append(key)

    d = tmp_path / "alphalab" / "universe" / "top1"
    d.mkdir(parents=True)
    for name in ("year=2015.parquet.etag", "year=2015.meta.json.etag"):
        (d / name).write_text("stale")
    u = build_universes(panel({1: (10.0, 1000)}), CAL, sizes=(1,), rule=RULE)
    lake = Lake()
    write_universes(u, lake, RULE, {}, years=range(2015, 2016))
    assert lake.puts == ["alphalab/universe/top1/year=2015.parquet", "alphalab/universe/top1/year=2015.meta.json"]


def _swap_panel(a_rank_feb: float):
    """sec 1 always top; sec 2 and 3 trade places: 2 > 3 in January, then ``a_rank_feb`` decides sec 3's level."""
    return panel(
        {
            1: (100.0, 1000),
            2: (lambda d: 10.0 if d < D(2015, 2, 2) else 1.0, 1000),
            3: (lambda d: 5.0 if d < D(2015, 2, 2) else 3.0, 1000),
            4: (lambda d: 1.0 if d < D(2015, 2, 2) else a_rank_feb, 1000),
        }
    )


def test_buffer_keeps_member_slipping_within_cap_and_drops_beyond():
    rule = UniverseRule(lookback=2, buffer=0.5)  # N=2 -> stay while rank <= 3
    # January: 1, 2 members. February: 2 drops to rank 3 (3 at 3.0 > 1.0 so order 1,3,2) -> stays
    p = _swap_panel(0.5)
    u = build_universes(p, CAL, sizes=(2,), rule=rule)[2]
    assert members(u, D(2015, 2, 2)) == {1, 2}  # sec 2 ranked 2nd, still a member (monthly: Feb rank uses Jan)
    assert members(u, D(2015, 3, 2)) == {1, 2, 3}  # Feb: 1, 3 top two; 2 was a member at rank 3 -> stays
    # without buffer sec 2 leaves
    u0 = build_universes(p, CAL, sizes=(2,), rule=UniverseRule(lookback=2))[2]
    assert members(u0, D(2015, 3, 2)) == {1, 3}


def test_buffer_drops_member_ranked_beyond_cap_and_does_not_admit_outsider():
    rule = UniverseRule(lookback=2, buffer=0.5)
    # Feb: 1 (100), 3 (3.0), 4 (2.0), 2 (1.0): sec 2 ranked 4th -> leaves; sec 4 ranked 3rd is not a member -> no entry
    p = _swap_panel(2.0)
    u = build_universes(p, CAL, sizes=(2,), rule=rule)[2]
    assert members(u, D(2015, 3, 2)) == {1, 3}


def test_buffer_zero_daily_matches_plain_ranking():
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 1e6, 1000)})
    a = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(lookback=1, rebalance="daily"))[1]
    b = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(lookback=1, rebalance="daily", buffer=0.0))[1]
    assert a.equals(b)
    assert a["date"].n_unique() == len(CAL) - 1


def test_daily_buffer_hysteresis():
    # sec 1 is rank 1 until sec 2 jumps (visible from 2/3); buffer 1.0 with N=1 keeps sec 1 (rank 2) a member
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 100.0, 1000), 3: (5.0, 1000)})
    rule = UniverseRule(lookback=1, rebalance="daily", buffer=1.0)  # N=1, cap 2
    u = build_universes(p, CAL, sizes=(1,), rule=rule)[1]
    assert members(u, D(2015, 2, 2)) == {1}
    assert members(u, D(2015, 2, 3)) == {1, 2}  # sec 2 ranked 1st on 2/2's data; sec 1 ranked 2nd stays
    # sec 1 ranked 2nd afterwards: previous member within cap -> stays
    assert members(u, D(2015, 2, 4)) == {1, 2}


def test_daily_window_prior_data_only_and_min_obs():
    rule = UniverseRule(lookback=4, rebalance="daily")  # needs 2 non-null sessions
    p = panel({1: (10.0, 1000), 2: (lambda d: 50.0 if d >= D(2015, 2, 3) else None, 1000)})
    u = build_universes(p, CAL, sizes=(2,), rule=rule)[2]
    assert members(u, D(2015, 2, 3)) == {1}  # sec 2 has no prior valid session
    assert members(u, D(2015, 2, 4)) == {1}  # one valid session (2/3) < 2
    assert members(u, D(2015, 2, 5)) == {1, 2}  # 2/3 and 2/4
    # score uses sessions [r-4, r-1] only: sec 2's jump on 2/2 is invisible to the 2/2 ranking
    p2 = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 1e6, 1000)})
    u2 = build_universes(p2, CAL, sizes=(1,), rule=UniverseRule(lookback=4, rebalance="daily"))[1]
    assert members(u2, D(2015, 2, 2)) == {1}
    assert members(u2, D(2015, 2, 3)) == {2}  # the 2/2 jump enters the window one session later


def _cap(p: pl.LazyFrame, caps: dict) -> pl.LazyFrame:
    """caps: sec_id -> cap (constant) or callable(date) -> cap."""
    expr = pl.lit(None, pl.Float64)
    for sec, c in caps.items():
        val = pl.col("date").map_elements(c, return_dtype=pl.Float64) if callable(c) else pl.lit(float(c))
        expr = pl.when(pl.col("sec_id") == sec).then(val).otherwise(expr)
    return p.with_columns(expr.alias("cap"))


def test_cap_adv_ranks_by_size_times_liquidity():
    # dollar volume 1:2:3, cap 30:20:1 -> cap * adv = 30, 40, 3: sec 2 first, sec 1 second, sec 3 last
    p = _cap(panel({1: (1.0, 1000), 2: (1.0, 2000), 3: (1.0, 3000)}), {1: 30.0, 2: 20.0, 3: 1.0})
    for rebalance in ("monthly", "daily"):
        rule = UniverseRule(metric="cap_adv", lookback=2, rebalance=rebalance)
        u = build_universes(p, CAL, sizes=(1, 2), rule=rule)
        assert members(u[1], D(2015, 2, 2)) == {2}, rebalance
        assert members(u[2], D(2015, 2, 2)) == {1, 2}, rebalance


def test_cap_adv_uses_previous_session_cap_and_needs_one():
    # sec 2's cap jumps on 2/2: invisible to the 2/2 ranking, visible on 2/3 (daily); a null cap does not rank
    p = _cap(panel({1: (1.0, 1000), 2: (1.0, 1000), 3: (1.0, 1e9)}),
             {1: 10.0, 2: lambda d: 1.0 if d < D(2015, 2, 2) else 1e3, 3: lambda d: None})
    u = build_universes(p, CAL, sizes=(1, 3), rule=UniverseRule(metric="cap_adv", lookback=2, rebalance="daily"))
    assert members(u[1], D(2015, 2, 2)) == {1}
    assert members(u[1], D(2015, 2, 3)) == {2}
    assert members(u[3], D(2015, 2, 3)) == {1, 2}  # sec 3 (no cap) never ranks despite its volume


def test_unknown_metric_raises():
    import pytest

    with pytest.raises(ValueError, match="metric"):
        build_universes(panel({1: (1.0, 1)}), CAL, sizes=(1,), rule=UniverseRule(metric="bogus"))


# ---- BRAIN-calibrated daily rule knobs (calibration batches 3-5): cap gate, per-size buffers, confirmation, stay
DAILY = dict(lookback=1, rebalance="daily")


def test_cap_gate_uses_previous_session_cap_without_hysteresis():
    # sec 1: tiny cap but the most liquid -> never ranks; sec 3's cap drops under the gate on 2/2 -> out from 2/3
    p = _cap(panel({1: (1.0, 1e6), 2: (1.0, 1000), 3: (1.0, 2000)}),
             {1: 100.0, 2: 200.0, 3: lambda d: 300.0 if d < D(2015, 2, 2) else 140.0})
    u = build_universes(p, CAL, sizes=(2,), rule=UniverseRule(**DAILY, cap_gate=150.0, buffer=1.0))[2]
    assert members(u, D(2015, 2, 2)) == {2, 3}
    assert members(u, D(2015, 2, 3)) == {2}  # the stay-in buffer does not keep a name under the gate


def test_size_buffers_override_the_default_buffer():
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 100.0, 1000), 3: (5.0, 1000)})
    rule = UniverseRule(**DAILY, buffer=0.0, size_buffers=((1, 1.0),))  # N=1 keeps rank 2; N=2 has no buffer
    u = build_universes(p, CAL, sizes=(1, 2), rule=rule)
    assert members(u[1], D(2015, 2, 4)) == {1, 2}  # sec 1 slipped to rank 2, inside N=1's cap of 2
    assert members(u[2], D(2015, 2, 4)) == {1, 2}


def test_confirm_needs_consecutive_qualifying_sessions():
    # sec 2 ranks 1st from the 2/3 ranking on; with confirm=3 it enters on its third qualifying session (2/5)
    p = panel({1: (10.0, 1000), 2: (lambda d: 1.0 if d < D(2015, 2, 2) else 100.0, 1000)})
    u = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(**DAILY, buffer=1.0, confirm=3))[1]
    assert members(u, D(2015, 2, 3)) == {1} and members(u, D(2015, 2, 4)) == {1}
    assert members(u, D(2015, 2, 5)) == {1, 2}


def test_min_stay_keeps_a_new_member_for_its_first_sessions():
    # sec 2 is liquid on 2/2 only: it ranks 1st on 2/3, then falls back; min_stay=3 keeps it 2/3, 2/4, 2/5
    p = panel({1: (10.0, 1000), 2: (lambda d: 1e6 if d == D(2015, 2, 2) else 1.0, 1000)})
    u = build_universes(p, CAL, sizes=(1,), rule=UniverseRule(**DAILY, min_stay=3))[1]
    assert members(u, D(2015, 2, 3)) == {2}
    assert members(u, D(2015, 2, 5)) == {1, 2}
    assert members(u, D(2015, 2, 6)) == {1}


def test_require_close_skips_a_session_but_keeps_the_membership_state():
    # sec 2 has no close on 2/4: not a member that day, back on 2/5 without a new confirmation
    p = panel({1: (10.0, 1000), 2: (lambda d: None if d == D(2015, 2, 4) else 20.0, 1000)})
    rule = UniverseRule(lookback=4, rebalance="daily", confirm=3, require_close=True)
    u = build_universes(p, CAL, sizes=(2,), rule=rule)[2]
    assert members(u, D(2015, 2, 3)) == {1, 2}
    assert members(u, D(2015, 2, 4)) == {1}
    assert members(u, D(2015, 2, 5)) == {1, 2}


def test_daily_only_knobs_raise_on_other_rebalances():
    import pytest

    for kw in ({"cap_gate": 150.0}, {"confirm": 2}, {"min_stay": 5}, {"require_close": True}):
        with pytest.raises(ValueError, match="daily"):
            build_universes(panel({1: (1.0, 1)}), CAL, sizes=(1,), rule=UniverseRule(**kw))


def test_rule_meta_lists_new_knobs_only_when_set():
    from alphalab.build.universe import rule_meta

    base = rule_meta(UniverseRule())
    assert set(base) == {"metric", "lookback", "rebalance", "eligible_subtypes", "buffer"}  # old files stay valid
    m = rule_meta(UniverseRule(rebalance="daily", cap_gate=150.0, size_buffers=((3000, 0.05),), confirm=3))
    assert m["cap_gate"] == 150.0 and m["size_buffers"] == [[3000, 0.05]] and m["confirm"] == 3
    assert "min_stay" not in m and "require_close" not in m


# ---- TOPSP500: CRSP S&P 500 membership intervals (inclusive ends) -> daily membership through coverage_end
COVER = D(2015, 3, 13)


def _intervals(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"permno": pl.Int32, "mbrstartdt": pl.Date, "mbrenddt": pl.Date}, orient="row")


def _id_map(rows) -> pl.DataFrame:
    """rows: (permno, sec_id, valid_from, valid_to); valid_to None = open."""
    return pl.DataFrame(
        [(sec, "permno", str(p), lo, hi) for p, sec, lo, hi in rows],
        schema={"sec_id": pl.Int64, "id_type": pl.String, "id_value": pl.String, "valid_from": pl.Date,
                "valid_to": pl.Date},
        orient="row",
    )


SP_INTERVALS = _intervals([
    (101, D(2015, 1, 5), D(2015, 2, 10)),  # removed: last member session 2/10
    (102, D(2015, 2, 11), COVER),  # its replacement, effective 2/11; still a member at the coverage end
    (103, D(2010, 1, 4), None),  # open end: a member through the coverage end, never after
    (104, D(2000, 1, 3), D(2005, 6, 30)),  # before the calendar: no rows
    (105, D(2015, 1, 3), D(2015, 1, 31)),  # Saturday start and end: first session 1/5, last 1/30
    (106, D(2015, 1, 5), D(2015, 1, 9)),  # no sec_id: dropped and counted
    (107, D(2014, 12, 1), COVER),  # permno maps to sec 7 through January, then to sec 8
])
SP_IDS = _id_map([(101, 1, D(2000, 1, 1), None), (102, 2, D(2000, 1, 1), None), (103, 3, D(2000, 1, 1), None),
                  (104, 4, D(2000, 1, 1), None), (105, 5, D(2000, 1, 1), None),
                  (107, 7, D(2000, 1, 1), D(2015, 1, 31)), (107, 8, D(2015, 2, 1), None)])


def test_sp500_keeps_effective_additions_and_removals():
    from alphalab.build.universe import build_sp500

    u, unmapped = build_sp500(SP_INTERVALS, SP_IDS, CAL, COVER)
    assert members(u, D(2015, 1, 2)) == {3, 7}  # the session before 101's addition
    assert members(u, D(2015, 1, 5)) == {1, 3, 5, 7}  # 101 and 105 (Saturday start) enter; 106 has no sec_id
    assert members(u, D(2015, 1, 30)) == {1, 3, 5, 7}  # 105's last session (its end is a Saturday)
    assert members(u, D(2015, 2, 2)) == {1, 3, 8}  # 105 gone; 107 now maps to sec 8
    assert members(u, D(2015, 2, 10)) == {1, 3, 8}  # 101's end date is a member session
    assert members(u, D(2015, 2, 11)) == {2, 3, 8}  # replaced by 102 on its effective date: same count
    assert members(u, COVER) == {2, 3, 8}
    assert u.filter(pl.col("date") > COVER).is_empty()  # nothing past the coverage end, open end included
    assert 4 not in set(u["sec_id"])
    assert unmapped == 5  # 106's five sessions 1/5-1/9


def test_sp500_retained_member_and_non_member():
    from alphalab.build.universe import build_sp500

    u, _ = build_sp500(SP_INTERVALS, SP_IDS, CAL, COVER)
    covered = [d for d in CAL if d <= COVER]
    assert all(3 in members(u, d) for d in covered)  # 103 is retained on every covered session
    assert not any(4 in members(u, d) or 6 in members(u, d) for d in covered)  # 104 left in 2005; no sec 6


def test_sp500_schema_and_available_at():
    from alphalab.build.universe import build_sp500

    u, _ = build_sp500(SP_INTERVALS, SP_IDS, CAL, COVER)
    assert u.schema == pl.Schema({"date": pl.Date, "sec_id": pl.Int64, "source": pl.String,
                                  "available_at": pl.Datetime("us", "UTC")})
    assert set(u["source"]) == {"crsp_dsp500list_v2"}
    row = u.filter((pl.col("date") == D(2015, 2, 11)) & (pl.col("sec_id") == 2))
    assert row["available_at"].item() == dt.datetime(2015, 2, 11, 5, tzinfo=dt.timezone.utc)  # 00:00 EST
    assert u.select("date", "sec_id").is_unique().all()


def test_sp500_rejects_inverted_intervals():
    import pytest

    from alphalab.build.universe import build_sp500

    with pytest.raises(ValueError, match="end before"):
        build_sp500(_intervals([(101, D(2015, 2, 1), D(2015, 1, 1))]), SP_IDS, CAL, COVER)


class _Lake:
    """LakeClient stand-in over ``root`` (local mirror = S3)."""

    def __init__(self, root, status):
        self.root, self.status, self.puts = root, status, []

    def read_json(self, key):
        return self.status

    def local_path(self, key):
        return self.root / key

    def mirror(self, key):
        return self.root / key

    def put_file(self, local, key):
        self.puts.append(key)


def _sp500_lake(tmp_path, cal=CAL, **status):
    from tests.unit.sim.conftest import put_universe

    key = "alphalab/backfills/crsp/dsp500list_v2/crsp/dsp500list_v2.parquet"
    for rel, df in ((key, SP_INTERVALS), ("alphalab/master/id_map.parquet", SP_IDS),
                    ("alphalab/master/calendar.parquet", pl.DataFrame({"date": cal}))):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(tmp_path / rel)
    put_universe(tmp_path / "alphalab", "top3000", [(d, s) for d in cal for s in range(1, 9)])
    st = {"outcome": "published", "primary_key": key, "latest_covered_date": COVER.isoformat(),
          "latest_is_lower_bound": False, **status}
    return _Lake(tmp_path, st)


def test_build_sp500_universe_writes_a_mask_the_store_serves_through_coverage(tmp_path):
    import json

    import pytest

    from alphalab.build.universe import build_sp500_universe
    from alphalab.sim.store import FeatureStore

    lake = _sp500_lake(tmp_path)
    _, paths = build_sp500_universe(lake, years=range(2014, 2016))
    assert [p.name for p in paths] == ["year=2014.parquet", "year=2015.parquet"]
    assert lake.puts[:2] == ["alphalab/universe/topsp500/year=2014.parquet",
                             "alphalab/universe/topsp500/year=2014.meta.json"]
    meta = json.loads((tmp_path / "alphalab/universe/topsp500/year=2015.meta.json").read_text())
    assert meta["coverage_end"] == "2015-03-13" and meta["unmapped_member_sessions"] == 5 and "rule" not in meta

    store = FeatureStore(tmp_path / "alphalab")
    m = store.universe("TOPSP500", D(2015, 2, 10), D(2015, 2, 11), rule=RULE)  # not a ranked universe: no rule check
    assert [c for c in m.columns[1:] if m[c].to_list() == [True, True]] == ["3", "8"]
    assert m["1"].to_list() == [True, False] and m["2"].to_list() == [False, True]
    assert store.universe("TOPSP500", D(2015, 3, 2), COVER)["8"].all()
    with pytest.raises(ValueError, match=r"TOPSP500.*2015-03-16.*through 2015-03-13"):
        store.universe("TOPSP500", D(2015, 3, 2), D(2015, 3, 16))


def test_build_sp500_universe_clamps_the_recorded_coverage_to_the_calendar(tmp_path):
    import json

    from alphalab.build.universe import build_sp500_universe
    from alphalab.sim.store import FeatureStore

    last = D(2015, 3, 6)  # the calendar stops before the archive's last covered date
    lake = _sp500_lake(tmp_path, cal=[d for d in CAL if d <= last])
    members, _ = build_sp500_universe(lake, years=range(2014, 2016))
    meta = json.loads((tmp_path / "alphalab/universe/topsp500/year=2015.meta.json").read_text())
    assert meta["coverage_end"] == last.isoformat() and members["date"].max() == last
    assert FeatureStore(tmp_path / "alphalab").universe("TOPSP500", D(2015, 3, 2), last)["3"].all()


def test_build_sp500_universe_needs_a_published_archive(tmp_path):
    import pytest

    from alphalab.build.universe import build_sp500_universe

    for status in ({"outcome": "unavailable"}, {"latest_covered_date": None}, {"latest_is_lower_bound": True},
                   {"primary_key": None}):
        with pytest.raises(ValueError):
            build_sp500_universe(_sp500_lake(tmp_path, **status))
