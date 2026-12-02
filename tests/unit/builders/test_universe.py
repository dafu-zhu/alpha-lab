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
    assert rule_meta(r) == {"metric": "cap", "lookback": 20, "rebalance": "monthly", "eligible_subtypes": ["COM", "ETF"]}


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
