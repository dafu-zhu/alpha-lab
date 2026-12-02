"""Alpha101 library (configs/alpha101_brain.yaml) and the baseline runner on a synthetic store."""

import ast
import hashlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from alphalab.dsl import compute, operators
from alphalab.sim import alpha101
from alphalab.sim.alpha101 import baseline_settings, load_library, run_baseline
from alphalab.sim.engine import simulate
from alphalab.sim.expr import prepare, referenced_fields, unsupported_operators
from alphalab.sim.metrics import metrics
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore
from tests.unit.sim.calib_expressions import CALIB_EXPRESSIONS
from tests.unit.sim.conftest import put_matrix, put_universe, write_calendar

IDS = [f"A{i:03d}" for i in range(1, 102)]
FIELDS = {"open", "high", "low", "close", "volume", "vwap", "returns", "adv20", "cap", "sector", "industry",
          "subindustry"}  # every input Alpha101 needs (adv{d} != 20 is ts_mean(volume, d))
COLUMNS = ["id", "ok", "error", "sharpe", "turnover", "fitness", "returns", "drawdown", "seconds", "pnl_sha1"]


@pytest.fixture(scope="module")
def lib() -> dict[str, str]:
    return load_library()


def _names(expr: str) -> tuple[set[str], set[str]]:
    """(variables read, local names assigned) of a prepared expression."""
    tree = ast.parse(prepare(expr), mode="exec")
    funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            and id(n) not in funcs}
    assigned = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return read, assigned


# --- library content ---


def test_library_has_101_ids(lib):
    assert list(lib) == IDS
    assert all(isinstance(v, str) and v.strip() for v in lib.values())


def test_all_parse(lib):
    bad = {}
    for aid, expr in lib.items():
        try:
            read, assigned = _names(expr)
        except SyntaxError as e:
            bad[aid] = f"syntax: {e}"
            continue
        if read - FIELDS - assigned:
            bad[aid] = f"unknown names {sorted(read - FIELDS - assigned)}"
    assert bad == {}


def test_no_unsupported_operators(lib):
    allowed = set(operators.__all__)  # unsupported_operators also accepts BRAIN names mapped by BRAIN_TO_LOCAL
    assert {aid: ops for aid, e in lib.items() if (ops := unsupported_operators(e, allowed))} == {}


def test_calibrated_ids_verbatim(lib):
    assert {aid: lib[aid] for aid in CALIB_EXPRESSIONS} == CALIB_EXPRESSIONS


def test_ts_windows_are_integers(lib):
    """Every constant lookback (last argument of a ts_* call) is an integer literal, as BRAIN requires."""
    bad = []
    for aid, expr in lib.items():
        for n in ast.walk(ast.parse(prepare(expr), mode="exec")):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id.startswith("ts_"):
                w = n.args[-1]
                if isinstance(w, ast.Constant) and not (isinstance(w.value, int) and w.value >= 1):
                    bad.append((aid, n.func.id, w.value))
    assert bad == []


def test_paper_floor_windows(lib):
    """Fractional windows are floored (paper, A.2: "non-integer number of days d is converted to floor(d)")."""
    assert lib["A058"] == CALIB_EXPRESSIONS["A058"]  # paper: 3.92795, 7.89291, 5.50322 -> 3, 7, 5
    assert lib["A084"] == "signed_power(ts_rank(vwap - ts_max(vwap, 15), 20), ts_delta(close, 4))"  # 4.96796 -> 4


@pytest.fixture(scope="module")
def panel() -> dict[str, pl.DataFrame]:
    n, k = 330, 12  # longest lookback: A048's 250-day ts_corr / ts_sum
    rng = np.random.default_rng(11)
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(n)]

    def wide(a, dtype=pl.Float64):
        return pl.DataFrame({"date": dates, **{str(j): pl.Series(a[:, j], dtype=dtype) for j in range(k)}})

    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, k)), axis=0))
    open_ = close * rng.uniform(0.98, 1.02, (n, k))
    high = np.maximum(close, open_) * rng.uniform(1.0, 1.03, (n, k))
    low = np.minimum(close, open_) * rng.uniform(0.97, 1.0, (n, k))
    volume = rng.uniform(1e5, 1e6, (n, k))
    return {
        "open": wide(open_), "close": wide(close), "high": wide(high), "low": wide(low),
        "vwap": wide((high + low + close) / 3), "volume": wide(volume),
        "adv20": wide(pl.DataFrame(volume).select(pl.all().rolling_mean(20, min_samples=1)).to_numpy()),
        "returns": wide(np.vstack([np.full((1, k), np.nan), close[1:] / close[:-1] - 1])),
        "cap": wide(close * 1e7),
        "sector": wide(np.tile(np.arange(k) % 3, (n, 1)), pl.Int64),
        "industry": wide(np.tile(np.arange(k) % 4, (n, 1)), pl.Int64),
        "subindustry": wide(np.tile(np.arange(k) % 6, (n, 1)), pl.Int64),
    }


@pytest.mark.parametrize("aid", IDS)
def test_all_evaluate_on_synthetic_panel(lib, panel, aid):
    expr = lib[aid]
    out = compute(prepare(expr), **{f: panel[f] for f in referenced_fields(expr, FIELDS)})
    assert out.columns == ["date", *map(str, range(12))] and out.height == 330
    assert np.isfinite(out.drop("date").to_numpy()[-30:]).any()


@pytest.mark.parametrize("aid", ["A064", "A074", "A077", "A079", "A086"])
def test_vwap_alphas_all_null_without_vwap(lib, panel, aid):
    """These read vwap in only one branch of a comparison or min(): with vwap all-null the whole alpha is null."""
    expr = lib[aid]
    data = {**panel, "vwap": panel["vwap"].with_columns(pl.exclude("date").cast(pl.Float64) * None)}
    out = compute(prepare(expr), **{f: data[f] for f in referenced_fields(expr, FIELDS)})
    assert not np.isfinite(out.drop("date").to_numpy()).any()


# --- baseline runner ---


SECS = (1, 2, 3, 4)
SESSIONS = [d for d in (date(2019, 1, 2) + timedelta(days=i) for i in range(60)) if d.weekday() < 5]
CONV = Conventions(excluded_windows=())
SETTINGS = SimSettings(startDate="2019-01-15", endDate="2019-03-15")


class FakeLake:
    def __init__(self, root: Path):
        self.root, self.puts = root, []

    def local_path(self, key: str) -> Path:
        return self.root / key

    def put_file(self, local: Path, key: str) -> None:
        self.puts.append((Path(local), key))


@pytest.fixture
def store(tmp_path) -> FeatureStore:
    """Prices without vwap: A005 (reads vwap) cannot run; A012 and A101 can."""
    rng = np.random.default_rng(3)
    n = len(SESSIONS)
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, 4)), axis=0))
    open_ = close * rng.uniform(0.98, 1.02, (n, 4))
    mats = {
        "close": close, "open": open_, "high": np.maximum(close, open_) * 1.01,
        "low": np.minimum(close, open_) * 0.99, "volume": rng.uniform(1e5, 1e6, (n, 4)),
        "returns": np.vstack([np.zeros((1, 4)), close[1:] / close[:-1] - 1]),
    }
    root = tmp_path / "alphalab"
    write_calendar(root, SESSIONS)
    for name, m in mats.items():
        put_matrix(root, name, SESSIONS, m.tolist(), SECS)
    put_universe(root, "top3000", [(d, s) for d in SESSIONS for s in SECS])
    return FeatureStore(root)


def _sha1(res) -> str:
    return hashlib.sha1(np.ascontiguousarray(res.pnl["pnl"].to_numpy(), dtype="<f8").tobytes()).hexdigest()


def test_baseline_settings_span_2010_to_last_session(store):
    assert baseline_settings(store) == SimSettings(startDate="2010-01-04", endDate=SESSIONS[-1].isoformat())


def test_run_baseline_rows_metrics_and_report(store, tmp_path, lib):
    lake = FakeLake(tmp_path / "lake")
    df = run_baseline(store, CONV, SETTINGS, ids=["A012", "A005", "A101"], client=lake, tag="smoke", upload=False)
    assert df.columns == COLUMNS and df["id"].to_list() == ["A012", "A005", "A101"]
    assert df["ok"].to_list() == [True, False, True]
    bad = df.row(1, named=True)
    assert "vwap" in bad["error"] and bad["sharpe"] is None and bad["pnl_sha1"] is None
    for aid in ("A012", "A101"):
        row = df.filter(pl.col("id") == aid).row(0, named=True)
        res = simulate(lib[aid], SETTINGS, store, CONV)
        m = metrics(res)
        assert row["error"] is None and row["seconds"] >= 0
        assert [row[c] for c in ("sharpe", "turnover", "fitness", "returns", "drawdown")] == pytest.approx(
            [m.sharpe, m.turnover, m.fitness, m.returns, m.drawdown])
        assert row["pnl_sha1"] == _sha1(res)
    assert df["pnl_sha1"][0] != df["pnl_sha1"][2]

    key = f"alphalab/reports/alpha101_baseline_{date.today().isoformat()}_smoke.parquet"
    assert pl.read_parquet(lake.local_path(key)).equals(df)
    assert lake.puts == []  # upload=False

    again = run_baseline(store, CONV, SETTINGS, ids=["A012", "A005", "A101"], client=lake, tag="smoke")
    assert again["pnl_sha1"].to_list() == df["pnl_sha1"].to_list()  # deterministic
    assert lake.puts == [(lake.local_path(key), key)]


def test_run_baseline_defaults_to_all_ids_and_untagged_key(store, tmp_path, monkeypatch):
    monkeypatch.setattr(alpha101, "load_library", lambda path=None: {"A001": "close", "A002": "-close"})
    lake = FakeLake(tmp_path / "lake")
    df = run_baseline(store, CONV, SETTINGS, client=lake)
    assert df["id"].to_list() == ["A001", "A002"] and df["ok"].all()
    key = f"alphalab/reports/alpha101_baseline_{date.today().isoformat()}.parquet"
    assert lake.puts == [(lake.local_path(key), key)]


@pytest.mark.parametrize("drop, code", [(None, 0), ("volume", 1)])
def test_run_smoke_exit_code(store, tmp_path, capsys, drop, code):
    if drop:
        for p in (store.root / "features" / drop).iterdir():
            p.unlink()
        (store.root / "features" / drop).rmdir()  # A012 reads volume -> error -> exit 1
    lake = FakeLake(tmp_path / "lake")
    assert alpha101.run(smoke=True, client=lake, store=FeatureStore(store.root), conv=CONV) == code
    out = capsys.readouterr().out
    assert "3 alphas" in out and f"{3 - code}/3 ok" in out and "_smoke.parquet" in out
    assert lake.puts == []
    assert pl.read_parquet(next((lake.root / "alphalab" / "reports").glob("*_smoke.parquet")))["id"].to_list() == [
        "A001", "A012", "A101"]


def test_cli_sim_alpha101_args():
    from alphalab import cli

    args = cli._build_parser().parse_args(["sim", "alpha101", "--smoke"])
    assert args.smoke is True and args.handler is cli.SUBCOMMANDS["sim"]["alpha101"][1]
    assert cli._build_parser().parse_args(["sim", "alpha101"]).smoke is False
