"""Private writers refuse redirected destinations before creating or changing anything."""

import os
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from alphalab.brain.journal.db import init_db
from alphalab.brain.pool.registry import Pool
from alphalab.build import (
    equity_daily, estimates, features_fnd2, features_option8, features_pv1, fundamentals_pit, master, universe,
)
from alphalab.fields.validate import score_batch
from alphalab.lake.client import KeyInfo, LakeClient
from alphalab.search import report
from alphalab.search.providers import CodexCli
from alphalab.search.run_state import RunState
from alphalab.sim import alpha101, calibrate
from alphalab.sim.settings import Conventions, SimSettings
from tests.unit.brain.pool.test_registry import _add
from tests.unit.search.test_run_state import _config


DAY = date(2024, 1, 2)
FRAME = pl.DataFrame({"date": [DAY], "sec_id": [1]})
KEY = "alphalab/test.parquet"


def _link(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        pytest.skip(f"cannot create a symbolic link: {exc}")


def _tree(root: Path) -> dict:
    def contents(path):
        if path.is_symlink():
            return os.readlink(path)
        if path.is_file():
            return path.read_bytes()
        return None

    # Directory timestamps also catch a temporary file that was created and removed.
    return {p.relative_to(root): (p.lstat().st_mtime_ns, contents(p)) for p in (root, *root.rglob("*"))}


def _lake(patch, root: Path) -> LakeClient:
    patch.setattr("alphalab.lake.client.boto3.Session", Mock())
    return LakeClient(mirror_root=root)


def _checkout(root: Path, worktree: bool, depth: int) -> Path:
    repo = root / "checkout"
    repo.mkdir()
    if worktree:
        (repo / ".git").write_text("gitdir: ../synthetic-metadata\n", encoding="utf-8")
    else:
        (repo / ".git").mkdir()
    target = repo.joinpath(*["nested"] * depth)
    target.mkdir(parents=True, exist_ok=True)
    (target / "existing.txt").write_bytes(b"synthetic sentinel")
    return target


@pytest.mark.parametrize("writer", [
    "run", "pool", "journal", "report", "mirror", "calibration report", "calibration checkpoint",
    "field score report", "field probe batch", "baseline report", "feature matrix", "equity panel",
    "master tables", "universe membership", "fundamentals parts", "fundamentals publication", "fundamentals facts",
    "fundamentals staging", "estimates", "calibration universe copy", "calibration checkpoint append",
])
@pytest.mark.parametrize("linked", [False, True], ids=["direct", "link"])
@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(worktree=st.booleans(), depth=st.integers(min_value=0, max_value=3))
def test_private_writer_refuses_a_checkout(tmp_path, writer, linked, worktree, depth):
    with tempfile.TemporaryDirectory(dir=tmp_path) as area, pytest.MonkeyPatch.context() as patch:
        root = Path(area)
        target = _checkout(root, worktree, depth)
        folder = target
        if linked:
            folder = root / "alias"
            _link(folder, target)

        lake = _lake(patch, folder)
        patch.setenv("ALPHALAB_CALIB_DIR", str(folder))
        parts = root / "parts"
        (parts / "table=q" / f"year={DAY.year}").mkdir(parents=True)
        before = _tree(root)

        # A mirror lookup is enough for writers that only write final files. No S3 or SDK access.
        from alphalab.cli import _run_subcommand

        def build_estimates():
            patch.setattr(lake, "mirror", lake.local_path)
            patch.setattr(estimates.pl, "scan_parquet", Mock())
            patch.setattr(estimates.pl, "read_parquet", lambda path: FRAME)
            patch.setattr(estimates, "_year_span", lambda *args: (DAY.year, DAY.year))
            return estimates.build_estimates_lake(lake, [next(iter(estimates.TABLES))])

        writers = {
            "run": lambda: RunState.open(_config(), folder),
            "pool": lambda: Pool(folder),
            "journal": lambda: init_db(folder / "journal.db"),
            "report": lambda: report.write(folder, {}),
            "mirror": lambda: lake.mirror("alphalab/"),
            "calibration report": lambda: calibrate.finish([], {}, dry_run=False,
                conventions_path=root / "conventions.yaml", client=lake, report_key="report.md", meta={}),
            "calibration checkpoint": lambda: calibrate.open_run_file(folder, "smoke", resume=True),
            "field score report": lambda: score_batch(pl.DataFrame(), {}, Mock(), root / "map.yaml",
                folder / "scores.csv"),
            "field probe batch": lambda: _run_subcommand(["fields", "probes"]),
            "baseline report": lambda: alpha101.run_baseline(Mock(), Conventions(), settings=SimSettings(),
                ids=[], client=lake),
            "feature matrix": lambda: features_pv1._write(FRAME, "synthetic", folder, DAY.year, {}),
            "equity panel": lambda: equity_daily.build_equity_daily(lake, folder, range(DAY.year, DAY.year + 1)),
            "master tables": lambda: master.build_master(lake, folder),
            "universe membership": lambda: universe._write_years({"test": (FRAME, {})}, lake, [DAY.year]),
            "fundamentals parts": lambda: fundamentals_pit._write_parts(
                FRAME.with_columns(pl.lit("q").alias("table"), pl.lit(DAY).alias("valid_from")), folder, "slice"),
            "fundamentals publication": lambda: fundamentals_pit._publish_parts(parts, lake, {}, {"q": []}),
            "fundamentals facts": lambda: features_fnd2.build_features_fnd2(lake),
            "fundamentals staging": lambda: fundamentals_pit.build_fundamentals(lake, {}),
            "estimates": build_estimates,
            "calibration universe copy": lambda: calibrate.write_rule_universes(root, [], [], folder),
            "calibration checkpoint append": lambda: calibrate._checkpoint(
                folder / "checkpoint.jsonl", Conventions(), []),
        }

        with pytest.raises(ValueError, match="inside the git checkout"):
            writers[writer]()
        assert _tree(root) == before
        assert lake._s3.mock_calls == []


@pytest.mark.parametrize("writer", ["run backup", "pool backup", "read-only pool", "provider", "options skew"])
@pytest.mark.parametrize("source", ["TMPDIR", "TEMP", "cached"])
@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(worktree=st.booleans(), depth=st.integers(min_value=0, max_value=3), linked=st.booleans())
def test_private_staging_refuses_an_unsafe_temporary_folder(tmp_path, writer, source, worktree, depth, linked):
    with tempfile.TemporaryDirectory(dir=tmp_path) as area, pytest.MonkeyPatch.context() as patch:
        root = Path(area)
        folder = _checkout(root, worktree, depth)
        if linked:
            alias = root / "alias"
            _link(alias, folder)
            folder = alias
        state = RunState.open(_config(), root / "runs")
        pool = Pool(root / "pool")
        client = Mock()
        provider = CodexCli(runner=Mock())
        option_client = Mock()
        option_client.list_keys.side_effect = [[KeyInfo("option.parquet", 1, "tag")],
                                               [KeyInfo("spot.parquet", 1, "tag")]]
        # Temp folders must be checked before any provider process or option input is opened.
        option_client.get_bytes.side_effect = AssertionError("opened unneeded option input")
        for setting in ("TMPDIR", "TEMP", "TMP"):
            patch.delenv(setting, raising=False)
        patch.setattr(tempfile, "tempdir", str(folder) if source == "cached" else None)
        if source != "cached":
            patch.setenv(source, str(folder))
        before = _tree(root)

        writers = {
            "run backup": lambda: state.backup(client),
            "pool backup": lambda: pool.backup(client),
            "read-only pool": lambda: Pool(pool.root, readonly=True),
            "provider": lambda: provider.generate(Mock()),
            "options skew": lambda: features_option8.skew_year(option_client, DAY.year, FRAME),
        }
        with pytest.raises(ValueError, match="inside the git checkout"):
            writers[writer]()
        assert _tree(root) == before
        assert client.mock_calls == []
        provider.runner.assert_not_called()


@pytest.mark.parametrize("destination", ["data", "sidecar", "lock", "key directory"])
@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(worktree=st.booleans(), depth=st.integers(min_value=0, max_value=3))
def test_mirror_checks_all_listed_destinations_before_changing_the_cache(tmp_path, destination, worktree, depth):
    with tempfile.TemporaryDirectory(dir=tmp_path) as area, pytest.MonkeyPatch.context() as patch:
        root = Path(area)
        target = _checkout(root, worktree, depth)
        lake = _lake(patch, root / "mirror")
        lake.mirror_root.mkdir()
        dest = lake.mirror_root / KEY
        if destination == "key directory":
            _link(dest.parent, target)
        else:
            dest.parent.mkdir()
            link = {
                "data": dest,
                "sidecar": dest.with_suffix(".parquet.etag"),
                "lock": lake.mirror_root / ".mirror.lock",
            }[destination]
            _link(link, target / "existing.txt")
        stale = lake.mirror_root / "stale.parquet"
        stale.write_bytes(b"old")
        stale.with_suffix(".parquet.etag").write_text("old-tag")
        patch.setattr(lake, "list_keys", lambda prefix: [KeyInfo("first.parquet", 1, "first"), KeyInfo(KEY, 1, "tag")])
        before = _tree(root)
        with pytest.raises(ValueError, match="inside the git checkout"):
            lake.mirror("")
        assert _tree(root) == before
        lake._s3.get_object.assert_not_called()


@pytest.mark.parametrize("writer", ["run sidecar", "pool pnl", "report file", "lake upload", "lake put bytes"])
@settings(max_examples=4, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(worktree=st.booleans(), depth=st.integers(min_value=0, max_value=3))
def test_private_writers_check_links_at_the_file_level(tmp_path, writer, worktree, depth):
    with tempfile.TemporaryDirectory(dir=tmp_path) as area, pytest.MonkeyPatch.context() as patch:
        root = Path(area)
        target = _checkout(root, worktree, depth) / "existing.txt"
        pool = Pool(root / "pool")
        state = RunState.open(_config(), root / "runs")
        lake = _lake(patch, root / "mirror")
        mirror_file = lake.local_path(KEY)
        mirror_file.parent.mkdir(parents=True)
        mirror_file.write_bytes(b"synthetic")
        links = {
            "run sidecar": state.path.with_suffix(".db-wal"),
            "pool pnl": pool.root / "pnl" / "P000001_OS.parquet",
            "report file": root / report.MARKDOWN,
            "lake upload": mirror_file.with_suffix(".parquet.etag"),
            "lake put bytes": mirror_file.with_suffix(".parquet.etag"),
        }
        _link(links[writer], target)
        before = _tree(root)
        writers = {
            "run sidecar": lambda: state.save_record("synthetic", {"value": 1}),
            "pool pnl": lambda: _add(pool),
            "report file": lambda: report.write(root, {}),
            "lake upload": lambda: lake.put_file(mirror_file, KEY),
            "lake put bytes": lambda: lake.put_bytes(b"synthetic", KEY),
        }
        with pytest.raises(ValueError, match="inside the git checkout"):
            writers[writer]()
        assert _tree(root) == before
        assert lake._s3.mock_calls == []
