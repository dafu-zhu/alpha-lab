"""Unit tests for the S3 lake client (boto3 stubbed)."""

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from alphalab.lake import client as lake_client
from alphalab.lake.client import InputChanged, KeyInfo, LakeClient, LakeMirrorIncomplete, LakeWriteError, mirror_etag
from alphalab.sim.store import FeatureStore
from tests.unit.sim.conftest import FakeLake


@pytest.fixture
def s3(mocker):
    stub = MagicMock()
    mocker.patch("alphalab.lake.client.boto3.Session").return_value.client.return_value = stub
    return stub


@pytest.fixture
def lake(s3, tmp_path):
    return LakeClient(bucket="b", profile="p", endpoint="http://e", mirror_root=tmp_path)


def test_put_outside_alphalab_raises(lake, s3, tmp_path):
    p = tmp_path / "x.parquet"
    p.write_bytes(b"x")
    with pytest.raises(LakeWriteError):
        lake.put_file(p, "data/x.parquet")
    with pytest.raises(LakeWriteError):
        lake.put_bytes(b"x", "data/x.parquet")
    s3.upload_file.assert_not_called()
    s3.put_object.assert_not_called()
    lake.put_file(p, "alphalab/x.parquet")
    s3.upload_file.assert_called_once()
    lake.put_bytes(b"x", "alphalab/y.json")
    s3.put_object.assert_called_once()


def test_list_keys_paginates(lake, s3):
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "a/1", "Size": 1, "ETag": '"e1"'}, {"Key": "a/2", "Size": 2, "ETag": '"e2"'}]},
        {"Contents": [{"Key": "a/3", "Size": 3, "ETag": '"e3"'}]},
    ]
    keys = lake.list_keys("a/")
    assert keys == [KeyInfo("a/1", 1, "e1"), KeyInfo("a/2", 2, "e2"), KeyInfo("a/3", 3, "e3")]


def test_mirror_skips_unchanged(lake, s3, tmp_path):
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [
            {"Key": "a/1.parquet", "Size": 1, "ETag": '"e1"'},
            {"Key": "a/skip.txt", "Size": 1, "ETag": '"e2"'},
        ]},
    ]

    s3.get_object.side_effect = lambda **kwargs: {"Body": BytesIO(b"d")}
    out = lake.mirror("a/")
    assert out == tmp_path / "a"
    assert (tmp_path / "a" / "1.parquet").exists()
    assert not (tmp_path / "a" / "skip.txt").exists()
    s3.get_object.assert_called_once_with(Bucket="b", Key="a/1.parquet", IfMatch='"e1"')
    lake.mirror("a/")
    assert s3.get_object.call_count == 1
    s3.get_paginator.return_value.paginate.return_value[0]["Contents"][0]["ETag"] = '"e9"'
    lake.mirror("a/")
    assert s3.get_object.call_count == 2
    s3.get_object.assert_called_with(Bucket="b", Key="a/1.parquet", IfMatch='"e9"')


def test_mirror_redownloads_on_size_mismatch(lake, s3, tmp_path):
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "a/1.parquet", "Size": 5, "ETag": '"e1"'}]},
    ]

    s3.get_object.side_effect = lambda **kwargs: {"Body": BytesIO(b"d")}
    lake.mirror("a/")
    lake.mirror("a/")
    assert s3.get_object.call_count == 2


def test_mirror_rejects_traversal(lake, s3):
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "a/../../evil.json", "Size": 1, "ETag": '"e"'}]},
    ]
    with pytest.raises(ValueError):
        lake.mirror("a/")
    s3.get_object.assert_not_called()


@pytest.mark.parametrize(
    "key",
    ["alphalab/../data/x", "alphalab//x", "/alphalab/x", "alphalab_x/y", "alphalab/a/../../b"],
)
def test_put_rejects_bypass_keys(lake, s3, tmp_path, key):
    p = tmp_path / "x"
    p.write_bytes(b"x")
    with pytest.raises(LakeWriteError):
        lake.put_file(p, key)
    with pytest.raises(LakeWriteError):
        lake.put_bytes(b"x", key)
    s3.upload_file.assert_not_called()
    s3.put_object.assert_not_called()


def test_get_bytes_missing_returns_none(lake, s3):
    s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    assert lake.get_bytes("nope") is None
    assert lake.read_json("nope") is None


def test_read_json(lake, s3):
    s3.get_object.return_value = {"Body": MagicMock(read=lambda: b'{"a": 1}')}
    assert lake.read_json("k.json") == {"a": 1}


def _listing(s3, key: str, size: int, etag: str) -> None:
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": [{"Key": key, "Size": size, "ETag": etag}]}]


def test_put_file_from_mirror_path_records_etag_so_mirror_skips(lake, s3, tmp_path):
    local = lake.local_path("alphalab/features/close/year=2020.parquet")
    local.parent.mkdir(parents=True)
    local.write_bytes(b"built")
    s3.head_object.return_value = {"ETag": '"e-built"'}
    lake.put_file(local, "alphalab/features/close/year=2020.parquet")
    s3.head_object.assert_called_once_with(Bucket="b", Key="alphalab/features/close/year=2020.parquet")
    assert local.with_name(local.name + ".etag").read_text() == "e-built"
    _listing(s3, "alphalab/features/close/year=2020.parquet", 5, '"e-built"')
    lake.mirror("alphalab/features/")
    s3.get_object.assert_not_called()  # the builder's own output is not downloaded again
    assert local.read_bytes() == b"built"


def test_put_file_from_elsewhere_records_nothing(lake, s3, tmp_path):
    other = tmp_path / "scratch" / "pool.db"
    other.parent.mkdir()
    other.write_bytes(b"x")
    lake.put_file(other, "alphalab/pool/pool.db")
    s3.head_object.assert_not_called()
    assert not list(tmp_path.rglob("*.etag"))


def test_put_bytes_records_etag_only_for_identical_mirror_file(lake, s3, tmp_path):
    key = "alphalab/reports/r.json"
    s3.head_object.return_value = {"ETag": '"e-r"'}
    lake.put_bytes(b"{}", key)  # no mirror file: nothing to record
    assert not list(tmp_path.rglob("*.etag"))
    mirror = lake.local_path(key)
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(b"{}")
    lake.put_bytes(b"{}", key)
    sidecar = mirror.with_name(mirror.name + ".etag")
    assert sidecar.read_text() == "e-r"
    lake.put_bytes(b"[1]", key)  # the mirror file is not what was uploaded: its sidecar is stale, drop it
    assert not sidecar.exists()


def test_clear_etag_drops_sidecar(tmp_path):
    from alphalab.lake.client import clear_etag

    p = tmp_path / "x.parquet"
    (tmp_path / "x.parquet.etag").write_text("e")
    clear_etag(p)
    assert not (tmp_path / "x.parquet.etag").exists()
    clear_etag(p)  # missing: no error


def _put(root, key, data=b"x", etag=True):
    f = root / key
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    if etag:
        f.with_name(f.name + ".etag").write_text("e")
    return f


def test_list_dirs_returns_common_prefix_names(lake, s3):
    s3.get_paginator.return_value.paginate.return_value = [
        {"CommonPrefixes": [{"Prefix": "alphalab/features/close/"}, {"Prefix": "alphalab/features/open/"}]}]
    assert lake.list_dirs("alphalab/features/") == ["close", "open"]
    assert s3.get_paginator.return_value.paginate.call_args.kwargs["Delimiter"] == "/"


def test_evict_deletes_only_s3_backed_files(lake, tmp_path):
    a = _put(tmp_path, "data/t/part-0.parquet")
    b = _put(tmp_path, "data/t/local-only.parquet", etag=False)
    n, freed = lake.evict("data/t/")
    assert (n, freed) == (1, 1) and not a.exists() and not a.with_name(a.name + ".etag").exists() and b.exists()


def test_evict_takes_a_single_object_key_or_a_partial_key(lake, tmp_path):
    one = _put(tmp_path, "data/fx/eod/fx_eod.parquet")
    y20, y21 = _put(tmp_path, "data/f/year=2020.parquet"), _put(tmp_path, "data/f/year=2021.parquet")
    meta = _put(tmp_path, "data/f/year=2020.meta.json")
    assert lake.evict("data/fx/eod/fx_eod.parquet") == (1, 1) and not one.exists()
    assert lake.evict("data/f/year=2020.") == (2, 2) and not y20.exists() and not meta.exists() and y21.exists()
    assert lake.evict("data/missing/") == (0, 0)


def test_evict_mirrored_leaves_other_processes_inputs(lake, s3, tmp_path):
    s3.get_paginator.return_value.paginate.return_value = [{"Contents": []}]
    lake.mirror("data/mine/")
    mine, theirs = _put(tmp_path, "data/mine/p.parquet"), _put(tmp_path, "data/theirs/p.parquet")
    lake.evict_mirrored("data/")
    assert not mine.exists() and theirs.exists()


@settings(max_examples=30, deadline=None)
@given(parts=st.lists(st.text(alphabet="abcxyz", min_size=1, max_size=5), min_size=1, max_size=4),
       data=st.data())
def test_eviction_matches_the_exact_s3_prefix(parts, data):
    changed = data.draw(st.integers(min_value=0, max_value=len(parts) - 1))
    alias = parts.copy()
    alias[changed] = alias[changed].upper()
    directory = "/".join(["data", *parts])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        lake = FakeLake(root, {})
        inside = _put(root, directory + "/year.parquet")
        sibling = _put(root, directory + "-extra/year.parquet")
        lake.mirror("/".join(["data", *alias, ""]))
        assert lake.evict_mirrored() == (0, 0)
        assert (inside.read_bytes(), mirror_etag(inside)) == (b"x", "e")
        assert lake.evict(directory) == (2, 2)
        assert not inside.exists() and not sibling.exists()


@settings(max_examples=15, deadline=None)
@given(operation=st.sampled_from(("mirror", "evict", "prune")),
       name=st.text(alphabet="abcxyz", min_size=1, max_size=6))
def test_sidecar_directory_does_not_turn_a_local_file_into_a_copy(operation, name):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prefix = "alphalab/example/"
        local_key = f"{prefix}p-{name}.parquet"
        nested_key = f"{local_key}.etag/nested.parquet"
        lake = FakeLake(root, {nested_key: (b"copy", "nested")})
        local = _put(root, local_key, b"local", etag=False)
        lake.mirror(prefix)
        nested = lake.local_path(nested_key)
        assert nested.read_bytes() == b"copy"
        if operation == "mirror":
            del lake.remote[nested_key]
            lake.mirror(prefix)
        elif operation == "evict":
            assert lake.evict(prefix) == (1, 4)
        else:
            assert lake.prune(0) == (1, 4, 5)
        assert local.read_bytes() == b"local" and not nested.exists()


def _link_directory(link: Path, target: Path, kind: str) -> None:
    if kind == "junction":
        if os.name != "nt":
            pytest.skip("Windows junctions")
        result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(target)],
                                capture_output=True)
        if result.returncode:
            pytest.skip("Cannot create a temporary directory junction")
    else:
        try:
            link.symlink_to(target, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("Cannot create a temporary directory symlink")


@pytest.mark.parametrize("operation", ("mirror", "evict", "prune", "mirror_prefix", "evict_prefix", "evict_mirrored"))
@pytest.mark.parametrize("link_kind", ("symlink", "junction"))
@settings(max_examples=8, deadline=None)
@given(parent=st.sampled_from(("", "data/", "data/nested/")), payload=st.binary(min_size=1, max_size=6),
       listed=st.booleans())
def test_cleanup_stays_in_real_mirror_directories(operation, link_kind, parent, payload, listed):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp) / "lake"
        unrelated = Path(tmp) / "unrelated"
        outside = _put(unrelated, "copy.parquet", payload)
        peer_key = parent + "linked-sibling/keep.parquet"
        peer = _put(root, peer_key)
        link = root / (parent + "linked")
        _link_directory(link, unrelated, link_kind)
        lake = FakeLake(root, {})
        unlink = Path.unlink

        def refuse_outside_mirror(path, *args, **kwargs):
            assert path.resolve().is_relative_to(root.resolve()), "cleanup escaped the mirror"
            return unlink(path, *args, **kwargs)

        patch.setattr(Path, "unlink", refuse_outside_mirror)
        if operation == "mirror":
            lake.mirror(parent)
        elif operation == "evict":
            lake.evict(parent)
        elif operation == "prune":
            lake.prune(0)
        elif operation == "mirror_prefix":
            if listed:
                lake.remote[peer_key] = (payload, "new")
                lake.remote[parent + "linked/copy.parquet"] = (b"outside", "refused")
            with pytest.raises(LakeMirrorIncomplete) as err:
                lake.mirror(parent + "linked")
            assert parent + "linked" in err.value.failed
        elif operation == "evict_prefix":
            assert lake.evict(parent + "linked") == (1, 1)
        else:
            lake.mirrored.add(parent + "linked/")
            lake.mirrored.add(parent + "linked-sibling/")
            assert lake.evict_mirrored(under=parent) == (1, 1)
        assert outside.read_bytes() == payload
        if operation == "mirror_prefix" and listed:
            assert (peer.read_bytes(), mirror_etag(peer)) == (payload, "new")
        else:
            assert not peer.exists()


@pytest.mark.parametrize("phase", ("listing", "staging", "publication"))
@pytest.mark.parametrize("link_kind", ("symlink", "junction"))
@settings(max_examples=6, deadline=None)
@given(inside=st.booleans(), payload=st.binary(min_size=1, max_size=6))
def test_download_refuses_linked_destinations_without_stopping_siblings(phase, link_kind, inside, payload):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp) / "lake"
        unrelated = (root if inside else Path(tmp)) / "independent"
        target = _put(unrelated, "copy.parquet", b"independent")
        key, peer = "data/linked/copy.parquet", "data/linked-sibling/copy.parquet"
        lake = FakeLake(root, {key: (b"replacement", "replacement"), peer: (payload, "new")})
        dest = root / key
        dest.parent.parent.mkdir(parents=True)
        tempfile_open, write_etag = lake_client.NamedTemporaryFile, lake_client._write_etag
        get_object, publish = lake._s3.get_object, lake._publish_download

        def link_now():
            if dest.parent.exists():
                dest.parent.rename(root / "detached")
            _link_directory(dest.parent, unrelated, link_kind)

        def get_then_link(**kwargs):
            result = get_object(**kwargs)
            if kwargs["Key"] == key:
                link_now()
            return result

        def link_then_publish(part, path, etag):
            if path == dest:
                link_now()
            publish(part, path, etag)

        def stage(*args, **kwargs):
            assert Path(kwargs["dir"]).resolve() != unrelated.resolve(), "staged through a linked directory"
            return tempfile_open(*args, **kwargs)

        def write(path, record, **kwargs):
            assert path.resolve() != target.resolve(), "published through a linked directory"
            return write_etag(path, record, **kwargs)

        if phase == "listing":
            link_now()
        elif phase == "staging":
            patch.setattr(lake._s3, "get_object", get_then_link)
        else:
            patch.setattr(lake, "_publish_download", link_then_publish)
        patch.setattr(lake_client, "NamedTemporaryFile", stage)
        patch.setattr(lake_client, "_write_etag", write)
        with pytest.raises(LakeMirrorIncomplete) as err:
            lake.mirror("data/linked")
        assert key in err.value.failed
        assert (target.read_bytes(), mirror_etag(target)) == (b"independent", "e")
        assert ((root / peer).read_bytes(), mirror_etag(root / peer)) == (payload, "new")
        assert not list(root.rglob("*.part"))


@pytest.mark.parametrize("phase", ("pending", "final"))
@pytest.mark.parametrize("link_kind", ("symlink", "junction"))
@settings(max_examples=6, deadline=None)
@given(move_parent=st.booleans(), payload=st.binary(min_size=1, max_size=6))
def test_publication_stays_bound_to_the_validated_directory(phase, link_kind, move_parent, payload):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp) / "lake"
        key, peer = "data/linked/partition/copy.parquet", "data/linked-sibling/copy.parquet"
        dest = _put(root, key, b"old")
        moving = dest.parent if move_parent else dest.parent.parent
        independent = root / "independent"
        target = _put(independent, dest.relative_to(moving).as_posix(), b"independent")
        lake = FakeLake(root, {key: (b"download", "replacement"), peer: (payload, "new")})
        replace_file = lake_client._replace_file
        sidecar = dest.with_suffix(".parquet.etag")
        attempted = moved = False

        def redirect_during_replace(source, path, **kwargs):
            nonlocal attempted, moved
            if path == sidecar and not attempted:
                pending = source.read_bytes().startswith(lake_client._PENDING_ETAG)
            else:
                pending = None
            if pending == (phase == "pending"):
                attempted = True
                try:
                    moving.rename(root / "detached")
                except PermissionError:
                    # On Windows an open directory handle can prevent the rename.
                    pass
                else:
                    _link_directory(moving, independent, link_kind)
                    moved = True
            replace_file(source, path, **kwargs)

        patch.setattr(lake_client, "_replace_file", redirect_during_replace)
        try:
            lake.mirror("data/linked")
        except LakeMirrorIncomplete as err:
            assert moved and key in err.failed
        else:
            assert not moved
            assert (dest.read_bytes(), mirror_etag(dest)) == (b"download", "replacement")
        assert attempted
        assert (target.read_bytes(), mirror_etag(target)) == (b"independent", "e")
        assert ((root / peer).read_bytes(), mirror_etag(root / peer)) == (payload, "new")
        assert not list(root.rglob("*.part"))


@settings(max_examples=24, deadline=None)
@given(operation=st.sampled_from(("mirror", "evict", "prune")),
       denied=st.sampled_from(("etag", "data", "data_reused", "data_link")), payload=st.binary(min_size=1, max_size=8))
def test_interrupted_cleanup_keeps_the_file_and_its_provenance(operation, denied, payload):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        key = "data/example/copy.parquet"
        path = _put(root, key, payload)
        tag = path.with_suffix(".parquet.etag")
        lake = FakeLake(root, {})
        operations = {"mirror": lambda: lake.mirror("data/"), "evict": lambda: lake.evict("data/"),
                      "prune": lambda: lake.prune(0)}
        unlink = Path.unlink

        def deny(path_to_unlink, *args, **kwargs):
            if path_to_unlink == (tag if denied == "etag" else path):
                if denied == "data_reused":
                    local = path.with_suffix(".local")
                    local.write_bytes(b"local")
                    local.replace(path)
                elif denied == "data_link":
                    original = path.with_suffix(".original")
                    path.replace(original)
                    try:
                        path.symlink_to(original)
                    except (NotImplementedError, OSError):
                        assume(False)
                raise PermissionError("open in another process")
            return unlink(path_to_unlink, *args, **kwargs)

        patch.setattr(Path, "unlink", deny)
        with pytest.raises(LakeMirrorIncomplete) as err:
            operations[operation]()
        assert set(err.value.failed) == {key}
        patch.undo()
        if denied == "data_link":
            assert path.is_symlink() and mirror_etag(path) is None
            path.unlink()
            path.write_bytes(b"local")
            assert lake.evict(key) == (0, 0)
            assert path.read_bytes() == b"local"
            return
        if denied == "data_reused":
            assert (path.read_bytes(), mirror_etag(path)) == (b"local", None)
            assert lake.evict(key) == (0, 0)
            return
        assert (path.read_bytes(), mirror_etag(path)) == (payload, "e")
        operations[operation]()
        assert not path.exists() and not tag.exists()
        path.write_bytes(b"local")
        assert lake.evict(key) == (0, 0)
        assert path.read_bytes() == b"local"


@pytest.mark.parametrize("operation", ("mirror", "evict", "prune", "evict_mirrored"))
@settings(max_examples=6, deadline=None)
@given(level=st.integers(min_value=0, max_value=4), payload=st.binary(min_size=1, max_size=6))
def test_inaccessible_subtrees_leave_other_prefixes_usable(operation, level, payload):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        blocked = "data/a/" + "branch/" * level + "locked/"
        bad = _put(root, blocked + "copy.parquet")
        sibling = "data/z/copy.parquet"
        lake = FakeLake(root, {bad.relative_to(root).as_posix(): (b"updated", "new"),
                               sibling: (payload, "z")} if operation == "mirror" else {})
        if operation != "mirror":
            _put(root, sibling)
        lake.mirrored.add("data/a/")
        lake.mirrored.add("data/z/")
        scandir, listdir = os.scandir, os.listdir

        def deny_scan(path):
            if Path(path) == bad.parent:
                raise PermissionError("cannot list this subtree")
            return scandir(path)

        def deny_list(path):
            if Path(path) == bad.parent:
                raise PermissionError("cannot list this subtree")
            return listdir(path)

        patch.setattr(os, "scandir", deny_scan)
        patch.setattr(os, "listdir", deny_list)
        operations = {"mirror": lambda: lake.mirror("data/"), "evict": lambda: lake.evict("data/"),
                      "prune": lambda: lake.prune(0), "evict_mirrored": lake.evict_mirrored}
        with pytest.raises(LakeMirrorIncomplete) as err:
            operations[operation]()
        assert blocked in err.value.failed
        assert bad.read_bytes() == b"x"
        if operation == "mirror":
            assert (root / sibling).read_bytes() == payload
        else:
            assert not (root / sibling).exists()


@pytest.mark.parametrize("operation", ("evict", "prune", "drop"))
@settings(max_examples=3, deadline=None)
@given(stage=st.sampled_from(("delete", "replace", "currentness")))
def test_mirror_mutations_take_turns_with_reading_and_publishing_a_copy(operation, stage):
    key = "alphalab/example/copy.parquet"
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        dest = _put(root, key, b"old")
        sidecar = dest.with_name(dest.name + ".etag")
        writer = FakeLake(root, {key: (b"old", "e") if stage == "currentness" else (b"new", "new")})
        cleaner = FakeLake(root, {})
        paused, resume, second_started = Event(), Event(), Event()
        real_unlink, real_replace, real_read = Path.unlink, lake_client._replace_file, Path.read_bytes

        def pause():
            paused.set()
            assert resume.wait(10)

        def unlink(path, *args, **kwargs):
            real_unlink(path, *args, **kwargs)
            if stage == "delete" and path == dest:
                pause()

        def replace(path, target, **kwargs):
            result = real_replace(path, target, **kwargs)
            if stage == "replace" and target == dest:
                pause()
            return result

        def read(path):
            result = real_read(path)
            if stage == "currentness" and path == sidecar and not paused.is_set():
                pause()
            return result

        clear = {"evict": lambda: cleaner.evict(key), "prune": lambda: cleaner.prune(0),
                 "drop": lambda: cleaner.mirror(key)}[operation]
        publish = lambda: writer.mirror(key)
        first, second = (clear, publish) if stage == "delete" else (publish, clear)

        def attempt_second():
            second_started.set()
            return second()

        patch.setattr(Path, "unlink", unlink)
        patch.setattr(lake_client, "_replace_file", replace)
        patch.setattr(Path, "read_bytes", read)
        with ThreadPoolExecutor(max_workers=2) as threads:
            initial = threads.submit(first)
            try:
                assert paused.wait(10)
                concurrent = threads.submit(attempt_second)
                assert second_started.wait(10)
                with pytest.raises(TimeoutError):
                    concurrent.result(timeout=0.15)
            finally:
                resume.set()
            initial.result(timeout=10)
            concurrent.result(timeout=10)
        if stage == "delete":
            assert (dest.read_bytes(), mirror_etag(dest)) == (b"new", "new")
            writer.remote.clear()
            writer.mirror(key)
        assert not dest.exists() and not sidecar.exists()


@settings(max_examples=18, deadline=None)
@given(failure=st.sampled_from(("replace", "sidecar_stat", "drop")),
       present=st.booleans(), payload=st.binary(min_size=1, max_size=8))
def test_inaccessible_mirror_key_is_reported_after_other_keys(failure, present, payload):
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        prefix = "alphalab/example/"
        key, other = prefix + "a.parquet", prefix + "z.parquet"
        remote = {} if failure == "drop" else {key: (b"replacement", "new")}
        remote[other] = (payload, "other")
        lake = FakeLake(root, remote)
        dest = _put(root, key, b"old", etag=present or failure == "drop")
        sidecar = dest.with_name(dest.name + ".etag")
        real_replace, real_stat, real_unlink = lake_client._replace_file, Path.stat, Path.unlink

        def replace(path, target, **kwargs):
            if failure == "replace" and target == dest:
                raise PermissionError("locked data")
            return real_replace(path, target, **kwargs)

        def stat(path, *args, **kwargs):
            if failure == "sidecar_stat" and path == sidecar:
                raise PermissionError("locked sidecar")
            return real_stat(path, *args, **kwargs)

        def unlink(path, *args, **kwargs):
            if failure == "drop" and path == dest:
                raise PermissionError("locked stale copy")
            return real_unlink(path, *args, **kwargs)

        patch.setattr(lake_client, "_replace_file", replace)
        patch.setattr(Path, "stat", stat)
        patch.setattr(Path, "unlink", unlink)
        with pytest.raises(LakeMirrorIncomplete) as err:
            lake.mirror(prefix)
        assert lake.local_path(other).read_bytes() == payload
        assert dest.read_bytes() == b"old"
        assert set(err.value.failed) == {key}


@settings(max_examples=12, deadline=None)
@given(operation=st.sampled_from(("mirror", "evict", "prune", "store")),
       original=st.binary(min_size=1, max_size=8))
def test_interrupted_publication_cannot_make_local_only_data_evictable(operation, original):
    key = "alphalab/features/example/year=2020.parquet"
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp)
        lake = FakeLake(root, {key: (b"remote", "new")})
        local = _put(root, key, original, etag=False)
        real_replace = lake_client._replace_file

        class Interrupted(BaseException):
            pass

        def interrupt(path, target, **kwargs):
            if target == local:
                raise Interrupted
            return real_replace(path, target, **kwargs)

        patch.setattr(lake_client, "_replace_file", interrupt)
        with pytest.raises(Interrupted):
            lake.mirror(key)
        patch.undo()
        del lake.remote[key]
        if operation == "mirror":
            lake.mirror(key)
        elif operation == "evict":
            lake.evict(key)
        elif operation == "prune":
            lake.prune(0)
        else:
            store = FeatureStore(root / "alphalab", lake)
            with pytest.raises(InputChanged, match="incomplete mirror publication"):
                store.year_files("example")
        assert local.read_bytes() == original


def test_prune_drops_least_recently_used_first_and_keeps_pinned_and_local_only(lake, tmp_path):
    import os
    old = _put(tmp_path, "alphalab/features/a/year=2020.parquet", b"x" * 400)
    new = _put(tmp_path, "alphalab/features/b/year=2020.parquet", b"x" * 400)
    pin = _put(tmp_path, "alphalab/master/calendar.parquet", b"x" * 400)
    loc = _put(tmp_path, "alphalab/features/c/year=2020.parquet", b"x" * 400, etag=False)
    os.utime(old, (1_000, 1_000)); os.utime(pin, (1, 1)); os.utime(loc, (1, 1))
    n, freed, held = lake.prune(max_gb=1000 / 1024 ** 3)  # cap 1000 bytes, 1600 held
    assert (n, freed, held) == (2, 800, 800)  # the pinned and local-only files are not candidates
    assert not old.exists() and not new.exists() and pin.exists() and loc.exists()


# --- a warm mirror shows what a fresh one would (ENG-350) ---
_KEYS = ("alphalab/u/a/year=2020.parquet", "alphalab/u/a/year=2020.meta.json", "alphalab/u/a/year=2021.parquet",
         "alphalab/u/a/note.txt", "alphalab/u/a/sub/year=2020.parquet", "alphalab/u/ab/year=2020.parquet")
_PREFIXES = ("alphalab/u/a/", "alphalab/u/a", "alphalab/u/a/year=2020.", "alphalab/u/a/year=2020.parquet",
             # the same with another case in a folder or the partial key: S3 matches none of the keys (ENG-358)
             "alphalab/u/A/", "alphalab/U/a/", "alphalab/u/A", "alphalab/u/AB", "alphalab/u/a/YEAR=2020.",
             "alphalab/u/a/Year=2020.parquet", "alphalab/U/a/year=2020.")
_S3 = ("absent", "v1", "v2")
_MIRROR = ("absent", "copy_v1", "copy_v2", "copy_gone", "local_only")


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(prefix=st.sampled_from(_PREFIXES), s3=st.tuples(*[st.sampled_from(_S3)] * len(_KEYS)),
       held=st.tuples(*[st.sampled_from(_MIRROR)] * len(_KEYS)))
def test_mirror_leaves_the_copies_s3_holds_whatever_the_mirror_held(prefix, s3, held):
    """Whatever S3 holds per key (nothing, one object or another) and whatever the mirror held (nothing, a copy of
    either object, a copy of an object since deleted, a local-only file): after ``mirror(prefix)``, the copies
    (ETag recorded) of the mirrored keys (under ``prefix`` as S3 matches it, case-sensitively, with a mirrored
    suffix) are exactly S3's objects, as a fresh mirror's are; a copy of a deleted object is gone. Local-only files
    of keys S3 does not hold and every file outside the mirrored keys stay as they were, also on a case-insensitive
    file system when ``prefix`` differs from a key only in case (ENG-358)."""

    def body(key, version):
        return f"{key}:{version}".encode()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        remote = {k: (body(k, v), f"e-{v}") for k, v in zip(_KEYS, s3) if v != "absent"}
        warm, fresh = FakeLake(tmp / "warm", remote), FakeLake(tmp / "fresh", remote)
        for k, state in zip(_KEYS, held):
            if state == "absent":
                continue
            p = warm.local_path(k)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(body(k, state.removeprefix("copy_")))
            if state != "local_only":
                p.with_name(p.name + ".etag").write_text(f"e-{state.removeprefix('copy_')}")
        before = {k: (warm.local_path(k).read_bytes() if warm.local_path(k).exists() else None) for k in _KEYS}
        warm.mirror(prefix)
        fresh.mirror(prefix)

        def copies(lake):
            out = {}
            for k in _KEYS:
                p = lake.local_path(k)
                side = p.with_name(p.name + ".etag")
                if p.exists() and side.exists():
                    out[k] = (p.read_bytes(), mirror_etag(p))
            return out

        mirrored = {k for k in _KEYS if k.startswith(prefix) and k.endswith((".parquet", ".json"))}
        want = {k: (remote[k][0], remote[k][1]) for k in mirrored if k in remote}
        assert {k: v for k, v in copies(warm).items() if k in mirrored} == want == copies(fresh)
        for k, state in zip(_KEYS, held):
            p = warm.local_path(k)
            if k not in mirrored or (state == "local_only" and k not in remote):
                assert (p.read_bytes() if p.exists() else None) == before[k], k


# --- S3 keys that differ only in letter case (ENG-394) ---
def _exact(root: Path, key: str) -> Path | None:
    """The file at ``key`` with every path part named exactly so on disk (a case-insensitive file system resolves
    other cases too), else None."""
    import os

    base = root
    for part in key.split("/"):
        if not base.is_dir() or part not in os.listdir(base):
            return None
        base = base / part
    return base if base.is_file() else None


_CASE_KEYS = ("alphalab/u/abc/keep.parquet", "alphalab/u/ABC/later.parquet", "alphalab/u/Abc/other.json",
              "alphalab/u/abc/Later.parquet", "alphalab/u/abc/later.parquet")
_CASE_PREFIXES = ("alphalab/u/abc/", "alphalab/u/ABC/", "alphalab/u/Abc/", "alphalab/u/abc/later", "alphalab/u/a",
                  "alphalab/u/A")


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(keys=st.sets(st.sampled_from(_CASE_KEYS), min_size=1), order=st.lists(st.sampled_from(_CASE_PREFIXES),
                                                                              min_size=1, max_size=5))
def test_mirroring_keys_that_differ_only_in_case_never_merges_or_drops_them(keys, order):
    """S3 holds keys that differ only in letter case; prefixes (in any case) are mirrored in any order. Each
    ``mirror`` either refuses with ``LakeKeyCollision`` before changing anything, or leaves every listed key's
    object at exactly its key (every path part named so on disk). A key once mirrored keeps its copy whatever is
    mirrored later, as S3 still holds it. A case-sensitive file system never refuses (ENG-394)."""
    from alphalab.lake.client import LakeKeyCollision

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "m"
        remote = {k: (k.encode(), f"e{i}") for i, k in enumerate(sorted(keys))}
        lake = FakeLake(root, remote)
        root.mkdir()
        case_blind = (root.parent / "M").exists()  # the file system ignores letter case
        held: set[str] = set()
        for prefix in order:
            before = {k: _exact(root, k).read_bytes() for k in held}
            try:
                lake.mirror(prefix)
            except LakeKeyCollision:
                assert case_blind
                assert {k: _exact(root, k).read_bytes() for k in held} == before  # nothing changed
                continue
            for k in (k for k in remote if k.startswith(prefix)):
                f = _exact(root, k)
                assert f is not None and f.read_bytes() == remote[k][0], k
                held.add(k)
            for k in held:
                f = _exact(root, k)
                assert f is not None and f.read_bytes() == remote[k][0], k


def test_a_key_differing_only_in_case_is_refused_not_merged(lake, s3, tmp_path):
    """The reported case: after ``alphalab/u/abc/keep.parquet``, ``alphalab/u/ABC/later.parquet`` would land in the
    same folder on Windows, where refreshing the lowercase prefix then dropped it (ENG-394)."""
    from alphalab.lake.client import LakeKeyCollision

    def listing(prefix):
        objs = {"alphalab/u/abc/keep.parquet": 1, "alphalab/u/ABC/later.parquet": 1}
        return [{"Contents": [{"Key": k, "Size": n, "ETag": '"e"'} for k, n in objs.items() if k.startswith(prefix)]}]

    s3.get_paginator.return_value.paginate.side_effect = lambda **kw: listing(kw["Prefix"])
    s3.get_object.side_effect = lambda **kwargs: {"Body": BytesIO(b"d")}
    lake.mirror("alphalab/u/abc/")
    if (tmp_path / "alphalab" / "u" / "ABC").exists():  # a case-insensitive file system
        with pytest.raises(LakeKeyCollision, match="alphalab/u/ABC/later.parquet.*alphalab/u/abc/later.parquet"):
            lake.mirror("alphalab/u/ABC/")
    else:
        lake.mirror("alphalab/u/ABC/")
    lake.mirror("alphalab/u/abc/")
    assert (tmp_path / "alphalab/u/abc/keep.parquet").read_bytes() == b"d"
    assert sorted(p.name for p in (tmp_path / "alphalab/u/abc").iterdir()) == ["keep.parquet", "keep.parquet.etag"]


def test_mirror_preserves_previous_copy_if_the_download_breaks(lake, s3):
    key = "alphalab/features/test/year=2020.parquet"
    original = _put(lake.mirror_root, key, b"old")
    _listing(s3, key, 3, '"new"')

    class BrokenBody(BytesIO):
        def read(self, size):
            if self.tell():
                raise OSError("connection reset")
            return super().read(1)

    body = BrokenBody(b"new")
    s3.get_object.return_value = {"Body": body}
    with pytest.raises(OSError, match="connection reset"):
        lake.mirror(key)
    assert body.closed
    assert original.read_bytes() == b"old"
    assert original.with_name(original.name + ".etag").read_text() == "e"
    assert list(original.parent.glob("*.part")) == []


@settings(max_examples=10, deadline=None)
@given(first=st.binary(min_size=1, max_size=16), second=st.binary(min_size=1, max_size=16))
def test_overlapping_downloads_publish_matching_bytes_and_etag(first, second):
    key = "alphalab/features/x/year=2020.parquet"
    first, second = b"1" + first, b"2" + second
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        a = FakeLake(Path(tmp), {key: (first, "first")})
        b = FakeLake(Path(tmp), {key: (second, "second")})
        dest = a.local_path(key)
        first_requested, first_installed, resume_first, second_requested = Event(), Event(), Event(), Event()
        real_replace, first_get, second_get = lake_client._replace_file, a._s3.get_object, b._s3.get_object

        def replace_then_pause(path, target, **kwargs):
            result = real_replace(path, target, **kwargs)
            if target == dest and not first_installed.is_set():
                first_installed.set()
                assert resume_first.wait(15)
            return result

        def get_first(**kwargs):
            first_requested.set()
            assert second_requested.wait(10)
            return first_get(**kwargs)

        def get_second(**kwargs):
            obj = second_get(**kwargs)
            second_requested.set()
            assert first_installed.wait(10)
            return obj

        patch.setattr(lake_client, "_replace_file", replace_then_pause)
        patch.setattr(a._s3, "get_object", get_first)
        patch.setattr(b._s3, "get_object", get_second)
        with ThreadPoolExecutor(max_workers=2) as threads:
            publish_first = threads.submit(a.mirror, key)
            try:
                assert first_requested.wait(10)
                publish_second = threads.submit(b.mirror, key)
                assert first_installed.wait(10)
                with pytest.raises(TimeoutError):
                    publish_second.result(timeout=0.15)
                with pytest.raises(InputChanged, match="incomplete mirror publication"):
                    mirror_etag(dest)
            finally:
                resume_first.set()
            publish_first.result(timeout=10)
            publish_second.result(timeout=10)
        assert (dest.read_bytes(), mirror_etag(dest)) == (second, "second")


@settings(max_examples=15, deadline=None)
@given(previous=st.sampled_from(("cached", "local_only", "missing")),
       point=st.sampled_from(("data", "etag")), payload=st.binary(min_size=1, max_size=16))
def test_failed_mirror_replace_preserves_or_invalidates_the_cached_pair(previous, point, payload):
    key = "alphalab/features/x/year=2020.parquet"
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        lake = FakeLake(Path(tmp), {key: (payload, "new")})
        dest = lake.local_path(key)
        sidecar = dest.with_name(dest.name + ".etag")
        if previous != "missing":
            _put(lake.mirror_root, key, b"old", etag=previous == "cached")
        real_replace = lake_client._replace_file

        def fail_replace(path, target, **kwargs):
            if ((point == "data" and target == dest)
                    or (point == "etag" and target == sidecar and path.read_bytes().splitlines()[0] == b"new")):
                raise PermissionError("destination is open")
            return real_replace(path, target, **kwargs)

        patch.setattr(lake_client, "_replace_file", fail_replace)
        with pytest.raises(LakeMirrorIncomplete, match="destination is open"):
            lake.mirror(key)
        if point == "data":
            assert dest.exists() == (previous != "missing")
            if dest.exists():
                assert dest.read_bytes() == b"old"
            assert mirror_etag(dest) == ("e" if previous == "cached" else None)
        else:
            assert dest.read_bytes() == payload
            with pytest.raises(InputChanged, match="incomplete mirror publication"):
                mirror_etag(dest)
        assert not list(dest.parent.glob("*.part"))

        patch.undo()
        lake.mirror(key)
        assert (dest.read_bytes(), mirror_etag(dest)) == (payload, "new")


@pytest.mark.parametrize("code,status", [("PreconditionFailed", 412), ("NoSuchKey", 404)])
def test_get_range_is_pinned_to_the_listed_version(lake, s3, code, status):
    # ENG-516 review: the parallel ranged download must not join ranges of two versions of a replaced object
    s3.get_object.side_effect = lambda **kwargs: {"Body": BytesIO(b"abc")}
    assert lake.get_range("a/1.parquet", 10, 13, "e1") == b"abc"
    s3.get_object.assert_called_once_with(Bucket="b", Key="a/1.parquet", Range="bytes=10-12", IfMatch='"e1"')
    err = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}
    s3.get_object.side_effect = ClientError(err, "GetObject")
    with pytest.raises(InputChanged, match="changed after it was listed with ETag e1"):
        lake.get_range("a/1.parquet", 0, 3, "e1")
    s3.get_object.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")
    with pytest.raises(ClientError):  # anything else is not a replacement
        lake.get_range("a/1.parquet", 0, 3, "e1")
# --- a refused mirror call leaves nothing to evict (ENG-420) ---
_EVICT_KEYS = (*_CASE_KEYS, "alphalab/v/x.parquet")
_EVICT_PREFIXES = (*_CASE_PREFIXES, "alphalab/u/", "alphalab/", "alphalab/v/")


def _tree(root: Path) -> dict[str, bytes]:
    """Cache files by exact path and bytes, comparing an ETag sidecar without its publication ID."""
    import os

    return {Path(d, f).relative_to(root).as_posix():
            Path(d, f).read_bytes().split(b"\n")[0] if f.endswith(".etag") else Path(d, f).read_bytes()
            for d, _, fs in os.walk(root) for f in fs if Path(d, f) != root / ".mirror.lock"}


def _mirror_then_evict(root: Path, remote: dict, theirs: list[str], mine: list[str]) -> tuple[list[str], list[str]]:
    """Another client mirrors ``theirs``, then a client mirrors ``mine`` and evicts what it mirrored, both on the mirror
    at ``root``; refused calls (``LakeKeyCollision``) are skipped. Returns the client's recorded and accepted
    prefixes."""
    from alphalab.lake.client import LakeKeyCollision

    other, me = FakeLake(root, remote), FakeLake(root, remote)
    root.mkdir()
    accepted: list[str] = []
    for lake, calls in ((other, theirs), (me, mine)):
        for prefix in calls:
            try:
                lake.mirror(prefix)
            except LakeKeyCollision:
                continue
            if lake is me:
                accepted.append(prefix)
    me.evict_mirrored("alphalab/")
    return list(me.mirrored), accepted


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(keys=st.sets(st.sampled_from(_EVICT_KEYS), min_size=1),
       theirs=st.lists(st.sampled_from(_EVICT_PREFIXES), max_size=3),
       mine=st.lists(st.sampled_from(_EVICT_PREFIXES), min_size=1, max_size=4))
def test_a_refused_mirror_call_is_never_evicted(keys, theirs, mine):
    """S3 holds keys that differ only in folder case. Another client has mirrored some prefixes (a folder that
    collides in case with a later key among them); a client then mirrors prefixes in any case, some refused with
    ``LakeKeyCollision``, and evicts what it mirrored. It records exactly the accepted prefixes, and the mirror ends
    exactly as when the client makes only its accepted calls: a refused call never lets eviction remove another
    client's copies. The file system is taken as ignoring case, so the refusals happen on a case-sensitive one (CI)
    too (ENG-420)."""
    from unittest.mock import patch

    remote = {k: (k.encode(), f"e{i}") for i, k in enumerate(sorted(keys))}
    with tempfile.TemporaryDirectory() as tmp, patch.object(LakeClient, "_case_blind", return_value=True):
        recorded, accepted = _mirror_then_evict(Path(tmp) / "a", remote, theirs, mine)
        assert recorded == accepted
        _mirror_then_evict(Path(tmp) / "b", remote, theirs, accepted)
        assert _tree(Path(tmp) / "a") == _tree(Path(tmp) / "b")


def test_a_refused_prefix_does_not_evict_the_copy_another_client_holds(tmp_path):
    """The reported case: another client holds ``alphalab/u/abc/keep.parquet``; this client's mirror of
    ``alphalab/u/`` (also holding ``alphalab/u/ABC/later.parquet``) is refused, and its eviction then removed the other
    client's copy (ENG-420)."""
    from unittest.mock import patch

    from alphalab.lake.client import LakeKeyCollision

    remote = {"alphalab/u/abc/keep.parquet": (b"k", "e1"), "alphalab/u/ABC/later.parquet": (b"l", "e2")}
    other, me = FakeLake(tmp_path, remote), FakeLake(tmp_path, remote)
    other.mirror("alphalab/u/abc/")
    with patch.object(LakeClient, "_case_blind", return_value=True), pytest.raises(LakeKeyCollision):
        me.mirror("alphalab/u/")
    assert list(me.mirrored) == [] and me.evict_mirrored("alphalab/") == (0, 0)
    assert (tmp_path / "alphalab/u/abc/keep.parquet").read_bytes() == b"k"
