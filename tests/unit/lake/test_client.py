"""Unit tests for the S3 lake client (boto3 stubbed)."""

from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from alphalab.lake.client import KeyInfo, LakeClient, LakeWriteError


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

    def fake_download(bucket, key, filename):
        with open(filename, "wb") as f:
            f.write(b"d")

    s3.download_file.side_effect = fake_download
    out = lake.mirror("a/")
    assert out == tmp_path / "a"
    assert (tmp_path / "a" / "1.parquet").exists()
    assert not (tmp_path / "a" / "skip.txt").exists()
    assert s3.download_file.call_count == 1
    lake.mirror("a/")
    assert s3.download_file.call_count == 1
    s3.get_paginator.return_value.paginate.return_value[0]["Contents"][0]["ETag"] = '"e9"'
    lake.mirror("a/")
    assert s3.download_file.call_count == 2


def test_mirror_redownloads_on_size_mismatch(lake, s3, tmp_path):
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "a/1.parquet", "Size": 5, "ETag": '"e1"'}]},
    ]

    def fake_download(bucket, key, filename):
        with open(filename, "wb") as f:
            f.write(b"d")

    s3.download_file.side_effect = fake_download
    lake.mirror("a/")
    lake.mirror("a/")
    assert s3.download_file.call_count == 2


def test_mirror_rejects_traversal(lake, s3):
    s3.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "a/../../evil.json", "Size": 1, "ETag": '"e"'}]},
    ]
    with pytest.raises(ValueError):
        lake.mirror("a/")
    s3.download_file.assert_not_called()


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
    s3.download_file.assert_not_called()  # the builder's own output is not downloaded again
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
