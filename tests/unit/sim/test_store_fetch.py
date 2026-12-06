"""FeatureStore with a lake client: missing year files download on first use; fields() includes S3."""
from __future__ import annotations

import datetime as dt
import json

import polars as pl

from alphalab.sim.store import FeatureStore


class FakeClient:
    def __init__(self, root, remote):
        self.root, self.remote, self.mirrored = root, remote, []

    def list_dirs(self, prefix):
        return sorted({k[len(prefix):].split("/")[0] for k in self.remote if k.startswith(prefix)})

    def list_keys(self, prefix):
        from alphalab.lake.client import KeyInfo
        return [KeyInfo(k, 1, "e") for k in self.remote if k.startswith(prefix)]

    def local_path(self, key):
        return self.root / key

    def mirror(self, prefix):
        self.mirrored.append(prefix)
        for k, write in self.remote.items():
            if k.startswith(prefix):
                p = self.root / k
                p.parent.mkdir(parents=True, exist_ok=True)
                write(p)
        return self.root / prefix


def test_missing_year_file_is_downloaded_and_s3_fields_listed(tmp_path):
    df = pl.DataFrame({"date": [dt.date(2022, 1, 3)], "14593": [1.5]})
    remote = {
        "alphalab/features/x/year=2022.parquet": lambda p: df.write_parquet(p),
        "alphalab/features/x/year=2022.meta.json": lambda p: p.write_text(json.dumps({"kind": "MATRIX"})),
    }
    c = FakeClient(tmp_path, remote)
    st = FeatureStore(tmp_path / "alphalab", c)
    assert "x" in st.fields()
    dates, sec, vals, _ = st._year("x", 2022)
    assert sec.tolist() == [14593] and vals[0, 0] == 1.5
    assert c.mirrored == ["alphalab/features/x/year=2022."]
    assert st._year("x", 2021) is None  # not in S3 either
    assert st.kind("x") == "MATRIX"


def test_without_client_only_local_files(tmp_path):
    st = FeatureStore(tmp_path)
    assert st.fields() == set() and st._year("x", 2022) is None
