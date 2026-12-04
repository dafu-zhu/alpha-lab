import datetime as dt

import polars as pl

from alphalab.lake.sessions import DSF_PREFIX, crsp_sessions

D = dt.date


class FakeClient:
    def __init__(self, root):
        self.root = root

    def mirror(self, prefix, suffixes=(".parquet",)):
        assert prefix == DSF_PREFIX
        return self.root / prefix


def test_crsp_sessions_distinct_sorted_across_parts(tmp_path):
    d = tmp_path / DSF_PREFIX
    d.mkdir(parents=True)
    pl.DataFrame({"dlycaldt": [D(2020, 1, 3), D(2020, 1, 2), D(2020, 1, 2)], "permno": [1, 1, 2]}).write_parquet(d / "part-0000.parquet")
    pl.DataFrame({"dlycaldt": [D(2020, 1, 6), D(2020, 1, 3)], "permno": [3, 3]}).write_parquet(d / "part-0001.parquet")
    assert crsp_sessions(FakeClient(tmp_path)) == [D(2020, 1, 2), D(2020, 1, 3), D(2020, 1, 6)]


def test_crsp_sessions_empty(tmp_path):
    (tmp_path / DSF_PREFIX).mkdir(parents=True)
    assert crsp_sessions(FakeClient(tmp_path)) == []
