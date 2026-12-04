"""Trading sessions from CRSP CIZ daily prices (``dsf_v2``)."""

from __future__ import annotations

from datetime import date

import polars as pl

from alphalab.lake.client import LakeClient

DSF_PREFIX = "data/wrds_us/crsp_m_stock/dsf_v2/"


def crsp_sessions(client: LakeClient) -> list[date]:
    """Sorted distinct ``dlycaldt`` across all mirrored ``dsf_v2`` parts (empty if none)."""
    root = client.mirror(DSF_PREFIX, suffixes=(".parquet",))
    files = sorted(root.rglob("part-*.parquet"))
    if not files:
        return []
    df = pl.scan_parquet(files).select("dlycaldt").unique().sort("dlycaldt").collect()
    return df["dlycaldt"].to_list()
