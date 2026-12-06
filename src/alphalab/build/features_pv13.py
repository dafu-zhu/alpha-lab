"""BRAIN pv13 sector groupings ``pv13_<h|r2>_min<k>_<universe>_sector`` as Int64 group-code matrices.

BRAIN's pv13 groups come from company-relationship data we do not have; these are GICS / NAICS stand-ins fitted
to the pure group probes ``group_mean(ts_sum(returns, 63), 1, <field>)`` (probe batch 13): the fine GICS chain
tracks ``r2`` and GICS sub-industry x NAICS-6 cells track ``h`` (both better than any coarser level).

Recipe, each session, counting only the names of the field's universe U that session:

* ``r2`` (base ``gics``): the name's GICS sub-industry; while its group has fewer than k U-members the name rolls up
  to the industry, then the industry group (industry // 100), then the sector (taken whatever its size).
* ``h`` (base ``gics_naics``): first the cell sub-industry x NAICS-6, then the ``gics`` chain. NAICS is the
  Compustat company header code (right-padded to 6 digits) of the gvkey ``id_map`` links to the sec_id that day.

Codes keep the levels apart by digit count: cell = sub-industry * 10**6 + NAICS-6 (14 digits), sub-industry 8,
industry 6, industry group 4, sector 2. Null outside U (BRAIN's 1000 / 500 variants cover about their universe's
share of TOP3000) and where the name has no GICS code. U: ``3000`` / ``top3000`` TOP3000, ``1000`` / ``1k``
TOP1000, ``500`` TOP500, ``all`` every name with a GICS code.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path

import polars as pl

from alphalab.build.features_option8 import ID_MAP_KEY
from alphalab.build.features_pv1 import UPLOAD_PREFIX, _to_wide, _write
from alphalab.build.master import _git_commit
from alphalab.lake.client import LakeClient

log = logging.getLogger(__name__)

DATASET = "pv13"
DEFAULT_YEARS = range(2009, 2027)
COMPANY_PREFIX = "data/wrds_us/comp/company/"
UNIVERSE_PREFIX = "alphalab/universe/"
FIELDS = (
    "pv13_h_min2_3000_sector", "pv13_h_min5_3000_sector", "pv13_h_min52_3000_sector",
    "pv13_h_min10_top3000_sector", "pv13_h_min20_top3000_sector", "pv13_h_min10_all_sector",
    "pv13_h_min22_1000_sector", "pv13_h_min52_1k_sector", "pv13_h_min5_500_sector", "pv13_h_min24_500_sector",
    "pv13_r2_min2_3000_sector", "pv13_r2_min5_3000_sector", "pv13_r2_min10_3000_sector", "pv13_r2_min20_3000_sector",
    "pv13_r2_min2_1000_sector", "pv13_r2_min5_1000_sector", "pv13_r2_min10_1000_sector", "pv13_r2_min20_1000_sector",
)
_NAME = re.compile(r"^pv13_(h|r2)_min(\d+)_(3000|top3000|1000|1k|500|all)_sector$")
_UNIVERSE = {"3000": "TOP3000", "top3000": "TOP3000", "1000": "TOP1000", "1k": "TOP1000", "500": "TOP500",
             "all": None}
_BASE = {"h": "gics_naics", "r2": "gics"}


def recipe(fid: str) -> dict | None:
    """``{"base", "min", "universe"}`` of a pv13 sector-group id (None: not one of ours)."""
    m = _NAME.match(fid)
    if m is None or fid not in FIELDS:
        return None
    return {"base": _BASE[m.group(1)], "min": int(m.group(2)), "universe": _UNIVERSE[m.group(3)] or "ALL"}


def naics_links(id_map: pl.DataFrame, company: pl.DataFrame) -> pl.DataFrame:
    """``sec_id, lo, hi, naics6`` (Int64): the header NAICS of each id_map gvkey row over its validity."""
    co = (company.select(pl.col("gvkey").cast(pl.String).str.zfill(6).alias("_g"),
                         pl.col("naics").cast(pl.String).str.strip_chars().alias("n"))
          .filter(pl.col("n").str.contains(r"^\d{2,6}$"))
          .select("_g", pl.col("n").str.pad_end(6, "0").cast(pl.Int64).alias("naics6")).unique("_g"))
    return (id_map.filter(pl.col("id_type") == "gvkey")
            .select("sec_id", pl.col("id_value").str.zfill(6).alias("_g"), pl.col("valid_from").alias("lo"),
                    pl.col("valid_to").fill_null(dt.date(9999, 12, 31)).alias("hi"))
            .join(co, on="_g").select("sec_id", "lo", "hi", "naics6"))


def assign(codes: pl.DataFrame, members: pl.DataFrame | None, base: str, k: int) -> pl.DataFrame:
    """``codes``: ``date, sec_id, sub`` (GICS sub-industry, Int64) and ``naics6`` (nullable). ``members``: the
    universe's ``date, sec_id`` (None = every row of ``codes``). Returns ``date, sec_id, group`` (module rules)."""
    x = codes.filter(pl.col("sub").is_not_null())
    if members is not None:
        x = x.join(members.select("date", "sec_id"), on=["date", "sec_id"], how="semi")
    levels = [pl.col("sub"), pl.col("sub") // 100, pl.col("sub") // 10_000, pl.col("sub") // 1_000_000]
    if base == "gics_naics":
        levels.insert(0, pl.col("sub") * 1_000_000 + pl.col("naics6"))
    x = x.with_columns(*[lv.alias(f"_l{i}") for i, lv in enumerate(levels)])
    last = len(levels) - 1
    pick = [pl.when(pl.len().over("date", f"_l{i}") >= k).then(pl.col(f"_l{i}")) if i < last else pl.col(f"_l{i}")
            for i in range(len(levels))]
    # a null level (no NAICS) counts as its own null "group": never picked, since when(...).then(null) is null
    return x.select("date", "sec_id", pl.coalesce(pick).alias("group"))


def build_features_pv13(client: LakeClient, years: range = DEFAULT_YEARS, fields: set[str] | None = None) -> list[str]:
    """Build the pv13 sector groups into the local mirror year by year, uploading every file written."""
    want = [f for f in FIELDS if fields is None or f in fields]
    unknown = sorted(set(fields or ()) - set(FIELDS))
    if unknown:
        raise ValueError(f"not pv13 sector-group fields: {', '.join(unknown)}")
    client.mirror(ID_MAP_KEY)
    client.mirror(COMPANY_PREFIX)
    company = pl.read_parquet(sorted(Path(client.local_path(COMPANY_PREFIX)).glob("*.parquet")),
                              columns=["gvkey", "naics"])
    links = naics_links(pl.read_parquet(client.local_path(ID_MAP_KEY)), company)
    out_root = client.local_path(UPLOAD_PREFIX.rstrip("/"))
    meta0 = {"kind": "MATRIX", "dataset": DATASET, "git_commit": _git_commit(),
             "built_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    written: list[str] = []
    for year in years:
        sub_key = f"{UPLOAD_PREFIX}subindustry/year={year}.parquet"
        if not client.list_keys(sub_key):
            continue
        sub = pl.read_parquet(client.mirror(sub_key))
        cols = [int(c) for c in sub.columns[1:]]
        long = (sub.unpivot(index="date", variable_name="sec_id", value_name="sub")
                .with_columns(pl.col("sec_id").cast(pl.Int64), pl.col("sub").cast(pl.Int64))
                .filter(pl.col("sub").is_not_null()))
        nx = (long.join(links, on="sec_id", how="left")
              .filter(pl.col("lo").is_null() | ((pl.col("date") >= pl.col("lo")) & (pl.col("date") <= pl.col("hi"))))
              .group_by("date", "sec_id").agg(pl.col("naics6").drop_nulls().first()))
        codes = long.join(nx, on=["date", "sec_id"], how="left")
        universes: dict[str, pl.DataFrame | None] = {"ALL": None}
        for f in want:
            r = recipe(f)
            u = r["universe"]
            if u not in universes:
                key = f"{UNIVERSE_PREFIX}{u.lower()}/year={year}.parquet"
                universes[u] = pl.read_parquet(client.mirror(key), columns=["date", "sec_id"]).with_columns(
                    pl.col("sec_id").cast(pl.Int64)) if client.list_keys(key) else pl.DataFrame(
                    schema={"date": pl.Date, "sec_id": pl.Int64})
            g = assign(codes, universes[u], r["base"], r["min"]).rename({"group": f})
            wide = sub.select("date").join(_to_wide(g, f, cols), on="date", how="left") if g.height else None
            if wide is None:
                continue
            _write(wide, f, out_root, year, {**meta0, "rule": {**r, "recipe": "see module doc",
                                                              "inputs": [sub_key, COMPANY_PREFIX, ID_MAP_KEY]}})
            for suffix in ("parquet", "meta.json"):
                path = out_root / f / f"year={year}.{suffix}"
                client.put_file(path, f"{UPLOAD_PREFIX}{f}/{path.name}")
            if f not in written:
                written.append(f)
        log.info("%d: %d pv13 fields", year, len(want))
    return written
