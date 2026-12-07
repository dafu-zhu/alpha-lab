"""Synthetic FeatureStore builders shared by the sim tests (layout as read by ``FeatureStore``)."""

from datetime import date
from pathlib import Path

import json

import polars as pl
from hypothesis import strategies as st

from alphalab.build.features_pv1 import write_wide
from alphalab.build.universe import UniverseRule, rule_meta


def write_calendar(root: Path, dates: list[date]) -> None:
    cal = Path(root) / "master" / "calendar.parquet"
    cal.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": dates, "source": "x"}).write_parquet(cal)


def put_field(root: Path, field: str, rows, dtype=pl.Float64) -> None:
    """Write ``field`` from (date, sec_id, value) rows, one year file per calendar year."""
    df = pl.DataFrame(
        {"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows], field: [r[2] for r in rows]},
        schema={"date": pl.Date, "sec_id": pl.Int64, field: dtype},
    )
    for y in sorted(df["date"].dt.year().unique().to_list()):
        write_wide(df.filter(pl.col("date").dt.year() == y), field, Path(root) / "features")


def put_matrix(root: Path, field: str, dates: list[date], mat, sec_ids=(1, 2, 3, 4), dtype=pl.Float64) -> None:
    """Write ``field`` from a dates × sec_ids matrix; ``None`` entries are absent rows (null)."""
    rows = [(d, s, v) for d, row in zip(dates, mat, strict=True) for s, v in zip(sec_ids, row, strict=True)
            if v is not None]
    put_field(root, field, rows, dtype)


def put_universe(root: Path, name: str, rows, rule: UniverseRule | None = UniverseRule()) -> None:
    """Write universe ``name`` membership from (date, sec_id) rows, with a meta JSON recording ``rule`` (none if
    ``rule`` is None), as ``write_universes`` does."""
    df = pl.DataFrame(
        {"date": [r[0] for r in rows], "sec_id": [r[1] for r in rows]},
        schema={"date": pl.Date, "sec_id": pl.Int64},
    )
    for y in sorted(df["date"].dt.year().unique().to_list()):
        p = Path(root) / "universe" / name.lower() / f"year={y}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.filter(pl.col("date").dt.year() == y).write_parquet(p)
        if rule is not None:
            p.with_name(f"year={y}.meta.json").write_text(json.dumps({"rule": rule_meta(rule)}))


class FakeLake:
    """Fake ``LakeClient``: ``remote`` S3 key -> (bytes, ETag); ``mirror`` writes each file with its ETag sidecar."""

    def __init__(self, mirror_root, remote):
        self.mirror_root, self.remote, self.mirrored, self.listings = mirror_root, remote, [], 0

    def list_keys(self, prefix):
        from alphalab.lake.client import KeyInfo
        self.listings += 1
        return [KeyInfo(k, len(b), e) for k, (b, e) in self.remote.items() if k.startswith(prefix)]

    def list_dirs(self, prefix):
        return sorted({k[len(prefix):].split("/")[0] for k in self.remote if k.startswith(prefix)})

    def local_path(self, key):
        return self.mirror_root / key

    def mirror(self, prefix, suffixes=(".parquet", ".json")):
        self.mirrored.append(prefix)
        for k, (b, e) in self.remote.items():
            if k.startswith(prefix) and k.endswith(suffixes):
                p = self.local_path(k)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b)
                p.with_name(p.name + ".etag").write_text(e)
        return self.local_path(prefix)


# --- multi-statement expressions for property tests: (kind, target, target2, reads) statements ---
KINDS = ("expr", "assign", "chain", "tuple", "augassign")
EVALUATED = ("expr", "assign", "chain", "tuple")  # the kinds the DSL evaluator runs (it rejects +=)


def programs(names, kinds=KINDS, min_reads=0):
    """Programs over ``names``: 1-5 statements, each an expression (``kind`` "expr"), ``t = ...`` ("assign"),
    ``t = t2 = ...`` ("chain"), ``t, t2 = ...`` ("tuple") or ``t += ...`` ("augassign") reading 0-3 (at least
    ``min_reads``) of the names."""
    reads = st.lists(st.sampled_from(names), min_size=min_reads, max_size=3)
    stmt = st.tuples(st.sampled_from(kinds), st.sampled_from(names), st.sampled_from(names), reads)
    return st.lists(stmt, min_size=1, max_size=5)


def render(program, sep="; ") -> str:
    out = []
    for kind, t, t2, reads in program:
        rhs = " + ".join(f"rank({r})" for r in reads) or "1"
        out.append({"expr": rhs, "assign": f"{t} = {rhs}", "chain": f"{t} = {t2} = {rhs}",
                    "tuple": f"{t}, {t2} = {rhs}", "augassign": f"{t} += {rhs}"}[kind])
    return sep.join(out)


def free_reads(program) -> set[str]:
    """What a run of ``program`` reads from its inputs, statement by statement, as the DSL evaluator binds names:
    only ``t = ...`` and the first target of ``t = t2 = ...`` bind (after the right side is read); ``t, t2 = ...``
    binds nothing; ``t += ...`` reads ``t``."""
    free, bound = set(), set()
    for kind, t, _t2, reads in program:
        free |= (set(reads) | ({t} if kind == "augassign" else set())) - bound
        if kind in ("assign", "chain"):
            bound.add(t)
    return free
