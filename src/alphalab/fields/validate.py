"""Probe validation of built fields against BRAIN: generate a probe batch, score the results into statuses.

The manifest is batch-5 format plus a ``field`` column (the probed field id; ``score_probes`` reads it).
Scores never reach the committed YAML: it only receives statuses; per-probe numbers go to a git-ignored report.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import polars as pl

from alphalab.fields.field_map import FieldSpec

REPLICATED_CORR = 0.95
APPROXIMATED_CORR = 0.80
_RANK = {"replicated": 2, "approximated": 1, "fail": 0}
_VALIDITY = {"replicated", "approximated", "unvalidated"}
ROUND_SIZE = 10


def family_key(spec: FieldSpec) -> tuple:
    return (spec.dataset, spec.family, spec.params.get("form")) if spec.family == "risk" \
        else (spec.dataset, spec.family)


def _group_label(key: tuple) -> str:
    return ":".join(str(k) for k in key if k is not None)


def _probes(spec: FieldSpec) -> list[str]:
    f = f"vec_avg({spec.id})" if spec.kind == "VECTOR" else spec.id
    return [f"rank({f})", f"-rank(ts_delta({f}, 63))"]


def probe_manifest(specs: dict[str, FieldSpec], catalog_csv: Path, per_family: int = 3) -> pl.DataFrame:
    counts = dict(pl.read_csv(catalog_csv).select("id", "alphaCount").iter_rows())
    fams: dict[tuple, list[FieldSpec]] = {}
    for s in specs.values():
        if s.family != "brain_only":
            fams.setdefault(family_key(s), []).append(s)
    rows = []
    for key in sorted(fams, key=str):
        top = sorted(fams[key], key=lambda s: (-(counts.get(s.id) or 0), s.id))[:per_family]
        for s in top:
            for expr, note in zip(_probes(s), ("level", "63-day change, negated"), strict=True):
                rows.append({"group": _group_label(key), "expression": expr, "field": s.id,
                             "question": f"{s.id}: {note} probe"})
    out = []
    for i, r in enumerate(rows):
        out.append({"id": f"F{i + 1:03d}", "round": i // ROUND_SIZE + 1, "group": r["group"],
                    "expression": r["expression"], "universe": "TOP3000", "decay": 0,
                    "neutralization": "MARKET", "truncation": 0.08, "question": r["question"],
                    "field": r["field"]})
    return pl.DataFrame(out, schema={"id": pl.Utf8, "round": pl.Int64, "group": pl.Utf8, "expression": pl.Utf8,
                                     "universe": pl.Utf8, "decay": pl.Int64, "neutralization": pl.Utf8,
                                     "truncation": pl.Float64, "question": pl.Utf8, "field": pl.Utf8})


def probe_sheet(manifest: pl.DataFrame, name: str = "batch6") -> str:
    n = manifest.height
    lines = [f"# BRAIN calibration {name.replace('batch', 'batch ')} ({n} simulations)", "",
             "Local only (this folder is git-ignored). Simulate each row; do not submit. "
             "No screenshots or renaming needed.", "",
             "**Default settings** (same as batches 1-5): Region USA · Universe TOP3000 · Delay 1 · Decay 0 · "
             "Neutralization Market · Truncation 0.08 · Pasteurization On · NaN handling Off · Unit handling "
             "Verify · Language Fast Expression · test period unchanged (2019–2023).", "",
             "Every row uses the default settings. Unit warnings are fine. If BRAIN rejects an expression, or a "
             "simulation finishes with no positions, skip it and tell me the ID. An empty result is an answer too.",
             ""]
    for rnd in sorted(manifest["round"].unique()):
        sub = manifest.filter(pl.col("round") == rnd)
        groups = ", ".join(dict.fromkeys(sub["group"]))
        lines += [f"## Round {rnd}: {groups}", "", "| Done | ID | Expression | Settings (change from default) |",
                  "|---|---|---|---|"]
        lines += [f"| [ ] | {r['id']} | `{r['expression']}` | default |" for r in sub.iter_rows(named=True)]
        lines.append("")
    lines += [f'When all rounds are done, say "{name} done" (and list any skipped IDs). I pull the results '
              f"read-only with\n`scripts/brain_pnl.py --manifest configs/brain_calibration/{name}.csv`.", ""]
    return "\n".join(lines)


def score_probes(fits: Sequence, manifest: pl.DataFrame) -> dict[str, str]:
    """field -> replicated / approximated / fail, from the worse of its probes' PnL correlations.

    A probe with no fit (not simulated) leaves its field unscored; a nan correlation (missing inputs) fails.
    """
    corr = {f.id: f.pnl_corr for f in fits}
    worst: dict[str, float] = {}
    unscored: set[str] = set()
    for pid, field in manifest.select("id", "field").iter_rows():
        if pid not in corr:
            unscored.add(field)
            continue
        c = -math.inf if math.isnan(corr[pid]) else corr[pid]
        worst[field] = min(worst.get(field, math.inf), c)
    out = {}
    for field, c in worst.items():
        if field in unscored:
            continue
        out[field] = "replicated" if c >= REPLICATED_CORR else "approximated" if c >= APPROXIMATED_CORR else "fail"
    return out


def apply_statuses(specs: dict[str, FieldSpec], scores: dict[str, str]) -> dict[str, FieldSpec]:
    """Family-wide statuses: a family takes the worst status among its probed fields; any failure leaves the
    whole family unchanged (a fix round follows). ``history_only`` is kept."""
    fam: dict[tuple, str] = {}
    for fid, st in scores.items():
        k = family_key(specs[fid])
        fam[k] = st if k not in fam or _RANK[st] < _RANK[fam[k]] else fam[k]
    out = {}
    for fid, s in specs.items():
        st = fam.get(family_key(s)) if s.family != "brain_only" else None
        if st in ("replicated", "approximated"):
            s = replace(s, status=(st, *[x for x in s.status if x not in _VALIDITY]))
        out[fid] = s
    return out


def failing_families(specs: dict[str, FieldSpec], scores: dict[str, str]) -> list[str]:
    return sorted({_group_label(family_key(specs[f])) for f, st in scores.items() if st == "fail"})
