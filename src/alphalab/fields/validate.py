"""Probe validation of built fields against BRAIN: generate a probe batch, score the results into statuses.

The manifest is batch-5 format plus a ``field`` column (the probed field id; ``score_probes`` reads it).
Scores never reach the committed YAML: it only receives statuses; per-probe numbers go to a git-ignored report.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import polars as pl

from alphalab.fields.field_map import FieldSpec, dump_field_map, load_field_map
from alphalab.utils.private import refuse_inside_git

REPLICATED_CORR = 0.95
APPROXIMATED_CORR = 0.80
_RANK = {"replicated": 2, "approximated": 1, "fail": 0}
_VALIDITY = {"replicated", "approximated", "unvalidated"}
ROUND_SIZE = 10
MAX_PROBES = 120  # manifest cap: above it, fewer fields per family (3, then 2, then 1)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
CAP_TOKEN = "cap_mm"  # features_fnd6.CAP_TOKEN (not imported: that module pulls the lake client)


def _buildable(spec: FieldSpec) -> bool:
    """A field with a recipe: neither its family nor any of its statuses is ``brain_only``."""
    return spec.family != "brain_only" and "brain_only" not in spec.status


def _fnd6_tag(table: str, names: set[str]) -> str:
    """Recipe path of a fundamental6 MATRIX field: ``ytd`` (a quarterly item ending in ``y``, differenced within the
    fiscal year: ``features_fnd6._is_ytd``), else ``cap`` (joins the session's ``cap_mm``), else ``plain``."""
    if table == "q" and any(n.endswith("y") for n in names if n != CAP_TOKEN):
        return "ytd"
    return "cap" if CAP_TOKEN in names else "plain"


def family_key(spec: FieldSpec) -> tuple:
    """The status-inheritance group: dataset, family and the recipe sub-path a probe can validate.

    compustat_item: table + ytd/plain (+ the id prefix of a Compustat view, ``fnd6_newqv1300_<item>``);
    compustat_expr: table + ytd/cap/plain; compustat_events: table + the id prefix before the item; ibes_stat: fpi + stat; ibes_actual: pdicity; ibes_guidance: pdicity + stat; ibes_flag:
    fpi; risk: kind + form; xbrl_fact: freq; pv13_group: base. Other families: (dataset, family).
    """
    p, fam = spec.params, spec.family
    if fam == "compustat_item":
        item = str(p.get("item", "")).lower()
        sub: tuple = (p.get("table"), _fnd6_tag(str(p.get("table")), {item}))
        view = spec.id[: -len(item) - 1] if item and spec.id.endswith("_" + item) else "fnd6"
        if view != "fnd6":  # a Compustat view is validated on its own
            sub += (view,)
    elif fam == "compustat_expr":
        sub = (p.get("table"), _fnd6_tag(str(p.get("table")), {n.lower() for n in _NAME.findall(str(p.get("expr")))}))
    elif fam == "compustat_events":
        item = str(p.get("item", ""))
        prefix = spec.id[: -len(item) - 1] if item and spec.id.endswith("_" + item) else spec.id
        sub = (p.get("table"), prefix)
    elif fam == "ibes_stat":
        sub = (f"fpi{p.get('fpi')}", p.get("stat"))
    elif fam == "ibes_actual":
        sub = (p.get("pdicity"),)
    elif fam == "ibes_guidance":
        sub = (p.get("pdicity"), p.get("stat"))
    elif fam == "ibes_flag":
        sub = (f"fpi{p.get('fpi')}",)
    elif fam == "risk":
        sub = (p.get("kind"), p.get("form"))
    elif fam == "pv13_group":  # min size and universe vary the same recipe
        sub = (p.get("base"),)
    elif fam == "option_iv":  # call, put and mean share one source and recipe
        sub = ()
    elif fam == "option_hv":
        sub = (p.get("kind"),)
    elif fam == "option_pcr":  # the all-expiry ratios (opvold) and the per-tenor ones (opprcd) differ in source
        sub = (p.get("measure"), "all" if p.get("tenor") == "all" else "tenor")
    elif fam == "option_breakeven":
        sub = (p.get("side"),)
    elif fam == "ravenpack":
        sub = (p.get("score"),)
    elif fam == "xbrl_fact":  # annual facts (10-K filing time) and quarterly ones (YTD differencing) differ
        sub = (p.get("freq"),)
    else:
        sub = ()
    return (spec.dataset, fam, *sub)


def _group_label(key: tuple) -> str:
    return ":".join(str(k) for k in key if k is not None)


def _probes(spec: FieldSpec) -> list[str]:
    if spec.kind == "GROUP":  # a grouping has no level to rank: the pure group probe (batch 13)
        return [f"group_mean(ts_sum(returns, 63), 1, {spec.id})"]
    f = f"vec_avg({spec.id})" if spec.kind == "VECTOR" else spec.id
    return [f"rank({f})", f"-rank(ts_delta({f}, 63))"]


def probe_manifest(specs: dict[str, FieldSpec], catalog_csv: Path, per_family: int = 3,
                   max_probes: int = MAX_PROBES, only: Collection[str] | None = None, prefix: str = "F",
                   supersedes: str | None = None) -> pl.DataFrame:
    """The probe batch: per family (``family_key``) its top ``per_family`` built fields by alphaCount, two probes
    each. When that exceeds ``max_probes`` probes, ``per_family`` drops (3 -> 2 -> 1) until it fits or is 1.

    A follow-up batch: ``only`` probes exactly these built fields (``per_family`` / ``max_probes`` do not apply; an
    unknown or ``brain_only`` id raises ValueError); ``prefix`` starts the ids (``G001``...); ``supersedes`` (probe
    ids, comma-separated) is written on every row: ``combine_manifests`` drops those probes when the batches are
    scored together."""
    counts = dict(pl.read_csv(catalog_csv).select("id", "alphaCount").iter_rows())
    if only is not None:
        bad = sorted(f for f in only if f not in specs or not _buildable(specs[f]))
        if bad:
            raise ValueError(f"not built fields (unknown or brain_only): {', '.join(bad)}")
        per_family, max_probes = len(specs), math.inf
    fams: dict[tuple, list[FieldSpec]] = {}
    for s in specs.values():
        if _buildable(s) and (only is None or s.id in only):
            fams.setdefault(family_key(s), []).append(s)
    ranked = {k: sorted(v, key=lambda s: (-(counts.get(s.id) or 0), s.id)) for k, v in fams.items()}

    def size(n: int) -> int:
        return sum(len(_probes(s)) for v in ranked.values() for s in v[:n])

    n = per_family
    while n > 1 and size(n) > max_probes:
        n -= 1
    rows = []
    for key in sorted(ranked, key=str):
        for s in ranked[key][:n]:
            for expr, note in zip(_probes(s), ("level", "63-day change, negated"), strict=True):
                rows.append({"group": _group_label(key), "expression": expr, "field": s.id,
                             "question": f"{s.id}: {note} probe"})
    out = []
    for i, r in enumerate(rows):
        out.append({"id": f"{prefix}{i + 1:03d}", "round": i // ROUND_SIZE + 1, "group": r["group"],
                    "expression": r["expression"], "universe": "TOP3000", "decay": 0,
                    "neutralization": "MARKET", "truncation": 0.08, "question": r["question"],
                    "field": r["field"]})
    df = pl.DataFrame(out, schema={"id": pl.Utf8, "round": pl.Int64, "group": pl.Utf8, "expression": pl.Utf8,
                                   "universe": pl.Utf8, "decay": pl.Int64, "neutralization": pl.Utf8,
                                   "truncation": pl.Float64, "question": pl.Utf8, "field": pl.Utf8})
    return df if supersedes is None else df.with_columns(supersedes=pl.lit(supersedes, dtype=pl.Utf8))


def combine_manifests(manifests: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Probe batches scored together: rows concatenated (columns unioned), minus every probe id named in any row's
    ``supersedes`` (comma-separated; e.g. a follow-up batch replacing probes that turned out uninformative).
    A probe id in two batches raises ValueError."""
    df = pl.concat(list(manifests), how="diagonal_relaxed")
    dup = df["id"].filter(df["id"].is_duplicated()).unique().sort().to_list()
    if dup:
        raise ValueError(f"probe ids in more than one batch: {', '.join(dup)}")
    gone: set[str] = set()
    if "supersedes" in df.columns:
        for cell in df["supersedes"].drop_nulls():
            gone |= {x.strip() for x in str(cell).split(",") if x.strip()}
    unknown = sorted(gone - set(df["id"]))
    if unknown:
        raise ValueError(f"superseded probe ids in no batch: {', '.join(unknown)}")
    return df.filter(~pl.col("id").is_in(sorted(gone)))


def probe_sheet(manifest: pl.DataFrame, name: str = "batch6", *, manifest_path: Path | None = None) -> str:
    n = manifest.height
    lines = [f"# BRAIN calibration {name.replace('batch', 'batch ')} ({n} simulations)", "",
             "Keep this batch private. Simulate each row; do not submit. "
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
    manifest_path = manifest_path or Path("configs/brain_calibration") / f"{name}.csv"
    lines += [f'When all rounds are done, say "{name} done" (and list any skipped IDs). I pull the results '
              f'read-only with\n`scripts/brain_pnl.py --manifest "{manifest_path}" --out "{manifest_path.parent}"`.', ""]
    return "\n".join(lines)


def _corr(fit) -> float:
    c = getattr(fit, "pnl_corr", math.nan)
    return math.nan if c is None else float(c)


def _status(c: float) -> str:
    return "fail" if c < APPROXIMATED_CORR else "replicated" if c >= REPLICATED_CORR else "approximated"


def _worst(fits: Sequence, manifest: pl.DataFrame) -> tuple[dict[str, float], set[str]]:
    """(field -> the worse of its probes' finite PnL correlations, fields with a probe that has none). A probe with
    no fit (not simulated) or a nan correlation (BRAIN's PnL empty or flat, ours flat, or local inputs missing) has
    no finite correlation."""
    corr = {f.id: _corr(f) for f in fits}
    worst: dict[str, float] = {}
    partial: set[str] = set()
    for pid, field in manifest.select("id", "field").iter_rows():
        c = corr.get(pid, math.nan)
        if not math.isfinite(c):
            partial.add(field)
            continue
        worst[field] = min(worst.get(field, math.inf), c)
    return worst, partial


def _decided(fits: Sequence, manifest: pl.DataFrame) -> dict[str, float]:
    """field -> worse finite correlation, for the fields a score decides on their own: any finite correlation below
    ``APPROXIMATED_CORR`` (fail), or every probe finite. Otherwise undecided (absent)."""
    worst, partial = _worst(fits, manifest)
    return {f: c for f, c in worst.items() if c < APPROXIMATED_CORR or f not in partial}


def score_probes(fits: Sequence, manifest: pl.DataFrame) -> dict[str, str]:
    """field -> replicated / approximated / fail, from the worse of its probes' PnL correlations (``_decided``)."""
    return {f: _status(c) for f, c in _decided(fits, manifest).items()}


def score_families(specs: dict[str, FieldSpec], fits: Sequence, manifest: pl.DataFrame) -> dict[str, str]:
    """Statuses judged per family (user ruling 2026-12-04: a family is judged by its typical field, not by its
    weakest one). The MEDIAN of the worse-probe correlations of a family's (``family_key``) completely scored fields
    (every probe finite) sets the status of each of its fields that has a finite probe. A family without a completely
    scored field, and a field that is not a built field of ``specs``, fall back to ``_decided`` field by field."""
    worst, partial = _worst(fits, manifest)
    decided = _decided(fits, manifest)

    def key(f: str) -> tuple | None:
        return family_key(specs[f]) if f in specs and _buildable(specs[f]) else None

    fams: dict[tuple, list[float]] = {}
    for f, c in worst.items():
        if f not in partial and key(f) is not None:
            fams.setdefault(key(f), []).append(c)
    median = {k: statistics.median(v) for k, v in fams.items()}
    out = {f: _status(median[key(f)]) for f in worst if key(f) in median}
    out |= {f: _status(c) for f, c in decided.items() if f not in out}
    return out


def _flat(pnl: pl.DataFrame | None) -> bool:
    """BRAIN's daily PnL is empty or constant (e.g. all zero: no positions)."""
    if pnl is None or pnl.is_empty():
        return True
    v = pnl["pnl"].drop_nulls()
    return v.len() < 2 or v.std() == 0


def probe_notes(fits: Sequence, manifest: pl.DataFrame, brain: Mapping,
                gap_dropped: Collection[str] = ()) -> dict[str, str]:
    """probe id -> why it is unscored ("" when its correlation is finite): ``not simulated``, ``BRAIN PnL empty
    or flat``, ``missing local data: <fields>``, ``nan correlation``, ``unscored: gap check`` (``gap_dropped``: BRAIN series that tripped the post-gap check)."""
    by_id = {f.id: f for f in fits}
    out = {}
    for pid in manifest["id"]:
        f = by_id.get(pid)
        if pid in gap_dropped:
            out[pid] = "unscored: gap check"
        elif f is None:
            out[pid] = "not simulated"
        elif math.isfinite(_corr(f)):
            out[pid] = ""
        elif pid in brain and _flat(brain[pid].pnl):
            out[pid] = "BRAIN PnL empty or flat"
        elif getattr(f, "missing", ()):
            out[pid] = "missing local data: " + ",".join(f.missing)
        else:
            out[pid] = "nan correlation"
    return out


def apply_statuses(specs: dict[str, FieldSpec], scores: dict[str, str]) -> dict[str, FieldSpec]:
    """Family-wide statuses: a family takes the worst status among its probed fields; a failing family goes back
    to ``unvalidated`` (a fix round follows; an earlier passing status no longer holds). ``history_only`` is kept. A field whose family or status holds
    ``brain_only`` is never given a validity status (and its score, if any, is ignored)."""
    fam: dict[tuple, str] = {}
    for fid, st in scores.items():
        if fid not in specs or not _buildable(specs[fid]):
            continue
        k = family_key(specs[fid])
        fam[k] = st if k not in fam or _RANK[st] < _RANK[fam[k]] else fam[k]
    out = {}
    for fid, s in specs.items():
        st = fam.get(family_key(s)) if _buildable(s) else None
        if st is not None:
            head = st if st in ("replicated", "approximated") else "unvalidated"
            s = replace(s, status=(head, *[x for x in s.status if x not in _VALIDITY]))
        out[fid] = s
    return out


def failing_families(specs: dict[str, FieldSpec], scores: dict[str, str]) -> list[str]:
    return sorted({_group_label(family_key(specs[f])) for f, st in scores.items()
                   if st == "fail" and f in specs and _buildable(specs[f])})


def final_statuses(specs: dict[str, FieldSpec], scores: dict[str, str]) -> dict[str, FieldSpec]:
    """After a family's fix round: every built field of a still-failing family becomes ``brain_only`` (its recipe
    and ``history_only`` are kept; ``_buildable`` is then False, so probes and scores skip it)."""
    bad = {family_key(specs[f]) for f, st in scores.items() if st == "fail" and f in specs and _buildable(specs[f])}
    out = {}
    for fid, s in specs.items():
        if _buildable(s) and family_key(s) in bad:
            s = replace(s, status=("brain_only", *[x for x in s.status if x == "history_only"]))
        out[fid] = s
    return out


def score_batch(manifest: pl.DataFrame, brain: Mapping, fit: Callable, field_map_path: Path,
                report_path: Path, gap_dropped: Collection[str] = (), final: bool = False) -> int:
    """``alab fields score``: fit every probe BRAIN returned (``fit(brain_alpha) -> AlphaFit``), write the per-probe
    report (``report_path``, outside Git because it carries correlations) and, when at least one field was scored, the
    statuses into ``field_map_path``. Returns the exit code: 1, with the YAML untouched, when no field was scored.
    ``final``: the fix round is over, so a still-failing family becomes ``brain_only`` (``final_statuses``)."""
    refuse_inside_git([report_path], "the field scores",
                      ". Set ALPHALAB_CALIB_DIR to a private folder outside the checkout.")
    fits = [fit(brain[pid]) for pid in manifest["id"] if pid in brain]
    scores = score_families(load_field_map(field_map_path), fits, manifest)
    notes = probe_notes(fits, manifest, brain, gap_dropped)
    by_id = {f.id: f for f in fits}
    corr = [(_corr(by_id[i]) if i in by_id else None) for i in manifest["id"]]
    report = manifest.with_columns(
        pnl_corr=pl.Series(corr, dtype=pl.Float64).fill_nan(None),
        missing=pl.Series([",".join(by_id[i].missing) if i in by_id else "" for i in manifest["id"]], dtype=pl.Utf8),
        note=pl.Series([notes[i] for i in manifest["id"]], dtype=pl.Utf8),
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report.write_csv(report_path)
    reasons: dict[str, int] = {}
    for n in notes.values():
        if n:
            key = "missing local data" if n.startswith("missing local data") else n
            reasons[key] = reasons.get(key, 0) + 1
    if reasons:
        print("unscored probes: " + ", ".join(f"{k}: {v}" for k, v in sorted(reasons.items())))
    if not scores:
        print(f"no field scored ({len(fits)} of {manifest.height} probes fitted, none with a finite correlation); "
              f"{field_map_path} left unchanged; see {report_path}")
        return 1
    specs = load_field_map(field_map_path)
    new = apply_statuses(specs, scores)
    dump_field_map(final_statuses(new, scores) if final else new, field_map_path)
    for st in ("replicated", "approximated", "fail"):
        print(f"{st}: {sum(v == st for v in scores.values())} fields")
    for fam in failing_families(specs, scores):
        if final:
            print(f"BRAIN-ONLY family (failed its fix round): {fam}")
        else:
            print(f"FAILING family (status unchanged, needs fix round): {fam}")
    return 0
