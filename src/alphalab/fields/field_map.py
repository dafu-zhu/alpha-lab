"""The field map: BRAIN field id -> local build recipe (family + params + status). Committed as YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from alphalab.sim.settings import CONFIG_DIR

FIELD_MAP_PATH = CONFIG_DIR / "field_map.yaml"

STATUSES = {"replicated", "approximated", "unvalidated", "brain_only", "history_only"}
STATS = {"mean", "median", "high", "low", "std", "number", "up", "down"}

# family -> {param: allowed values, or None for free-form}
FAMILIES: dict[str, dict[str, set | None]] = {
    "compustat_item": {"table": {"q", "a"}, "item": None},
    "compustat_expr": {"table": {"q", "a"}, "expr": None},
    "ibes_stat": {"measure": None, "fpi": None, "stat": STATS},
    "ibes_actual": {"measure": None, "pdicity": {"ANN", "QTR"}},
    "ibes_guidance": {"measure": None, "pdicity": {"ANN", "QTR"}, "stat": {"mid", "min", "max"}},
    "ibes_flag": {"measure": None, "fpi": None},
    "risk": {"kind": {"beta", "correlation", "systematic", "unsystematic"},
             "window": {30, 60, 90, 360}, "form": {"share", "variance"}},
    "compustat_events": {"table": {"q", "a"}, "item": None},
    "option_iv": {"side": {"call", "put", "mean"}, "tenor": None},  # OptionMetrics stdopd (build/features_option8)
    "option_hv": {"kind": {"historical", "parkinson"}, "window": None},
    "option_pcr": {"measure": {"oi", "vol"}, "tenor": None},
    "option_breakeven": {"side": {"call", "put", "option"}, "tenor": None},  # OptionMetrics per-expiry aggregates
    "option_forward": {"tenor": None},  # stdopd forward (build/features_option9)
    "option_skew": {"tenor": None},  # 90% - 110% moneyness mean IV, per-contract quotes (build/features_option8)
    "ravenpack": {"score": None, "group": None},  # RavenPack DJ+PR daily means (build/features_news18)
    "xbrl_fact": {"freq": {"a", "q"}},  # SEC companyfacts, tags in configs/fnd2_xbrl.yaml (build/features_fnd2)
    # GICS / GICS x NAICS-6 groups rolled up below k universe members (build/features_pv13)
    "pv13_group": {"base": {"gics", "gics_naics"}, "min": None, "universe": {"TOP3000", "TOP1000", "TOP500", "ALL"}},
    "brain_only": {},
}


@dataclass(frozen=True)
class FieldSpec:
    id: str
    dataset: str
    kind: Literal["MATRIX", "VECTOR", "GROUP"]
    family: str
    params: dict
    status: tuple[str, ...]


def _validate(spec: FieldSpec) -> None:
    def bad(msg: str) -> ValueError:
        return ValueError(f"field {spec.id!r}: {msg}")

    if spec.kind not in ("MATRIX", "VECTOR", "GROUP"):
        raise bad(f"unknown kind {spec.kind!r}")
    allowed = FAMILIES.get(spec.family)
    if allowed is None:
        raise bad(f"unknown family {spec.family!r}")
    if set(spec.params) != set(allowed):
        raise bad(f"params {sorted(spec.params)} != {sorted(allowed)} for family {spec.family}")
    for k, vals in allowed.items():
        if vals is not None and spec.params[k] not in vals:
            raise bad(f"param {k}={spec.params[k]!r} not in {sorted(vals, key=str)}")
    bad_status = set(spec.status) - STATUSES
    if bad_status or not spec.status:
        raise bad(f"bad status {sorted(bad_status) or 'empty'}")


def load_field_map(path: Path = FIELD_MAP_PATH) -> dict[str, FieldSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    out: dict[str, FieldSpec] = {}
    for fid, d in raw.items():
        try:
            spec = FieldSpec(id=fid, dataset=d["dataset"], kind=d["kind"], family=d["family"],
                             params=dict(d.get("params") or {}), status=tuple(d["status"]))
        except (KeyError, TypeError) as e:
            raise ValueError(f"field {fid!r}: malformed entry ({e})") from e
        _validate(spec)
        out[fid] = spec
    return out


def dump_field_map(specs: dict[str, FieldSpec], path: Path) -> None:
    for spec in specs.values():
        _validate(spec)
    ordered = sorted(specs.values(), key=lambda s: (s.dataset, s.id))
    doc = {s.id: {"dataset": s.dataset, "kind": s.kind, "family": s.family,
                  "params": dict(s.params), "status": list(s.status)} for s in ordered}
    text = yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)
    Path(path).write_text(text, encoding="utf-8", newline="\n")
