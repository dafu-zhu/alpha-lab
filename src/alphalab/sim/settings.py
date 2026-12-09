"""BRAIN simulation settings (JSON-key attribute names) and the simulator's calibratable conventions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from alphalab.build.universe import UniverseRule

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"  # the repository's configs/, whatever the cwd
CONVENTIONS_PATH = CONFIG_DIR / "sim_conventions.yaml"

_NEUT_LABELS = {"MARKET": "Market", "SECTOR": "Sector", "INDUSTRY": "Industry",
                "SUBINDUSTRY": "Subindustry", "NONE": "None"}


@dataclass(frozen=True)
class SimSettings:
    region: str = "USA"
    universe: str = "TOP3000"
    delay: int = 1
    decay: int = 0
    neutralization: str = "MARKET"
    truncation: float = 0.08
    pasteurization: str = "ON"
    nanHandling: str = "OFF"
    unitHandling: str = "VERIFY"
    startDate: str = "2014-01-01"
    endDate: str = "2023-12-31"

    @classmethod
    def from_brain(cls, d: dict) -> SimSettings:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_brain(self) -> dict:
        return asdict(self)

    def ui_block(self) -> str:
        return "\n".join([
            f"Region: {self.region}",
            f"Universe: {self.universe}",
            f"Delay: {self.delay}",
            f"Decay: {self.decay}",
            f"Neutralization: {_NEUT_LABELS.get(self.neutralization, self.neutralization.title())}",
            f"Truncation: {self.truncation}",
            f"Pasteurization: {self.pasteurization.title()}",
            f"NaN Handling: {self.nanHandling.title()}",
            f"Unit Handling: {self.unitHandling.title()}",
        ])

    def key(self, dates: bool = True) -> str:
        """sha1 of the settings JSON; ``dates=False`` leaves out ``startDate``/``endDate`` (the pool's identity)."""
        d = self.to_brain()
        if not dates:
            d.pop("startDate"), d.pop("endDate")
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Conventions:
    pnl_lag: int = 1
    decay_stage: str = "before_neutralize"
    truncation_mode: str = "clip_rescale_iter"
    price_adjustment: str = "backadjusted"
    vwap_source: str = "rth"
    execution: str = "close"  # "vwap": a session's trades fill at its vwap and are marked to its close (engine)
    pasteurize_inputs: bool = True  # pasteurization ON also masks non-group inputs to the universe before the DSL
    # where that mask applies (engine docstring step 3): "inputs" nulls each input row outside its row's members;
    # "operators" (BRAIN, calibration batch 4 D02) leaves inputs unmasked, so time-series operators read the history
    # from before a stock joined, and masks only what cross-sectional and group operators see, row by row
    pasteurize_scope: str = "inputs"
    annualization: int = 250  # BRAIN (calibrated: sim/metrics.py)
    booksize: float = 20_000_000.0
    excluded_windows: tuple[tuple[str, str], ...] = (("2020-03-02", "2020-03-31"),)
    universe_rule: UniverseRule = field(default_factory=UniverseRule)

    @classmethod
    def load(cls, path: str | Path = CONVENTIONS_PATH) -> Conventions:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "excluded_windows" in d:
            d["excluded_windows"] = tuple((a, b) for a, b in d["excluded_windows"])
        if "universe_rule" in d:
            u = dict(d["universe_rule"])
            if "eligible_subtypes" in u:
                u["eligible_subtypes"] = frozenset(u["eligible_subtypes"])
            if "size_buffers" in u:  # yaml has no tuples: [[size, buffer], ...]
                u["size_buffers"] = tuple((int(k), float(b)) for k, b in u["size_buffers"])
            d["universe_rule"] = UniverseRule(**u)
        return cls(**d)

    def to_yaml(self) -> str:
        d = asdict(self)
        d["excluded_windows"] = [list(w) for w in self.excluded_windows]
        d["universe_rule"]["eligible_subtypes"] = sorted(self.universe_rule.eligible_subtypes)
        d["universe_rule"]["size_buffers"] = [[int(k), float(b)] for k, b in self.universe_rule.size_buffers]
        return yaml.safe_dump(d, sort_keys=False)

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml(), encoding="utf-8")
