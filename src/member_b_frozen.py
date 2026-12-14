"""Explicit opt-in access to frozen Member B scoring, independent of the pipeline."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from config.quality import NOISE_FUSIONS, QualityConfig
from src.quality import evaluate_quality_batch

MANIFEST = Path(__file__).resolve().parents[1] / "config" / "member_b_frozen.json"


@dataclass(frozen=True)
class FrozenCandidate:
    config: QualityConfig
    noise_method: str | None = None

    @property
    def scoring_config(self) -> QualityConfig:
        """Materialize the optional fusion without altering the stored base configuration."""
        return replace(self.config, noise_fusion=self.noise_method) if self.noise_method else self.config


def load_frozen_candidates() -> dict[str, FrozenCandidate]:
    """Load the published candidate parameters without fitting or changing defaults."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["schema"] != 1:
        raise ValueError("Unsupported Member B frozen configuration schema")
    candidates = {}
    for name, values in manifest["variants"].items():
        if "archived_fold" in values:
            settings = manifest["E03_archived_folds"][str(values["archived_fold"])]
            candidate = FrozenCandidate(QualityConfig(**manifest["shared"], **settings))
        elif "base" in values:
            method = values["noise_method"]
            if tuple(values["noise_parameters"]) != NOISE_FUSIONS[method]:
                raise ValueError(f"Frozen noise parameters have drifted: {name}")
            candidate = FrozenCandidate(candidates[values["base"]].config, method)
        else:
            candidate = FrozenCandidate(QualityConfig(**manifest["shared"], **values))
        candidates[name] = candidate
    return candidates


def score_frozen_batch(
    records: Iterable[Mapping[str, Any]], candidate: FrozenCandidate,
) -> list[dict]:
    """Use A's records and preserve its failures and image identifiers."""
    return evaluate_quality_batch(records, config=candidate.scoring_config)
