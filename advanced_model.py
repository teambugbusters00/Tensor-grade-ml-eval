"""Trusted JSON inference for the experimental histogram-gradient boosting model."""
from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

from risk_model import FEATURE_NAMES, transform

ROOT = Path(__file__).resolve().parent
Artifact = dict[str, Any]


@lru_cache(maxsize=1)
def load_weights() -> Artifact:
    """Load only a local, versioned JSON file, never an executable model."""
    weights = json.loads((ROOT / "advanced_weights.json").read_text())
    if weights.get("schema_version") != "1.0" or weights.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("unsupported advanced feature artifact")
    return weights


def _leaf_value(features: list[float], tree: list, /) -> float:
    # A tree node is either a leaf value, or [feature, threshold, left, right].
    node = 0
    for _ in tree:
        current = tree[node]
        if isinstance(current, (int, float)):
            return float(current)
        feature, threshold, left, right = current
        node = left if features[feature] <= threshold else right
    raise ValueError("invalid or cyclic tree")


def predict_advanced(raw: list[float], artifact: Artifact | None = None) -> float:
    """Score the same nonnegative numerical features as the main logistic model."""
    weights = load_weights() if artifact is None else artifact
    if weights.get("feature_names") != list(FEATURE_NAMES):
        raise ValueError("unsupported advanced feature artifact")
    features = transform(raw)
    # sklearn exports leaf values with shrinkage already applied.
    logit = weights["base_logit"] + math.fsum(
        _leaf_value(features, tree) for tree in weights["trees"]
    )
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponent = math.exp(logit)
    return exponent / (1.0 + exponent)


def advanced_summary() -> Artifact:
    """Return real experimental metrics plus fresh inference on five fixed rows."""
    report = json.loads((ROOT / "advanced_report.json").read_text())
    weights = load_weights()
    for row in report["showcase_examples"]:
        row["recomputed_probability"] = predict_advanced(row["feature_values"], weights)
    return report

