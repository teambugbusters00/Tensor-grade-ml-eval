"""Reproduce the validation-best individual HistGB and export safe JSON weights.

This fixed configuration was selected by validation AP in compare_models.py.
No additional hyperparameter choice or tuning uses test or OOD results.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

# Both the standalone workspace and a repo-root checkout are supported.
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT if (ROOT / "risk_features_train.csv").exists() else ROOT.parent / "tensorgrade-lab"
if str(DEFAULT_DATA) not in sys.path:
    sys.path.insert(0, str(DEFAULT_DATA))

from advanced_model import predict_advanced
from risk_model import FEATURE_NAMES, SPLITS, transform

CONFIG = {
    "max_leaf_nodes": 7,
    "min_samples_leaf": 40,
    "learning_rate": 0.05,
    "max_iter": 100,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 1234,
}
SELECTED_NAME = "hist_boost_l7_leaf40_lr0.05_it100"


def read_cohort(data: Path):
    frames = {split: pd.read_csv(data / f"risk_features_{split}.csv") for split in SPLITS}
    for left, right in itertools.combinations(frames.values(), 2):
        if set(left.task_id) & set(right.task_id):
            raise ValueError("task leakage between splits")
    raw = {
        split: frame[list(FEATURE_NAMES)].to_numpy(dtype=float)
        for split, frame in frames.items()
    }
    transformed = {
        split: np.asarray([transform(row.tolist()) for row in values])
        for split, values in raw.items()
    }
    labels = {split: frame.late_failure.to_numpy() for split, frame in frames.items()}
    return frames, raw, transformed, labels


def encode_model(model: HistGradientBoostingClassifier) -> dict[str, Any]:
    """Serialize the numeric tree layout, without pickle or sklearn at serving time."""
    trees = []
    for stage in model._predictors:
        if len(stage) != 1:
            raise ValueError("only binary classifiers are supported")
        nodes = []
        for node in stage[0].nodes:
            if node["is_leaf"]:
                nodes.append(float(node["value"]))
            else:
                if node["is_categorical"]:
                    raise ValueError("categorical splits are not supported")
                nodes.append([
                    int(node["feature_idx"]), float(node["num_threshold"]),
                    int(node["left"]), int(node["right"]),
                ])
        trees.append(nodes)
    return {
        "schema_version": "1.0",
        "model": "HistGradientBoostingClassifier",
        "sklearn_version": sklearn.__version__,
        "feature_names": list(FEATURE_NAMES),
        "base_logit": float(model._baseline_prediction[0, 0]),
        "trees": trees,
        "configuration": CONFIG,
    }


def verify_all_rows(model, artifact, raw, transformed, labels):
    """Check exported stdlib inference against sklearn on every cohort candidate."""
    parity = {}
    probabilities = {}
    for split in SPLITS:
        expected = model.predict_proba(transformed[split])[:, 1]
        actual = np.asarray([predict_advanced(row.tolist(), artifact) for row in raw[split]])
        error = float(np.max(np.abs(actual - expected)))
        if not np.allclose(actual, expected, rtol=0, atol=1e-12):
            raise AssertionError(f"inference parity failed for {split}: {error}")
        parity[split] = {
            "rows": len(actual), "max_abs_error": error,
            "average_precision": float(average_precision_score(labels[split], actual)),
        }
        probabilities[split] = expected
    return parity, probabilities


def build(data: Path, comparison: Path, destination: Path):
    frames, raw, transformed, labels = read_cohort(data)
    model = HistGradientBoostingClassifier(**CONFIG)
    model.fit(transformed["train"], labels["train"])
    artifact = encode_model(model)
    parity, probabilities = verify_all_rows(model, artifact, raw, transformed, labels)

    experiment = json.loads(comparison.read_text())
    metrics = experiment["results"][SELECTED_NAME]
    for split, result in metrics.items():
        if abs(parity[split]["average_precision"] - result["ap"]) > 1e-12:
            raise AssertionError(f"publication metric mismatch for {split}")

    main_report = json.loads((data / "risk_report.json").read_text())
    lookup = {
        example_id: i for i, example_id in enumerate(frames["test"].source_example_id)
    }
    showcase = []
    for original in main_report["showcase_examples"]:
        row = dict(original)
        index = lookup[row["source_example_id"]]
        if not np.array_equal(raw["test"][index], row["feature_values"]):
            raise AssertionError("showcase feature mismatch")
        row["primary_probability"] = row.pop("stored_probability")
        row["stored_probability"] = float(probabilities["test"][index])
        showcase.append(row)
    report = {
        "schema_version": "1.0",
        "model": "HistGradientBoosting (experimental comparator)",
        "status": "experimental",
        "selection": "Best individual nonlinear model by validation average precision",
        "warning": "The primary model remains the deployed logistic classifier. This HGB model has lower in-domain AP and lower PyTorch OOD top-20% recall. It must not be used as the correctness grader.",
        "configuration": CONFIG,
        "feature_names": list(FEATURE_NAMES),
        "threshold_rule": "fixed validation-selected top-20% threshold retained for held-out partitions",
        "metrics": metrics,
        "primary_metrics": experiment["results"]["logistic_C0.01"],
        "length_baseline_metrics": experiment["results"]["length-only"],
        "cohort_parity": {
            "method": "stdlib numeric JSON inference vs sklearn predict_proba, absolute tolerance 1e-12, all rows",
            "total_rows": sum(item["rows"] for item in parity.values()),
            "partitions": parity,
        },
        "showcase_examples": showcase,
        "provenance": {
            "dataset": main_report["source_dataset"],
            "pack_revision": main_report["pack_revision"],
            "upstream_revision": main_report["upstream_revision"],
            "scope": "Exploratory follow-up on previously viewed holdouts; no test-driven hyperparameter tuning.",
        },
    }
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in (("advanced_weights.json", artifact), ("advanced_report.json", report)):
        (destination / name).write_text(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(report["cohort_parity"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--comparison", type=Path, default=ROOT / "comparison_report.json")
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.data, args.comparison, args.out)

