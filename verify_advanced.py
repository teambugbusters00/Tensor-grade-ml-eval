"""Verify the saved JSON independently by retraining the fixed validation configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_advanced import CONFIG, DEFAULT_DATA, read_cohort, verify_all_rows
from sklearn.ensemble import HistGradientBoostingClassifier


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=root / "advanced_weights.json")
    args = parser.parse_args()
    _, raw, transformed, labels = read_cohort(args.data)
    model = HistGradientBoostingClassifier(**CONFIG).fit(transformed["train"], labels["train"])
    artifact = json.loads(args.weights.read_text())
    parity, _ = verify_all_rows(model, artifact, raw, transformed, labels)
    total = sum(entry["rows"] for entry in parity.values())
    if total != 7381:
        raise AssertionError(f"unexpected cohort rows: {total}")
    print(json.dumps({"verified_total_rows": total, "splits": parity}, indent=2))


if __name__ == "__main__":
    main()

