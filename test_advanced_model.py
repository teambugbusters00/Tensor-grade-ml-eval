"""Dependency-free serving checks for the experimental comparator."""
import math
import unittest

from advanced_model import advanced_summary, load_weights, predict_advanced
from risk_model import FEATURE_NAMES


class AdvancedModelTests(unittest.TestCase):
    def test_export_schema(self):
        artifact = load_weights()
        self.assertEqual(artifact["feature_names"], list(FEATURE_NAMES))
        self.assertEqual(len(artifact["trees"]), 100)
        for tree in artifact["trees"]:
            self.assertTrue(tree)
            for node in tree:
                if isinstance(node, (float, int)):
                    self.assertTrue(math.isfinite(node))
                else:
                    feature, threshold, left, right = node
                    self.assertTrue(0 <= feature < len(FEATURE_NAMES))
                    self.assertTrue(math.isfinite(threshold))
                    self.assertTrue(0 <= left < len(tree))
                    self.assertTrue(0 <= right < len(tree))

    def test_live_parity(self):
        report = advanced_summary()
        self.assertEqual(report["status"], "experimental")
        self.assertEqual(len(report["showcase_examples"]), 5)
        for row in report["showcase_examples"]:
            self.assertAlmostEqual(row["recomputed_probability"], row["stored_probability"], places=12)
            self.assertTrue(0 <= row["recomputed_probability"] <= 1)

    def test_numeric_input_checks(self):
        n = len(FEATURE_NAMES)
        raw = [0.0] * n
        self.assertTrue(0 <= predict_advanced(raw) <= 1)
        for invalid in ([0.0] * (n - 1), [float("nan")] + raw[1:], [-1.0] + raw[1:]):
            with self.assertRaises(ValueError):
                predict_advanced(invalid)

    def test_reported_replay(self):
        report = advanced_summary()
        parity = report["cohort_parity"]
        self.assertEqual(parity["total_rows"], 7381)
        self.assertEqual(sum(p["rows"] for p in parity["partitions"].values()), 7381)
        self.assertTrue(all(p["max_abs_error"] < 1e-12 for p in parity["partitions"].values()))

    def test_primary_not_replaced(self):
        report = advanced_summary()
        self.assertLess(report["metrics"]["test"]["ap"], report["primary_metrics"]["test"]["ap"])
        self.assertLess(report["metrics"]["ood_test"]["top20"]["caught"],
                        report["primary_metrics"]["ood_test"]["top20"]["caught"])


if __name__ == "__main__":
    unittest.main()

