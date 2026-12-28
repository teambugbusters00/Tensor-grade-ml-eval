"""Check safe inference, exported JSON parity, data split integrity and actual report."""
import csv
import json
from pathlib import Path
import unittest
from risk_model import ROOT,FEATURE_NAMES,SPLITS,static_features,predict,risk_summary

class RiskModelTests(unittest.TestCase):
    def test_static_only(self):
        # Parsing an arbitrary call must not execute it.
        raw=static_features("raise RuntimeError('never executed')","numpy")
        self.assertEqual(len(raw),len(FEATURE_NAMES))
        self.assertEqual(raw[FEATURE_NAMES.index("parse_ok")],1)
        self.assertEqual(raw[FEATURE_NAMES.index("library_numpy")],1)
        self.assertEqual(static_features("not valid [", "pytorch")[FEATURE_NAMES.index("parse_ok")],0)
    def test_json_inference(self):
        r=risk_summary()
        self.assertEqual(r["model"],"L2 logistic regression")
        for x in r["showcase_examples"]:
            self.assertAlmostEqual(x["recomputed_probability"],x["stored_probability"],places=11)
    def test_provenance_and_labels(self):
        r=json.loads((ROOT/"risk_report.json").read_text())
        groups={}
        for s in SPLITS:
            with (ROOT/f"risk_features_{s}.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertTrue(all(set(x)=={"source_example_id","task_id","library","late_failure",*FEATURE_NAMES} for x in rows))
            self.assertEqual(len(rows),r["metrics"][s]["samples"])
            self.assertEqual(sum(int(x["late_failure"]) for x in rows),r["metrics"][s]["late_failures"])
            groups[s]={x["task_id"] for x in rows}
        for i,a in enumerate(SPLITS):
            for b in SPLITS[i+1:]:self.assertFalse(groups[a]&groups[b])
        self.assertEqual(r["provenance"]["official_problem_ids"],1000)
        self.assertEqual(r["provenance"]["matched_task_ids"],999)
        self.assertEqual(r["metrics"]["test"]["model"]["fn"],45)
        self.assertEqual(r["metrics"]["ood_test"]["model_top20"]["late_failures_caught"],42)
    def test_bad_features(self):
        artifact=json.loads((ROOT/"risk_weights.json").read_text())
        with self.assertRaises(ValueError):predict([0.0],artifact)
        with self.assertRaises(ValueError):predict([float("nan")]*len(FEATURE_NAMES),artifact)

if __name__=="__main__":unittest.main()
