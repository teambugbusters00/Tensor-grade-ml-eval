"""Standard-library regressions over real measured logs and inference protocol."""
import hashlib
import json
import unittest
from pathlib import Path
from statistics import mean

from experiment_stats import analyze, build_report, paired_statistics, read_raw

ROOT=Path(__file__).resolve().parent

class ExperimentVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=read_raw(ROOT/("experiment_raw.json" if (ROOT/"experiment_raw.json").exists() else "experiment_raw.json.gz.b64"))
        cls.summary=build_report(cls.raw)

    def test_protocol_committed_checksum(self):
        self.assertEqual(hashlib.sha256((ROOT/"experiment_protocol.json").read_bytes()).hexdigest(),
                         self.raw["protocol_sha256"])
        self.assertTrue(self.raw["protocol"]["frozen_before_first_training"])

    def test_rl_actual_budgets_and_episode_values(self):
        cfg=self.raw["protocol"]["rl"]
        runs=self.raw["rl_runs"]
        self.assertEqual(len(runs),32)
        for run in runs:
            self.assertEqual(run["environment_steps"],cfg["steps"])
            self.assertEqual(run["transitions_used_for_updates"]+run["dropped_partial_transitions"],cfg["steps"])
            self.assertEqual(run["training_log"][-1]["steps"],cfg["steps"])
            self.assertEqual(len(run["eval_episode_returns"]),cfg["evaluation_episode_count"])
            self.assertAlmostEqual(run["metric"],mean(run["eval_episode_returns"]))
            self.assertTrue(all(1 <= r <= 500 for r in run["eval_episode_returns"]))
            self.assertTrue(all(s >= 8_000_000 for s in run["eval_episode_seeds"]))
            self.assertEqual(len(run["actor_checkpoint"]),4)
        groups={}
        for run in runs:
            groups.setdefault((run["stage"],run["seed"]),[]).append(run)
        seen=set()
        for pair in groups.values():
            self.assertEqual(len(pair),2)
            self.assertEqual(pair[0]["eval_episode_seeds"],pair[1]["eval_episode_seeds"])
            seeds=set(pair[0]["eval_episode_seeds"])
            self.assertFalse(seen&seeds)
            seen|=seeds

    def test_digits_actual_examples_and_predictions(self):
        runs=self.raw["digits_runs"]
        self.assertEqual(len(runs),32)
        cfg=self.raw["protocol"]["digits"]
        for run in runs:
            self.assertEqual(run["train_examples"],3058)
            self.assertEqual(run["epochs"],cfg["epochs"])
            self.assertEqual(len(run["training_log"]),20)
            count=765 if run["stage"]=="discovery" else 1797
            self.assertEqual(len(run["predictions"]),count)
            self.assertEqual(len(run["evaluation_correct"]),count)
            self.assertAlmostEqual(run["metric"],100*mean(run["evaluation_correct"]))
            self.assertTrue(all(c in (0,1) for c in run["evaluation_correct"]))
        self.assertEqual(self.raw["provenance"]["digit_splits"],{
            "official_train":3823,"development_train":3058,"validation":765,"official_test":1797})

    def test_discovery_confirmation_disjoint(self):
        for name in ("rl","digits"):
            exp=self.summary["experiments"][name]
            self.assertEqual(len(exp["discovery"]),6)
            self.assertEqual(len(exp["confirmation"]),10)
            self.assertFalse({p["seed"] for p in exp["discovery"]}&{p["seed"] for p in exp["confirmation"]})

    def test_paired_bootstrap_known_effects(self):
        for ds,verdict in (([3]*4,"supported"),([0]*4,"rejected_at_margin"),([-1,5,-1,5],"inconclusive")):
            result=paired_statistics(ds,1,repetitions=1000)
            self.assertEqual(result["verdict"],verdict)
        self.assertAlmostEqual(paired_statistics([3]*4,1,repetitions=100)["sign_flip_p"],.125)

    def test_measured_summary_regression(self):
        rl=self.summary["experiments"]["rl"]
        dg=self.summary["experiments"]["digits"]
        self.assertAlmostEqual(rl["confirmation_stats"]["mean"],159.755)
        self.assertAlmostEqual(dg["confirmation_stats"]["mean"],1.0294936004451885)
        self.assertAlmostEqual(rl["naive_max_discovery_delta"],322.45)
        self.assertAlmostEqual(dg["naive_max_discovery_delta"],1.8300653594771177)

if __name__=="__main__":
    unittest.main()
