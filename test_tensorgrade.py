import unittest
from tensorgrade import *

class Tests(unittest.TestCase):
    def test_oracles(self):
        self.assertEqual(oracle("masked_attention",([[1.]],[[1.]],[[2.]],[[False]])), [[0.]])
        self.assertEqual(oracle("softmax",([[1e3,1e3]],)),[[.5,.5]])
        self.assertEqual(oracle("layernorm",([[3.,3.]],)),[[0.,0.]])
    def test_seeds_and_budget(self):
        self.assertFalse(set(DEV_SEEDS) & set(EVAL_SEEDS))
        for task in TASKS:
            a=probes(task,"random",103)
            b=probes(task,"property",103)
            self.assertEqual(a,probes(task,"random",103))
            self.assertEqual(b,probes(task,"property",103))
            self.assertEqual(a[:6],b[:6])
            self.assertEqual(len(a),len(b))
            self.assertEqual(len(a),BUDGET)
    def test_metamorphic_oracles(self):
        for task in TASKS:
            for seed in EVAL_SEEDS:
                for p in probes(task,"property",seed):
                    self.assertTrue(compare(oracle(task,p.args),p.expected)[0],p)
    def test_secondary_decimal_oracle(self):
        for task in TASKS:
            for seed in EVAL_SEEDS:
                for suite in SUITES:
                    for p in probes(task,suite,seed):
                        self.assertTrue(compare(decimal_oracle(task,p.args),p.expected)[0],p)
    def test_reference(self):
        for task in TASKS:
            for seed in (*DEV_SEEDS,*EVAL_SEEDS,131123):
                for suite in SUITES:
                    self.assertTrue(evaluate(task,"reference",probes(task,suite,seed),seed,suite)["accepted"])
    def test_report(self):
        r=benchmark("evaluation")
        self.assertEqual(r["stats"]["random"]["candidate_invocations"],r["stats"]["property"]["candidate_invocations"])
        self.assertEqual(r["stats"]["random"]["mutant_trials"],96)
        self.assertEqual(r["stats"]["property"]["correct_accepted"],24)
        self.assertGreaterEqual(r["stats"]["property"]["mutation_score"],r["stats"]["random"]["mutation_score"])
        self.assertEqual(r["family_cluster_summary"]["count"],12)
        self.assertEqual(r["family_cluster_summary"]["improved"],2)
        self.assertTrue(all(x["variant"]=="reference" or FAMILIES[x["task"]][x["variant"]]=="evaluation" for x in r["records"]))
    def test_failure_replay(self):
        ps=probes("softmax","property",101)
        r=evaluate("softmax","naive_exp",ps,101,"property")
        self.assertFalse(r["accepted"])
        self.assertIsNotNone(r["first_failure"]["inputs"])
        self.assertEqual(r["binary_reward"],0)
        self.assertGreater(r["shaped_reward"],0)

if __name__=="__main__":unittest.main()
