import math
import statistics
import unittest
from numerical_regression import *

class NumericalRegressionTests(unittest.TestCase):
    def test_references(self):
        self.assertAlmostEqual(sample_variance([1,2,3,4.5])[0],statistics.variance([1,2,3,4.5]))
        self.assertEqual(linear_regression([-1,0,1,2],[1,3,5,7]),[2,3])
    def test_nan_ordering_regression(self):
        self.assertTrue(naive_abs([float("nan")],[1.])[0])
        self.assertFalse(finite_aware([float("nan")],[1.])[0])
    def test_infinite_relative_regression(self):
        for x in [float("inf"),float("-inf")]:
            self.assertTrue(naive_symmetric([x],[1.])[0])
            self.assertFalse(naive_abs([x],[1.])[0])
            self.assertFalse(finite_aware([x],[1.])[0])
    def test_finite_gate_and_json(self):
        r=run_regression()
        self.assertEqual(len(r["fixtures"]),16)
        self.assertEqual(r["summary"]["naive_abs"]["invalid_accepted"],2)
        self.assertEqual(r["summary"]["naive_symmetric"]["invalid_accepted"],6)
        self.assertEqual(r["summary"]["finite_aware"]["invalid_rejected"],12)
        self.assertEqual(r["summary"]["finite_aware"]["valid_accepted"],4)
        self.assertTrue(all(x["grades"]["finite_aware"]["decision_correct"] for x in r["fixtures"]))
        json.dumps(r,allow_nan=False)

if __name__=="__main__":unittest.main()
