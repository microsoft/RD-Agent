import unittest

import pandas as pd

from rdagent.components.coder.factor_coder.eva_utils import (
    FactorEqualValueRatioEvaluator,
)


class FixedFrameEvaluator(FactorEqualValueRatioEvaluator):
    def __init__(self, value):
        self.gt = pd.DataFrame({"factor": [0.0]})
        self.gen = pd.DataFrame({"factor": [value]})

    def _get_df(self, gt_implementation, implementation):
        return self.gt, self.gen


class FactorValueToleranceTest(unittest.TestCase):
    def test_difference_equal_to_tolerance_is_not_described_as_more(self):
        message, accuracy = FixedFrameEvaluator(1e-6).evaluate(None, None)

        self.assertEqual(accuracy, 0.0)
        self.assertIn("Some values differ by at least the tolerance of 1e-6.", message)


if __name__ == "__main__":
    unittest.main()
