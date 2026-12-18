import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from rdagent.components.benchmark.eval_method import TestCases
from rdagent.scenarios.qlib.factor_experiment_loader.json_loader import (
    FactorTestCaseLoaderFromJsonFile,
)


def _factor(name: str) -> dict:
    return {
        name: {
            "description": f"{name} factor",
            "formulation": "x",
            "variables": {"x": "value"},
            "gt_code": "pass\n",
        }
    }


class TestCasesIsolationTest(unittest.TestCase):
    def test_default_lists_are_not_shared(self):
        first, second = TestCases(), TestCases()
        first.test_case_l.append("case")
        self.assertEqual(second.test_case_l, [])

    def test_json_loads_do_not_leak_into_each_other(self):
        with TemporaryDirectory() as tmp:
            paths = []
            for name in ("alpha", "beta"):
                path = Path(tmp) / f"{name}.json"
                path.write_text(json.dumps(_factor(name)))
                paths.append(path)

            alpha = FactorTestCaseLoaderFromJsonFile().load(paths[0])
            beta = FactorTestCaseLoaderFromJsonFile().load(paths[1])

        self.assertEqual([t.factor_name for t in alpha.target_task], ["alpha"])
        self.assertEqual([t.factor_name for t in beta.target_task], ["beta"])


if __name__ == "__main__":
    unittest.main()
