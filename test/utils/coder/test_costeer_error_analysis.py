import unittest
from types import SimpleNamespace

from rdagent.components.coder.CoSTEER.knowledge_management import CoSTEERRAGStrategyV2
from rdagent.components.knowledge_management.graph import UndirectedGraph

# Python 3.11+ prints a marker line under the failing expression.
TRACEBACK_WITH_MARKERS = """Traceback (most recent call last):
  File "/work/main.py", line 3, in <module>
    value = 12 / 0
            ~~~^~~
ZeroDivisionError: division by zero
"""
TRACEBACK_WITHOUT_MARKERS = TRACEBACK_WITH_MARKERS.replace("            ~~~^~~\n", "")
EXPECTED = ["ErrorType: ZeroDivisionError\nError line: value = 12 / 0"]


class CoSTEERErrorAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.strategy = object.__new__(CoSTEERRAGStrategyV2)
        self.strategy.knowledgebase = SimpleNamespace(graph=UndirectedGraph())

    def test_traceback_without_markers(self):
        self.assertEqual(self.strategy.analyze_error(TRACEBACK_WITHOUT_MARKERS), EXPECTED)

    def test_traceback_with_position_markers(self):
        self.assertEqual(self.strategy.analyze_error(TRACEBACK_WITH_MARKERS), EXPECTED)

    def test_unrecognised_feedback_stays_undefined(self):
        self.assertEqual(self.strategy.analyze_error("something went wrong"), ["Undefined Error"])


if __name__ == "__main__":
    unittest.main()
