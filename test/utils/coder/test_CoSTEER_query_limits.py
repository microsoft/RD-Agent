import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rdagent.components.coder.CoSTEER import knowledge_management as km
from rdagent.components.coder.CoSTEER.config import CoSTEERSettings

TARGET = "current task"


class CoSTEERQueryLimitsTest(unittest.TestCase):
    """The query limits are the maximum number of examples, also when they are zero."""

    def setUp(self):
        self.evo = SimpleNamespace(sub_tasks=[SimpleNamespace(get_task_information=lambda: TARGET)])
        self.failed = [SimpleNamespace(name=i, feedback=SimpleNamespace(return_checking=False)) for i in range(4)]

    def query(self, knowledge_base, **settings):
        with (
            patch.object(km.CoSTEERRAGStrategyV2, "load_or_init_knowledge_base", return_value=knowledge_base),
            patch.object(km, "calculate_embedding_distance_between_str_list", return_value=[[1.0, 0.9, 0.8, 0.7]]),
        ):
            return km.CoSTEERRAGStrategyV2(CoSTEERSettings(**settings)).query(self.evo, [])

    def test_query_limits(self):
        for gt_count in (0, 1, 4):
            solved = {
                str(i): SimpleNamespace(name=i, feedback=SimpleNamespace(final_decision_based_on_gt=i < gt_count))
                for i in range(4)
            }
            knowledge_base = SimpleNamespace(
                success_task_to_knowledge_dict=solved,
                task_to_component_nodes={TARGET: []},
                working_trace_knowledge={TARGET: self.failed},
                working_trace_error_analysis={},
            )
            for limit in (0, 1, 2, 4):
                with self.subTest(gt_count=gt_count, limit=limit):
                    result = self.query(
                        knowledge_base,
                        v2_query_component_limit=limit,
                        v2_query_former_trace_limit=limit,
                    )
                    self.assertEqual(len(result.task_to_former_failed_traces[TARGET][0]), limit)
                    self.assertEqual(len(result.task_to_similar_task_successful_knowledge[TARGET]), limit)


if __name__ == "__main__":
    unittest.main()
