from unittest.mock import patch

import pytest

from rdagent.components.coder.CoSTEER.knowledge_management import (
    CoSTEERQueriedKnowledgeV2,
)
from rdagent.components.coder.factor_coder import FactorCoSTEER
from rdagent.components.coder.factor_coder.factor import FactorFBWorkspace, FactorTask
from rdagent.core.exception import CoderError
from rdagent.core.experiment import Experiment


@pytest.mark.offline
def test_queried_knowledge_defaults_are_not_shared() -> None:
    first = CoSTEERQueriedKnowledgeV2()
    second = CoSTEERQueriedKnowledgeV2()

    first.success_task_to_knowledge_dict["task"] = object()
    first.failed_task_info_set.add("task")
    first.task_to_former_failed_traces["task"] = ([], None)
    first.task_to_similar_task_successful_knowledge["task"] = []
    first.task_to_similar_error_successful_knowledge["task"] = []

    assert not second.success_task_to_knowledge_dict
    assert not second.failed_task_info_set
    assert not second.task_to_former_failed_traces
    assert not second.task_to_similar_task_successful_knowledge
    assert not second.task_to_similar_error_successful_knowledge


def _run_failing_develop(coder: FactorCoSTEER) -> int:
    task = FactorTask("SMA5", "Five-day moving average of close", "Mean($close, 5)")
    ev = coder.evaluator.single_evaluator
    with (
        patch.object(
            coder.evolving_strategy,
            "implement_one_task",
            return_value={"factor.py": "pass\n"},
        ) as implement,
        patch.object(FactorFBWorkspace, "execute", return_value=("No output", None)),
        patch.object(ev.code_evaluator, "evaluate", return_value=("No output", None)),
        patch.object(ev.final_decision_evaluator, "evaluate", return_value=(False, "No output")),
    ):
        with pytest.raises(CoderError, match="All tasks are failed"):
            coder.develop(Experiment(sub_tasks=[task]))
        return implement.call_count


@pytest.mark.offline
def test_fresh_factor_costeer_does_not_inherit_failed_tasks(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    first = FactorCoSTEER(scen=None)
    for _ in range(3):
        _run_failing_develop(first)

    second = FactorCoSTEER(scen=None)
    assert second.rag.knowledgebase is not first.rag.knowledgebase
    assert not second.rag.knowledgebase.working_trace_knowledge
    assert not second.rag.knowledgebase.success_task_to_knowledge_dict
    assert _run_failing_develop(second) > 0
