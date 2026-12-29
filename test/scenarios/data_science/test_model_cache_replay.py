from unittest.mock import Mock

import pytest

from rdagent.components.coder.CoSTEER.evaluators import CoSTEERSingleFeedback
from rdagent.components.coder.CoSTEER.evolvable_subjects import EvolvingItem
from rdagent.components.coder.CoSTEER.knowledge_management import (
    CoSTEERKnowledge,
    CoSTEERQueriedKnowledge,
)
from rdagent.components.coder.data_science.model import (
    ModelMultiProcessEvolvingStrategy,
)
from rdagent.components.coder.data_science.model.exp import ModelTask
from rdagent.core.experiment import FBWorkspace


@pytest.mark.offline
@pytest.mark.parametrize("removed", [False, True])
def test_cached_model_only_replays_its_own_file(tmp_path, removed):
    task = ModelTask(name="model_linear", description="update the linear model")
    previous = FBWorkspace()
    previous.workspace_path = tmp_path / "previous"
    previous.inject_files(**{"feature.py": "old", "model_tree.py": "obsolete"})
    if not removed:
        previous.inject_files(**{"model_linear.py": "cached"})
    knowledge = CoSTEERKnowledge(task, previous, CoSTEERSingleFeedback("", "", "", final_decision=True))
    query = CoSTEERQueriedKnowledge(success_task_to_knowledge_dict={task.get_task_information(): knowledge})

    current = FBWorkspace()
    current.workspace_path = tmp_path / "current"
    current.inject_files(**{"feature.py": "new", "model_linear.py": "original"})
    evo = EvolvingItem(sub_tasks=[task])
    evo.experiment_workspace = current
    strategy = ModelMultiProcessEvolvingStrategy(scen=Mock(), settings=Mock())
    result = next(strategy.evolve_iter(evo=evo, queried_knowledge=query))

    expected = {"feature.py": "new"}
    if not removed:
        expected["model_linear.py"] = "cached"
    assert result.sub_workspace_list[0] is current
    assert current.file_dict == expected
    assert {p.name: p.read_text() for p in current.workspace_path.iterdir()} == expected
    assert knowledge.implementation.file_dict == previous.file_dict


@pytest.mark.offline
def test_fresh_model_edits_are_applied_as_generated(tmp_path, monkeypatch):
    current = FBWorkspace()
    current.workspace_path = tmp_path
    current.inject_files(**{"model_old.py": "old"})
    evo = EvolvingItem(sub_tasks=[ModelTask(name="model_linear", description="replace the previous model")])
    evo.experiment_workspace = current
    strategy = ModelMultiProcessEvolvingStrategy(scen=Mock(), settings=Mock())
    edits = {"model_linear.py": "new", "model_old.py": FBWorkspace.DEL_KEY}
    monkeypatch.setattr(strategy, "implement_one_task", Mock(return_value=edits))
    query = CoSTEERQueriedKnowledge(success_task_to_knowledge_dict={}, failed_task_info_set=set())

    next(strategy.evolve_iter(evo=evo, queried_knowledge=query))

    assert current.file_dict == {"model_linear.py": "new"}
