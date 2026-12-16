import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rdagent.app.data_science.conf import DS_RD_SETTING
from rdagent.components.coder.data_science.ensemble.exp import EnsembleTask
from rdagent.components.coder.data_science.feature.exp import FeatureTask
from rdagent.components.coder.data_science.model.exp import ModelTask
from rdagent.components.coder.data_science.raw_data_loader.exp import DataLoaderTask
from rdagent.components.coder.data_science.workflow.exp import WorkflowTask
from rdagent.scenarios.data_science.experiment.experiment import DSExperiment
from rdagent.scenarios.data_science.proposal.exp_gen.base import DSTrace
from rdagent.scenarios.data_science.proposal.exp_gen.draft import draft as draft_module
from rdagent.scenarios.data_science.proposal.exp_gen.draft.draft import DSDraftExpGen
from rdagent.scenarios.data_science.proposal.exp_gen.proposal import DSProposalV2ExpGen


def _make_mock_scen() -> Mock:
    scen = Mock()
    scen.get_scenario_all_desc.return_value = "Regression competition scenario description."
    return scen


@pytest.mark.offline
@pytest.mark.parametrize(
    ("component", "expected_task_cls", "spec_file", "llm_response", "expected_name"),
    [
        (
            "DataLoadSpec",
            DataLoaderTask,
            None,
            {"description": "Load train and test CSV files."},
            "DataLoadSpec",
        ),
        (
            "FeatureEng",
            FeatureTask,
            "spec/feature.md",
            {"description": "Pass raw features through without transformation."},
            "FeatureEng",
        ),
        (
            "Model",
            ModelTask,
            "spec/model.md",
            {"model_name": "model_lgbm", "description": "[Model building] Train a baseline LightGBM model."},
            "model_lgbm",
        ),
        (
            "Ensemble",
            EnsembleTask,
            "spec/ensemble.md",
            {"description": "Average model predictions."},
            "Ensemble",
        ),
        (
            "Workflow",
            WorkflowTask,
            "spec/workflow.md",
            {"description": "Orchestrate end-to-end training and submission generation."},
            "Workflow",
        ),
    ],
)
def test_ds_draft_exp_gen_resolves_prompts_for_all_components(
    component: str,
    expected_task_cls: type,
    spec_file: str | None,
    llm_response: dict[str, str],
    expected_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scen = _make_mock_scen()
    last_exp = None
    if spec_file is not None:
        last_exp = DSExperiment(pending_tasks_list=[])
        last_exp.experiment_workspace.inject_files(**{spec_file: f"Spec for {component}"})

    trace = SimpleNamespace(
        scen=scen,
        last_successful_exp=Mock(return_value=last_exp),
        retrieve_search_list=Mock(return_value=[]),
    )

    backend_instance = Mock()
    backend_instance.build_messages_and_create_chat_completion.return_value = json.dumps(llm_response)
    monkeypatch.setattr(draft_module, "APIBackend", Mock(return_value=backend_instance))

    exp = DSDraftExpGen(scen=scen).gen(component=component, trace=trace)

    assert isinstance(exp, DSExperiment)
    assert exp.hypothesis.component == component
    task = exp.pending_tasks_list[0][0]
    assert isinstance(task, expected_task_cls)
    assert task.name == expected_name
    assert task.description == llm_response["description"]

    call_kwargs = backend_instance.build_messages_and_create_chat_completion.call_args.kwargs
    assert "Regression competition scenario description." in call_kwargs["system_prompt"]
    assert component in call_kwargs["user_prompt"]


@pytest.mark.offline
def test_ds_proposal_v2_component_wise_draft_generates_data_loader_task(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DS_RD_SETTING, "coder_on_whole_pipeline", False)
    scen = _make_mock_scen()
    trace = DSTrace(scen=scen)

    backend_instance = Mock()
    backend_instance.supports_response_schema.return_value = False
    backend_instance.build_messages_and_create_chat_completion.return_value = json.dumps(
        {"description": "Load synthetic CSV dataset for baseline."},
    )
    monkeypatch.setattr(
        "rdagent.scenarios.data_science.proposal.exp_gen.proposal.APIBackend",
        Mock(return_value=backend_instance),
    )
    monkeypatch.setattr(draft_module, "APIBackend", Mock(return_value=backend_instance))

    exp = DSProposalV2ExpGen(scen=scen).gen(trace=trace)

    assert isinstance(exp, DSExperiment)
    assert exp.hypothesis.component == "DataLoadSpec"
    task = exp.pending_tasks_list[0][0]
    assert isinstance(task, DataLoaderTask)
    assert task.name == "DataLoadSpec"
    assert task.description == "Load synthetic CSV dataset for baseline."
