import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rdagent.components.loader.task_loader import ModelTaskLoaderJson


@pytest.mark.offline
def test_model_loader_accepts_bundled_and_explicit_training_settings(tmp_path: Path) -> None:
    benchmark = Path(__file__).parents[3] / "rdagent/components/coder/model_coder/benchmark/model_dict.json"
    definitions = json.loads(benchmark.read_text(encoding="utf-8"))
    tasks = ModelTaskLoaderJson(str(benchmark)).load()

    assert {task.name for task in tasks} == set(definitions)
    assert all(task.training_hyperparameters == {} for task in tasks)

    name = next(iter(definitions))
    settings = {"learning_rate": "0.002"}
    definitions[name]["training_hyperparameters"] = settings
    custom = tmp_path / "custom.json"
    custom.write_text(json.dumps({name: definitions[name]}), encoding="utf-8")

    (task,) = ModelTaskLoaderJson(str(custom)).load()
    assert task.training_hyperparameters == settings


@pytest.mark.offline
@pytest.mark.parametrize("settings", [None, {"epochs": "3"}])
def test_kaggle_model_proposal_training_settings(
    settings: dict[str, str] | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rdagent.app.kaggle.conf import KAGGLE_IMPLEMENT_SETTING
    from rdagent.scenarios.kaggle.proposal.proposal import KGHypothesis2Experiment

    monkeypatch.setattr(KAGGLE_IMPLEMENT_SETTING, "competition", str(tmp_path))
    trace = SimpleNamespace(scen=SimpleNamespace(input_shape=(8, 4)), hist=[])
    proposal: dict[str, Any] = {"model_type": "XGBoost"}
    if settings is not None:
        proposal["training_hyperparameters"] = settings

    experiment = KGHypothesis2Experiment().convert_model_experiment(json.dumps(proposal), None, trace)
    assert experiment.sub_tasks[0].training_hyperparameters == (settings or {})
