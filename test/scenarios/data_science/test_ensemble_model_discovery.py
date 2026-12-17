from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rdagent.components.coder.data_science.ensemble import (
    EnsembleMultiProcessEvolvingStrategy,
)
from rdagent.components.coder.data_science.ensemble import eval as ensemble_eval

FILE_DICT = {
    "ensemble.py": "def ensemble_workflow(*args, **kwargs):\n    return None\n",
    "model_gbm.py": "def model_workflow(**kwargs):\n    return None, None\n",
    "model_latest.py": "def model_workflow(**kwargs):\n    return None, None\n",
    "model_test.py": "def model_workflow(**kwargs):\n    return None, None\n",
    "model_config.json": "{}",
}


def _assert_model_discovery(test_code: str) -> None:
    compile(test_code, "ensemble_test.txt", "exec")
    assert "from model_gbm import model_workflow" in test_code
    assert "from model_latest import model_workflow" in test_code
    assert "from model_test import" not in test_code
    assert "model_config" not in test_code


@pytest.mark.offline
def test_ensemble_evaluator_discovers_only_python_model_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}
    implementation = SimpleNamespace(
        file_dict=dict(FILE_DICT),
        all_codes="",
        inject_files=lambda **files: captured.update(files),
        run=lambda **kwargs: SimpleNamespace(exit_code=1, stdout=""),
    )
    evaluator = object.__new__(ensemble_eval.EnsembleCoSTEEREvaluator)
    evaluator.scen = SimpleNamespace(
        metric_name="auc",
        debug_path="/tmp",
        real_debug_timeout=lambda: 1,
    )
    monkeypatch.setattr(ensemble_eval, "get_ds_env", lambda **kwargs: object())
    monkeypatch.setattr(
        ensemble_eval,
        "T",
        lambda *args, **kwargs: SimpleNamespace(r=lambda **render_kwargs: "prompt"),
    )
    monkeypatch.setattr(
        ensemble_eval,
        "build_cls_from_json_with_retry",
        lambda *args, **kwargs: SimpleNamespace(final_decision=True),
    )

    evaluator.evaluate(
        target_task=SimpleNamespace(get_task_information=lambda: "task"),
        implementation=implementation,
        gt_implementation=Mock(),
    )

    _assert_model_discovery(captured["test/ensemble_test.txt"])


@pytest.mark.offline
def test_ensemble_coder_discovers_only_python_model_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rdagent.components.coder.data_science.ensemble as ensemble_coder

    captured = {}

    def fake_template(*args, **kwargs):
        def render(**render_kwargs):
            captured.update(render_kwargs)
            return "prompt"

        return SimpleNamespace(r=render)

    strategy = object.__new__(EnsembleMultiProcessEvolvingStrategy)
    strategy.scen = SimpleNamespace(
        metric_name="auc",
        get_scenario_all_desc=lambda eda_output: "scenario",
    )
    workspace = SimpleNamespace(file_dict=dict(FILE_DICT), all_codes="")
    monkeypatch.setattr(
        ensemble_coder,
        "DS_RD_SETTING",
        SimpleNamespace(spec_enabled=False),
    )
    monkeypatch.setattr(ensemble_coder, "T", fake_template)
    monkeypatch.setattr(
        ensemble_coder,
        "APIBackend",
        lambda: SimpleNamespace(
            build_messages_and_create_chat_completion=lambda **kwargs: "response",
        ),
    )
    monkeypatch.setattr(
        ensemble_coder.PythonAgentOut,
        "extract_output",
        staticmethod(lambda response: "new ensemble code"),
    )

    result = strategy.implement_one_task(
        target_task=SimpleNamespace(get_task_information=lambda: "task"),
        queried_knowledge=SimpleNamespace(
            task_to_similar_task_successful_knowledge={"task": []},
            task_to_former_failed_traces={"task": ([], [])},
        ),
        workspace=workspace,
    )

    assert result == {"ensemble.py": "new ensemble code"}
    _assert_model_discovery(captured["test_code"])
