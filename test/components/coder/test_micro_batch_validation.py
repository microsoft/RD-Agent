import json
from unittest.mock import Mock

import pytest
from rdagent.components.coder.finetune.conf import FT_TEST_PARAMS_FILE_NAME
from rdagent.components.coder.finetune.unified_validator import LLMConfigValidator


@pytest.mark.offline
@pytest.mark.parametrize(("step", "expected"), [(0, False), (1, True), (10, True)])
def test_micro_batch_checks_stopping_step(step: int, expected: bool) -> None:
    workspace = Mock(file_dict={FT_TEST_PARAMS_FILE_NAME: "max_steps: 1"})
    workspace.run.return_value = Mock(
        exit_code=0,
        stdout=(
            "Running training\nThere seems not to be a single sample in your epoch_iterator, "
            f"stopping training at step {step}!\n"
            "{'train_runtime': 0.1, 'train_loss': 0.0, 'train_steps_per_second': 10.0}"
        ),
    )
    validator = LLMConfigValidator()
    validator._supported_params_cache = {"stage", "do_train"}  # noqa: SLF001

    result = validator.validate_and_test("stage: sft\ndo_train: true", workspace, env=None)

    assert result.success is expected
    summary = json.loads(result.execution_output)
    assert summary["exit_code"] == 0
    assert summary["status"] == ("success" if expected else "failed")
    if not expected:
        assert "step 0" in summary["error"]
        assert result.errors == [summary["error"]]
