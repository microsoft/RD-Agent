import json
from unittest.mock import MagicMock, patch

import pytest

from rdagent.components.coder.model_coder import eva_utils
from rdagent.components.coder.model_coder.eva_utils import ModelFinalEvaluator
from rdagent.components.coder.model_coder.model import ModelFBWorkspace, ModelTask


def _evaluate(decision):
    task = ModelTask(
        name="LinearRegressor",
        description="Predict one return per sample.",
        architecture="One linear layer with bias",
        hyperparameters={},
        training_hyperparameters={},
        model_type="Tabular",
    )
    workspace = ModelFBWorkspace(target_task=task)
    backend = MagicMock()
    backend.build_messages_and_calculate_token.return_value = 100
    backend.chat_token_limit = 10000
    backend.build_messages_and_create_chat_completion.return_value = json.dumps(
        {"final_decision": decision, "final_feedback": "feedback"}
    )
    with (
        patch.object(eva_utils, "APIBackend", return_value=backend),
        patch.object(eva_utils, "T") as template,
    ):
        template.return_value.r.return_value = "prompt"
        return ModelFinalEvaluator(scen=None).evaluate(
            target_task=task,
            implementation=workspace,
            gt_implementation=None,
            model_execution_feedback="",
            model_shape_feedback="",
            model_value_feedback="",
            model_code_feedback="",
        )


@pytest.mark.offline
@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        (False, False),
        ("false", False),
        ("False", False),
        ("FALSE", False),
        (True, True),
        ("true", True),
        ("True", True),
        ("TRUE", True),
    ],
)
def test_model_final_evaluator_parses_decision(decision, expected):
    feedback, final_decision = _evaluate(decision)
    assert feedback == "feedback"
    assert final_decision is expected
