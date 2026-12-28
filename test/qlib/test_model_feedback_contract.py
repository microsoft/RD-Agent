import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
import pytest

from rdagent.scenarios.qlib.developer import feedback


class StubModelTask:
    def get_task_information(self):
        return "Test model"


@pytest.mark.offline
@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("accept", [False, True])
def test_model_feedback_decision(quant, accept):
    """The backend follows the JSON key requested by the actual system prompt."""
    scenario = Mock(spec=feedback.QlibQuantScenario) if quant else Mock()
    scenario.get_scenario_all_desc.return_value = "Model experiment"
    exp = SimpleNamespace(
        hypothesis=SimpleNamespace(hypothesis="h", reason="r"),
        sub_tasks=[StubModelTask()],
        sub_workspace_list=[SimpleNamespace(file_dict={"model.py": "pass"})],
        stdout="Training finished",
        result=pd.Series(0.05, index=feedback.IMPORTANT_METRICS),
    )
    trace = Mock()
    trace.get_sota_hypothesis_and_experiment.return_value = (None, None)

    def answer(*, system_prompt, **kwargs):
        if '"Replace Best Result":' in system_prompt:
            return json.dumps({"Replace Best Result": "yes" if accept else "no"})
        assert '"Decision":' in system_prompt
        return json.dumps({"Decision": accept})

    with patch.object(feedback, "APIBackend") as backend:
        backend.return_value.build_messages_and_create_chat_completion.side_effect = answer
        result = feedback.QlibModelExperiment2Feedback(scenario).generate_feedback(exp, trace)
    assert result.decision is accept
