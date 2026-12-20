import numpy as np
import pytest
from rdagent.components.coder.model_coder.eva_utils import value_evaluator


@pytest.mark.offline
@pytest.mark.parametrize(("difference", "expected"), [(0.099, True), (0.1, False), (0.101, False)])
def test_model_value_feedback_matches_decision(difference: float, expected: bool) -> None:
    feedback, accepted = value_evaluator(np.array([0.0]), np.array([difference]))

    assert bool(accepted) is expected
    status = "correct" if expected else "incorrect"
    assert f"is {status}." in feedback
    assert f"mean absolute difference is {difference}" in feedback
