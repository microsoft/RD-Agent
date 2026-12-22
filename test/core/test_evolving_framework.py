from collections.abc import Generator

import pytest

from rdagent.core.evaluation import EvaluableObj, Feedback
from rdagent.core.evolving_framework import IterEvaluator


@pytest.mark.offline
@pytest.mark.parametrize("steps", [0, 1, 2])
def test_evaluate_returns_final_feedback(steps: int) -> None:
    item = EvaluableObj()
    final_feedback = Feedback()

    class StagedEvaluator(IterEvaluator):
        def evaluate_iter(self) -> Generator[Feedback, EvaluableObj | None, Feedback]:
            current = yield Feedback()
            for _ in range(steps):
                assert current is item
                current = yield Feedback()
            assert current is item
            return final_feedback

    assert StagedEvaluator().evaluate(item) is final_feedback
