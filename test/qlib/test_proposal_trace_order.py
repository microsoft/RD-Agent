from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rdagent.core.proposal import HypothesisFeedback, Trace
from rdagent.scenarios.qlib.proposal.factor_proposal import (
    QlibFactorHypothesis2Experiment,
)
from rdagent.scenarios.qlib.proposal.model_proposal import (
    QlibModelHypothesis2Experiment,
)
from rdagent.scenarios.qlib.proposal.quant_proposal import (
    QUANT_PROP_SETTING,
    QlibQuantHypothesisGen,
)

pytestmark = pytest.mark.offline


class Scenario:
    def get_scenario_all_desc(self, action: str = "all") -> str:
        return action


@pytest.fixture
def trace() -> Trace:
    history = Trace(scen=Scenario())
    trials = [("factor", True), ("model", True), ("factor", False), ("model", False)]
    for i, (action, accepted) in enumerate(trials):
        experiment = SimpleNamespace(
            hypothesis=SimpleNamespace(action=action),
            sub_tasks=[],
            result=None,
            stdout="",
        )
        feedback = HypothesisFeedback(
            observations=f"trial-{i}",
            hypothesis_evaluation="ok",
            new_hypothesis="next",
            reason="test",
            decision=accepted,
        )
        history.hist.append((experiment, feedback))
    return history


def observations(context: dict) -> list[str]:
    return [
        line.split("Observation: ")[1]
        for line in context["hypothesis_and_feedback"].splitlines()
        if line.strip().startswith("Observation: ")
    ]


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (QlibFactorHypothesis2Experiment, ["trial-0", "trial-2"]),
        (QlibModelHypothesis2Experiment, ["trial-1", "trial-3"]),
    ],
)
def test_filtered_trials_keep_history_order(
    trace: Trace,
    builder: type,
    expected: list[str],
) -> None:
    context, _ = builder().prepare_context(trace.hist[-1][0].hypothesis, trace)
    assert observations(context) == expected


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("factor", ["trial-0", "trial-1", "trial-2"]),
        ("model", ["trial-0", "trial-1", "trial-3"]),
    ],
)
def test_quant_trials_keep_accepted_other_action_in_order(
    trace: Trace,
    action: str,
    expected: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(QUANT_PROP_SETTING, "action_selection", "random")
    with patch(
        "rdagent.scenarios.qlib.proposal.quant_proposal.random.choice",
        return_value=action,
    ):
        context, _ = QlibQuantHypothesisGen(trace.scen).prepare_context(trace)
    assert observations(context) == expected
    assert expected[-1] in context["last_hypothesis_and_feedback"]
