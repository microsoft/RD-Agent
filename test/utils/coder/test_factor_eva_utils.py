import json
from unittest.mock import Mock

import pandas as pd
import pytest

from rdagent.components.coder.factor_coder import eva_utils
from rdagent.components.coder.factor_coder.eva_utils import (
    FactorCorrelationEvaluator,
    FactorSingleColumnEvaluator,
    FactorValueEvaluator,
)
from rdagent.components.coder.factor_coder.evaluators import FactorEvaluatorForCoder
from rdagent.components.coder.factor_coder.factor import FactorTask

INDEX = pd.MultiIndex.from_product(
    [pd.date_range("2025-01-01", periods=2), ["A", "B", "C"]],
    names=["datetime", "instrument"],
)
VALUES = [1.0, 2.0, 3.0, 6.0, 4.0, 5.0]


class FakeWorkspace:
    """Stands in for a FactorFBWorkspace whose script has already produced a dataframe."""

    def __init__(self, df):
        self.df = df

    def execute(self):
        return "Execution succeeded.", self.df

    @property
    def all_codes(self):
        return "# factor.py"


def factor_df():
    return pd.DataFrame({"factor": VALUES}, index=INDEX)


def zero_column_df():
    # What `df.filter(regex="^alpha_")` returns when no column matches.
    return factor_df().filter(regex="^alpha_")


@pytest.fixture
def format_check(monkeypatch):
    """Mock the LLM output format check so the value evaluator runs offline."""

    def set_decision(decision: bool):
        backend = Mock()
        backend.build_messages_and_create_chat_completion.return_value = json.dumps(
            {"output_format_decision": decision, "output_format_feedback": "format feedback"}
        )
        backend.build_messages_and_calculate_token.return_value = 1
        backend.chat_token_limit = 100_000
        monkeypatch.setattr(eva_utils, "APIBackend", lambda **kwargs: backend)

    return set_decision


@pytest.mark.offline
def test_single_column_check_reports_zero_columns():
    feedback, ok = FactorSingleColumnEvaluator().evaluate(FakeWorkspace(zero_column_df()), None)

    assert ok is False
    assert "no columns" in feedback
    assert "more than one column" not in feedback


@pytest.mark.offline
def test_single_column_check_reports_multiple_columns():
    df = factor_df().assign(other=VALUES)

    feedback, ok = FactorSingleColumnEvaluator().evaluate(FakeWorkspace(df), None)

    assert ok is False
    assert "more than one column" in feedback


@pytest.mark.offline
@pytest.mark.parametrize("hard_check, expected", [(True, False), (False, None)])
def test_correlation_skips_zero_column_output(hard_check, expected):
    feedback, result = FactorCorrelationEvaluator(hard_check=hard_check).evaluate(
        FakeWorkspace(zero_column_df()), FakeWorkspace(factor_df())
    )

    assert result is expected
    assert "no columns" in feedback


@pytest.mark.offline
def test_correlation_of_single_column_output_is_unchanged():
    feedback, result = FactorCorrelationEvaluator(hard_check=True).evaluate(
        FakeWorkspace(factor_df()), FakeWorkspace(factor_df())
    )

    assert result is True
    assert "highly correlated" in feedback


@pytest.mark.offline
@pytest.mark.parametrize("format_ok", [True, False])
@pytest.mark.parametrize("with_gt", [True, False])
def test_value_evaluator_fails_zero_column_output(format_check, format_ok, with_gt):
    format_check(format_ok)
    gt = FakeWorkspace(factor_df()) if with_gt else None

    feedback, decision = FactorValueEvaluator().evaluate(FakeWorkspace(zero_column_df()), gt, version=1)

    assert decision is False
    assert "no columns" in feedback
    assert "more than one column" not in feedback


@pytest.mark.offline
def test_value_evaluator_passes_single_column_output(format_check):
    format_check(True)

    feedback, decision = FactorValueEvaluator().evaluate(
        FakeWorkspace(factor_df()), FakeWorkspace(factor_df()), version=1
    )

    assert decision is True


@pytest.mark.offline
@pytest.mark.parametrize("format_ok", [True, False])
def test_coder_evaluator_returns_failure_for_zero_column_output(format_check, format_ok):
    format_check(format_ok)
    task = FactorTask("factor", "Return one factor column", "factor", version=1)

    feedback = FactorEvaluatorForCoder(scen=None).evaluate(
        task, FakeWorkspace(zero_column_df()), FakeWorkspace(factor_df())
    )

    assert feedback.final_decision is False
    assert "no columns" in feedback.value_feedback
