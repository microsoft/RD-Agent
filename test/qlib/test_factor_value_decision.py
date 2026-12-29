from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from rdagent.components.coder.factor_coder.eva_utils import (
    FactorOutputFormatEvaluator,
    FactorValueEvaluator,
)


@pytest.mark.offline
@pytest.mark.parametrize(
    ("last_value", "expected"),
    [(np.inf, False), (-np.inf, False), (np.nan, True), (100.0, True)],
)
def test_factor_validation_precedes_high_agreement(monkeypatch, last_value, expected):
    index = pd.MultiIndex.from_product([[pd.Timestamp("2025-01-02")], range(101)], names=["datetime", "instrument"])
    truth = pd.DataFrame({"factor": np.arange(101, dtype=float)}, index=index)
    candidate = truth.copy()
    candidate.iloc[-1, 0] = last_value
    # The first 100 out of 101 rows match, clearing the 99% agreement threshold.
    assert _evaluate(monkeypatch, candidate, truth) is expected


@pytest.mark.offline
@pytest.mark.parametrize(("freq", "scale", "expected"), [("D", 2, True), ("D", -1, None), ("min", 2, False)])
def test_factor_validation_precedes_correlation(monkeypatch, freq, scale, expected):
    index = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-02", periods=2, freq=freq), range(3)], names=["datetime", "instrument"]
    )
    truth = pd.DataFrame({"factor": np.arange(6, dtype=float)}, index=index)
    assert _evaluate(monkeypatch, truth * scale, truth) is expected


@pytest.mark.offline
@pytest.mark.parametrize(("scale", "expected"), [(2, True), (-1, False)])
def test_different_missing_counts_preserve_correlation_verdict(monkeypatch, scale, expected):
    index = pd.MultiIndex.from_product([[pd.Timestamp("2025-01-02")], range(5)], names=["datetime", "instrument"])
    truth = pd.DataFrame({"factor": np.arange(1, 6, dtype=float)}, index=index)
    candidate = truth * scale
    candidate.iloc[0, 0] = np.nan
    # No values match directly. Only positive correlation on the four shared values can pass.
    assert _evaluate(monkeypatch, candidate, truth) is expected


def _evaluate(monkeypatch, candidate, truth):
    generated, reference = Mock(), Mock()
    generated.execute.return_value = ("", candidate)
    reference.execute.return_value = ("", truth)
    monkeypatch.setattr(FactorOutputFormatEvaluator, "evaluate", Mock(return_value=("OK", True)))
    with np.errstate(invalid="ignore"):
        _, decision = FactorValueEvaluator().evaluate(generated, reference)
    return decision
