from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rdagent.app.benchmark.factor.analysis import BenchmarkAnalyzer

pytestmark = pytest.mark.offline


def test_failed_run_counts_toward_average_accuracy(tmp_path: Path) -> None:
    path = tmp_path / "factors.json"
    path.write_text(
        '{"first": {"Category": "Price", "Difficulty": "Easy"}, '
        '"second": {"Category": "Price", "Difficulty": "Easy"}}',
    )
    analyzer = BenchmarkAnalyzer(SimpleNamespace(bench_data_path=path))
    summary = pd.DataFrame(
        [
            [1.0, np.nan, 1.0, 1.0],
            [1.0, np.nan, 1.0, 1.0],
            [0.8, np.nan, 0.6, 0.6],
            [0.7, np.nan, 0.5, 0.5],
            [False, True, False, False],
        ],
        index=[
            "FactorRowCountEvaluator",
            "FactorIndexEvaluator",
            "FactorEqualValueRatioEvaluator",
            "FactorCorrelationEvaluator",
            "run factor error",
        ],
        columns=["first", "first", "second", "second"],
    )

    result = analyzer.analyze_data(summary)
    first = result.loc[("Price", "Easy", "first")]
    assert first["Avg Run SR"] == pytest.approx(0.5)
    assert first["Avg Accuracy"] == pytest.approx(0.4)
    assert first["Max Accuracy"] == pytest.approx(0.8)
    assert result.loc[("Price", "Easy", "second"), "Avg Accuracy"] == pytest.approx(0.6)
    assert result.loc[("-", "-", "Average"), "Avg Accuracy"] == pytest.approx(0.5)
    assert result.index.names == ["Category", "Difficulty", "Factor"]
