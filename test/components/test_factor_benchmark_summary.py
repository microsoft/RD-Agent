import pytest

from rdagent.components.benchmark.eval_method import FactorImplementEval
from rdagent.components.coder.factor_coder.eva_utils import (
    FactorEqualValueRatioEvaluator,
)
from rdagent.core.exception import CoderError
from rdagent.core.experiment import FBWorkspace


@pytest.mark.offline
def test_summary_counts_each_round_when_a_workspace_is_reused():
    workspace = FBWorkspace()
    evaluator = FactorEqualValueRatioEvaluator()
    success = [(evaluator, ("", 1.0))]
    runs = [(workspace, success), (workspace, CoderError("run failed")), (workspace, success)]

    summary = FactorImplementEval.summarize_res({"momentum": runs, "volume": [(workspace, success)]})

    assert summary.columns.is_unique
    assert summary["momentum"].loc["run factor error"].notna().tolist() == [False, True, False]
    assert summary["momentum"].loc[str(evaluator)].count() == 2
    assert summary["volume"].shape[1] == 1
