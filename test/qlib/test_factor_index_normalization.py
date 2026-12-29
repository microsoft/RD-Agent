from unittest.mock import Mock

import pandas as pd
import pytest

from rdagent.components.coder.CoSTEER.evaluators import (
    CoSTEERMultiFeedback,
    CoSTEERSingleFeedback,
)
from rdagent.core.exception import FactorEmptyError
from rdagent.scenarios.qlib.developer.utils import process_factor_data
from rdagent.scenarios.qlib.experiment.factor_experiment import QlibFactorExperiment


@pytest.mark.offline
@pytest.mark.parametrize(
    ("freq", "offset", "valid"),
    [("D", pd.Timedelta(0), True), ("D", pd.Timedelta(days=1), False), ("min", pd.Timedelta(0), False)],
)
def test_duplicate_datetime_levels_in_factor_output(freq, offset, valid):
    dates = pd.date_range("2025-03-03", periods=2, freq=freq)
    index = pd.MultiIndex.from_arrays([dates, dates + offset, ["A", "A"]], names=["datetime", "datetime", "instrument"])
    data = pd.DataFrame({"momentum": [1.0, 2.0]}, index=index)
    workspace = Mock()
    workspace.execute.return_value = ("", data)
    exp = Mock(spec=QlibFactorExperiment, sub_tasks=[Mock()], sub_workspace_list=[workspace], base_feature_codes={})
    exp.hypothesis = None
    exp.prop_dev_feedback = CoSTEERMultiFeedback([CoSTEERSingleFeedback("", "", "", final_decision=True)])

    if valid:
        pd.testing.assert_frame_equal(process_factor_data(exp), data.droplevel(0))
    else:
        with pytest.raises(FactorEmptyError):
            process_factor_data(exp)
