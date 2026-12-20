import pytest

from rdagent.components.coder.factor_coder.factor import FactorTask


@pytest.mark.offline
def test_default_variables_do_not_change_other_tasks() -> None:
    close = FactorTask("close", "Closing price", "$close")
    spec = {"factor_name": "open", "factor_description": "Opening price", "factor_formulation": "$open"}
    open_price = FactorTask.from_dict(spec)
    original_key = open_price.get_task_information()

    close.variables["close"] = "Closing price"

    assert open_price.get_task_information() == original_key
    assert FactorTask.from_dict(spec).variables == {}


@pytest.mark.offline
def test_explicit_variables_are_preserved() -> None:
    variables = {}
    task = FactorTask("open", "Opening price", "$open", variables=variables)

    variables["open"] = "Opening price"

    assert task.variables == {"open": "Opening price"}
