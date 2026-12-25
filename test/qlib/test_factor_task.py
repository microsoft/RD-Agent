from rdagent.components.coder.factor_coder.factor import FactorTask


def test_factor_task_default_variables_isolated():
    first = FactorTask("close", "Closing price", "$close")
    second = FactorTask("open", "Opening price", "$open")

    first.variables["close"] = "Closing price"

    assert second.variables == {}
    third = FactorTask("volume", "Volume", "$volume")
    assert third.variables == {}


def test_factor_task_explicit_variables_preserved():
    custom_vars = {"high": "High price"}
    task = FactorTask("high", "High price", "$high", variables=custom_vars)
    assert task.variables is custom_vars

    empty_vars = {}
    empty_task = FactorTask("low", "Low price", "$low", variables=empty_vars)
    assert empty_task.variables is empty_vars
