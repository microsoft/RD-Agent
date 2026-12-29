from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from jinja2 import Template

from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.scenarios.qlib.developer.model_runner import QlibModelRunner
from rdagent.scenarios.qlib.experiment import model_experiment
from rdagent.utils.qlib import ALPHA20


@pytest.mark.offline
@pytest.mark.parametrize("model_type", ["Tabular", "TimeSeries"])
@pytest.mark.parametrize("features", [{"OPEN": "$open", "CLOSE": "$close"}, ALPHA20])
def test_baseline_model_width_matches_loader_features(monkeypatch, model_type, features):
    monkeypatch.setattr(RD_AGENT_SETTINGS, "cache_with_pickle", False)
    exp = Mock(
        base_features=features,
        based_experiments=[],
        sub_tasks=[Mock(model_type=model_type, training_hyperparameters={})],
        sub_workspace_list=[Mock(file_dict={"model.py": "model_cls = None"})],
    )
    exp.experiment_workspace.execute.return_value = ({}, "")

    QlibModelRunner(scen=Mock()).develop(exp)

    kwargs = exp.experiment_workspace.execute.call_args.kwargs
    template = Path(model_experiment.__file__).parent / "model_template" / kwargs["qlib_config_name"]
    config = yaml.safe_load(Template(template.read_text()).render(kwargs["run_env"]))
    loader = config["data_handler_config"]["data_loader"]["kwargs"]["dataloader_l"][0]
    expressions, names = loader["kwargs"]["config"]["feature"]
    model = config["task"]["model"]["kwargs"]["pt_model_kwargs"]
    assert model["num_features"] == len(names) == len(expressions) == len(features)
    if model_type == "TimeSeries":
        assert model["num_timesteps"] == 20
