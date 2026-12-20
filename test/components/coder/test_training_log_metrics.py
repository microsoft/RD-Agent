import json

import pytest
from rdagent.components.coder.finetune.unified_validator import LLMConfigValidator


@pytest.mark.offline
@pytest.mark.parametrize("banner", ["", "Running training\n"])
def test_final_metrics_survive_buffered_output(banner: str) -> None:
    metrics = {"train_runtime": 2.5, "train_loss": 0.4, "train_samples_per_second": 0.8}
    # Buffered stderr can push the trainer summary outside the raw log tail.
    log = f"{banner}{metrics}\n" + "Loading model weights\n" * 100

    parsed = json.loads(LLMConfigValidator()._parse_execution_log(log, 0))  # noqa: SLF001

    assert parsed["final_metrics"] == metrics
    assert bool(parsed.get("training_started")) == bool(banner)
