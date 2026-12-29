import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from datasets import Dataset

import rdagent.scenarios.rl.autorl_bench.benchmarks.deepsearchqa.eval as deepsearchqa
from rdagent.scenarios.rl.autorl_bench.benchmarks import get_evaluator


@pytest.mark.offline
@pytest.mark.parametrize("boundary", ["Observation", "Thought"])
def test_deepsearchqa_keeps_actions_until_the_next_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    sample = {"problem": "What is the capital of Canada?", "answer": "Ottawa"}
    dataset = Dataset.from_list([sample] * (deepsearchqa.TRAIN_SIZE + 1))
    monkeypatch.setattr(deepsearchqa, "load_source_dataset", lambda: dataset)
    evaluator = get_evaluator("deepsearchqa")
    search = Mock(name="search", return_value="The capital is Ottawa.")
    monkeypatch.setattr(evaluator, "_get_search_function", lambda: search)
    monkeypatch.setattr(evaluator, "_judge_answer", lambda predicted, gold, _: predicted == gold)

    prompts = []
    replies = iter(
        [
            f"Look it up.\nAction: search[capital of Canada]\n{boundary}: unwanted continuation",
            "Found it.\nAction: answer[Ottawa]",
        ],
    )

    def generate(inputs: list[str], params: SimpleNamespace) -> list[SimpleNamespace]:
        prompts.append(inputs[0])
        text = next(replies)
        # vLLM excludes the stop string and everything after it.
        for stop in params.stop:
            text = text.partition(stop)[0]
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text)])]

    llm = SimpleNamespace(generate=generate)
    vllm = SimpleNamespace(LLM=Mock(return_value=llm), SamplingParams=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "vllm", vllm)

    result = evaluator.run_eval(str(tmp_path), str(tmp_path))

    search.assert_called_once_with("capital of Canada")
    assert "Observation: The capital is Ottawa." in prompts[1]
    assert "unwanted continuation" not in prompts[1]
    assert result["accuracy_summary"]["correct"] == 1
