from pathlib import Path

import pytest
from rdagent.components.runner import CachedRunner
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.core.experiment import Experiment, Task
from rdagent.core.utils import cache_with_pickle


class TaskRunner(CachedRunner):
    calls = 0

    @cache_with_pickle(CachedRunner.get_cache_key, CachedRunner.assign_cached_result, force=True)
    def develop(self, exp: Experiment) -> Experiment:
        self.calls += 1
        exp.result = [task.name for task in exp.sub_tasks]
        return exp


@pytest.mark.offline
def test_cache_distinguishes_new_tasks_from_base_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RD_AGENT_SETTINGS, "pickle_cache_folder_path_str", str(tmp_path / "cache"))
    monkeypatch.setattr(RD_AGENT_SETTINGS, "artifact_signing_key", "")
    monkeypatch.setattr(RD_AGENT_SETTINGS, "artifact_signing_key_path", tmp_path / "artifact.key")
    runner = TaskRunner(scen=None)
    baseline = Experiment([])
    joint = Experiment([Task("RET"), Task("PCT")], based_experiments=[baseline])
    incremental = Experiment([Task("PCT")], based_experiments=[Experiment([Task("RET")])])

    assert runner.develop(joint).result == ["RET", "PCT"]
    assert runner.develop(incremental).result == ["PCT"]
    calls_before_repeat = runner.calls
    repeated = Experiment([Task("PCT")], based_experiments=[Experiment([Task("RET")])])
    assert runner.develop(repeated).result == ["PCT"]
    assert runner.calls == calls_before_repeat


@pytest.mark.offline
def test_cache_preserves_base_experiment_boundaries() -> None:
    runner = TaskRunner(scen=None)
    split = Experiment([], based_experiments=[Experiment([Task("A")]), Experiment([Task("B")])])
    combined = Experiment([], based_experiments=[Experiment([Task("A"), Task("B")])])

    assert runner.get_cache_key(split) != runner.get_cache_key(combined)
    assert runner.get_cache_key(combined) == runner.get_cache_key(
        Experiment([], based_experiments=[Experiment([Task("A"), Task("B")])]),
    )
