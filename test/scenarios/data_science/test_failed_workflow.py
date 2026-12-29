import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rdagent.app.data_science.conf import DS_RD_SETTING
from rdagent.components.coder.data_science.pipeline import eval as pipeline
from rdagent.core.experiment import FBWorkspace, Task
from rdagent.scenarios.data_science.dev.runner import eval as runner


@pytest.mark.offline
@pytest.mark.parametrize(("exit_code", "approved"), [(0, True), (7, True), (124, True), (0, False), (7, False)])
@pytest.mark.parametrize("stage", ["pipeline", "runner"])
def test_main_exit_status_with_valid_outputs(tmp_path, monkeypatch, stage, exit_code, approved):
    feedback = _evaluate(tmp_path, monkeypatch, stage, exit_code, approved=approved)
    assert feedback.final_decision is (approved and exit_code == 0)
    if exit_code:
        assert f"exited with code {exit_code}" in feedback.execution
    if stage == "runner":
        assert feedback.is_acceptable() is (approved and exit_code == 0)
        assert feedback.score == (0.8 if exit_code == 0 else None)


@pytest.mark.offline
@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("scores", "scores.csv"),
        ("submission", "Submission file check failed"),
        ("sample", "Sample submission file check failed"),
        ("notebook", "No main function found"),
    ],
)
def test_pipeline_keeps_output_diagnostics(tmp_path, monkeypatch, exit_code, failure, diagnostic):
    feedback = _evaluate(tmp_path, monkeypatch, "pipeline", exit_code, failure=failure, checking="review")
    assert feedback.final_decision is False
    assert feedback.return_checking.startswith("review")
    assert diagnostic in feedback.return_checking
    if exit_code:
        assert f"exited with code {exit_code}" in feedback.execution


@pytest.mark.offline
@pytest.mark.parametrize("stage", ["pipeline", "runner"])
def test_failed_run_without_review_checking_text(tmp_path, monkeypatch, stage):
    feedback = _evaluate(tmp_path, monkeypatch, stage, 7, failure="scores")
    assert feedback.final_decision is False
    assert "scores.csv" in feedback.return_checking
    assert "exited with code 7" in feedback.execution


def _evaluate(tmp_path, monkeypatch, stage, exit_code, *, approved=True, failure=None, checking=None):
    monkeypatch.setattr(DS_RD_SETTING, "coder_on_whole_pipeline", True)
    monkeypatch.setattr(DS_RD_SETTING, "enable_notebook_conversion", failure == "notebook")
    monkeypatch.setattr(DS_RD_SETTING, "sample_data_by_LLM", False)
    monkeypatch.setattr(DS_RD_SETTING, "only_enable_tuning_in_merge", False)
    scenario = Mock(competition="example", metric_name="accuracy", debug_path=str(tmp_path))
    scenario.get_scenario_all_desc.return_value = "Offline validation"
    task = Task(name="validate workflow")
    workspace = FBWorkspace()
    workspace.workspace_path = tmp_path
    script = "from pathlib import Path\n"
    if failure != "scores":
        script += "Path('scores.csv').write_text('model,accuracy\\nensemble,0.8\\n')\n"
    script += "Path('submission.csv').write_text('id,prediction\\n1,1\\n')\n"
    script += f"raise SystemExit({exit_code})\n"
    workspace.inject_files(**{"main.py": script})
    result = subprocess.run([sys.executable, "main.py"], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == exit_code
    env = Mock()
    env.conf.running_timeout_period = 60
    env.run.side_effect = [
        SimpleNamespace(stdout=""),
        SimpleNamespace(stdout=result.stdout, exit_code=result.returncode, running_time=1),
        SimpleNamespace(stdout="Invalid submission", exit_code=1),
    ]
    validation = Mock()
    validation.enabled.return_value = False
    validation.is_sub_enabled.return_value = failure == "submission"
    validation.get_sample_submission_name.return_value = None
    if failure == "sample":
        validation.get_sample_submission_name.return_value = "sample_submission.csv"
        (tmp_path / "trace.log").write_text('openat(AT_FDCWD, "sample_submission.csv", O_RDONLY) = 3\n')
    if stage == "runner":
        module = runner
        evaluator = runner.DSRunnerEvaluator(scen=scenario)
        review = runner.DSRunnerFeedback("ok", checking, "ok", acceptable=approved)
        knowledge = SimpleNamespace(task_to_former_failed_traces={task.get_task_information(): ([], None)})
    else:
        module = pipeline
        evaluator = pipeline.PipelineCoSTEEREvaluator(scen=scenario)
        review = pipeline.PipelineSingleFeedback("ok", checking, "ok", final_decision=approved)
        knowledge = None
    monkeypatch.setattr(module, "get_ds_env", Mock(return_value=env))
    monkeypatch.setattr(module, "get_test_eval", Mock(return_value=validation))
    monkeypatch.setattr(module, "build_cls_from_json_with_retry", Mock(return_value=review))
    return evaluator.evaluate(task, workspace, None, knowledge)
