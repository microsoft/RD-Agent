"""Regression test for ModelDumpEvaluator trace processing.

A file opened from a sibling directory whose name shares the input
directory's string prefix (e.g. ``workspace_input_cache`` next to
``workspace_input``) must be excluded from the opened-files set instead of
raising ``ValueError`` from ``Path.relative_to``.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rdagent.components.coder.data_science.share import eval as eval_module


@pytest.mark.parametrize("suffix", ["/data.csv", "_cache/data.csv"])
def test_sibling_directory_with_shared_prefix_does_not_crash(tmp_path: Path, suffix: str) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "model.bin").write_bytes(b"example")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "data.csv").write_text("a\n1\n")

    input_path = tmp_path / "workspace_input"
    trace = f'openat(AT_FDCWD, "{input_path}{suffix}", O_RDONLY) = 5'
    (tmp_path / "trace.log").write_text(trace + "\n")

    scen = SimpleNamespace(
        debug_path=str(data_dir),
        real_debug_timeout=lambda: 10,
    )
    workspace = SimpleNamespace(
        workspace_path=tmp_path,
        execute=lambda **kwargs: "",
    )

    fake_template = SimpleNamespace(r=lambda: str(input_path))
    with (
        patch.object(eval_module, "get_ds_env", return_value=object()),
        patch.object(eval_module, "T", return_value=fake_template),
    ):
        result = eval_module.ModelDumpEvaluator(scen, "sample").evaluate(None, workspace, None)

    # No submission.csv was produced, so the evaluator reports a negative
    # decision; the sibling-directory trace line must not crash it first.
    assert result.final_decision is False
