from pathlib import Path

import pytest

from rdagent.core.experiment import FBWorkspace
from rdagent.utils.agent.ret import PythonBatchPatchOut

PATCH = """*** Begin Patch
*** Update File: models/train.py
@@
-epochs = 1
+epochs = 2
*** End Patch"""


@pytest.mark.offline
def test_patch_returns_workspace_relative_edits(tmp_path: Path) -> None:
    workspace = FBWorkspace()
    workspace.workspace_path = tmp_path
    workspace.inject_files(**{"models/train.py": "epochs = 1\n", "train.py": "main()\n"})

    edits = PythonBatchPatchOut.extract_output(PATCH, prefix=workspace.workspace_path)

    assert edits == {"models/train.py": "epochs = 2\n"}
    assert (tmp_path / "models/train.py").read_text() == "epochs = 1\n"
    workspace.inject_files(**edits)
    assert (tmp_path / "models/train.py").read_text() == "epochs = 2\n"
    assert (tmp_path / "train.py").read_text() == "main()\n"


@pytest.mark.offline
def test_patch_without_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/train.py").write_text("epochs = 1\n")

    assert PythonBatchPatchOut.extract_output(PATCH) == {"models/train.py": "epochs = 2\n"}
