from pathlib import Path

import pytest

from rdagent.utils.env import EnvConf, FTDockerConf


@pytest.mark.offline
@pytest.mark.parametrize("filename", ["main.py", "data.csv", "config.yaml"])
def test_workspace_content_handles_invalid_utf8(tmp_path: Path, filename: str) -> None:
    (tmp_path / filename).write_bytes("café".encode() + b"\xa4")

    content = EnvConf(default_entry="").get_workspace_content_for_hash(tmp_path)

    assert content == [[filename, "café\ufffd"]]


@pytest.mark.offline
def test_finetune_workspace_includes_nested_dataset_info(tmp_path: Path) -> None:
    dataset = Path("data") / "dataset_info.json"
    (tmp_path / dataset).parent.mkdir()
    (tmp_path / dataset).write_bytes(b'{"name":"\xa4"}')
    (tmp_path / "data.json").write_text("[]", encoding="utf-8")
    (tmp_path / "train.py").write_text("pass", encoding="utf-8")

    content = FTDockerConf().get_workspace_content_for_hash(tmp_path)

    assert content == [[str(dataset), '{"name":"\ufffd"}'], ["train.py", "pass"]]
