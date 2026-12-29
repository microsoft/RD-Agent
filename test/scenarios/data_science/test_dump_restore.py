from pathlib import Path
from types import SimpleNamespace

import pytest
from rdagent.scenarios.data_science.loop import DataScienceRDLoop, RDLoop


def test_failed_dump_restores_knowledge_base(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    loop = object.__new__(DataScienceRDLoop)
    knowledge_base = object()
    loop.trace = SimpleNamespace(knowledge_base=knowledge_base)

    def fail_dump(self: RDLoop, _path: Path) -> None:
        assert self.trace.knowledge_base is None
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(RDLoop, "dump", fail_dump)
    with pytest.raises(OSError, match="disk full"):
        loop.dump(tmp_path / "checkpoint")
    assert loop.trace.knowledge_base is knowledge_base
