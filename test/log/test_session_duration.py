from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.log.timer import RD_Agent_TIMER_wrapper, RDAgentTimer
from rdagent.log.utils.folder import get_first_session_file_after_duration
from rdagent.utils.workflow import LoopBase

pytestmark = pytest.mark.offline


@pytest.fixture
def loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LoopBase:
    monkeypatch.setattr(RD_AGENT_SETTINGS, "artifact_signing_key", "")
    monkeypatch.setattr(RD_AGENT_SETTINGS, "artifact_signing_key_path", tmp_path / "artifact.key")
    monkeypatch.setattr(RD_Agent_TIMER_wrapper, "timer", RDAgentTimer())
    return LoopBase()


@pytest.mark.parametrize(
    ("duration", "expected"),
    [("1h", "2/0_proposal"), ("12h", "2/1_coding"), (pd.Timedelta("13h"), "10/0_proposal")],
)
def test_session_cutoff_uses_elapsed_time_at_dump(
    tmp_path: Path,
    loop: LoopBase,
    duration: str | pd.Timedelta,
    expected: str,
) -> None:
    sessions = tmp_path / "__session__"
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with patch("rdagent.log.timer.datetime") as clock:
        clock.now.return_value = start
        loop.timer.reset("24h")
        for hour, name in [(1, "2/0_proposal"), (12, "2/1_coding"), (24, "10/0_proposal")]:
            clock.now.return_value = start + timedelta(hours=hour)
            loop.dump(sessions / name)

        clock.now.return_value = start + timedelta(days=2)
        selected = get_first_session_file_after_duration(tmp_path, duration).relative_to(sessions)
        assert selected == Path(expected)


def test_session_without_timer_is_rejected(tmp_path: Path, loop: LoopBase) -> None:
    loop.dump(tmp_path / "__session__" / "0" / "0_proposal")
    with pytest.raises(ValueError, match="Timer is not configured"):
        get_first_session_file_after_duration(tmp_path, "12h")
