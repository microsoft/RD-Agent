from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.offline
@pytest.mark.parametrize("with_standalone", [True, False])
def test_job_summary_displays_the_selected_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_standalone: bool,
) -> None:
    jobs = [
        ("normal", "normal", "first"),
        (".archive", ".archive", "archived"),
        ("./. (Current)", ". (Current)", "named"),
    ]
    if with_standalone:
        jobs.append((". (Current)", ".", "standalone"))
    for _, relative, task in jobs:
        (tmp_path / relative / task / "__session__").mkdir(parents=True)
    monkeypatch.setenv("FT_LOG_PATH", str(tmp_path))
    app_file = Path(__file__).resolve().parents[2] / "rdagent/app/finetune/llm/ui/app.py"
    app = AppTest.from_file(str(app_file), default_timeout=15).run()

    for label, relative, task in jobs:
        selector = app.selectbox(key="job_select")
        selector.select(label).run()
        assert not app.exception
        assert Path(app.session_state["selected_job_folder"]) == tmp_path / relative
        assert app.dataframe[0].value["Task"].tolist() == [task]
