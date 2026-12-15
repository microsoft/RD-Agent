from types import SimpleNamespace

import pytest
from rdagent.components.coder.CoSTEER.knowledge_management import CoSTEERRAGStrategyV2
from rdagent.components.knowledge_management.graph import UndirectedNode

pytestmark = pytest.mark.offline

TRACEBACK_SOURCE = (
    "Traceback (most recent call last):\n"
    '  File "main.py", line 10, in <module>\n'
    "    run()\n"
    '  File "main.py", line 6, in run\n'
    "    value = 12 / 0\n"
)
TRACEBACK_ERROR = "ZeroDivisionError: division by zero\n"
ERROR_CONTENT = "ErrorType: ZeroDivisionError\nError line: value = 12 / 0"


def _analyze_error(feedback: str, *nodes: UndirectedNode) -> list[UndirectedNode | str]:
    graph = SimpleNamespace(get_all_nodes_by_label_list=lambda labels: [node for node in nodes if node.label in labels])
    strategy = SimpleNamespace(knowledgebase=SimpleNamespace(graph=graph))
    return CoSTEERRAGStrategyV2.analyze_error(strategy, feedback)


@pytest.mark.parametrize(
    "marker",
    ["", "            ^^^^^^\n", "\t   ~~~^~~ \t\n"],
    ids=["plain", "caret", "mixed"],
)
def test_analyze_error_with_traceback_position_marker(marker: str) -> None:
    assert _analyze_error(TRACEBACK_SOURCE + marker + TRACEBACK_ERROR) == [ERROR_CONTENT]


def test_analyze_error_returns_matching_node() -> None:
    node = UndirectedNode(content=ERROR_CONTENT, label="error")

    result = _analyze_error(TRACEBACK_SOURCE + "            ~~~^~~\n" + TRACEBACK_ERROR, node)

    assert len(result) == 1
    assert result[0] is node


@pytest.mark.parametrize(
    "feedback",
    [
        "ZeroDivisionError: division by zero",
        TRACEBACK_SOURCE + "    ^ not a position marker\n" + TRACEBACK_ERROR,
        TRACEBACK_SOURCE + "    ^\n    ~\n" + TRACEBACK_ERROR,
    ],
)
def test_analyze_error_rejects_nonmatching_text(feedback: str) -> None:
    assert _analyze_error(feedback) == ["Undefined Error"]
