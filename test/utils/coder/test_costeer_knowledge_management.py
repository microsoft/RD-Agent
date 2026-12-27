from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest
from sklearn.feature_extraction.text import HashingVectorizer

from rdagent.components.coder.CoSTEER import knowledge_management as km
from rdagent.components.coder.CoSTEER.evaluators import CoSTEERMultiFeedback
from rdagent.components.coder.CoSTEER.evolvable_subjects import EvolvingItem
from rdagent.components.coder.factor_coder import evolving_strategy as es
from rdagent.components.coder.factor_coder.config import FactorCoSTEERSettings
from rdagent.components.coder.factor_coder.evaluators import FactorSingleFeedback
from rdagent.components.coder.factor_coder.factor import FactorFBWorkspace, FactorTask
from rdagent.components.knowledge_management import graph as graph_mod
from rdagent.components.knowledge_management import vector_base as vb_mod
from rdagent.components.knowledge_management.graph import (
    UndirectedGraph,
    UndirectedNode,
)
from rdagent.components.knowledge_management.vector_base import Document, PDVectorBase
from rdagent.core.conf import RD_AGENT_SETTINGS
from rdagent.oai import llm_utils

SIMILARITY_THRESHOLD = 0.999
EXPECTED_ERROR_NODE_COUNT = 2
EXPECTED_TOTAL_NODE_COUNT = 8


class _OfflineBackend:
    chat_token_limit = 20000

    def __init__(self, embed_fn: Callable[[str], list[float]]) -> None:
        self._embed_fn = embed_fn
        self.prompt = ""

    def create_embedding(self, input_content: str | list[str]) -> list[float] | list[list[float]]:
        if isinstance(input_content, list):
            return [self._embed_fn(item) for item in input_content]
        return self._embed_fn(input_content)

    def build_messages_and_calculate_token(self, **_kwargs: object) -> int:
        return 500

    def build_messages_and_create_chat_completion(self, **kwargs: object) -> str:
        self.prompt = str(kwargs.get("user_prompt", ""))
        return '{"code": "pass"}'


def _patch_backends(monkeypatch: pytest.MonkeyPatch, backend: _OfflineBackend) -> None:
    factory = lambda *_args, **_kwargs: backend  # noqa: E731
    for module in (km, es, graph_mod, vb_mod, llm_utils):
        monkeypatch.setattr(module, "APIBackend", factory)


def _traceback_for(line_str: str, missing_key: str) -> str:
    return (
        "Traceback (most recent call last):\n"
        '  File "/path/to/factor.py", line 4, in <module>\n'
        f"    {line_str}\n"
        f"KeyError: '{missing_key}'\n"
    )


def _make_step(
    task_name: str,
    description: str,
    formulation: str,
    code: str,
    *,
    ok: bool,
    execution_feedback: str,
) -> km.EvoStep:
    task = FactorTask(task_name, description, formulation)
    ws = FactorFBWorkspace(target_task=task)
    ws.inject_files(**{"factor.py": code})
    fb = FactorSingleFeedback(
        execution_feedback=execution_feedback,
        final_decision=ok,
        value_generated_flag=ok,
    )
    evo = EvolvingItem([task])
    evo.sub_workspace_list = [ws]
    return km.EvoStep(evo, feedback=CoSTEERMultiFeedback([fb]))


@pytest.mark.offline
def test_pd_vector_base_sorts_results_when_topk_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    vectors = {
        "lower_sim": [1.0, 0.04, 0.0],
        "higher_sim": [1.0, 0.01, 0.0],
        "query": [1.0, 0.0, 0.0],
    }
    backend = _OfflineBackend(lambda text: vectors[text])
    _patch_backends(monkeypatch, backend)

    vb = PDVectorBase()
    vb.add(Document(content="lower_sim", label="error"))
    vb.add(Document(content="higher_sim", label="error"))

    docs, scores = vb.search(content="query", topk_k=None, similarity_threshold=SIMILARITY_THRESHOLD)
    assert [doc.content for doc in docs] == ["higher_sim", "lower_sim"]
    assert scores[0] > scores[1] > SIMILARITY_THRESHOLD


@pytest.mark.offline
def test_graph_get_node_by_content_exact_first_and_fuzzy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vectors = {
        "comp_exact": [1.0, 0.0, 0.0],
        "err_upper": [1.0, 0.0, 0.0],
        "err_lower": [1.0, 0.0, 0.0],
        "err_fuzzy_query": [1.0, 0.01, 0.0],
        "err_fuzzy_farther": [1.0, 0.03, 0.0],
        "err_fuzzy_closer": [1.0, 0.012, 0.0],
    }
    backend = _OfflineBackend(lambda text: vectors[text])
    _patch_backends(monkeypatch, backend)

    g = UndirectedGraph(path=tmp_path / "graph.pkl")
    comp_node = UndirectedNode(content="comp_exact", label="component")
    err_upper = UndirectedNode(content="err_upper", label="error")
    err_lower = UndirectedNode(content="err_lower", label="error")
    g.add_node(comp_node)
    g.add_node(err_upper)
    g.add_node(err_lower)

    # Even with identical embeddings (cosine similarity 1.0), exact content & label constraint win.
    assert g.get_node_by_content("err_lower", constraint_labels=["error"]) is err_lower
    assert g.get_node_by_content("err_upper", constraint_labels=["error"]) is err_upper

    # When no exact content match exists, semantic fallback (> 0.999) selects highest similarity.
    g2 = UndirectedGraph(path=tmp_path / "graph2.pkl")
    farther = UndirectedNode(content="err_fuzzy_farther", label="error")
    closer = UndirectedNode(content="err_fuzzy_closer", label="error")
    g2.add_node(farther)
    g2.add_node(closer)
    assert g2.get_node_by_content("err_fuzzy_query", constraint_labels=["error"]) is closer


def _build_price_task_steps(name: str, op: str) -> dict[bool, km.EvoStep]:
    def code_line(field: str) -> str:
        return f'prices.pop("{field}")' if op == "pop" else f'close = prices["{field}"]'

    key = "Close" if name == "B" else "close"
    wrong_key = "Close" if key == "close" else "close"
    expr = {"A": "close * 2", "B": "close + 1", "C": "close * 3"}[name]
    desc = f"Process {key} from price record"
    out = {
        False: _make_step(
            name,
            desc,
            expr,
            f"import json\n{code_line(wrong_key)}\nresult = {expr}\n",
            ok=False,
            execution_feedback=_traceback_for(code_line(wrong_key), wrong_key),
        ),
    }
    if name != "C":
        out[True] = _make_step(
            name,
            desc,
            expr,
            f"import json\n{code_line(key)}\nresult = {expr}\n",
            ok=True,
            execution_feedback="Execution succeeded without error.",
        )
    return out


@pytest.mark.offline
@pytest.mark.parametrize("op", ["pop", "read"])
@pytest.mark.parametrize("mode", ["case", "far", "near", "fold"])
@pytest.mark.parametrize("order", ["AB", "BA"])
def test_costeer_preserves_distinct_error_nodes_and_selects_exact_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    op: str,
    mode: str,
    order: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RD_AGENT_SETTINGS, "cache_with_pickle", False)
    monkeypatch.setattr(
        RD_AGENT_SETTINGS,
        "artifact_signing_key",
        "shared-secret-with-sufficient-entropy-for-offline-tests",
    )
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "ws")

    def code_line(field: str) -> str:
        return f'prices.pop("{field}")' if op == "pop" else f'close = prices["{field}"]'

    errors = [f"ErrorType: KeyError\nError line: {code_line(k)}" for k in ("Close", "close")]
    vectorizer = HashingVectorizer(n_features=2048, lowercase=(mode == "fold"))

    def embed(text: str) -> list[float]:
        if mode in ("far", "near") and text in errors:
            delta = 0.05 if mode == "far" else 0.02
            return [1.0, delta if text == errors[1] else 0.0] + [0.0] * 2046
        return vectorizer.transform([text]).toarray()[0].tolist()

    backend = _OfflineBackend(embed)
    _patch_backends(monkeypatch, backend)

    cfg = FactorCoSTEERSettings(
        v2_query_error_limit=1,
        v2_knowledge_sampler=1.0,
        v2_error_summary=False,
    )
    monkeypatch.setattr(es, "FACTOR_COSTEER_SETTINGS", cfg)

    steps = {k: _build_price_task_steps(k, op) for k in ("A", "B", "C")}
    ids = {k: steps[k][False].evolvable_subjects.sub_tasks[0].get_task_information() for k in ("A", "B", "C")}

    kb_path = tmp_path / "kb.pkl"
    rag = km.CoSTEERRAGStrategyV2(settings=cfg, dump_knowledge_base_path=kb_path)
    history: list[km.EvoStep] = []
    for name in order:
        for ok in (False, True):
            history.append(steps[name][ok])
            rag.generate_knowledge(history)

    rag.dump_knowledge_base()
    fresh = km.CoSTEERRAGStrategyV2(settings=cfg, former_knowledge_base_path=kb_path)
    kb = fresh.knowledgebase
    error_nodes = kb.graph.get_all_nodes_by_label_list(["error"])
    assert len(error_nodes) == EXPECTED_ERROR_NODE_COUNT
    assert kb.graph.size() == kb.graph.vector_base.shape()[0] == EXPECTED_TOTAL_NODE_COUNT

    trial = steps["C"][False]
    fresh.generate_knowledge([trial])
    # analyze_error must attach strictly one error node, not [node, raw_str].
    assert len(kb.working_trace_error_analysis[ids["C"]][0]) == 1

    evo = trial.evolvable_subjects
    queried = fresh.query(evo, [trial])
    [(err_header, (failed_kn, fixed_kn))] = queried.task_to_similar_error_successful_knowledge[ids["C"]]
    assert failed_kn.target_task.name == "A"
    assert fixed_kn.target_task.name == "A"
    assert code_line("Close") in err_header

    scen = Mock()
    scen.get_scenario_all_desc.return_value = "Read a price record from prices.json."
    strategy = es.FactorMultiProcessEvolvingStrategy(scen=scen, settings=cfg)
    backend.prompt = ""
    strategy.implement_one_task(evo.sub_tasks[0], queried)
    similar_err_section = backend.prompt.split("Here are some success implements")[0]
    assert "Factor information to similar error" in similar_err_section
    assert "factor_name: A\n" in similar_err_section
    assert fixed_kn.implementation.all_codes in similar_err_section


@pytest.mark.offline
def test_costeer_error_query_exact_string_trace_and_fuzzy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RD_AGENT_SETTINGS, "cache_with_pickle", False)
    monkeypatch.setattr(
        RD_AGENT_SETTINGS,
        "artifact_signing_key",
        "shared-secret-with-sufficient-entropy-for-offline-tests",
    )
    monkeypatch.setattr(RD_AGENT_SETTINGS, "workspace_path", tmp_path / "ws")

    err_a = 'ErrorType: KeyError\nError line: prices.pop("Close")'
    err_b = 'ErrorType: KeyError\nError line: prices.pop("close")'
    err_d = 'ErrorType: KeyError\nError line: record.pop("Close")'
    vectors = {
        err_a: [1.0, 0.0, 0.0],
        err_b: [1.0, 0.02, 0.0],
        err_d: [1.0, 0.005, 0.0],  # closer to err_a than err_b, both > 0.999
    }
    vectorizer = HashingVectorizer(n_features=3)
    backend = _OfflineBackend(lambda text: vectors.get(text, vectorizer.transform([text]).toarray()[0].tolist()))
    _patch_backends(monkeypatch, backend)

    cfg = FactorCoSTEERSettings(v2_query_error_limit=1, v2_knowledge_sampler=1.0, v2_error_summary=False)
    rag = km.CoSTEERRAGStrategyV2(settings=cfg)

    # Task C fails first before A or B succeeds, so C's working_trace_error_analysis stores a raw str.
    step_c_fail = _make_step(
        "C",
        "Desc C",
        "close * 3",
        'prices.pop("Close")\n',
        ok=False,
        execution_feedback=_traceback_for('prices.pop("Close")', "Close"),
    )
    step_b_fail = _make_step(
        "B",
        "Desc B",
        "close + 1",
        'prices.pop("close")\n',
        ok=False,
        execution_feedback=_traceback_for('prices.pop("close")', "close"),
    )
    step_b_ok = _make_step("B", "Desc B", "close + 1", 'prices.pop("Close")\n', ok=True, execution_feedback="ok")
    step_a_fail = _make_step(
        "A",
        "Desc A",
        "close * 2",
        'prices.pop("Close")\n',
        ok=False,
        execution_feedback=_traceback_for('prices.pop("Close")', "Close"),
    )
    step_a_ok = _make_step("A", "Desc A", "close * 2", 'prices.pop("close")\n', ok=True, execution_feedback="ok")

    history = [step_c_fail, step_b_fail, step_b_ok, step_a_fail, step_a_ok]
    for idx in range(1, len(history) + 1):
        rag.generate_knowledge(history[:idx])

    c_info = step_c_fail.evolvable_subjects.sub_tasks[0].get_task_information()
    assert isinstance(rag.knowledgebase.working_trace_error_analysis[c_info][0][0], str)

    # Even though B succeeded before A and C holds a raw str, exact resolution in error_query picks A.
    queried_c = rag.query(step_c_fail.evolvable_subjects, history)
    [(_, (_, fixed_for_c))] = queried_c.task_to_similar_error_successful_knowledge[c_info]
    assert fixed_for_c.target_task.name == "A"

    # Task D has no exact error node in the graph; semantic fallback (> 0.999) selects closer A over earlier B.
    step_d_fail = _make_step(
        "D",
        "Desc D",
        "close * 4",
        'record.pop("Close")\n',
        ok=False,
        execution_feedback=_traceback_for('record.pop("Close")', "Close"),
    )
    history.append(step_d_fail)
    rag.generate_knowledge(history)
    d_info = step_d_fail.evolvable_subjects.sub_tasks[0].get_task_information()
    queried_d = rag.query(step_d_fail.evolvable_subjects, history)
    [(_, (_, fixed_for_d))] = queried_d.task_to_similar_error_successful_knowledge[d_info]
    assert fixed_for_d.target_task.name == "A"
