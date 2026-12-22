import math
from typing import Any

import pytest

from rdagent.components.knowledge_management.graph import (
    UndirectedGraph,
    UndirectedNode,
)
from rdagent.components.knowledge_management.vector_base import Document, PDVectorBase


def _embedding_for(similarity: float) -> list[float]:
    return [similarity, math.sqrt(1 - similarity**2)]


def _fake_backend(embeddings: dict[str, list[float]]) -> type:
    class _Backend:
        def create_embedding(self, input_content: Any) -> Any:
            if isinstance(input_content, str):
                return embeddings[input_content]
            return [embeddings[content] for content in input_content]

    return _Backend


@pytest.mark.offline
def test_search_without_topk_returns_docs_sorted_by_similarity(monkeypatch: pytest.MonkeyPatch) -> None:
    query = "query"
    similarities = {
        "missing data": 0.196116,
        "outliers": 0.242536,
        "collinearity": 0.316228,
        "high variance": 0.447214,
        "distribution shift": 0.707107,
        "severe class imbalance": 1.0,
    }
    embeddings = {query: _embedding_for(1.0)}
    embeddings.update({content: _embedding_for(similarity) for content, similarity in similarities.items()})
    monkeypatch.setattr(
        "rdagent.components.knowledge_management.vector_base.APIBackend",
        _fake_backend(embeddings),
    )

    base = PDVectorBase()
    for content in similarities:
        base.add(Document(content=content, embedding=embeddings[content]))

    docs, scores = base.search(query, similarity_threshold=0.1)

    expected_order = list(reversed(similarities))
    assert [doc.content for doc in docs] == expected_order
    assert scores == sorted(scores, reverse=True)
    assert scores == pytest.approx([similarities[content] for content in expected_order], abs=1e-6)


@pytest.mark.offline
def test_search_with_topk_returns_most_similar_docs_first(monkeypatch: pytest.MonkeyPatch) -> None:
    query = "query"
    embeddings = {query: _embedding_for(1.0)}
    for index, similarity in enumerate([0.2, 0.4, 0.6, 0.8]):
        embeddings[f"doc-{index}"] = _embedding_for(similarity)
    monkeypatch.setattr(
        "rdagent.components.knowledge_management.vector_base.APIBackend",
        _fake_backend(embeddings),
    )

    base = PDVectorBase()
    for index in range(4):
        base.add(Document(content=f"doc-{index}", embedding=embeddings[f"doc-{index}"]))

    docs, scores = base.search(query, topk_k=2, similarity_threshold=0.1)

    assert [doc.content for doc in docs] == ["doc-3", "doc-2"]
    assert scores == pytest.approx([0.8, 0.6], abs=1e-6)


@pytest.mark.offline
def test_get_node_by_content_returns_most_similar_node(monkeypatch: pytest.MonkeyPatch) -> None:
    query = "current competition"
    embeddings = {
        query: _embedding_for(1.0),
        "near match": _embedding_for(0.9999),
        "exact match": _embedding_for(1.0),
        "far match": _embedding_for(0.5),
    }
    backend = _fake_backend(embeddings)
    monkeypatch.setattr("rdagent.components.knowledge_management.vector_base.APIBackend", backend)
    monkeypatch.setattr("rdagent.components.knowledge_management.graph.APIBackend", backend)

    graph = UndirectedGraph()
    for content in ("near match", "exact match", "far match"):
        graph.add_node(UndirectedNode(content=content))

    matched = graph.get_node_by_content(query)

    assert matched is not None
    assert matched.content == "exact match"
    matches = graph.semantic_search(node=query, similarity_threshold=0.999)
    assert [node.content for node in matches] == ["exact match", "near match"]
