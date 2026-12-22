from unittest.mock import patch

from rdagent.components.knowledge_management.vector_base import Document, PDVectorBase


def test_search_ranks_all_results_when_limit_is_omitted() -> None:
    store = PDVectorBase()
    store.add([Document("partial", embedding=[3, 4]), Document("exact", embedding=[1, 0])])

    with patch("rdagent.components.knowledge_management.vector_base.APIBackend") as backend:
        backend.return_value.create_embedding.return_value = [1, 0]
        docs, scores = store.search("query")

    assert [doc.content for doc in docs] == ["exact", "partial"]
    assert scores == [1.0, 0.6]


def test_search_with_no_matching_labels_returns_empty_results() -> None:
    store = PDVectorBase()
    store.add(Document("excluded", label="other", embedding=[1, 0]))

    with patch("rdagent.components.knowledge_management.vector_base.APIBackend") as backend:
        assert store.search("query", topk_k=1, constraint_labels=["wanted"]) == ([], [])
        backend.assert_not_called()


def test_search_limits_results_after_filtering_labels() -> None:
    store = PDVectorBase()
    store.add(Document("excluded", label="other", embedding=[1, 0]))
    store.add(Document("first", label="wanted", embedding=[3, 4]))
    store.add(Document("second", label="wanted", embedding=[4, 3]))

    with patch("rdagent.components.knowledge_management.vector_base.APIBackend") as backend:
        backend.return_value.create_embedding.return_value = [1, 0]
        docs, scores = store.search("query", topk_k=1, constraint_labels=["wanted"])

    assert [doc.content for doc in docs] == ["second"]
    assert scores == [0.8]


def test_search_preserves_tie_order_when_limit_includes_all_matches() -> None:
    store = PDVectorBase()
    embeddings = [[3, 4], [1, 0], [4, 3]]
    for i in range(60):
        label = "wanted" if i % 5 else "other"
        store.add(Document(str(i), label=label, embedding=embeddings[i % 3]))

    with patch("rdagent.components.knowledge_management.vector_base.APIBackend") as backend:
        backend.return_value.create_embedding.return_value = [1, 0]
        docs, scores = store.search("query", constraint_labels=["wanted"])
        limited, limited_scores = store.search("query", topk_k=len(docs), constraint_labels=["wanted"])

    assert [doc.id for doc in limited] == [doc.id for doc in docs]
    assert limited_scores == scores
