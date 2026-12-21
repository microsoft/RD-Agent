import pytest

from rdagent.components.knowledge_management.graph import UndirectedGraph, UndirectedNode

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("content", ["normalize features", ["normalize features"]])
def test_query_by_content_passes_query_as_node(content):
    graph = UndirectedGraph.__new__(UndirectedGraph)
    expected = UndirectedNode(content="normalize features", label="component")
    calls = []

    def semantic_search(node, topk_k=None, similarity_threshold=0.0):
        calls.append((node, topk_k, similarity_threshold))
        return [expected]

    graph.semantic_search = semantic_search
    graph.query_by_node = lambda node, **kwargs: [node]

    assert graph.query_by_content(content, topk_k=3, similarity_threshold=0.5) == [expected]
    assert calls == [("normalize features", 3, 0.5)]
