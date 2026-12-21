from __future__ import annotations

import re

import pytest
from rdagent.components.knowledge_management import vector_base as core
from rdagent.scenarios.kaggle.knowledge_management import vector_base as kg

VOCAB = ("data", "leakage", "avoid", "during", "training")


class _LocalEmbeddingBackend:
    """Deterministic offline word-frequency embedding stub."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def create_embedding(self, input_content: str | list[str]) -> list[int] | list[list[int]]:
        def encode(text: str) -> list[int]:
            words = re.findall(r"[a-z]+", text.lower())
            return [words.count(word) for word in VOCAB]

        if isinstance(input_content, str):
            return encode(input_content)
        self.calls.append(list(input_content))
        return [encode(text) for text in input_content]


@pytest.fixture
def local_embedding_backend(monkeypatch: pytest.MonkeyPatch) -> _LocalEmbeddingBackend:
    backend = _LocalEmbeddingBackend()
    monkeypatch.setattr(core, "APIBackend", lambda: backend)
    monkeypatch.setattr(kg, "APIBackend", lambda: backend)
    return backend


@pytest.mark.offline
@pytest.mark.parametrize(
    ("content", "size", "overlap", "expected"),
    [
        ("abcdef", 4, 0, ["abcd", "ef"]),
        ("abcdef", 4, 1, ["abcd", "def"]),
        ("abcdef", 4, 2, ["abcd", "cdef"]),
        ("abcdef", 4, 3, ["abcd", "bcde", "cdef"]),
        (
            "avoid data leakage during training",
            13,
            7,
            ["avoid data le", "data leakage ", "eakage during", " during train", "g training"],
        ),
        ("abc", 10, 3, ["abc"]),
        ("abcd", 4, 2, ["abcd"]),
        ("", 4, 2, []),
    ],
)
def test_split_string_into_chunks(content: str, size: int, overlap: int, expected: list[str]) -> None:
    assert core.split_string_into_chunks(content, chunk_size=size, overlap=overlap) == expected


@pytest.mark.offline
@pytest.mark.parametrize(
    ("size", "overlap"),
    [
        (4, -1),
        (4, 4),
        (4, 5),
        (0, 0),
        (-2, 0),
    ],
)
def test_split_string_into_chunks_rejects_invalid_bounds(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="Expected 0 <= overlap < size"):
        core.split_string_into_chunks("abcdef", chunk_size=size, overlap=overlap)


@pytest.mark.offline
def test_knowledge_metadata_split_into_trunk_applies_overlap(
    local_embedding_backend: _LocalEmbeddingBackend,
) -> None:
    doc = core.KnowledgeMetaData(content="abcdef")
    doc.split_into_trunk(size=4, overlap=2)

    expected_trunks = ["abcd", "cdef"]
    assert doc.trunks == expected_trunks
    assert local_embedding_backend.calls == [expected_trunks]
    assert len(doc.trunks_embedding) == len(expected_trunks)


@pytest.mark.offline
def test_kg_knowledge_document_split_into_trunk_applies_overlap(
    local_embedding_backend: _LocalEmbeddingBackend,
) -> None:
    doc = kg.KGKnowledgeDocument(content="abcdef")
    doc.split_into_trunk(size=4, overlap=2)

    expected_trunks = ["abcd", "cdef"]
    assert doc.trunks == expected_trunks
    assert local_embedding_backend.calls == [expected_trunks]
    assert len(doc.trunks_embedding) == len(expected_trunks)


@pytest.mark.offline
def test_pd_vector_base_search_finds_phrase_across_chunk_boundary(
    local_embedding_backend: _LocalEmbeddingBackend,
) -> None:
    assert local_embedding_backend.calls == []
    content = "avoid data leakage during training"
    query = "data leakage"

    no_overlap_doc = core.KnowledgeMetaData(content=content)
    no_overlap_doc.split_into_trunk(size=13, overlap=0)
    no_overlap_vb = core.PDVectorBase()
    no_overlap_vb.add(no_overlap_doc)
    docs_without, _ = no_overlap_vb.search(query, similarity_threshold=0.9)
    assert docs_without == []

    overlap_doc = core.KnowledgeMetaData(content=content)
    overlap_doc.split_into_trunk(size=13, overlap=7)
    overlap_vb = core.PDVectorBase()
    overlap_vb.add(overlap_doc)
    docs_with, similarities = overlap_vb.search(query, similarity_threshold=0.9)
    assert len(docs_with) == 1
    assert similarities == [pytest.approx(1.0)]
