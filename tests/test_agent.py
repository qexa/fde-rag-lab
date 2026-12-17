from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient

from fde_rag_lab.agent import REFUSAL, build_graph, is_yes
from fde_rag_lab.ingest import ingest_directory


class StubEmbedder:
    def __init__(self, vector=(1.0, 0.0)):
        self.vector = list(vector)

    def embed_query(self, text):
        return self.vector

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


class StubLLM:
    def __init__(self, verdict):
        self.verdict = verdict
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        grading = "relevance grader" in prompt
        return SimpleNamespace(content=self.verdict if grading else "answer [doc.md, 0]")


@pytest.fixture
def qdrant(tmp_path):
    (tmp_path / "doc.md").write_text("Restart the VPN client.", encoding="utf-8")
    client = QdrantClient(":memory:")
    ingest_directory(tmp_path, embedder=StubEmbedder(), qdrant=client)
    return client


def run(qdrant, llm, embedder=None):
    graph = build_graph(embedder=embedder or StubEmbedder(), qdrant=qdrant, llm=llm)
    return graph.invoke({"question": "How do I fix the VPN?"})


def test_relevant_chunk_produces_answer(qdrant):
    result = run(qdrant, StubLLM("**Yes.**"))
    assert result["answer"] == "answer [doc.md, 0]"
    assert result["graded_context"][0]["source"] == "doc.md"


def test_irrelevant_chunk_is_refused(qdrant):
    assert run(qdrant, StubLLM("no"))["answer"] == REFUSAL


def test_low_similarity_is_refused_without_calling_the_llm(qdrant):
    llm = StubLLM("yes")
    assert run(qdrant, llm, StubEmbedder((0.0, 1.0)))["answer"] == REFUSAL
    assert llm.prompts == []


def test_missing_collection_gives_clear_error():
    with pytest.raises(RuntimeError, match="fde-ingest"):
        run(QdrantClient(":memory:"), StubLLM("yes"))


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [("yes", True), ("Yes.", True), ("**yes**", True), ("no", False), ("", False)],
)
def test_is_yes(verdict, expected):
    assert is_yes(verdict) is expected
