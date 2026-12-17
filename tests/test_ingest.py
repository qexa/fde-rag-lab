import pytest
from qdrant_client import QdrantClient

from fde_rag_lab.config import settings
from fde_rag_lab.ingest import chunk_text, ingest_directory


class StubEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_chunk_text_single_chunk():
    text = "Short SOP content for testing."
    assert chunk_text(text, size=100, overlap=20) == [text]


def test_chunk_text_overlap():
    chunks = chunk_text("a" * 100, size=60, overlap=20)
    assert [len(c) for c in chunks] == [60, 60]


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("text", size=10, overlap=10)


def test_reingest_does_not_duplicate_or_keep_stale_chunks(tmp_path):
    qdrant = QdrantClient(":memory:")
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "same.md").write_text("x" * 2000, encoding="utf-8")

    def run():
        ingest_directory(tmp_path, embedder=StubEmbedder(), qdrant=qdrant)
        return qdrant.count(settings.collection_name).count

    first = run()
    assert run() == first

    (tmp_path / "a" / "same.md").write_text("short", encoding="utf-8")
    assert run() == first // 2 + 1


def test_bad_file_is_reported_and_the_rest_are_indexed(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    (tmp_path / "good.md").write_text("useful text", encoding="utf-8")
    qdrant = QdrantClient(":memory:")
    with pytest.raises(RuntimeError, match="bad.pdf"):
        ingest_directory(tmp_path, embedder=StubEmbedder(), qdrant=qdrant)
    assert qdrant.count(settings.collection_name).count == 1


def test_reset_keeps_the_index_if_the_model_is_unavailable(tmp_path):
    (tmp_path / "doc.md").write_text("text", encoding="utf-8")
    qdrant = QdrantClient(":memory:")
    ingest_directory(tmp_path, embedder=StubEmbedder(), qdrant=qdrant)

    class DownEmbedder(StubEmbedder):
        def embed_query(self, text):
            raise ConnectionError

    with pytest.raises(ConnectionError):
        ingest_directory(tmp_path, reset=True, embedder=DownEmbedder(), qdrant=qdrant)
    assert qdrant.count(settings.collection_name).count == 1


def test_changed_vector_size_gives_clear_error(tmp_path):
    (tmp_path / "doc.md").write_text("text", encoding="utf-8")
    qdrant = QdrantClient(":memory:")
    ingest_directory(tmp_path, embedder=StubEmbedder(), qdrant=qdrant)

    class BiggerEmbedder(StubEmbedder):
        def embed_query(self, text):
            return [1.0, 0.0, 0.0, 0.0]

    with pytest.raises(RuntimeError, match="--reset"):
        ingest_directory(tmp_path, embedder=BiggerEmbedder(), qdrant=qdrant)


def test_reset_on_empty_folder_clears_the_index(tmp_path):
    (tmp_path / "doc.md").write_text("text", encoding="utf-8")
    qdrant = QdrantClient(":memory:")
    ingest_directory(tmp_path, embedder=StubEmbedder(), qdrant=qdrant)
    (tmp_path / "doc.md").unlink()
    ingest_directory(tmp_path, reset=True, embedder=StubEmbedder(), qdrant=qdrant)
    assert not qdrant.collection_exists(settings.collection_name)


def test_missing_folder_gives_clear_error(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        ingest_directory(tmp_path / "nope")


def test_links_hidden_and_oversized_files_are_skipped(tmp_path, monkeypatch):
    outside = tmp_path / "outside.md"
    outside.write_text("private notes", encoding="utf-8")
    docs = tmp_path / "docs"
    (docs / ".git").mkdir(parents=True)
    (docs / ".git" / "notes.md").write_text("hidden", encoding="utf-8")
    (docs / "link.md").symlink_to(outside)
    (docs / "big.md").write_text("x" * 2_000_000, encoding="utf-8")
    (docs / "ok.md").write_text("fine", encoding="utf-8")
    from dataclasses import replace

    from fde_rag_lab import ingest

    monkeypatch.setattr(ingest, "settings", replace(settings, max_file_mb=1))
    qdrant = QdrantClient(":memory:")
    total, indexed = ingest_directory(docs, embedder=StubEmbedder(), qdrant=qdrant)
    assert (total, indexed) == (1, 1)
