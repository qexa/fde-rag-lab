"""Ingest local documents (.txt, .md, .pdf) into Qdrant using Ollama embeddings."""

import argparse
import sys
import uuid
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from fde_rag_lab.config import settings
from fde_rag_lab.errors import SERVICE_ERRORS, explain
from fde_rag_lab.prefixes import as_document
from fde_rag_lab.services import make_qdrant

SUPPORTED = {".txt", ".md", ".pdf"}
BATCH_SIZE = 32


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return ""


def find_files(target: Path) -> list[Path]:
    """Supported files under target. Skips hidden paths, links, and files that are too big."""
    root = target.resolve()
    limit = settings.max_file_mb * 1024 * 1024
    found = []
    for p in sorted(target.rglob("*")):
        rel = p.relative_to(target)
        if p.suffix.lower() not in SUPPORTED or any(part.startswith(".") for part in rel.parts):
            continue
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            print(f"Skipped {rel.as_posix()}: links are not followed.")
            continue
        if not p.is_file():
            continue
        if p.stat().st_size > limit:
            print(f"Skipped {rel.as_posix()}: larger than MAX_FILE_MB ({settings.max_file_mb}).")
            continue
        found.append(p)
    return found


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Split text into fixed-size character chunks that overlap."""
    size = settings.chunk_size if size is None else size
    overlap = settings.chunk_overlap if overlap is None else overlap
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")

    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def _delete_source(qdrant: QdrantClient, source: str) -> None:
    """Remove a file's old chunks so re-ingesting never leaves duplicates or stale text."""
    match = FieldCondition(key="source", match=MatchValue(value=source))
    qdrant.delete(
        collection_name=settings.collection_name,
        points_selector=FilterSelector(filter=Filter(must=[match])),
    )


def _ensure_collection(qdrant: QdrantClient, size: int, *, reset: bool) -> None:
    name = settings.collection_name
    if reset and qdrant.collection_exists(name):
        qdrant.delete_collection(name)
    if not qdrant.collection_exists(name):
        qdrant.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )
        return
    existing = qdrant.get_collection(name).config.params.vectors.size
    if existing != size:
        raise RuntimeError(
            f"Collection '{name}' holds {existing}-dimension vectors but the embedding model "
            f"returns {size}. Run fde-ingest --reset."
        )


def ingest_directory(
    data_dir: Path | None = None,
    *,
    reset: bool = False,
    embedder=None,
    qdrant: QdrantClient | None = None,
) -> tuple[int, int]:
    """Index every supported file under data_dir. Returns (chunks, files indexed)."""
    target = Path(data_dir or settings.data_dir)
    if not target.is_dir():
        raise RuntimeError(f"Folder '{target}' does not exist.")
    files = find_files(target)
    if not files:
        print(f"No supported documents ({', '.join(sorted(SUPPORTED))}) found in '{target}'.")
        if reset:
            qdrant = qdrant or make_qdrant()
            qdrant.delete_collection(settings.collection_name)
            print(f"Removed collection '{settings.collection_name}'.")
        return 0, 0

    embedder = embedder or OllamaEmbeddings(model=settings.embed_model)
    qdrant = qdrant or make_qdrant()
    name = settings.collection_name

    # Probe the model before touching the collection, so --reset cannot wipe the index
    # and then fail because Ollama is unavailable.
    size = len(embedder.embed_query("dimension probe"))
    _ensure_collection(qdrant, size, reset=reset)

    total = 0
    failed: list[str] = []
    for path in files:
        source = path.relative_to(target).as_posix()
        try:
            text = load_text(path)
        except Exception as exc:  # a corrupt or encrypted file must not stop the run
            print(f"Skipped {source}: {exc}")
            failed.append(source)
            continue

        chunks = chunk_text(text)
        if not chunks:
            print(f"Warning: no text found in {source}.")
        vectors: list[list[float]] = []
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = [as_document(c) for c in chunks[i : i + BATCH_SIZE]]
            vectors.extend(embedder.embed_documents(batch))

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{idx}")),
                vector=vector,
                payload={"source": source, "chunk": idx, "text": chunk},
            )
            for idx, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        _delete_source(qdrant, source)
        for i in range(0, len(points), BATCH_SIZE):
            qdrant.upsert(collection_name=name, points=points[i : i + BATCH_SIZE])
        total += len(points)

    indexed = len(files) - len(failed)
    print(f"Indexed {total} chunks from {indexed} file(s) into '{name}'.")
    if failed:
        raise RuntimeError(f"{len(failed)} file(s) could not be read: {', '.join(failed)}")
    return total, indexed


def main() -> None:
    parser = argparse.ArgumentParser(description="Index local documents into Qdrant.")
    parser.add_argument(
        "data_dir", nargs="?", type=Path, help="folder to index (default: DATA_DIR)"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="drop the collection first (after deleting files or changing the embedding model)",
    )
    args = parser.parse_args()
    try:
        ingest_directory(args.data_dir, reset=args.reset)
    except SERVICE_ERRORS as exc:
        sys.exit(explain(exc))


if __name__ == "__main__":
    main()
