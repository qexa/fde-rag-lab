"""Task prefixes that nomic-embed-text expects. Other embedding models get the text unchanged."""

from fde_rag_lab.config import settings


def _prefix(task: str, text: str) -> str:
    return f"{task}: {text}" if "nomic" in settings.embed_model else text


def as_query(text: str) -> str:
    return _prefix("search_query", text)


def as_document(text: str) -> str:
    return _prefix("search_document", text)
