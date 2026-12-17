"""Settings, read from environment variables and an optional .env file."""

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

# usecwd=True: look for .env from where you run the command, not where the package is installed.
load_dotenv(find_dotenv(usecwd=True))


def _env(name: str, default: str) -> str:
    """Treat a blank value in .env the same as an unset one."""
    return os.getenv(name, "").strip() or default


@dataclass(frozen=True)
class Settings:
    qdrant_url: str = _env("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str = _env("QDRANT_API_KEY", "")
    collection_name: str = _env("QDRANT_COLLECTION", "fde_docs")
    embed_model: str = _env("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    chat_model: str = _env("OLLAMA_CHAT_MODEL", "qwen3.6:35b-a3b")
    min_score: float = float(_env("RAG_MIN_SCORE", "0.55"))
    top_k: int = int(_env("RAG_TOP_K", "3"))
    chunk_size: int = int(_env("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "120"))
    data_dir: str = _env("DATA_DIR", "data")
    max_file_mb: int = int(_env("MAX_FILE_MB", "25"))
    langfuse_base_url: str = _env(
        "LANGFUSE_BASE_URL", _env("LANGFUSE_HOST", "http://localhost:3000")
    )
    langfuse_public_key: str = _env("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = _env("LANGFUSE_SECRET_KEY", "")


settings = Settings()
