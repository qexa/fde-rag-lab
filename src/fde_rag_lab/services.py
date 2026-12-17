"""Shared, safety-checked client setup."""

import sys
from urllib.parse import urlparse

from qdrant_client import QdrantClient

from fde_rag_lab.config import settings

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local(url: str) -> bool:
    return (urlparse(url).hostname or "") in LOCAL_HOSTS


def make_qdrant() -> QdrantClient:
    """Connect to Qdrant with the API key. Refuses to run without one."""
    if not settings.qdrant_api_key:
        raise RuntimeError(
            "QDRANT_API_KEY is not set. Copy .env.example to .env and add a key "
            "(openssl rand -hex 32)."
        )
    if urlparse(settings.qdrant_url).scheme == "http" and not is_local(settings.qdrant_url):
        print(
            "Warning: sending the Qdrant key over plain HTTP to a remote host. "
            "Use HTTPS or a private encrypted network such as a VPN.",
            file=sys.stderr,
        )
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
