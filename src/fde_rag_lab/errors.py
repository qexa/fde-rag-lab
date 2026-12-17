"""Turn expected setup failures into one-line messages instead of tracebacks."""

from ollama import ResponseError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from fde_rag_lab.config import settings

SERVICE_ERRORS = (
    RuntimeError,
    ConnectionError,
    ResponseError,
    ResponseHandlingException,
    UnexpectedResponse,
)


def explain(exc: Exception) -> str:
    if isinstance(exc, ConnectionError):
        return "Cannot reach Ollama. Is it running? Check OLLAMA_HOST if it is on another machine."
    if isinstance(exc, ResponseError):
        return f"Ollama error: {exc.error}. Is the model pulled? Try: ollama pull <model>"
    if isinstance(exc, ResponseHandlingException):
        return f"Cannot reach Qdrant at {settings.qdrant_url}. Try: docker compose up -d"
    if isinstance(exc, UnexpectedResponse) and exc.status_code == 401:
        return "Qdrant rejected the key. Set the same QDRANT_API_KEY in .env and restart Qdrant."
    return str(exc)
