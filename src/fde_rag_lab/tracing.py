"""Optional Langfuse tracing (Python SDK v5). Does nothing unless both API keys are set."""

from fde_rag_lab.config import settings


class NoTrace:
    """Stand-in used when tracing is off."""

    def span(self, **_):
        return self

    def generation(self, **_):
        return self

    def update(self, **_):
        return self

    def end(self, **_):
        return self


class Trace:
    """Wraps one Langfuse observation in the small interface the agent uses."""

    def __init__(self, observation):
        self._observation = observation

    def span(self, *, name, **kwargs):
        return Trace(self._observation.start_observation(name=name, **kwargs))

    def generation(self, *, name, **kwargs):
        child = self._observation.start_observation(name=name, as_type="generation", **kwargs)
        return Trace(child)

    def update(self, **kwargs):
        self._observation.update(**kwargs)
        return self

    def end(self, **kwargs):
        if kwargs:
            self._observation.update(**kwargs)
        self._observation.end()
        return self


def start_trace(question: str):
    """Return (trace, finish). Call finish() once; it closes the trace and sends it."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return NoTrace(), lambda: None

    try:
        from langfuse import Langfuse
    except ImportError:
        print("Langfuse keys are set but the SDK is missing. Run: uv sync --extra tracing")
        return NoTrace(), lambda: None

    client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )
    root = client.start_observation(name="crag", as_type="chain", input=question)

    def finish() -> None:
        root.end()
        client.flush()

    return Trace(root), finish
