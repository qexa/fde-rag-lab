import sys
from dataclasses import replace

import pytest

from fde_rag_lab import tracing


def use_keys(monkeypatch, public="", secret=""):
    changed = replace(tracing.settings, langfuse_public_key=public, langfuse_secret_key=secret)
    monkeypatch.setattr(tracing, "settings", changed)


def test_tracing_is_off_without_keys(monkeypatch):
    use_keys(monkeypatch)
    trace, finish = tracing.start_trace("q")
    assert isinstance(trace, tracing.NoTrace)
    finish()


def test_missing_sdk_does_not_break_the_agent(monkeypatch):
    use_keys(monkeypatch, "pk", "sk")
    monkeypatch.setitem(sys.modules, "langfuse", None)  # makes the import fail
    assert isinstance(tracing.start_trace("q")[0], tracing.NoTrace)


def test_real_sdk_records_nested_observations(monkeypatch):
    """Uses the installed SDK with an in-memory exporter, so nothing leaves the machine."""
    langfuse = pytest.importorskip("langfuse")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    real = langfuse.Langfuse

    def offline_client(**kwargs):
        return real(**kwargs, span_exporter=exporter, tracer_provider=TracerProvider())

    monkeypatch.setattr(langfuse, "Langfuse", offline_client)
    use_keys(monkeypatch, "pk-test", "sk-test")

    trace, finish = tracing.start_trace("question")
    trace.span(name="retrieve", input="question").end(output=["chunk"])
    trace.generation(name="grade", model="stub", input="prompt").end(output="yes")
    trace.update(output="answer")
    finish()

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"crag", "retrieve", "grade"}
    root_id = spans["crag"].context.span_id
    assert spans["retrieve"].parent.span_id == root_id
    assert spans["grade"].parent.span_id == root_id
    assert spans["grade"].attributes["langfuse.observation.type"] == "generation"
    assert spans["crag"].attributes["langfuse.observation.output"] == "answer"
