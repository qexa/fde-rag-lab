# Troubleshooting

## Generation is very slow or seems to hang

Large models on CPU can take minutes. Run `ollama ps` to see what is loaded, keep the model warm with
`ollama run <model> --keepalive 60m ""`, or switch to a smaller `OLLAMA_CHAT_MODEL`.

## Qdrant will not start, or rejects the key

Set `QDRANT_API_KEY` in `.env`, then run `docker compose up -d` again. A warning about using the key
over an insecure connection is expected on localhost.

## Upgrading from a copy without prefixes

Run `uv run fde-ingest --reset` once, then check `RAG_MIN_SCORE` against your own questions.

## Every question is refused

Check that `fde-ingest` indexed your files. The grader output shows which chunks passed the score
filter; if none do, lower `RAG_MIN_SCORE`.

## Duplicate results after upgrading from an older copy

Earlier versions gave chunks random IDs. Run `uv run fde-ingest --reset` once.

## A file is reported as skipped

It is corrupt, encrypted or otherwise unreadable. Other files are still indexed. Fix or remove it and
run `uv run fde-ingest` again.

## Vector dimension error

You changed the embedding model. Run `uv run fde-ingest --reset`.

## Traces do not appear

Run `uv sync --extra tracing`, confirm both API keys and `LANGFUSE_BASE_URL` are set in `.env`, and
check the server is version 4.59.0 or later. Langfuse v2 and v3 servers are not supported by this
project's SDK version. Open `<LANGFUSE_BASE_URL>/api/public/health` to check the server is up.

## Tailscale login hangs while another VPN is active

Disconnect the other VPN, sign in to Tailscale, then reconnect it with `100.64.0.0/10` allowed.
