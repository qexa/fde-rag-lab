# Architecture

## Request flow

1. **retrieve**: embed the question, fetch the top `RAG_TOP_K` chunks from Qdrant, and drop any
   scoring below `RAG_MIN_SCORE`.
2. **grade_relevance**: the chat model answers yes or no for each remaining chunk.
3. **generate** if any chunk passed, with `[filename, chunk]` citations. Otherwise **refuse**.

## Design decisions

- **Local by default.** Inference and search stay on your machine.
- **Thinking disabled** (`reasoning=False`), so reasoning models do not spend time on hidden traces,
  which matters most on CPU-only hardware.
- **Stable point IDs.** IDs come from file path and chunk number, and a file's old chunks are removed
  before new ones are written, so re-ingesting is safe.
- **Direct tracing calls.** The code calls the Langfuse SDK itself, so tracing stays optional and
  needs no LangChain callback.
- **Tracing runs separately.** The server is not in this Compose file because it is far larger than
  the rest of the project and has its own official setup.

## Remote access (optional)

To reach the services from your other devices, join them to a private network such as Tailscale and
set in `.env`:

```bash
BIND_ADDR=<this-machine-tailnet-ip>
QDRANT_URL=http://<this-machine-tailnet-ip>:6333
```

If Langfuse runs on another machine, set `LANGFUSE_BASE_URL=http://<that-machine-ip>:3000` here and
`NEXTAUTH_URL` to the same address in the Langfuse server's `.env`.

Qdrant has no authentication in this setup, so anyone who can reach that address can read your
indexed text. Never use `0.0.0.0` on an untrusted network or forward these ports publicly.
