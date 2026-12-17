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

Qdrant listens on `127.0.0.1` only and requires `QDRANT_API_KEY`. To reach it from your own devices,
join them to a private Tailscale network and forward the port on this machine:

```bash
sudo tailscale serve --bg --tcp=6333 tcp://localhost:6333
```

Then open `http://<this-machine-tailnet-name>:6333/dashboard` and enter the key. Use your tailnet
access rules to limit which devices can connect. Never use `tailscale funnel` for this port, because
it publishes to the internet.

If Langfuse runs on another machine, set `LANGFUSE_BASE_URL=http://<that-machine-ip>:3000` here and
`NEXTAUTH_URL` to the same address in the Langfuse server's `.env`.
