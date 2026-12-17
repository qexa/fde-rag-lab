# Local AI Lab Architecture Overview (sample)

## Core Services

- **Vector database:** Qdrant running in Docker on port 6333 (`fde_docs` collection).
- **Inference and embeddings:** Ollama serving a chat model and `nomic-embed-text`.
- **Observability (optional):** Langfuse tracing, self-hosted or cloud.
- **Remote access (optional):** A Tailscale tailnet, with no public port forwarding.
