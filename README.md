# fde-rag-lab

A local-first, self-checking **Corrective RAG (CRAG)** pipeline. It searches your own documents,
has a local LLM grade each result, and either answers with citations or says it does not know.
Embedding, search, grading and generation all run on your machine. No cloud API keys.

```text
question -> retrieve -> grade relevance -> generate cited answer
                                        \-> refuse
```

## Stack

| Part | Tool |
|---|---|
| Orchestration | LangGraph |
| Vector database | Qdrant (Docker) |
| Models | Ollama (`qwen3.6:35b-a3b`, `nomic-embed-text`) |
| Tracing (optional) | Langfuse (Cloud or self-hosted v4) |
| Tooling | uv, Ruff, pytest, GitHub Actions |

## Requirements

- Linux or macOS (Windows: use WSL2)
- [uv](https://docs.astral.sh/uv/), [Docker](https://docs.docker.com/get-docker/) with Compose, and
  [Ollama](https://ollama.com/)
- Disk and RAM for your chat model. The default is a download of about 24 GB. On smaller machines,
  set `OLLAMA_CHAT_MODEL` in `.env` to any smaller Ollama chat model.

## Quick start

```bash
cp .env.example .env
# set QDRANT_API_KEY in .env (openssl rand -hex 32)
uv sync
ollama pull nomic-embed-text
ollama pull qwen3.6:35b-a3b        # or your smaller model
docker compose up -d               # starts Qdrant
uv run fde-ingest                  # indexes everything under data/
uv run fde-agent "What should I do if Tailscale hangs during login while another VPN is active?"
uv run fde-agent "What is the PTO policy for contractors?"   # should refuse
```

## Use your own documents

Put `.txt`, `.md` or `.pdf` files in `data/`, then run `uv run fde-ingest`. Git ignores everything
in `data/` except `data/samples/`. Delete the samples when you no longer need them, then run
`uv run fde-ingest --reset`.

Deleted files stay in the index until you run `--reset`. Scanned PDFs without a text layer are
not OCRed.

## Optional tracing

Tracing is off until you add API keys. It works with a Langfuse server you run or with Langfuse Cloud.
Self-hosted servers must be version 4.59.0 or later.

| Option | Notes |
|---|---|
| Self-host on a second machine | Stays private. Recommended if this machine is short on memory. |
| Self-host on this machine | Plan for 16 GB of RAM on top of what your model needs. |
| [Langfuse Cloud](https://cloud.langfuse.com) | No server to run, but trace data leaves your machine. |

**To self-host**, follow the official
[Docker Compose guide](https://langfuse.com/self-hosting/deployment/docker-compose). It asks for at
least 4 cores, 16 GiB of RAM and 100 GiB of disk. Set every secret it lists. It publishes some ports
on all interfaces, so restrict them with your network firewall.

**Then connect this project:**

1. Create a project in the Langfuse UI and copy its two API keys.
2. In `.env`, set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`.
3. Run `uv sync --extra tracing`, then ask a question.

Traces contain your questions, retrieved text and answers.

## Configuration

All settings live in `.env`. See [.env.example](.env.example).

| Variable | Default | Effect |
|---|---|---|
| `RAG_MIN_SCORE` | `0.55` | Minimum cosine similarity. Tune it for your documents. |
| `RAG_TOP_K` | `3` | Chunks retrieved per question |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking, in characters |
| `QDRANT_API_KEY` | none (required) | Key Qdrant asks for on data requests |
| `MAX_FILE_MB` | `25` | Files larger than this are skipped during ingest |

## Development

```bash
make test
make lint
```

Tests use stub models and an in-memory Qdrant, so they need neither Ollama nor Docker.

## Project layout

```text
.github/            CI, issue and PR templates
data/samples/       Example documents
docs/               Architecture and troubleshooting
src/fde_rag_lab/    agent, ingest, services, config, tracing, errors, prefixes
tests/              Unit tests
docker-compose.yml  Qdrant
```

## Roadmap

- [x] Local ingestion into Qdrant
- [x] LangGraph agent with citations
- [x] Similarity filter, LLM relevance grader and refusal
- [x] Optional tracing
- [ ] FastAPI endpoint
- [ ] Human approval step for borderline similarity scores

## Limitations

- An LLM grader and a citation prompt reduce wrong answers but do not prevent them. Check the
  cited source before acting.
- You need internet access once, to download packages, images and models.

See [Architecture](docs/ARCHITECTURE.md), [Troubleshooting](docs/TROUBLESHOOTING.md),
[Contributing](CONTRIBUTING.md) and [Security](SECURITY.md).

## License

[MIT](LICENSE)
