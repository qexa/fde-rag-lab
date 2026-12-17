# Security

## Reporting a vulnerability

Use GitHub's **Security > Report a vulnerability** on this repository. Do not open a public issue.

## Built-in protections

- Qdrant requires an API key and listens on localhost only. The tools refuse to start without
  `QDRANT_API_KEY` and warn if the key would travel over plain HTTP to another machine.
- Retrieved text is wrapped in `<document>` tags and marked as untrusted data. A document cannot
  close its own tag to pose as instructions.
- Questions are capped at 2,000 characters.
- Ingest skips hidden folders (such as `.git`), symbolic links and files over `MAX_FILE_MB`, so it
  never reads files outside the folder you point it at.
- Secrets live only in `.env`, which Git ignores along with your own documents. Only the two sample
  files are committed.
- CI pins GitHub Actions to exact commits, runs with read-only permissions and audits dependencies
  for known vulnerabilities. Dependabot proposes updates monthly.

## Your part

- This is a lab project, not a hardened production service.
- Generate your own key (`openssl rand -hex 32`). Never reuse the CI placeholder or commit `.env`.
- Keep Ollama on localhost. It has no login, so do not set `OLLAMA_HOST=0.0.0.0`.
- For access from another device, use a private encrypted network or TLS. Never expose port 6333 to
  the internet.
- Traces contain questions, document text and answers. Use Langfuse over HTTPS and secure it.
- The tag wrapping lowers prompt injection risk but cannot remove it. Index only content you trust,
  and keep a person in the loop before acting on an answer.
