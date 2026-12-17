# Security

## Reporting a vulnerability

Use GitHub's **Security > Report a vulnerability** on this repository. Do not open a public issue.

## Know before you deploy

- This is a lab project, not a hardened production service.
- Qdrant runs without authentication. It listens on localhost by default.
- Traces contain questions, document text and answers. Secure your Langfuse server.
- Ingested documents reach the LLM, so a malicious document can attempt prompt injection. Index only
  content you trust.
