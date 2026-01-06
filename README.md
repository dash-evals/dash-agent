# dash-agent

AI agent engine powering [Dropbox Dash](https://dash.dropbox.com) — multi-step reasoning,
tool orchestration, and enterprise context grounding for knowledge work.

## Overview

`dash-agent` is the core reasoning service behind Dash's AI assistant. It receives natural
language queries from users, retrieves relevant context from the Dropbox content graph and
connected enterprise tools, and produces grounded answers through a multi-step
chain-of-thought pipeline.

### Key capabilities

- **Multi-step reasoning** — iterative chain-of-thought with confidence scoring and
  self-correction. The pipeline decomposes complex queries into sub-tasks and synthesizes
  results across multiple reasoning steps.
- **Tool orchestration** — dynamic dispatch to registered tools (search, calendar, file
  preview, code analysis) with timeout handling and partial-failure recovery.
- **Enterprise context retrieval** — embedding-based retrieval from FAISS/Pinecone vector
  stores with a Redis caching layer for sub-200ms p99 latency. Supports connectors for
  Dropbox files, Google Workspace, Confluence, and Jira.
- **Enterprise SSO** — OIDC-based authentication with support for Okta, Azure AD, and
  OneLogin. Scoped token management for multi-tenant deployments.

## Architecture

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────┐
│  Dash Web /  │────▶│   FastAPI Routes  │────▶│   Reasoning   │
│  Mobile App  │     │   (routes.py)     │     │   Pipeline    │
└─────────────┘     └──────────────────┘     └───────┬───────┘
                                                      │
                              ┌────────────────────────┼─────────────────┐
                              ▼                        ▼                 ▼
                     ┌────────────────┐    ┌──────────────────┐  ┌──────────┐
                     │  Tool          │    │  Context          │  │  OTel    │
                     │  Orchestrator  │    │  Retrieval        │  │  Tracing │
                     └────────────────┘    └────────┬─────────┘  └──────────┘
                                                    │
                                           ┌────────┼────────┐
                                           ▼        ▼        ▼
                                        FAISS    Redis    Dropbox
                                                 Cache    Connector
```

See [docs/architecture.md](docs/architecture.md) for a detailed design document.

## Quick start

```bash
# Clone and install
git clone https://github.com/dash-evals/dash-agent.git
cd dash-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest -v

# Start the development server
uvicorn dash_agent.api.routes:app --reload --port 8400
```

### Environment variables

| Variable | Description | Default |
|---|---|---|
| `DASH_AGENT_REDIS_URL` | Redis connection string for caching and memory | `redis://localhost:6379/0` |
| `DASH_AGENT_VECTOR_STORE` | Vector store backend (`faiss` or `pinecone`) | `faiss` |
| `DASH_AGENT_OIDC_ISSUER` | OIDC issuer URL for enterprise SSO | — |
| `DASH_AGENT_OTEL_ENDPOINT` | OpenTelemetry collector endpoint | `http://localhost:4317` |
| `DROPBOX_APP_KEY` | Dropbox API app key for content connector | — |
| `DROPBOX_APP_SECRET` | Dropbox API app secret | — |

## Project structure

```
src/dash_agent/
├── reasoning/       # Multi-step reasoning pipeline and chain-of-thought
│   └── pipeline.py  # Core reasoning engine with confidence scoring
├── tools/           # Tool orchestration and execution
│   └── orchestrator.py  # Dispatch, timeout handling, partial JSON recovery
├── retrieval/       # Context retrieval and document processing
│   ├── context.py   # Embedding-based ranking and Redis caching
│   ├── chunking.py  # Document chunking with PDF table preservation
│   └── connectors/  # Enterprise data source connectors
│       └── dropbox.py
├── auth/            # Authentication and authorization
│   └── oidc.py      # OIDC provider with enterprise SSO support
├── api/             # FastAPI application layer
│   └── routes.py    # HTTP endpoints for agent queries
└── observability/   # Tracing and metrics
    └── tracing.py   # OpenTelemetry instrumentation
```

## Current work (Q2 2026)

Active development is focused on:

- **Retrieval latency** — optimizing context retrieval to meet the 200ms p99 SLA under
  production load (AGENT-1). Added Redis caching; now working on batched embedding lookups.
- **Agent memory** — designing a persistence layer so agents can recall prior interactions
  within a session and across sessions (AGENT-4).
- **Enterprise SSO** — implementing OIDC token refresh so enterprise users don't get
  logged out mid-session (AGENT-2).
- **Observability** — OpenTelemetry tracing is now wired through the reasoning pipeline;
  next step is adding span attributes for tool orchestration decisions.

## Contributors

- **Dev Kapoor** — reasoning pipeline, API layer
- **Lisa Tanaka** — tool orchestrator
- **Alex Petrov** — retrieval engine, connectors
- **Tomas Mendez** — authentication, security
- **Liam O'Connell** — testing, CI/CD
