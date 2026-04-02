# Dash Agent Architecture

## System overview

The Dash agent is a multi-step reasoning engine that powers Dropbox Dash's
AI assistant. It receives natural language queries from users, retrieves
relevant context from the Dropbox content graph and connected enterprise
tools, and produces grounded answers through an iterative chain-of-thought
pipeline.

## Component architecture

### API layer (`api/routes.py`)

FastAPI application that exposes HTTP endpoints for agent queries, session
management, and health checks. Requests are authenticated via OIDC bearer
tokens validated by the auth middleware.

### Reasoning pipeline (`reasoning/pipeline.py`)

Iterative chain-of-thought engine that decomposes complex queries into
sub-tasks. Each step can invoke tools, retrieve additional context, or
refine previous conclusions. A confidence scorer evaluates each step and
terminates early when the answer quality threshold is met.

Key parameters:
- Max reasoning steps: 8 (configurable)
- Confidence threshold: 0.72
- Per-step timeout: 10s

### Tool orchestrator (`tools/orchestrator.py`)

Manages tool dispatch, timeout enforcement, and result parsing. Tools
register with a schema describing inputs, outputs, and latency budget.
The orchestrator handles partial JSON responses (AGENT-3) and enforces
per-tool timeouts to prevent slow tools from blocking the pipeline.

### Context retrieval (`retrieval/context.py`)

Embedding-based retrieval from FAISS or Pinecone vector stores. The
retriever ranks chunks by semantic similarity and fits them within a
token budget before passing to the reasoning pipeline.

### Caching strategy

Context retrieval uses a Redis cache-aside pattern to meet the 200ms p99
latency SLA (AGENT-1). The approach:

1. Query embedding is quantized to float16 and hashed (SHA-256, truncated
   to 24 chars) to produce a cache key
2. On cache hit, cached chunks are returned directly (~5ms)
3. On cache miss, vector store search runs and results are cached with a
   5-minute TTL
4. The quantization step means near-duplicate queries share cache entries,
   boosting hit rates for common query patterns

Performance under load testing:
- Cache hit rate: ~62% for top-1000 query patterns
- p99 latency with cache: 145ms (down from 320ms without cache)
- Cache memory footprint: ~2GB for 100K cached queries

### Document chunking (`retrieval/chunking.py`)

Converts documents into overlapping chunks for embedding. PDF tables are
extracted as standalone markdown chunks to preserve structure (AGENT-8).

### Enterprise connectors (`retrieval/connectors/`)

Pluggable connectors for enterprise data sources. Currently implemented:
- Dropbox files (via v2 API)

Planned:
- Google Workspace (Drive, Docs, Sheets)
- Confluence
- Jira

### Authentication (`auth/oidc.py`)

OIDC-based authentication supporting Okta, Azure AD, and OneLogin. Tokens
are validated against the IdP's JWKS endpoint (cached for 1 hour). Claims
are mapped to internal DashUser identities.

### Observability (`observability/tracing.py`)

OpenTelemetry instrumentation providing end-to-end trace visibility across
the query → retrieval → reasoning → response path. Traces are exported to
Honeycomb via OTLP/gRPC.

## Data flow

```
User query
  → API route (auth + validation)
    → Context retrieval (cache check → embed → vector search → rank)
      → Reasoning pipeline
        → [Tool orchestrator → external service] (per step, if needed)
      → Confidence scoring
    → Response assembly
  → JSON response with answer + sources
```

## Infrastructure

- **Runtime**: Python 3.12 on Kubernetes (GKE)
- **Vector store**: FAISS (dev/staging), Pinecone (production)
- **Cache**: Redis 7 cluster
- **Observability**: OpenTelemetry → Honeycomb
- **CI/CD**: GitHub Actions + Bazel
- **Auth**: OIDC via Okta/Azure AD/OneLogin
