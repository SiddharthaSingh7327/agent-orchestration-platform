# Agent Orchestration Platform

A full-stack platform for building, executing, evaluating, and monitoring AI agents.

> **Project status:** Early development. A working orchestration core and REST
> API are implemented using **mock agents** (no real LLMs, databases, or
> external services yet). Features below are labelled **Implemented (mock)** or
> **Planned** and will be updated as real integrations land.

---

## 1. Project Overview

The Agent Orchestration Platform is an end-to-end system for the full lifecycle
of AI agents. It aims to provide a single, cohesive environment where developers
can author agents, run them reliably at scale, evaluate their quality, and
observe their behaviour in production.

Rather than treating agent development as a collection of disconnected scripts
and notebooks, the platform brings orchestration, evaluation, and observability
together behind a unified API and web interface. The goal is to make agentic
systems as operable and measurable as any other production service.

## 2. Problem Statement

Building individual AI agents is increasingly easy; operating them responsibly is
not. Teams repeatedly run into the same challenges:

- **Fragmented tooling.** Agent logic, orchestration, evaluation, and monitoring
  are stitched together from ad-hoc scripts with no shared contracts.
- **Unreliable execution.** Model outages, rate limits, and latency spikes cause
  failures that are difficult to recover from gracefully.
- **Limited visibility.** Once an agent is deployed, it is hard to know why it
  behaved a certain way, how much it cost, or whether quality is regressing.
- **Weak evaluation.** Changes are shipped without systematic, repeatable ways to
  measure whether an agent actually improved.
- **Scaling friction.** Moving from a single-request prototype to concurrent,
  production-grade workloads often requires a near-complete rewrite.

The platform addresses these gaps with a consistent architecture for
orchestration, resilience, evaluation, and observability.

## 3. Project Objectives

- Provide a unified API and UI for defining, running, and inspecting agents.
- Support multiple agent patterns (RAG, Text-to-SQL, web search) behind a common
  execution model.
- Make execution resilient through intelligent routing and model fallback.
- Enable concurrent, asynchronous execution suitable for production workloads.
- Offer first-class evaluation so agent quality can be measured over time.
- Deliver deep observability into performance, cost, and behaviour.
- Ship as a reproducible, containerised system with automated testing and CI/CD.

## 4. Features

Status reflects the current stage. **Implemented (mock)** means the component
works end to end but returns deterministic placeholder output rather than
calling real models or services.

| Feature | Description | Status |
| --- | --- | --- |
| Orchestration engine | Routing, registry lookup, timed execution, structured responses | Implemented |
| REST API | `GET /api/v1/agents`, `POST /api/v1/execute` on FastAPI | Implemented |
| Intelligent routing | Keyword, LLM, and hybrid (LLM + keyword fallback) strategies | Implemented |
| Document ingestion | PDF and text upload, extraction, chunking, and in-memory storage | Implemented |
| Semantic retrieval | Local Sentence Transformers embeddings and in-memory cosine search | Implemented |
| RAG agents | Retrieval-augmented generation over a vector store | Implemented (mock) |
| Text-to-SQL agents | Natural-language querying of relational data | Implemented (mock) |
| Web search agents | Agents that retrieve and reason over live web results | Implemented (mock) |
| LLM abstraction layer | Provider-independent request/response contract and registry | Implemented |
| LLM providers | OpenAI, Gemini, and Groq via official async SDKs, plus an offline mock | Implemented |
| Cross-provider fallback | Ordered provider chain with retries/backoff (opt-in) | Implemented |
| Concurrent execution | Asynchronous, parallel agent execution at scale | Planned |
| Routing evaluation | Reproducible benchmark of routing strategies on a synthetic dataset | Implemented |
| Evaluation framework | Systematic, repeatable quality evaluation of agents | Planned |
| Performance monitoring | Latency, cost, and behaviour telemetry via tracing | Planned |

### REST API

The backend currently exposes:

- `GET /health` — liveness check.
- `GET /api/v1/agents` — list registered agent names.
- `POST /api/v1/execute` — run a query via automatic routing or explicit agent
  selection.
- `POST /api/v1/documents`, `GET /api/v1/documents`,
  `GET /api/v1/documents/{id}/chunks`, `DELETE /api/v1/documents/{id}` — manage
  ingested documents (see below).
- `POST /api/v1/retrieval/search` — find the chunks most similar to a query.

```bash
# Automatic routing (keyword "table" -> sql agent)
curl -X POST http://127.0.0.1:8000/api/v1/execute \
  -H "Content-Type: application/json" \
  -d '{"query": "show rows in the users table"}'

# Explicit agent selection
curl -X POST http://127.0.0.1:8000/api/v1/execute \
  -H "Content-Type: application/json" \
  -d '{"query": "summarise the policy", "agent": "rag"}'
```

Invalid requests (e.g. an empty query) return HTTP 422; an explicitly requested
but unknown agent returns HTTP 404.

### Running the backend

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

cd backend
uvicorn app.main:app --reload      # serve the API (docs at /docs)
pytest -q                          # run the test suite
```

The provider SDKs (`openai`, `google-genai`, `groq`) are imported lazily, so the
application and the full test suite run without them installed. Install them
only when calling real providers.

### LLM providers

A provider-independent LLM layer (`app/llm/`) exposes a common `LLMRequest` /
`LLMResponse` contract and a provider registry. Providers:

- **mock** — deterministic, offline, always available (no credentials needed).
- **openai**, **gemini**, **groq** — real providers via their official async
  SDKs, registered **only** when the matching API key is configured.

Configure providers in your local `.env` (never commit real keys):

```bash
OPENAI_API_KEY=sk-...        # registers the "openai" provider
GEMINI_API_KEY=...           # registers the "gemini" provider
GROQ_API_KEY=...             # registers the "groq" provider
# OPENAI_MODEL / GEMINI_MODEL / GROQ_MODEL   # optional default-model overrides
# LLM_TIMEOUT_SECONDS=30                      # optional request timeout
```

API keys are held as `SecretStr`, are never logged or returned in responses, and
upstream SDK errors are normalized into safe, standardized exceptions
(`ProviderTimeoutError`, `ProviderAPIError`, `ProviderConfigurationError`). Token
counts and cost are reported as `null` when a provider does not supply them.

The `.env` file is resolved by absolute path (repo root, then `backend/`), so it
loads whether you run from the project root or from `backend/`.

Default model names are kept current with provider documentation (verified
Dec 2026): `gemini-3.5-flash-lite` (Gemini) and `openai/gpt-oss-20b` (Groq). The
previous defaults `gemini-1.5-flash` and `llama-3.1-8b-instant` have been retired
upstream. Pin a specific model with `GEMINI_MODEL` / `GROQ_MODEL` if needed.

### Live provider smoke test

Before running a live routing benchmark, verify each real provider in isolation
with the smoke-test CLI. It sends **exactly one small request** to a single
provider, with cross-provider fallback disabled, and reports the result:

```bash
cd backend

# Dry run: confirm both credentials load (no API call, keys never shown):
python -m app.diagnostics --provider gemini
python -m app.diagnostics --provider groq

# One real request each (requires the explicit --live flag + a configured key):
python -m app.diagnostics --provider gemini --live
python -m app.diagnostics --provider groq --live
```

Without `--live` the command only checks credential loading and the configured
model. With `--live` it issues one classification request and reports the
classification validity, model name, latency, token consumption, and — on
failure — a sanitized error (never raw upstream text or keys). Optional flags:
`--model` (override the model) and `--query` (override the probe query).

Add `--diagnose` for a verbose view of a single classification call — the raw
response text, the completion `finish_reason`, and token usage including
reasoning tokens:

```bash
python -m app.diagnostics --provider groq --live --diagnose
```

This is useful for **reasoning models**. Groq's `openai/gpt-oss-20b` spends
completion tokens on hidden reasoning before emitting an answer, so a too-small
token budget returns empty content with `finish_reason=length`. The router
therefore uses a generous classification-token budget and requests low reasoning
effort for GPT-OSS models (strict three-label validation is unchanged).

### Routing strategies

The orchestrator chooses an agent using one of three configurable strategies
(set `ROUTING_STRATEGY` in `.env`):

- **keyword** (default) — fast, deterministic substring matching. Backward
  compatible; requires no LLM.
- **llm** — an LLM classifies the query into `rag`, `sql`, or `search` using the
  configured `ROUTING_PROVIDER` / `ROUTING_MODEL`. On failure, the request
  returns a sanitized HTTP 502.
- **hybrid** — tries the LLM first and falls back to keyword routing on any
  provider error, timeout, or invalid classification.

Routing safeguards:

- The user query is treated as untrusted data; classification instructions live
  in the system prompt and the query is wrapped in delimiters.
- LLM output is validated strictly against the allowed agent names — an
  arbitrary name is never executed.
- Explicit agent selection (`"agent"` in the request body) always bypasses
  automatic routing (no LLM call).
- The public `POST /api/v1/execute` response contract is unchanged.

### Cross-provider fallback (optional)

Cross-provider fallback is **disabled by default**. When enabled, LLM/hybrid
routing runs through an ordered provider chain (e.g. Gemini → Groq → OpenAI)
instead of a single provider:

```bash
LLM_FALLBACK_ENABLED=true
LLM_FALLBACK_CHAIN=gemini,groq,openai
LLM_FALLBACK_MAX_ATTEMPTS_PER_PROVIDER=1     # bounded retries per provider
LLM_FALLBACK_BACKOFF_BASE_SECONDS=0.2        # exponential backoff
LLM_FALLBACK_OVERALL_TIMEOUT_SECONDS=30      # total wall-clock budget
```

Behavior:

- Advances to the next provider on **recoverable** errors (timeouts, rate
  limits, temporary 5xx/connection failures), with bounded retries and
  exponential backoff per provider.
- Stops immediately on **non-recoverable** errors (invalid request, auth/config)
  — no blind retry or fallback.
- Each provider uses its **own** configured model; model overrides are never
  passed between providers.
- Returns the successful provider's actual response and identifies which
  provider produced it; raises a sanitized `FallbackExhaustedError` if all
  eligible providers fail. The public `AgentResponse` contract is unchanged.
- Unregistered providers in the chain (e.g. missing key) are skipped.

### Routing evaluation & benchmarking

The `app/evaluation/` package benchmarks the routing strategies (keyword, LLM,
hybrid) against a **synthetic** labelled dataset of 300 queries (100 each for
`rag`, `sql`, and `search`). It **reuses** the existing routers and provider
abstractions — no routing logic is duplicated.

The dataset mixes straightforward queries, paraphrases, misleading keywords, and
challenging-but-labelable queries. Each record carries an id, text, expected
agent, difficulty, and category. Splits are **stratified per agent** and
reproducible (`seed=42`); all paraphrases of one underlying query (a *group*)
stay within a single split, so the dev and held-out test sets never share a
query. The dataset artifact lives at
`app/evaluation/data/routing_dataset.csv`.

Run the benchmark (offline by default — no API calls, no billable cost):

```bash
cd backend

# Keyword baseline on the dev split, with plots:
python -m app.evaluation --strategy keyword --split dev --plots

# Held-out test split:
python -m app.evaluation --strategy keyword --split test

# Inspect the stratified sample (no API calls):
python -m app.evaluation --strategy llm --provider gemini --split dev --sample-size 30 --dry-run

# A smaller sample (stratified: 30 -> 10 RAG / 10 SQL / 10 search):
python -m app.evaluation --strategy keyword --split dev --sample-size 30 --run-name keyword_dev_30_stratified

# LIVE: benchmark LLM routing with a real provider (incurs cost; smoke-test
# the provider first). Each run uses a single provider; fallback stays off.
# --request-delay paces calls to stay within provider rate limits (no retries).
python -m app.evaluation --strategy llm --provider gemini --split dev --sample-size 30 --live --request-delay 4 --run-name gemini_llm_dev_stratified --plots
python -m app.evaluation --strategy llm --provider groq   --split dev --sample-size 30 --live --request-delay 2 --run-name groq_llm_dev_stratified --plots
```

CLI flags: `--strategy {keyword,llm,hybrid}`, `--provider`, `--model`,
`--split {dev,test,all}`, `--sample-size` (0 = full split), `--seed`,
`--output-dir`, `--plots`, `--run-name`, `--live`, `--dry-run`, and
`--request-delay` (seconds between live requests; never retries).

`--sample-size` now draws a **reproducible stratified sample** (seeded). A size
of 30 therefore contains 10 queries per agent. The same split, sample size, and
seed produce identical query IDs for every routing strategy. `--dry-run` prints
that distribution and exits without calling a provider.

Each run writes per-query results to `results.csv` and aggregate metrics to
`metrics.json` (accuracy, per-class precision/recall/F1, macro-F1, confusion
matrix, mean/median/P95 latency for all attempts and for successful requests,
token/cost totals when available, whether token totals are complete, error rate,
sanitized error categories, and keyword-fallback rate). Experiment metadata
records the resolved model name and inference settings (temperature, max tokens,
request delay). With `--plots`, confusion-matrix, accuracy, and latency plots
are written as PNGs (requires `matplotlib`; skipped gracefully if absent).

**Keyword baseline (actual results).** Running the keyword router against the
synthetic dataset yields **accuracy ≈ 0.58, macro-F1 ≈ 0.59** on both the dev
and held-out test splits — by design, because the dataset's misleading-keyword
and challenging categories defeat naive substring matching. These are real
keyword-router numbers.

**Limitations.**

- The dataset is **synthetic** and hand-constructed; it is not drawn from
  production traffic and should not be read as a measure of real-world routing
  quality.
- LLM/hybrid strategies run **offline against a deterministic mock provider** by
  default. Those offline numbers are **not** real model performance — to measure
  a real provider you must pass `--live` (which reads API keys from `.env` and
  **does** incur cost).
- Routers are **not** tuned against the held-out test split; it exists solely for
  an unbiased final read.
- Cross-provider fallback rate is not observable at the routing layer and is
  reported as `null`.

### Document ingestion & chunking

The `app/documents/` package is the first step toward real RAG. It extracts
text from `.pdf` files (with PyMuPDF) and UTF-8 `.txt` files, splits it into
overlapping chunks, and keeps the result in memory. Run
`pip install -r backend/requirements.txt` again to pick up the new dependencies.

```bash
# Upload a document, optionally overriding the chunking defaults:
curl -F "file=@handbook.pdf" -F chunk_size=800 -F chunk_overlap=100 \
  http://127.0.0.1:8000/api/v1/documents

curl http://127.0.0.1:8000/api/v1/documents                    # list
curl http://127.0.0.1:8000/api/v1/documents/<id>/chunks        # inspect chunks
curl -X DELETE http://127.0.0.1:8000/api/v1/documents/<id>     # delete
```

Each chunk carries a unique ID plus citation metadata: `document_id`,
`source_filename`, `file_type`, `page_number` (1-based for PDFs, `null` for
text), `chunk_index`, and character offsets. Chunks never cross PDF pages.

Defaults can be changed in `.env`:

```bash
DOCUMENT_MAX_UPLOAD_BYTES=10485760   # 10 MiB
DOCUMENT_CHUNK_SIZE=1000             # characters
DOCUMENT_CHUNK_OVERLAP=200           # characters, smaller than chunk size
DOCUMENT_MAX_PAGES=500
DOCUMENT_MAX_TEXT_CHARS=10000000
DOCUMENT_MAX_CHUNKS=20000
```

Unsupported file types return HTTP 415, uploads over a limit return 413, and
empty, corrupted, or password-protected files and invalid chunk settings return
422. Uploaded content is treated as untrusted data: it is parsed in memory,
never executed or logged, and filenames are reduced to a plain basename.

**Limitations.**

- Storage is in memory, so documents disappear when the server restarts and are
  not shared across worker processes.
- Isolation is per document. There is no authentication, so every client sees
  the same document list.
- Scanned PDFs are rejected because OCR is not supported. Chunks are fixed-size
  character windows and may split words.
- PyMuPDF is licensed under AGPL-3.0 (or a commercial license), which matters
  if you distribute or host the platform.

### Embeddings & semantic retrieval

Uploading a document also embeds its chunks with a local Sentence Transformers
model (`all-MiniLM-L6-v2` by default) and stores the vectors in memory. The
model loads on first use and is never downloaded implicitly, so **download it
once before uploading**. Until then, uploads and searches return HTTP 503.

```bash
pip install -r backend/requirements.txt   # includes PyTorch, a large install
cd backend
python -m app.embeddings --download       # one-time download, then a self-check
python -m app.embeddings                  # re-run the check offline
```

The check prints the model's dimension and token limit and confirms that a
related sentence scores higher than an unrelated one. To try retrieval, start
the server, upload a document, and search:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/retrieval/search \
  -H "Content-Type: application/json" \
  -d '{"query": "How much holiday do I get?", "top_k": 3, "min_score": 0.2}'
```

Only `query` is required. `top_k` (1–50) and `min_score` (−1 to 1) override the
configured defaults, and `"document_ids": ["<id>"]` restricts the search. Each
result includes `rank`, `chunk_id`, `score` (cosine similarity), `text`, and the
chunk's citation `metadata`.

```bash
EMBEDDING_PROVIDER=sentence-transformers   # or mock (offline, word overlap only)
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_BATCH_SIZE=32
# EMBEDDING_DEVICE=cpu
EMBEDDING_ALLOW_DOWNLOAD=false
RETRIEVAL_TOP_K=5
# RETRIEVAL_MIN_SCORE=0.2                  # unset means no threshold
DOCUMENT_MAX_STORED_DOCUMENTS=100
DOCUMENT_MAX_STORED_CHARS=50000000
VECTOR_STORE_MAX_VECTORS=50000
```

**Oversized chunks.** `all-MiniLM-L6-v2` reads at most 256 tokens, including
its two special tokens, and silently drops the rest. Ordinary English prose of
1,000 characters is roughly 200 tokens, but code, numbers, and CJK text often
exceed the limit. Every chunk is measured with the model's tokenizer. A chunk
that is too long is split into segments that fit, preferably at whitespace, and
each segment gets its own vector. The chunk itself and its metadata stay
unchanged, and search returns it once, scored by its best-matching segment. A
query over the limit is rejected with HTTP 422.

**Consistency.** A document and all of its vectors are stored together only
after embedding fully succeeds. Deleting a document removes its vectors too.
Exceeding a storage limit returns HTTP 507; delete documents to free space.

**Limitations.** Search scans every stored vector, which suits small in-memory
collections. Useful thresholds vary by model, so none is applied by default.
The `rag` agent still returns mock output and does not use retrieval yet.

## 5. Technology Stack

| Layer | Technology |
| --- | --- |
| Backend API | Python, FastAPI |
| Frontend | React, TypeScript |
| Agent orchestration | LangGraph |
| Data & vectors | PostgreSQL, pgvector |
| Task queue & caching | Redis, Celery |
| Testing | Pytest |
| Containerisation | Docker |
| CI/CD | GitHub Actions |
| Cloud & deployment | AWS |
| Observability | OpenTelemetry |

## 6. Proposed System Architecture

The platform is organised into layered services that communicate through
well-defined interfaces. The architecture below is proposed and subject to change
as implementation proceeds.

```text
                         ┌──────────────────────────────┐
                         │   React + TypeScript UI       │
                         │  (authoring, runs, dashboards)│
                         └───────────────┬───────────────┘
                                         │ REST
                         ┌───────────────▼───────────────┐
                         │        FastAPI Backend         │
                         │  routing · auth · orchestration│
                         └───────────────┬───────────────┘
                                         │
                 ┌───────────────────────┼───────────────────────┐
                 │                       │                        │
      ┌──────────▼──────────┐ ┌──────────▼──────────┐ ┌───────────▼──────────┐
      │  LangGraph Agent     │ │  Celery Workers     │ │  Evaluation Service  │
      │  Execution Engine    │ │  (async / parallel) │ │  (quality metrics)   │
      │  RAG · SQL · Search  │ │                     │ │                      │
      │  routing · fallback  │ │                     │ │                      │
      └──────────┬───────────┘ └──────────┬──────────┘ └───────────┬──────────┘
                 │                        │                        │
       ┌─────────▼─────────┐   ┌──────────▼─────────┐   ┌──────────▼─────────┐
       │ PostgreSQL +      │   │       Redis        │   │   OpenTelemetry    │
       │ pgvector          │   │  (broker / cache)  │   │ traces · metrics   │
       └───────────────────┘   └────────────────────┘   └────────────────────┘

        Packaged with Docker · Tested with Pytest · CI/CD via GitHub Actions · Deployed on AWS
```

**Key flows**

- The **FastAPI backend** exposes the public API and coordinates orchestration.
- The **LangGraph execution engine** runs agent graphs, applying intelligent
  routing and model fallback.
- **Celery workers** backed by **Redis** provide concurrent, asynchronous
  execution.
- **PostgreSQL with pgvector** stores application data and embeddings for RAG.
- The **evaluation service** measures agent quality, and **OpenTelemetry**
  provides end-to-end performance monitoring.

## 7. Development Roadmap

The roadmap is indicative and will evolve. All phases are currently planned.

- **Phase 0 — Foundations.** Repository scaffolding, Docker-based local
  environment, CI with GitHub Actions, and baseline FastAPI service.
- **Phase 1 — Core orchestration.** LangGraph execution engine and a first RAG
  agent backed by PostgreSQL and pgvector.
- **Phase 2 — Additional agents.** Text-to-SQL and web search agents behind the
  common execution model.
- **Phase 3 — Resilience & scale.** Intelligent routing, model fallback, and
  concurrent execution via Redis and Celery.
- **Phase 4 — Evaluation.** Repeatable evaluation framework and quality metrics.
- **Phase 5 — Observability.** OpenTelemetry tracing, performance monitoring, and
  cost tracking.
- **Phase 6 — Frontend & deployment.** React + TypeScript UI and AWS deployment.

---

## License

Released under the [MIT License](LICENSE).
