# Orchestration Engine Architecture

This document describes the Agent Orchestration Platform's execution engine and
its REST API. At this stage the engine is a pure, in-memory Python core exposed
over FastAPI. Agents return deterministic **mock** output — there are no real
LLM APIs, databases, Redis, or frontend yet. This keeps the design easy to test,
reason about, and extend.

## Component Overview

```mermaid
flowchart TD
    Client["HTTP client"] -->|JSON| API

    subgraph API["FastAPI layer (api/routes.py, main.py)"]
        ListEP["GET /api/v1/agents"]
        ExecEP["POST /api/v1/execute"]
    end

    Container["Container<br/>(core/container.py)<br/>builds + wires singletons"]
    Container -.provides.-> API

    subgraph Engine["Orchestration Engine"]
        Orchestrator["Orchestrator<br/>(services/orchestrator.py)"]
        Router["KeywordRouter<br/>(services/router.py)"]
        Registry["AgentRegistry<br/>(agents/registry.py)"]
        Agents["RAGAgent · SQLAgent · SearchAgent<br/>(agents/*_agent.py, extend BaseAgent)"]
    end

    ListEP -->|list_agents| Registry
    ExecEP -->|AgentRequest| Orchestrator
    Orchestrator -->|1. route query| Router
    Router -->|agent name| Orchestrator
    Orchestrator -->|2. get agent name| Registry
    Registry -->|agent instance| Orchestrator
    Orchestrator -->|3. await execute + time it| Agents
    Agents -->|mock output| Orchestrator
    Orchestrator -->|AgentResponse| ExecEP

    Schemas["Pydantic schemas<br/>(models/schemas.py)"] -.validates.-> API
```

## REST API

| Method & path | Purpose | Notes |
| --- | --- | --- |
| `GET /health` | Liveness check | Returns `{"status": "ok"}`. |
| `GET /api/v1/agents` | List registered agents | Returns `{"agents": ["rag", "search", "sql"]}`. |
| `POST /api/v1/execute` | Run a request | Body is an `AgentRequest`; returns an `AgentResponse`. |
| `POST /api/v1/documents` | Upload a document | Multipart `file`, optional `chunk_size` and `chunk_overlap`; returns 201 with a `Document`. |
| `GET /api/v1/documents` | List documents | Returns `{"documents": [...]}`. |
| `GET /api/v1/documents/{id}/chunks` | List one document's chunks | Returns `{"document_id": ..., "chunks": [...]}`. |
| `DELETE /api/v1/documents/{id}` | Delete a document, its chunks, and vectors | Returns 204. |
| `POST /api/v1/retrieval/search` | Semantic search over chunks | Body is a `RetrievalRequest`; returns ranked chunks with scores and metadata. |

The API layer is thin: it injects the shared `Orchestrator`/`AgentRegistry`
singletons (built once in `core/container.py`) and adapts engine errors to HTTP.

- **Invalid body** (e.g. empty query) → Pydantic raises → HTTP **422**.
- **Unknown explicit agent** → `AgentNotFoundError` → HTTP **404** with a safe,
  generic message (the internal "available agents" listing is never exposed).
- **Agent runtime failure** → captured by the orchestrator as an `AgentResponse`
  with `status = "error"`; internal exceptions are not raised to the client.

## Request Lifecycle

1. A client sends an `AgentRequest` (a non-empty `query`, with an optional
   explicit `agent` override).
2. The **Orchestrator** selects an agent: it uses the explicit `agent` if
   provided, otherwise it asks the **Router**.
3. The **Router** applies keyword rules and returns an agent name.
4. The **Orchestrator** resolves that name to an instance via the **Registry**.
5. The **Orchestrator** `await`s the agent's `execute` method, measuring
   wall-clock latency and capturing any runtime failure.
6. The **Orchestrator** returns a structured `AgentResponse`.

## Component Responsibilities

| Component | File | Responsibility |
| --- | --- | --- |
| `AgentRequest` / `AgentResponse` / `AgentListResponse` | `models/schemas.py` | Validated data contract. Enforces a non-empty query; defines the response shape (`request_id`, `agent`, `status`, `output`, `latency_ms`). |
| `BaseAgent` | `agents/base.py` | Abstract interface: a `name` plus an async `execute` method. All agents conform to it. |
| `RAGAgent` / `SQLAgent` / `SearchAgent` | `agents/*_agent.py` | Concrete agents returning deterministic, clearly-labelled `[MOCK]` output. |
| `AgentRegistry` | `agents/registry.py` | Registers, retrieves, and lists agents. Raises `DuplicateAgentError` and `AgentNotFoundError`. |
| `BaseRouter` | `services/routing/base.py` | Common async interface: `decide(query) -> RoutingDecision`. |
| `KeywordRouter` | `services/router.py` | Keyword matching with a default `rag` route. Implements `BaseRouter` and keeps the legacy sync `route()`. |
| `LLMRouter` | `services/routing/llm.py` | Classifies a query into `rag`/`sql`/`search` via a `BaseLLMProvider`, with strict output validation. |
| `HybridRouter` | `services/routing/hybrid.py` | Tries the LLM router, falls back to keyword routing on failure. |
| `RoutingDecision` | `services/routing/schemas.py` | Standardized decision: agent, strategy, provider/model, latency, tokens, fallback flag. |
| `Orchestrator` | `services/orchestrator.py` | Coordinates routing, lookup, timed execution, and response assembly. |
| Container | `core/container.py` | Builds and wires the registry, the configured router, and the orchestrator as reusable singletons. |
| API routes | `api/routes.py` | Exposes the engine over HTTP and maps engine errors to status codes. |

## Routing

Routing selects an agent for a query. All routers share one async interface
(`BaseRouter.decide`) and return a `RoutingDecision`. The strategy is chosen by
`ROUTING_STRATEGY` (default `keyword`, preserving backward compatibility).

```mermaid
flowchart TD
    Q["query (no explicit agent)"] --> Strat{ROUTING_STRATEGY}
    Strat -->|keyword| KW["KeywordRouter<br/>substring match"]
    Strat -->|llm| LLM["LLMRouter<br/>classify via provider"]
    Strat -->|hybrid| HY["HybridRouter"]
    HY --> LLM
    HY -. on RoutingError .-> KW
    LLM -->|valid label| Dec["RoutingDecision"]
    LLM -. provider error / timeout / invalid .-> Err["RoutingError"]
    KW --> Dec
```

**Strategies**

1. **keyword** — ordered substring rules: SQL keywords → `sql`; else search
   keywords → `search`; else default `rag`. Deterministic, no LLM.
2. **llm** — `LLMRouter` prompts a provider to return exactly one of
   `rag`/`sql`/`search`. On failure it raises `RoutingError`, which the API maps
   to a sanitized **HTTP 502**.
3. **hybrid** — `LLMRouter` first; on any `RoutingError` it falls back to keyword
   routing and sets `used_keyword_fallback = True`.

**Safeguards**

- **Untrusted input:** classification rules are in the system prompt; the query
  is wrapped in `<user_request>` delimiters in the user prompt, and the model is
  told not to follow instructions inside it.
- **Strict validation:** `_parse_agent` only ever returns an allowed agent name;
  ambiguous or off-list output raises `InvalidClassificationError`.
- **Explicit override:** a request with an explicit `agent` bypasses routing
  entirely (no LLM call).
- **Contract preserved:** `RoutingDecision` is internal; the public
  `AgentResponse` shape is unchanged.

## Error Handling

- **Duplicate registration** raises `DuplicateAgentError` with the offending name.
- **Unavailable agent** raises `AgentNotFoundError` listing the available agents.
- **Runtime execution failure** does not crash the engine: the orchestrator
  captures the exception and returns an `AgentResponse` with
  `status = "error"` and the error message in `output`, still including the
  measured latency.

## LLM Abstraction Layer

A provider-independent layer (`app/llm/`) lets agents call language models
without depending on any specific vendor. An offline **mock** provider plus
three real providers (**OpenAI**, **Gemini**, **Groq**) implement the same
interface. Real providers use their official async SDKs, imported lazily so the
app and tests run without the SDKs installed.

```mermaid
flowchart LR
    Caller["Agent / caller"] -->|LLMRequest| Provider
    Registry["LLMProviderRegistry<br/>(llm/registry.py)"] -->|get by name| Provider

    subgraph LLM["LLM layer (app/llm/)"]
        Provider["BaseLLMProvider<br/>(llm/base.py)"]
        Mock["MockLLMProvider"]
        OpenAI["OpenAIProvider"]
        Groq["GroqProvider"]
        Gemini["GeminiProvider"]
        Mock -. implements .-> Provider
        OpenAI -. implements .-> Provider
        Groq -. implements .-> Provider
        Gemini -. implements .-> Provider
    end

    OpenAI -->|lazy SDK| OpenAISDK["openai.AsyncOpenAI"]
    Groq -->|lazy SDK| GroqSDK["groq.AsyncGroq"]
    Gemini -->|lazy SDK| GeminiSDK["google-genai client.aio"]

    Provider -->|LLMResponse| Caller
    Settings["Settings<br/>(core/config.py)"] -.keys / models / timeout.-> LLM
```

| Component | File | Responsibility |
| --- | --- | --- |
| `LLMRequest` / `LLMResponse` | `llm/schemas.py` | Vendor-neutral contract. Request: `prompt`, optional `system_prompt`, optional `model`, `temperature` (0–2), `max_tokens` (>0). Response: `text`, `provider`, `model`, token counts, `latency_ms`, `cost_usd`. Token/cost fields are `None` when unavailable rather than fabricated. |
| `BaseLLMProvider` | `llm/base.py` | Abstract provider: a `name`, a `default_model`, and an async `generate` method. |
| `MockLLMProvider` | `llm/providers/mock.py` | Deterministic, offline provider. Echoes a labelled response; word-count token estimates; `cost_usd = 0.0`. |
| `OpenAICompatibleProvider` | `llm/providers/openai_compatible.py` | Shared base for OpenAI-style `chat.completions` providers; builds messages, times the call, extracts `usage`. |
| `OpenAIProvider` / `GroqProvider` | `llm/providers/{openai,groq}_provider.py` | Thin subclasses supplying the lazily-imported `AsyncOpenAI` / `AsyncGroq` client. |
| `GeminiProvider` | `llm/providers/gemini_provider.py` | Uses `client.aio.models.generate_content`; extracts `usage_metadata`. |
| `FallbackLLMProvider` | `llm/providers/fallback.py` | Runs an ordered provider chain with bounded retries, backoff, and a timeout budget; records per-attempt metadata. Is itself a `BaseLLMProvider`. |
| `LLMProviderRegistry` | `llm/registry.py` | Registers and retrieves providers. Raises `DuplicateProviderError` / `ProviderNotFoundError`. |
| LLM exceptions | `llm/exceptions.py` | Standardized `ProviderError` hierarchy, each flagged `recoverable`: timeout/rate-limit/service (recoverable) vs. auth/bad-request/config (not). `classify_exception` maps SDK errors by class name; `FallbackExhaustedError` is the sanitized terminal error. |
| `Settings` | `core/config.py` | Centralized `pydantic-settings` config: `SecretStr` API keys, per-provider default models, and request timeout. |
| Container | `core/container.py` | `build_llm_registry` always registers the mock and adds each real provider only when its key is configured. |

### Real Provider Behaviour

- **Async SDKs:** OpenAI/Groq via `chat.completions.create`; Gemini via
  `client.aio.models.generate_content`. Clients are injectable for testing.
- **Latency:** measured with `time.perf_counter()` around the SDK call.
- **Tokens:** extracted from the response (`usage` / `usage_metadata`) when
  present, otherwise `None`. **Cost** is `None` (never fabricated).
- **Timeouts:** configurable (`LLM_TIMEOUT_SECONDS`); surfaced as
  `ProviderTimeoutError`.
- **Errors:** all SDK failures are normalized to standardized exceptions with
  generic messages — no upstream text or credentials are included.

### Cross-Provider Fallback

`FallbackLLMProvider` wraps an ordered chain of providers behind the standard
`BaseLLMProvider` interface, so LLM/hybrid routing uses it like any single
provider. It is **opt-in** (`LLM_FALLBACK_ENABLED`, default off).

```mermaid
flowchart TD
    Req["LLMRequest (model override cleared)"] --> P1["provider 1"]
    P1 -->|success| Resp["LLMResponse<br/>(provider/model = real generator)"]
    P1 -->|recoverable: retry n× w/ backoff, then next| P2["provider 2"]
    P1 -->|non-recoverable| Stop["FallbackExhaustedError"]
    P2 -->|success| Resp
    P2 -->|recoverable| P3["provider 3 ..."]
    P3 -->|all failed / budget exceeded| Stop
```

- **Recoverable** errors (`ProviderTimeoutError`, `ProviderRateLimitError`,
  `ProviderServiceError`) → bounded retries with exponential backoff per
  provider, then advance to the next.
- **Non-recoverable** errors (`ProviderBadRequestError`, `ProviderAuthError`,
  `ProviderConfigurationError`) → stop immediately; no blind fallback.
- An **overall timeout budget** bounds total wall-clock time (including
  backoffs).
- Each provider uses its **own** configured model (the request's model override
  is cleared per attempt), so incompatible model names are never passed across
  providers.
- Every attempt is recorded as a `FallbackAttempt` (provider, model, latency,
  success, sanitized `failure_category`, token usage). The successful provider's
  actual `LLMResponse` is returned and identifies the generator. If all eligible
  providers fail, a sanitized `FallbackExhaustedError` is raised (mapped by the
  API to HTTP 502 for LLM-only routing; hybrid still falls back to keyword).

### Routing Evaluation Framework

The `app/evaluation/` package benchmarks routing strategies without duplicating
any routing logic: it builds a router via the existing
`build_router(settings, llm_registry)` factory and drives it through the shared
`BaseRouter.decide()` interface. It is a read-only consumer of the routing and
provider layers; it does not alter routing behavior.

```mermaid
flowchart LR
    DS["dataset.py<br/>300 synthetic queries<br/>group-stratified splits"] --> BR["benchmark.py<br/>run_benchmark()"]
    RT["build_router()<br/>(reused)"] --> BR
    BR --> MT["metrics.py<br/>accuracy · P/R/F1 · macro-F1<br/>confusion · latency · tokens"]
    MT --> OUT["outputs.py<br/>results.csv · metrics.json"]
    MT --> PL["plots.py<br/>confusion / accuracy / latency PNGs"]
    CLI["cli.py / __main__.py"] --> BR
```

Modules:

- **`dataset.py`** — builds the 300-query synthetic dataset (100 per agent; four
  variant *categories* per topic: straightforward, paraphrase,
  misleading_keywords, challenging). Each `QueryRecord` has `id`, `text`,
  `expected`, `difficulty`, `category`, and a `group_id` tying paraphrases of one
  underlying query together. `split_dataset(seed=42)` does **group-level,
  per-agent stratified** splitting (80/20), so a group never straddles the
  dev/test boundary. `stratified_sample()` then draws a seeded, class-balanced
  subsample (size 30 → 10 per agent). Selection depends only on split, sample
  size, and seed, so every strategy sees the same query IDs. Topics deliberately
  avoid the routers' own keywords so the misleading/challenging categories are
  genuinely hard for keyword matching.
- **`schemas.py`** — Pydantic models: `QueryResult`, `BenchmarkConfig`,
  `ClassMetrics`, `BenchmarkMetrics`, `BenchmarkReport`. Config records the
  resolved model and inference settings; each result may carry a sanitized
  `error_category`.
- **`metrics.py`** — accuracy (failed classifications **counted in the
  denominator**), per-class precision/recall/F1, macro-F1, confusion matrix
  (with a `none` column for failures), latency mean/median/P95 over all attempts
  and over successful requests, token/cost totals when available (flagged
  partial when some results omit usage), error rate, error counts by sanitized
  category, and keyword-fallback rate. Cross-provider fallback rate is not
  observable here and is reported as `null`.
- **`benchmark.py`** — `run_benchmark()` times each `router.decide()` call,
  captures `RoutingError` as a failed classification with a sanitized category,
  optionally paces requests with `--request-delay` (no retries), and assembles
  the report.
- **`outputs.py`** — per-query `results.csv` and aggregate `metrics.json`.
- **`plots.py`** — lazy-imported `matplotlib` (Agg backend); returns gracefully
  if unavailable.
- **`cli.py`** / **`__main__.py`** — `python -m app.evaluation` with flags for
  strategy, provider, model, split, sample size, seed, output dir, plots,
  `--dry-run`, and `--request-delay`.

**Offline-first & reproducibility.** The benchmark defaults to offline execution
with the deterministic mock provider; real provider calls require the explicit
`--live` flag. Everything is seeded (`seed=42`). The dataset is **synthetic** and
clearly labelled as such, and routers are never tuned against the held-out test
split.

### Live Provider Smoke Tests

`app/diagnostics/` verifies a single real provider end to end before any live
benchmark. The core `run_smoke_test()` drives one `LLMRouter` backed by a
**single** provider (cross-provider fallback is intentionally bypassed), so each
provider is validated in isolation. It issues **exactly one small request** and
returns a sanitized `SmokeResult` (classification validity, model, latency,
tokens, and a safe error message on failure).

- CLI: `python -m app.diagnostics --provider {gemini,groq}`. Real network calls
  require the explicit `--live` flag; without it the CLI only reports credential
  load status and the configured model (keys are never printed).
- `credential_status()` exposes a boolean plus the model name — never the key.
- The core function takes an injected provider, so the whole module is tested
  offline (no SDK, network, or billable call).
- `--diagnose` (`diagnose_provider()`) is an opt-in verbose mode that issues the
  identical classification request and reports the raw response text, the
  completion `finish_reason`, and token usage (including reasoning tokens). It
  parses with the same strict validator but never raises, so empty/truncated
  output is visible rather than hidden behind an "invalid classification" error.

### Reasoning Models & the Classification Token Budget

Reasoning models (Groq GPT-OSS; Gemini "thinking" models) spend completion
tokens on hidden reasoning *before* emitting visible content, and those tokens
count against the output budget. With a tiny budget the reasoning phase consumes
it entirely, so the API returns `finish_reason="length"` with **empty content** —
which strict validation correctly rejects as an invalid classification. To make
routing robust without weakening validation or switching models:

- `LLMRouter` uses a generous classification budget (`ROUTING_MAX_TOKENS`, 512),
  which is only a ceiling for non-reasoning models (they stop after one word).
- `GroqProvider` requests `reasoning_effort="low"` for GPT-OSS models (scoped by
  model id, since other models reject the parameter). Reasoning is still parsed
  strictly from `content` only; the separate `reasoning` field is never mixed in.
- `LLMResponse` carries optional `finish_reason` and `reasoning_tokens` so the
  diagnostic can attribute failures to reasoning-token starvation vs. truncation
  vs. formatting.

### Model Names & Configuration

Default model names are verified against current provider documentation and
updated when upstream retires a model: `gemini-3.5-flash-lite` (Gemini) and
`openai/gpt-oss-20b` (Groq) as of December 2026. The earlier defaults
(`gemini-1.5-flash`, `llama-3.1-8b-instant`) were retired upstream and would
return errors. `.env` is resolved by **absolute path** (repository root, then a
`backend/` override) so configuration loads regardless of the working directory.

### Secret Handling

API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `GROQ_API_KEY`) are loaded from the
environment/`.env` into `SecretStr` fields. They are masked in `repr`/`str`, are
never written to logs, and are never included in any API response or error
message. A real provider is registered only when its key is present. `.env` is
git-ignored; only `.env.example` (with empty placeholders) is committed.

## Document Ingestion & Chunking

`app/documents/` is the ingestion foundation for RAG. It is independent of the
orchestration engine, and `RAGAgent` does not read from it yet. Indexing for
retrieval is described in the next section.

```mermaid
flowchart LR
    Up["POST /api/v1/documents"] --> Guard["UploadSizeLimitMiddleware"]
    Guard --> API["api/documents.py"]
    API --> Svc["DocumentService<br/>(service.py)"]
    Svc --> Ext["extractors.py<br/>validate + extract text"]
    Svc --> Chk["chunking.py<br/>overlapping windows"]
    Svc --> Repo["InMemoryDocumentRepository<br/>(repository.py)"]
```

- **`schemas.py`** — frozen Pydantic models. `Document` holds upload metadata
  and the chunk settings used. `DocumentChunk` holds `id`, `text`, and a
  `ChunkMetadata` record (`document_id`, `source_filename`, `file_type`,
  `page_number`, `chunk_index`, `start_char`, `end_char`) for future citations.
- **`extractors.py`** — checks the extension, declared MIME type, and actual
  content. Text must be UTF-8 without NUL bytes. PDFs must start with `%PDF-`
  and are read page by page with PyMuPDF, behind a lock because MuPDF is not
  thread-safe. Blank pages are skipped without renumbering later pages.
- **`chunking.py`** — fixed-size character windows with an exact overlap.
  `chunk_overlap` must be smaller than `chunk_size`.
- **`service.py`** — assigns a UUID4 document ID and chunk IDs of the form
  `<document_id>-<index>`. Each page is chunked separately so a chunk cites one
  page. A document is stored only after every step succeeds.
- **`repository.py`** — one entry per document. Chunks are reachable only
  through their owning document ID, chunks from another document are refused on
  insert, and deletion removes just that entry.

**Untrusted input.** Uploads are parsed from bytes and never written to a path
derived from the filename. Filenames lose directory components and control
characters. Only text is read from PDFs; links, attachments, and scripts are
ignored. Control characters are stripped from extracted text, which is
otherwise stored verbatim and must be handled as data by later RAG stages.
Limits on upload bytes, pages, extracted characters, and chunk count bound
resource use. `UploadSizeLimitMiddleware` rejects oversized request bodies
before multipart parsing.

**Errors.** Unsupported type → 415; limit exceeded → 413; empty, corrupted,
truncated, or encrypted file, or invalid chunking → 422; unknown document →
404. Messages are fixed strings without file content or parser details.

**Limitations.** Storage is per process and volatile, there is no per-user
isolation, and scanned PDFs are unsupported.

## Embeddings & Semantic Retrieval

```mermaid
flowchart LR
    Svc["DocumentService.aingest()"] -->|1. prepare| Ret["RetrievalService<br/>(retrieval/service.py)"]
    Ret --> Emb["BaseEmbeddingProvider<br/>(embeddings/base.py)"]
    Emb --> ST["SentenceTransformerProvider"]
    Emb --> Mock["MockEmbeddingProvider"]
    Svc -->|2. commit| Repo["InMemoryDocumentRepository"]
    Repo -->|same lock| VS["InMemoryVectorStore<br/>(retrieval/vector_store.py)"]
    API["POST /api/v1/retrieval/search"] --> Svc2["DocumentService.search()"] --> Ret
    Ret --> VS
```

- **`embeddings/base.py`** — `BaseEmbeddingProvider` follows the
  `BaseLLMProvider` pattern with an async interface (`info`, `count_tokens`,
  `split_to_fit`, `embed`). Subclasses implement synchronous hooks. The base
  class runs them via `asyncio.to_thread`, serializes model access, batches
  inputs, validates output shape and finiteness, and sanitizes errors.
- **`SentenceTransformerProvider`** — imports the library and loads the model
  on first use, from local files only unless `EMBEDDING_ALLOW_DOWNLOAD=true`.
  Remote model code is disabled. `python -m app.embeddings --download` fetches
  and checks the model.
- **`MockEmbeddingProvider`** — deterministic hashed bag of words for tests. An
  autouse fixture blocks real model loading in the test suite.
- **`InMemoryVectorStore`** — holds L2-normalized float32 vectors per document
  alongside the original `DocumentChunk` objects. Search is an exact dot
  product, with optional document filtering and an inclusive `min_score`.

**Token limits.** The limit comes from the model's effective `max_seq_length`:
256 tokens for `all-MiniLM-L6-v2`, even though its tokenizer config lists 512.
Counts include special tokens and any default prompt. `embed()` refuses longer
input. During indexing, `split_to_fit()` cuts an oversized chunk into roughly
equal segments, preferring whitespace, and verifies each against the tokenizer.
Each segment is embedded and linked to the original chunk, and the chunk's
score is the maximum over its segments. Overlong queries are rejected (422).

**Atomicity.** `RetrievalService.prepare()` computes and validates every vector
before anything is stored. The repository then writes vectors and the document
under one lock, rechecking capacity, and removes both on delete. One provider
serves a store for the life of the process, and the store pins its dimension.

**Zero vectors.** Segments that embed to a zero vector carry no signal and are
skipped. A document with no usable vectors, or a zero-vector query, is rejected.

**Storage limits.** `DOCUMENT_MAX_STORED_DOCUMENTS`, `DOCUMENT_MAX_STORED_CHARS`
(summed over chunks, so overlap counts), and `VECTOR_STORE_MAX_VECTORS`.
Capacity is checked before embedding and again at commit.

**Errors.** Invalid or overlong input → 422; unknown document ID → 404; storage
limit → 507; model load, inference, or dimension failure → 503.

## Deliberately Out of Scope (for now)

RAG answer generation, circuit breakers, LangGraph,
databases/pgvector, Redis/Celery, Docker, and the
frontend are intentionally excluded at this stage. Real LLM providers and
cross-provider fallback now exist, but agents still return mock output and do
not yet call them. The routing evaluation framework benchmarks only the routing
decision; it does not yet evaluate end-to-end agent answer quality. The interfaces above are designed so these can be added later
without changing the core contract: wiring an agent to the LLM registry requires
no changes to the router, registry, orchestrator, or API.
