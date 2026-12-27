# Orchestration Engine Architecture

This document describes the foundation of the Agent Orchestration Platform's
execution engine. At this stage the engine is a pure, in-memory Python core with
no external dependencies (no LLM APIs, databases, Redis, or frontend). This keeps
the design easy to test, reason about, and extend.

## Component Overview

```mermaid
flowchart TD
    Client["Client / API layer"] -->|AgentRequest| Orchestrator

    subgraph Engine["Orchestration Engine"]
        Orchestrator["Orchestrator<br/>(services/orchestrator.py)"]
        Router["KeywordRouter<br/>(services/router.py)"]
        Registry["AgentRegistry<br/>(agents/registry.py)"]
        Agents["BaseAgent subclasses<br/>(agents/base.py)"]
    end

    Orchestrator -->|1. route query| Router
    Router -->|agent name| Orchestrator
    Orchestrator -->|2. get agent name| Registry
    Registry -->|agent instance| Orchestrator
    Orchestrator -->|3. await execute + time it| Agents
    Agents -->|output| Orchestrator
    Orchestrator -->|AgentResponse| Client

    Schemas["Pydantic schemas<br/>(models/schemas.py)"] -.validates.-> Orchestrator
```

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
| `AgentRequest` / `AgentResponse` | `models/schemas.py` | Validated data contract. Enforces a non-empty query; defines the response shape (`request_id`, `agent`, `status`, `output`, `latency_ms`). |
| `BaseAgent` | `agents/base.py` | Abstract interface: a `name` plus an async `execute` method. All agents conform to it. |
| `AgentRegistry` | `agents/registry.py` | Registers, retrieves, and lists agents. Raises `DuplicateAgentError` and `AgentNotFoundError`. |
| `KeywordRouter` | `services/router.py` | Chooses an agent by keyword matching, with a documented default route (`rag`). |
| `Orchestrator` | `services/orchestrator.py` | Coordinates routing, lookup, timed execution, and response assembly. |

## Routing Rules

The `KeywordRouter` evaluates rules in order against the lowercased query:

1. SQL keywords (`sql`, `database`, `table`, `select`, ...) → `sql` agent.
2. Search keywords (`search`, `web`, `latest`, `news`, ...) → `search` agent.
3. **Default route:** `rag` agent (the general-purpose knowledge handler).

## Error Handling

- **Duplicate registration** raises `DuplicateAgentError` with the offending name.
- **Unavailable agent** raises `AgentNotFoundError` listing the available agents.
- **Runtime execution failure** does not crash the engine: the orchestrator
  captures the exception and returns an `AgentResponse` with
  `status = "error"` and the error message in `output`, still including the
  measured latency.

## Deliberately Out of Scope (for now)

LangGraph integration, external LLM APIs, databases/pgvector, Redis/Celery, and
the frontend are intentionally excluded at this stage. The interfaces above are
designed so these can be added later without changing the core contract.
