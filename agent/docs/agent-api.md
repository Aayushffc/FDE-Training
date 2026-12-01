# LangGraph Customer-Support Agent — API & Execution Flow Documentation

This document is the complete reference for the **Agent API** (`/v1/agent/*`): endpoints, request/response schemas, start-to-finish execution flow, prompt-to-tool routing behavior, exact data sources, guardrails, and error responses.

---

## 1. Endpoints Overview

All agent routes are defined in [agents.py](file:///d:/FDE_Training/week1/app/api/v1/endpoints/agents.py) and mounted under `/v1` in [router.py](file:///d:/FDE_Training/week1/app/api/v1/router.py).

| Method | Path | Purpose | Request Model | Response Model |
|---|---|---|---|---|
| `POST` | `/v1/agent/run` | Execute the LangGraph agent workflow for a user message | `AgentChatRequest` | `AgentChatResponse` |
| `GET` | `/v1/agent/tools` | Inspect registered tool schemas, mock test IDs, and example prompts | — | JSON object |

> **Supported Providers:** `groq` (default) and `openai`. Passing `"anthropic"` returns HTTP `400` (`llm_provider_error`) because tool calling is configured only for OpenAI-compatible client adapters (`AgentConfig.supported_providers`).

---

## 2. Start-to-Finish Request Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client / Swagger
    participant API as POST /v1/agent/run
    participant Svc as AgentToolService
    participant DB as PostgreSQL (Prompts & Chunks)
    participant Graph as LangGraph StateGraph
    participant LLM as Groq / OpenAI API
    participant Tools as dispatch_tool_call_async

    Client->>API: JSON {message, provider}
    API->>Svc: execute_agent_chat(AgentChatRequest)
    Svc->>DB: PromptService.get_system_prompt("agent_order_support")
    DB-->>Svc: System prompt text
    Svc->>Graph: run_agent_graph(initial AgentState)

    loop Until no tool_calls or limit reached
        Graph->>LLM: llm_node: bounded messages + AVAILABLE_TOOLS
        LLM-->>Graph: Assistant text OR tool_calls [{id, name, arguments}]
        alt tool_calls requested & tool_call_count < max_tool_calls
            Graph->>Tools: tool_node: parse args + asyncio.wait_for(15s)
            alt name == "get_order_status"
                Tools-->>Graph: MOCK_ORDERS lookup (OrderDetails)
            else name == "search_knowledge"
                Tools->>DB: RetrievalAdapter -> RAGService -> document_chunks + pgvector + FTS
                DB-->>Tools: Top chunks + rerank + grounded answer + citations
                Tools-->>Graph: Normalized RAG JSON dict
            end
            Graph->>Graph: Append role="tool" (with tool_call_id) -> loop to llm_node
        else tool_call_count >= max_tool_calls
            Graph->>Graph: limit_reached_node -> fallback assistant message -> END
        else No tool_calls
            Graph->>Graph: execution_status="completed" -> END
        end
    end

    Graph-->>Svc: Final AgentState
    Svc->>Svc: log_llm_call() -> logs/app.log
    Svc-->>API: AgentChatResponse
    API-->>Client: HTTP 200 JSON
```

### Step-by-Step Lifecycle
1. **HTTP Validation (`app/api/v1/endpoints/agents.py`):** FastAPI validates the JSON body against `AgentChatRequest` (`message` length `1..10,000`, `provider` in `"openai" | "anthropic" | "groq"`). Invalid inputs fail immediately with `422`.
2. **Service Initialization (`app/modules/agents/service.py`):**
   - Resolves the provider adapter from `LLMProviderRegistry` and verifies `payload.provider` is in `AgentConfig.supported_providers` (`("groq", "openai")`).
   - Validates the API key via `require_api_key()` (raises `503` if missing).
   - Loads the `"agent_order_support"` system prompt from PostgreSQL via `PromptService` (`app/modules/prompts/service.py`).
3. **Graph State Creation (`app/modules/agents/state.py`):**
   - `create_initial_state()` creates an `AgentState` containing a fresh UUID `task_id`, `messages=[system, user]`, `tool_call_count=0`, `max_tool_calls=5`, `execution_status="running"`, `errors=[]`, and `trace=[]`.
4. **LLM Node (`llm_node` in `app/modules/agents/nodes.py`):**
   - Trims message history to `max_history_messages=20` while keeping the system prompt, initial user message, and atomic assistant+tool pairs intact.
   - Makes **one** single-turn completion call (`client.chat.completions.create(..., tools=AVAILABLE_TOOLS, tool_choice="auto")`).
   - Normalizes the SDK response (`normalize_openai_chat_completion`) and appends the assistant message to `state["messages"]`.
5. **Conditional Routing (`should_continue` in `app/modules/agents/nodes.py`):**
   - If `execution_status == "failed"` or no `tool_calls` were requested → routes to `END`.
   - If `tool_call_count >= max_tool_calls` → routes to `limit_reached_node` → `END`.
   - Otherwise → routes to `tool_node`.
6. **Tool Execution Node (`tool_node` in `app/modules/agents/nodes.py` & `tools.py`):**
   - Iterates over every requested tool call, enforces `max_tool_calls` per call (even inside multi-tool batches), parses JSON arguments once, validates via Pydantic, and executes with `asyncio.wait_for(..., timeout=15.0)`.
   - Appends a `role="tool"` message with the exact `tool_call_id` (even on errors or skipped calls) and records a `ToolCallRecord` in `tool_results`.
   - Loops back to `llm_node` so the model reads the tool outputs and either calls another tool or produces the final user-facing reply.
7. **Response & Observability (`service.py`):**
   - Logs provider, model, latency, token counts, cost, and status via `log_llm_call()` (`logs/app.log`).
   - Maps `AgentState` into `AgentChatResponse` and returns HTTP `200`.

---

## 3. What Happens For Each Type of Prompt (Routing & Data Sources)

Because `tool_choice="auto"` is sent to the LLM, the model decides dynamically whether to answer directly or invoke one or both tools based on your prompt:

| Prompt Type | Example Input | Route Taken | Tools Executed | Where Data Comes From |
|---|---|---|---|---|
| **1. General / Greeting / Meta** | `"Hi, what can you help me with?"` | `llm_node -> END` | None (`tool_calls: []`) | System prompt (`agent_order_support` in PostgreSQL) + LLM general response |
| **2. Order Lookup** | `"Where is my order ORD123?"` | `llm_node -> tool_node -> llm_node -> END` | `get_order_status` | In-memory `MOCK_ORDERS` dictionary in [tools.py](file:///d:/FDE_Training/week1/app/modules/agents/tools.py) (`ORD123`, `ORD-456`, `ORD-789`; any other ID returns `status="NotFound"`) |
| **3. Policy / Product / Account Support** | `"How do I unlock a locked account?"` | `llm_node -> tool_node -> llm_node -> END` | `search_knowledge` | PostgreSQL `document_chunks` & `documents` tables via [retrieval_adapter.py](file:///d:/FDE_Training/week1/app/modules/agents/adapters/retrieval_adapter.py) -> `RAGService` (Gemini `gemini-embedding-001` query embedding + pgvector cosine & PostgreSQL FTS hybrid RRF + heuristic reranker + `rag/v1` DB prompt + LLM grounding synthesis) |
| **4. Combined Order + Policy** | `"My order ORD123 arrived damaged, what is the return policy?"` | `llm_node -> tool_node -> llm_node -> tool_node -> llm_node -> END` | Turn 1: `get_order_status`<br/>Turn 2: `search_knowledge` | First `MOCK_ORDERS`, then PostgreSQL `document_chunks` via `RAGService`, combined by `llm_node` in Turn 3 |
| **5. Out-of-Scope Policy Question** | `"What is your office lunch menu?"` | `llm_node -> tool_node -> llm_node -> END` *(if RAG searched)* | `search_knowledge` (optional) | `RAGService` returns `"I don't know based on the provided context."` (`is_grounded=false`), so agent refuses cleanly without inventing facts |

---

## 4. Exact Data Sources Map

| Component / Table | Location | What It Stores & Provides |
|---|---|---|
| **System Prompts** | PostgreSQL `prompt_categories` & `prompt_versions` (seeded by `scripts/seed_prompts.py`) | `agent_order_support` (agent instructions) and `rag/v1` (strict RAG citation/grounding instructions) |
| **Knowledge Base** | PostgreSQL `documents` & `document_chunks` (seeded by `scripts/seed_chunk_data.py`) | Chunked support guides with 768-dim `pgvector` embeddings (`gemini-embedding-001`) and full-text search vectors |
| **Mock Orders (Demo)** | `MOCK_ORDERS` in [tools.py](file:///d:/FDE_Training/week1/app/modules/agents/tools.py) | Demo records for `ORD123` (`Shipped` / FedEx), `ORD-456` (`Delivered` / UPS), `ORD-789` (`Processing` / DHL Express) |
| **Execution Config** | `AgentConfig` in [config.py](file:///d:/FDE_Training/week1/app/modules/agents/config.py) & `Settings` in [config.py](file:///d:/FDE_Training/week1/app/core/config.py) | `max_tool_calls=5`, `max_graph_steps=12`, `max_history_messages=20`, `tool_timeout_seconds=15.0`, API keys, model names |
| **Observability Logs** | `logs/app.log` via [logging.py](file:///d:/FDE_Training/week1/app/core/logging.py) | Structured JSON `LLM_CALL` logs (provider, model, tokens, latency, USD cost, status) |

---

## 5. Request & Response Contracts

### `POST /v1/agent/run`

**Request Body (`AgentChatRequest`):**
```json
{
  "message": "Where is my order ORD123?",
  "provider": "groq"
}
```
- `message` (`string`, required, `1..10000` chars): The user question or support request.
- `provider` (`"groq" | "openai" | "anthropic"`, default `"groq"`): Only `"groq"` and `"openai"` are enabled for tool calling.

**Success Response (`200 OK`, `AgentChatResponse`):**
```json
{
  "reply": "Order ORD123 has been shipped via FedEx (Tracking: FX-992817203)...",
  "provider": "groq",
  "model": "openai/gpt-oss-120b",
  "execution_status": "completed",
  "tool_calls": [
    {
      "tool_call_id": "fc_5931d957-972f-44a1-95d3-27ea3f41e5c1",
      "tool_name": "get_order_status",
      "arguments": { "order_id": "ORD123" },
      "result": {
        "order_id": "ORD123",
        "status": "Shipped",
        "carrier": "FedEx",
        "tracking_number": "FX-992817203",
        "estimated_delivery": "2026-11-20",
        "items": ["Ergonomic Mechanical Keyboard", "Braided USB-C Cable"],
        "total_usd": 159.99
      },
      "execution_latency_ms": 0.05
    }
  ],
  "total_latency_ms": 2293.08,
  "estimated_cost_usd": 0.000279
}
```

**Why `reply` and `tool_calls[].result.answer` both appear for RAG prompts:**
- `reply` is the final customer-facing response written by `llm_node` and is what a UI displays.
- `tool_calls` is the backend execution trace for debugging/auditing (`tool_call_id`, arguments, raw tool output, and per-tool latency). Because `RAGService.generate_rag_answer()` generates a grounded `answer` internally inside `search_knowledge`, that text appears in `tool_calls[0].result.answer` while `reply` holds the agent's synthesized answer.

### `GET /v1/agent/tools`
Returns the OpenAI-compatible function schemas (`AVAILABLE_TOOLS`), test order IDs (`["ORD123", "ORD-456", "ORD-789"]`), and categorized `example_prompts` (`order_lookup`, `knowledge_base`, `combined`, `direct_chat`).

---

## 6. Guardrails & Error Handling

| Scenario | Behavior | HTTP / Status |
|---|---|---|
| **Empty or oversized `message`** | Rejected by Pydantic request validation | `422 Unprocessable Entity` |
| **Unsupported agent provider (e.g. `anthropic`)** | Rejected by `AgentToolService.execute_agent_graph()` | `400 Bad Request` (`llm_provider_error`) |
| **Missing API key (`GROQ_API_KEY` / `OPENAI_API_KEY`)** | Rejected by `provider_adapter.require_api_key()` | `503 Service Unavailable` (`llm_provider_error`) |
| **Upstream rate limit / auth / timeout** | Mapped via `LLMProviderError.from_upstream()` with secret redaction | `429` / `401` / `504` / `502` |
| **Malformed LLM tool arguments** | Caught in `tool_node`; logs detail server-side, returns `INVALID_TOOL_ARGUMENTS` to LLM to self-correct | `200 OK` (recovered) |
| **Slow tool exceeding `15s`** | Cancelled via `asyncio.wait_for`; returns `TOOL_TIMEOUT` to LLM | `200 OK` (recovered) |
| **Internal tool exception** | Full traceback logged server-side; sanitized `TOOL_EXECUTION_FAILED` sent to LLM (no DB URIs or paths leaked) | `200 OK` (safe reply) |
| **Loop exceeding `max_tool_calls` (`5`)** | `should_continue` routes to `limit_reached_node`, appends fallback assistant message | `200 OK` (`execution_status: "limit_reached"`) |
| **Graph exceeding `max_graph_steps` (`12`)** | Caught via `GraphRecursionError` in `run_agent_graph()` | `200 OK` (`execution_status: "failed"`) |

---

## 7. Quick Test Commands

```powershell
# 1. Start the API server
uv run dev

# 2. Inspect registered tools and sample prompts
curl.exe -s http://127.0.0.1:8000/v1/agent/tools

# 3. Order lookup test
curl.exe -s -X POST http://127.0.0.1:8000/v1/agent/run `
  -H "Content-Type: application/json" `
  -d '{"message": "Where is my order ORD123?", "provider": "groq"}'

# 4. Knowledge-base (RAG) test
curl.exe -s -X POST http://127.0.0.1:8000/v1/agent/run `
  -H "Content-Type: application/json" `
  -d '{"message": "How do I unlock a locked account?", "provider": "groq"}'
```
