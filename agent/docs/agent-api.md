# LangGraph Customer-Support Agent — API & Execution Flow Documentation

This document is the complete reference for the **Agent API** (`/v1/agent/*`): endpoints, request/response schemas, start-to-finish execution flow, prompt-to-tool routing behavior, exact data sources, guardrails, and error responses.

---

## 1. Endpoints Overview

All agent routes are defined in [agents.py](file:///d:/FDE_Training/week1/app/api/v1/endpoints/agents.py) and mounted under `/v1` in [router.py](file:///d:/FDE_Training/week1/app/api/v1/router.py).

| Method | Path | Purpose | Request Model | Response Model |
|---|---|---|---|---|
| `POST` | `/v1/agent/run` | Execute the LangGraph agent workflow (pauses on sensitive actions) | `AgentChatRequest` | `AgentChatResponse` |
| `POST` | `/v1/agent/resume` | Resume a paused task after human approval or rejection (`Command(resume=...)`) | `AgentApprovalRequest` | `AgentChatResponse` |
| `GET` | `/v1/agent/tasks/{thread_id}` | Inspect checkpointed state, `pending_approval`, `tool_executions`, and `trace` | — | JSON object |
| `GET` | `/v1/agent/tools` | Inspect registered tool schemas, approval policies, and sample prompts | — | JSON object |
| `GET` | `/v1/agent/graph` | Return compiled LangGraph topology as a Mermaid diagram | — | JSON object |

> **Supported Providers:** `groq` (default) and `openai`. Passing `"anthropic"` returns HTTP `400` (`llm_provider_error`) because tool calling is configured only for OpenAI-compatible client adapters (`AgentConfig.supported_providers`).

---

## 2. Start-to-Finish Request Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client / Swagger
    participant Run as POST /v1/agent/run
    participant Resume as POST /v1/agent/resume
    participant Svc as AgentToolService
    participant DB as PostgreSQL (Prompts & Chunks)
    participant Graph as LangGraph StateGraph + MemorySaver
    participant LLM as Groq / OpenAI API
    participant Tools as dispatch_tool_call_async

    Client->>Run: JSON {message, provider, thread_id?}
    Run->>Svc: execute_agent_chat(AgentChatRequest)
    Svc->>DB: PromptService.get_system_prompt("agent_order_support")
    DB-->>Svc: System prompt text
    Svc->>Graph: run_agent_graph(initial AgentState, thread_id)

    loop Until no tool_calls, paused, or limit reached
        Graph->>LLM: llm_node: bounded messages + AVAILABLE_TOOLS
        LLM-->>Graph: Assistant text OR tool_calls [{id, name, arguments}]
        alt Sensitive tool (cancel_order / update_shipping_address)
            Graph->>Graph: approval_node: interrupt(pending_approval) & checkpoint state
            Graph-->>Svc: execution_status = "awaiting_approval"
            Svc-->>Client: HTTP 200 (task_id + pending_approval + tool_executions)
            Client->>Resume: POST /v1/agent/resume {thread_id, approved, reason}
            Resume->>Graph: Command(resume={approved, reason})
            alt approved == false
                Graph->>Graph: Mark rejected, append APPROVAL_REJECTED tool msg -> llm_node
            else approved == true
                Graph->>Tools: tool_node: execute approved tool
            end
        else Non-sensitive tool & tool_call_count < max_tool_calls
            Graph->>Tools: tool_node: parse args + asyncio.wait_for(15s)
            Tools-->>Graph: Normalized tool output + tool_executions record
            Graph->>Graph: Append role="tool" (with tool_call_id) -> loop to llm_node
        else tool_call_count >= max_tool_calls
            Graph->>Graph: limit_reached_node -> fallback assistant message -> END
        else No tool_calls
            Graph->>Graph: execution_status="completed" -> END
        end
    end

    Graph-->>Svc: Final AgentState
    Svc->>Svc: log_llm_call() -> logs/app.log
    Svc-->>Client: AgentChatResponse (reply, tool_calls, tool_executions)
```

### Step-by-Step Lifecycle
1. **HTTP Validation (`app/api/v1/endpoints/agents.py`):** FastAPI validates the JSON body against `AgentChatRequest` (`message` length `1..10,000`, `provider` in `"openai" | "anthropic" | "groq"`, optional `thread_id`). Invalid inputs fail immediately with `422`.
2. **Service Initialization (`app/modules/agents/service.py`):**
   - Resolves the provider adapter from `LLMProviderRegistry` and verifies `payload.provider` is in `AgentConfig.supported_providers` (`("groq", "openai")`).
   - Validates the API key via `require_api_key()` (raises `503` if missing).
   - Loads the `"agent_order_support"` system prompt from PostgreSQL via `PromptService` (`app/modules/prompts/service.py`).
3. **Graph State Creation (`app/modules/agents/state.py`):**
   - `create_initial_state()` creates an `AgentState` containing a stable `task_id` / `thread_id`, `messages=[system, user]`, `tool_executions=[]`, `approval_decisions={}`, `tool_call_count=0`, `max_tool_calls=5`, `execution_status="running"`, `errors=[]`, and `trace=[]`.
4. **LLM Node (`llm_node` in `app/modules/agents/nodes.py`):**
   - Trims message history to `max_history_messages=20` while keeping the system prompt, initial user message, and atomic assistant+tool pairs intact.
   - Makes **one** single-turn completion call (`client.chat.completions.create(..., tools=AVAILABLE_TOOLS, tool_choice="auto")`) with bounded retry (`max_llm_retries=1`) on transient `429`/`502`/`504` errors.
   - Normalizes the SDK response (`normalize_openai_chat_completion`), appends the assistant message to `state["messages"]`, and records each selected tool in `state["tool_executions"]` with `status="pending"`.
5. **Conditional Routing (`should_continue` in `app/modules/agents/nodes.py`):**
   - If `execution_status == "failed"` or no `tool_calls` were requested → routes to `END`.
   - If `tool_call_count >= max_tool_calls` → routes to `limit_reached_node` → `END`.
   - If any pending tool has `requires_approval=True` (`cancel_order` or `update_shipping_address`) and no backend decision exists yet → routes to `approval_node`.
   - Otherwise → routes straight to `tool_node`.
6. **Approval Gate (`approval_node` in `app/modules/agents/nodes.py`):**
   - Calls LangGraph `interrupt(...)`, checkpointing the state into `MemorySaver` (`default_checkpointer`) and returning `execution_status="awaiting_approval"` with `pending_approval`.
   - On `POST /v1/agent/resume`, validates `{approved, reason}` on the backend (`_validate_approval_decision()`, fail-closed):
     - **Approved:** updates `approval_status="approved"` and routes to `tool_node`.
     - **Rejected:** updates `status="rejected"` / `approval_status="rejected"`, skips execution, appends an `APPROVAL_REJECTED` tool message, and routes back to `llm_node` to reply safely.
7. **Tool Execution Node (`tool_node` in `app/modules/agents/nodes.py` & `app/modules/agents/tools/`):**
   - Re-verifies `approval_decisions` for sensitive tools (defense in depth), enforces `max_tool_calls` per call, parses JSON arguments once, validates via Pydantic, and executes with `asyncio.wait_for(..., timeout=15.0)`.
   - Appends a `role="tool"` message with the exact `tool_call_id`, updates `tool_executions` (`started_at`, `completed_at`, `execution_latency_ms`, `tool_result`, `status`), and loops back to `llm_node`.
8. **Response & Observability (`service.py`):**
   - Logs provider, model, latency, token counts, cost, and status via `log_llm_call()` (`logs/app.log`).
   - Maps `AgentState` into `AgentChatResponse` and returns HTTP `200`.

---

## 3. What Happens For Each Type of Prompt (Routing & Data Sources)

Because `tool_choice="auto"` is sent to the LLM, the model decides dynamically whether to answer directly or invoke one or both tools based on your prompt:

| Prompt Type | Example Input | Route Taken | Tools Executed | Where Data Comes From |
|---|---|---|---|---|
| **1. General / Greeting (No Tool)** | `"Hi, what can you help me with?"` | `llm_node -> END` | None (`tool_calls: []`) | System prompt (`agent_order_support` in PostgreSQL) + LLM general response |
| **2. Single Order Lookup** | `"Where is my order ORD123?"` | `llm_node -> tool_node -> llm_node -> END` | `get_order_status` | In-memory `MOCK_ORDERS` in [order_store.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/order_store.py) via [get_order_status.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/get_order_status.py) (`ORD123`, `ORD-456`, `ORD-789`; unknown IDs return `status="NotFound"`) |
| **3. Filter / List Customer Orders** | `"Show all orders for alice@example.com"` | `llm_node -> tool_node -> llm_node -> END` | `list_customer_orders` | Filters `MOCK_ORDERS` by `customer_email` and/or `status` via [list_customer_orders.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/list_customer_orders.py) |
| **4. Update Shipping Address *(Approval Required)*** | `"Change shipping address for ORD-101 to 500 Market St, San Francisco, CA 94105"` | `llm_node -> approval_node (PAUSE) -> resume -> tool_node / llm_node -> END` | `update_shipping_address` | Mutates `MOCK_ORDERS` via [update_shipping_address.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/update_shipping_address.py) only after human approval and **only before shipment** (`Pending` or `Processing`) |
| **5. Cancel Order *(Approval Required)*** | `"Please cancel my order ORD123."` | `llm_node -> approval_node (PAUSE) -> resume -> tool_node / llm_node -> END` | `cancel_order` | Sets order status to `"Cancelled"` in `MOCK_ORDERS` via [cancel_order.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/cancel_order.py) only after human approval and **only before delivery** (`Pending`, `Processing`, `Shipped`, or `Out for Delivery`) |
| **6. Create Support Ticket (Action)** | `"Open a high-priority ticket for damaged items in order ORD123"` | `llm_node -> tool_node -> llm_node -> END` | `create_support_ticket` | Generates `TKT-XXXXXX` and stores it in `MOCK_TICKETS` via [create_support_ticket.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/create_support_ticket.py) |
| **7. Policy / Account Support (RAG)** | `"How do I unlock a locked account?"` | `llm_node -> tool_node -> llm_node -> END` | `search_knowledge` | PostgreSQL `document_chunks` & `documents` via [search_knowledge.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/search_knowledge.py) -> [retrieval_adapter.py](file:///d:/FDE_Training/week1/app/modules/agents/adapters/retrieval_adapter.py) -> `RAGService` |
| **8. Multi-Tool Action Chain** | `"Check all orders for alice@example.com, update the Processing one to 500 Market St, Austin, TX 78702, and open a ticket about ORD123"` | Multiple `llm_node <-> approval_node / tool_node` hops -> `END` | `list_customer_orders` -> `update_shipping_address` *(paused for approval)* + `create_support_ticket` | Combines order lookup, approval-gated address mutation, and ticket creation |
| **9. Out-of-Scope Policy Question** | `"What is your office lunch menu?"` | `llm_node -> tool_node -> llm_node -> END` *(if RAG searched)* | `search_knowledge` (optional) | `RAGService` returns `"I don't know based on the provided context."` (`is_grounded=false`), so agent refuses without inventing facts |

---

## 4. Exact Data Sources Map

| Component / Table | Location | What It Stores & Provides |
|---|---|---|
| **System Prompts** | PostgreSQL `prompt_categories` & `prompt_versions` (seeded by `scripts/seed_prompts.py`) | `agent_order_support` (agent instructions) and `rag/v1` (strict RAG citation/grounding instructions) |
| **Knowledge Base** | PostgreSQL `documents` & `document_chunks` (seeded by `scripts/seed_chunk_data.py`) | Chunked support guides with 768-dim `pgvector` embeddings (`gemini-embedding-001`) and full-text search vectors |
| **Mock Orders (Demo)** | `MOCK_ORDERS` in [order_store.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/order_store.py) | `ORD-101` (`Pending`, `carol@example.com`), `ORD-789` (`Processing`, `alice@example.com`), `ORD123` (`Shipped`, `alice@example.com`), `ORD-202` (`Out for Delivery`, `carol@example.com`), `ORD-456` (`Delivered`, `bob@example.com`), `ORD-303` (`Cancelled`, `dave@example.com`), `ORD-404` (`Returned`, `dave@example.com`) |
| **Mock Support Tickets (Demo)** | `MOCK_TICKETS` in [create_support_ticket.py](file:///d:/FDE_Training/week1/app/modules/agents/tools/create_support_ticket.py) | Created support/escalation tickets (`TKT-XXXXXX`, `status="Open"`, category, priority, order_id, timestamp) |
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
Returns the OpenAI-compatible function schemas (`AVAILABLE_TOOLS`), `tool_policies` (`requires_approval` and `reason` per tool), `order_lifecycle_rules` (`all_statuses`, `address_editable_statuses`, `cancellable_statuses`, `terminal_statuses`), `mock_order_ids_for_testing`, `mock_customer_emails_for_testing`, and categorized `example_prompts`.

### Order Lifecycle States & Eligibility Rules

| Order Status | Sample Order ID | Customer Email | `update_shipping_address` (Pre-Shipped Only) | `cancel_order` (Pre-Delivered Only) |
|---|---|---|---|---|
| `Pending` | `ORD-101` | `carol@example.com` | Allowed *(requires approval)* | Allowed *(requires approval)* |
| `Processing` | `ORD-789` | `alice@example.com` | Allowed *(requires approval)* | Allowed *(requires approval)* |
| `Shipped` | `ORD123` | `alice@example.com` | **Blocked** *(already shipped)* | Allowed *(requires approval)* |
| `Out for Delivery` | `ORD-202` | `carol@example.com` | **Blocked** *(already shipped)* | Allowed *(requires approval)* |
| `Delivered` | `ORD-456` | `bob@example.com` | **Blocked** *(terminal)* | **Blocked** *(already delivered)* |
| `Cancelled` | `ORD-303` | `dave@example.com` | **Blocked** *(terminal)* | **Blocked** *(already cancelled)* |
| `Returned` | `ORD-404` | `dave@example.com` | **Blocked** *(terminal)* | **Blocked** *(already returned)* |

### Human-in-the-Loop Approval Flow (`POST /v1/agent/run` → `POST /v1/agent/resume`)

Tools marked `requires_approval: true` (**`cancel_order`** and **`update_shipping_address`**) **never execute on the initial `/v1/agent/run` call**. Instead:

1. **Step 1 — Trigger the sensitive action (`POST /v1/agent/run`):**
   ```json
   {
     "message": "Please cancel my order ORD123.",
     "provider": "groq",
     "thread_id": "demo-cancel-1"
   }
   ```
   *(If you omit `thread_id`, the API generates a UUID and returns it in `task_id`.)*

   **Paused Response (`execution_status: "awaiting_approval"`):**
   ```json
   {
     "task_id": "demo-cancel-1",
     "reply": "",
     "provider": "groq",
     "model": "openai/gpt-oss-120b",
     "execution_status": "awaiting_approval",
     "pending_approval": {
       "type": "tool_approval_required",
       "task_id": "demo-cancel-1",
       "actions": [
         {
           "tool_call_id": "fc_...",
           "tool_name": "cancel_order",
           "arguments": { "order_id": "ORD123" },
           "reason": "Cancels an active customer order."
         }
       ],
       "instructions": "Review the proposed sensitive tool action(s) and approve or reject."
     },
     "tool_calls": [],
     "tool_executions": [
       {
         "task_id": "demo-cancel-1",
         "user_request": "Please cancel my order ORD123.",
         "tool_call_id": "fc_...",
         "tool_name": "cancel_order",
         "arguments": { "order_id": "ORD123" },
         "status": "pending",
         "approval_required": true,
         "approval_status": "pending"
       }
     ]
   }
   ```

2. **Step 2 *(Optional)* — Inspect the paused checkpoint (`GET /v1/agent/tasks/demo-cancel-1`):**
   Returns `"next_nodes": ["approval_node"]`, `"execution_status": "awaiting_approval"`, `pending_approval`, `tool_executions`, and `trace`.

3. **Step 3 — Approve or Reject (`POST /v1/agent/resume`):**
   - **To Approve** (executes `cancel_order`, updates `ORD123` to `"Cancelled"`, and finishes):
     ```json
     {
       "thread_id": "demo-cancel-1",
       "approved": true,
       "reason": "Verified customer identity"
     }
     ```
   - **To Reject** (skips `cancel_order`, leaves `ORD123` `"Shipped"`, records `status: "rejected"` in `tool_executions`):
     ```json
     {
       "thread_id": "demo-cancel-1",
       "approved": false,
       "reason": "Package is already in transit"
     }
     ```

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

## 7. Prompts to Test Every Tool (and Without Any Tool)

Use these exact prompts in **Swagger** (`POST /v1/agent/run`), **LangGraph Studio** (`Chat` tab or `{"user_request": "..."}`), or **`curl`**:

### A. Without Any Tool (`llm_node -> END`)
- **Prompt:** `"Hi! What kinds of things can you help me with today?"`
- **Expected:** `tool_calls: []`, `tool_call_count: 0`, fast single-turn reply.

### B. Tool 1 — `get_order_status`
- **Prompt (Shipped order):** `"Where is my order ORD123?"`
- **Prompt (Unknown order edge case):** `"Can you check order ORD-9999?"` → Returns `status: "NotFound"` cleanly without inventing tracking info.

### C. Tool 2 — `list_customer_orders`
- **Prompt (By email):** `"What orders does carol@example.com have?"` → Lists `ORD-101` (`Pending`) and `ORD-202` (`Out for Delivery`).
- **Prompt (By status):** `"Show me all orders that are currently Out for Delivery."` → Lists `ORD-202` (supports `Pending`, `Processing`, `Shipped`, `Out for Delivery`, `Delivered`, `Cancelled`, `Returned`).

### D. Tool 3 — `update_shipping_address` *(Requires Human Approval — Pre-Shipped Only)*
- **Prompt (Allowed — `Pending` / `Processing` order):** `"Please update the shipping address for order ORD-101 to 500 Market St, San Francisco, CA 94105."` (or `ORD-789`) → Pauses at `execution_status: "awaiting_approval"`; resume via `POST /v1/agent/resume` with `{"thread_id": "...", "approved": true}` (`updated: true`).
- **Prompt (Blocked by business rule — `Shipped` / `Out for Delivery` / terminal order):** `"Change the delivery address for order ORD123 to 100 Broadway, New York, NY 10005."` (or `ORD-202`) → After approval, returns `updated: false` because address changes are only allowed before shipment (`Pending` or `Processing`).

### D2. Tool 4 — `cancel_order` *(Requires Human Approval — Pre-Delivered Only)*
- **Prompt (Allowed — `Pending`, `Processing`, `Shipped`, or `Out for Delivery`):** `"Please cancel my order ORD-101."` (or `ORD-789`, `ORD123`, `ORD-202`) → Pauses at `execution_status: "awaiting_approval"` with `pending_approval`; resume via `POST /v1/agent/resume` (`approved: true` cancels the order and returns `success: true`, while `approved: false` leaves the order untouched).
- **Prompt (Blocked by business rule — `Delivered` / `Cancelled` / `Returned`):** `"Please cancel my order ORD-456."` (or `ORD-404`) → After approval, returns `success: false` because delivered/terminal orders cannot be cancelled.

### E. Tool 5 — `create_support_ticket`
- **Prompt:** `"My keyboard in order ORD123 arrived with a broken keycap. Please create a high-priority support ticket for a replacement."` → Creates `TKT-XXXXXX` with `status: "Open"`, `category: "Returns & Refunds"` (or `"Shipping & Delivery"`), `priority: "High"`, `order_id: "ORD123"`.

### F. Tool 6 — `search_knowledge` (RAG)
- **Prompt:** `"How do I unlock a locked account?"` → Queries PostgreSQL hybrid RAG + reranker and answers with `[Source N]` citations.

### G. Multi-Tool End-to-End Action Chain (3+ Tools in One Run)
- **Prompt:** `"Look up all orders for alice@example.com, update the shipping address on her Processing order to 900 Congress Ave, Austin, TX 78701, and open a medium-priority support ticket asking to confirm the address change."`
- **Expected:** `list_customer_orders` → pauses at `approval_node` for `update_shipping_address` (`ORD-789`) → after `POST /v1/agent/resume` (`approved: true`), executes `update_shipping_address` + `create_support_ticket` → final summary!

```powershell
# 1. Start the API server
uv run dev

# 2. Inspect registered tools, approval policies, and sample prompts
curl.exe -s http://127.0.0.1:8000/v1/agent/tools

# 3. Inspect compiled graph Mermaid diagram
curl.exe -s http://127.0.0.1:8000/v1/agent/graph

# 4. Trigger an approval-required tool (cancel_order) -> pauses at awaiting_approval
curl.exe -s -X POST http://127.0.0.1:8000/v1/agent/run `
  -H "Content-Type: application/json" `
  -d '{"message": "Please cancel my order ORD123.", "provider": "groq", "thread_id": "demo-cancel-1"}'

# 5. Inspect the paused checkpointed state & audit trail
curl.exe -s http://127.0.0.1:8000/v1/agent/tasks/demo-cancel-1

# 6A. Resume with APPROVAL (executes cancel_order)
curl.exe -s -X POST http://127.0.0.1:8000/v1/agent/resume `
  -H "Content-Type: application/json" `
  -d '{"thread_id": "demo-cancel-1", "approved": true, "reason": "Confirmed with customer"}'

# 6B. OR resume with REJECTION (skips cancel_order; try with thread_id="demo-cancel-2")
curl.exe -s -X POST http://127.0.0.1:8000/v1/agent/resume `
  -H "Content-Type: application/json" `
  -d '{"thread_id": "demo-cancel-2", "approved": false, "reason": "Item already in transit"}'
```
