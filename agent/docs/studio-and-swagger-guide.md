# Running FastAPI Swagger + LangGraph Studio + LangSmith Together

This guide explains how to launch **FastAPI Swagger UI** and **LangGraph Studio (`langgraph dev`)** side by side so you can test the API like a client AND watch every LangGraph node, state update, and LangSmith trace visually in real time.

---

## 1. Architecture of Your Two Local Dev Servers

| Tool | Command | Port | What It Shows | Entrypoint |
|---|---|---|---|---|
| **FastAPI + Swagger UI** | `uv run dev` | `8000` | Production HTTP endpoints (`/v1/agent/run`, `/v1/agent/tools`, `/v1/agent/graph`, `/docs`) | [main.py](file:///d:/FDE_Training/week1/app/main.py) → [agents.py](file:///d:/FDE_Training/week1/app/api/v1/endpoints/agents.py) |
| **LangGraph Dev + Studio** | `uv run langgraph dev` | `2024` | Interactive graph visual debugger, live state per node, time-travel/replay | [langgraph.json](file:///d:/FDE_Training/week1/langgraph.json) → [studio.py](file:///d:/FDE_Training/week1/app/modules/agents/studio.py) |
| **LangSmith Dashboard** | Automatic via `.env` | Cloud | Full nested trace waterfall (`CustomerSupportAgent` → `llm_node` → `groq_chat_completion` → `tool_node` → `rag_search_knowledge`) | Project `FDE-Learning` at `https://smith.langchain.com` |

Because FastAPI runs on port **`8000`** and LangGraph Dev runs on port **`2024`**, they run **simultaneously with zero port conflicts** and share the same `.env`, PostgreSQL database, `RAGService`, and `app/modules/agents/tools/`.

---

## 2. Step-by-Step Launch Instructions

### Terminal 1 — Start FastAPI (Swagger UI)
```powershell
uv run dev
```
Open in browser:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Live Graph Mermaid JSON:** `http://127.0.0.1:8000/v1/agent/graph`
- **Registered Tools & Example Prompts:** `http://127.0.0.1:8000/v1/agent/tools`

### Terminal 2 — Start LangGraph Studio (`langgraph dev`)
First, validate your configuration once:
```powershell
uv run langgraph validate
```
Then start the local LangGraph dev server:
```powershell
uv run langgraph dev
```
When it starts, it prints:
- **API URL:** `http://127.0.0.1:2024`
- **Studio UI URL:** `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`

Open the **Studio UI URL** in Chrome/Edge.
> **Note:** If your browser blocks `https://smith.langchain.com` from talking to `http://127.0.0.1:2024` (e.g., Brave Shields or strict mixed-content/local-network rules), either disable Shields for `smith.langchain.com` / allow local network access in Chrome, or run `uv run langgraph dev --tunnel`.

---

## 3. What to Test Side-by-Side

### Test 1 — Order Status Lookup (`get_order_status`)
- **In Swagger (`POST /v1/agent/run`):**
  ```json
  {
    "message": "Where is my order ORD123?",
    "provider": "groq"
  }
  ```
- **In LangGraph Studio (`customer_support_agent`):**
  - **Chat tab:** Type `Where is my order ORD123?`
  - **Graph tab (JSON input):**
    ```json
    {
      "user_request": "Where is my order ORD123?"
    }
    ```
- **What to watch in Studio:**
  `__start__` → `prepare_state` → `llm_node` (sets `tool_calls`) → `tool_node` (runs `get_order_status`, writes `tool_results` + `role="tool"` message) → `llm_node` (reads tool result, writes `final_result`, sets `execution_status="completed"`) → `__end__`.

### Test 2 — Knowledge Base Lookup (`search_knowledge` via RAG)
- **Prompt:** `How do I unlock a locked account?`
- **What to watch in Studio & LangSmith:**
  - `tool_node` invokes `dispatch_tool_call` → `rag_search_knowledge` (`RetrievalAdapter.asearch_knowledge`) → `RAGService` queries PostgreSQL `document_chunks` and returns grounded sources (`[Source 1]`, `[Source 2]`, etc.).

### Test 3 — Combined Multi-Tool Loop
- **Prompt:** `My order ORD123 arrived damaged. Check my order status and tell me the replacement policy.`
- **What to watch:** `llm_node` → `tool_node` (`get_order_status`) → `llm_node` → `tool_node` (`search_knowledge`) → `llm_node` → `__end__`. Look at `tool_call_count` incrementing `0 -> 1 -> 2`!

### Test 4 — List Customer Orders (`list_customer_orders`)
- **Prompt (By email):** `Show me all orders for carol@example.com.` (or `alice@example.com`, `bob@example.com`, `dave@example.com`)
- **Prompt (By status):** `List all orders that are Out for Delivery.` (supports `Pending`, `Processing`, `Shipped`, `Out for Delivery`, `Delivered`, `Cancelled`, `Returned`)
- **What to watch:** `tool_node` calls `list_customer_orders`, returning `ORD-101` (`Pending`) and `ORD-202` (`Out for Delivery`) for Carol.

### Test 5 — Update Shipping Address (`update_shipping_address`, Approval-Gated, Pre-Shipped Only)
- **Prompt (Allowed — `Pending` or `Processing`):** `Update the shipping address for order ORD-789 to 500 Market St, San Francisco, CA 94105.` (also works for `ORD-101`; blocked after approval for `ORD123`/`ORD-202`/`ORD-456`/`ORD-303`/`ORD-404` because address edits are only allowed before shipment)
- **In LangGraph Studio (how interrupt & resume works):**
  1. Start on a **+ New Thread** and submit the prompt.
  2. Watch the graph run `__start__` → `prepare_state` → `llm_node` → **`approval_node`** and **pause** (yellow/interrupted state).
  3. Studio shows the interrupt payload (`type: "tool_approval_required"`, `actions: [{"tool_name": "update_shipping_address", ...}]`) and displays a **Resume** string input box.
  4. To **Approve**: type `approve` (or `yes`, or JSON `'{"approved": true, "reason": "Verified"}'`) and click **Continue**. Execution moves to `approval_node` → `tool_node` → `llm_node` → `should_continue` (`__end__`), and the order's address updates.
  5. To **Reject**: type `reject` (or `no`, or JSON `'{"approved": false, "reason": "Wrong address"}'`) and click **Continue**. `tool_node` is skipped, `tool_executions[0]` is marked `status: "rejected"`, and `llm_node` replies that the address was **not** changed before ending at `__end__`.
- **In Swagger UI (`http://127.0.0.1:8000/docs`):**
  1. Call `POST /v1/agent/run` with `"thread_id": "test-addr-1"` → returns `"execution_status": "awaiting_approval"` + `pending_approval`.
  2. *(Optional)* Call `GET /v1/agent/tasks/test-addr-1` to inspect the paused checkpoint and `tool_executions`.
  3. Call `POST /v1/agent/resume` with `{"thread_id": "test-addr-1", "approved": true, "reason": "Verified"}` (or `"approved": false`).

### Test 5b — Cancel Order (`cancel_order`, Approval-Gated, Pre-Delivered Only)
- **Prompt (Allowed — `Pending`, `Processing`, `Shipped`, or `Out for Delivery`):** `Please cancel my order ORD-101.` (also allowed for `ORD-789`, `ORD123`, `ORD-202`; blocked after approval for `ORD-456` `Delivered`, `ORD-303` `Cancelled`, and `ORD-404` `Returned`)
- **In LangGraph Studio:**
  1. Start a **+ New Thread** and submit `Please cancel my order ORD123.`
  2. The graph pauses at `approval_node` **before** modifying `ORD123`. Check `tool_executions` — `status` is `"pending"` and `approval_status` is `"pending"`.
  3. In Studio's Resume box, type `approve` (or `{"approved": true}`) to cancel `ORD123` (`status` becomes `"Cancelled"`), OR type `reject` (or `{"approved": false, "reason": "Already shipped"}`) to skip cancellation.
  4. Verify in a follow-up turn (`Where is my order ORD123?`) that `get_order_status` reflects `"Cancelled"` if approved or `"Shipped"` if rejected.
- **In Swagger UI:**
  1. `POST /v1/agent/run` → `{"message": "Please cancel my order ORD123.", "provider": "groq", "thread_id": "test-cancel-1"}` → returns `execution_status: "awaiting_approval"`.
  2. `POST /v1/agent/resume` → `{"thread_id": "test-cancel-1", "approved": true, "reason": "Customer confirmed"}` → returns `execution_status: "completed"` and `tool_executions[0].tool_result.status == "Cancelled"`.
  3. *(Note: Since `MOCK_ORDERS` is in-memory, each server (`uv run dev` on 8000 and `uv run langgraph dev` on 2024) keeps its own in-memory order dictionary—verify status against the same server where you approved the change, and restart the server to reset mock data.)*

### Test 6 — Create Support Ticket (`create_support_ticket`)
- **Prompt:** `My order ORD123 arrived damaged. Please create a high-priority support ticket for a replacement.`
- **What to watch:** `tool_node` creates a `TKT-XXXXXX` record in `MOCK_TICKETS` and returns the confirmation ID.

### Test 7 — Direct Answer (No Tool Needed)
- **Prompt:** `Hi, what can you help me with?`
- **What to watch:** `llm_node` sees no tool is needed, skips `tool_node` completely, and goes straight to `__end__`.

---

## 4. Inspecting Traces in LangSmith (`FDE-Learning`)

With `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_PROJECT=FDE-Learning` in `.env`, every run from **either** Swagger (`POST /v1/agent/run`) or LangGraph Studio (`langgraph dev`) shows up in LangSmith with this nested waterfall:

1. **`CustomerSupportAgent`** (root LangGraph run with `task_id` & `provider` metadata)
2. **`llm_node`** → **`groq_chat_completion`** (`run_type="llm"`, exact `messages` + `tools` sent and `tool_calls` received)
3. **`should_continue`** (shows which branch won: `tool_node`, `limit_reached`, or `__end__`)
4. **`tool_node`** → **`dispatch_tool_call`** (`run_type="tool"`) → **`rag_search_knowledge`** (`run_type="retriever"`, when RAG runs)
5. **`llm_node`** (second turn seeing the `role="tool"` message and returning the final `reply`)

*(Automated `pytest` runs explicitly disable LangSmith in [conftest.py](file:///d:/FDE_Training/week1/tests/conftest.py) so unit tests never pollute your `FDE-Learning` project.)*
