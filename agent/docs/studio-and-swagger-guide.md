# Running FastAPI Swagger + LangGraph Studio + LangSmith Together

This guide explains how to launch **FastAPI Swagger UI** and **LangGraph Studio (`langgraph dev`)** side by side so you can test the API like a client AND watch every LangGraph node, state update, and LangSmith trace visually in real time.

---

## 1. Architecture of Your Two Local Dev Servers

| Tool | Command | Port | What It Shows | Entrypoint |
|---|---|---|---|---|
| **FastAPI + Swagger UI** | `uv run dev` | `8000` | Production HTTP endpoints (`/v1/agent/run`, `/v1/agent/tools`, `/v1/agent/graph`, `/docs`) | [main.py](file:///d:/FDE_Training/week1/app/main.py) → [agents.py](file:///d:/FDE_Training/week1/app/api/v1/endpoints/agents.py) |
| **LangGraph Dev + Studio** | `uv run langgraph dev` | `2024` | Interactive graph visual debugger, live state per node, time-travel/replay | [langgraph.json](file:///d:/FDE_Training/week1/langgraph.json) → [studio.py](file:///d:/FDE_Training/week1/app/modules/agents/studio.py) |
| **LangSmith Dashboard** | Automatic via `.env` | Cloud | Full nested trace waterfall (`CustomerSupportAgent` → `llm_node` → `groq_chat_completion` → `tool_node` → `rag_search_knowledge`) | Project `FDE-Learning` at `https://smith.langchain.com` |

Because FastAPI runs on port **`8000`** and LangGraph Dev runs on port **`2024`**, they run **simultaneously with zero port conflicts** and share the same `.env`, PostgreSQL database, `RAGService`, and `tools.py`.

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
- **Prompt:** `Show me all orders for alice@example.com.`
- **What to watch:** `tool_node` calls `list_customer_orders`, returning both `ORD123` (`Shipped`) and `ORD-789` (`Processing`).

### Test 5 — Update Shipping Address (`update_shipping_address`)
- **Success prompt (`Processing` order):** `Update the shipping address for order ORD-789 to 500 Market St, San Francisco, CA 94105.` (`updated: true`)
- **Business-rule rejection prompt (`Shipped` order):** `Change the shipping address on ORD123 to 100 Broadway, NY.` (`updated: false` — already shipped)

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
