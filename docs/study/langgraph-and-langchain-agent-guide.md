# LangGraph & LangChain Agent Engineering Guide (Codebase Deep Dive)

**Sprint:** AI Engineering / Forward Deployed Engineer (FDE) — Week 1+ (Days 6–12)  
**Companion Docs:** [langchain-teach-back-guide.md](file:///d:/FDE_Training/week1/docs/study/langchain-teach-back-guide.md) | [studio-and-swagger-guide.md](file:///d:/FDE_Training/week1/agent/docs/studio-and-swagger-guide.md) | [agent-api.md](file:///d:/FDE_Training/week1/agent/docs/agent-api.md)  
**Codebase Scope:** [app/modules/agents/](file:///d:/FDE_Training/week1/app/modules/agents) & [tests/unit/test_agent_graph.py](file:///d:/FDE_Training/week1/tests/unit/test_agent_graph.py)

---

## 1. Forget the Buzzwords: What Problem Does LangGraph Actually Solve?

Imagine a customer asks:
> *"My order ORD123 arrived damaged. Check my order status and tell me the replacement policy."*

A normal LLM call (`POST /v1/chat`) can only guess—it cannot check orders or search your database.

Before LangGraph, our old `AgentToolService._execute_tool_loop` in `service.py` was a **hardcoded 2-step script**:
1. Call the LLM once.
2. If it asks for a tool, run the tool and call the LLM a second time. **Stop.**

Why that breaks down:
- What if the LLM needs **two rounds** of tools (first `get_order_status`, see it was delivered, *then* `search_knowledge` for return rules)? A 2-step script cannot loop back.
- What if the LLM keeps asking for tools forever? You need a **hard cap** (`max_tool_calls`).
- What if later you want to **pause** before issuing a refund and ask a human for approval? A plain `while` loop in Python loses everything if the HTTP request ends.

### The Whiteboard Analogy (How LangGraph Thinks)

Think of LangGraph as an **office workflow with one shared whiteboard (`AgentState`)**:
1. **State (`AgentState`) = The Whiteboard:** Every worker reads from this single whiteboard and writes their updates onto it.
2. **Nodes (`llm_node`, `tool_node`, `limit_reached_node`) = The Workers:** Each worker does **one job**, writes only the fields they changed back onto the whiteboard, and steps aside.
3. **Edges (`add_edge`, `add_conditional_edges`) = The Traffic Rules:** After a worker finishes, a traffic rule looks at the whiteboard and decides which worker goes next—or sends the whiteboard to `END`.

Here is the **exact Mermaid diagram** generated directly from our compiled graph (`GET /v1/agent/graph` / `compiled.get_graph().draw_mermaid()`):

```mermaid
graph TD
    __start__([__start__]) --> llm_node(llm_node)
    llm_node -.-> __end__([__end__])
    llm_node -. limit_reached .-> limit_reached_node(limit_reached_node)
    llm_node -.-> tool_node(tool_node)
    tool_node --> llm_node
    limit_reached_node --> __end__
```

- Solid arrows (`-->`) are **fixed edges** (`tool_node` ALWAYS goes back to `llm_node`; `limit_reached_node` ALWAYS goes to `__end__`).
- Dashed arrows (`-.->`) are **conditional edges** decided by `should_continue(state)`.

---

## 2. LangChain vs. LangGraph vs. What We Actually Installed

| Library | Role | What We Actually Use From It |
|---|---|---|
| **`langgraph` (`1.2.24`)** | Stateful cyclic graph engine | `StateGraph`, `START`, `END`, `GraphRecursionError`, `compiled.ainvoke()`, `draw_mermaid()` |
| **`langgraph-cli[inmem]` (`0.4.44`)** | Local visual studio & dev server | `langgraph validate`, `langgraph dev` + [langgraph.json](file:///d:/FDE_Training/week1/langgraph.json) |
| **`langsmith` (`0.16.2`)** | Observability & trace waterfall | Automatic tracing of `StateGraph` + `@traceable` on LLM, tool dispatch, and RAG retriever |
| **`langchain-core` (transitive)** | Standard interfaces (`Runnable`, `BaseMessage`) | We keep plain Python dicts + `AsyncGroq`/`AsyncOpenAI` + Pydantic + `RAGService` so we stay 100% Clean Architecture & JSON-serializable |

---

## 3. Watch the Whiteboard (`AgentState`) Change Step by Step

This is the single best way to understand LangGraph: **ignore the Python boilerplate for 2 minutes and watch what happens to the dictionary (`AgentState`) on every hop** for `"Where is my order ORD123?"`.

### Step 0 — Before the Graph Starts (`create_initial_state` in [state.py](file:///d:/FDE_Training/week1/app/modules/agents/state.py))
`AgentToolService` (or `prepare_studio_state` in Studio) writes the starting values onto the whiteboard:
```json
{
  "task_id": "a1b2...",
  "user_request": "Where is my order ORD123?",
  "provider": "groq",
  "messages": [
    {"role": "system", "content": "You are a helpful customer-support agent..."},
    {"role": "user", "content": "Where is my order ORD123?"}
  ],
  "tool_calls": [],
  "tool_results": [],
  "tool_call_count": 0,
  "max_tool_calls": 5,
  "execution_status": "running",
  "errors": [],
  "final_result": null,
  "trace": []
}
```

### Step 1 — `llm_node` Runs (Turn 1) ([nodes.py](file:///d:/FDE_Training/week1/app/modules/agents/nodes.py))
`llm_node` reads `state["messages"]`, sends them **once** to Groq with `AVAILABLE_TOOLS` (`get_order_status`, `search_knowledge`). Groq replies: *"Call `get_order_status` with `{"order_id": "ORD123"}`, ID=`fc_5931...`"*.

`llm_node` returns **only the keys it updated**:
```json
{
  "messages": [
    "...",
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "fc_5931...",
          "type": "function",
          "function": {"name": "get_order_status", "arguments": "{\"order_id\": \"ORD123\"}"}
        }
      ]
    }
  ],
  "tool_calls": [
    {"id": "fc_5931...", "name": "get_order_status", "arguments": "{\"order_id\": \"ORD123\"}"}
  ],
  "execution_status": "running",
  "prompt_tokens": 180,
  "completion_tokens": 25
}
```
Notice `llm_node` did **not** run the tool! It only wrote the request onto the whiteboard.

### Step 2 — `should_continue` Routes ([nodes.py](file:///d:/FDE_Training/week1/app/modules/agents/nodes.py))
LangGraph runs `should_continue(state)`:
1. Is `execution_status == "failed"`? No.
2. Is `state["tool_calls"]` empty? No (`fc_5931...` is waiting!).
3. Is `tool_call_count (0) >= max_tool_calls (5)`? No.
→ Returns **`"tool_node"`**.

### Step 3 — `tool_node` Runs ([nodes.py](file:///d:/FDE_Training/week1/app/modules/agents/nodes.py) + [tools/](file:///d:/FDE_Training/week1/app/modules/agents/tools))
`tool_node` loops through `state["tool_calls"]`, parses arguments, validates `OrderStatusArgs` with Pydantic, runs `get_order_status("ORD123")` under `asyncio.wait_for(..., timeout=15.0)`, and updates the whiteboard:
```json
{
  "messages": [
    "...",
    {"role": "assistant", "tool_calls": ["..."]},
    {
      "role": "tool",
      "tool_call_id": "fc_5931...",
      "content": "{\"order_id\": \"ORD123\", \"status\": \"Shipped\", \"carrier\": \"FedEx\", ...}"
    }
  ],
  "tool_calls": [],
  "tool_results": [
    {
      "tool_call_id": "fc_5931...",
      "tool_name": "get_order_status",
      "arguments": {"order_id": "ORD123"},
      "result": {"order_id": "ORD123", "status": "Shipped", "carrier": "FedEx", "...": "..."},
      "execution_latency_ms": 0.05
    }
  ],
  "tool_call_count": 1
}
```
Look at two crucial things `tool_node` did:
1. It cleared `tool_calls` back to `[]` so stale requests aren't re-run.
2. It wrote a `"role": "tool"` message with **`"tool_call_id": "fc_5931..."`** matching the assistant's request ID.

### Step 4 — Fixed Edge `tool_node -> llm_node` (Turn 2)
Now `llm_node` runs again. This time `state["messages"]` ends with the `"role": "tool"` result from FedEx. Groq reads it and replies with normal English (no `tool_calls`).

`llm_node` writes:
```json
{
  "messages": ["...", {"role": "assistant", "content": "Order ORD123 is Shipped via FedEx..."}],
  "tool_calls": [],
  "execution_status": "completed",
  "final_result": "Order ORD123 is Shipped via FedEx..."
}
```

### Step 5 — `should_continue` Finishes
`should_continue(state)` sees `state["tool_calls"]` is empty → returns **`END`**. Graph finishes, and `AgentToolService` returns `AgentChatResponse`!

---

## 4. Every File We Built & How They Connect

| File | One-Line Purpose | Key Details |
|---|---|---|
| [config.py](file:///d:/FDE_Training/week1/app/modules/agents/config.py) | Central guardrails & defaults | `max_tool_calls=5`, `max_graph_steps=12`, `max_history_messages=20`, `tool_timeout_seconds=15.0`, `supported_providers=("groq", "openai")` |
| [state.py](file:///d:/FDE_Training/week1/app/modules/agents/state.py) | Whiteboard definition | `AgentState` (`TypedDict`) + `create_initial_state()` |
| [schemas.py](file:///d:/FDE_Training/week1/app/modules/agents/schemas.py) | Pydantic contracts | `OrderStatusArgs`, `SearchKnowledgeArgs`, `ToolCallRecord` (with `tool_call_id`), `AgentChatRequest`, `AgentChatResponse` |
| [tools/](file:///d:/FDE_Training/week1/app/modules/agents/tools) | Modular tool package (`base.py`, `order_store.py`, `registry.py`, and 1 file per tool) | `AVAILABLE_TOOLS`, `parse_raw_arguments()`, `dispatch_tool_call_async()` (`@traceable`) |
| [retrieval_adapter.py](file:///d:/FDE_Training/week1/app/modules/agents/adapters/retrieval_adapter.py) | Non-blocking RAG bridge | Wraps `RAGService` using `asyncio.to_thread()` + per-call DB session + JSON-safe output (`@traceable`) |
| [nodes.py](file:///d:/FDE_Training/week1/app/modules/agents/nodes.py) | The graph workers & router | `make_llm_node` (with `_trim_task_messages` & defensive normalizer), async `make_tool_node` (sanitized errors + timeout), `limit_reached_node`, `should_continue` |
| [graph.py](file:///d:/FDE_Training/week1/app/modules/agents/graph.py) | Graph wiring & runner | `build_agent_graph()`, `run_agent_graph()` (catches `GraphRecursionError`), `get_agent_graph_mermaid()` |
| [service.py](file:///d:/FDE_Training/week1/app/modules/agents/service.py) | FastAPI bridge | `AgentToolService` creates single-turn `call_llm` (`@traceable`), invokes `run_agent_graph()`, logs cost/status |
| [studio.py](file:///d:/FDE_Training/week1/app/modules/agents/studio.py) | LangGraph Studio entrypoint | Exports `graph` with `StudioInput` + `prepare_studio_state` node for `langgraph dev` |
| [agents.py](file:///d:/FDE_Training/week1/app/api/v1/endpoints/agents.py) | HTTP routes | `POST /v1/agent/run`, `GET /v1/agent/tools`, `GET /v1/agent/graph` |

### Why `studio.py` Exists Alongside `graph.py`
- FastAPI (`POST /v1/agent/run`) builds full initial state first via `AgentToolService` and passes a `llm_caller` bound to the user's chosen `provider` (`"groq"` or `"openai"`).
- **LangGraph Studio (`langgraph dev`)** imports a module-level compiled `graph` directly from `langgraph.json` (`./app/modules/agents/studio.py:graph`) and only sends partial input (`{"messages": [...]}` in Chat mode, or `{"user_request": "..."}` in Graph mode).
- `studio.py` adds one small `prepare_state` node in front of our **exact same** `llm_node`, `tool_node`, `limit_reached_node`, and `should_continue`—so stepping through Studio teaches you the exact same graph that runs in FastAPI!

---

## 5. Visualizing Everything in LangGraph Studio & LangSmith

See [studio-and-swagger-guide.md](file:///d:/FDE_Training/week1/agent/docs/studio-and-swagger-guide.md) for the full side-by-side commands. In short:

1. **LangGraph Studio (`uv run langgraph dev`):**
   - Shows the live graph diagram on the right, lets you click any run and step through **`prepare_state` → `llm_node` → `tool_node` → `llm_node`**, and inspect `AgentState` at every single step.
2. **LangSmith (`https://smith.langchain.com` → project `FDE-Learning`):**
   - When `.env` has `LANGCHAIN_TRACING_V2=true`, every run from **either** `POST /v1/agent/run` or Studio records a waterfall trace:
     - `CustomerSupportAgent` (root run)
     - `llm_node` → `groq_chat_completion` (exact messages & tools sent, tokens, latency)
     - `should_continue` (branch taken)
     - `tool_node` → `dispatch_tool_call` → `rag_search_knowledge` (if RAG ran)
     - `llm_node` (reads tool result → produces final reply)

---

## 6. Five Golden Rules & What Comes Next (Days 9–12)

### Five Invariants Built Into Our Graph
1. **Never trust the LLM to stop looping:** `should_continue` + `tool_node` enforce `max_tool_calls=5`, and `compiled.ainvoke` enforces `recursion_limit=12`.
2. **Every `tool_call_id` gets a `role="tool"` reply:** Even on invalid JSON, timeout, or mid-batch limit cap, `tool_node` appends a response with the matching `tool_call_id`.
3. **Never block the event loop:** Slow DB/RAG work runs inside `asyncio.to_thread()` from an `async def tool_node`.
4. **Never leak raw exceptions to the LLM:** Full tracebacks stay in server logs; the LLM only sees safe codes (`INVALID_TOOL_ARGUMENTS`, `TOOL_TIMEOUT`, `TOOL_EXECUTION_FAILED`).
5. **Keep messages bounded as atomic pairs:** `_trim_task_messages` never separates an `assistant` `tool_calls` message from its matching `tool` replies.

### Days 9–12 Roadmap (Same Whiteboard, New Nodes)
- **Checkpointing (`PostgresSaver`):** Saves the whiteboard after every node so conversations can pause and survive server restarts (`thread_id`).
- **Human Approval (`interrupt()` + `Command(resume=...)`):** Before consequential actions (`issue_refund`, `cancel_order`), a node pauses the whiteboard and waits for human approval before executing.
- **MCP Tools (Member C):** Register external MCP tools in `AVAILABLE_TOOLS` + `dispatch_tool_call_async()`—the graph loop itself does not need to change.
