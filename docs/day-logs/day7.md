# Day 7 — Daily Progress Log
**Date:** 25 November 2026  
**Track:** AI Engineering / Forward Deployed Engineer  
**Member:** Member B — AI Agents  
**Focus:** Core LangGraph Implementation (`StateGraph` Tool-Calling Loop), RAG Tool Integration (`RetrievalAdapter`), Loop Bounds, Error Sanitization, FastAPI Wiring, and Automated Graph Tests

---

## 1. Work Completed

### Phase 1 — LangGraph Configuration, State & Graph Loop
- Implemented `AgentConfig` in `app/modules/agents/config.py` (`max_tool_calls=5`, `max_graph_steps=12`, `max_history_messages=20`, `tool_timeout_seconds=15.0`, `supported_providers=("groq", "openai")`, and RAG defaults).
- Implemented `AgentState` (`TypedDict`) and `create_initial_state()` in `app/modules/agents/state.py` to preserve `messages`, `tool_calls`, `tool_results`, `tool_call_count`, `execution_status`, `errors`, `final_result`, token counts, and node-level `trace`.
- Implemented graph nodes and routing in `app/modules/agents/nodes.py` and compiled the `StateGraph` in `app/modules/agents/graph.py`:
  - `START -> llm_node -> should_continue -> (tool_node -> llm_node | limit_reached_node -> END | END)`
  - Extracted single-turn LLM reasoning (`make_llm_node`) without an embedded loop, bounded task message history via `_trim_task_messages()` without splitting assistant `tool_calls` from `role="tool"` responses, and added defensive validation in `normalize_openai_chat_completion()` supporting both SDK objects and dict-shaped responses.
  - Built async `tool_node` (`make_tool_node`) calling `dispatch_tool_call_async()` with `asyncio.wait_for(..., timeout=cfg.tool_timeout_seconds)`, mid-batch `max_tool_calls` enforcement, and `tool_call_id` correlation on `tool_results` and tool messages.
  - Added `limit_reached_node` for safe termination with a non-duplicated user-facing assistant fallback message, and caught `GraphRecursionError` in `run_agent_graph()`.

### Phase 2 — Existing Tool Preservation & RAG Tool Integration
- Preserved the existing `get_order_status` implementation (`MOCK_ORDERS`, `ORDER_STATUS_TOOL_SCHEMA`, `OrderStatusArgs`, `execute_get_order_status`) in `app/modules/agents/tools.py` and `app/modules/agents/schemas.py`.
- Implemented `RetrievalAdapter` in `app/modules/agents/adapters/retrieval_adapter.py` wrapping the existing `RAGService` (`app/services/rag_service.py`) without duplicating retrieval logic:
  - Offloads blocking DB/embedding work via `asyncio.to_thread()` inside `asearch_knowledge()`.
  - Opens and closes its database session per call in `try...finally`.
  - Normalizes `RAGResponse` into strictly JSON-serializable primitives (`query`, `answer`, `is_grounded`, `citations`, `retrieval_strategy`, `sources`).
- Registered `search_knowledge` (`SearchKnowledgeArgs` + `SEARCH_KNOWLEDGE_TOOL_SCHEMA`) in `AVAILABLE_TOOLS`, sharing single-pass argument parsing (`parse_raw_arguments`) and Pydantic validation (`_validate_tool_args`).
- Added `tool_call_id: str` to `ToolCallRecord` and `execution_status: str` to `AgentChatResponse` in `app/modules/agents/schemas.py`.

### Phase 3 — FastAPI Service Wiring & Reliability Hardening
- Refactored `AgentToolService` in `app/modules/agents/service.py` to replace the legacy 2-step `_execute_tool_loop` with `_create_single_turn_caller()` + `run_agent_graph()`, exposed via `POST /v1/agent/run` and `GET /v1/agent/tools` (in `app/api/v1/endpoints/agents.py`) and exposing `execute_agent_graph()` for full state/trace inspection.
- Sanitized tool failures returned to the LLM (`INVALID_TOOL_ARGUMENTS`, `TOOL_TIMEOUT`, `UNKNOWN_TOOL`, `TOOL_EXECUTION_FAILED`, `TOOL_CALL_LIMIT_REACHED`) while logging detailed diagnostics server-side.
- Updated `agent/docs/architecture.md` (Sections 5.3 & 6.4) and authored `docs/study/langgraph-and-langchain-agent-guide.md`.

---

## 2. Technical Decisions & Findings

- **JSON-Serializable State Over SDK Objects:** Storing plain OpenAI-compatible dicts in `AgentState["messages"]` keeps the state checkpoint-ready and directly usable by both `AsyncGroq` and `AsyncOpenAI`.
- **Every `tool_call_id` Needs a Matching Response:** Even when a tool fails validation, times out, or is skipped mid-batch due to `max_tool_calls`, `tool_node` appends a `role="tool"` message with the exact `tool_call_id` so the next LLM turn never fails API schema validation.
- **Dual-LLM Latency Observation on `search_knowledge`:** Because `RAGService.generate_rag_answer()` runs its own LLM synthesis step inside the tool before `llm_node` synthesizes the final reply, RAG queries incur two LLM calls (~4.06s tool latency + ~2.4s agent synthesis in live testing). Returning raw reranked chunks instead is a clean Day 13 optimization target.

---

## 3. Testing and Live Endpoint Verification

- **Automated Test Suite (`pytest -q`):**
  - **175 passed, 3 deselected (`@pytest.mark.live`)** across all unit, integration, and API tests, including:
    - `tests/unit/test_agent_graph.py` (19 tests: SDK/dict response normalization, malformed payload handling, history trimming, direct reply, `get_order_status` loop + trace, combined `get_order_status` + `search_knowledge` workflow, `max_tool_calls`, mid-batch capping, sanitized tool errors, tool timeout, `GraphRecursionError`, and `AgentToolService` status/provider checks).
    - `tests/unit/test_agent_tools.py` (13 tests covering `get_order_status` and `search_knowledge` validation/dispatch).
- **Live `/v1/agent/run` Smoke Checks (`groq`, `openai/gpt-oss-120b`):**
  - **Order status (`ORD123`):** `get_order_status` executed in `0.05 ms`, `execution_status="completed"`, total latency `2293.08 ms`, cost `$0.000279`.
  - **Account unlock policy:** `search_knowledge` (`strategy="hybrid"`, `top_k=5`) executed in `4065.04 ms`, `is_grounded=true`, citations `["Source 2", "Source 5", "Source 1", "Source 4"]`, `execution_status="completed"`, total latency `6459.88 ms`, cost `$0.00068295`.
