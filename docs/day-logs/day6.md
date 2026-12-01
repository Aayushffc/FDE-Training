# Day 6 — Daily Progress Log
**Date:** 24 November 2026  
**Track:** AI Engineering / Forward Deployed Engineer  
**Member:** Member B — AI Agents  
**Focus:** Agent Architecture & Design, Framework Comparison (LangGraph vs. LangChain vs. CrewAI), `AgentState` Schema, Integration Contracts, Success Metrics, Risk Register, and Module Scaffolding

---

## 1. Work Completed

### Phase 1 — Agent Design & Architecture Documentation
- Authored the comprehensive **AI Agent Design Document** in `agent/docs/agent-design.md` and **Architecture Document** in `agent/docs/architecture.md`:
  - Defined Member B's orchestration scope (stateful LangGraph workflow, tool adapter boundary, bounded execution, error recovery, human-in-the-loop approval path, and observability) without duplicating Member A's RAG, Member C's MCP servers, or Member D's data pipelines.
  - Documented high-level system architecture, main graph workflow, approval workflow, and error-recovery flow using Mermaid diagrams.
  - Compared **LangGraph**, **LangChain (`AgentExecutor`)**, and **CrewAI** in Section 4.1, selecting **LangGraph (`StateGraph`)** for explicit cyclic control, deterministic loop bounds, and checkpoint/interrupt support.

### Phase 2 — State Schema & Integration Contracts
- Defined the shared `AgentState` (`TypedDict`) contract covering `task_id`, `user_request`, `provider`, `model`, `system_prompt`, `messages`, `tool_calls`, `tool_results`, `tool_call_count`, `max_tool_calls`, `execution_status`, `errors`, `final_result`, `prompt_tokens`, `completion_tokens`, and `trace`.
- Defined initial integration contracts (input schema, output schema, error/timeout behavior) across:
  - FastAPI (`POST /v1/chat/tools` via `AgentChatRequest` / `AgentChatResponse`)
  - Structured Lookup (`get_order_status` via `OrderStatusArgs` / `OrderDetails`)
  - Member A — RAG (`search_knowledge` via `SearchKnowledgeArgs` -> `RAGRequest` / `RAGResponse`)
  - Member C — MCP Tools (planned external operational tools)
  - Member D — Data Interface (planned customer/operational record access)
- Categorized actions by safety tier (**Read-Only**, **Low-Risk**, **Consequential**) and defined approval requirements for consequential actions.

### Phase 3 — Success Metrics, Risk Register & Implementation Plan
- Defined quantitative success metrics (end-to-end completion rate, 100% loop bounding, Pydantic argument validation accuracy, error recovery, RAG citation preservation, orchestration overhead latency, trace completeness).
- Created a 7-item **Risk Register (`R1`–`R7`)** covering infinite loops, `tool_call_id` correlation breaks, upstream RAG/MCP schema drift, prompt injection, provider rate limits/timeouts, unauthorized consequential actions, and DB session leaks.
- Documented the Day 7–12 core agent implementation plan.

### Phase 4 — LangGraph Module Scaffolding & Dependency Installation
- Installed `langgraph` (`1.2.24`) in `pyproject.toml` / `uv.lock`.
- Created the LangGraph module structure under `app/modules/agents/`:
  - `app/modules/agents/config.py`
  - `app/modules/agents/state.py`
  - `app/modules/agents/nodes.py`
  - `app/modules/agents/graph.py`
  - `app/modules/agents/adapters/retrieval_adapter.py`
  - `app/modules/agents/tools/`

---

## 2. Technical Decisions & Findings

- **LangGraph Over Legacy `AgentExecutor` & CrewAI:** A single customer-support/operations agent requires deterministic loop bounds, `tool_call_id` preservation, and future approval pauses—not multi-agent role-play overhead or an opaque loop wrapper.
- **Adapter Isolation:** Wrapping Member A's RAG and Member C's future MCP tools behind thin adapters (`adapters/`) ensures internal retrieval or tool refactors cannot break graph orchestration.
- **Safety Boundary:** Execution limits (`max_tool_calls`, `max_graph_steps`, `tool_timeout_seconds`) must be enforced centrally by the graph and never delegated solely to LLM prompts.

---

## 3. Deliverables Produced

- `agent/docs/agent-design.md` (Design doc, framework comparison, contracts, metrics, risk register, 7-day plan)
- `agent/docs/architecture.md` (Architecture diagrams, workflow design, codebase module mapping)
- `app/modules/agents/` LangGraph directory layout and dependency setup (`langgraph>=1.2.24`)
