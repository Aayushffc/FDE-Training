# Day 8 — Daily Progress Log
**Date:** 26 November 2026  
**Track:** AI Engineering / Forward Deployed Engineer  
**Member:** Member B — AI Agents  
**Focus:** End-to-End Agent Workflow Verification, Live Customer-Support Demos (Order Lookup + RAG Knowledge Retrieval), Grounding/Citation Checks, Metrics Capture, and Demo Documentation

---

## 1. Work Completed

### Phase 1 — End-to-End Customer-Support Scenarios
- Verified the end-to-end LangGraph workflow live via `POST /v1/agent/run` (`groq`, model `openai/gpt-oss-120b`) across both core support scenarios:
  1. **Demo 1 — Order Support (`"Where is my order ORD123?"`):**
     - Graph routed `START -> llm_node -> tool_node (get_order_status) -> llm_node -> END`.
     - Returned structured shipping status (`Shipped`, FedEx `FX-992817203`, ETA `2026-11-20`, items, `$159.99 USD`) with `execution_status="completed"`.
  2. **Demo 2 — Knowledge-Base Support (`"How do I unlock a locked account?"`):**
     - Graph routed `START -> llm_node -> tool_node (search_knowledge) -> llm_node -> END`.
     - Executed hybrid RAG + reranking against PostgreSQL `document_chunks` via `RetrievalAdapter` and returned a 4-step grounded answer citing `【Source 1】`, `【Source 2】`, `【Source 4】`, and `【Source 5】`.

### Phase 2 — Grounding, Citation & Metrics Verification
- Verified that all cited source tags (`Source 1`, `Source 2`, `Source 4`, `Source 5`) in Demo 2 map directly to chunks in `tool_calls[0].result.sources`, with `is_grounded=true` and zero fabricated policies.
- Captured repeatable execution metrics across both live runs:
  - **Demo 1:** `execution_latency_ms = 0.05 ms`, `total_latency_ms = 2293.08 ms`, `estimated_cost_usd = $0.000279`, `execution_status = "completed"`.
  - **Demo 2:** `execution_latency_ms = 4065.04 ms`, `total_latency_ms = 6459.88 ms`, `estimated_cost_usd = $0.00068295`, `execution_status = "completed"`.

### Phase 3 — Demo Script & Limitations Documentation
- Created the 5-step **Day 8 Demo Script & Known Limitations** guide in `agent/docs/demo-script.md` documenting inputs, expected routing, expected tool outputs, captured responses, metrics, known limitations, and Day 9–12 next steps.

---

## 2. Known Limitations & Day 9 Fix Plan

- **Mock Data Boundary:** `get_order_status` uses in-memory `MOCK_ORDERS` without authenticated customer-ownership scoping.
- **Provider Scope:** Tool calling supports `groq` and `openai` only (`anthropic` returns HTTP `400`).
- **Dual-LLM RAG Overhead:** `RAGService.generate_rag_answer()` synthesizes an internal `answer` before `llm_node` writes `reply`, adding ~4s latency; chunk-only retrieval is noted for later optimization.
- **Next Milestone (Day 9 — Hardening):** Add human approval gating (`interrupt()`), workflow checkpointing & persistent audit logs, bounded retry/recovery routing, background worker queue with retries & dead-letter handling (Redis/SQS), and HTTPX API contract tests.

---

## 3. Verification Summary

- **Automated Tests (`pytest -q`):** `175 passed, 3 deselected` (including `tests/unit/test_agent_graph.py`, `tests/unit/test_agent_tools.py`, and `tests/api/test_chat.py`).
- **Live API Demos:** Both Demo 1 (`get_order_status`) and Demo 2 (`search_knowledge`) verified end-to-end on `POST /v1/agent/run`.
