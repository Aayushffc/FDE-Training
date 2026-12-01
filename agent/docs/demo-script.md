# Day 8 — Agent End-to-End Demo Script & Known Limitations

**Sprint:** Day 8 — Mid-Sprint Demo (Demo 2)  
**Endpoint:** `POST /v1/agent/run` (Discovery: `GET /v1/agent/tools`)  
**Model / Provider:** `groq` (`openai/gpt-oss-120b`)  
**Graph:** `START -> llm_node -> should_continue -> tool_node -> llm_node -> END`

---

## 1. Five-Step Live Demo Script

1. **Inspect Registered Tools (`GET /v1/agent/tools`):** Show both declared tool contracts (`get_order_status` and `search_knowledge`) exposed from `AVAILABLE_TOOLS` in `app/modules/agents/tools.py`.
2. **Run Demo 1 (`POST /v1/agent/run` — Structured Lookup):** Ask `"Where is my order ORD123?"` and highlight the `tool_call_id` correlation, `get_order_status` execution (`0.05 ms`), and `"execution_status": "completed"`.
3. **Run Demo 2 (`POST /v1/agent/run` — Knowledge Base RAG):** Ask `"How do I unlock a locked account?"` and show the agent routing to `search_knowledge` (hybrid retrieval + reranker over PostgreSQL `document_chunks`), returning grounded `[Source N]` citations.
4. **Verify Grounding & Metrics:** Confirm `"is_grounded": true`, check that citations match retrieved sources (`Source 1`, `Source 2`, `Source 4`, `Source 5`) without invented policies, and inspect latency + USD cost.
5. **Show Guardrails & Next Milestone:** Summarize automated safety tests (`max_tool_calls`, `tool_timeout_seconds`, sanitized tool errors, `GraphRecursionError`) and Day 9 hardening targets (human approval gate, checkpointing/memory, audit persistence, background worker queue).

---

## 2. Demo Scenario 1 — Customer Order Support

| Item | Details |
|---|---|
| **Request (`POST /v1/agent/run`)** | `{"message": "Where is my order ORD123?", "provider": "groq"}` |
| **Expected Orchestration** | `User request -> llm_node -> get_order_status -> tool result -> llm_node -> final response` |
| **Expected Tool & Args** | `get_order_status` with `{"order_id": "ORD123"}` (validated by `OrderStatusArgs`) |
| **Expected Tool Result** | `status="Shipped"`, `carrier="FedEx"`, `tracking_number="FX-992817203"`, `estimated_delivery="2026-11-20"`, items + `$159.99` |
| **Captured Final Response** | Formatted summary citing FedEx tracking `FX-992817203`, estimated delivery `2026-11-20`, items (`Ergonomic Mechanical Keyboard`, `Braided USB-C Cable`), and total `$159.99 USD` |

### Captured Execution Metrics (Verified Live Run)
- **`execution_status`:** `completed`
- **`tool_call_id`:** `fc_5931d957-972f-44a1-95d3-27ea3f41e5c1`
- **`execution_latency_ms` (`get_order_status`):** `0.05 ms`
- **`total_latency_ms`:** `2293.08 ms`
- **`estimated_cost_usd`:** `$0.000279`

---

## 3. Demo Scenario 2 — Knowledge-Base Support (RAG)

| Item | Details |
|---|---|
| **Request (`POST /v1/agent/run`)** | `{"message": "How do I unlock a locked account?", "provider": "groq"}` |
| **Expected Orchestration** | `User request -> llm_node -> search_knowledge -> RAGService -> tool result -> llm_node -> grounded response` |
| **Expected Tool & Args** | `search_knowledge` with `{"query": "reset password locked account how to unlock", "strategy": "hybrid", "top_k": 5}` |
| **Expected Tool Result** | Grounded RAG payload (`is_grounded=true`) with retrieved chunks and citations `["Source 2", "Source 5", "Source 1", "Source 4"]` |
| **Captured Final Response** | 4-step grounded instructions (30-min email unlock link `【Source 2】`, Tier 2 OTP/security verification `【Source 5】`, 12+ char / last-6 password rules `【Source 1】【Source 4】`, supervisor manual review after 3 lockouts in 24h `【Source 5】`) |

### Grounding & Citation Verification
- **`is_grounded`:** `true`
- **Cited Sources in `reply`:** `Source 1`, `Source 2`, `Source 4`, `Source 5` — every factual claim traces directly to the returned `sources` chunks in `tool_calls[0].result.sources`.
- **No Fabricated Policy:** No unretrieved phone numbers, URLs, or ungrounded SLA promises were invented (`reply` offers to provide the phone number only if needed without fabricating one).

### Captured Execution Metrics (Verified Live Run)
- **`execution_status`:** `completed`
- **`tool_call_id`:** `fc_cbe2a53f-630f-49fb-ad56-2b22fa3084ad`
- **`execution_latency_ms` (`search_knowledge`):** `4065.04 ms`
- **`total_latency_ms`:** `6459.88 ms`
- **`estimated_cost_usd`:** `$0.00068295`

---

## 4. Combined Multi-Tool Scenario (Verified in Automated Suite)

- **Test:** `test_graph_multi_tool_order_and_rag_customer_support_demo` in `tests/unit/test_agent_graph.py`
- **Flow:** `"My order ORD123 keyboard arrived damaged. Can I replace it?"` → Turn 1 calls `get_order_status` (`call_1`) → Turn 2 calls `search_knowledge` (`call_2`) → Turn 3 synthesizes order state + grounded replacement policy (`[Source 1]`).

---

## 5. Known Limitations & Next Steps (Days 9–12)

### Current Limitations
1. **Mock Order Data (`MOCK_ORDERS`):** `get_order_status` reads an in-memory mock dictionary without customer/account authentication scoping.
2. **Provider Scope:** Tool calling in `AgentToolService` is restricted to `groq` and `openai` (`AgentConfig.supported_providers`); `anthropic` raises HTTP `400`.
3. **Dual-LLM Latency on RAG Tool:** `search_knowledge` invokes `RAGService.generate_rag_answer()` (which calls an LLM internally) before `llm_node` synthesizes the final reply (~4.06s tool time + ~2.4s agent synthesis), and `AgentChatResponse.tool_calls` echoes the full tool `result` for observability.
4. **No Persistence / Checkpointer Yet:** `workflow.compile()` runs statelessly per request; `AgentState.trace` is returned in memory by `execute_agent_graph()` and not persisted to PostgreSQL.
5. **No Approval Gate or MCP Yet:** Consequential write tools (refunds, cancellations), human approval interrupts, background worker queues, and Member C's MCP tools are not yet wired.

### Planned Next Steps
- **Day 9 (Hardening):** Add human approval workflow (`interrupt()` / `Command(resume=...)` for consequential actions), LangGraph checkpointer + persistent audit log, bounded retry/recovery routing, background job path with retries and dead-letter queue (Redis/SQS), and HTTPX/contract tests.
- **Day 10 (v1 Demo & Break-It):** Run adversarial prompt-injection/failure tests and finalize API/tool contracts with Members A & C.
- **Days 11–12 (Capstone Integration & AWS):** Wire Member C's MCP tools and Member D's scoped customer data interface, containerize with Docker Compose, enforce request auth + least-privilege tool permissions, and deploy to AWS.
