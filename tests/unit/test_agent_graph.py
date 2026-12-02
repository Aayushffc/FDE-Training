import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langgraph.checkpoint.memory import MemorySaver

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.modules.agents.adapters.retrieval_adapter import RetrievalAdapter
from app.modules.agents.config import AgentConfig
from app.modules.agents.graph import (
    build_agent_graph,
    get_agent_task_snapshot,
    resume_agent_graph,
    run_agent_graph,
)
from app.modules.agents.nodes import (
    _trim_task_messages,
    _validate_approval_decision,
    make_tool_node,
    normalize_openai_chat_completion,
)
from app.modules.agents.schemas import AgentChatRequest
from app.modules.agents.service import AgentToolService
from app.modules.agents.studio import build_studio_graph
from app.schemas.rag import RAGResponse, RAGSourceItem


class TestResponseNormalizer:
    def test_normalizes_sdk_object_tool_calls(self) -> None:
        resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="call_obj_1",
                                function=SimpleNamespace(
                                    name="get_order_status",
                                    arguments='{"order_id": "ORD123"}',
                                ),
                            )
                        ],
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )
        out = normalize_openai_chat_completion(resp)
        assert out["tool_calls"] == [
            {
                "id": "call_obj_1",
                "name": "get_order_status",
                "arguments": '{"order_id": "ORD123"}',
            }
        ]

    def test_normalizes_dict_shaped_tool_calls(self) -> None:
        resp = SimpleNamespace(
            model="gpt-test",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            {
                                "id": "call_dict_123",
                                "function": {
                                    "name": "get_order_status",
                                    "arguments": '{"order_id": "ORD123"}',
                                },
                            }
                        ],
                    )
                )
            ],
            usage=None,
        )
        out = normalize_openai_chat_completion(resp)
        assert out["tool_calls"] == [
            {
                "id": "call_dict_123",
                "name": "get_order_status",
                "arguments": '{"order_id": "ORD123"}',
            }
        ]

    @pytest.mark.parametrize(
        "bad_response",
        [
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(message=None)]),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[{"function": {"name": "get_order_status", "arguments": "{}"}}],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[{"id": "c1", "function": {"name": "", "arguments": "{}"}}],
                        )
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[{"id": "c1", "function": {"name": "get_order_status"}}],
                        )
                    )
                ]
            ),
        ],
    )
    def test_malformed_provider_response_raises_value_error(self, bad_response) -> None:
        with pytest.raises(ValueError):
            normalize_openai_chat_completion(bad_response)


class TestMessageHistoryTrimming:
    def test_trim_keeps_system_user_and_atomic_tool_groups(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "{}"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2"}]},
            {"role": "tool", "tool_call_id": "c2", "content": "{}"},
        ]
        trimmed = _trim_task_messages(msgs, max_messages=4)
        assert trimmed[0]["role"] == "system"
        assert trimmed[1]["role"] == "user"
        assert [m.get("tool_call_id") or m["tool_calls"][0]["id"] for m in trimmed[2:]] == ["c2", "c2"]


class TestLangGraphAgentWorkflow:
    async def test_graph_direct_reply_without_tools(self) -> None:
        async def fake_llm(messages, tools):
            assert len(tools) == 6
            return {
                "model": "test-model",
                "content": "Hello! How can I help you today?",
                "tool_calls": [],
                "prompt_tokens": 12,
                "completion_tokens": 9,
            }

        state = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="Hi there",
            system_prompt="You are a helpful support agent.",
            provider="groq",
            model="test-model",
        )

        assert state["execution_status"] == "completed"
        assert state["final_result"] == "Hello! How can I help you today?"
        assert state["tool_call_count"] == 0
        assert state["tool_results"] == []
        assert state["errors"] == []
        assert state["messages"][-1] == {
            "role": "assistant",
            "content": "Hello! How can I help you today?",
        }

    async def test_graph_order_status_loop_preserves_tool_call_id_and_trace(self) -> None:
        observed_messages = []
        turn = {"count": 0}

        async def fake_llm(messages, tools):
            observed_messages.append(list(messages))
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_order_1",
                            "name": "get_order_status",
                            "arguments": '{"order_id": "ORD123"}',
                        }
                    ],
                    "prompt_tokens": 40,
                    "completion_tokens": 15,
                }
            return {
                "model": "test-model",
                "content": "Order ORD123 is Shipped via FedEx (FX-992817203).",
                "tool_calls": [],
                "prompt_tokens": 80,
                "completion_tokens": 20,
            }

        state = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="Where is my order ORD123?",
            system_prompt="You are a helpful support agent.",
            task_id="task-xyz",
        )

        assert turn["count"] == 2
        assert state["execution_status"] == "completed"
        assert state["tool_call_count"] == 1
        assert len(state["tool_results"]) == 1
        assert state["tool_results"][0]["tool_call_id"] == "call_order_1"
        assert state["tool_results"][0]["tool_name"] == "get_order_status"
        assert state["tool_results"][0]["result"]["status"] == "Shipped"
        assert state["final_result"] == "Order ORD123 is Shipped via FedEx (FX-992817203)."

        second_turn_msgs = observed_messages[1]
        assert second_turn_msgs[-2]["role"] == "assistant"
        assert second_turn_msgs[-2]["tool_calls"][0]["id"] == "call_order_1"
        assert second_turn_msgs[-1]["role"] == "tool"
        assert second_turn_msgs[-1]["tool_call_id"] == "call_order_1"

        for entry in state["trace"]:
            assert entry["task_id"] == "task-xyz"
            assert "timestamp" in entry
            assert "duration_ms" in entry
        assert [entry["node"] for entry in state["trace"]] == ["llm_node", "tool_node", "llm_node"]
        assert state["trace"][1]["tool_call_id"] == "call_order_1"

    async def test_graph_multi_tool_order_and_rag_customer_support_demo(self) -> None:
        mock_rag_service = MagicMock()
        mock_rag_service.ask.return_value = RAGResponse(
            question="damaged keyboard replacement policy",
            answer="Damaged items can be replaced within 30 days of delivery. [Source 1]",
            sources=[
                RAGSourceItem(
                    source_label="Source 1",
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    chunk_index=0,
                    content="Damaged items qualify for free replacement within 30 days.",
                    relevance_score=0.94,
                )
            ],
            retrieval_strategy="hybrid",
            reranked=True,
            is_grounded=True,
            citations=["Source 1"],
            total_sources_evaluated=1,
        )
        retrieval_adapter = RetrievalAdapter(rag_service=mock_rag_service)

        turn = {"count": 0}

        async def fake_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "get_order_status",
                            "arguments": {"order_id": "ORD123"},
                        }
                    ],
                    "prompt_tokens": 30,
                    "completion_tokens": 10,
                }
            if turn["count"] == 2:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "name": "search_knowledge",
                            "arguments": {
                                "query": "damaged keyboard replacement policy",
                                "top_k": 3,
                            },
                        }
                    ],
                    "prompt_tokens": 60,
                    "completion_tokens": 15,
                }
            return {
                "model": "test-model",
                "content": (
                    "Order ORD123 is Shipped via FedEx. Per our policy [Source 1], "
                    "damaged items qualify for a free replacement within 30 days."
                ),
                "tool_calls": [],
                "prompt_tokens": 90,
                "completion_tokens": 25,
            }

        state = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="My order ORD123 keyboard arrived damaged. Can I replace it?",
            system_prompt="You are a customer support agent.",
            retrieval_adapter=retrieval_adapter,
        )

        assert state["execution_status"] == "completed"
        assert state["tool_call_count"] == 2
        assert [r["tool_call_id"] for r in state["tool_results"]] == ["call_1", "call_2"]
        assert [r["tool_name"] for r in state["tool_results"]] == [
            "get_order_status",
            "search_knowledge",
        ]
        assert state["tool_results"][1]["result"]["is_grounded"] is True
        assert state["tool_results"][1]["result"]["citations"] == ["Source 1"]
        assert "Shipped via FedEx" in (state["final_result"] or "")

    async def test_graph_enforces_max_tool_call_limit_and_appends_assistant_message(self) -> None:
        async def looping_llm(messages, tools):
            return {
                "model": "test-model",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_loop_{len(messages)}",
                        "name": "get_order_status",
                        "arguments": '{"order_id": "ORD123"}',
                    }
                ],
                "prompt_tokens": 10,
                "completion_tokens": 5,
            }

        state = await run_agent_graph(
            llm_caller=looping_llm,
            user_request="Keep checking order ORD123 forever",
            system_prompt="Support agent",
            config=AgentConfig(max_tool_calls=2, max_graph_steps=12),
        )

        assert state["execution_status"] == "limit_reached"
        assert state["tool_call_count"] == 2
        assert len(state["errors"]) >= 1
        assert state["messages"][-1]["role"] == "assistant"
        assert state["messages"][-1]["content"] == state["final_result"]

    async def test_graph_batch_tool_calls_respects_remaining_limit_without_incomplete_messages(self) -> None:
        turn = {"count": 0}

        async def batch_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {"id": "batch_1", "name": "get_order_status", "arguments": '{"order_id": "ORD123"}'},
                        {"id": "batch_2", "name": "get_order_status", "arguments": '{"order_id": "ORD-456"}'},
                        {"id": "batch_3", "name": "get_order_status", "arguments": '{"order_id": "ORD-789"}'},
                    ],
                    "prompt_tokens": 20,
                    "completion_tokens": 15,
                }
            # Every requested tool call must have a matching tool response message
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            assert [m["tool_call_id"] for m in tool_msgs] == ["batch_1", "batch_2", "batch_3"]
            assert json.loads(tool_msgs[1]["content"])["code"] == "TOOL_CALL_LIMIT_REACHED"
            assert json.loads(tool_msgs[2]["content"])["code"] == "TOOL_CALL_LIMIT_REACHED"
            return {
                "model": "test-model",
                "content": "Checked ORD123; remaining lookups hit the limit.",
                "tool_calls": [],
                "prompt_tokens": 40,
                "completion_tokens": 10,
            }

        state = await run_agent_graph(
            llm_caller=batch_llm,
            user_request="Check 3 orders",
            system_prompt="Support agent",
            config=AgentConfig(max_tool_calls=1, max_graph_steps=12),
        )

        assert state["execution_status"] == "completed"
        assert state["tool_call_count"] == 1
        assert len(state["tool_results"]) == 1
        assert state["tool_results"][0]["tool_call_id"] == "batch_1"
        assert len(state["errors"]) == 2

    async def test_graph_sanitizes_validation_and_unexpected_tool_errors(self) -> None:
        turn = {"count": 0}

        async def fake_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_bad_json",
                            "name": "get_order_status",
                            "arguments": "{not-valid-json",
                        },
                        {
                            "id": "call_rag_boom",
                            "name": "search_knowledge",
                            "arguments": '{"query": "password reset"}',
                        },
                    ],
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                }

            err_1 = json.loads(messages[-2]["content"])
            err_2 = json.loads(messages[-1]["content"])
            assert err_1 == {
                "error": True,
                "code": "INVALID_TOOL_ARGUMENTS",
                "message": "Invalid arguments for 'get_order_status'. Please verify required parameters and try again.",
            }
            assert err_2 == {
                "error": True,
                "code": "RETRIEVAL_UNAVAILABLE",
                "message": "Knowledge base retrieval is currently unavailable.",
            }
            # Ensure sensitive DB URI / internal exception details are NOT leaked to the model
            assert "secret-db-host" not in messages[-1]["content"]
            return {
                "model": "test-model",
                "content": "Please provide a valid order ID; knowledge search is temporarily unavailable.",
                "tool_calls": [],
                "prompt_tokens": 40,
                "completion_tokens": 12,
            }

        mock_adapter = MagicMock(spec=RetrievalAdapter)
        mock_adapter.asearch_knowledge = AsyncMock(
            side_effect=RuntimeError("postgresql://admin:secret@secret-db-host:5432/prod failed")
        )

        state = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="Check my order and reset password",
            system_prompt="Support agent",
            retrieval_adapter=mock_adapter,
        )

        assert state["execution_status"] == "completed"
        assert len(state["errors"]) == 2

    async def test_graph_enforces_tool_timeout_seconds(self) -> None:
        turn = {"count": 0}

        async def slow_search(**kwargs):
            await asyncio.sleep(0.2)
            return {"answer": "late"}

        mock_adapter = MagicMock(spec=RetrievalAdapter)
        mock_adapter.asearch_knowledge = AsyncMock(side_effect=slow_search)

        async def fake_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_slow",
                            "name": "search_knowledge",
                            "arguments": '{"query": "refund policy"}',
                        }
                    ],
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                }
            payload = json.loads(messages[-1]["content"])
            assert payload["code"] == "TOOL_TIMEOUT"
            return {
                "model": "test-model",
                "content": "Knowledge search timed out. Please try again shortly.",
                "tool_calls": [],
                "prompt_tokens": 20,
                "completion_tokens": 10,
            }

        state = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="What is the refund policy?",
            system_prompt="Support agent",
            retrieval_adapter=mock_adapter,
            config=AgentConfig(tool_timeout_seconds=0.02),
        )

        assert state["execution_status"] == "completed"
        assert any("timed out" in err.lower() for err in state["errors"])

    async def test_graph_catches_recursion_limit_cleanly(self) -> None:
        async def looping_llm(messages, tools):
            return {
                "model": "test-model",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_rec_{len(messages)}",
                        "name": "get_order_status",
                        "arguments": '{"order_id": "ORD123"}',
                    }
                ],
                "prompt_tokens": 5,
                "completion_tokens": 5,
            }

        state = await run_agent_graph(
            llm_caller=looping_llm,
            user_request="Loop",
            system_prompt="Support",
            config=AgentConfig(max_tool_calls=10, max_graph_steps=3),
        )

        assert state["execution_status"] == "failed"
        assert any("max_graph_steps" in e for e in state["errors"])
        assert state["final_result"] is not None

    async def test_service_execute_agent_graph_and_chat_with_mocked_groq(
        self,
        mock_settings: Settings,
    ) -> None:
        tool_call = SimpleNamespace(
            id="call_svc_1",
            function=SimpleNamespace(
                name="get_order_status",
                arguments='{"order_id": "ORD-456"}',
            ),
        )
        first_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=15),
        )
        second_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[SimpleNamespace(message=SimpleNamespace(content="ORD-456 was delivered via UPS."))],
            usage=SimpleNamespace(prompt_tokens=90, completion_tokens=20),
        )

        mock_prompt_svc = MagicMock()
        mock_prompt_svc.get_system_prompt.return_value = "You are a support agent."

        service = AgentToolService(prompt_service=mock_prompt_svc)

        with patch("app.modules.agents.service.AsyncGroq") as mock_cls:
            inst = AsyncMock()
            mock_cls.return_value.__aenter__.return_value = inst
            inst.chat.completions.create.side_effect = [first_resp, second_resp]

            chat_resp = await service.execute_agent_chat(
                AgentChatRequest(message="Status of ORD-456?", provider="groq")
            )

        assert chat_resp.execution_status == "completed"
        assert chat_resp.reply == "ORD-456 was delivered via UPS."
        assert len(chat_resp.tool_calls) == 1
        assert chat_resp.tool_calls[0].tool_call_id == "call_svc_1"
        assert chat_resp.tool_calls[0].result["status"] == "Delivered"

    async def test_service_rejects_unsupported_agent_provider(
        self,
        mock_settings: Settings,
    ) -> None:
        mock_prompt_svc = MagicMock()
        mock_prompt_svc.get_system_prompt.return_value = "You are a support agent."
        service = AgentToolService(prompt_service=mock_prompt_svc)

        with pytest.raises(LLMProviderError) as exc_info:
            await service.execute_agent_chat(
                AgentChatRequest(message="Status of ORD123?", provider="anthropic")
            )
        assert exc_info.value.status_code == 400

    def test_graph_compiles_cleanly(self) -> None:
        async def noop_llm(messages, tools):
            return {"model": "m", "content": "ok", "tool_calls": [], "prompt_tokens": 0, "completion_tokens": 0}

        compiled = build_agent_graph(noop_llm)
        assert compiled is not None

    async def test_studio_graph_accepts_chat_messages_and_user_request(self) -> None:
        turn = {"count": 0}

        async def fake_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                assert messages[0]["role"] == "system"
                assert messages[1] == {"role": "user", "content": "Where is order ORD123?"}
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_studio_1",
                            "name": "get_order_status",
                            "arguments": '{"order_id": "ORD123"}',
                        }
                    ],
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                }
            return {
                "model": "test-model",
                "content": "ORD123 is Shipped via FedEx.",
                "tool_calls": [],
                "prompt_tokens": 20,
                "completion_tokens": 8,
            }

        studio_graph = build_studio_graph(llm_caller=fake_llm)
        with patch("app.modules.agents.studio._resolve_studio_system_prompt", return_value="Support prompt"):
            out = await studio_graph.ainvoke({"messages": [{"type": "human", "content": "Where is order ORD123?"}]})

        assert out["execution_status"] == "completed"
        assert out["tool_call_count"] == 1
        assert out["final_result"] == "ORD123 is Shipped via FedEx."

    async def test_studio_graph_appends_new_user_request_on_reused_thread(self) -> None:
        observed_messages = []
        turn = {"count": 0}

        async def fake_llm(messages, tools):
            observed_messages.append(list(messages))
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_studio_2",
                            "name": "get_order_status",
                            "arguments": '{"order_id": "ORD123"}',
                        }
                    ],
                    "prompt_tokens": 15,
                    "completion_tokens": 6,
                }
            return {
                "model": "test-model",
                "content": "ORD123 is Shipped via FedEx.",
                "tool_calls": [],
                "prompt_tokens": 25,
                "completion_tokens": 10,
            }

        studio_graph = build_studio_graph(llm_caller=fake_llm)
        prior_thread_state = {
            "user_request": "Where is order ORD123?",
            "messages": [
                {"role": "system", "content": "Support prompt"},
                {"role": "user", "content": "Hello. What can you help me with?"},
                {"role": "assistant", "content": "I can help with orders and policies."},
            ],
        }
        with patch("app.modules.agents.studio._resolve_studio_system_prompt", return_value="Support prompt"):
            out = await studio_graph.ainvoke(prior_thread_state)

        assert observed_messages[0][-1] == {"role": "user", "content": "Where is order ORD123?"}
        assert out["execution_status"] == "completed"
        assert out["tool_call_count"] == 1
        assert out["final_result"] == "ORD123 is Shipped via FedEx."

    async def test_studio_graph_chat_mode_updates_stale_user_request(self) -> None:
        async def fake_llm(messages, tools):
            assert messages[-1] == {"role": "user", "content": "Where is order ORD123?"}
            return {
                "model": "test-model",
                "content": "Checking ORD123.",
                "tool_calls": [],
                "prompt_tokens": 10,
                "completion_tokens": 5,
            }

        studio_graph = build_studio_graph(llm_caller=fake_llm)
        chat_mode_state = {
            "user_request": "Hello. What can you help me with?",
            "messages": [
                {"role": "system", "content": "Support prompt"},
                {"role": "user", "content": "Hello. What can you help me with?"},
                {"role": "assistant", "content": "I can help with orders and policies."},
                {"type": "human", "content": "Where is order ORD123?"},
            ],
        }
        with patch("app.modules.agents.studio._resolve_studio_system_prompt", return_value="Support prompt"):
            out = await studio_graph.ainvoke(chat_mode_state)

        assert out["user_request"] == "Where is order ORD123?"
        assert out["final_result"] == "Checking ORD123."

    async def test_graph_multi_tool_list_update_and_ticket_action_chain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.modules.agents.tools import MOCK_ORDERS

        monkeypatch.setitem(MOCK_ORDERS, "ORD-789", {**MOCK_ORDERS["ORD-789"]})
        monkeypatch.setattr("app.modules.agents.tools.create_support_ticket.MOCK_TICKETS", {})

        turn = {"count": 0}

        async def fake_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_list",
                            "name": "list_customer_orders",
                            "arguments": {"customer_email": "alice@example.com", "status": "Processing"},
                        }
                    ],
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                }
            if turn["count"] == 2:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_addr",
                            "name": "update_shipping_address",
                            "arguments": {
                                "order_id": "ORD-789",
                                "new_address": "900 Congress Ave, Austin, TX 78701",
                            },
                        },
                        {
                            "id": "call_tkt",
                            "name": "create_support_ticket",
                            "arguments": {
                                "subject": "Address update confirmation",
                                "description": "Updated ORD-789 shipping address per customer request.",
                                "category": "Shipping & Delivery",
                                "priority": "Medium",
                                "order_id": "ORD-789",
                            },
                        },
                    ],
                    "prompt_tokens": 40,
                    "completion_tokens": 20,
                }
            return {
                "model": "test-model",
                "content": "Updated ORD-789 shipping address and opened confirmation ticket.",
                "tool_calls": [],
                "prompt_tokens": 60,
                "completion_tokens": 15,
            }

        cp = MemorySaver()
        paused = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="Update Alice's processing order to 900 Congress Ave and open a confirmation ticket.",
            system_prompt="Support agent",
            thread_id="thread-mixed-approval",
            checkpointer=cp,
        )

        # Should pause at approval_node because update_shipping_address requires approval
        assert paused["execution_status"] == "awaiting_approval"
        assert paused["pending_approval"]["actions"][0]["tool_name"] == "update_shipping_address"

        resumed = await resume_agent_graph(
            llm_caller=fake_llm,
            thread_id="thread-mixed-approval",
            decision={"approved": True},
            checkpointer=cp,
        )

        assert paused["execution_status"] == "awaiting_approval"
        assert resumed["execution_status"] == "completed"
        assert resumed["tool_call_count"] == 3
        assert [r["tool_name"] for r in resumed["tool_results"]] == [
            "list_customer_orders",
            "update_shipping_address",
            "create_support_ticket",
        ]
        assert resumed["tool_results"][1]["result"]["updated"] is True
        assert resumed["tool_results"][2]["result"]["ticket_id"].startswith("TKT-")

    async def test_graph_handles_llm_provider_unavailable_gracefully(self) -> None:
        async def failing_llm(messages, tools):
            raise LLMProviderError("groq", "Groq service unavailable (gsk_secret_key)", status_code=503)

        state = await run_agent_graph(
            llm_caller=failing_llm,
            user_request="Where is order ORD123?",
            system_prompt="Support agent",
            checkpointer=MemorySaver(),
        )

        assert state["execution_status"] == "failed"
        assert "temporarily unavailable" in (state["final_result"] or "").lower()
        assert len(state["errors"]) == 1
        assert "gsk_secret_key" not in state["errors"][0]
        assert state["trace"][-1]["status"] == "error"

    async def test_service_retries_transient_rate_limit_once(self, mock_settings: Settings) -> None:
        import httpx
        from groq import RateLimitError

        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        rate_err = RateLimitError(
            "Rate limit exceeded",
            response=httpx.Response(429, request=req),
            body=None,
        )
        ok_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered after retry!"))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8),
        )

        mock_prompt_svc = MagicMock()
        mock_prompt_svc.get_system_prompt.return_value = "Support prompt"
        service = AgentToolService(
            prompt_service=mock_prompt_svc,
            config=AgentConfig(max_llm_retries=1, llm_retry_delay_seconds=0.0),
            checkpointer=MemorySaver(),
        )

        with patch("app.modules.agents.service.AsyncGroq") as mock_cls:
            inst = AsyncMock()
            mock_cls.return_value.__aenter__.return_value = inst
            inst.chat.completions.create.side_effect = [rate_err, ok_resp]

            resp = await service.execute_agent_chat(
                AgentChatRequest(message="Hi", provider="groq")
            )

        assert resp.execution_status == "completed"
        assert resp.reply == "Recovered after retry!"
        assert inst.chat.completions.create.await_count == 2

    async def test_graph_handles_rag_unavailable_and_records_audit_failure(self) -> None:
        mock_adapter = MagicMock(spec=RetrievalAdapter)
        mock_adapter.asearch_knowledge = AsyncMock(
            side_effect=ConnectionError("PostgreSQL connection refused")
        )

        turn = {"count": 0}

        async def fake_llm(messages, tools):
            turn["count"] += 1
            if turn["count"] == 1:
                return {
                    "model": "test-model",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_rag_down",
                            "name": "search_knowledge",
                            "arguments": '{"query": "unlock account"}',
                        }
                    ],
                    "prompt_tokens": 15,
                    "completion_tokens": 5,
                }
            payload = json.loads(messages[-1]["content"])
            assert payload["code"] == "RETRIEVAL_UNAVAILABLE"
            return {
                "model": "test-model",
                "content": "Knowledge base is currently unavailable.",
                "tool_calls": [],
                "prompt_tokens": 30,
                "completion_tokens": 10,
            }

        state = await run_agent_graph(
            llm_caller=fake_llm,
            user_request="How do I unlock my account?",
            system_prompt="Support",
            retrieval_adapter=mock_adapter,
            checkpointer=MemorySaver(),
        )

        assert state["execution_status"] == "completed"
        assert len(state["tool_executions"]) == 1
        rec = state["tool_executions"][0]
        assert rec["tool_call_id"] == "call_rag_down"
        assert rec["status"] == "failed"
        assert rec["approval_required"] is False
        assert rec["approval_status"] == "not_required"
        assert rec["started_at"] is not None
        assert rec["completed_at"] is not None
        assert rec["execution_latency_ms"] >= 0
        assert "unavailable" in (rec["error"] or "").lower()

    async def test_approval_workflow_pause_reject_and_approve_with_audit_trail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.modules.agents.tools import MOCK_ORDERS

        monkeypatch.setitem(MOCK_ORDERS, "ORD-789", {**MOCK_ORDERS["ORD-789"]})
        original_addr = MOCK_ORDERS["ORD-789"]["shipping_address"]

        def make_scripted_llm():
            calls = {"count": 0}

            async def scripted_llm(messages, tools):
                calls["count"] += 1
                if calls["count"] == 1:
                    return {
                        "model": "test-model",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_sensitive_1",
                                "name": "update_shipping_address",
                                "arguments": {
                                    "order_id": "ORD-789",
                                    "new_address": "123 New Street, Austin, TX 78702",
                                },
                            }
                        ],
                        "prompt_tokens": 25,
                        "completion_tokens": 12,
                    }
                last_tool_payload = json.loads(messages[-1]["content"])
                if last_tool_payload.get("rejected"):
                    return {
                        "model": "test-model",
                        "content": "Your address change was rejected and was not applied.",
                        "tool_calls": [],
                        "prompt_tokens": 40,
                        "completion_tokens": 10,
                    }
                return {
                    "model": "test-model",
                    "content": "Address updated to 123 New Street, Austin, TX 78702.",
                    "tool_calls": [],
                    "prompt_tokens": 40,
                    "completion_tokens": 10,
                }

            return scripted_llm

        # 1. Rejection path
        cp_reject = MemorySaver()
        llm_reject = make_scripted_llm()
        paused_rej = await run_agent_graph(
            llm_caller=llm_reject,
            user_request="Change ORD-789 address to 123 New Street",
            system_prompt="Support",
            thread_id="thread-reject-1",
            checkpointer=cp_reject,
        )
        assert paused_rej["execution_status"] == "awaiting_approval"
        assert paused_rej["tool_executions"][0]["status"] == "pending"
        assert paused_rej["tool_executions"][0]["approval_required"] is True
        assert paused_rej["tool_executions"][0]["approval_status"] == "pending"
        assert MOCK_ORDERS["ORD-789"]["shipping_address"] == original_addr

        snap = await get_agent_task_snapshot("thread-reject-1", checkpointer=cp_reject)
        assert snap is not None
        assert snap["next_nodes"] == ["approval_node"]
        assert snap["state"]["execution_status"] == "awaiting_approval"

        resumed_rej = await resume_agent_graph(
            llm_caller=llm_reject,
            thread_id="thread-reject-1",
            decision={"approved": False, "reason": "Address unverified"},
            checkpointer=cp_reject,
        )
        assert resumed_rej["execution_status"] == "completed"
        assert "rejected" in (resumed_rej["final_result"] or "").lower()
        assert MOCK_ORDERS["ORD-789"]["shipping_address"] == original_addr
        rej_rec = resumed_rej["tool_executions"][0]
        assert rej_rec["status"] == "rejected"
        assert rej_rec["approval_status"] == "rejected"
        assert rej_rec["error"] == "Address unverified"

        # 2. Approval path (executes exactly once)
        cp_approve = MemorySaver()
        llm_approve = make_scripted_llm()
        paused_app = await run_agent_graph(
            llm_caller=llm_approve,
            user_request="Change ORD-789 address to 123 New Street",
            system_prompt="Support",
            thread_id="thread-approve-1",
            checkpointer=cp_approve,
        )
        assert paused_app["execution_status"] == "awaiting_approval"
        assert MOCK_ORDERS["ORD-789"]["shipping_address"] == original_addr

        resumed_app = await resume_agent_graph(
            llm_caller=llm_approve,
            thread_id="thread-approve-1",
            decision={"approved": True},
            checkpointer=cp_approve,
        )
        assert resumed_app["execution_status"] == "completed"
        assert MOCK_ORDERS["ORD-789"]["shipping_address"] == "123 New Street, Austin, TX 78702"
        app_rec = resumed_app["tool_executions"][0]
        assert app_rec["status"] == "completed"
        assert app_rec["approval_required"] is True
        assert app_rec["approval_status"] == "approved"
        assert app_rec["started_at"] is not None
        assert app_rec["completed_at"] is not None
        assert app_rec["execution_latency_ms"] >= 0

    async def test_tool_node_blocks_unapproved_sensitive_tool_defense_in_depth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.modules.agents.tools import MOCK_ORDERS

        monkeypatch.setitem(MOCK_ORDERS, "ORD-789", {**MOCK_ORDERS["ORD-789"]})
        original_addr = MOCK_ORDERS["ORD-789"]["shipping_address"]

        node = make_tool_node()
        out = await node(
            {
                "task_id": "t-sec",
                "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                "tool_calls": [
                    {
                        "id": "call_bypass",
                        "name": "update_shipping_address",
                        "arguments": {"order_id": "ORD-789", "new_address": "Hacker St"},
                    }
                ],
                "approval_decisions": {},
                "tool_results": [],
                "tool_executions": [],
                "tool_call_count": 0,
                "max_tool_calls": 5,
                "errors": [],
                "trace": [],
            }  # type: ignore[arg-type]
        )

        assert MOCK_ORDERS["ORD-789"]["shipping_address"] == original_addr
        assert out["tool_executions"][0]["status"] == "rejected"
        assert json.loads(out["messages"][-1]["content"])["code"] == "APPROVAL_REQUIRED"

    async def test_cancel_order_approval_reject_and_audit_trail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from app.modules.agents.tools import MOCK_ORDERS

        monkeypatch.setitem(MOCK_ORDERS, "ORD123", {**MOCK_ORDERS["ORD123"]})
        assert MOCK_ORDERS["ORD123"]["status"] == "Shipped"

        def make_cancel_llm():
            turns = {"count": 0}

            async def cancel_llm(messages, tools):
                turns["count"] += 1
                if turns["count"] == 1:
                    return {
                        "model": "test-model",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_cancel_1",
                                "name": "cancel_order",
                                "arguments": {"order_id": "ORD123", "reason": "No longer needed"},
                            }
                        ],
                        "prompt_tokens": 20,
                        "completion_tokens": 10,
                    }
                last_payload = json.loads(messages[-1]["content"])
                if last_payload.get("rejected"):
                    return {
                        "model": "test-model",
                        "content": "Order ORD123 was not cancelled because the request was rejected.",
                        "tool_calls": [],
                        "prompt_tokens": 30,
                        "completion_tokens": 10,
                    }
                return {
                    "model": "test-model",
                    "content": "Order ORD123 has been cancelled.",
                    "tool_calls": [],
                    "prompt_tokens": 30,
                    "completion_tokens": 8,
                }

            return cancel_llm

        # Rejected cancellation must not mutate order status
        cp_rej = MemorySaver()
        llm_rej = make_cancel_llm()
        paused = await run_agent_graph(
            llm_caller=llm_rej,
            user_request="Please cancel my order ORD123.",
            system_prompt="Support",
            thread_id="task_cancel_rej",
            checkpointer=cp_rej,
        )
        assert paused["execution_status"] == "awaiting_approval"
        assert MOCK_ORDERS["ORD123"]["status"] == "Shipped"

        rejected_out = await resume_agent_graph(
            llm_caller=llm_rej,
            thread_id="task_cancel_rej",
            decision={"approved": False, "reason": "Item already in transit"},
            checkpointer=cp_rej,
        )
        assert rejected_out["execution_status"] == "completed"
        assert MOCK_ORDERS["ORD123"]["status"] == "Shipped"
        assert rejected_out["tool_executions"][0]["approval_status"] == "rejected"
        assert rejected_out["tool_executions"][0]["status"] == "rejected"

        # Approved cancellation mutates status and populates full audit fields
        cp_app = MemorySaver()
        llm_app = make_cancel_llm()
        paused_app = await run_agent_graph(
            llm_caller=llm_app,
            user_request="Please cancel my order ORD123.",
            system_prompt="Support",
            thread_id="task_cancel_app",
            checkpointer=cp_app,
        )
        assert paused_app["execution_status"] == "awaiting_approval"

        approved_out = await resume_agent_graph(
            llm_caller=llm_app,
            thread_id="task_cancel_app",
            decision={"approved": True},
            checkpointer=cp_app,
        )
        assert approved_out["execution_status"] == "completed"
        assert MOCK_ORDERS["ORD123"]["status"] == "Cancelled"

        audit = approved_out["tool_executions"][0]
        assert audit["task_id"] == "task_cancel_app"
        assert audit["user_request"] == "Please cancel my order ORD123."
        assert audit["tool_name"] == "cancel_order"
        assert audit["arguments"] == {"order_id": "ORD123", "reason": "No longer needed"}
        assert audit["approval_required"] is True
        assert audit["approval_status"] == "approved"
        assert audit["status"] == "completed"
        assert audit["tool_result"]["success"] is True
        assert audit["timestamp"] is not None

    @pytest.mark.parametrize(
        "raw,expected_approved",
        [
            ("approve", True),
            ("YES", True),
            ("true", True),
            ('{"approved": true, "reason": "Verified in Studio"}', True),
            ("reject", False),
            ("no", False),
            ("false", False),
            ('{"approved": false, "reason": "Wrong order"}', False),
            ("maybe", False),
            ("", False),
            (None, False),
        ],
    )
    def test_validate_approval_decision_supports_studio_strings_and_fails_closed(
        self, raw, expected_approved: bool
    ) -> None:
        approved, reason = _validate_approval_decision(raw)
        assert approved is expected_approved
        if not approved:
            assert reason is not None
