from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.core.config import Settings


class TestAgentEndpoints:
    def test_list_agent_tools_endpoint(self, client: TestClient) -> None:
        response = client.get("/v1/agent/tools")
        assert response.status_code == 200
        data = response.json()
        assert "available_tools" in data
        tool_names = [t["function"]["name"] for t in data["available_tools"]]
        assert tool_names == [
            "get_order_status",
            "search_knowledge",
            "list_customer_orders",
            "update_shipping_address",
            "cancel_order",
            "create_support_ticket",
        ]
        assert "ORD123" in data["mock_order_ids_for_testing"]
        assert "alice@example.com" in data["mock_customer_emails_for_testing"]
        assert "get_order_status" in data["example_prompts"]
        assert "search_knowledge" in data["example_prompts"]
        assert "cancel_order" in data["example_prompts"]
        assert "create_support_ticket" in data["example_prompts"]
        assert "no_tool_direct_chat" in data["example_prompts"]
        assert data["tool_policies"]["update_shipping_address"]["requires_approval"] is True
        assert data["tool_policies"]["cancel_order"]["requires_approval"] is True
        assert data["tool_policies"]["get_order_status"]["requires_approval"] is False

    def test_legacy_chat_tools_endpoint_removed(self, client: TestClient) -> None:
        assert client.get("/v1/chat/tools").status_code == 404
        assert (
            client.post("/v1/chat/tools", json={"message": "Hi", "provider": "groq"}).status_code
            == 404
        )

    def test_run_agent_endpoint_triggers_order_tool(
        self, client: TestClient, mock_settings: Settings
    ) -> None:
        tool_call = SimpleNamespace(
            id="call_abc123",
            function=SimpleNamespace(
                name="get_order_status",
                arguments='{"order_id": "ORD123"}',
            ),
        )
        first_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        )
        second_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Your order ORD123 has been shipped via FedEx."
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=150, completion_tokens=30),
        )

        with patch("app.modules.agents.service.AsyncGroq") as mock_cls:
            inst = AsyncMock()
            mock_cls.return_value.__aenter__.return_value = inst
            inst.chat.completions.create.side_effect = [first_resp, second_resp]

            response = client.post(
                "/v1/agent/run",
                json={
                    "message": "Where is my order ORD123?",
                    "provider": "groq",
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["provider"] == "groq"
        assert data["execution_status"] == "completed"
        assert "ORD123 has been shipped via FedEx" in data["reply"]
        assert len(data["tool_calls"]) == 1
        assert data["tool_calls"][0]["tool_call_id"] == "call_abc123"
        assert data["tool_calls"][0]["tool_name"] == "get_order_status"
        assert data["tool_calls"][0]["result"]["status"] == "Shipped"

    def test_run_agent_rejects_unsupported_provider(
        self, client: TestClient, mock_settings: Settings
    ) -> None:
        response = client.post(
            "/v1/agent/run",
            json={"message": "Where is order ORD123?", "provider": "anthropic"},
        )
        assert response.status_code == 400
        assert response.json()["error"] == "llm_provider_error"

    def test_run_agent_empty_message_returns_422(self, client: TestClient) -> None:
        response = client.post(
            "/v1/agent/run",
            json={"message": "", "provider": "groq"},
        )
        assert response.status_code == 422

    def test_inspect_agent_graph_endpoint_returns_mermaid(self, client: TestClient) -> None:
        response = client.get("/v1/agent/graph")
        assert response.status_code == 200
        data = response.json()
        assert "llm_node" in data["nodes"]
        assert "approval_node" in data["nodes"]
        assert "tool_node" in data["nodes"]
        assert "llm_node" in data["mermaid"]
        assert "approval_node" in data["mermaid"]
        assert "tool_node" in data["mermaid"]

    def test_agent_run_pauses_for_approval_and_resumes_via_api(
        self, client: TestClient, mock_settings: Settings, monkeypatch
    ) -> None:
        from app.modules.agents.tools.order_store import MOCK_ORDERS

        monkeypatch.setitem(MOCK_ORDERS, "ORD-789", {**MOCK_ORDERS["ORD-789"]})

        tool_call = SimpleNamespace(
            id="call_addr_api_1",
            function=SimpleNamespace(
                name="update_shipping_address",
                arguments='{"order_id": "ORD-789", "new_address": "500 Market St, SF, CA"}',
            ),
        )
        first_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tool_call]))],
            usage=SimpleNamespace(prompt_tokens=60, completion_tokens=20),
        )
        second_resp = SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Updated ORD-789 address to 500 Market St, SF, CA.")
                )
            ],
            usage=SimpleNamespace(prompt_tokens=110, completion_tokens=18),
        )

        with patch("app.modules.agents.service.AsyncGroq") as mock_cls:
            inst = AsyncMock()
            mock_cls.return_value.__aenter__.return_value = inst
            inst.chat.completions.create.side_effect = [first_resp, second_resp]

            run_resp = client.post(
                "/v1/agent/run",
                json={
                    "message": "Update address for ORD-789 to 500 Market St, SF, CA",
                    "provider": "groq",
                    "thread_id": "thread-api-approval-1",
                },
            )
            assert run_resp.status_code == 200
            run_data = run_resp.json()
            assert run_data["execution_status"] == "awaiting_approval"
            assert run_data["task_id"] == "thread-api-approval-1"
            assert run_data["pending_approval"]["actions"][0]["tool_name"] == "update_shipping_address"
            assert run_data["tool_executions"][0]["status"] == "pending"
            assert run_data["tool_executions"][0]["approval_status"] == "pending"
            # Must NOT mutate before approval!
            assert MOCK_ORDERS["ORD-789"]["shipping_address"] != "500 Market St, SF, CA"

            status_resp = client.get("/v1/agent/tasks/thread-api-approval-1")
            assert status_resp.status_code == 200
            assert status_resp.json()["execution_status"] == "awaiting_approval"

            resume_resp = client.post(
                "/v1/agent/resume",
                json={
                    "thread_id": "thread-api-approval-1",
                    "approved": True,
                    "reason": "Verified customer request",
                },
            )
            assert resume_resp.status_code == 200
            resume_data = resume_resp.json()
            assert resume_data["execution_status"] == "completed"
            assert "500 Market St" in resume_data["reply"]
            assert resume_data["tool_executions"][0]["status"] == "completed"
            assert resume_data["tool_executions"][0]["approval_status"] == "approved"
            assert MOCK_ORDERS["ORD-789"]["shipping_address"] == "500 Market St, SF, CA"

    def test_get_missing_task_returns_404(self, client: TestClient) -> None:
        assert client.get("/v1/agent/tasks/nonexistent-thread-xyz").status_code == 404
