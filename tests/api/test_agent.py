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
            "create_support_ticket",
        ]
        assert "ORD123" in data["mock_order_ids_for_testing"]
        assert "alice@example.com" in data["mock_customer_emails_for_testing"]
        assert "get_order_status" in data["example_prompts"]
        assert "search_knowledge" in data["example_prompts"]
        assert "create_support_ticket" in data["example_prompts"]
        assert "no_tool_direct_chat" in data["example_prompts"]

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
        assert "tool_node" in data["nodes"]
        assert "llm_node" in data["mermaid"]
        assert "tool_node" in data["mermaid"]
