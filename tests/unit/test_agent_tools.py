from unittest.mock import MagicMock
import pytest
from pydantic import ValidationError

from app.core.exceptions import StructuredOutputValidationError
from app.modules.agents.adapters.retrieval_adapter import RetrievalAdapter
from app.modules.agents.schemas import (
    CancelOrderArgs,
    CreateSupportTicketArgs,
    ListCustomerOrdersArgs,
    OrderStatusArgs,
    SearchKnowledgeArgs,
    UpdateShippingAddressArgs,
)
from app.modules.agents.tools import (
    AVAILABLE_TOOLS,
    MOCK_ORDERS,
    MOCK_TICKETS,
    dispatch_tool_call,
    execute_cancel_order,
    execute_create_support_ticket,
    execute_get_order_status,
    execute_list_customer_orders,
    execute_search_knowledge,
    execute_update_shipping_address,
    redact_sensitive_arguments,
    tool_requires_approval,
)


class TestAgentToolsUnit:
    def test_order_status_args_valid(self) -> None:
        args = OrderStatusArgs(order_id="ORD123")
        assert args.order_id == "ORD123"

    def test_order_status_args_too_short(self) -> None:
        with pytest.raises(ValidationError):
            OrderStatusArgs(order_id="O")

    def test_execute_get_order_status_known_order(self) -> None:
        args = OrderStatusArgs(order_id="ORD123")
        details = execute_get_order_status(args)
        assert details.order_id == "ORD123"
        assert details.status == "Shipped"
        assert details.carrier == "FedEx"
        assert len(details.items) > 0

    def test_execute_get_order_status_case_insensitive(self) -> None:
        args = OrderStatusArgs(order_id="ord-456")
        details = execute_get_order_status(args)
        assert details.status == "Delivered"
        assert details.carrier == "UPS"

    def test_execute_get_order_status_unknown_order(self) -> None:
        args = OrderStatusArgs(order_id="ORD-UNKNOWN-999")
        details = execute_get_order_status(args)
        assert details.status == "NotFound"
        assert details.carrier is None
        assert details.items == []

    def test_dispatch_tool_call_valid_string_arguments(self) -> None:
        result, latency = dispatch_tool_call("get_order_status", '{"order_id": "ORD123"}')
        assert result["order_id"] == "ORD123"
        assert result["status"] == "Shipped"
        assert latency >= 0

    def test_dispatch_tool_call_valid_dict_arguments(self) -> None:
        result, latency = dispatch_tool_call("get_order_status", {"order_id": "ORD-789"})
        assert result["status"] == "Processing"
        assert result["carrier"] == "DHL Express"

    def test_dispatch_tool_call_invalid_arguments_raises(self) -> None:
        with pytest.raises(StructuredOutputValidationError):
            dispatch_tool_call("get_order_status", '{"order_id": ""}')

    def test_dispatch_tool_call_unknown_tool_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown tool"):
            dispatch_tool_call("nonexistent_tool", {})

    def test_available_tools_contains_all_six_tools(self) -> None:
        names = [tool["function"]["name"] for tool in AVAILABLE_TOOLS]
        assert names == [
            "get_order_status",
            "search_knowledge",
            "list_customer_orders",
            "update_shipping_address",
            "cancel_order",
            "create_support_ticket",
        ]

    def test_cancel_order_executes_and_rejects_delivered(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(MOCK_ORDERS, "ORD123", {**MOCK_ORDERS["ORD123"]})

        ok, latency = dispatch_tool_call(
            "cancel_order",
            {"order_id": "ORD123", "reason": "Ordered by mistake"},
        )
        assert ok["success"] is True
        assert ok["status"] == "Cancelled"
        assert MOCK_ORDERS["ORD123"]["status"] == "Cancelled"
        assert latency >= 0

        blocked = execute_cancel_order(CancelOrderArgs(order_id="ORD-456"))
        assert blocked["success"] is False
        assert "Delivered" in blocked["message"]

        missing = execute_cancel_order(CancelOrderArgs(order_id="ORD-NONE"))
        assert missing["success"] is False
        assert "not found" in missing["message"].lower()

    def test_list_customer_orders_filters_by_email_and_status(self) -> None:
        all_alice = execute_list_customer_orders(
            ListCustomerOrdersArgs(customer_email="alice@example.com")
        )
        assert all_alice["count"] == 2
        assert {o["order_id"] for o in all_alice["orders"]} == {"ORD123", "ORD-789"}

        processing_only = execute_list_customer_orders(
            ListCustomerOrdersArgs(customer_email="alice@example.com", status="Processing")
        )
        assert processing_only["count"] == 1
        assert processing_only["orders"][0]["order_id"] == "ORD-789"

    def test_update_shipping_address_allows_processing_and_blocks_shipped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(
            MOCK_ORDERS,
            "ORD-789",
            {**MOCK_ORDERS["ORD-789"]},
        )

        ok, latency = dispatch_tool_call(
            "update_shipping_address",
            {
                "order_id": "ORD-789",
                "new_address": "500 Market St, San Francisco, CA 94105",
            },
        )
        assert ok["updated"] is True
        assert ok["new_address"] == "500 Market St, San Francisco, CA 94105"
        assert latency >= 0

        blocked = execute_update_shipping_address(
            UpdateShippingAddressArgs(
                order_id="ORD123",
                new_address="100 Broadway, New York, NY 10005",
            )
        )
        assert blocked["updated"] is False
        assert "Shipped" in blocked["reason"]

        missing = execute_update_shipping_address(
            UpdateShippingAddressArgs(
                order_id="ORD-MISSING",
                new_address="100 Broadway, New York, NY 10005",
            )
        )
        assert missing["updated"] is False
        assert "not found" in missing["reason"].lower()

    @pytest.mark.parametrize(
        "order_id,expected_allowed",
        [
            ("ORD-101", True),   # Pending (pre-shipped)
            ("ORD-789", True),   # Processing (pre-shipped)
            ("ORD123", False),   # Shipped
            ("ORD-202", False),  # Out for Delivery
            ("ORD-456", False),  # Delivered
            ("ORD-303", False),  # Cancelled
            ("ORD-404", False),  # Returned
        ],
    )
    def test_update_shipping_address_lifecycle_rules(
        self, order_id: str, expected_allowed: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(MOCK_ORDERS, order_id, {**MOCK_ORDERS[order_id]})
        result = execute_update_shipping_address(
            UpdateShippingAddressArgs(
                order_id=order_id,
                new_address="999 Lifecycle Way, Austin, TX 78701",
            )
        )
        assert result["updated"] is expected_allowed

    @pytest.mark.parametrize(
        "order_id,expected_allowed",
        [
            ("ORD-101", True),   # Pending (pre-delivery)
            ("ORD-789", True),   # Processing (pre-delivery)
            ("ORD123", True),    # Shipped (pre-delivery)
            ("ORD-202", True),   # Out for Delivery (pre-delivery)
            ("ORD-456", False),  # Delivered
            ("ORD-303", False),  # Cancelled
            ("ORD-404", False),  # Returned
        ],
    )
    def test_cancel_order_lifecycle_rules(
        self, order_id: str, expected_allowed: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(MOCK_ORDERS, order_id, {**MOCK_ORDERS[order_id]})
        result = execute_cancel_order(
            CancelOrderArgs(order_id=order_id, reason="Lifecycle check")
        )
        assert result["success"] is expected_allowed

    def test_list_customer_orders_supports_expanded_statuses(self) -> None:
        carol_orders = execute_list_customer_orders(
            ListCustomerOrdersArgs(customer_email="carol@example.com")
        )
        assert {o["order_id"] for o in carol_orders["orders"]} == {"ORD-101", "ORD-202"}

        out_for_delivery = execute_list_customer_orders(
            ListCustomerOrdersArgs(status="Out for Delivery")
        )
        assert [o["order_id"] for o in out_for_delivery["orders"]] == ["ORD-202"]

        returned = execute_list_customer_orders(ListCustomerOrdersArgs(status="Returned"))
        assert [o["order_id"] for o in returned["orders"]] == ["ORD-404"]

    def test_create_support_ticket_persists_ticket_record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("app.modules.agents.tools.create_support_ticket.MOCK_TICKETS", {})
        result, latency = dispatch_tool_call(
            "create_support_ticket",
            {
                "subject": "Damaged mechanical keyboard",
                "description": "Keycap arrived cracked in shipment ORD123.",
                "category": "Returns & Refunds",
                "priority": "High",
                "order_id": "ord123",
            },
        )
        assert result["ticket_id"].startswith("TKT-")
        assert result["status"] == "Open"
        assert result["order_id"] == "ORD123"
        assert result["priority"] == "High"
        assert latency >= 0

        direct = execute_create_support_ticket(
            CreateSupportTicketArgs(
                subject="Account lockout review",
                description="Customer locked out 3 times in 24h.",
            )
        )
        assert direct["category"] == "General Inquiry"
        assert direct["priority"] == "Medium"

    def test_approval_metadata_and_argument_redaction(self) -> None:
        assert tool_requires_approval("update_shipping_address") is True
        assert tool_requires_approval("cancel_order") is True
        assert tool_requires_approval("get_order_status") is False
        assert tool_requires_approval("list_customer_orders") is False
        assert tool_requires_approval("search_knowledge") is False
        assert tool_requires_approval("create_support_ticket") is False

        redacted = redact_sensitive_arguments(
            {
                "order_id": "ORD123",
                "api_key": "sk-secret",
                "nested": {"password": "hunter2", "city": "Austin"},
            }
        )
        assert redacted["order_id"] == "ORD123"
        assert redacted["api_key"] == "[REDACTED]"
        assert redacted["nested"]["password"] == "[REDACTED]"
        assert redacted["nested"]["city"] == "Austin"

    def test_search_knowledge_args_validation(self) -> None:
        args = SearchKnowledgeArgs(query="What is the return policy?", top_k=3, strategy="hybrid")
        assert args.query == "What is the return policy?"
        assert args.top_k == 3
        with pytest.raises(ValidationError):
            SearchKnowledgeArgs(query="a")

    def test_dispatch_search_knowledge_delegates_to_retrieval_adapter(self) -> None:
        mock_adapter = MagicMock(spec=RetrievalAdapter)
        mock_adapter.search_knowledge.return_value = {
            "query": "refund policy",
            "answer": "Refunds are processed within 5 business days. [Source 1]",
            "is_grounded": True,
            "citations": ["Source 1"],
            "retrieval_strategy": "hybrid",
            "sources": [],
        }

        result, latency = dispatch_tool_call(
            "search_knowledge",
            '{"query": "refund policy", "top_k": 3}',
            retrieval_adapter=mock_adapter,
        )

        mock_adapter.search_knowledge.assert_called_once_with(
            query="refund policy",
            top_k=3,
            strategy="hybrid",
            rerank=True,
        )
        assert result["is_grounded"] is True
        assert result["citations"] == ["Source 1"]
        assert latency >= 0

    def test_execute_search_knowledge_helper(self) -> None:
        mock_adapter = MagicMock(spec=RetrievalAdapter)
        mock_adapter.search_knowledge.return_value = {"query": "lockout", "answer": "30 min", "is_grounded": True}
        out = execute_search_knowledge(
            SearchKnowledgeArgs(query="lockout", strategy="vector"),
            retrieval_adapter=mock_adapter,
        )
        assert out["answer"] == "30 min"
        mock_adapter.search_knowledge.assert_called_once_with(
            query="lockout",
            top_k=5,
            strategy="vector",
            rerank=True,
        )
