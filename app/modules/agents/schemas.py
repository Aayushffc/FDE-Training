from typing import Any, Literal
from pydantic import BaseModel, Field

from app.modules.chat.schemas import Provider, MAX_MESSAGE_LENGTH


class OrderStatusArgs(BaseModel):
    """Pydantic schema to validate arguments passed by the LLM for get_order_status."""

    order_id: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="The unique order identifier string, e.g. ORD123",
    )


class SearchKnowledgeArgs(BaseModel):
    """Pydantic schema to validate arguments passed by the LLM for search_knowledge."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="The customer support or policy question to search in the knowledge base.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Maximum number of retrieved context chunks to evaluate (1 to 10; defaults to AgentConfig).",
    )
    strategy: Literal["hybrid", "vector", "keyword"] | None = Field(
        default=None,
        description="Retrieval strategy to use when searching the knowledge base (defaults to AgentConfig).",
    )


class ListCustomerOrdersArgs(BaseModel):
    """Pydantic schema to validate arguments passed by the LLM for list_customer_orders."""

    customer_email: str | None = Field(
        default=None,
        min_length=3,
        max_length=120,
        description="Optional customer email address to filter orders, e.g. alice@example.com",
    )
    status: Literal["Processing", "Shipped", "Delivered", "Cancelled"] | None = Field(
        default=None,
        description="Optional order status filter.",
    )


class UpdateShippingAddressArgs(BaseModel):
    """Pydantic schema to validate arguments passed by the LLM for update_shipping_address."""

    order_id: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="The unique order identifier to update, e.g. ORD-789",
    )
    new_address: str = Field(
        ...,
        min_length=5,
        max_length=300,
        description="The full new destination shipping address.",
    )


class CreateSupportTicketArgs(BaseModel):
    """Pydantic schema to validate arguments passed by the LLM for create_support_ticket."""

    subject: str = Field(
        ...,
        min_length=3,
        max_length=150,
        description="Short summary title for the support ticket.",
    )
    description: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Detailed explanation of the customer's issue or requested action.",
    )
    category: Literal[
        "Shipping & Delivery",
        "Returns & Refunds",
        "Account & Security",
        "Billing & Payments",
        "General Inquiry",
    ] = Field(
        default="General Inquiry",
        description="Support ticket category.",
    )
    priority: Literal["Low", "Medium", "High", "Urgent"] = Field(
        default="Medium",
        description="Ticket urgency level.",
    )
    order_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=50,
        description="Optional related order ID, e.g. ORD123.",
    )


class OrderDetails(BaseModel):
    """Domain model representing order lookup output."""

    order_id: str
    status: str
    customer_email: str | None = None
    shipping_address: str | None = None
    carrier: str | None = None
    tracking_number: str | None = None
    estimated_delivery: str | None = None
    items: list[str] = Field(default_factory=list)
    total_usd: float | None = None


class ToolCallRecord(BaseModel):
    """Trace record of a tool executed by the backend during an agent turn."""

    tool_call_id: str = Field(
        ...,
        description="Unique provider tool call identifier correlating request and output.",
    )
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]
    execution_latency_ms: float = Field(..., ge=0)


class AgentChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
        description="User question or customer request sent to the tool-enabled agent.",
        examples=["What is the status of my order ORD123?"],
    )
    provider: Provider = Field(
        default="groq",
        description="LLM provider to route to (default: groq).",
        examples=["groq"],
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "What is the status of my order ORD123?",
                "provider": "groq",
            }
        }
    }


class AgentChatResponse(BaseModel):
    reply: str = Field(
        ...,
        description="Final synthesized answer returned to the user",
        examples=[
            "Order ORD123 has been Shipped via FedEx (Tracking: FX-992817203). Estimated delivery is 2026-11-20."
        ],
    )
    provider: Provider = Field(..., examples=["groq"])
    model: str = Field(..., examples=["openai/gpt-oss-120b"])
    execution_status: str = Field(
        default="completed",
        description="Final LangGraph execution status (completed, limit_reached, or failed).",
        examples=["completed"],
    )
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    total_latency_ms: float = Field(..., ge=0, examples=[1474.48])
    estimated_cost_usd: float = Field(..., ge=0, examples=[0.000192])

    model_config = {
        "json_schema_extra": {
            "example": {
                "reply": "Order ORD123 has been Shipped via FedEx (Tracking: FX-992817203). Estimated delivery is 2026-11-20.",
                "provider": "groq",
                "model": "openai/gpt-oss-120b",
                "execution_status": "completed",
                "tool_calls": [
                    {
                        "tool_call_id": "call_abc123",
                        "tool_name": "get_order_status",
                        "arguments": {"order_id": "ORD123"},
                        "result": {
                            "order_id": "ORD123",
                            "status": "Shipped",
                            "carrier": "FedEx",
                            "tracking_number": "FX-992817203",
                            "estimated_delivery": "2026-11-20",
                            "items": ["Ergonomic Mechanical Keyboard", "Braided USB-C Cable"],
                            "total_usd": 159.99,
                        },
                        "execution_latency_ms": 0.07,
                    }
                ],
                "total_latency_ms": 1474.48,
                "estimated_cost_usd": 0.000192,
            }
        }
    }
