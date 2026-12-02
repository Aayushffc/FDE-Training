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
    status: Literal[
        "Pending",
        "Processing",
        "Shipped",
        "Out for Delivery",
        "Delivered",
        "Cancelled",
        "Returned",
    ] | None = Field(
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


class CancelOrderArgs(BaseModel):
    """Pydantic schema to validate arguments passed by the LLM for cancel_order."""

    order_id: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="The unique order identifier to cancel, e.g. ORD123 or ORD-789",
    )
    reason: str | None = Field(
        default=None,
        max_length=300,
        description="Optional customer-provided reason for cancelling the order.",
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


ToolExecutionStatus = Literal["pending", "running", "completed", "failed", "rejected"]
ApprovalStatus = Literal["not_required", "pending", "approved", "rejected"]


class ToolExecutionRecord(BaseModel):
    """Full lifecycle audit record for a selected/executed tool call."""

    task_id: str | None = Field(default=None, description="Agent task/thread identifier.")
    user_request: str | None = Field(default=None, description="Original user request.")
    tool_call_id: str = Field(..., description="Unique LLM tool call identifier.")
    tool_name: str = Field(..., description="Registered backend tool name.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Tool arguments with sensitive fields redacted.",
    )
    status: ToolExecutionStatus = Field(default="pending")
    started_at: str | None = Field(default=None)
    completed_at: str | None = Field(default=None)
    timestamp: str | None = Field(default=None, description="Latest lifecycle event UTC timestamp.")
    execution_latency_ms: float | None = Field(default=None, ge=0)
    approval_required: bool = Field(default=False)
    approval_status: ApprovalStatus = Field(default="not_required")
    tool_result: dict[str, Any] | None = Field(
        default=None,
        description="Normalized tool execution output when completed or failed.",
    )
    error: str | None = Field(default=None)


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
    thread_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=100,
        description="Optional stable thread/task ID for checkpointed persistence and resume.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "What is the status of my order ORD123?",
                "provider": "groq",
            }
        }
    }


class AgentApprovalRequest(BaseModel):
    """Human-in-the-loop approval decision payload for resuming a paused task."""

    thread_id: str = Field(
        ...,
        min_length=3,
        max_length=100,
        description="Thread/task ID of the paused agent execution.",
    )
    approved: bool = Field(
        ...,
        description="True to approve execution of the pending sensitive tool(s); False to reject.",
    )
    reason: str | None = Field(
        default=None,
        max_length=500,
        description="Optional reviewer rationale recorded in the audit trail.",
    )


class AgentChatResponse(BaseModel):
    task_id: str | None = Field(
        default=None,
        description="Unique task/thread identifier for checkpoint lookup and resume.",
    )
    reply: str = Field(
        ...,
        description="Final synthesized answer returned to the user (empty when awaiting approval).",
        examples=[
            "Order ORD123 has been Shipped via FedEx (Tracking: FX-992817203). Estimated delivery is 2026-11-20."
        ],
    )
    provider: Provider = Field(..., examples=["groq"])
    model: str = Field(..., examples=["openai/gpt-oss-120b"])
    execution_status: str = Field(
        default="completed",
        description="Final LangGraph execution status (completed, awaiting_approval, limit_reached, or failed).",
        examples=["completed"],
    )
    pending_approval: dict[str, Any] | None = Field(
        default=None,
        description="Pending human approval details when execution_status is awaiting_approval.",
    )
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    tool_executions: list[ToolExecutionRecord] = Field(
        default_factory=list,
        description="Full tool lifecycle audit trail (selected, approval, started/completed, latency, errors).",
    )
    errors: list[str] = Field(
        default_factory=list,
        description="Sanitized workflow/tool errors recorded during execution.",
    )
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
