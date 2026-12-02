from fastapi import APIRouter, Depends

from app.modules.agents.graph import get_agent_graph_mermaid
from app.modules.agents.schemas import (
    AgentApprovalRequest,
    AgentChatRequest,
    AgentChatResponse,
)
from app.modules.agents.service import AgentToolService, get_agent_tool_service
from app.modules.agents.tools import (
    AVAILABLE_TOOLS,
    CANCELLABLE_STATUSES,
    MOCK_ORDERS,
    ORDER_STATUSES,
    PRE_SHIPPED_STATUSES,
    TERMINAL_ORDER_STATUSES,
    get_tool_metadata,
)

router = APIRouter(prefix="/agent", tags=["Agent"])


@router.post(
    "/run",
    response_model=AgentChatResponse,
    summary="Run the LangGraph customer-support agent workflow",
)
async def run_agent(
    payload: AgentChatRequest,
    agent_service: AgentToolService = Depends(get_agent_tool_service),
) -> AgentChatResponse:
    """
    Execute the stateful LangGraph tool-calling and approval workflow.
    When a sensitive tool (e.g. `update_shipping_address`) is requested, execution
    pauses at `execution_status="awaiting_approval"` until resumed via `/v1/agent/resume`.
    """
    return await agent_service.execute_agent_chat(payload)


@router.post(
    "/resume",
    response_model=AgentChatResponse,
    summary="Resume a paused agent task after human approval or rejection",
)
async def resume_agent(
    payload: AgentApprovalRequest,
    agent_service: AgentToolService = Depends(get_agent_tool_service),
) -> AgentChatResponse:
    """Resume a checkpointed LangGraph task paused for human-in-the-loop approval."""
    return await agent_service.resume_agent_chat(payload)


@router.get(
    "/tasks/{thread_id}",
    summary="Inspect the checkpointed state and audit trail for a task thread",
)
async def get_agent_task(
    thread_id: str,
    agent_service: AgentToolService = Depends(get_agent_tool_service),
) -> dict:
    """Return execution_status, pending_approval, tool_executions, errors, and trace."""
    return await agent_service.get_task_status(thread_id)


@router.get(
    "/tools",
    summary="List tools, approval policies, and sample prompts registered for the agent",
)
async def list_agent_tools() -> dict:
    """List available backend tools, approval policies, mock test data, and sample prompts."""
    tool_policies = {
        tool["function"]["name"]: {
            "requires_approval": get_tool_metadata(tool["function"]["name"]).requires_approval,
            "reason": get_tool_metadata(tool["function"]["name"]).sensitive_reason,
        }
        for tool in AVAILABLE_TOOLS
    }
    return {
        "available_tools": AVAILABLE_TOOLS,
        "tool_policies": tool_policies,
        "order_lifecycle_rules": {
            "all_statuses": list(ORDER_STATUSES),
            "address_editable_statuses": list(PRE_SHIPPED_STATUSES),
            "cancellable_statuses": list(CANCELLABLE_STATUSES),
            "terminal_statuses": list(TERMINAL_ORDER_STATUSES),
        },
        "mock_order_ids_for_testing": list(MOCK_ORDERS.keys()),
        "mock_customer_emails_for_testing": [
            "alice@example.com",
            "bob@example.com",
            "carol@example.com",
            "dave@example.com",
        ],
        "example_prompts": {
            "no_tool_direct_chat": "Hi, what can you help me with?",
            "get_order_status": "Where is my order ORD123?",
            "list_customer_orders": "List all orders for carol@example.com.",
            "update_shipping_address": "Update the shipping address for order ORD-789 to 500 Market St, San Francisco, CA 94105.",
            "cancel_order": "Please cancel my order ORD-101.",
            "create_support_ticket": "My order ORD123 arrived damaged. Please create a high-priority support ticket for a replacement.",
            "search_knowledge": "How do I unlock a locked account?",
            "multi_tool_workflow": "Check alice@example.com's processing order, tell me the return policy for electronics, and open a ticket if needed.",
        },
    }


@router.get(
    "/graph",
    summary="Inspect the compiled LangGraph topology as a Mermaid diagram",
)
async def inspect_agent_graph() -> dict:
    """Return the Mermaid flowchart of the compiled LangGraph StateGraph."""
    return {
        "nodes": [
            "__start__",
            "llm_node",
            "approval_node",
            "tool_node",
            "limit_reached_node",
            "__end__",
        ],
        "mermaid": get_agent_graph_mermaid(),
    }
