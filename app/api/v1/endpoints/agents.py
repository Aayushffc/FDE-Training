from fastapi import APIRouter, Depends

from app.modules.agents.graph import get_agent_graph_mermaid
from app.modules.agents.schemas import AgentChatRequest, AgentChatResponse
from app.modules.agents.service import AgentToolService, get_agent_tool_service
from app.modules.agents.tools import AVAILABLE_TOOLS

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
    Execute the stateful LangGraph tool-calling workflow (`START -> llm_node -> tool_node -> llm_node -> END`).
    Depending on the user prompt, the agent replies directly or invokes backend tools
    (`get_order_status` for mock order lookup, `search_knowledge` for RAG retrieval).
    """
    return await agent_service.execute_agent_chat(payload)


@router.get(
    "/tools",
    summary="List tools and sample prompts registered for the LangGraph agent",
)
async def list_agent_tools() -> dict:
    """List available backend tools, mock test order IDs, and sample prompts by category."""
    return {
        "available_tools": AVAILABLE_TOOLS,
        "mock_order_ids_for_testing": ["ORD123", "ORD-456", "ORD-789"],
        "mock_customer_emails_for_testing": ["alice@example.com", "bob@example.com"],
        "example_prompts": {
            "no_tool_direct_chat": "Hi, what can you help me with?",
            "get_order_status": "Where is my order ORD123?",
            "list_customer_orders": "List all orders for alice@example.com.",
            "update_shipping_address": "Update the shipping address for order ORD-789 to 500 Market St, San Francisco, CA 94105.",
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
        "nodes": ["__start__", "llm_node", "tool_node", "limit_reached_node", "__end__"],
        "mermaid": get_agent_graph_mermaid(),
    }
