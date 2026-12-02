from collections.abc import Callable
from time import perf_counter
from typing import Any

from langsmith import traceable
from pydantic import BaseModel

from app.modules.agents.adapters.retrieval_adapter import RetrievalAdapter
from app.modules.agents.config import AgentConfig
from app.modules.agents.schemas import (
    CancelOrderArgs,
    CreateSupportTicketArgs,
    ListCustomerOrdersArgs,
    OrderStatusArgs,
    SearchKnowledgeArgs,
    UpdateShippingAddressArgs,
)
from app.modules.agents.tools.base import (
    ToolMetadata,
    parse_raw_arguments,
    redact_sensitive_arguments,
    validate_tool_args,
)
from app.modules.agents.tools.cancel_order import (
    CANCEL_ORDER_TOOL_SCHEMA,
    execute_cancel_order,
)
from app.modules.agents.tools.create_support_ticket import (
    CREATE_SUPPORT_TICKET_TOOL_SCHEMA,
    execute_create_support_ticket,
)
from app.modules.agents.tools.get_order_status import (
    ORDER_STATUS_TOOL_SCHEMA,
    execute_get_order_status,
)
from app.modules.agents.tools.list_customer_orders import (
    LIST_CUSTOMER_ORDERS_TOOL_SCHEMA,
    execute_list_customer_orders,
)
from app.modules.agents.tools.search_knowledge import (
    SEARCH_KNOWLEDGE_TOOL_SCHEMA,
    execute_search_knowledge,
    execute_search_knowledge_async,
)
from app.modules.agents.tools.update_shipping_address import (
    UPDATE_SHIPPING_ADDRESS_TOOL_SCHEMA,
    execute_update_shipping_address,
)

AVAILABLE_TOOLS = [
    ORDER_STATUS_TOOL_SCHEMA,
    SEARCH_KNOWLEDGE_TOOL_SCHEMA,
    LIST_CUSTOMER_ORDERS_TOOL_SCHEMA,
    UPDATE_SHIPPING_ADDRESS_TOOL_SCHEMA,
    CANCEL_ORDER_TOOL_SCHEMA,
    CREATE_SUPPORT_TICKET_TOOL_SCHEMA,
]

TOOL_METADATA: dict[str, ToolMetadata] = {
    "get_order_status": ToolMetadata(name="get_order_status", requires_approval=False),
    "search_knowledge": ToolMetadata(name="search_knowledge", requires_approval=False),
    "list_customer_orders": ToolMetadata(name="list_customer_orders", requires_approval=False),
    "update_shipping_address": ToolMetadata(
        name="update_shipping_address",
        requires_approval=True,
        sensitive_reason="Modifies customer order shipping destination.",
    ),
    "cancel_order": ToolMetadata(
        name="cancel_order",
        requires_approval=True,
        sensitive_reason="Cancels an active customer order.",
    ),
    "create_support_ticket": ToolMetadata(name="create_support_ticket", requires_approval=False),
}


def get_tool_metadata(tool_name: str) -> ToolMetadata:
    """Return safety/approval metadata for a registered tool (defaults to non-sensitive)."""
    return TOOL_METADATA.get(tool_name, ToolMetadata(name=tool_name, requires_approval=False))


def tool_requires_approval(tool_name: str) -> bool:
    """Return True if the named tool requires human approval before execution."""
    return get_tool_metadata(tool_name).requires_approval

_SYNC_TOOL_REGISTRY: dict[str, tuple[type[BaseModel], Callable[[Any], BaseModel | dict[str, Any]]]] = {
    "get_order_status": (OrderStatusArgs, execute_get_order_status),
    "list_customer_orders": (ListCustomerOrdersArgs, execute_list_customer_orders),
    "update_shipping_address": (UpdateShippingAddressArgs, execute_update_shipping_address),
    "cancel_order": (CancelOrderArgs, execute_cancel_order),
    "create_support_ticket": (CreateSupportTicketArgs, execute_create_support_ticket),
}


def _execute_registered_sync_tool(
    tool_name: str,
    parsed: dict[str, Any],
) -> dict[str, Any]:
    schema_cls, handler = _SYNC_TOOL_REGISTRY[tool_name]
    validated = validate_tool_args(tool_name, parsed, schema_cls)
    output = handler(validated)
    return output.model_dump() if isinstance(output, BaseModel) else output


def dispatch_tool_call(
    tool_name: str,
    raw_arguments: dict[str, Any] | str,
    *,
    retrieval_adapter: RetrievalAdapter | None = None,
    agent_config: AgentConfig | None = None,
) -> tuple[dict[str, Any], float]:
    """
    Synchronously parse, validate, and execute a backend tool.
    Returns (result_dict, execution_latency_ms).
    """
    started_at = perf_counter()
    parsed = parse_raw_arguments(tool_name, raw_arguments)

    if tool_name in _SYNC_TOOL_REGISTRY:
        result = _execute_registered_sync_tool(tool_name, parsed)
    elif tool_name == "search_knowledge":
        validated = validate_tool_args(tool_name, parsed, SearchKnowledgeArgs)
        result = execute_search_knowledge(
            validated,
            retrieval_adapter=retrieval_adapter,
            agent_config=agent_config,
        )
    else:
        raise ValueError(f"Unknown tool '{tool_name}' requested.")

    latency_ms = round((perf_counter() - started_at) * 1000, 2)
    return result, latency_ms


@traceable(run_type="tool", name="dispatch_tool_call")
async def dispatch_tool_call_async(
    tool_name: str,
    raw_arguments: dict[str, Any] | str,
    *,
    retrieval_adapter: RetrievalAdapter | None = None,
    agent_config: AgentConfig | None = None,
) -> tuple[dict[str, Any], float]:
    """
    Parse, validate, and execute a backend tool cleanly inside an async LangGraph node.
    Keeps fast in-memory lookups/actions synchronous and awaits non-blocking I/O tools.
    """
    started_at = perf_counter()
    parsed = parse_raw_arguments(tool_name, raw_arguments)

    if tool_name in _SYNC_TOOL_REGISTRY:
        result = _execute_registered_sync_tool(tool_name, parsed)
    elif tool_name == "search_knowledge":
        validated = validate_tool_args(tool_name, parsed, SearchKnowledgeArgs)
        result = await execute_search_knowledge_async(
            validated,
            retrieval_adapter=retrieval_adapter,
            agent_config=agent_config,
        )
    else:
        raise ValueError(f"Unknown tool '{tool_name}' requested.")

    latency_ms = round((perf_counter() - started_at) * 1000, 2)
    return result, latency_ms
