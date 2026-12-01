from typing import Any

from app.modules.agents.schemas import ListCustomerOrdersArgs, OrderDetails
from app.modules.agents.tools.order_store import MOCK_ORDERS

LIST_CUSTOMER_ORDERS_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_customer_orders",
        "description": (
            "List customer orders filtered by customer email address and/or order status "
            "(Processing, Shipped, Delivered, Cancelled)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "customer_email": {
                    "type": "string",
                    "description": "Optional customer email address, e.g. alice@example.com",
                },
                "status": {
                    "type": "string",
                    "enum": ["Processing", "Shipped", "Delivered", "Cancelled"],
                    "description": "Optional order status filter.",
                },
            },
            "additionalProperties": False,
        },
    },
}


def execute_list_customer_orders(args: ListCustomerOrdersArgs) -> dict[str, Any]:
    """Filter mock customer orders by customer_email and/or status."""
    email_filter = args.customer_email.strip().lower() if args.customer_email else None
    matches: list[dict[str, Any]] = []

    for order_data in MOCK_ORDERS.values():
        if email_filter and (order_data.get("customer_email") or "").lower() != email_filter:
            continue
        if args.status and order_data.get("status") != args.status:
            continue
        matches.append(OrderDetails(**order_data).model_dump())

    return {
        "count": len(matches),
        "filters": {
            "customer_email": args.customer_email,
            "status": args.status,
        },
        "orders": matches,
    }
