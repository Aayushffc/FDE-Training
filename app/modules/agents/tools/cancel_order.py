from typing import Any

from app.modules.agents.schemas import CancelOrderArgs
from app.modules.agents.tools.order_store import (
    CANCELLABLE_STATUSES,
    MOCK_ORDERS,
    find_order_record,
)

CANCEL_ORDER_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "cancel_order",
        "description": (
            "Cancel an existing customer order (requires human approval before execution). "
            f"Only orders not yet delivered ({', '.join(CANCELLABLE_STATUSES)}) can be cancelled; "
            "Delivered, Cancelled, or Returned orders cannot be cancelled. "
            "Always call this tool whenever the user asks to cancel an order rather than refusing on your own."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The unique order identifier to cancel, e.g. ORD123, ORD-789.",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional reason for cancelling the order.",
                },
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}


def execute_cancel_order(args: CancelOrderArgs) -> dict[str, Any]:
    """Cancel an order in the mock order store when eligible."""
    found = find_order_record(args.order_id)
    if found is None:
        return {
            "success": False,
            "order_id": args.order_id,
            "message": f"Order '{args.order_id}' was not found.",
        }

    key, order_data = found
    current_status = order_data.get("status")
    if current_status not in CANCELLABLE_STATUSES:
        return {
            "success": False,
            "order_id": order_data["order_id"],
            "status": current_status,
            "message": (
                f"Order '{order_data['order_id']}' cannot be cancelled because it is in "
                f"'{current_status}' status (only pre-delivery orders can be cancelled: "
                f"{', '.join(CANCELLABLE_STATUSES)})."
            ),
        }

    previous_status = current_status
    MOCK_ORDERS[key]["status"] = "Cancelled"
    return {
        "success": True,
        "order_id": order_data["order_id"],
        "previous_status": previous_status,
        "status": "Cancelled",
        "reason": args.reason,
        "message": f"Order '{order_data['order_id']}' cancelled successfully.",
    }
