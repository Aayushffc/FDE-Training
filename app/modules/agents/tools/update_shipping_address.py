from typing import Any

from app.modules.agents.schemas import UpdateShippingAddressArgs
from app.modules.agents.tools.order_store import (
    MOCK_ORDERS,
    PRE_SHIPPED_STATUSES,
    find_order_record,
)

UPDATE_SHIPPING_ADDRESS_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "update_shipping_address",
        "description": (
            "Update the destination shipping address for an order (requires human approval before execution). "
            f"Only pre-shipped orders ({' or '.join(PRE_SHIPPED_STATUSES)}) can have their address modified; "
            "once Shipped, Out for Delivery, Delivered, Cancelled, or Returned, address changes are blocked. "
            "Always call this tool when the user asks to change a shipping address and provides a new address "
            "so the backend and human approval workflow enforce eligibility."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "Order ID to update, e.g. ORD-789.",
                },
                "new_address": {
                    "type": "string",
                    "description": "Full new street, city, state, and postal code.",
                },
            },
            "required": ["order_id", "new_address"],
            "additionalProperties": False,
        },
    },
}


def execute_update_shipping_address(args: UpdateShippingAddressArgs) -> dict[str, Any]:
    """Update the shipping address for an order when it is still in Processing status."""
    found = find_order_record(args.order_id)
    if found is None:
        return {
            "updated": False,
            "order_id": args.order_id,
            "reason": f"Order '{args.order_id}' was not found.",
        }

    key, order_data = found
    current_status = order_data.get("status")
    if current_status not in PRE_SHIPPED_STATUSES:
        return {
            "updated": False,
            "order_id": order_data["order_id"],
            "status": current_status,
            "current_address": order_data.get("shipping_address"),
            "reason": (
                f"Shipping address cannot be changed because order '{order_data['order_id']}' "
                f"is in '{current_status}' status (address changes are only allowed before shipment: "
                f"{', '.join(PRE_SHIPPED_STATUSES)})."
            ),
        }

    previous_address = order_data.get("shipping_address")
    MOCK_ORDERS[key]["shipping_address"] = args.new_address.strip()
    return {
        "updated": True,
        "order_id": order_data["order_id"],
        "status": current_status,
        "previous_address": previous_address,
        "new_address": MOCK_ORDERS[key]["shipping_address"],
    }
