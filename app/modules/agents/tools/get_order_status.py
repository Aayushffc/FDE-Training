from app.modules.agents.schemas import OrderDetails, OrderStatusArgs
from app.modules.agents.tools.order_store import find_order_record

ORDER_STATUS_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": (
            "Look up the current shipping status, delivery ETA, carrier, shipping address, "
            "and items for a given customer order ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The unique customer order identifier, e.g. ORD123, ORD-456",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}


def execute_get_order_status(args: OrderStatusArgs) -> OrderDetails:
    """Backend implementation of order lookup."""
    found = find_order_record(args.order_id)
    if found is not None:
        _, order_data = found
        return OrderDetails(**order_data)

    return OrderDetails(
        order_id=args.order_id,
        status="NotFound",
        carrier=None,
        tracking_number=None,
        estimated_delivery=None,
        items=[],
        total_usd=None,
    )
