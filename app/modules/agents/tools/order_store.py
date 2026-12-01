from typing import Any

# Mock order database for demonstration only.
# NOTE: Production order lookup/mutation must derive the authenticated customer/account
# context from the request and enforce ownership rather than trusting LLM input.
MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD123": {
        "order_id": "ORD123",
        "status": "Shipped",
        "customer_email": "alice@example.com",
        "shipping_address": "742 Evergreen Terrace, Austin, TX 78701",
        "carrier": "FedEx",
        "tracking_number": "FX-992817203",
        "estimated_delivery": "2026-11-20",
        "items": ["Ergonomic Mechanical Keyboard", "Braided USB-C Cable"],
        "total_usd": 159.99,
    },
    "ORD-456": {
        "order_id": "ORD-456",
        "status": "Delivered",
        "customer_email": "bob@example.com",
        "shipping_address": "221B Baker Street, Seattle, WA 98101",
        "carrier": "UPS",
        "tracking_number": "1Z9999999999999999",
        "estimated_delivery": "2026-11-18",
        "items": ["4K Ultra-Wide 34-inch Monitor"],
        "total_usd": 699.00,
    },
    "ORD-789": {
        "order_id": "ORD-789",
        "status": "Processing",
        "customer_email": "alice@example.com",
        "shipping_address": "742 Evergreen Terrace, Austin, TX 78701",
        "carrier": "DHL Express",
        "tracking_number": None,
        "estimated_delivery": "2026-11-24",
        "items": ["Noise Cancelling Headphones (Midnight Black)"],
        "total_usd": 249.50,
    },
}


def find_order_record(order_id: str) -> tuple[str, dict[str, Any]] | None:
    """Case-insensitive lookup helper for mock order records."""
    clean_id = order_id.strip().upper()
    if clean_id in MOCK_ORDERS:
        return clean_id, MOCK_ORDERS[clean_id]
    for key, order_data in MOCK_ORDERS.items():
        if key.upper() == clean_id:
            return key, order_data
    return None
