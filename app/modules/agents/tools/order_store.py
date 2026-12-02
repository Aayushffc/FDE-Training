from typing import Any

# Canonical order lifecycle states and business-rule eligibility groups.
# - Pre-shipped ("Pending", "Processing"): shipping address can be updated AND order can be cancelled.
# - In-transit pre-delivery ("Shipped", "Out for Delivery"): address locked, cancellation still allowed (with approval).
# - Terminal ("Delivered", "Cancelled", "Returned"): neither address update nor cancellation is allowed.
ORDER_STATUSES: tuple[str, ...] = (
    "Pending",
    "Processing",
    "Shipped",
    "Out for Delivery",
    "Delivered",
    "Cancelled",
    "Returned",
)
PRE_SHIPPED_STATUSES: tuple[str, ...] = ("Pending", "Processing")
CANCELLABLE_STATUSES: tuple[str, ...] = (
    "Pending",
    "Processing",
    "Shipped",
    "Out for Delivery",
)
TERMINAL_ORDER_STATUSES: tuple[str, ...] = ("Delivered", "Cancelled", "Returned")

# Mock order database for demonstration only.
# NOTE: Production order lookup/mutation must derive the authenticated customer/account
# context from the request and enforce ownership rather than trusting LLM input.
MOCK_ORDERS: dict[str, dict[str, Any]] = {
    "ORD-101": {
        "order_id": "ORD-101",
        "status": "Pending",
        "customer_email": "carol@example.com",
        "shipping_address": "1600 Amphitheatre Pkwy, Mountain View, CA 94043",
        "carrier": "FedEx",
        "tracking_number": None,
        "estimated_delivery": "2026-11-26",
        "items": ["USB-C Docking Station"],
        "total_usd": 129.00,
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
    "ORD-202": {
        "order_id": "ORD-202",
        "status": "Out for Delivery",
        "customer_email": "carol@example.com",
        "shipping_address": "1600 Amphitheatre Pkwy, Mountain View, CA 94043",
        "carrier": "UPS",
        "tracking_number": "1Z8888888888888888",
        "estimated_delivery": "2026-11-19",
        "items": ["Laptop Aluminum Stand"],
        "total_usd": 49.95,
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
    "ORD-303": {
        "order_id": "ORD-303",
        "status": "Cancelled",
        "customer_email": "dave@example.com",
        "shipping_address": "350 Fifth Ave, New York, NY 10118",
        "carrier": "FedEx",
        "tracking_number": None,
        "estimated_delivery": None,
        "items": ["Wireless Vertical Mouse"],
        "total_usd": 79.99,
    },
    "ORD-404": {
        "order_id": "ORD-404",
        "status": "Returned",
        "customer_email": "dave@example.com",
        "shipping_address": "350 Fifth Ave, New York, NY 10118",
        "carrier": "UPS",
        "tracking_number": "1Z7777777777777777",
        "estimated_delivery": "2026-11-10",
        "items": ["Webcam 4K Pro"],
        "total_usd": 199.00,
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
