from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.modules.agents.schemas import CreateSupportTicketArgs

# In-memory mock ticket store for demonstration of action execution.
MOCK_TICKETS: dict[str, dict[str, Any]] = {}

CREATE_SUPPORT_TICKET_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_support_ticket",
        "description": (
            "Create a customer support or escalation ticket for damaged items, refunds, "
            "delivery issues, or Tier 2 account security follow-up."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "subject": {
                    "type": "string",
                    "description": "Short summary title for the ticket.",
                },
                "description": {
                    "type": "string",
                    "description": "Detailed description of the issue and requested resolution.",
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "Shipping & Delivery",
                        "Returns & Refunds",
                        "Account & Security",
                        "Billing & Payments",
                        "General Inquiry",
                    ],
                    "default": "General Inquiry",
                    "description": "Support category.",
                },
                "priority": {
                    "type": "string",
                    "enum": ["Low", "Medium", "High", "Urgent"],
                    "default": "Medium",
                    "description": "Urgency level.",
                },
                "order_id": {
                    "type": "string",
                    "description": "Optional related order ID, e.g. ORD123.",
                },
            },
            "required": ["subject", "description"],
            "additionalProperties": False,
        },
    },
}


def execute_create_support_ticket(args: CreateSupportTicketArgs) -> dict[str, Any]:
    """Create and persist a structured customer-support ticket in the mock ticket store."""
    ticket_id = f"TKT-{uuid4().hex[:6].upper()}"
    ticket = {
        "ticket_id": ticket_id,
        "status": "Open",
        "subject": args.subject.strip(),
        "description": args.description.strip(),
        "category": args.category,
        "priority": args.priority,
        "order_id": args.order_id.strip().upper() if args.order_id else None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    MOCK_TICKETS[ticket_id] = ticket
    return ticket
