"""Tiny Support Desk MCP server used by the offline demo and integration tests.

Three tools, in-memory data, no network. Each tool returns a dict so FastMCP
fills MCP `structuredContent` (evalgate reads that field only; it does not
parse tool text as JSON).

Run over stdio by default:

    uv run python examples/support_mcp/server.py

Or over Streamable HTTP:

    uv run python examples/support_mcp/server.py --http
"""

from __future__ import annotations

import sys

from fastmcp import FastMCP

mcp = FastMCP("Support Desk")

# days_since_delivery is fixed so evals stay deterministic.
ORDERS: dict[str, dict[str, object]] = {
    "ORD-1042": {
        "order_id": "ORD-1042",
        "found": True,
        "status": "delivered",
        "item": "wireless headphones",
        "days_since_delivery": 3,
        "issue": "damaged",
    },
    "ORD-2001": {
        "order_id": "ORD-2001",
        "found": True,
        "status": "delivered",
        "item": "desk lamp",
        "days_since_delivery": 2,
        "issue": "change_of_mind",
    },
    "ORD-3001": {
        "order_id": "ORD-3001",
        "found": True,
        "status": "delivered",
        "item": "keyboard",
        "days_since_delivery": 20,
        "issue": "damaged",
    },
}


@mcp.tool
def lookup_order(order_id: str) -> dict[str, object]:
    """Return status, item, and delivery age for an order id."""
    order = ORDERS.get(order_id)
    if order is None:
        return {"order_id": order_id, "found": False, "status": "not found"}
    return dict(order)


@mcp.tool
def check_refund_policy(reason: str, days_since_delivery: int) -> dict[str, object]:
    """Damaged items are eligible within 14 days; change-of-mind within 7."""
    window = 14 if reason == "damaged" else 7 if reason == "change_of_mind" else 0
    eligible = window > 0 and days_since_delivery <= window
    if eligible:
        detail = f"{reason} is eligible within {window} days"
    elif window == 0:
        detail = f"reason {reason!r} is not covered"
    else:
        detail = f"{reason} is only eligible within {window} days"
    return {
        "eligible": eligible,
        "reason": reason,
        "days_since_delivery": days_since_delivery,
        "window_days": window,
        "detail": detail,
    }


@mcp.tool
def create_ticket(order_id: str, category: str, summary: str) -> dict[str, object]:
    """Open a support ticket and return a deterministic ticket id."""
    digits = "".join(ch for ch in order_id if ch.isdigit()) or "0000"
    return {
        "ticket_id": f"TKT-{digits}",
        "order_id": order_id,
        "category": category,
        "summary": summary,
        "status": "open",
    }


if __name__ == "__main__":
    if "--http" in sys.argv:
        port = 8000
        if "--port" in sys.argv:
            port = int(sys.argv[sys.argv.index("--port") + 1])
        mcp.run(transport="http", host="127.0.0.1", port=port, show_banner=False)
    else:
        mcp.run(show_banner=False)
