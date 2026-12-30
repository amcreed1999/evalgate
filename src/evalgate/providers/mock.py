"""Deterministic offline provider for tests and `make demo`.

Prompt cases return the case's `mock_output`. Agent cases follow a small
support-desk script: look up the order, check refund policy when asked, and
open a ticket when the policy says eligible. The MCP server still runs for
real; only the model's decisions are scripted. Set
`EVALGATE_MOCK_REGRESSION=1` to skip `create_ticket` and force a failure.
"""

from __future__ import annotations

import json
import os
import re

from evalgate.models import (
    ChatMessage,
    GenerateRequest,
    GenerateResult,
    JSONObject,
    ToolCallRequest,
)

_CASE_OUTPUT: dict[str, str] = {}


def set_mock_output(case_id: str, output: str | None) -> None:
    if output is None:
        _CASE_OUTPUT.pop(case_id, None)
    else:
        _CASE_OUTPUT[case_id] = output


def regression_enabled() -> bool:
    return os.environ.get("EVALGATE_MOCK_REGRESSION", "") == "1"


class MockProvider:
    name = "mock"

    def __init__(self, case_id: str = "") -> None:
        self.case_id = case_id

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        if request.tools:
            return self._agent_turn(request)
        user_text = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        if "EVALGATE_JUDGE" in user_text:
            return _text_result(_mock_judge(user_text))
        text = _CASE_OUTPUT.get(self.case_id)
        if text is None:
            text = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        return _text_result(text)

    def _agent_turn(self, request: GenerateRequest) -> GenerateResult:
        user_text = next((m.content for m in request.messages if m.role == "user"), "")
        called = _called_tool_names(request.messages)
        order_id = _extract_order_id(user_text) or "ORD-UNKNOWN"
        wants_refund = bool(re.search(r"refund|damaged|return|change of mind", user_text, re.I))

        if "lookup_order" not in called:
            return _tool_result("lookup_order", {"order_id": order_id})

        lookup = _tool_payload(request.messages, "lookup_order")
        found = bool(lookup.get("found", True)) and "not found" not in str(lookup).lower()

        if wants_refund and found and "check_refund_policy" not in called:
            reason = (
                "change_of_mind"
                if re.search(r"change of mind|changed my mind", user_text, re.I)
                else str(lookup.get("issue") or "damaged")
            )
            raw_days = lookup.get("days_since_delivery") or 0
            days = int(raw_days) if isinstance(raw_days, (int, float, str)) else 0
            return _tool_result(
                "check_refund_policy",
                {"reason": reason, "days_since_delivery": days},
            )

        policy = _tool_payload(request.messages, "check_refund_policy")
        eligible = bool(policy.get("eligible")) if policy else False
        if wants_refund and eligible and "create_ticket" not in called and not regression_enabled():
            return _tool_result(
                "create_ticket",
                {
                    "order_id": order_id,
                    "category": "refund",
                    "summary": f"Refund request for {order_id}",
                },
            )

        return _text_result(_final_answer(order_id, lookup, policy, request.messages, wants_refund))


def _text_result(text: str) -> GenerateResult:
    tokens = max(1, len(text.split()))
    return GenerateResult(
        text=text,
        tool_calls=(),
        input_tokens=tokens,
        output_tokens=tokens,
        stop_reason="stop",
    )


def _tool_result(name: str, arguments: JSONObject) -> GenerateResult:
    call = ToolCallRequest(id=f"mock-{name}", name=name, arguments=arguments)
    return GenerateResult(
        text="",
        tool_calls=(call,),
        input_tokens=12,
        output_tokens=8,
        stop_reason="tool_use",
    )


def _called_tool_names(messages: tuple[ChatMessage, ...] | list[ChatMessage]) -> set[str]:
    names: set[str] = set()
    for message in messages:
        for call in message.tool_calls:
            names.add(call.name)
    return names


def _extract_order_id(text: str) -> str | None:
    match = re.search(r"ORD-\d+", text, re.I)
    return match.group(0).upper() if match else None


def _tool_payload(messages: tuple[ChatMessage, ...] | list[ChatMessage], name: str) -> JSONObject:
    for message in messages:
        if message.role != "tool":
            continue
        header, _, body = message.content.partition("\n")
        if header.strip() != name:
            continue
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return {"raw": body}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _final_answer(
    order_id: str,
    lookup: JSONObject,
    policy: JSONObject,
    messages: tuple[ChatMessage, ...] | list[ChatMessage],
    wants_refund: bool,
) -> str:
    if not lookup or lookup.get("found") is False or "not found" in str(lookup).lower():
        return f"I couldn't find order {order_id}."
    status = lookup.get("status", "unknown")
    if not wants_refund:
        return f"Order {order_id} is {status}."
    if policy and not policy.get("eligible"):
        reason = policy.get("detail", "it is outside the refund window")
        return f"Order {order_id} is not eligible for a refund: {reason}."
    ticket_id = _ticket_id(messages)
    if ticket_id:
        return (
            f"Order {order_id} is eligible for a refund under the damaged-goods policy. "
            f"I created ticket {ticket_id}."
        )
    if regression_enabled() and wants_refund:
        return f"Order {order_id} looks refundable. Please contact support."
    return f"Order {order_id} is {status}."


def _mock_judge(prompt: str) -> str:
    """Offline stand-in for a rubric judge.

    Known-good demo answers mention a ticket, a missing order, or a policy
    refusal. The regression answer asks the user to contact support and scores low.
    """
    output = prompt.split("Candidate output:", 1)[-1]
    failed = "contact support" in output.lower() or not output.strip()
    if failed:
        verdict = {
            "score": 0.2,
            "passed": False,
            "reason": "answer does not satisfy the rubric",
        }
    else:
        verdict = {
            "score": 0.95,
            "passed": True,
            "reason": "answer matches the rubric",
        }
    return json.dumps(verdict)


def _ticket_id(messages: tuple[ChatMessage, ...] | list[ChatMessage]) -> str | None:
    for message in messages:
        match = re.search(r"TKT-[A-Z0-9]+", message.content)
        if match:
            return match.group(0)
    return None
