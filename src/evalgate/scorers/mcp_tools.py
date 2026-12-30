"""Trajectory checks on Trace.tool_calls.

These assertions are deterministic and free. Prefer them over an LLM judge
when the requirement is "the agent must look up the order before opening a
ticket". A judge can grade the prose; this scorer grades the tool path.
"""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator

from evalgate.config import CaseConfig, ExpectedTool, McpToolCallScorerConfig
from evalgate.models import Score, ToolCall, Trace


class McpToolCallScorer:
    name = "mcp_tool_call"

    def __init__(self, config: McpToolCallScorerConfig) -> None:
        self.config = config

    async def score(self, case: CaseConfig, trace: Trace) -> Score:
        del case
        calls = trace.tool_calls
        problems: list[str] = []

        if self.config.max_calls is not None and len(calls) > self.config.max_calls:
            problems.append(f"{len(calls)} calls > max_calls {self.config.max_calls}")

        if not self.config.allow_tool_errors:
            errored = [call.name for call in calls if call.is_error]
            if errored:
                problems.append(f"tool errors: {', '.join(errored)}")

        called = [call.name for call in calls]
        for forbidden in self.config.forbidden_tools:
            if forbidden in called:
                problems.append(f"forbidden tool {forbidden!r} was called")

        if self.config.ordered:
            problems.extend(_ordered_problems(calls, self.config.expected_tools))
        else:
            problems.extend(_unordered_problems(calls, self.config.expected_tools))

        if problems:
            return Score(
                name=self.name,
                passed=False,
                value=0.0,
                reason="; ".join(problems),
            )
        return Score(
            name=self.name,
            passed=True,
            value=1.0,
            reason="tool calls matched the expected trajectory",
        )


def _unordered_problems(
    calls: tuple[ToolCall, ...] | list[ToolCall], expected: list[ExpectedTool]
) -> list[str]:
    problems: list[str] = []
    unused = list(calls)
    for want in expected:
        match = next((call for call in unused if _matches(call, want)), None)
        if match is None:
            problems.append(f"missing tool call {want.name!r} with the expected arguments")
        else:
            unused.remove(match)
    return problems


def _ordered_problems(
    calls: tuple[ToolCall, ...] | list[ToolCall], expected: list[ExpectedTool]
) -> list[str]:
    """Expected tools must appear in order, not necessarily adjacently."""
    problems: list[str] = []
    index = 0
    for want in expected:
        found = False
        while index < len(calls):
            call = calls[index]
            index += 1
            if _matches(call, want):
                found = True
                break
        if not found:
            problems.append(f"missing ordered tool call {want.name!r}")
            break
    return problems


def _matches(call: ToolCall, want: ExpectedTool) -> bool:
    if call.name != want.name:
        return False
    if want.args_subset is not None and not _is_subset(want.args_subset, call.arguments):
        return False
    if want.args_schema is not None:
        errors = list(Draft202012Validator(want.args_schema).iter_errors(call.arguments))
        if errors:
            return False
    return True


def _is_subset(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    for key, value in expected.items():
        if key not in actual:
            return False
        got = actual[key]
        if isinstance(value, dict) and isinstance(got, dict):
            if not _is_subset(value, got):
                return False
        elif got != value:
            return False
    return True
