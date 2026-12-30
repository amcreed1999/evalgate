"""Deterministic offline provider for tests and later the zero-key demo.

Prompt cases return the case's `mock_output`. Token counts follow word count
so a later cost scorer sees a stable number without calling a real model.
"""

from __future__ import annotations

from evalgate.models import GenerateRequest, GenerateResult

# Set by the runner before each case so the mock can read `mock_output`.
_CASE_OUTPUT: dict[str, str] = {}


def set_mock_output(case_id: str, output: str | None) -> None:
    if output is None:
        _CASE_OUTPUT.pop(case_id, None)
    else:
        _CASE_OUTPUT[case_id] = output


class MockProvider:
    name = "mock"

    def __init__(self, case_id: str = "") -> None:
        self.case_id = case_id

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        text = _CASE_OUTPUT.get(self.case_id)
        if text is None:
            # Fall back to echoing the user message so ad-hoc suites still run.
            text = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        tokens = max(1, len(text.split()))
        return GenerateResult(
            text=text,
            tool_calls=[],
            input_tokens=tokens,
            output_tokens=tokens,
            stop_reason="stop",
        )
