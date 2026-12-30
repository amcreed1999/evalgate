"""Rubric grader that asks a separate model for structured JSON.

The judge sees the user input, the candidate output, the rubric, and
optionally the tool trace. It must reply with:

    {"score": 0.0-1.0, "passed": true, "reason": "..."}

Use a different model from the system under test when you can. A model
grading its own answer tends to agree with itself. Judge tokens are returned
on `Score.judge_cost_usd` and folded into `Trace.judge_cost_usd` by the
runner, so a cost gate measures the application rather than the eval harness.
"""

from __future__ import annotations

import json
from typing import Any

from evalgate.config import CaseConfig, LlmJudgeScorerConfig
from evalgate.models import ChatMessage, GenerateRequest, Score, Trace
from evalgate.pricing import cost_usd
from evalgate.providers.base import build_provider

JUDGE_MARKER = "EVALGATE_JUDGE"


class LlmJudgeScorer:
    name = "llm_judge"

    def __init__(self, config: LlmJudgeScorerConfig) -> None:
        self.config = config

    async def score(self, case: CaseConfig, trace: Trace) -> Score:
        provider = build_provider(self.config.provider)
        prompt = _build_prompt(case, trace, self.config)
        generated = await provider.generate(
            GenerateRequest(
                model=self.config.model,
                system=(
                    "You grade answers against a rubric. Reply with one JSON object "
                    'and nothing else: {"score": <0 to 1>, "passed": <bool>, "reason": <string>}.'
                ),
                messages=(ChatMessage(role="user", content=prompt),),
                max_tokens=400,
            )
        )
        judge_cost = cost_usd(
            self.config.model,
            generated.input_tokens,
            generated.output_tokens,
            generated.cache_read_tokens,
        )
        parsed, error = _parse_verdict(generated.text)
        if error or parsed is None:
            return Score(
                name=self.name,
                passed=False,
                value=0.0,
                reason=error or "judge failed",
                judge_cost_usd=judge_cost,
            )

        score = float(parsed["score"])
        passed = score >= self.config.pass_threshold and bool(parsed.get("passed", True))
        reason = str(parsed.get("reason") or "judge returned no reason")
        return Score(
            name=self.name,
            passed=passed,
            value=max(0.0, min(1.0, score)),
            reason=reason,
            judge_cost_usd=judge_cost,
        )


def _build_prompt(case: CaseConfig, trace: Trace, config: LlmJudgeScorerConfig) -> str:
    parts = [
        JUDGE_MARKER,
        "Grade the candidate answer against the rubric.",
        f"Rubric:\n{config.rubric}",
        f"User input:\n{case.input or ''}",
        f"Candidate output:\n{trace.output}",
    ]
    if config.include_trace and trace.tool_calls:
        lines = [
            f"- {call.name}({json.dumps(call.arguments)}) -> {call.output}"
            for call in trace.tool_calls
        ]
        parts.append("Tool trace:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _parse_verdict(text: str) -> tuple[dict[str, Any] | None, str | None]:
    payload = text.strip()
    start, end = payload.find("{"), payload.rfind("}")
    if start < 0 or end <= start:
        return None, "judge did not return JSON"
    try:
        parsed = json.loads(payload[start : end + 1])
    except json.JSONDecodeError as exc:
        return None, f"judge JSON was invalid: {exc}"
    if not isinstance(parsed, dict) or "score" not in parsed:
        return None, "judge JSON missing `score`"
    try:
        score = float(parsed["score"])
    except (TypeError, ValueError):
        return None, "judge `score` was not a number"
    if not 0.0 <= score <= 1.0:
        return None, "judge `score` must be between 0 and 1"
    parsed["score"] = score
    return parsed, None
