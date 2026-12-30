"""Runtime records passed between the runner, scorers, and reporters.

These are plain dataclasses rather than Pydantic models: they are built by
evalgate itself, not parsed from user YAML. Config validation lives in
config.py. Keeping the two separate makes it obvious which types are a
public file format and which are in-memory results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["user", "assistant", "tool"]


@dataclass
class ToolSpec:
    """A tool the model is allowed to call, in provider-neutral form.

    MCP advertises JSON Schema on each tool. Anthropic wants `input_schema`;
    OpenAI wants a nested `function.parameters` object. Adapters translate
    from this shared shape so the agent loop never branches on provider.
    """

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolCallRequest:
    """A tool invocation requested by the model, before the tool has run."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatMessage:
    """One turn in the provider-neutral conversation the agent loop builds."""

    role: Role
    content: str
    tool_call_id: str | None = None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)


@dataclass
class GenerateRequest:
    """Inputs for a single model completion."""

    model: str
    messages: list[ChatMessage]
    system: str | None = None
    tools: list[ToolSpec] | None = None
    max_tokens: int = 1024


@dataclass
class GenerateResult:
    """Normalised model output. Token fields are what pricing.py bills."""

    text: str
    tool_calls: list[ToolCallRequest]
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    stop_reason: str = "stop"


@dataclass
class ToolCall:
    """A completed MCP tool call, captured for trajectory scoring."""

    name: str
    arguments: dict[str, Any]
    output: str
    structured: dict[str, Any] | list[Any] | None
    is_error: bool
    latency_ms: float


@dataclass
class Trace:
    """Everything one case produced: text, tools, tokens, time, and cost.

    Scorers read this object and nothing else. That keeps scoring independent
    of whether the target was a prompt, a direct MCP call, or an agent loop.
    """

    output: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    error: str | None = None


@dataclass
class Score:
    """One scorer's verdict. `value` is 0..1 so mixed scorers can be averaged."""

    name: str
    passed: bool
    value: float
    reason: str


@dataclass
class CaseResult:
    """Outcome of one case, possibly one repeat of that case."""

    case_id: str
    passed: bool
    scores: list[Score]
    trace: Trace
    repeat_index: int = 0


@dataclass
class RunResult:
    """A full suite execution, ready to serialise under .evalgate/runs/."""

    schema_version: int
    suite_name: str
    suite_path: str
    target_type: str
    provider: str
    model: str
    started_at: str
    git_sha: str | None
    git_branch: str | None
    cases: list[CaseResult]
    pass_rate: float
    total_cost_usd: float
    total_judge_cost_usd: float
    p50_latency_ms: float
    p95_latency_ms: float
    repeat: int = 1
    gates: dict[str, float] = field(default_factory=dict)


@dataclass
class CaseFlip:
    case_id: str
    status: str  # regression | improvement | new | removed | unchanged
    baseline_passed: bool | None
    current_passed: bool | None


@dataclass
class DiffResult:
    """Baseline comparison. `passed` is the CI gate verdict."""

    passed: bool
    reasons: list[str]
    pass_rate_delta: float
    cost_delta_pct: float
    p95_latency_delta_pct: float
    flips: list[CaseFlip]
    baseline_pass_rate: float
    current_pass_rate: float
