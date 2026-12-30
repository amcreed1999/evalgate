"""Runtime records passed between the runner, scorers, and reporters.

These are plain dataclasses rather than Pydantic models: they are built by
evalgate itself, not parsed from user YAML. Config validation lives in
config.py. Keeping the two separate makes it obvious which types are a
public file format and which are in-memory results.

Records are frozen. To add a value later, build a copy with
`dataclasses.replace`, as the runner does for latency and cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# Tool arguments, JSON Schemas, and structured tool output.
type JSONValue = str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]

Role = Literal["user", "assistant", "tool"]
ProviderName = Literal["anthropic", "openai", "mock"]
# Direct MCP runs call no model, so they are recorded under "mcp".
RunProvider = ProviderName | Literal["mcp"]
TargetType = Literal["prompt", "mcp", "agent"]
# Each adapter maps its provider's own stop reasons onto these.
StopReason = Literal["stop", "tool_use", "length", "other"]
CaseFlipStatus = Literal["regression", "improvement", "new", "removed", "unchanged"]


def _check_non_negative(**values: float) -> None:
    for name, value in values.items():
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")


def _check_unit(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in 0..1, got {value}")


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool the model is allowed to call, in provider-neutral form.

    MCP advertises JSON Schema on each tool. Anthropic wants `input_schema`;
    OpenAI wants a nested `function.parameters` object. Adapters translate
    from this shared shape so the agent loop never branches on provider.
    """

    name: str
    description: str
    input_schema: JSONObject


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    """A tool invocation requested by the model, before the tool has run."""

    id: str
    name: str
    arguments: JSONObject


@dataclass(frozen=True, slots=True, kw_only=True)
class ChatMessage:
    """One turn in the provider-neutral conversation the agent loop builds.

    `provider_state` is an opaque blob owned by the provider that produced the
    assistant turn. The agent loop copies it unchanged so adapters like OpenAI
    Responses can replay reasoning / tool items on the next request.
    """

    role: Role
    content: str
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()
    provider_state: object | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerateRequest:
    """Inputs for a single model completion."""

    model: str
    messages: tuple[ChatMessage, ...]
    system: str | None = None
    tools: tuple[ToolSpec, ...] | None = None
    max_tokens: int = 1024


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerateResult:
    """Normalised model output. Token fields are what pricing.py bills.

    `provider_state` is optional opaque state for the next turn (for example
    Responses API output items). Other providers leave it None.
    """

    text: str
    tool_calls: tuple[ToolCallRequest, ...]
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    stop_reason: StopReason = "stop"
    provider_state: object | None = None

    def __post_init__(self) -> None:
        _check_non_negative(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCall:
    """A completed MCP tool call, captured for trajectory scoring.

    `structured` holds only the MCP `structuredContent` field, which may be
    any JSON value. Text content always stays in `output`.
    """

    name: str
    arguments: JSONObject
    output: str
    structured: JSONValue
    is_error: bool
    latency_ms: float

    def __post_init__(self) -> None:
        _check_non_negative(latency_ms=self.latency_ms)


@dataclass(frozen=True, slots=True, kw_only=True)
class Trace:
    """Everything one case produced: text, tools, tokens, time, and cost.

    Scorers read this object and nothing else. That keeps scoring independent
    of whether the target was a prompt, a direct MCP call, or an agent loop.
    """

    output: str
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    error: str | None = None

    def __post_init__(self) -> None:
        _check_non_negative(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
            judge_cost_usd=self.judge_cost_usd,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Score:
    """One scorer's verdict. `value` is 0..1 so mixed scorers can be averaged."""

    name: str
    passed: bool
    value: float
    reason: str
    # What this scorer spent. The runner sums it into Trace.judge_cost_usd.
    judge_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        _check_unit("Score.value", self.value)
        _check_non_negative(judge_cost_usd=self.judge_cost_usd)


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseResult:
    """Outcome of one case, possibly one repeat of that case."""

    case_id: str
    passed: bool
    scores: tuple[Score, ...]
    trace: Trace
    repeat_index: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class RunResult:
    """A full suite execution, ready to serialise under .evalgate/runs/."""

    schema_version: int
    suite_name: str
    suite_path: str
    target_type: TargetType
    provider: RunProvider
    model: str
    started_at: str
    git_sha: str | None
    git_branch: str | None
    cases: tuple[CaseResult, ...]
    pass_rate: float
    total_cost_usd: float
    total_judge_cost_usd: float
    p50_latency_ms: float
    p95_latency_ms: float
    repeat: int = 1
    gates: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_unit("pass_rate", self.pass_rate)
        _check_non_negative(
            total_cost_usd=self.total_cost_usd,
            total_judge_cost_usd=self.total_judge_cost_usd,
            p50_latency_ms=self.p50_latency_ms,
            p95_latency_ms=self.p95_latency_ms,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseFlip:
    case_id: str
    status: CaseFlipStatus


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffResult:
    """Baseline comparison. `passed` is the CI gate verdict."""

    passed: bool
    reasons: tuple[str, ...]
    pass_rate_delta: float
    cost_delta_pct: float
    p95_latency_delta_pct: float
    flips: tuple[CaseFlip, ...]
