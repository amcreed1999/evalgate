"""Runtime records passed between the runner, scorers, and reporters.

These are plain dataclasses rather than Pydantic models: they are built by
evalgate itself, not parsed from user YAML. Config validation lives in
config.py. Keeping the two separate makes it obvious which types are a
public file format and which are in-memory results.

Records are frozen. Scorers and reporters read them; callers that need a
changed copy use `dataclasses.replace` (see git metadata on RunResult, or
latency/cost on Trace after an agent loop).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# JSON as returned by MCP tools and LLM structured output.
type JSONPrimitive = str | int | float | bool | None
type JSONValue = JSONPrimitive | list[JSONValue] | dict[str, JSONValue]
type JSONObject = dict[str, JSONValue]

Role = Literal["user", "assistant", "tool"]
ProviderName = Literal["anthropic", "openai", "mock", "mcp"]
TargetType = Literal["prompt", "mcp", "agent"]
# Normalised across providers. Anthropic `end_turn` and OpenAI `stop` both
# become `stop`; OpenAI `tool_calls` becomes `tool_use`.
StopReason = Literal["stop", "tool_use", "length", "error"]
CaseFlipStatus = Literal["regression", "improvement", "new", "removed", "unchanged"]


def _require_non_negative(name: str, value: float | int) -> None:
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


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
    """One turn in the provider-neutral conversation the agent loop builds."""

    role: Role
    content: str
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCallRequest, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerateRequest:
    """Inputs for a single model completion."""

    model: str
    messages: tuple[ChatMessage, ...]
    system: str | None = None
    tools: tuple[ToolSpec, ...] | None = None
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        _require_non_negative("max_tokens", self.max_tokens)


@dataclass(frozen=True, slots=True, kw_only=True)
class GenerateResult:
    """Normalised model output. Token fields are what pricing.py bills."""

    text: str
    tool_calls: tuple[ToolCallRequest, ...]
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    stop_reason: StopReason = "stop"

    def __post_init__(self) -> None:
        _require_non_negative("input_tokens", self.input_tokens)
        _require_non_negative("output_tokens", self.output_tokens)
        _require_non_negative("cache_read_tokens", self.cache_read_tokens)


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCall:
    """A completed MCP tool call, captured for trajectory scoring.

    `structured` is MCP `structuredContent` only. Text payloads that happen
    to be JSON are left in `output`; scorers that need to parse them must
    opt in explicitly.
    """

    name: str
    arguments: JSONObject
    output: str
    structured: JSONObject | None
    is_error: bool
    latency_ms: float

    def __post_init__(self) -> None:
        _require_non_negative("latency_ms", self.latency_ms)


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
        _require_non_negative("input_tokens", self.input_tokens)
        _require_non_negative("output_tokens", self.output_tokens)
        _require_non_negative("cache_read_tokens", self.cache_read_tokens)
        _require_non_negative("latency_ms", self.latency_ms)
        _require_non_negative("cost_usd", self.cost_usd)
        _require_non_negative("judge_cost_usd", self.judge_cost_usd)


@dataclass(frozen=True, slots=True, kw_only=True)
class Score:
    """One scorer's verdict. `value` is 0..1 so mixed scorers can be averaged."""

    name: str
    passed: bool
    value: float
    reason: str
    # Judge tokens only. Summed into Trace.judge_cost_usd by the runner.
    judge_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(f"Score.value must be in 0..1, got {self.value}")
        _require_non_negative("judge_cost_usd", self.judge_cost_usd)


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseResult:
    """Outcome of one case, possibly one repeat of that case."""

    case_id: str
    passed: bool
    scores: tuple[Score, ...]
    trace: Trace
    repeat_index: int = 0

    def __post_init__(self) -> None:
        _require_non_negative("repeat_index", self.repeat_index)


@dataclass(frozen=True, slots=True, kw_only=True)
class RunResult:
    """A full suite execution, ready to serialise under .evalgate/runs/."""

    schema_version: int
    suite_name: str
    suite_path: str
    target_type: TargetType
    provider: ProviderName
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
        if not 0.0 <= self.pass_rate <= 1.0:
            raise ValueError(f"pass_rate must be in 0..1, got {self.pass_rate}")
        _require_non_negative("total_cost_usd", self.total_cost_usd)
        _require_non_negative("total_judge_cost_usd", self.total_judge_cost_usd)
        _require_non_negative("p50_latency_ms", self.p50_latency_ms)
        _require_non_negative("p95_latency_ms", self.p95_latency_ms)
        if self.repeat < 1:
            raise ValueError(f"repeat must be >= 1, got {self.repeat}")


@dataclass(frozen=True, slots=True, kw_only=True)
class CaseFlip:
    case_id: str
    status: CaseFlipStatus
    baseline_passed: bool | None
    current_passed: bool | None


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffResult:
    """Baseline comparison. `passed` is the CI gate verdict."""

    passed: bool
    reasons: tuple[str, ...]
    pass_rate_delta: float
    cost_delta_pct: float
    p95_latency_delta_pct: float
    flips: tuple[CaseFlip, ...]
    baseline_pass_rate: float
    current_pass_rate: float
