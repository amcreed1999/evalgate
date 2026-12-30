"""Read and write versioned run JSON and committed baselines.

A run file is the full artifact: traces, scores, git metadata. A baseline is
the same schema with volatile paths stripped, meant to be committed. Diffing
two files does not need a database.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evalgate.models import (
    CaseResult,
    RunProvider,
    RunResult,
    Score,
    TargetType,
    ToolCall,
    Trace,
)

SCHEMA_VERSION = 1
RUNS_DIR = Path(".evalgate") / "runs"
_TARGET_TYPES: tuple[TargetType, ...] = ("prompt", "mcp", "agent")
_PROVIDERS: tuple[RunProvider, ...] = ("anthropic", "openai", "mock", "mcp")


class StorageError(ValueError):
    """A run or baseline file is missing or has an unsupported schema."""


def save_run(result: RunResult, directory: Path | None = None) -> Path:
    """Write a timestamped run and refresh `.evalgate/runs/latest.json`."""
    runs_dir = directory or RUNS_DIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = (result.git_sha or "nogit")[:8]
    path = runs_dir / f"{stamp}-{sha}.json"
    payload = run_to_dict(result)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    (runs_dir / "latest.json").write_text(text, encoding="utf-8")
    return path


def write_baseline(source: Path, destination: Path) -> Path:
    """Copy a run to a baseline path, dropping machine-local fields."""
    result = load_run(source)
    payload = run_to_dict(result)
    payload["suite_path"] = Path(result.suite_path).name
    payload["baseline"] = True
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def load_run(path: Path) -> RunResult:
    if not path.is_file():
        raise StorageError(f"run file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StorageError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise StorageError(f"{path} must contain a JSON object")
    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
        raise StorageError(f"{path} has schema_version {version!r}, expected {SCHEMA_VERSION}")
    try:
        return run_from_dict(raw)
    except (KeyError, ValueError) as exc:
        raise StorageError(f"invalid run file {path}: {exc}") from exc


def run_to_dict(result: RunResult) -> dict[str, Any]:
    return asdict(result)


def run_from_dict(raw: dict[str, Any]) -> RunResult:
    cases = tuple(_case_from_dict(item) for item in raw.get("cases", []))
    return RunResult(
        schema_version=int(raw["schema_version"]),
        suite_name=str(raw["suite_name"]),
        suite_path=str(raw.get("suite_path", "")),
        target_type=_one_of(raw, "target_type", _TARGET_TYPES),
        provider=_one_of(raw, "provider", _PROVIDERS),
        model=str(raw.get("model", "")),
        started_at=str(raw.get("started_at", "")),
        git_sha=raw.get("git_sha"),
        git_branch=raw.get("git_branch"),
        cases=cases,
        pass_rate=float(raw["pass_rate"]),
        total_cost_usd=float(raw["total_cost_usd"]),
        total_judge_cost_usd=float(raw.get("total_judge_cost_usd", 0.0)),
        p50_latency_ms=float(raw["p50_latency_ms"]),
        p95_latency_ms=float(raw["p95_latency_ms"]),
        repeat=int(raw.get("repeat", 1)),
        gates={str(key): float(value) for key, value in dict(raw.get("gates") or {}).items()},
    )


def _one_of[T: str](raw: dict[str, Any], key: str, allowed: tuple[T, ...]) -> T:
    value = raw.get(key)
    for option in allowed:
        if value == option:
            return option
    raise StorageError(f"unknown {key} {value!r}")


def _case_from_dict(raw: dict[str, Any]) -> CaseResult:
    trace_raw = raw.get("trace") or {}
    tool_calls = tuple(
        ToolCall(
            name=str(call["name"]),
            arguments=dict(call.get("arguments") or {}),
            output=str(call.get("output", "")),
            structured=call.get("structured"),
            is_error=bool(call.get("is_error", False)),
            latency_ms=float(call.get("latency_ms", 0.0)),
        )
        for call in trace_raw.get("tool_calls", [])
    )
    trace = Trace(
        output=str(trace_raw.get("output", "")),
        tool_calls=tool_calls,
        input_tokens=int(trace_raw.get("input_tokens", 0)),
        output_tokens=int(trace_raw.get("output_tokens", 0)),
        cache_read_tokens=int(trace_raw.get("cache_read_tokens", 0)),
        latency_ms=float(trace_raw.get("latency_ms", 0.0)),
        cost_usd=float(trace_raw.get("cost_usd", 0.0)),
        judge_cost_usd=float(trace_raw.get("judge_cost_usd", 0.0)),
        error=trace_raw.get("error"),
    )
    scores = tuple(
        Score(
            name=str(score["name"]),
            passed=bool(score["passed"]),
            value=float(score["value"]),
            reason=str(score.get("reason", "")),
            judge_cost_usd=float(score.get("judge_cost_usd", 0.0)),
        )
        for score in raw.get("scores", [])
    )
    return CaseResult(
        case_id=str(raw["case_id"]),
        passed=bool(raw["passed"]),
        scores=scores,
        trace=trace,
        repeat_index=int(raw.get("repeat_index", 0)),
    )
