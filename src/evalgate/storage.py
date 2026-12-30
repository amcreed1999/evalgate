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
from typing import Any, cast

from evalgate.models import (
    CaseResult,
    JSONObject,
    ProviderName,
    RunResult,
    Score,
    TargetType,
    ToolCall,
    Trace,
)

SCHEMA_VERSION = 1
RUNS_DIR = Path(".evalgate") / "runs"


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
    return run_from_dict(raw)


def run_to_dict(result: RunResult) -> dict[str, Any]:
    return asdict(result)


def run_from_dict(raw: dict[str, Any]) -> RunResult:
    cases = tuple(_case_from_dict(item) for item in raw.get("cases", []))
    target_type = cast(TargetType, str(raw.get("target_type", "prompt")))
    provider = cast(ProviderName, str(raw.get("provider", "mock")))
    return RunResult(
        schema_version=int(raw["schema_version"]),
        suite_name=str(raw["suite_name"]),
        suite_path=str(raw.get("suite_path", "")),
        target_type=target_type,
        provider=provider,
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


def _case_from_dict(raw: dict[str, Any]) -> CaseResult:
    trace_raw = raw.get("trace") or {}
    tool_calls = tuple(
        ToolCall(
            name=str(call["name"]),
            arguments=cast(JSONObject, dict(call.get("arguments") or {})),
            output=str(call.get("output", "")),
            structured=_structured(call.get("structured")),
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


def _structured(value: object) -> JSONObject | None:
    if isinstance(value, dict):
        return cast(JSONObject, value)
    return None
