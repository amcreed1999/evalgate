"""JSON Schema validation of model text or a captured MCP tool result.

Draft 2020-12 is the dialect MCP tool schemas already use, so the same
validator checks both sides of a tool contract.
"""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from evalgate.config import CaseConfig, JsonSchemaScorerConfig
from evalgate.models import JSONObject, JSONValue, Score, Trace


class JsonSchemaScorer:
    name = "json_schema"

    def __init__(self, config: JsonSchemaScorerConfig, suite_dir: Path) -> None:
        self.config = config
        self.schema = _load_schema(config, suite_dir)

    async def score(self, case: CaseConfig, trace: Trace) -> Score:
        del case
        payload, error = _payload(
            trace, self.config.tool, parse_text_json=self.config.parse_text_json
        )
        if error:
            return Score(name=self.name, passed=False, value=0.0, reason=error)
        validator = Draft202012Validator(self.schema)
        errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
        if errors:
            first = errors[0]
            path = ".".join(str(part) for part in first.path) or "<root>"
            return Score(
                name=self.name,
                passed=False,
                value=0.0,
                reason=f"schema failed at {path}: {first.message}",
            )
        return Score(
            name=self.name, passed=True, value=1.0, reason="output matched the JSON schema"
        )


def _load_schema(config: JsonSchemaScorerConfig, suite_dir: Path) -> JSONObject:
    if config.schema_ is not None:
        return config.schema_
    assert config.schema_file is not None
    path = Path(config.schema_file)
    if not path.is_absolute():
        path = suite_dir / path
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"schema file {path} must contain a JSON object")
    return loaded


def _payload(
    trace: Trace, tool: str | None, *, parse_text_json: bool
) -> tuple[JSONValue, str | None]:
    if tool:
        for call in reversed(trace.tool_calls):
            if call.name == tool:
                if call.structured is not None:
                    return call.structured, None
                if parse_text_json:
                    return _parse_json(call.output)
                return (
                    None,
                    f"tool {tool!r} returned no structuredContent "
                    "(set parse_text_json: true to parse text output)",
                )
        return None, f"tool {tool!r} was not called"
    return _parse_json(trace.output)


def _parse_json(text: str) -> tuple[JSONValue, str | None]:
    stripped = text.strip()
    try:
        return json.loads(stripped), None
    except json.JSONDecodeError:
        # Models often wrap JSON in prose or a fenced block. Take the first object/array.
        start_obj, start_arr = stripped.find("{"), stripped.find("[")
        starts = [index for index in (start_obj, start_arr) if index >= 0]
        if not starts:
            return None, "output is not JSON"
        start = min(starts)
        end = max(stripped.rfind("}"), stripped.rfind("]"))
        if end <= start:
            return None, "output is not JSON"
        try:
            return json.loads(stripped[start : end + 1]), None
        except json.JSONDecodeError as exc:
            return None, f"output is not JSON: {exc}"
