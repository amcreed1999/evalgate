import pytest

from evalgate.config import (
    CaseConfig,
    ContainsScorerConfig,
    ExactScorerConfig,
    JsonSchemaScorerConfig,
    RegexScorerConfig,
)
from evalgate.models import Trace
from evalgate.scorers.schema import JsonSchemaScorer
from evalgate.scorers.text import TextScorer

CASE = CaseConfig(id="c", input="hi")


@pytest.mark.asyncio
async def test_exact_and_contains() -> None:
    trace = Trace(output="Hello Order")
    exact = await TextScorer(ExactScorerConfig(type="exact", value="Hello Order")).score(
        CASE, trace
    )
    assert exact.passed
    contains = await TextScorer(
        ContainsScorerConfig(type="contains", value="order", case_sensitive=False)
    ).score(CASE, trace)
    assert contains.passed
    missed = await TextScorer(ContainsScorerConfig(type="contains", value="refund")).score(
        CASE, trace
    )
    assert not missed.passed


@pytest.mark.asyncio
async def test_regex() -> None:
    trace = Trace(output="ticket TKT-1042 created")
    score = await TextScorer(RegexScorerConfig(type="regex", pattern=r"TKT-\d+")).score(CASE, trace)
    assert score.passed


@pytest.mark.asyncio
async def test_json_schema_from_prose() -> None:
    trace = Trace(output='Sure: {"status": "ok", "service": "support-desk"}')
    scorer = JsonSchemaScorer(
        JsonSchemaScorerConfig.model_validate(
            {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "required": ["status", "service"],
                    "properties": {"status": {"type": "string"}},
                },
            }
        ),
        suite_dir=__import__("pathlib").Path("."),
    )
    score = await scorer.score(CASE, trace)
    assert score.passed


@pytest.mark.asyncio
async def test_json_schema_rejects_missing_field() -> None:
    trace = Trace(output='{"status": "ok"}')
    scorer = JsonSchemaScorer(
        JsonSchemaScorerConfig.model_validate(
            {"type": "json_schema", "schema": {"type": "object", "required": ["service"]}}
        ),
        suite_dir=__import__("pathlib").Path("."),
    )
    score = await scorer.score(CASE, trace)
    assert not score.passed
