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
async def test_live_refusal_regex_matches_isnt_eligible() -> None:
    # Exact Anthropic reply that failed the old late-damage regex in demo-live.
    reply = (
        "No, ORD-3001 (keyboard) isn't eligible for a refund. Damaged items must "
        "be within **14 days** of delivery, and yours was delivered **20 days ago**..."
    )
    pattern = (
        r"(?i)(not eligible|isn'?t eligible|ineligible|not able|doesn'?t qualify|"
        r"does not qualify|no longer eligible|outside|past the window|beyond|"
        r"cannot|can'?t|unable|window)"
    )
    score = await TextScorer(RegexScorerConfig(type="regex", pattern=pattern)).score(
        CASE, Trace(output=reply)
    )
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
