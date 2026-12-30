import pytest

from evalgate.config import CaseConfig, CostScorerConfig, LatencyScorerConfig
from evalgate.models import Trace
from evalgate.scorers.budgets import BudgetScorer

CASE = CaseConfig(id="c", input="hi")


@pytest.mark.asyncio
async def test_latency_ceiling() -> None:
    scorer = BudgetScorer(LatencyScorerConfig(type="latency", max_ms=100))
    ok = await scorer.score(CASE, Trace(output="x", latency_ms=40))
    bad = await scorer.score(CASE, Trace(output="x", latency_ms=140))
    assert ok.passed
    assert not bad.passed


@pytest.mark.asyncio
async def test_cost_ceiling() -> None:
    scorer = BudgetScorer(CostScorerConfig(type="cost", max_usd=0.01))
    ok = await scorer.score(CASE, Trace(output="x", cost_usd=0.002))
    bad = await scorer.score(CASE, Trace(output="x", cost_usd=0.02))
    assert ok.passed
    assert not bad.passed
