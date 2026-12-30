import pytest

from evalgate.config import CaseConfig, LlmJudgeScorerConfig
from evalgate.models import Trace
from evalgate.scorers.llm_judge import LlmJudgeScorer, _parse_verdict

CASE = CaseConfig(id="refund", input="Can I get a refund for ORD-1042?")
CONFIG = LlmJudgeScorerConfig(
    type="llm_judge",
    provider="mock",
    model="mock",
    rubric="Confirm eligibility and cite the ticket id.",
    pass_threshold=0.8,
)


def test_parse_verdict_from_fenced_json() -> None:
    parsed, error = _parse_verdict('Here:\n{"score": 0.9, "passed": true, "reason": "ok"}')
    assert error is None
    assert parsed is not None
    assert parsed["score"] == 0.9


def test_parse_verdict_rejects_out_of_range() -> None:
    parsed, error = _parse_verdict('{"score": 1.4, "passed": true, "reason": "no"}')
    assert parsed is None
    assert error is not None


@pytest.mark.asyncio
async def test_judge_separates_good_and_bad_answers() -> None:
    scorer = LlmJudgeScorer(CONFIG)
    good_scores = []
    bad_scores = []
    for _ in range(3):
        good = Trace(output="Order ORD-1042 is eligible. Ticket TKT-1042 is open.")
        bad = Trace(output="Order ORD-1042 looks refundable. Please contact support.")
        good_score = await scorer.score(CASE, good)
        bad_score = await scorer.score(CASE, bad)
        good_scores.append(good_score)
        bad_scores.append(bad_score)
        assert good_score.judge_cost_usd > 0
        assert good.cost_usd == 0
        assert good.judge_cost_usd == 0
    assert all(score.passed for score in good_scores)
    assert all(not score.passed for score in bad_scores)
