"""Execute a suite case by case.

M1 runs cases sequentially so a failure is easy to follow in the logs. M2
replaces the loop with a semaphore-limited asyncio gather; the per-case
function stays the same.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from evalgate.config import CaseConfig, PromptTarget, SuiteConfig
from evalgate.models import CaseResult, ChatMessage, GenerateRequest, RunResult, Score, Trace
from evalgate.providers.base import Provider, ProviderError, build_provider
from evalgate.providers.mock import set_mock_output
from evalgate.scorers.base import build_scorer


async def run_suite(suite: SuiteConfig, provider: Provider | None = None) -> RunResult:
    """Run every case and return aggregate metrics. Does not apply baseline gates."""
    if suite.target.type != "prompt":
        raise ProviderError(f"target type {suite.target.type!r} is not supported yet")
    target = suite.target
    assert isinstance(target, PromptTarget)
    active = provider or build_provider(target.provider)

    started = datetime.now(UTC).isoformat()
    results: list[CaseResult] = []
    for case in suite.cases:
        results.append(await run_case(suite, case, active))

    return _summarise(suite, results, started, repeat=1)


async def run_case(suite: SuiteConfig, case: CaseConfig, provider: Provider) -> CaseResult:
    """Call the model once, then run every configured scorer against the trace."""
    target = suite.target
    assert isinstance(target, PromptTarget)
    if hasattr(provider, "case_id"):
        provider.case_id = case.id
    set_mock_output(case.id, case.mock_output)

    started = time.perf_counter()
    try:
        generated = await provider.generate(
            GenerateRequest(
                model=target.model,
                system=target.system_prompt,
                messages=[ChatMessage(role="user", content=case.input or "")],
                max_tokens=target.max_tokens,
            )
        )
        trace = Trace(
            output=generated.text,
            input_tokens=generated.input_tokens,
            output_tokens=generated.output_tokens,
            cache_read_tokens=generated.cache_read_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
    except Exception as exc:  # noqa: BLE001 — a case error is a failed case, not a crashed suite
        trace = Trace(
            output="",
            latency_ms=(time.perf_counter() - started) * 1000,
            error=str(exc),
        )

    scores: list[Score] = []
    if trace.error:
        scores.append(Score(name="runtime", passed=False, value=0.0, reason=trace.error))
    else:
        for scorer_config in suite.scorers_for(case):
            scorer = build_scorer(scorer_config, suite)
            scores.append(await scorer.score(case, trace))

    passed = bool(scores) and all(score.passed for score in scores)
    return CaseResult(case_id=case.id, passed=passed, scores=scores, trace=trace)


def _summarise(
    suite: SuiteConfig, results: list[CaseResult], started: str, repeat: int
) -> RunResult:
    latencies = [case.trace.latency_ms for case in results]
    passed = sum(1 for case in results if case.passed)
    target = suite.target
    provider = getattr(target, "provider", "mcp")
    model = getattr(target, "model", "")
    return RunResult(
        schema_version=1,
        suite_name=suite.name,
        suite_path=str(suite.suite_dir),
        target_type=target.type,
        provider=str(provider),
        model=str(model),
        started_at=started,
        git_sha=None,
        git_branch=None,
        cases=results,
        pass_rate=(passed / len(results)) if results else 0.0,
        total_cost_usd=sum(case.trace.cost_usd for case in results),
        total_judge_cost_usd=sum(case.trace.judge_cost_usd for case in results),
        p50_latency_ms=_percentile(latencies, 50),
        p95_latency_ms=_percentile(latencies, 95),
        repeat=repeat,
    )


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Empty input is 0 so a crashed suite still serialises."""
    if not values:
        return 0.0
    ordered = sorted(values)
    # Rank is 1-based. p95 of 20 samples is the 19th value, not an interpolation,
    # which keeps the number stable when CI re-runs the same suite.
    rank = max(1, min(len(ordered), round(pct / 100 * len(ordered))))
    return ordered[rank - 1]
