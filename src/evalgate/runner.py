"""Async suite runner: bounded concurrency, retries, repeats, cost, percentiles.

Cases are independent, so they run under an asyncio.Semaphore. The semaphore
is the concurrency limit: without it a 200-case suite would open 200 HTTP
calls at once and trip provider rate limits. `--repeat N` re-runs each case
so a flaky prompt shows up as a pass rate below 1.0 instead of a lucky pass.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from evalgate.config import CaseConfig, PromptTarget, SuiteConfig
from evalgate.models import (
    CaseResult,
    ChatMessage,
    GenerateRequest,
    GenerateResult,
    RunResult,
    Score,
    Trace,
)
from evalgate.pricing import cost_usd
from evalgate.providers.base import Provider, ProviderError, build_provider, is_retryable
from evalgate.providers.mock import MockProvider, set_mock_output
from evalgate.scorers.base import build_scorer

Sleep = Callable[[float], Awaitable[None]]


async def run_suite(
    suite: SuiteConfig,
    provider: Provider | None = None,
    *,
    concurrency: int = 4,
    repeat: int = 1,
    max_retries: int = 3,
    sleep: Sleep = asyncio.sleep,
) -> RunResult:
    """Run every case (and optional repeats) and return aggregate metrics."""
    if suite.target.type != "prompt":
        raise ProviderError(f"target type {suite.target.type!r} is not supported yet")
    if concurrency < 1:
        raise ProviderError("concurrency must be >= 1")
    if repeat < 1:
        raise ProviderError("repeat must be >= 1")

    target = suite.target
    assert isinstance(target, PromptTarget)
    active = provider or build_provider(target.provider)
    semaphore = asyncio.Semaphore(concurrency)
    started = datetime.now(UTC).isoformat()

    async def bound(case: CaseConfig, repeat_index: int) -> CaseResult:
        async with semaphore:
            return await run_case(
                suite,
                case,
                active,
                repeat_index=repeat_index,
                max_retries=max_retries,
                sleep=sleep,
            )

    tasks = [bound(case, index) for case in suite.cases for index in range(repeat)]
    results = list(await asyncio.gather(*tasks))
    # gather preserves task order, which is case order then repeat index.
    return summarise(suite, results, started, repeat=repeat)


async def run_case(
    suite: SuiteConfig,
    case: CaseConfig,
    provider: Provider,
    *,
    repeat_index: int = 0,
    max_retries: int = 3,
    sleep: Sleep = asyncio.sleep,
) -> CaseResult:
    """Call the model (with retries), price the tokens, then score the trace."""
    target = suite.target
    assert isinstance(target, PromptTarget)
    # Each concurrent mock case needs its own output slot. MockProvider is
    # otherwise stateless; case_id selects the scripted reply.
    case_provider: Provider = provider
    if isinstance(provider, MockProvider):
        case_provider = MockProvider(case_id=case.id)
    set_mock_output(case.id, case.mock_output)

    started = time.perf_counter()
    try:
        generated = await generate_with_retry(
            case_provider,
            GenerateRequest(
                model=target.model,
                system=target.system_prompt,
                messages=[ChatMessage(role="user", content=case.input)],
                max_tokens=target.max_tokens,
            ),
            max_retries=max_retries,
            sleep=sleep,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        trace = Trace(
            output=generated.text,
            input_tokens=generated.input_tokens,
            output_tokens=generated.output_tokens,
            cache_read_tokens=generated.cache_read_tokens,
            latency_ms=latency_ms,
            cost_usd=cost_usd(
                target.model,
                generated.input_tokens,
                generated.output_tokens,
                generated.cache_read_tokens,
            ),
        )
    except Exception as exc:  # noqa: BLE001 — a case error is a failed case, not a crashed suite
        trace = Trace(
            output="",
            latency_ms=(time.perf_counter() - started) * 1000,
            error=str(exc),
        )

    scores = await score_trace(suite, case, trace)
    passed = bool(scores) and all(score.passed for score in scores)
    return CaseResult(
        case_id=case.id,
        passed=passed,
        scores=scores,
        trace=trace,
        repeat_index=repeat_index,
    )


async def generate_with_retry(
    provider: Provider,
    request: GenerateRequest,
    *,
    max_retries: int,
    sleep: Sleep,
) -> GenerateResult:
    """Retry transient failures with exponential backoff: 0.5s, 1s, 2s, ..."""
    attempt = 0
    while True:
        try:
            return await provider.generate(request)
        except Exception as exc:
            if attempt >= max_retries or not is_retryable(exc):
                raise
            await sleep(0.5 * (2**attempt))
            attempt += 1


async def score_trace(suite: SuiteConfig, case: CaseConfig, trace: Trace) -> list[Score]:
    if trace.error:
        return [Score(name="runtime", passed=False, value=0.0, reason=trace.error)]
    scores: list[Score] = []
    for scorer_config in suite.scorers_for(case):
        scorer = build_scorer(scorer_config, suite)
        scores.append(await scorer.score(case, trace))
    return scores


def summarise(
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
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        repeat=repeat,
    )


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Empty input is 0 so a crashed suite still serialises.

    p95 is the latency most users feel on a bad day. A mean can hide one slow
    case; p95 moves when the tail moves, which is what a CI latency gate wants.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    # math.ceil, not round: round(2.5) is 2 in Python, which would pick the
    # wrong sample for an odd-length list.
    rank = max(1, min(len(ordered), math.ceil(pct / 100 * len(ordered))))
    return ordered[rank - 1]
