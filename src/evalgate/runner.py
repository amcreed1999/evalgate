"""Async suite runner: bounded concurrency, retries, repeats, cost, percentiles.

Cases are independent, so they run under an asyncio.Semaphore. The semaphore
is the concurrency limit: without it a 200-case suite would open 200 HTTP
calls at once and trip provider rate limits. `--repeat N` re-runs each case
so a flaky prompt shows up as a pass rate below 1.0 instead of a lucky pass.

MCP and agent suites open one server session for the whole run. Spawning a
stdio server per case would dominate latency and hide the thing we measure.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime

from evalgate.config import AgentTarget, CaseConfig, McpTarget, PromptTarget, SuiteConfig
from evalgate.models import (
    CaseResult,
    ChatMessage,
    GenerateRequest,
    GenerateResult,
    ProviderName,
    RunResult,
    Score,
    TargetType,
    ToolSpec,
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
    if concurrency < 1:
        raise ProviderError("concurrency must be >= 1")
    if repeat < 1:
        raise ProviderError("repeat must be >= 1")

    started = datetime.now(UTC).isoformat()
    semaphore = asyncio.Semaphore(concurrency)

    if suite.target.type == "prompt":
        target = suite.target
        assert isinstance(target, PromptTarget)
        active = provider or build_provider(target.provider)
        results = await _gather_cases(
            suite,
            semaphore,
            repeat,
            lambda case, index: _run_prompt_case(suite, case, active, index, max_retries, sleep),
        )
        return summarise(suite, results, started, repeat=repeat)

    from evalgate.providers.mcp_client import McpSession

    mcp_config = suite.target.mcp
    async with McpSession(mcp_config, suite.suite_dir) as session:
        tools = await session.list_tools() if suite.target.type == "agent" else []
        active_provider: Provider | None = None
        if suite.target.type == "agent":
            agent_target = suite.target
            assert isinstance(agent_target, AgentTarget)
            active_provider = provider or build_provider(agent_target.provider)

        async def run_one(case: CaseConfig, index: int) -> CaseResult:
            if suite.target.type == "mcp":
                return await _run_mcp_case(suite, case, session, index)
            assert active_provider is not None
            return await _run_agent_case(
                suite, case, active_provider, session, tools, index, max_retries, sleep
            )

        results = await _gather_cases(suite, semaphore, repeat, run_one)
    return summarise(suite, results, started, repeat=repeat)


async def _gather_cases(
    suite: SuiteConfig,
    semaphore: asyncio.Semaphore,
    repeat: int,
    run_one: Callable[[CaseConfig, int], Awaitable[CaseResult]],
) -> list[CaseResult]:
    async def bound(case: CaseConfig, repeat_index: int) -> CaseResult:
        async with semaphore:
            return await run_one(case, repeat_index)

    tasks = [bound(case, index) for case in suite.cases for index in range(repeat)]
    return list(await asyncio.gather(*tasks))


async def _run_prompt_case(
    suite: SuiteConfig,
    case: CaseConfig,
    provider: Provider,
    repeat_index: int,
    max_retries: int,
    sleep: Sleep,
) -> CaseResult:
    target = suite.target
    assert isinstance(target, PromptTarget)
    case_provider = _case_provider(provider, case)
    started = time.perf_counter()
    try:
        generated = await generate_with_retry(
            case_provider,
            GenerateRequest(
                model=target.model,
                system=target.system_prompt,
                messages=(ChatMessage(role="user", content=case.input or ""),),
                max_tokens=target.max_tokens,
            ),
            max_retries=max_retries,
            sleep=sleep,
        )
        trace = _priced_trace(target.model, generated, (time.perf_counter() - started) * 1000)
    except Exception as exc:  # noqa: BLE001 — a case error is a failed case, not a crashed suite
        trace = Trace(output="", latency_ms=(time.perf_counter() - started) * 1000, error=str(exc))
    return await _finish_case(suite, case, trace, repeat_index)


async def _run_mcp_case(
    suite: SuiteConfig,
    case: CaseConfig,
    session: object,
    repeat_index: int,
) -> CaseResult:
    from evalgate.providers.mcp_client import McpSession

    assert isinstance(session, McpSession)
    assert isinstance(suite.target, McpTarget)
    started = time.perf_counter()
    try:
        call = await session.call_tool(case.tool or "", case.arguments)
        trace = Trace(
            output=call.output,
            tool_calls=(call,),
            latency_ms=(time.perf_counter() - started) * 1000,
            cost_usd=0.0,
            error=None,
        )
    except Exception as exc:  # noqa: BLE001
        trace = Trace(output="", latency_ms=(time.perf_counter() - started) * 1000, error=str(exc))
    return await _finish_case(suite, case, trace, repeat_index)


async def _run_agent_case(
    suite: SuiteConfig,
    case: CaseConfig,
    provider: Provider,
    session: object,
    tools: list[ToolSpec],
    repeat_index: int,
    max_retries: int,
    sleep: Sleep,
) -> CaseResult:
    from evalgate.providers.agent import run_agent
    from evalgate.providers.mcp_client import McpSession

    assert isinstance(session, McpSession)
    target = suite.target
    assert isinstance(target, AgentTarget)
    case_provider = _case_provider(provider, case)
    started = time.perf_counter()
    try:
        trace = await run_agent(
            provider=case_provider,
            session=session,
            tools=tools,
            model=target.model,
            system=target.system_prompt,
            user_input=case.input or "",
            max_turns=target.max_turns,
            max_tokens=target.max_tokens,
            max_retries=max_retries,
            sleep=sleep,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        cost = 0.0
        if trace.error is None:
            cost = cost_usd(
                target.model,
                trace.input_tokens,
                trace.output_tokens,
                trace.cache_read_tokens,
            )
        trace = replace(trace, latency_ms=latency_ms, cost_usd=cost)
    except Exception as exc:  # noqa: BLE001
        trace = Trace(output="", latency_ms=(time.perf_counter() - started) * 1000, error=str(exc))
    return await _finish_case(suite, case, trace, repeat_index)


def _case_provider(provider: Provider, case: CaseConfig) -> Provider:
    set_mock_output(case.id, case.mock_output)
    if isinstance(provider, MockProvider):
        return MockProvider(case_id=case.id)
    return provider


def _priced_trace(model: str, generated: GenerateResult, latency_ms: float) -> Trace:
    return Trace(
        output=generated.text,
        input_tokens=generated.input_tokens,
        output_tokens=generated.output_tokens,
        cache_read_tokens=generated.cache_read_tokens,
        latency_ms=latency_ms,
        cost_usd=cost_usd(
            model,
            generated.input_tokens,
            generated.output_tokens,
            generated.cache_read_tokens,
        ),
    )


async def _finish_case(
    suite: SuiteConfig, case: CaseConfig, trace: Trace, repeat_index: int
) -> CaseResult:
    scores = await score_trace(suite, case, trace)
    judge_cost = sum(score.judge_cost_usd for score in scores)
    if judge_cost:
        trace = replace(trace, judge_cost_usd=trace.judge_cost_usd + judge_cost)
    passed = bool(scores) and all(score.passed for score in scores)
    return CaseResult(
        case_id=case.id,
        passed=passed,
        scores=tuple(scores),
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
    provider: ProviderName = getattr(target, "provider", "mcp")
    model = str(getattr(target, "model", "") or "")
    target_type: TargetType = target.type
    return RunResult(
        schema_version=1,
        suite_name=suite.name,
        suite_path=str(suite.suite_dir),
        target_type=target_type,
        provider=provider,
        model=model,
        started_at=started,
        git_sha=None,
        git_branch=None,
        cases=tuple(results),
        pass_rate=(passed / len(results)) if results else 0.0,
        total_cost_usd=sum(case.trace.cost_usd for case in results),
        total_judge_cost_usd=sum(case.trace.judge_cost_usd for case in results),
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        repeat=repeat,
        gates=suite.gates.model_dump(),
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


# Kept so older tests that imported run_case still have a prompt-only entry point.
async def run_case(
    suite: SuiteConfig,
    case: CaseConfig,
    provider: Provider,
    *,
    repeat_index: int = 0,
    max_retries: int = 3,
    sleep: Sleep = asyncio.sleep,
) -> CaseResult:
    return await _run_prompt_case(suite, case, provider, repeat_index, max_retries, sleep)
