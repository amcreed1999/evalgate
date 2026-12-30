import asyncio
from pathlib import Path

import pytest

from evalgate.config import load_suite
from evalgate.models import GenerateRequest, GenerateResult
from evalgate.runner import generate_with_retry, percentile, run_suite

ROOT = Path(__file__).resolve().parents[2]


class RateLimitError(Exception):
    status_code = 429


class FlakyProvider:
    name = "mock"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        self.calls += 1
        if self.calls <= self.failures:
            raise RateLimitError("slow down")
        return GenerateResult(text="ok", tool_calls=(), input_tokens=1, output_tokens=1)


@pytest.mark.asyncio
async def test_retry_recovers_from_rate_limit() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    provider = FlakyProvider(failures=2)
    result = await generate_with_retry(
        provider,
        GenerateRequest(model="mock", messages=[]),
        max_retries=3,
        sleep=fake_sleep,
    )
    assert result.text == "ok"
    assert provider.calls == 3
    assert sleeps == [0.5, 1.0]


@pytest.mark.asyncio
async def test_retry_gives_up() -> None:
    async def fake_sleep(seconds: float) -> None:
        del seconds

    provider = FlakyProvider(failures=5)
    with pytest.raises(RateLimitError):
        await generate_with_retry(
            provider,
            GenerateRequest(model="mock", messages=[]),
            max_retries=2,
            sleep=fake_sleep,
        )
    assert provider.calls == 3


def test_percentile_nearest_rank() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50) == 30.0
    assert percentile([], 95) == 0.0


@pytest.mark.asyncio
async def test_twenty_cases_run_concurrently(tmp_path: Path) -> None:
    cases = "\n".join(
        f"""
  - id: case-{index}
    input: ping {index}
    mock_output: pong {index}
    scorers:
      - type: contains
        value: pong
"""
        for index in range(20)
    )
    path = tmp_path / "suite.yaml"
    path.write_text(
        f"""
name: twenty
target: {{ type: prompt, provider: mock, model: mock }}
cases:
{cases}
""",
        encoding="utf-8",
    )
    suite = load_suite(path)
    started = asyncio.get_event_loop().time()
    result = await run_suite(suite, concurrency=8, repeat=1)
    elapsed = asyncio.get_event_loop().time() - started
    assert result.pass_rate == 1.0
    assert len(result.cases) == 20
    assert result.total_cost_usd > 0
    assert elapsed < 5


@pytest.mark.asyncio
async def test_repeat_records_each_attempt() -> None:
    suite = load_suite(ROOT / "examples" / "prompts.yaml")
    result = await run_suite(suite, concurrency=2, repeat=2)
    assert result.repeat == 2
    assert len(result.cases) == len(suite.cases) * 2
    assert {case.repeat_index for case in result.cases} == {0, 1}
