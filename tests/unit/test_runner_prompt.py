from pathlib import Path

import pytest

from evalgate.config import load_suite
from evalgate.runner import run_suite

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_prompt_suite_passes_with_mock() -> None:
    suite = load_suite(ROOT / "examples" / "prompts.yaml")
    result = await run_suite(suite)
    assert result.pass_rate == 1.0
    assert all(case.passed for case in result.cases)
