import os
from pathlib import Path

import pytest

from evalgate.config import load_suite
from evalgate.diff import diff_runs
from evalgate.runner import run_suite
from evalgate.storage import load_run

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "examples" / "support_mcp" / "suite.yaml"
BASELINE = ROOT / "examples" / "support_mcp" / "baselines" / "main.json"


@pytest.mark.asyncio
async def test_seeded_regression_fails_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALGATE_MOCK_REGRESSION", "1")
    suite = load_suite(SUITE)
    current = await run_suite(suite, concurrency=2)
    baseline = load_run(BASELINE)
    verdict = diff_runs(baseline, current, suite.gates)
    assert not verdict.passed
    assert any(flip.status == "regression" for flip in verdict.flips)
    assert os.environ["EVALGATE_MOCK_REGRESSION"] == "1"
