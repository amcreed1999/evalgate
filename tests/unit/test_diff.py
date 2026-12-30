from pathlib import Path

from evalgate.config import GatesConfig
from evalgate.diff import diff_runs
from evalgate.models import CaseResult, RunResult, Trace
from evalgate.storage import load_run, save_run, write_baseline


def _run(pass_map: dict[str, bool], cost: float, p95: float) -> RunResult:
    cases = tuple(
        CaseResult(
            case_id=case_id,
            passed=passed,
            scores=(),
            trace=Trace(output="ok", latency_ms=p95, cost_usd=cost / max(len(pass_map), 1)),
        )
        for case_id, passed in pass_map.items()
    )
    passed = sum(1 for case in cases if case.passed)
    return RunResult(
        schema_version=1,
        suite_name="demo",
        suite_path="suite.yaml",
        target_type="prompt",
        provider="mock",
        model="mock",
        started_at="now",
        git_sha=None,
        git_branch=None,
        cases=cases,
        pass_rate=passed / len(cases),
        total_cost_usd=cost,
        total_judge_cost_usd=0.0,
        p50_latency_ms=p95,
        p95_latency_ms=p95,
        gates={
            "min_pass_rate": 1.0,
            "max_pass_rate_drop": 0.0,
            "max_cost_increase_pct": 20.0,
            "max_p95_latency_increase_pct": 25.0,
        },
    )


GATES = GatesConfig(
    min_pass_rate=1.0,
    max_pass_rate_drop=0.0,
    max_cost_increase_pct=20.0,
    max_p95_latency_increase_pct=25.0,
)


def test_regression_fails_gate() -> None:
    baseline = _run({"a": True, "b": True}, cost=1.0, p95=100)
    current = _run({"a": True, "b": False}, cost=1.0, p95=100)
    verdict = diff_runs(baseline, current, GATES)
    assert not verdict.passed
    assert any(flip.status == "regression" and flip.case_id == "b" for flip in verdict.flips)


def test_cost_spike_fails_gate() -> None:
    baseline = _run({"a": True}, cost=1.0, p95=100)
    current = _run({"a": True}, cost=1.5, p95=100)
    verdict = diff_runs(baseline, current, GATES)
    assert not verdict.passed
    assert any("cost rose" in reason for reason in verdict.reasons)


def test_small_latency_increase_passes() -> None:
    baseline = _run({"a": True}, cost=1.0, p95=100)
    current = _run({"a": True}, cost=1.0, p95=110)
    verdict = diff_runs(baseline, current, GATES)
    assert verdict.passed


def test_preexisting_failure_is_not_a_new_regression() -> None:
    baseline = _run({"a": False}, cost=1.0, p95=100)
    current = _run({"a": False}, cost=1.0, p95=100)
    loose = GatesConfig(min_pass_rate=0.0, max_pass_rate_drop=0.0)
    verdict = diff_runs(baseline, current, loose)
    assert verdict.passed
    assert verdict.flips[0].status == "unchanged"


def test_storage_roundtrip(tmp_path: Path) -> None:
    original = _run({"a": True}, cost=0.2, p95=12)
    path = save_run(original, tmp_path)
    loaded = load_run(path)
    assert loaded.suite_name == "demo"
    assert loaded.cases[0].case_id == "a"
    baseline = write_baseline(path, tmp_path / "main.json")
    assert load_run(baseline).pass_rate == 1.0
