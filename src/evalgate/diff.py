"""Compare a run with a committed baseline and apply gate thresholds.

A case that passed on main and fails on the PR is a regression. A case that
failed on main and still fails is pre-existing: it still counts against
`min_pass_rate`, but it is not a new regression. Cost and p95 gates catch
the silent failures that quality checks miss: same answers, twice the tokens
or twice the tail latency.
"""

from __future__ import annotations

from evalgate.config import GatesConfig
from evalgate.models import CaseFlip, CaseFlipStatus, DiffResult, RunResult


def diff_runs(
    baseline: RunResult | None,
    current: RunResult,
    gates: GatesConfig | None = None,
) -> DiffResult:
    """Return the gate verdict for `current`, optionally versus `baseline`."""
    active = gates or _gates_from_run(current)
    reasons: list[str] = []

    if current.pass_rate < active.min_pass_rate:
        reasons.append(
            f"pass rate {current.pass_rate:.1%} < min_pass_rate {active.min_pass_rate:.1%}"
        )

    flips: list[CaseFlip] = []
    pass_delta = 0.0
    cost_pct = 0.0
    latency_pct = 0.0
    baseline_rate = current.pass_rate

    if baseline is not None:
        baseline_rate = baseline.pass_rate
        pass_delta = current.pass_rate - baseline.pass_rate
        cost_pct = _pct_change(baseline.total_cost_usd, current.total_cost_usd)
        latency_pct = _pct_change(baseline.p95_latency_ms, current.p95_latency_ms)
        flips = _flips(baseline, current)

        if pass_delta < -active.max_pass_rate_drop:
            reasons.append(
                f"pass rate dropped {abs(pass_delta):.1%} "
                f"> max_pass_rate_drop {active.max_pass_rate_drop:.1%}"
            )
        if cost_pct > active.max_cost_increase_pct:
            reasons.append(
                f"cost rose {cost_pct:.1f}% > "
                f"max_cost_increase_pct {active.max_cost_increase_pct:.1f}%"
            )
        if latency_pct > active.max_p95_latency_increase_pct:
            reasons.append(
                f"p95 latency rose {latency_pct:.1f}% "
                f"> max_p95_latency_increase_pct {active.max_p95_latency_increase_pct:.1f}%"
            )

    return DiffResult(
        passed=not reasons,
        reasons=tuple(reasons),
        pass_rate_delta=pass_delta,
        cost_delta_pct=cost_pct,
        p95_latency_delta_pct=latency_pct,
        flips=tuple(flips),
        baseline_pass_rate=baseline_rate,
        current_pass_rate=current.pass_rate,
    )


def _gates_from_run(run: RunResult) -> GatesConfig:
    data = run.gates or {}
    return GatesConfig(
        min_pass_rate=float(data.get("min_pass_rate", 1.0)),
        max_pass_rate_drop=float(data.get("max_pass_rate_drop", 0.0)),
        max_cost_increase_pct=float(data.get("max_cost_increase_pct", 0.0)),
        max_p95_latency_increase_pct=float(data.get("max_p95_latency_increase_pct", 0.0)),
    )


def _pct_change(baseline: float, current: float) -> float:
    """Percent increase. A rise from zero is reported as 100% so the gate can fire."""
    if baseline == 0:
        return 0.0 if current == 0 else 100.0
    return (current - baseline) / baseline * 100.0


def _case_passed(run: RunResult) -> dict[str, bool]:
    """A case passes only if every repeat passed. One flake fails the case."""
    grouped: dict[str, list[bool]] = {}
    for case in run.cases:
        grouped.setdefault(case.case_id, []).append(case.passed)
    return {case_id: all(values) for case_id, values in grouped.items()}


def _flips(baseline: RunResult, current: RunResult) -> list[CaseFlip]:
    before = _case_passed(baseline)
    after = _case_passed(current)
    flips: list[CaseFlip] = []
    for case_id in sorted(set(before) | set(after)):
        old = before.get(case_id)
        new = after.get(case_id)
        status: CaseFlipStatus
        if old is None:
            status = "new"
        elif new is None:
            status = "removed"
        elif old and not new:
            status = "regression"
        elif not old and new:
            status = "improvement"
        else:
            status = "unchanged"
        flips.append(
            CaseFlip(
                case_id=case_id,
                status=status,
                baseline_passed=old,
                current_passed=new,
            )
        )
    return flips
