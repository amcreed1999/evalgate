"""GitHub-flavoured Markdown summary for `$GITHUB_STEP_SUMMARY` or a PR comment."""

from __future__ import annotations

from evalgate.models import DiffResult, RunResult


def render_markdown(result: RunResult, diff: DiffResult | None = None) -> str:
    lines = [
        f"# evalgate: {result.suite_name}",
        "",
        f"- Pass rate: **{result.pass_rate:.0%}**",
        f"- Cost: **${result.total_cost_usd:.6f}** (judge ${result.total_judge_cost_usd:.6f})",
        f"- Latency: p50 {result.p50_latency_ms:.0f} ms, p95 {result.p95_latency_ms:.0f} ms",
        "",
        "| Case | Result | Latency | Cost | Notes |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for case in result.cases:
        mark = "PASS" if case.passed else "FAIL"
        notes = "; ".join(score.reason for score in case.scores if not score.passed) or "ok"
        label = case.case_id if result.repeat == 1 else f"{case.case_id} #{case.repeat_index + 1}"
        lines.append(
            f"| {label} | {mark} | {case.trace.latency_ms:.0f} ms | "
            f"${case.trace.cost_usd:.6f} | {notes} |"
        )

    failed = [case for case in result.cases if not case.passed]
    if failed:
        lines.extend(["", "<details>", "<summary>Failed case traces</summary>", ""])
        for case in failed:
            lines.append(f"### {case.case_id}")
            lines.append("")
            lines.append(f"Output: {case.trace.output or '(empty)'}")
            for call in case.trace.tool_calls:
                lines.append(f"- `{call.name}` → {call.output}")
            for score in case.scores:
                if not score.passed:
                    lines.append(f"- {score.name}: {score.reason}")
            lines.append("")
        lines.extend(["</details>", ""])

    if diff is not None:
        verdict = "PASS" if diff.passed else "FAIL"
        lines.extend(
            [
                "",
                f"## Baseline diff: {verdict}",
                "",
                f"- Pass rate delta: {diff.pass_rate_delta:+.1%}",
                f"- Cost delta: {diff.cost_delta_pct:+.1f}%",
                f"- p95 latency delta: {diff.p95_latency_delta_pct:+.1f}%",
            ]
        )
        changed = [flip for flip in diff.flips if flip.status != "unchanged"]
        if changed:
            lines.append("")
            for flip in changed:
                lines.append(f"- `{flip.case_id}`: {flip.status}")
        if diff.reasons:
            lines.append("")
            for reason in diff.reasons:
                lines.append(f"- {reason}")
        lines.append("")
    return "\n".join(lines) + "\n"
