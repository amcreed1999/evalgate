"""Self-contained HTML report. No CDN, so a CI artifact opens offline."""

from __future__ import annotations

from html import escape

from evalgate.models import DiffResult, RunResult


def render_html(result: RunResult, diff: DiffResult | None = None) -> str:
    rows = []
    for case in result.cases:
        mark = "PASS" if case.passed else "FAIL"
        notes = "; ".join(score.reason for score in case.scores if not score.passed) or "ok"
        calls = "".join(
            f"<li><code>{escape(call.name)}</code> {escape(call.output)}</li>"
            for call in case.trace.tool_calls
        )
        rows.append(
            "<tr class='{cls}'><td>{case}</td><td>{mark}</td><td>{lat:.0f} ms</td>"
            "<td>${cost:.6f}</td><td>{notes}</td></tr>"
            "<tr class='trace'><td colspan='5'><details><summary>trace</summary>"
            "<pre>{output}</pre><ul>{calls}</ul></details></td></tr>".format(
                cls="pass" if case.passed else "fail",
                case=escape(case.case_id),
                mark=mark,
                lat=case.trace.latency_ms,
                cost=case.trace.cost_usd,
                notes=escape(notes),
                output=escape(case.trace.output),
                calls=calls,
            )
        )

    diff_html = ""
    if diff is not None:
        reasons = "".join(f"<li>{escape(reason)}</li>" for reason in diff.reasons) or "<li>ok</li>"
        flips = "".join(
            f"<li><code>{escape(flip.case_id)}</code>: {escape(flip.status)}</li>"
            for flip in diff.flips
            if flip.status != "unchanged"
        )
        diff_html = (
            f"<h2>Baseline diff: {'PASS' if diff.passed else 'FAIL'}</h2>"
            f"<p>Pass rate {diff.pass_rate_delta:+.1%}, cost {diff.cost_delta_pct:+.1f}%, "
            f"p95 {diff.p95_latency_delta_pct:+.1f}%</p>"
            f"<ul>{reasons}{flips}</ul>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>evalgate: {escape(result.suite_name)}</title>
  <style>
    body {{ font-family: sans-serif; margin: 2rem; color: #1b1b1b; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border-bottom: 1px solid #ddd; padding: 0.4rem 0.6rem; text-align: left; }}
    tr.fail td {{ background: #fdecea; }}
    tr.pass td {{ background: #eef8f0; }}
    tr.trace td {{ background: #fafafa; }}
    pre {{ white-space: pre-wrap; }}
  </style>
</head>
<body>
  <h1>{escape(result.suite_name)}</h1>
  <p>Pass rate {result.pass_rate:.0%} · cost ${result.total_cost_usd:.6f} ·
     judge ${result.total_judge_cost_usd:.6f} ·
     p50 {result.p50_latency_ms:.0f} ms · p95 {result.p95_latency_ms:.0f} ms</p>
  <table>
    <thead><tr><th>Case</th><th>Result</th><th>Latency</th><th>Cost</th><th>Notes</th></tr></thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>
  {diff_html}
</body>
</html>
"""
