"""Rich table printed at the end of `evalgate run`."""

from __future__ import annotations

from rich.console import Console
from rich.table import Table

from evalgate.models import RunResult


def render_terminal(result: RunResult, console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title=f"{result.suite_name}  ({result.target_type}/{result.provider})")
    table.add_column("Case")
    table.add_column("Result")
    table.add_column("Latency", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Notes")

    for case in result.cases:
        mark = "[green]PASS[/green]" if case.passed else "[red]FAIL[/red]"
        notes = "; ".join(score.reason for score in case.scores if not score.passed) or "ok"
        table.add_row(
            case.case_id,
            mark,
            f"{case.trace.latency_ms:.0f} ms",
            f"${case.trace.cost_usd:.6f}",
            notes,
        )

    console.print(table)
    console.print(
        f"pass rate {result.pass_rate:.0%}   "
        f"cost ${result.total_cost_usd:.6f}   "
        f"p50 {result.p50_latency_ms:.0f} ms   "
        f"p95 {result.p95_latency_ms:.0f} ms"
    )
