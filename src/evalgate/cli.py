"""Typer CLI. Exit codes: 0 pass, 1 gate/regression failure, 2 config or runtime error."""

from __future__ import annotations

import asyncio
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from evalgate.config import ConfigError, GatesConfig, load_suite
from evalgate.diff import diff_runs
from evalgate.models import RunResult
from evalgate.providers.base import ProviderError
from evalgate.reporters.html import render_html
from evalgate.reporters.markdown import render_markdown
from evalgate.reporters.terminal import render_terminal
from evalgate.runner import run_suite
from evalgate.storage import StorageError, load_run, save_run, write_baseline

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Regression-test LLM prompts, MCP servers, and agents.",
)
err = Console(stderr=True)


@app.callback()
def _root() -> None:
    """evalgate command group."""


@app.command("run")
def run_command(
    suite_path: Annotated[Path, typer.Argument(help="YAML suite file")],
    concurrency: Annotated[int, typer.Option(help="Max cases in flight")] = 4,
    repeat: Annotated[int, typer.Option(help="Re-run each case N times")] = 1,
    baseline: Annotated[Path | None, typer.Option(help="Committed baseline JSON")] = None,
    markdown_out: Annotated[Path | None, typer.Option(help="Write a Markdown report")] = None,
    html_out: Annotated[Path | None, typer.Option(help="Write an HTML report")] = None,
) -> None:
    """Run a suite, save the JSON artifact, and optionally gate on a baseline."""
    try:
        suite = load_suite(suite_path)
        result = asyncio.run(run_suite(suite, concurrency=concurrency, repeat=repeat))
        result = _attach_git(result)
        save_run(result)
        baseline_run = load_run(baseline) if baseline is not None else None
        verdict = diff_runs(baseline_run, result, suite.gates)
    except (ConfigError, ProviderError, StorageError) as exc:
        err.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc
    except Exception as exc:  # noqa: BLE001
        err.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc

    render_terminal(result, Console(), verdict if baseline is not None else None)
    if baseline is None and not verdict.passed:
        for reason in verdict.reasons:
            Console().print(reason)
    _write_reports(result, verdict if baseline is not None else None, markdown_out, html_out)
    raise typer.Exit(0 if verdict.passed else 1)


@app.command("baseline")
def baseline_command(
    source: Annotated[Path, typer.Option("--from", help="Run JSON to promote")],
    destination: Annotated[Path, typer.Option("--to", help="Baseline path to write")],
) -> None:
    """Promote a run JSON to a git-committed baseline."""
    try:
        written = write_baseline(source, destination)
    except StorageError as exc:
        err.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc
    Console().print(f"wrote baseline {written}")


@app.command("diff")
def diff_command(
    baseline_path: Annotated[Path, typer.Argument(help="Baseline JSON")],
    current_path: Annotated[Path, typer.Argument(help="Current run JSON")],
    markdown_out: Annotated[Path | None, typer.Option(help="Write a Markdown report")] = None,
    html_out: Annotated[Path | None, typer.Option(help="Write an HTML report")] = None,
) -> None:
    """Compare two saved runs and exit 1 if gates fail."""
    try:
        baseline = load_run(baseline_path)
        current = load_run(current_path)
        verdict = diff_runs(baseline, current, _gates_from(current))
    except StorageError as exc:
        err.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc
    render_terminal(current, Console(), verdict)
    _write_reports(current, verdict, markdown_out, html_out)
    raise typer.Exit(0 if verdict.passed else 1)


@app.command("report")
def report_command(
    run_path: Annotated[Path, typer.Argument(help="Run JSON")],
    markdown_out: Annotated[Path | None, typer.Option(help="Write a Markdown report")] = None,
    html_out: Annotated[Path | None, typer.Option(help="Write an HTML report")] = None,
) -> None:
    """Render a saved run as terminal, Markdown, or HTML."""
    try:
        result = load_run(run_path)
    except StorageError as exc:
        err.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc
    render_terminal(result, Console())
    _write_reports(result, None, markdown_out, html_out)


@app.command("init")
def init_command(
    directory: Annotated[Path, typer.Argument(help="Directory to create")] = Path("evals"),
) -> None:
    """Write a starter suite file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "suite.yaml"
    if path.exists():
        err.print(f"[red]error:[/red] {path} already exists")
        raise typer.Exit(2)
    path.write_text(_STARTER_SUITE, encoding="utf-8")
    Console().print(f"wrote {path}")


def _write_reports(
    result: RunResult,
    verdict: object,
    markdown_out: Path | None,
    html_out: Path | None,
) -> None:
    from evalgate.models import DiffResult

    diff = verdict if isinstance(verdict, DiffResult) else None
    if markdown_out is not None:
        markdown_out.write_text(render_markdown(result, diff), encoding="utf-8")
    if html_out is not None:
        html_out.write_text(render_html(result, diff), encoding="utf-8")


def _attach_git(result: RunResult) -> RunResult:
    return replace(
        result,
        git_sha=_git("rev-parse", "HEAD"),
        git_branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
    )


def _git(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _gates_from(run: RunResult) -> GatesConfig:
    data = run.gates or {}
    return GatesConfig(
        min_pass_rate=float(data.get("min_pass_rate", 1.0)),
        max_pass_rate_drop=float(data.get("max_pass_rate_drop", 0.0)),
        max_cost_increase_pct=float(data.get("max_cost_increase_pct", 0.0)),
        max_p95_latency_increase_pct=float(data.get("max_p95_latency_increase_pct", 0.0)),
    )


_STARTER_SUITE = """\
name: starter
target:
  type: prompt
  provider: mock
  model: mock
cases:
  - id: hello
    input: Say hello.
    mock_output: Hello from evalgate.
    scorers:
      - type: contains
        value: Hello
"""
