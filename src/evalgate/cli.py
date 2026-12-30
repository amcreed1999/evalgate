"""Typer CLI. Exit codes: 0 pass, 1 gate/regression failure, 2 config or runtime error."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from evalgate.config import ConfigError, load_suite
from evalgate.providers.base import ProviderError
from evalgate.reporters.terminal import render_terminal
from evalgate.runner import run_suite

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    help="Regression-test LLM prompts, MCP servers, and agents.",
)
console = Console(stderr=True)


@app.callback()
def _root() -> None:
    """evalgate command group."""


@app.command("run")
def run_command(
    suite_path: Annotated[Path, typer.Argument(help="YAML suite file")],
    concurrency: Annotated[int, typer.Option(help="Max cases in flight")] = 4,
    repeat: Annotated[int, typer.Option(help="Re-run each case N times")] = 1,
) -> None:
    """Run a suite and print a terminal report."""
    try:
        suite = load_suite(suite_path)
        result = asyncio.run(run_suite(suite, concurrency=concurrency, repeat=repeat))
    except (ConfigError, ProviderError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(2) from exc

    render_terminal(result, Console())
    min_pass = suite.gates.min_pass_rate
    raise typer.Exit(0 if result.pass_rate >= min_pass else 1)
