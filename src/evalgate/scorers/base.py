"""Scorer protocol.

Every scorer receives the case config and the Trace, and returns a Score.
Deterministic scorers ignore the case input; the judge needs it. Making
`score` async lets the judge call a model without a second runner path.
"""

from __future__ import annotations

from typing import Protocol

from evalgate.config import CaseConfig, ScorerConfig, SuiteConfig
from evalgate.models import Score, Trace


class Scorer(Protocol):
    name: str

    async def score(self, case: CaseConfig, trace: Trace) -> Score:
        """Return a pass/fail verdict for this case."""
        ...


def build_scorer(config: ScorerConfig, suite: SuiteConfig) -> Scorer:
    """Instantiate the scorer named by a validated config object."""
    kind = config.type
    if kind in {"exact", "contains", "regex"}:
        from evalgate.scorers.text import TextScorer

        return TextScorer(config)  # type: ignore[arg-type]
    if kind == "json_schema":
        from evalgate.scorers.schema import JsonSchemaScorer

        return JsonSchemaScorer(config, suite.suite_dir)  # type: ignore[arg-type]
    if kind in {"latency", "cost"}:
        from evalgate.scorers.budgets import BudgetScorer

        return BudgetScorer(config)  # type: ignore[arg-type]
    if kind == "mcp_tool_call":
        from evalgate.scorers.mcp_tools import McpToolCallScorer

        return McpToolCallScorer(config)  # type: ignore[arg-type]
    if kind == "llm_judge":
        from evalgate.scorers.llm_judge import LlmJudgeScorer

        return LlmJudgeScorer(config)  # type: ignore[arg-type]
    raise ValueError(f"unknown scorer type {kind!r}")
