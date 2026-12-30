"""Per-case latency and cost ceilings.

These scorers do not call a model. They read numbers the runner already
measured: wall-clock milliseconds for the whole case, and USD from the
pricing table. Suite-level budgets live in `gates` and are checked later.
"""

from __future__ import annotations

from evalgate.config import CaseConfig, CostScorerConfig, LatencyScorerConfig
from evalgate.models import Score, Trace


class BudgetScorer:
    name: str

    def __init__(self, config: LatencyScorerConfig | CostScorerConfig) -> None:
        self.config = config
        self.name = config.type

    async def score(self, case: CaseConfig, trace: Trace) -> Score:
        del case
        if isinstance(self.config, LatencyScorerConfig):
            passed = trace.latency_ms <= self.config.max_ms
            reason = (
                f"latency {trace.latency_ms:.0f} ms <= {self.config.max_ms:.0f} ms"
                if passed
                else f"latency {trace.latency_ms:.0f} ms > {self.config.max_ms:.0f} ms"
            )
            value = 1.0 if passed else 0.0
            return Score(name="latency", passed=passed, value=value, reason=reason)

        passed = trace.cost_usd <= self.config.max_usd
        reason = (
            f"cost ${trace.cost_usd:.6f} <= ${self.config.max_usd:.6f}"
            if passed
            else f"cost ${trace.cost_usd:.6f} > ${self.config.max_usd:.6f}"
        )
        return Score(name="cost", passed=passed, value=1.0 if passed else 0.0, reason=reason)
