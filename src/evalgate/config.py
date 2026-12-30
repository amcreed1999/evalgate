"""Load and validate a YAML eval suite.

Pydantic discriminated unions (`type:` on targets and scorers) turn a loose
YAML file into typed objects. A typo such as `typ: regex` fails at load time
with a path, instead of being silently ignored at score time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator


class ConfigError(ValueError):
    """Raised when a suite file is missing, unreadable, or invalid."""


class PromptTarget(BaseModel):
    type: Literal["prompt"]
    provider: Literal["anthropic", "openai", "mock"]
    model: str
    system_prompt: str | None = None
    max_tokens: int = 1024


TargetConfig = Annotated[PromptTarget, Field(discriminator="type")]


class ExactScorerConfig(BaseModel):
    type: Literal["exact"]
    value: str
    case_sensitive: bool = True


class ContainsScorerConfig(BaseModel):
    type: Literal["contains"]
    value: str
    case_sensitive: bool = False


class RegexScorerConfig(BaseModel):
    type: Literal["regex"]
    pattern: str


class LatencyScorerConfig(BaseModel):
    type: Literal["latency"]
    max_ms: float


class CostScorerConfig(BaseModel):
    type: Literal["cost"]
    max_usd: float


class JsonSchemaScorerConfig(BaseModel):
    type: Literal["json_schema"]
    # Inline schema, or a path relative to the suite file.
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    schema_file: str | None = None
    # When set, validate that MCP tool's structured return instead of the text.
    tool: str | None = None

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def _schema_source(self) -> JsonSchemaScorerConfig:
        if self.schema_ is None and self.schema_file is None:
            raise ValueError("json_schema scorer needs `schema` or `schema_file`")
        return self


ScorerConfig = Annotated[
    ExactScorerConfig
    | ContainsScorerConfig
    | RegexScorerConfig
    | JsonSchemaScorerConfig
    | LatencyScorerConfig
    | CostScorerConfig,
    Field(discriminator="type"),
]


class DefaultsConfig(BaseModel):
    scorers: list[ScorerConfig] = Field(default_factory=list)


class GatesConfig(BaseModel):
    """Suite-level pass/fail rules applied after every case has been scored."""

    min_pass_rate: float = 1.0
    max_pass_rate_drop: float = 0.0
    max_cost_increase_pct: float = 0.0
    max_p95_latency_increase_pct: float = 0.0


class CaseConfig(BaseModel):
    id: str
    input: str
    scorers: list[ScorerConfig] = Field(default_factory=list)
    # Offline stand-in for the model. Ignored unless the provider is `mock`.
    mock_output: str | None = None


class SuiteConfig(BaseModel):
    name: str
    description: str | None = None
    target: TargetConfig
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    gates: GatesConfig = Field(default_factory=GatesConfig)
    cases: list[CaseConfig]
    # Directory of the YAML file. Relative schema paths resolve from here.
    suite_dir: Path = Field(default_factory=Path.cwd)

    model_config = {"arbitrary_types_allowed": True}

    @model_validator(mode="after")
    def _cases_ok(self) -> SuiteConfig:
        if not self.cases:
            raise ValueError("suite must contain at least one case")
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("case ids must be unique")
        return self

    def scorers_for(self, case: CaseConfig) -> list[ScorerConfig]:
        """Defaults run first, then case scorers. Later scorers can tighten a check."""
        return [*self.defaults.scorers, *case.scorers]


def load_suite(path: str | Path) -> SuiteConfig:
    """Read a YAML suite and return a validated SuiteConfig."""
    suite_path = Path(path)
    if not suite_path.is_file():
        raise ConfigError(f"suite file not found: {suite_path}")
    try:
        raw = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {suite_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"suite {suite_path} must be a YAML mapping")
    try:
        suite = SuiteConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid suite {suite_path}:\n{exc}") from exc
    suite.suite_dir = suite_path.parent.resolve()
    return suite
