"""Zero-cost checks on the final text output."""

from __future__ import annotations

import re

from evalgate.config import (
    CaseConfig,
    ContainsScorerConfig,
    ExactScorerConfig,
    RegexScorerConfig,
)
from evalgate.models import Score, Trace


class TextScorer:
    name: str

    def __init__(
        self, config: ExactScorerConfig | ContainsScorerConfig | RegexScorerConfig
    ) -> None:
        self.config = config
        self.name = config.type

    async def score(self, case: CaseConfig, trace: Trace) -> Score:
        del case  # Text checks look only at the model/tool output.
        output = trace.output
        if isinstance(self.config, ExactScorerConfig):
            return _exact(output, self.config)
        if isinstance(self.config, ContainsScorerConfig):
            return _contains(output, self.config)
        return _regex(output, self.config)


def _exact(output: str, config: ExactScorerConfig) -> Score:
    left, right = output, config.value
    if not config.case_sensitive:
        left, right = left.lower(), right.lower()
    passed = left == right
    reason = "output matched exactly" if passed else "output did not match the expected text"
    return Score(name="exact", passed=passed, value=1.0 if passed else 0.0, reason=reason)


def _contains(output: str, config: ContainsScorerConfig) -> Score:
    haystack, needle = output, config.value
    if not config.case_sensitive:
        haystack, needle = haystack.lower(), needle.lower()
    passed = needle in haystack
    reason = (
        f"output contains {config.value!r}"
        if passed
        else f"output does not contain {config.value!r}"
    )
    return Score(name="contains", passed=passed, value=1.0 if passed else 0.0, reason=reason)


# Models often write typographic quotes, so "couldn’t" would miss "couldn't".
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "′": "'", "“": '"', "”": '"'})


def _regex(output: str, config: RegexScorerConfig) -> Score:
    pattern = config.pattern
    if config.normalize_quotes:
        output, pattern = output.translate(_QUOTES), pattern.translate(_QUOTES)
    try:
        matched = re.search(pattern, output) is not None
    except re.error as exc:
        return Score(name="regex", passed=False, value=0.0, reason=f"invalid pattern: {exc}")
    reason = (
        f"output matched /{config.pattern}/"
        if matched
        else f"output did not match /{config.pattern}/"
    )
    return Score(name="regex", passed=matched, value=1.0 if matched else 0.0, reason=reason)
