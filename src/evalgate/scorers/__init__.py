"""Scorer registry. YAML `type:` selects the implementation."""

from evalgate.scorers.base import Scorer, build_scorer

__all__ = ["Scorer", "build_scorer"]
