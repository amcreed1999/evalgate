from pathlib import Path

import pytest

from evalgate.config import ConfigError, load_suite

ROOT = Path(__file__).resolve().parents[2]


def test_load_prompt_suite() -> None:
    suite = load_suite(ROOT / "examples" / "prompts.yaml")
    assert suite.name == "prompt-smoke"
    assert suite.target.type == "prompt"
    assert [case.id for case in suite.cases] == ["greeting", "json-status", "exact-policy"]
    assert suite.cases[0].scorers[0].type == "contains"


def test_missing_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_suite(ROOT / "examples" / "does-not-exist.yaml")


def test_duplicate_case_ids(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(
        """
name: dup
target: { type: prompt, provider: mock, model: mock }
cases:
  - id: a
    input: hi
  - id: a
    input: again
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unique"):
        load_suite(path)


def test_unknown_scorer(tmp_path: Path) -> None:
    path = tmp_path / "suite.yaml"
    path.write_text(
        """
name: bad
target: { type: prompt, provider: mock, model: mock }
cases:
  - id: a
    input: hi
    scorers:
      - type: not_a_scorer
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="invalid suite"):
        load_suite(path)
