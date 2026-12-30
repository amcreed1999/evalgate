import { origin } from "@origin/ci";

// Origin CI for this repository. GitHub Actions workflows live alongside this
// file for clones hosted on GitHub. Each step is a separate shell, so PATH is
// set inside every step that calls uv.
const uv = 'export PATH="$HOME/.local/bin:$PATH"';

origin({
  on: { pull_request: true, push: { branches: ["main"] } },
  jobs: {
    test: {
      steps: [
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        `${uv}; uv python install 3.12`,
        `${uv}; uv sync --locked --group dev`,
        `${uv}; uv run ruff check .`,
        `${uv}; uv run ruff format --check .`,
        `${uv}; uv run mypy src/evalgate`,
        `${uv}; uv run pytest`,
      ],
    },
    evalGate: {
      needs: ["test"],
      steps: [
        "curl -LsSf https://astral.sh/uv/install.sh | sh",
        `${uv}; uv python install 3.12`,
        `${uv}; uv sync --locked`,
        `${uv}; uv run evalgate run examples/support_mcp/suite_mcp.yaml --baseline examples/support_mcp/baselines/mcp.json`,
        `${uv}; uv run evalgate run examples/support_mcp/suite.yaml --baseline examples/support_mcp/baselines/main.json --markdown-out eval-summary.md --html-out eval-report.html`,
      ],
    },
  },
});
