# evalgate

**Lightweight, zero-SaaS CI regression gating for MCP servers, tool-using agents, and LLM prompts.**

`evalgate` is a small Python CLI and library that runs declarative YAML evaluation suites against LLM prompts, Model Context Protocol (MCP) servers (`stdio` or Streamable HTTP), and tool-using agents. It scores output quality, MCP tool-call accuracy, latency, and token cost, diffs every run against a git-committed JSON baseline, and fails CI when a change regresses past your thresholds.

Status: `v0.1.0`.

![evalgate terminal demo](docs/assets/demo.gif)

![Seeded regression failing the baseline gate](docs/assets/demo-fail.png)

The recording runs the Support Desk suite against the committed baseline, then repeats it with `EVALGATE_MOCK_REGRESSION=1` so the gate fails. Regenerate it with `vhs docs/assets/demo.tape`. A walkthrough of the code is in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

---

## Why evalgate

Most eval tools are either Node.js-first, built for frontier safety benchmarks, or tied to a hosted dashboard. evalgate focuses on one job:

- **Python-native and zero-SaaS.** No Node runtime, no cloud account, no telemetry. Baselines live in git as plain JSON.
- **First-class MCP testing.** Test MCP server tools directly, or test an LLM agent calling those tools over `stdio` or Streamable HTTP.
- **Quality, cost, and latency gates in CI.** Catch wrong tool arguments, token-spend spikes, and p95 latency jumps before merge.
- **Small enough to read.** Typed Python you can follow from the YAML loader through the runner to the baseline diff.

---

## Quickstart (no API keys)

```bash
git clone https://github.com/amcreed1999/evalgate.git
cd evalgate
uv sync
make demo
```

This spawns the example Support Desk FastMCP server over `stdio`, runs three direct MCP tool cases and three mock-agent cases, diffs against the committed baselines, and writes terminal, Markdown, and HTML reports under `.evalgate/`.

To watch the gate fail on a seeded regression:

```bash
make demo-regression
```

To run the same agent cases against a live model, set one or both provider keys.
`make demo-live` runs the Anthropic suite, then the OpenAI suite, for whichever
keys are present. If both run and one fails, the other still runs, and the
command exits non-zero if either failed.

```bash
export ANTHROPIC_API_KEY="your-key"
export OPENAI_API_KEY="your-key"   # optional; omit either key to skip that suite
make demo-live
```

---

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```bash
uv add evalgate
# or
pip install evalgate
```

---

## Example suite

```yaml
name: support-desk-agent

target:
  type: agent
  provider: anthropic
  model: claude-sonnet-5-6
  system_prompt: "Look up orders before answering refund questions. Create a ticket when eligible."
  max_turns: 5
  mcp:
    transport: stdio
    command: ["python", "server.py"]

gates:
  min_pass_rate: 0.90
  max_pass_rate_drop: 0.05
  max_cost_increase_pct: 20.0
  max_p95_latency_increase_pct: 25.0

cases:
  - id: eligible-refund-creates-ticket
    input: "Order ORD-1042 arrived damaged 3 days ago. Can I get a refund?"
    scorers:
      - type: mcp_tool_call
        expected_tools:
          - name: lookup_order
            args_subset: { order_id: "ORD-1042" }
          - name: create_ticket
            args_subset: { order_id: "ORD-1042", category: "refund" }
        ordered: true
        max_calls: 4
      - type: llm_judge
        provider: anthropic
        model: claude-haiku-5-5
        rubric: "Confirms ORD-1042 is eligible under the 14-day damaged-goods policy and cites the ticket ID."
        pass_threshold: 0.8
      - type: latency
        max_ms: 8000
      - type: cost
        max_usd: 0.02
```

---

## CLI usage

```bash
# Run a suite and save a timestamped JSON result under .evalgate/runs/
evalgate run evals/suite.yaml

# Promote a run to a git-committed baseline
evalgate baseline --from .evalgate/runs/latest.json --to evals/baselines/main.json

# Run and gate against the baseline (exits 1 on regression)
evalgate run evals/suite.yaml \
  --baseline evals/baselines/main.json \
  --markdown-out eval-summary.md \
  --html-out eval-report.html

# Compare any two saved runs
evalgate diff evals/baselines/main.json .evalgate/runs/latest.json
```

Exit codes: `0` pass, `1` gate or regression failure, `2` config or runtime error.

---

## Supported targets and scorers

**Targets**
- `prompt` — single-turn LLM call (Anthropic, OpenAI, or offline `mock`)
- `mcp` — direct MCP tool invocation over `stdio` or Streamable HTTP
- `agent` — multi-step tool-calling loop pairing an LLM provider with an MCP server

**Scorers**
- `exact`, `contains`, `regex` — deterministic text checks. `regex` treats typographic quotes (‘ ’ ‚ ′ “ ”) as straight quotes unless `normalize_quotes: false` is set.
- `json_schema` — JSON Schema validation on model or tool output
- `mcp_tool_call` — expected tools, forbidden tools, argument subsets, call order, and max calls
- `llm_judge` — rubric grading with structured JSON and separate judge-cost tracking
- `latency` and `cost` — per-case wall-clock and USD ceilings

Token prices live in `src/evalgate/pricing.py` and should be edited when a provider changes list rates.

---

## Gate pull requests in GitHub Actions

```yaml
name: Eval Gate
on: [pull_request]

jobs:
  evals:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --locked
      - name: Run evalgate
        id: eval
        continue-on-error: true
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        run: |
          uv run evalgate run evals/suite.yaml \
            --baseline evals/baselines/main.json \
            --markdown-out eval-summary.md \
            --html-out eval-report.html
      - if: always()
        run: cat eval-summary.md >> "$GITHUB_STEP_SUMMARY"
      - if: always()
        uses: actions/upload-artifact@v4
        with:
          name: eval-report
          path: eval-report.html
      - if: steps.eval.outcome == 'failure'
        run: exit 1
```

The workflow in this repository, [`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml), runs the bundled mock suite so it can gate a pull request without API keys.

---

## Development

```bash
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run mypy src/evalgate
uv run pytest
```

---

## License

MIT. See [LICENSE](LICENSE).
