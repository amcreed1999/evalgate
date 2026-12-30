# Code walkthrough

Read the package in this order. Each section names the idea to take away, then points at the code that implements it.

## 1. Suite config — [`src/evalgate/config.py`](../src/evalgate/config.py)

A suite is YAML, but the runner never sees raw dicts. [`load_suite`](../src/evalgate/config.py) parses the file and [`SuiteConfig`](../src/evalgate/config.py) validates it with Pydantic discriminated unions: the `type:` field on the target and on each scorer selects the model. A misspelled scorer fails at load time.

Three targets:

- `prompt` — one model call, no tools.
- `mcp` — call a tool on the server directly. Fast, free, and deterministic.
- `agent` — a model plus an MCP server. The model chooses tools; evalgate records the trace.

Relative paths (MCP `cwd`, `schema_file`) resolve from the suite file's directory, stored on `suite_dir`.

## 2. Runtime records — [`src/evalgate/models.py`](../src/evalgate/models.py)

Config types describe the input file. Dataclasses describe what happened:

- [`Trace`](../src/evalgate/models.py) is the only object scorers read: final text, tool calls, tokens, latency, app cost, judge cost.
- [`ToolCall`](../src/evalgate/models.py) is one completed MCP invocation, including `is_error`. MCP reports tool failure as a result, not an exception, so the agent can read the error and try again.
- [`RunResult`](../src/evalgate/models.py) is the JSON artifact written under `.evalgate/runs/`.

Every record is a frozen dataclass with tuple fields. When the runner needs to add latency or cost later, it builds a copy with `dataclasses.replace`. Fixed vocabularies such as provider names, target types, stop reasons, and case-flip statuses are `Literal` types. Tool arguments, schemas, and structured output use the `JSONValue` and `JSONObject` aliases. `__post_init__` rejects a score outside 0..1 and negative tokens, latency, or cost.

## 3. Providers — [`src/evalgate/providers/`](../src/evalgate/providers/)

[`Provider`](../src/evalgate/providers/base.py) is a Protocol with one method, `generate`. The runner depends on that shape, not on Anthropic or OpenAI.

- [`MockProvider`](../src/evalgate/providers/mock.py) returns scripted prompt text, or drives the Support Desk tool policy for agent cases. `EVALGATE_MOCK_REGRESSION=1` skips `create_ticket` so the gate has a failure to catch.
- [`AnthropicProvider`](../src/evalgate/providers/anthropic.py) maps Messages API content blocks and `usage.input_tokens` / `output_tokens` / `cache_read_input_tokens`.
- [`OpenAIProvider`](../src/evalgate/providers/openai.py) uses the Responses API (`responses.create`) with function tools. Reasoning items are replayed via opaque `provider_state` on assistant messages (`store=False`). `input_tokens` includes cached tokens, so the adapter subtracts `cached_tokens` before pricing.

[`is_retryable`](../src/evalgate/providers/base.py) treats 429 and 5xx as transient. [`generate_with_retry`](../src/evalgate/runner.py) backs off 0.5s, 1s, 2s.

## 4. MCP client — [`src/evalgate/providers/mcp_client.py`](../src/evalgate/providers/mcp_client.py)

MCP is JSON-RPC with a tool schema. The official SDK client hides the framing.

**stdio.** [`McpSession`](../src/evalgate/providers/mcp_client.py) builds `StdioServerParameters` and the SDK spawns the server. The client writes requests to the child's stdin and reads responses from stdout. That is why a stdio server must not print to stdout: the banner would corrupt the protocol stream. The demo server passes `show_banner=False`. One session stays open for the suite; a lock serializes calls because one pipe cannot carry two interleaved requests.

**Streamable HTTP.** The same session takes a URL such as `http://127.0.0.1:8000/mcp`. The SDK POSTs JSON-RPC and reads either a JSON body or an SSE stream. No subprocess. This is the transport you use for a server that is already running.

After connect, [`list_tools`](../src/evalgate/providers/mcp_client.py) returns each tool's name, description, and JSON Schema. [`call_tool`](../src/evalgate/providers/mcp_client.py) records text, MCP `structuredContent`, error flag, and latency. `structuredContent` is the only source of structured data, so text that looks like JSON stays text. The demo tools return dicts, which FastMCP sends as `structuredContent`.

## 5. Agent loop — [`src/evalgate/providers/agent.py`](../src/evalgate/providers/agent.py)

[`run_agent`](../src/evalgate/providers/agent.py) is the whole agent:

1. Send the conversation and the MCP tool list to the provider.
2. If the model returns tool calls, execute them on the MCP session and append `tool` messages.
3. Stop when the model returns text with no tool calls, or when `max_turns` is hit.

Anthropic wants `input_schema`; OpenAI wants `function.parameters`. Both adapters translate from [`ToolSpec`](../src/evalgate/models.py), which was copied from the MCP schema. The loop itself does not branch on provider.

## 6. Scorers — [`src/evalgate/scorers/`](../src/evalgate/scorers/)

[`build_scorer`](../src/evalgate/scorers/base.py) maps YAML `type:` to a scorer. Every scorer returns a [`Score`](../src/evalgate/models.py) with `passed`, a 0..1 `value`, and a `reason`.

- Text checks in [`text.py`](../src/evalgate/scorers/text.py) are free and deterministic. `regex` treats typographic quotes as straight ones, so `couldn't` also matches `couldn’t`. Set `normalize_quotes: false` to match them exactly.
- [`JsonSchemaScorer`](../src/evalgate/scorers/schema.py) validates model text or one tool's `structuredContent` against Draft 2020-12, the same dialect MCP uses. For older servers that only return JSON as text, set `parse_text_json: true` alongside `tool`.
- [`McpToolCallScorer`](../src/evalgate/scorers/mcp_tools.py) checks the trajectory: expected tools, `args_subset`, optional `args_schema`, forbidden tools, order, max calls, and tool errors. Prefer this over a judge when the requirement is "look up the order before opening a ticket".
- [`LlmJudgeScorer`](../src/evalgate/scorers/llm_judge.py) sends the input, output, rubric, and optional tool trace to a judge model and requires JSON `{"score", "passed", "reason"}`. The case passes when `score >= pass_threshold`. Judge tokens land on `Score.judge_cost_usd` and the runner folds them into `Trace.judge_cost_usd`, separate from app cost. Use a different model from the system under test when you can; a model grading itself tends to agree with itself.
- [`BudgetScorer`](../src/evalgate/scorers/budgets.py) compares the case's wall-clock milliseconds and USD to per-case ceilings.

## 7. Cost and latency — [`src/evalgate/pricing.py`](../src/evalgate/pricing.py) and [`src/evalgate/runner.py`](../src/evalgate/runner.py)

Latency is wall clock around the case: `time.perf_counter()` before the provider or MCP call, again after. Suite p50 and p95 use nearest-rank percentiles in [`percentile`](../src/evalgate/runner.py). p95 is the gate metric because a mean can hide one slow case.

Cost is tokens times the list price in [`PRICES`](../src/evalgate/pricing.py), divided by one million. Unknown models raise. A silent `$0` would make a cost gate pass by accident. Edit the table when a provider changes prices; evalgate does not fetch prices at runtime.

The runner executes cases under an `asyncio.Semaphore` ([`run_suite`](../src/evalgate/runner.py)). `--repeat N` re-runs each case. A case counts as passed only if every repeat passed.

## 8. Baselines and gates — [`src/evalgate/storage.py`](../src/evalgate/storage.py) and [`src/evalgate/diff.py`](../src/evalgate/diff.py)

[`save_run`](../src/evalgate/storage.py) writes a schema-versioned JSON file and refreshes `latest.json`. [`write_baseline`](../src/evalgate/storage.py) copies that artifact to a path you commit.

[`diff_runs`](../src/evalgate/diff.py) decides pass or fail:

1. Current pass rate must be at least `min_pass_rate`.
2. Versus a baseline, pass rate may not drop by more than `max_pass_rate_drop`.
3. Total app cost may not rise by more than `max_cost_increase_pct`.
4. p95 latency may not rise by more than `max_p95_latency_increase_pct`.

Case flips are labeled `regression` (PASS → FAIL), `improvement`, `new`, or `removed`. A case that failed on the baseline and still fails is unchanged: it still counts against `min_pass_rate`, but it is not a new regression.

Exit codes from [`cli.py`](../src/evalgate/cli.py): `0` pass, `1` gate failure, `2` config or runtime error.

## 9. Reports — [`src/evalgate/reporters/`](../src/evalgate/reporters/)

- [`terminal.py`](../src/evalgate/reporters/terminal.py) prints the Rich table and the baseline footer.
- [`markdown.py`](../src/evalgate/reporters/markdown.py) writes a GFM table plus a `<details>` block of failed traces, suitable for `$GITHUB_STEP_SUMMARY`.
- [`html.py`](../src/evalgate/reporters/html.py) writes one HTML file with inline CSS and expandable traces. No CDN, so a CI artifact opens offline.

## 10. Demo server — [`examples/support_mcp/server.py`](../examples/support_mcp/server.py)

Three tools, in-memory orders, deterministic ticket ids. `make demo` runs [`suite_mcp.yaml`](../examples/support_mcp/suite_mcp.yaml) and [`suite.yaml`](../examples/support_mcp/suite.yaml) against the committed baselines. The mock agent calls the real server; only the model's tool choices are scripted.
