.PHONY: test lint typecheck demo demo-regression demo-live baselines

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy src/evalgate

# Zero API keys. Direct MCP cases plus the mock agent, gated on committed baselines.
demo:
	uv run evalgate run examples/support_mcp/suite_mcp.yaml \
		--baseline examples/support_mcp/baselines/mcp.json
	uv run evalgate run examples/support_mcp/suite.yaml \
		--baseline examples/support_mcp/baselines/main.json \
		--markdown-out .evalgate/demo-summary.md \
		--html-out .evalgate/demo-report.html

# Same suites, but the mock agent skips create_ticket. Expect exit code 1.
demo-regression:
	EVALGATE_MOCK_REGRESSION=1 uv run evalgate run examples/support_mcp/suite.yaml \
		--baseline examples/support_mcp/baselines/main.json \
		--markdown-out .evalgate/demo-regression.md \
		--html-out .evalgate/demo-regression.html

# Live agent suites. Runs Anthropic then OpenAI when both keys are set; if both
# run, continues after a failure and exits non-zero when either suite failed.
demo-live:
	@status=0; \
	ran=0; \
	if [ -n "$$ANTHROPIC_API_KEY" ]; then \
		ran=1; \
		uv run evalgate run examples/support_mcp/suite_live_anthropic.yaml || status=$$?; \
	fi; \
	if [ -n "$$OPENAI_API_KEY" ]; then \
		ran=1; \
		uv run evalgate run examples/support_mcp/suite_live_openai.yaml || status=$$?; \
	fi; \
	if [ "$$ran" -eq 0 ]; then \
		echo "Set ANTHROPIC_API_KEY or OPENAI_API_KEY"; \
		exit 2; \
	fi; \
	exit $$status


baselines:
	uv run evalgate run examples/support_mcp/suite_mcp.yaml
	uv run evalgate baseline --from .evalgate/runs/latest.json --to examples/support_mcp/baselines/mcp.json
	uv run evalgate run examples/support_mcp/suite.yaml
	uv run evalgate baseline --from .evalgate/runs/latest.json --to examples/support_mcp/baselines/main.json
