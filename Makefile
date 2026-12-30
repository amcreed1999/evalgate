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

demo-live:
	@if [ -n "$$ANTHROPIC_API_KEY" ]; then \
		uv run evalgate run examples/support_mcp/suite_live_anthropic.yaml; \
	elif [ -n "$$OPENAI_API_KEY" ]; then \
		uv run evalgate run examples/support_mcp/suite_live_openai.yaml; \
	else \
		echo "Set ANTHROPIC_API_KEY or OPENAI_API_KEY"; \
		exit 2; \
	fi

baselines:
	uv run evalgate run examples/support_mcp/suite_mcp.yaml
	uv run evalgate baseline --from .evalgate/runs/latest.json --to examples/support_mcp/baselines/mcp.json
	uv run evalgate run examples/support_mcp/suite.yaml
	uv run evalgate baseline --from .evalgate/runs/latest.json --to examples/support_mcp/baselines/main.json
