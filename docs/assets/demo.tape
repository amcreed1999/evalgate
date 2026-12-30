# Generate the README GIF with: vhs docs/assets/demo.tape
# Requires https://github.com/charmbracelet/vhs
Output docs/assets/demo.gif

Set FontSize 16
Set Width 1100
Set Height 860
Set Theme "Catppuccin Mocha"
Set TypingSpeed 40ms

Hide
Type "PS1=evalgate"
Enter
Type "clear"
Enter
Show

Type "uv run evalgate run examples/support_mcp/suite.yaml --baseline examples/support_mcp/baselines/main.json"
Enter
Sleep 4s

# Seed a regression: the mock agent skips create_ticket.
Type "EVALGATE_MOCK_REGRESSION=1 uv run evalgate run examples/support_mcp/suite.yaml --baseline examples/support_mcp/baselines/main.json"
Enter
Sleep 5s
