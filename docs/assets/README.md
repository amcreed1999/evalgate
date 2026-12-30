# Demo recording

`demo.gif` is the README terminal recording. Regenerate it with [VHS](https://github.com/charmbracelet/vhs):

```bash
vhs docs/assets/demo.tape
```

The tape runs the Support Desk suite against the committed baseline, then repeats it with `EVALGATE_MOCK_REGRESSION=1` so the gate fails.
