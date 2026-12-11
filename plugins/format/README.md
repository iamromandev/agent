# format plugin

Runs code formatters after the agent's own `write` and `edit` calls and tells the model what changed (`[formatted by ruff: 3 lines changed]`). It adds no tool; its work is the plugin's after-write hook. Off until settings turn it on.

- **Command:** `/format` lists the formatters, their source and whether they were found.
- **Settings:** `"format": true` or `{"format": {"servers": {...}}}` in `~/.config/agent/settings.json` or `.agent/settings.json`; `AGENT_FORMAT_TIMEOUT` (seconds, default 10).
- **Built-ins:** prettier (only with a prettier config), `ruff format`, `gofmt`, `rustfmt`. In this repository use `{"format": {"servers": {"ruff": false}}}`.
- **Trust:** formatters a project file or the repository supplies wait for the project trust prompt.

Distribution `agent-plugin-format`, package `format_plugin`, entry point `format_plugin.main:plugin`. Installed with the CLI; `{"plugins": {"format": false}}` switches it off.

```
src/format_plugin/
├─ main.py            FormatPlugin: trust, after-write hook, /format
├─ clients/runner.py  FormatHub: runs a formatter, puts the file back on failure
├─ config/            the `format` key and table, trust lines, settings
└─ testing.py         fake_formatter
```

`make format-test`, `make format-check-ci`.
