# lsp plugin

Language-server support: diagnostics after the agent's `write` and `edit` calls, and code navigation. Off until settings turn it on.

- **Diagnostics:** after a write, the matching servers' errors (and warnings, if asked) are appended to the tool result.
- **Tool:** `lsp(action, ...)` with `definition`, `references` and `symbols`; read-only, no approval.
- **Command:** `/lsp` lists the servers and their state.
- **Settings:** `"lsp": true` or `{"lsp": {"warnings": true, "servers": {...}}}`; `AGENT_LSP_WAIT`, `AGENT_LSP_START_WAIT`, `AGENT_LSP_MAX_DIAGNOSTICS`.
- **Built-ins:** ty, basedpyright, pyright (one Python checker), ruff, typescript-language-server, gopls, rust-analyzer.

Distribution `agent-plugin-lsp`, package `lsp_plugin`, entry point `lsp_plugin.main:plugin`. `{"plugins": {"lsp": false}}` switches it off.

```
src/lsp_plugin/
├─ main.py             LspPlugin: trust, after-write hook, /lsp
├─ tools/lsp.py        the lsp tool
├─ tools/navigate.py   locate symbols, parse and render locations
├─ clients/            hub (the servers of a run), server (one process), protocol (framing)
├─ text/render.py      the diagnostics block
├─ config/             the `lsp` key and table, trust lines, settings
└─ testing.py          fake_lsp
```

`make lsp-test`, `make lsp-check-ci`.
