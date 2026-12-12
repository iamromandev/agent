# image MCP server

Local image generation, editing and upscaling with mflux on Apple Silicon Macs, as a stdio MCP server.

- **Tools:** `generate_image`, `edit_image` (with optional masked regions and an upscaled edit), `upscale_image`. The agent shows them as `mcp__image__<tool>`; every call asks for approval there.
- **Settings:** `AGENT_IMAGE_MODEL`, `AGENT_IMAGE_EDIT_MODEL`, `AGENT_IMAGE_UPSCALE_MODEL`, `AGENT_IMAGE_TIMEOUT`, from the process environment only (the `env` of the `mcp.json` entry).
- **Install:** `make image-mcp-sync` (about 1 GB of mflux; macOS arm64 only, elsewhere the server lists no tools).
- **Register** in `mcp.json` (`--project` keeps the cwd, which is the workspace):

```json
{"servers": {"image": {"command": "uv", "args": ["run", "--project", "/path/to/agent/mcp/image", "agent-mcp-image"], "timeout": 1800}}}
```

The entry's `timeout` must be longer than the server's own limits (`AGENT_IMAGE_TIMEOUT` 900).

Distribution `agent-mcp-image`, package `image`, console script `agent-mcp-image`. Paths stay inside the workspace; the built-in protected names and anything under `.agent` or `.git` are refused (the user's `guardrails.protected` settings are not read by the server).

- **Environment:** the children (mflux, helpers, ffmpeg) get exactly what the agent passed to the server: its filter, the global `keepEnv` and the entry's `env`. Secret-looking values are still redacted from output.
- **Approval dialog:** it shows the raw arguments; there is no overwrite warning.
- **Undo:** only the agent's checkpoint snapshots cover outputs, and they skip ignored files and files over 10 MB (never restored or deleted), so a large or gitignored output cannot be undone; with checkpoints off an overwritten file cannot be undone at all.
- **Shutdown:** SIGTERM, SIGHUP and a closed stdin cancel the running call, which kills its process group. A SIGKILLed server cannot clean up; its child keeps running until it ends.
- **No stderr in the agent:** the agent drops a server's stderr, so `/mcp` shows a server with no engine as ready with no tools. Run `uv run --project mcp/image agent-mcp-image --check` in a terminal to see what it found and why; the reason is also in the server's MCP `instructions`.
- **Pasted images:** `clipboard:N` inputs are refused; save the image into the workspace and pass its path.

```
src/image/
├─ main.py             main() and build_tools
├─ server.py           the MCP adapter (ToolServer) and the workspace guardrails
├─ tools/images.py     generate_image, edit_image, upscale_image
├─ tools/mask.py       regions for masked edits
├─ clients/mflux.py    runs mflux, parses its progress
├─ helpers/composite.py  the masked-edit compositing script (run, never imported)
├─ config/settings.py  AGENT_IMAGE_* settings
└─ testing.py          fake mflux and compositing scripts
```

`make image-mcp-test`, `make image-mcp-check-ci`.
