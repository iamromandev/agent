# media MCP server

Speech and short vertical videos on Apple Silicon Macs, as a stdio MCP server.

- **Tools:** `speak` (text to a WAV with Kokoro) and `assemble_video` (images, narration, captions and music into a 1080×1920 MP4 with ffmpeg). The agent shows them as `mcp__media__<tool>`; every call asks for approval there.
- **Settings:** `AGENT_SPEECH_MODEL`, `AGENT_SPEECH_TIMEOUT`, `AGENT_VIDEO_TIMEOUT`, from the process environment only (the `env` of the `mcp.json` entry).
- **Install:** `make media-mcp-sync` (about 1.2 GB; macOS arm64 only, elsewhere the server lists no tools).
- **Register** in `mcp.json` (`--project` keeps the cwd, which is the workspace):

```json
{"servers": {"media": {"command": "uv", "args": ["run", "--project", "/path/to/agent/mcp/media", "agent-mcp-media"], "timeout": 1200}}}
```

The entry's `timeout` must be longer than the server's own limits (`AGENT_SPEECH_TIMEOUT` 300, `AGENT_VIDEO_TIMEOUT` 900).

Distribution `agent-mcp-media`, package `media`, console script `agent-mcp-media`. Paths stay inside the workspace; the built-in protected names and anything under `.agent` or `.git` are refused (the user's `guardrails.protected` settings are not read by the server).

- **Environment:** the children (mflux, helpers, ffmpeg) get exactly what the agent passed to the server: its filter, the global `keepEnv` and the entry's `env`. Secret-looking values are still redacted from output.
- **Approval dialog:** it shows the raw arguments; there is no overwrite warning.
- **Undo:** only the agent's checkpoint snapshots cover outputs, and they skip ignored files and files over 10 MB (never restored or deleted), so a large or gitignored output cannot be undone; with checkpoints off an overwritten file cannot be undone at all.
- **Shutdown:** SIGTERM, SIGHUP and a closed stdin cancel the running call, which kills its process group. A SIGKILLed server cannot clean up; its child keeps running until it ends.
- **No stderr in the agent:** the agent drops a server's stderr, so `/mcp` shows a server with no engine as ready with no tools. Run `uv run --project mcp/media agent-mcp-media --check` in a terminal to see what it found and why; the reason is also in the server's MCP `instructions`.
- **Pasted images:** `clipboard:N` inputs are refused; save the image into the workspace and pass its path.

```
src/media/
├─ main.py            main() and build_tools
├─ server.py          the MCP adapter (ToolServer) and the workspace guardrails
├─ tools/media.py     speak, assemble_video
├─ tools/core.py      the pure parts: audio and MP4 checks, timeline, ffmpeg argv
├─ helpers/speech.py  the Kokoro script (run, never imported)
├─ helpers/media.py   the frame and caption script (run, never imported)
├─ config/settings.py AGENT_SPEECH_* and AGENT_VIDEO_TIMEOUT settings
└─ testing.py         fake speech, media and ffmpeg scripts
```

`make media-mcp-test`, `make media-mcp-check-ci`.
