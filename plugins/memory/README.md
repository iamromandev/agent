# memory plugin

Notes the model saves for later sessions, per project or global.

- **Tool:** `memory(action, scope?, name?, description?, body?)` with `save`, `delete`, `read`, `list`. Saves and deletes ask for approval; a note holding a secret is refused.
- **Prompt:** an index of the notes joins the main system prompt.
- **Command:** `/memory` lists the notes; `/memory delete <name>` deletes one.
- **Settings:** `AGENT_MEMORY_SHARE` (share of the context window for the index, default 0.05; 0 turns memory off).
- **Storage:** `~/.local/share/agent/memory/<workspace hash>/` and `.../memory/global/`, never in the workspace.

Distribution `agent-plugin-memory`, package `memory`, entry point `memory.main:plugin`. `{"plugins": {"memory": false}}` switches it off.

```
src/memory/
├─ main.py             MemoryPlugin: prompt section, watch, /memory
├─ tools/memory.py     the memory tool
├─ files/store.py      the on-disk store
└─ config/settings.py  AGENT_MEMORY_SHARE
```

`make memory-test`, `make memory-check-ci`.
