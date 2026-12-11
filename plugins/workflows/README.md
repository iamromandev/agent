# workflows plugin

`/workflow`: JSON recipes of model and tool steps that run as one planned, approved operation, such as the built-in `reel`.

- **Command:** `/workflow` lists recipes; `/workflow run <name> [input]`, `/workflow resume [id] [--redo <step>]`, `/workflow cancel`.
- **Recipes:** `src/workflows_plugin/builtin/`, `~/.config/agent/workflows/` and the project's `.agent/workflows/`.
- **Runs:** each run writes into its own folder in the workspace with a `manifest.json`; an index of runs and the call timings live in the agent's data folder.

Distribution `agent-plugin-workflows`, package `workflows_plugin`, entry point `workflows_plugin.main:plugin`. `{"plugins": {"workflows": false}}` switches it off.

```
src/workflows_plugin/
├─ main.py      WorkflowsPlugin and /workflow
├─ recipes/     loader, model, schema, template
├─ plan/        calls (plan_calls), text (the dialog), estimates
├─ runs/        runner, manifest, index (RunIndex), retry, timings
├─ builtin/     reel.json
└─ testing.py   fake operation and tools
```

`make workflows-test`, `make workflows-check-ci`.
