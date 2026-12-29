# Agent

Placeholder project: purpose to be defined. The skeleton follows the same architecture as `exateks/auth`:
a FastAPI API, a Python CLI, its agent engine and a stdlib-only SDK (`packages/py/sdk`, package `sdk`, `agent-sdk`: shared helpers; the hook scripts depend only on it), each self-contained, with a root `makefile`
that only delegates.

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.15.2 | API and CLI runtime |
| proto | latest | Installs moon and uv at the versions in `.prototools` (`proto install`) |
| moon | 2.6.6 | Task runner; the root `makefile` delegates to it |
| uv | 0.13.10 | Python package manager |
| Docker | latest | PostgreSQL database, API container |

## Repository structure

```
agent/
├── apps/
│   ├── api/                # Python FastAPI backend
│   │   ├── src/
│   │   │   ├── core/       # base model/repo/schema/service, error + success envelopes, enums
│   │   │   ├── config/     # Settings (pydantic-settings), logging
│   │   │   ├── route/      # HTTP routers            ─┐
│   │   │   ├── service/    # business services        │ route → service → data/repo
│   │   │   ├── data/       # db, model, repo, schema, type, seed
│   │   │   ├── lib/        # domain logic
│   │   │   ├── deps/       # FastAPI dependencies
│   │   │   ├── client/     # outbound clients
│   │   │   ├── middleware/
│   │   │   └── main.py     # src.main:app
│   │   ├── scripts/        # migrate, lint
│   │   ├── tests/          # mirrors src/
│   │   ├── dockerfile
│   │   ├── docker-compose.yml
│   │   └── pyproject.toml
│   ├── cli/                # Python Typer CLI (`agent`) that talks to the API
│   │   ├── cli/            # main.py, command/, client/, config/, tui/
│   │   ├── tests/
│   │   └── pyproject.toml
│   ├── sdk/                # stdlib-only SDK (package `sdk`): shared helpers, `sdk.testing`
│   │   ├── sdk/
│   │   ├── tests/
│   │   └── pyproject.toml
│   └── engine/             # Python agent engine (package `src`), used by the CLI
│       ├── src/
│       ├── tests/
│       └── pyproject.toml
├── docs/                   # Design documents
└── makefile                # the only makefile; delegates to moon
```

## API

```bash
cp apps/api/.env.example apps/api/.env
make api-up    # Postgres + API on http://localhost:8000; migrations run on boot
make api-logs
```

Postgres is published on host port **5410**. `make api-run` serves on the host instead (set `DB_HOST=localhost`
and `DB_PORT=5410` in `.env`). Check it with:

```bash
curl http://localhost:8000/health/check
```

`make api-check` (ruff + ty, fixes), `make api-check-ci` (no fixes), `make api-test` (pytest).

## CLI

`agent` is a terminal coding agent (Textual TUI) that runs on a local Ollama model. It also has `agent health check` for the API. Every command below runs from the repo root unless a step says `cd`.

### 1. Prerequisites

| Tool | Why | Install (macOS) |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/) | Python tooling; fetches Python 3.15.2 if missing | `brew install uv` |
| [Ollama](https://ollama.com) | Runs the model | `brew install ollama` |
| git 2.20+ | `/undo` and `/diff` checkpoints (without it, `/undo` only restores `write`/`edit` changes) | `xcode-select --install` or `brew install git` |
| Docker | Only for `agent health check` (it needs the API) | Docker Desktop |

### 2. Start Ollama and pull the model

```bash
brew services start ollama
```

```bash
ollama pull qwen2.5:7b-instruct
```

```bash
ollama list
```

`ollama serve` runs it in the foreground instead of `brew services`. The default model is `qwen2.5:7b-instruct`. For another one, pull it and set `AGENT_MODEL` (step 3) or pass `--model`.

### 3. Install the dependencies and configure

```bash
make cli-sync
```

```bash
cp apps/cli/.env.example apps/cli/.env
```

`make cli-sync` runs `uv sync` in `apps/cli/`. The `.env` file is optional: every value has a default. `.env` is read from the folder the agent is launched in, so for other folders export the variables in `~/.zshrc` or put a `.env` there. Main settings (all in [apps/cli/.env.example](apps/cli/.env.example)):

| Variable | Default | What it sets |
| --- | --- | --- |
| `AGENT_OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `AGENT_MODEL` | `qwen2.5:7b-instruct` | Model (`--model` and `/model` override it) |
| `AGENT_NUM_CTX` | unset | Largest context window of any model, in tokens. Unset: at most 8,192 for Ollama models; hosted models get their full length, or 32,768 when it isn't known |
| `AGENT_MAX_STEPS` | `25` | Model calls per turn |
| `AGENT_BASH_TIMEOUT` | `120` | Seconds before a `bash` call is killed |
| `AGENT_COMPACT_AT` | `0.8` | Share of the window at which the history is compacted |
| `AGENT_SESSIONS_DIR` | `~/.local/share/agent/sessions` | Where sessions are saved |
| `AGENT_MCP_TIMEOUT` | `60` | Seconds before an MCP tool call gives up |
| `AGENT_MCP_START_TIMEOUT` | `120` | Seconds an MCP server may take to start |
| `AGENT_HOOK_FORMAT_TIMEOUT` | `10` | Seconds one formatter may run in the `hooks/format` PostToolUse script (see AGENTS.md) |
| `AGENT_SEARCH_URL` | unset | SearXNG URL; turns on `web_search` (step 9; read at launch with `AGENT_FETCH_TIMEOUT` and `AGENT_FETCH_MAX_BYTES`) |
| `AGENT_API_URL` | `http://localhost:8000` | API for `agent health check` |

### 4. Check the setup

```bash
make cli-run ARGS="--version"
```

To check the API too:

```bash
make api-up
```

```bash
make cli-run ARGS="health check"
```

### 5. Run the agent

```bash
make cli-run
```

The workspace is the folder the agent runs in: `apps/cli/` for `make cli-run` (same as `cd apps/cli && uv run agent`). To work on another project, either install the command (step 6) or run it from that project's folder without installing:

```bash
cd /path/to/your/project && uv run --project /path/to/agent/apps/cli agent
```

Use `--project`, not `--directory`: `--project` keeps the current folder as the workspace, while `--directory` switches to `apps/cli/`.

### 6. Install `agent` on your PATH (optional)

```bash
make cli-install
```

```bash
cd ~/projects/other-app && agent
```

- This is an editable install of `apps/cli/` as the uv tool `agent-cli`, so `git pull` is enough to upgrade. Rerun `make cli-install` after dependency changes in `apps/cli/pyproject.toml` or after moving the checkout.
- `agent` not found: run `uv tool update-shell` and open a new shell. `command -v agent` shows which `agent` runs.
- Uninstall: `make cli-uninstall`.

### 7. Launch options

| Command | What it does |
| --- | --- |
| `agent` | New session in the current folder |
| `agent --continue` | Resume the latest session for this folder |
| `agent --resume` | Pick a session of this folder from a list |
| `agent --resume <id-prefix>` | Resume one session by id |
| `agent --model <name>` | Use another installed Ollama model for this launch |
| `agent --version` | Print the version |
| `agent health check [--json]` | Check the API |
| `agent run [PROMPT...]` | Run one turn without the app (see below) |
| `agent acp [--model <name>]` | Serve the agent to an editor (see below) |

Sessions are saved per folder under `~/.local/share/agent/sessions/`, never inside the project.

#### Non-interactive runs (`agent run`)

`agent run` runs one turn and exits, for scripts and pipelines:

```sh
pytest -q 2>&1 | agent run "explain the failure and which file to check"
agent run --mode edits "update @README.md to document the new flag"
agent run --format json --no-save "list all TODOs in src/"
```

- Piped stdin is attached after the prompt as untrusted data, at most 30,000 characters, redacted. `@path` mentions and your custom `/name` commands work as in the app.
- Nothing asks you anything. A tool call runs only when an allow rule covers it or you pass `--mode edits` (edits to `.agent/`, `.git`, `.venv` and protected files like `.env` are still refused). Everything else is denied, and the model is told why.
- Project rules, hooks and MCP servers run only if you already trusted them in the app; `agent run` never asks for trust.
- `--format text` prints the reply on stdout and tool progress on stderr. `--format json` prints one event per line on stdout.
- `--model`, `--continue` and `--resume <id>` also work before `run`. `--no-save` writes no session file.
- Exit codes: `0` done, `1` error, step limit, a blocked prompt, or bad input, `130` Ctrl+C.

#### Use it from an editor (`agent acp`)

`agent acp` serves the agent over the [Agent Client Protocol](https://agentclientprotocol.com) (ACP v1), so an editor that supports it can show the chat in its own panel. The editor starts the command and talks to it on stdin and stdout; you don't run it yourself. Install `agent` on your `PATH` first (step 6).

In [Zed](https://zed.dev/docs/ai/external-agents), open Agent Settings, go to External Agents, choose Add Agent and then Add Custom Agent, and add this to the settings file it opens:

```json
{
  "agent_servers": {
    "agent": {
      "type": "custom",
      "command": "agent",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

In other editors, add an external (ACP) agent with the command `agent` and the argument `acp`. If the editor doesn't find `agent`, give the full path that `command -v agent` prints.

- **Saved files only:** the agent reads and changes the files on disk. It doesn't see unsaved text in the editor, so save first.
- Approvals appear in the chat: Allow once, Always in this chat, or Deny. Protected files are never offered "Always". Pick the mode (`build`, `edits` or `plan`) in the editor. A change applies from the next model request: calls of the reply already received keep the old mode.
- Secrets are redacted in tool calls, their output, diffs, notices and errors. As in the app, two texts are not redacted: the command, new file or MCP arguments an approval asks about, so you see exactly what you allow, and the model's own replies.
- Deny rules, protected paths and hooks work as in the app. A project's allow rules, hooks, instruction URLs and MCP servers stay off until you trust them: open the folder once with `agent` in a terminal. `agent acp` never asks for trust.
- Chats are saved like any other session: `agent --resume <id>` opens one in the terminal once the chat is closed. An editor that lists sessions shows the folder's saved ones, also those made in the terminal, and can reopen one with or without its history. One that is open somewhere else is refused. The history it shows is redacted.
- Pick the model in the editor. The change is for that chat only, from the next request on; it is refused while the chat's turn runs, and it isn't saved for the project (in the app it is).
- Your custom commands (`/name args`) work and are offered by the editor. The app's own commands, such as `/undo`, are not available: the chat says so and nothing is sent to the model.
- Images in a prompt are sent to a model that can see them (PNG, JPEG, GIF or WebP, at most 5 MB each and 10 per message). With another model you get a warning and only the text is sent.
- The model can ask you a question (`ask_user`) when the editor supports forms (ACP form elicitation). Declining or closing the form skips the question.
- MCP servers set in the editor (stdio or HTTP) start for that chat only, without a trust prompt, and are never saved. Every call to them needs approval: saved allow rules don't apply to them. A server whose name is already in your `mcp.json` is skipped with a warning. Values in their `env` and headers are used as written (`${env:NAME}` is not replaced) and are redacted everywhere like secrets, except values shorter than 8 characters (so a path passed in `env` is redacted wherever it appears). They don't use logins saved with `/mcp login`: put the credential in a header.
- Settings come from the environment the editor starts the command with and from the `.env` of the folder it starts in, not from each project's `.env`. Set variables under `env`, and a model with `"args": ["acp", "--model", "<name>"]`.
- Not available: unsaved text, the editor's terminal, `/undo`, `/redo`, `!cmd`, the `tasks` tool, interactive terminals, language servers, and MCP servers over SSE set in the editor.

### 8. Inside the app

Type a message and press Enter. The agent asks before it runs a command or changes a file: allow once, Always (this run) or Always here (saves the rule to `.agent/settings.json`).

The file tools are `write` (a new file or a whole replacement), `edit` (one replacement in a file) and `multi_edit` (up to 50 replacements in one or more files in one call). `multi_edit` asks once for the whole call and shows one combined diff; its entries apply in order, and every entry is checked before any file is written, so one invalid entry changes no file. `/undo` reverts all the files of a turn.

| Slash command | What it does |
| --- | --- |
| `/help` | List commands, including custom ones |
| `/new`, `/clear` | Start a new session |
| `/sessions` | Switch to another session |
| `/rename [<title>]` | Name this session (at most 200 characters, stored as one more title record); bare shows the current title (not in `--shared`) |
| `/fork` | Copy this session's records into a new session (title suffix ` (fork)`, cut to 200 characters), switch to the copy and leave the original unchanged (not in `--shared`) |
| `/undo` | Undo the last turn (files and `bash`/terminal changes in the workspace); repeat to go further back |
| `/redo` | Bring back the turn the last `/undo` took: its files, its messages and its place in the transcript (so `/undo` removes it again); repeat to go forward. Local sessions only, this run only. It refuses, naming up to 5 files and changing nothing, when a file it would write was edited since the undo, and a step over 64 MiB (8 MiB per file) of file content cannot be redone. A new prompt, a `!command`, `/compact`, `/new`, switching or forking a session, and a restart clear what could be redone. A redo is saved as a `redo` record in the session file, so a resumed session shows the redone turn (a version without redo ignores the record, so such a file replays wrongly there after a later `/undo`). A file edited between the check and the write is skipped and left as the undo left it, and says so. A redone turn is not registered again for cross-session overlap protection (the per-file check still applies) |
| `/diff` | Show what the last turn changed, or everything that isn't committed (see [Reviewing changes](#reviewing-changes)) |
| `/copy` | Copy the last finished reply, as its Markdown source, also during a turn |
| `/queue [text]` | Send `text` as its own turn once the running one has ended (also `ctrl+n`); bare takes the waiting messages back into the box |
| `/compact` | Shrink the context (also automatic) |
| `/usage` | Token totals, model calls and speed for the session; input tokens also show how many came from a provider's prompt cache. For models on `openrouter.ai` also the cost, in total and per model (see `Cost` under [Providers](#providers)) |
| `/model [name]` | Pick or switch the model (saved to `.agent/settings.json`) |
| `/effort [level]` | How hard the hosted model in use thinks, until you quit: pick a level or type one, `/effort default` goes back (see `Effort` under [Providers](#providers)); not in `--shared` |
| `/connect [name]` | Set up a hosted model: `openrouter`, `openai`, `lmstudio` or `custom` (see [Connect a provider](#connect-a-provider)); not in `--shared` |
| `/disconnect [name]` | Remove a connected provider and its key; not in `--shared` |
| `/providers` | The configured and connected providers and the state of their keys |
| `/init` | Have the model write `AGENTS.md` for this folder |
| `/editor [text]` | Edit the prompt in your editor: `text`, or an empty file (also `ctrl+g`, which edits what is in the box) |
| `/memory [delete [global:]name]` | List or delete the notes the model saved for later sessions (`AGENT_MEMORY_SHARE=0` turns memory off) |
| `/permissions`, `/guardrails`, `/hooks`, `/lsp`, `/mcp`, `/skills` | Show the loaded rules, sandbox, hooks, language servers, MCP servers and skills |
| `/quit` | Exit |

| Key or input | What it does |
| --- | --- |
| `Tab` | Cycle `BUILD → EDITS → PLAN` (accept-edits mode, shown as `EDITS`, runs `write`, `edit` and `multi_edit` inside the workspace without asking, except `.agent/settings.json`, `.agent/mcp.json`, `.agent/commands`, `.agent/skills`, `.agent/agents`, anything under `.git/` and the agent's own config, data and sessions folders, which still ask (names compared case-insensitively); plan mode hides `write`, `edit`, `multi_edit`, terminals and MCP tools, and skips allow rules) |
| `Enter` during a turn | Add the message to the running turn, to correct or extend it without stopping it. It waits above the input until the tool calls of the current reply have finished, then goes to the model with their results (several messages go together, as one). `@path`, pasted images, custom commands and `UserPromptSubmit` hooks work as in any message; if a hook blocks it, the turn goes on and the text is back in the box when the turn ends. `Esc` before it is delivered interrupts the turn and gives the text back. A message the turn has no further use for starts the next turn, or comes back to the box when the turn failed or reached the step limit. `/undo` takes the turn and the messages added to it as one step. During `/init` and `/compact` a message waits until they end. Also works in `--shared` sessions, from any attached client |
| `ctrl+n` | Queue the box's text: it is sent as its own turn after the running one (see [Queuing a message](#queuing-a-message)). With nothing running it is sent at once |
| `Esc` | Interrupt the running turn (queued messages go back to the box) |
| `ctrl+c` | Copy the selected text (conversation, box or dialog) and clear the selection; with nothing selected, interrupt, or quit when idle |
| `PageUp`, `PageDown` | Scroll the conversation by a page (the box keeps its text and cursor) |
| `ctrl+end` | Go to the newest text and follow it again |
| `ctrl+f` | Find in the conversation |
| `ctrl+y` | In the find bar, copy the current entry |
| `!command` | Run a shell command yourself, with no model turn and no approval dialog (you typed it). Only the first character counts: a message that starts with `!` is always a command, and a bare `!` does nothing. A `bash` deny rule still blocks it and so does plan mode (a notice says so, nothing runs and the text stays in the box); allow rules and grants are not used. It runs like the `bash` tool (workspace, no stdin, the same environment filter, `bash_timeout`, the same output limits) and `Esc` cancels it. The output is redacted, then shown and saved as one ordinary user message (`I ran a shell command:`, `$ <command>`, `(exit <n>)`, `(timed out)` or `(cancelled)`, then the output) that the model sees on its next turn and a resumed session shows. It is one `/undo` step: `/undo` reverts its file changes and removes the message, and the box gets `!command` back. The `bash` `PreToolUse` and `PostToolUse` hooks run for it as for a model `bash` call (same trust rules): a hook that blocks it is treated like a deny rule (a notice, nothing runs, the text stays in the box), and a `PostToolUse` hook's context is added, redacted, to the saved message. Refused while a turn runs, and in `--shared` sessions (nothing is sent to the daemon) |
| `Up` / `Down` | On the first row of the box, recall the previous prompt of this folder; on the last row while recalling, go to the next one, and past the newest back to what you had typed. On other rows they move the cursor. While the `/` or `@` list is open they move in the list |
| `ctrl+g` | Edit the box's text in `$VISUAL`, else `$EDITOR` |
| `@path` / `@"path with spaces"` | Attach a workspace file to the message (`@` suggests paths) |
| `/` | Suggest commands (Up/Down, Tab or Enter to complete) |
| `ctrl+t` | Open the terminal pane / move focus between it and the chat / hide it |
| `ctrl+\` | Back to the chat from the terminal |
| `ctrl+pageup`, `ctrl+pagedown` | Switch terminal tabs (not sent by macOS Terminal.app: use the mouse) |
| `ctrl+w` | Close an exited terminal tab |

The model can use the terminal pane too: `term_start` and `term_stop` (both need approval) start and stop long-running processes, and `term_read` reads their output. Every terminal is stopped when the agent quits.

#### Reading a long session

The view follows the newest text until you scroll up; then it stays where you are, also while a turn runs, and the line under the box says when there is something new below. Scrolling to the bottom, `ctrl+end` or sending a message follows again.

`ctrl+f` opens the find bar. It looks in your messages, the replies (their Markdown source, so `**bold** text` does not match "bold text"), notices and tool calls, ignoring case, and shows the position and number of matching entries, counted from the oldest. `Up` goes to an older match and `Down` to a newer one; a folded tool call that matches inside opens. With nothing typed, `Up` and `Down` step through your own messages. `Enter` closes the bar and stays; `Esc` closes it and goes back to where you were. Neither interrupts the turn.

`/copy`, `ctrl+y` in the find bar and `ctrl+c` on a selection copy text (at most 1 MB). On macOS in a local terminal it goes through `pbcopy`. Everywhere else, also over SSH, it is sent to the terminal as an OSC 52 sequence: the terminal (and tmux, with `set -g set-clipboard on`) must allow it, and the app cannot know whether it did. The keys are `chat.page_up`, `chat.page_down`, `chat.bottom`, `chat.find` and `chat.copy_found` in `tui.keys`.

#### Reviewing changes

`/diff` opens a read-only viewer with a file list and the diff of the selected file. It has two sources, and `d` switches between them:

- **Last turn**: what the turn that `/undo` would undo changed.
- **Uncommitted**: every file in the workspace that differs from the last commit, whatever is staged, including new files that git doesn't ignore. It is read again on each switch.

It opens on Last turn, or on Uncommitted when that turn changed no files or there is none, for example after a restart. `/diff` is refused while a turn runs.

The repository is only read: nothing in it changes, no program it names (filters, hooks, external diffs) runs, and nothing is fetched. So some files are listed without a diff:

- Protected files, such as `.env`, are never opened. One counts as changed when its size or time differs from what git recorded.
- Files with a git filter (such as Git LFS), `ident` or `working-tree-encoding` are judged the same way and marked `uses a git filter: not compared`.
- Files over 1 MiB, and committed content that a partial clone doesn't have.

A file whose size and times are the ones git recorded isn't read again. The contents of the others are compared for at most 10 seconds. Files not reached by then aren't listed as changed: the list ends with `N files not checked`. Your own git config is read for `core.excludesFile` and `core.autocrlf`, but an attributes file named there (`core.attributesFile`) is not.

Submodules and nested repositories aren't listed. Uncommitted needs git and a repository, isn't available in `--shared` sessions, and doesn't work in a repository with a split index, because git changes that index when it reads it.

Every line has its number: the old and the new one, or in the side-by-side view (old on the left, new on the right) its own side's. That view is used when the diff pane is at least 120 columns wide. The list takes at most 30% of the width and 40 columns, and shortens long paths at their start. A selection copies only the text, without numbers or signs, and side by side only the side it started on.

| Key | In the viewer | Action in `tui.keys` |
|---|---|---|
| `Up` / `Down` | previous or next file | |
| `d` | Last turn or Uncommitted | `viewer.source` |
| `b` | hide or show the file list; while hidden, the header names the file | `viewer.files` |
| `v` | side by side or unified, until the app closes | `viewer.view` |
| `]` / `[` | next or previous change | `viewer.next_change`, `viewer.prev_change` |
| `j` / `k` | a line down or up | `viewer.line_down`, `viewer.line_up` |
| `Home` / `End` | start or end of the diff | `viewer.top`, `viewer.bottom` |
| `PageUp` / `PageDown` | a page up or down | `viewer.page_up`, `viewer.page_down` |
| `Tab` | move between the list and the diff | |
| `Esc` or `q` | close | `dialog.close` |

#### Queuing a message

`Enter` during a turn adds to that turn. To line up the next task instead, press `ctrl+n` or type `/queue <text>`: the message waits above the box, marked `after this turn:`, and is sent as a turn of its own when the running turn, `/init`, `/compact`, `!command` or `/tasks apply` has ended. Several are sent one after the other, each after the previous one's turn; messages added with `Enter` go first.

When the turn is interrupted or fails, a `!command` is refused, `/tasks apply` fails, or the connection to the `--shared` daemon is lost, nothing is sent: the queued messages go back to the box. Bare `/queue` takes them back while the turn goes on. Only plain text can be queued: a `/` or `!` command, or a message with pasted images, is refused and stays in the box. The messages are kept in the app: quitting drops them (`Up` finds them in the next run), and other clients of a `--shared` session don't see them. If another client starts a turn first, they wait for its end. The key is `input.queue` in `tui.keys`.

#### Prompt history

Everything you send with `Enter` or `ctrl+n` (messages, slash commands, `!commands`) is kept per folder, so `Up` finds it after a restart, in local and `--shared` sessions. Pasted images are not kept. The newest 200 prompts are stored, each up to 16 KB (a longer one can be recalled until you quit), in `prompts.history` in the folder's sessions directory (`~/.local/share/agent/sessions/<folder id>/`, or under `AGENT_SESSIONS_DIR`). The file is readable by you only, and each prompt goes through the secret redactor before it is written, so a later run may show a redaction marker where a secret was. To clear the history, delete the file.

#### Editor

`/editor [text]` and `ctrl+g` open a temporary file in `$VISUAL`, else `$EDITOR`. The value may have arguments. A graphical editor needs its wait flag, such as `EDITOR="code --wait"`, or it returns at once. When the editor exits with 0, its text replaces the box's, unsent; otherwise the box keeps its text and a notice says why. To change the key, set `input.editor` in `tui.keys`, for example `{ "tui": { "keys": { "input.editor": ["f6"] } } }`. It is refused while a turn or another job runs, or a dialog is open. The editor runs with your full environment and no sandbox. Programs in the terminal pane can stall while the editor is open.

#### Notifications

While the terminal is not focused, you are told when an approval, a question, a `tasks` choice or a trust prompt opens, and when a turn that ran 10 seconds or more finishes or fails (not when you interrupt it). iTerm2, Ghostty, kitty and WezTerm get a desktop notification; every other terminal, and any terminal inside tmux or screen, gets the bell. The text is one of a few fixed phrases, never anything from the model or your files. It needs a terminal that reports focus. Set `tui.notify` in the global `settings.json` to `true` (default), `false` or `"bell"`; the project's file can't change it.

```json
{ "tui": { "notify": "bell" } }
```

#### Questions from the model

With the `ask_user` tool the model can ask you one question in the middle of a turn, when a decision is yours: a dialog shows the question, up to 4 options and a way to type another answer, and the turn waits for you as long as it takes. Nothing is preselected (pick with the arrow keys and `Enter`). `Esc` skips the question: the model is told you declined and the turn goes on; press `Esc` again to interrupt it. The question and the answer stay in the transcript, and the answer is redacted like any tool output. No approval is asked; a `deny` rule or a `PreToolUse` hook for `ask_user` stops it. It is offered in every mode of the app and in editors that support forms, but not in `agent run`, to subagents or in `--shared` sessions.

#### Failed model requests

This applies in the app, in `agent run` and in `--shared` sessions. A request to the model that fails for a passing reason is retried up to 4 times, over about 30 seconds, with a notice before each wait. That covers a rate limit (429), a request timeout (408), a server error (500, 502, 503, 504, 529), a lost connection and, with an OpenAI-compatible provider, one that can't be reached; with Ollama, a 503 or a dropped stream. A `Retry-After` header sets the wait, up to 60 seconds: a server that asks for longer ends the turn. A request is retried only before any of the reply has been shown, and `Esc` cancels a wait. Ollama not running fails at once, as do a wrong key, a used-up quota and a read timeout.

### 9. Configure (optional)

Files are read once at launch. A bad file is a warning, never a crash. Global files are in `~/.config/agent/` (or `$XDG_CONFIG_HOME/agent/`), project files in the launch folder's `.agent/`. Project allow rules, hooks, language servers and MCP servers (`.agent/settings.json`, `.agent/mcp.json`) stay off until you trust that exact file content in a prompt at launch. The choice is remembered per folder in `~/.local/share/agent/permission-trust.json` and `mcp-trust.json`, so editing the file asks again.

| File | What it holds |
| --- | --- |
| `settings.json` | `permissions` (allow/deny rules), `guardrails` (sandbox, protected paths), `hooks`, `lsp` (language servers), `instructions` (extra instruction files), `providers` (OpenAI-compatible servers, global file only), `model` |
| `mcp.json` | stdio MCP servers; their tools appear as `mcp__<server>__<tool>`, every call needs approval and is refused in plan mode |
| `commands/<name>.md` | Custom slash command `/name` (`$ARGUMENTS` is the text after it) |
| `skills/<name>/SKILL.md` | A skill the model can load with the `skill` tool |
| `AGENTS.md` (in the project) | Instructions loaded from the git root down to the launch folder (see Instructions below) |
| `AGENTS.md` (global) | Your own instructions for every project |

`~/.config/agent/settings.json`:

```json
{
  "permissions": {
    "allow": ["bash(make test)", "bash(git status*)", "web_fetch(https://docs.python.org/*)", "mcp__notes__*"],
    "deny": ["bash(rm -rf*)"]
  },
  "guardrails": { "sandbox": { "network": true, "write": ["~/go"] }, "keepEnv": ["GITHUB_TOKEN"] },
  "hooks": { "PostToolUse": [{ "matcher": "edit", "command": "make test", "timeout": 60 }] }
}
```

- Rules: `tool`, `tool(exact value)`, `tool(prefix*)` or `mcp__<server>__*`. Deny wins over allow and also applies in plan mode. A prefix allow rule only matches plain commands (no quotes, `;`, `|`, `$(` and the like).
- Guardrails: the agent's file tools never touch protected paths (`~/.ssh`, `.env`, `*.pem`, ...). On macOS, `bash`, terminals, hooks and MCP servers run in a sandbox that can write only to the workspace, temp and cache folders. Secret-looking variables (`*TOKEN*`, `*_KEY`, ...) are removed from their environment unless listed in `keepEnv`. Tool output is redacted for secrets.
- Hooks run at `PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Stop` and `SessionStart`. Exit 2 blocks (where the event allows it). The shipped check hook script was removed: the engine's built-in language servers now report errors after `write` and `edit` (`/lsp` lists them). A settings file that still names it keeps running it: the command is not found (exit 127), so you get a hook-failed notice after each edit until you remove the entry.
- Language servers: on by default (`ty`, `basedpyright`, `pyright`, `ruff`, `typescript-language-server`, `gopls`, `rust-analyzer`, whichever are on your `PATH`; one process per server and project folder, started on the first matching file). After `write`, `edit` and `multi_edit` their **errors** (not warnings) for that file are added to the result, and a `write` also lists errors in up to five other files the server has open. The main agent also gets a read-only `lsp` tool: `definition`, `references` and `symbols` (workspace symbol search). There are no language servers in `--shared` sessions, `agent run`, or the `task` and `tasks` subagents. `/lsp` lists the servers and their state.
  - `"lsp": false` turns them all off; `"lsp": true` or an object turns them on (the project file wins over the global one). In an object, `servers.<name>` is `false` or `{"disabled": true}` to turn one off, or `{"command", "args", "extensions", "env", "initialization"}` to change a built-in or add your own (a custom server needs `command` and `extensions`; `initialization` is sent as the server's `initializationOptions`). Only one Python checker (`ty`, `basedpyright`, `pyright`) runs at a time.
  - A server named in the project's `.agent/settings.json` stays off until you trust that file, and the trust prompt lists each one with its command line, the names of its `env` keys and its whole `initialization` options. The global file's servers wait for the global-config prompt, which lists them the same way. A program from the workspace's `.venv/bin` is used only when a settings file has an `lsp` key, the workspace is the top level of its git repository (not a folder inside a bigger one), and git tracks nothing under `.venv`.
  - Tuning (environment or `.env`): `AGENT_LSP_WAIT` (3 s a result waits for diagnostics), `AGENT_LSP_START_WAIT` (10 s a first call waits for a server to start) and `AGENT_LSP_MAX_DIAGNOSTICS` (20 shown per file and server).

Instructions are read again before every turn, outermost first; where they conflict, the later one wins:

1. the global `~/.config/agent/AGENTS.md`;
2. files and globs in the global `settings.json` `instructions` list, in list order (paths are relative to `~/.config/agent/`; absolute and `~/` paths are allowed);
3. from the git root down to the launch folder, each folder's `AGENTS.md`, or its `CLAUDE.md` when it has no `AGENTS.md`;
4. files and globs in the project's `.agent/settings.json` `instructions` list, in list order.

```json
{ "instructions": ["docs/style.md", ".cursor/rules/*.md"] }
```

- Project entries must stay inside the launch folder: `..`, absolute paths, symlinks and protected files (`.env`, ...) are refused and listed in the notice. A glob reads at most 20 regular files. A bad entry (not a string, empty, `http://`) is a warning and the rest still load.
- All sources share one token budget (`instructions_share`). When it is short, the launch folder's own file keeps its room first, then project entries, parent folders, global entries and the global `AGENTS.md`. Each file is capped at 32 KB.
- An `https://` URL in the list is fetched once per session (at the first turn; `/new` fetches it again) and its text is added at the entry's place in the order. The fetch times out after 5 s, follows at most 3 redirects (all `https`), reads at most 32 KB and accepts only text (`text/*` or no content type); the text goes through the secret redactor, and the notice shows the URL with any password in it hidden. A failure is one warning (`instructions <url> could not be fetched (<reason>)`) and the session goes on without it. Nothing is cached on disk.
- URLs in the global `settings.json` are always fetched. URLs in the project's `.agent/settings.json` wait for the project trust prompt, which lists each as `instructions <url>`: they are fetched at the next turn after you accept, never if you decline, and dropped when the config watch sees the project settings change. Page text steers the model, so only list pages you control. At most 10 URLs are fetched per session (the rest are one warning). A URL may point at an internal host: there is no private-address check, and redirects are only checked to stay on `https`.
- A symlink is never read: a symlinked global `AGENTS.md`, or any symlinked instruction file or folder, is refused and listed in the notice. A glob looks at 1000 paths at most and skips `node_modules` and `.git`.

`~/.config/agent/mcp.json`:

```json
{ "servers": { "notes": { "command": "uvx", "args": ["notes-mcp"], "env": { "KEY": "value" } } } }
```

`~/.config/agent/commands/review.md`:

```markdown
---
description: Review the staged diff
---
Review it. Focus on: $ARGUMENTS
```

Web search (optional) uses your own SearXNG:

```bash
docker run -d -p 8888:8080 -v "$PWD/searxng:/etc/searxng" searxng/searxng
```

Add `json` to `search.formats` in `searxng/settings.yml` (`formats: [html, json]`, otherwise SearXNG answers 403), restart the container, then set `AGENT_SEARCH_URL=http://localhost:8888`. `web_fetch` and `web_search` are built in (also for the `task` child, custom agents, `agent run` and `--shared`).

#### Connect a provider

`/connect` sets up a hosted model without editing a file or restarting: pick OpenRouter, OpenAI, LM Studio or Custom URL (any OpenAI-compatible server), paste the key, pick a model. `/connect openrouter` skips the list. It works while Ollama is down.

- **The key** goes in a field that never shows it. The server checks it before anything is saved, with a request that costs nothing. When `OPENROUTER_API_KEY` or `OPENAI_API_KEY` is set, you can use that variable instead; then only its name is saved. LM Studio is asked for a key only if its server wants one, and a custom server may be connected without one. Never type a key after `/connect`: it is refused, and not kept.
- **Where it is saved:** in `~/.local/share/agent/providers.json` (or `$XDG_DATA_HOME/agent/providers.json`), as **plain text** in a file only you can read (mode 0600). It is sent only to the address it was connected with, taken out of tool output, exports and errors, and never put in the environment of a command. The file is a protected path, as `~/.ssh` is: the file tools never touch it. Run `/connect` again to replace a key.
- **Using it:** models are named `<provider>/<model>`, for example `openrouter/anthropic/claude-sonnet-5.6`, in `/model`, `--model`, `AGENT_MODEL`, agent files, `agent run` and editors. `--shared` sees a new provider once its daemon is started again, and an agent file's `model:` at the next launch. The model list filters as you type and leaves out models that can't call tools; `/model <name>` still takes those.
- **Context window:** a hosted model gets its own full context length, or 32,768 tokens when the provider doesn't state one (OpenAI doesn't; set `context` under `providers.openai.models`). A set `AGENT_NUM_CTX` is the upper limit. Longer conversations cost more per request.
- **`/disconnect [name]`** removes the provider and its key after a confirmation. If its model is in use, the app goes back to the local one (`AGENT_MODEL`, or the default when that names a hosted model).
- **With `providers` in `settings.json`:** an entry with a `baseURL` is used instead of a connected provider of the same name, and a launch warning says so. `/disconnect` can still remove the saved key it hides. An entry with only `models` adds its settings to the connected provider.
- **Other open windows:** a window that was open before keeps its own providers until it is restarted. It can't tell this write from one a command made, so it may report a change to the global config, turn the global allow rules and hooks off for its run, and the next launch asks you to trust the global config again.

#### Providers

`providers` adds OpenAI-compatible servers (LM Studio, llama.cpp, vLLM, OpenRouter, ...). It is read from the global `settings.json` only; the project file's key is ignored with a warning.

```json
{
  "providers": {
    "openrouter": {
      "baseURL": "https://openrouter.ai/api/v1",
      "apiKeyEnv": "OPENROUTER_API_KEY",
      "headers": { "X-Org": "${env:ORG_ID}" },
      "models": { "anthropic/claude-sonnet-5.6": { "context": 200000, "vision": true, "cache": true, "effort": "high" } }
    }
  }
}
```

- `baseURL` is required; plain `http` only for loopback. `apiKeyEnv` names the environment variable that holds the key (never put a key in the file). A header value that looks like a credential must come from `${env:NAME}`.
- `models` is optional, per model id: `context` (window size), `vision` (`true` or `false`), `cache` (`true` or `false`), `reasoning` (`true` or `false`) and `effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`). A bad value is a launch warning and that model's settings are ignored.
- Prompt caching: for Claude models (`anthropic/...`) on `openrouter.ai`, requests mark their reusable prefix, so later requests read it from the cache. `"cache": true` sends the same markers to any provider, `"cache": false` never sends them. Other models and servers get no markers (many cache by themselves). With some models a cache write costs more than plain input.
- Cost: for models on `openrouter.ai`, `/usage` and the status line show what the session cost in US dollars, as OpenRouter reported it for each reply. Subagents and compactions count too, and a resumed session goes on from its total. A `+` after the amount means that some calls have no known cost, so the session may have cost more: a reply you stopped, one that broke off, one that OpenRouter gave no price for, or, in a resumed session, one made before the app recorded costs. With your own provider key inside OpenRouter (BYOK) every call is such a one, because OpenRouter reports only its own fee and the provider bills you separately. Other providers and Ollama show no cost, and neither do `--shared` sessions (it is saved, and shown when you open the session without `--shared`).
- Effort: with `effort`, every request to that model asks for it, as `reasoning.effort` on `openrouter.ai` and as `reasoning_effort` elsewhere. If the server refuses it, the turn ends with its error. Without it neither field is sent. `/effort` changes it for the model in use until you quit and wins over the setting: it goes with every later request to that model, also from subagents and compactions, other models keep their own, and it is saved nowhere (disconnecting or connecting the provider again forgets it). For `openrouter.ai` it offers the levels in the model's entry of its list; elsewhere, or when that list can't be read, all seven, and the list says that the provider didn't say which ones the model accepts. Changing it in a session with messages can lose the prompt cache, so the next request may cost more. It isn't there for Ollama models, in `--shared` sessions or in editors.
- Reasoning: on `openrouter.ai`, a reply's `reasoning_details` go back with that message in later requests, so the model keeps its train of thought between tool calls. `"reasoning": true` sends back what any provider sent, in the field it came in (`reasoning_content`, `reasoning` or `reasoning_details`); `"reasoning": false` sends nothing back. It is left out once something before it changes (signed or structured reasoning) and dropped on a model switch. The reasoning text is never shown and never saved; a local session's status line says `thinking` while it arrives.

### 10. Develop and test

| Command | What it does |
| --- | --- |
| `make cli-check` | `ruff check --fix` + `ty check` (fixes files) |
| `make cli-check-ci` | The same without fixes, as CI runs it |
| `make cli-test` | pytest suite |
| `uv run --directory apps/cli pytest tests/path/test_file.py::test_name -q` | One test |
| `make cli-eval` | Real-model smoke test (needs Ollama) |

`make cli-eval` runs four fixed tasks (`find`, `rename`, `rules`, `command`) without the UI, each in a throwaway copy of `apps/cli/evals/fixtures/sample`. It prints pass counts and median steps, tokens and time, and writes `apps/cli/.eval/<UTC timestamp>.json`. Settings: `EVAL_RUNS` (default 3), `EVAL_TASKS=find,rename`, `EVAL_TIMEOUT` (seconds, default 300), `EVAL_KEEP=1` (keep the temp folders). Without Ollama it prints a skip line and exits 0. `bash` runs with your real environment, so the tasks allow only fixed commands. It is not part of `make test` or CI.

