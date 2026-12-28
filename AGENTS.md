# AGENTS.md

Instructions for coding agents working in this repo. An `AGENTS.md` deeper in the tree adds to this one for the
files under it. The `agent` CLI built here reads every `AGENTS.md` from the git root down to its workspace (a
folder's `CLAUDE.md` when it has none), plus the global `AGENTS.md` and the files named in the `instructions` setting
(`packages/py/engine/src/engine/instructions.py`).

## Project overview

`agent` is a terminal coding agent: a Textual TUI and Typer CLI on top of an engine with no UI code. It runs on a
local Ollama model or an OpenAI-compatible provider. The repo also holds a placeholder FastAPI API. It's a moon + uv
monorepo, all Python 3.15.2, built on the same architecture as `exateks/auth`.

| Path | moon id | What it is |
|---|---|---|
| `apps/cli/` | `cli` | The `agent` command. `src/main.py` is the Typer entry point. Also `src/commands/`, `src/config/`, `src/terminal/` and `src/ui/` (the Textual app). |
| `packages/py/engine/` | `engine` | The engine, with no UI code: the agent loop, tools, sessions, permissions, MCP, providers and the daemon. |
| `packages/py/sdk/` | `sdk` | Shared code that uses only the standard library: the tool contract, guardrails, redaction, file and process helpers, and `sdk.testing`. |
| `hooks/` | `hooks` | The shipped `PostToolUse` hook script `hooks/format`. |
| `apps/api/` | `api` | A FastAPI service on Postgres through Tortoise ORM. The entry point is `src.main:app`. |

Each project is self-contained, with its own `pyproject.toml`, `.venv` and `moon.yml`. The root `makefile` holds no
logic: each target runs `moon run <id>:<task>`. Run `make help` to list the targets.

## Setup

- Once per clone, run `proto install`. It installs moon and uv at the versions pinned in `.prototools`.
- Install a project's venv with `make <id>-sync`, for example `make cli-sync` or `make engine-sync`. For the API, use
  `make api-install`. uv fetches Python 3.15.2 if it's missing.
- Copy `apps/api/.env.example` to `apps/api/.env` and `apps/cli/.env.example` to `apps/cli/.env`. Never commit a
  `.env`.
- Optionally, install the git hooks with `uv run --directory apps/api pre-commit install`.
- The CLI needs Ollama running at `AGENT_OLLAMA_URL`. The default model is `qwen2.5:7b-instruct`.

## Build, run and check

Run these from the repo root.

| What | Command |
|---|---|
| Lint with fixes, then type-check every project (this edits files) | `make check` |
| Lint and type-check one project without fixing (what CI runs) | `make <id>-check-ci` or `moon run <id>:check-ci` |
| Every test suite | `make test` |
| One project's tests | `make <id>-test` |
| One test | `uv run --directory <project> pytest tests/path/test_x.py::test_name -q` |
| Run the TUI (its workspace is `apps/cli/`) | `make cli-run` |
| Run a CLI command | `make cli-run ARGS="health check"` |
| Install or remove `agent` on your PATH (editable uv tool) | `make cli-install` / `make cli-uninstall` |
| Real-model smoke test (needs Ollama) | `make cli-eval` |
| Start Postgres and the API in Docker (API `:8000`, Postgres `:5410`) | `make api-up` |
| Apply migrations in the running container | `make api-migrate` |

In these commands, `<id>` is one of `api`, `sdk`, `engine`, `cli` or `hooks`.

## Code style

- ruff and ty run through the moon `check` tasks. **Never run `ruff format`**: since 0.15 it rewrites
  `except (A, B):` into invalid Python. That's why pre-commit and `check` run only `ruff check --fix`.
- Imports go one way only:
  - The CLI imports the engine. The engine never imports the CLI.
  - The SDK imports neither, and uses only the standard library.

  `test_boundary.py` in `packages/py/{engine,sdk}/tests/` enforces this.
- Only `apps/cli/src/commands/api.py` and `packages/py/engine/src/engine/client/` make HTTP calls.
- API layers: `route/` → `service/` → `data/repo/`.
  - Schemas go in `data/schema/`, enums in `data/type/`, domain logic in `lib/` and FastAPI dependencies in `deps/`.
  - Services come from the `get_<name>_service` factories in `src/service/__init__.py`.
  - Responses are `Success.ok(...).to_resp()` (`src/core/success.py`) or a raised `Error` (`src/core/error.py`).
  - Models subclass `Base` (`src/core/base.py`). Document every model in `apps/api/docs/model.md`.
- The agent reads its settings from `~/.config/agent/` and from the workspace's `.agent/` folder (`settings.json`
  and `mcp.json`). `.agent/` is gitignored here.

## Testing

- Each project's tests mirror its source tree under `tests/`, and test files are named `test_*.py`.
- Tests never touch the network. The autouse fixtures in `engine.testing.plugin`, loaded with
  `pytest_plugins = ["engine.testing.plugin"]`, block it, and also give each test its own data and config folders. A
  loopback test server must register its port in `LOCAL_TEST_PORTS`.
- Never call real models or downloads from tests. Use the fakes in `engine.testing` and `sdk.testing` instead.
- Keep the engine suite under 600 tests, the CLI suite under 400 and every other suite under 200. Add cases to a
  parametrized test instead of writing new near-identical tests.
- CI only lints and type-checks, so run the covering tests while you work and `make test` before committing.

## Commits and PRs

- The default branch is `dev`. Branch from it as `<type>/<short-kebab-name>` and target PRs at `dev`.
- Use Conventional Commits with an imperative summary of about 72 characters, for example
  `feat: redact API-key headers and cookies in tool output` or
  `refactor: move the engine to packages/py/engine`. The body explains why.
- Before committing, run `make <id>-check-ci` for each project you touched, and `make test`.
- CI (`.github/workflows/ci.yml`) runs `check-ci` for every project on each PR and on each push to `dev`.
- Write PR bodies with Summary, Changes and Testing sections.

## Security

- Never commit `.env` files, secrets, `uv.lock` (it's gitignored, so CI resolves dependencies fresh) or anything under
  `docs/conf/`.
- Pass every tool result, hook context and export string through the guard's redactor (`sdk/guardrails`).
- Ask before weakening a guard: protected paths, approvals, trust prompts or the config watch.
- Ask before changing a persisted format: session JSONL records, trust stores, the export schema or the daemon's wire
  protocol.
- Language servers run like hooks: project servers start only after the user trusts `.agent/settings.json` (and global ones after the global config is trusted), and navigation must never start an untrusted or withdrawn one. Never start one in `--shared`, `agent run` or a subagent.
- Project instruction URLs share project trust: fetch them only while `.agent/settings.json` is trusted, list each in the trust prompt, and drop their text when the config watch sees the file change.
- A key from `/connect` is plain text only in `providers.json` (0600, a protected path, written only through `Connections`), in `KeyInput` while it is typed, in the guard's redactor and in the header of a request to its provider. Everywhere else it is a `Secret`: never put it, or anything derived from it, in a message, a log, a widget or the prompt history.
- Checkpoints and tasks use a separate shadow repo. Never let them touch the user's own git repository.
- `/diff` reads the user's repository only through `packages/py/engine/src/engine/uncommitted.py`. Never use `git diff` or `git status` for it: they run the repository's own filter programs.

## Destructive commands

Ask before you run any of these:

- `make clean` and `make api-clean-volumes` delete the API's database volume.
- `make api-clean-all` deletes the API's volumes and images.
- `make api-clean-host` prunes all unused Docker data on the machine.

`make down` (`api-down`) removes only the containers.
