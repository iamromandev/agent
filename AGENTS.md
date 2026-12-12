# AGENTS.md

Agent: a terminal coding agent (Textual TUI + Typer CLI over a UI-free engine) and a placeholder FastAPI API, in one
moon + uv monorepo on Python 3.15. Same architecture as `exateks/auth`. This file is what every session needs; the
feature specs live in `docs/` (see the index at the end) — read the doc for an area before changing it.

## Repository layout

| Path | Package / moon project | What it is |
| --- | --- | --- |
| `apps/api/` | `src` / `api` | FastAPI service (Postgres via Tortoise ORM). |
| `apps/cli/` | `src` (flat) / `cli` | The `agent` command: `main.py` (Typer), `commands/`, `config/`, `terminal/`, `ui/` (Textual app). |
| `packages/py/engine/` | `engine` / `engine` | UI-free coding-agent engine: loop, tools, sessions, permissions, MCP, providers, daemon. |
| `packages/py/sdk/` | `sdk` / `sdk` | Stdlib-only shared code: tool contract, guardrails, redaction, file and process helpers, test helpers. |
| `hooks/` | scripts / `hooks` | Shipped `PostToolUse` hook scripts `hooks/format` and `hooks/check` (stdlib Python 3.9+). |
| `mcp/image/`, `mcp/media/` | `image`, `media` / `image-mcp`, `media-mcp` | Stdio MCP servers for image generation/editing/upscaling and speech/video (Apple Silicon extras). |
| `docs/` | — | Feature specs by topic. `docs/conf/tasks/` holds local task notes and is never committed. |

Each project is self-contained with its own `pyproject.toml`, `.venv` and `moon.yml`; the root `makefile` only
delegates to `moon run <id>:<task>`. Full description: `docs/repo.md`.

## Commands (run from the repo root)

| Command | What it does |
| --- | --- |
| `proto install` | Once per clone: installs moon and uv at the versions in `.prototools`. |
| `make check` | `ruff check --fix` + `ty check` for every project. **Fixes files.** |
| `moon run <id>:check-ci` (or `make <id>-check-ci`) | Lint + types without fixes, what CI runs. Ids: `api sdk engine cli hooks image-mcp media-mcp`. |
| `make test` | Every pytest suite (not run in CI; run it before committing). |
| `make <id>-test` / `moon run <id>:test` | One project's suite. |
| `uv run --directory <project> pytest tests/path/test_file.py::test_name -q` | One test. |
| `make <id>-sync` | Install a project's venv (`make cli-sync` for the CLI). |
| `make cli-run` (bare `agent`) | Open the TUI on `apps/cli/`; needs Ollama at `AGENT_OLLAMA_URL`. Elsewhere: `uv run --project <repo>/apps/cli agent`. |
| `make cli-run ARGS="health check"` | Run a CLI command. |
| `make cli-install` / `make cli-uninstall` | Install `agent` on the PATH as an editable uv tool; rerun after dependency or package changes. |
| `make cli-eval` | Real-model smoke test (needs Ollama; not in `make test` or CI). |
| `make api-up` / `make api-migrate` | Start Postgres + API containers / run migrations (prefer over raw `docker compose up`). |
| `uv run --directory apps/api pre-commit install` | Install the git hooks once (mirror CI). |

User-facing commands (`agent run`, `agent export`, `agent --shared`, `agent serve`/`stop`) and their flags:
`docs/repo.md#commands-full-reference-run-from-the-repo-root`.

## Setup / test prerequisites

- Python is pinned to exactly `3.15.2`; use `uv` for all Python tooling.
- Copy `apps/api/.env.example` to `apps/api/.env` before tests or dev: `Settings` is instantiated at import, so even hermetic tests fail without it.
- Compose publishes Postgres on **5410** and the API on **8000**.
- `.env` and `uv.lock` are gitignored, so CI resolves fresh dependencies; direct deps are pinned in `pyproject.toml`.

## Boundaries

**Always**
- Run `moon run <id>:check-ci` for every project you touched, and the covering tests, before saying work is done.
- Keep imports one-way: the CLI (`src`) imports the engine; the engine never imports the CLI; the SDK imports neither
  (stdlib only); the MCP servers import only `sdk`, `mcp` and their own deps. Boundary tests enforce this
  (`packages/py/*/tests/test_boundary.py`, `mcp/*/tests/test_boundary.py`).
- Keep HTTP in the clients: only `apps/cli/src/commands/api.py` and `packages/py/engine/src/engine/client/` make HTTP calls.
- Update the matching `docs/*.md` when behaviour changes, and keep every path AGENTS.md and the docs name real.
- Pass every tool result, hook context and export string through the guard's redactor (see `docs/safety.md`).

**Ask first**
- Adding a dependency, a new moon project or a new top-level folder.
- Changing a persisted format: session JSONL records, trust stores, the export schema, the daemon wire protocol.
- Weakening a guard: protected paths, approvals, accept-edits exceptions, trust prompts, the config watch.

**Never**
- Run `ruff format`: it rewrites valid `except (A, B)` into invalid Python. Use `ruff check --fix`.
- Commit `.env` files, secrets, `uv.lock` or anything under `docs/conf/tasks/`.
- Touch the user's own git repository from checkpoints or tasks (they use a separate shadow repo).
- Write to the user's real config, data or sessions folders from tests (fixtures give each test its own).

## Testing rules

- Tests mirror the source tree of their project (`tests/<same folders>`), named `test_*.py`.
- Each suite collects at most **200 tests** (`pytest --collect-only -q`); fold cases into a loop or a parametrized
  test rather than growing past it.
- No network: the autouse fixtures in `engine.testing.plugin` block it (loopback test servers register their port in
  `LOCAL_TEST_PORTS`). Never run real models, mflux, Kokoro, ffmpeg or downloads; use the fakes (`engine.testing`,
  `sdk.testing`, `mcp/*/src/*/testing.py`).
- Shared helpers: `engine.testing` (fixtures, fakes) and `sdk.testing` (`png`, `wait_until`, `make_context`, ...).
- Timing checks use CPU time (`time.process_time`), not wall-clock time, so a busy machine does not fail them.
- Run only the covering tests while working; `make test` before committing.

## Commit / PR rules

- Branch from `dev` as `<type>/<short-kebab-name>` (`feat`, `fix`, `refactor`, `test`, `docs`, `chore`); PRs target `dev`.
- Conventional Commits: an imperative summary of about 72 characters; the body says why.
- Before committing: `moon run <id>:check-ci` for the touched projects and `make test`. CI only lints and type-checks.
- PR body: Summary, Changes, Testing.

## Architecture map

- API: entrypoint `src.main:app`; routers mount at the root (`/health/check`), no `/api` prefix.
- API layering is `route/` → `service/` → `data/repo/`; Pydantic schemas live in `data/schema/`, enums in `data/type/`, domain logic in `lib/`, FastAPI dependencies in `deps/`. API tests mirror `src/`.
- Services are provided by `get_<name>_service` factories in `src/service/__init__.py`; repos by `get_<name>_database_repo` in `src/data/repo/__init__.py`, with interfaces in `<domain>/interface/` and implementations in `<domain>/<name>_db.py`.
- Every response is an envelope: `Success.ok(data=...).to_resp()` (`src/core/success.py`) or a raised `Error` (`src/core/error.py`), rendered by `init_global_errors`.
- Models subclass `IdBase` → `LinkBase` → `Base` in `src/core/base.py`; repos subclass `BaseRepo`; services `BaseService`; schemas `BaseSchema`.
- CLI entry `apps/cli/src/main.py`: bare `agent` opens the Textual app (`src.ui`); `agent run` uses
  `engine/headless.py`; `agent --shared`/`serve` use the daemon in `engine/server/`; `agent export` uses `engine/export/`.
- Engine core: `engine/loop.py` (the agent loop and tool calls), `engine/runtime.py` (`build_runtime`), tools in
  `engine/tools/`, sessions in `engine/session/`, checkpoints in `engine/checkpoints/`, permissions and trust in
  `engine/permissions/`, MCP in `engine/mcp/` + `engine/client/mcp.py`, providers in `engine/provider/`.
- Settings: `~/.config/agent/settings.json` and the workspace's `.agent/settings.json` (permissions, guardrails, hooks,
  `tui`; providers global only); MCP servers in the matching `mcp.json`; sessions under `~/.local/share/agent/sessions/`.
- The in-process plugin system was removed: features are built in, hooks or MCP servers; a `plugins` settings key is
  ignored with a warning (`docs/repo.md#the-removed-plugin-system`).

## Database

- Tortoise ORM + asyncpg on PostgreSQL. Migrations live in `apps/api/src/data/db/migration/` (`0001_initial.py` is empty); `generate_schemas` is off, and `make api-migrate` runs `python -m scripts.migrate` in the container.
- Register every model in `apps/api/src/data/db/model/__init__.py` and document it in `apps/api/docs/model.md`.

## Docs index

Read the doc before changing its area; each holds the exact behaviour, texts, limits and the tests that cover it.

| Doc | Covers | Read when touching |
| --- | --- | --- |
| `docs/repo.md` | Full project description, full command reference, the removed plugin system | project layout, `agent run`/`export`/`--shared` flags, evals |
| `docs/safety.md` | Modes and accept-edits, permission rules, guardrails (protected paths, child environment, redaction), config watch | approvals, `write`/`edit` guards, redaction, trust, config files |
| `docs/sessions.md` | Session storage, `/new` `/fork` `/rename`, `/undo`, checkpoints, `/diff`, `/usage`, instructions, `agent run`, `/init` | the loop's turn handling, session records, undo, diffs |
| `docs/tools.md` | `multi_edit`, `task` and custom subagents, `todo`, skills, persistent memory, web tools | any built-in tool |
| `docs/mcp.md` | MCP client, remote MCP and OAuth, the image and media MCP servers | `engine/mcp/`, `client/mcp.py`, `mcp/` |
| `docs/tui.md` | Message queue, key hints, terminal pane, custom slash commands, `@path` mentions and images, themes, keys | `apps/cli/src/ui/`, `config/` |
| `docs/providers.md` | `/model`, OpenAI-compatible providers | `engine/provider/`, `client/openai.py`, model selection |
| `docs/shared.md` | The shared-session daemon and its clients | `engine/server/`, `client/daemon.py`, `ui/remote.py` |
| `docs/tasks.md` | The `tasks` tool, applying jobs, `/tasks` | `engine/tasks/` |
| `docs/export.md` | `agent export`, `/export`, JSON v1 | `engine/export/`, `session/timeline.py` |
| `docs/hooks.md` | Hooks and the shipped format/check scripts | `engine/hooks/`, `hooks/` |
