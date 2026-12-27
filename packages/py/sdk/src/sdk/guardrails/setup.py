"""What a launch knows about guardrails: the settings read once, and the `Guardrails` value tools and spawn sites share."""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sdk.guardrails.config import GuardConfig, read_guardrails
from sdk.guardrails.env import EnvFilter
from sdk.guardrails.folders import agent_folders
from sdk.guardrails.paths import ProtectedPaths, login_home
from sdk.guardrails.redact import Redactor, drop_partial_tail
from sdk.tools.base import Preview, ToolContext, ToolResult

REDACTION_FAILED = "[redaction failed: output withheld]"
PREVIEW_WINDOW = 100_000  # what redaction reads of a diff preview: the dialog cannot show more, and the cost is bounded


@dataclass
class Guardrails:
    paths: ProtectedPaths
    env: EnvFilter
    redactor: Redactor
    warnings: tuple[str, ...] = ()
    removed_env: tuple[str, ...] = ()  # names only, never values
    redactions: int = 0  # how many secrets were replaced in this run, for /guardrails
    own_folders: tuple[Path, ...] = ()  # the agent's config, data and sessions folders (`agent_folders`), unresolved
    held_keep_env: tuple[str, ...] = ()  # the global keepEnv names ignored while the config watch holds the global config

    def redact_result(self, result: ToolResult) -> ToolResult:
        """`result` with secrets replaced in its output and its display copy.

        Only the output is counted: the display is the same text with colours, and counting it too would count one
        secret twice. When redaction changed anything the display copy is dropped, so the transcript shows the redacted
        output: a secret split by colour codes (`ghp_`, a reset, the rest) is in no piece of the copy that a pattern
        can match. Fails closed (NFR4): if redaction raises, the output is withheld and nothing of it is kept. The
        error text is not used: it could quote the text being redacted."""

        try:
            output, count = self.redactor.redact(result.output)
            display = result.display
            if display is not None:
                display = self.redactor.redact(display)[0]
        except Exception:
            return ToolResult(REDACTION_FAILED, True, "redaction failed")
        self.redactions += count
        if output == result.output and display == result.display:
            return result
        return dataclasses.replace(result, output=output, display=None)

    def redact_preview(self, preview: Preview | None) -> Preview | None:
        """The preview of a call as the user sees it: the body of a diff holds lines of the file as it is, so secrets
        in it are replaced. A command or the full content of a write is the model's own text and shown as it is (the
        user approves exactly what runs). Not counted, and never what a tool writes: only the display changes. A diff
        longer than `PREVIEW_WINDOW` is cut there (the last word with it) and ends with a note of how much is not shown."""
        if preview is None or preview.kind != "diff":
            return preview
        body = preview.body
        hidden = max(len(body) - PREVIEW_WINDOW, 0)
        try:
            shown = self.redactor.redact(body[:PREVIEW_WINDOW])[0]
            if hidden:
                shown, dropped = drop_partial_tail(shown)
                shown += f"\n[{hidden + dropped} characters not shown]"
        except Exception:
            shown = REDACTION_FAILED
        return preview if shown == body else dataclasses.replace(preview, body=shown)

    @classmethod
    def off(cls, workspace: Path) -> Guardrails:
        """For tests and a `ToolContext` without a guard: built-in protected paths, the filter on, no
        scan of the workspace. Built once per home folder and process (the scan of the protected folders is not free,
        and every tool call without a guard asks for one); each caller gets its own redaction counter. The agent's
        own folders come from this process's environment at each call (cheap: no file system access)."""
        return dataclasses.replace(_off(Path.home()), own_folders=agent_folders(os.environ, Path.home()))


@functools.lru_cache(maxsize=8)
def _off(home: Path) -> Guardrails:
    return _build(GuardConfig(), home, {}, also_home=login_home())


def _build(
    config: GuardConfig,
    home: Path,
    env: Mapping[str, str],
    warnings: tuple[str, ...] = (),
    workspace: Path | None = None,
    also_home: Path | None = None,
    secret_names: Collection[str] = (),
    protected: Sequence[str] = (),
) -> Guardrails:
    env_filter = EnvFilter(config.keep_env, frozenset(secret_names))
    paths = ProtectedPaths(home, config.extra_protected, workspace, also_home=also_home, fixed=protected)
    return Guardrails(
        paths,
        env_filter,
        Redactor(env_filter.secret_values(env)),
        warnings,
        tuple(env_filter.removed(env)),
    )


def prepare(
    workspace: Path,
    global_data: Mapping[str, object] | None,
    project_data: Mapping[str, object] | None,
    env: Mapping[str, str],
    *,
    home: Path | None = None,
    global_path: Path | str = "global settings",
    project_path: Path | str = ".agent/settings.json",
    sessions: Path | None = None,
    hold_keep_env: bool = False,
    secret_names: Collection[str] = (),
    protected: Sequence[str] = (),
) -> Guardrails:
    """Build the launch's `Guardrails` from both settings files' parsed data and the agent's own environment.

    `sessions` is the sessions folder, one of the agent's own folders that accept-edits never writes into.
    `hold_keep_env` (the config watch's marker: the global config is held until trusted): the global `keepEnv` is
    treated as empty, so the child environment loses everything the filter normally strips. `secret_names` (a
    provider's `apiKeyEnv` and header variables) are secrets whatever their name: removed from child environments
    unless `keepEnv` lists them, and their values redacted. `protected`: more protected paths (patterns), which no
    setting can remove."""
    config, warnings = read_guardrails(global_data, project_data, global_path=global_path, project_path=project_path)
    held = tuple(sorted(config.keep_env)) if hold_keep_env else ()
    if hold_keep_env:
        config = dataclasses.replace(config, keep_env=frozenset())
    # A `home` given by the caller is used as it is; otherwise both `Path.home()` (from `$HOME`) and the account's
    # recorded home count, because `$HOME` can name any folder.
    home_folder = home if home is not None else Path.home()
    guard = _build(
        config,
        home_folder,
        env,
        tuple(warnings),
        workspace,
        login_home() if home is None else None,
        secret_names,
        protected,
    )
    guard.own_folders = agent_folders(env, home_folder, sessions)
    guard.held_keep_env = held
    return guard


def guard_of(ctx: ToolContext) -> Guardrails:
    """The context's guard; the built-in defaults when it has none (tests, bare tool use)."""
    return ctx.guard if ctx.guard is not None else Guardrails.off(ctx.workspace)
