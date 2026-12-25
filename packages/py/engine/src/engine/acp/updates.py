"""Engine events as ACP updates. Pure functions; every text goes through a `Clean`, because the engine redacts tool
results and diff previews but not labels, arguments, commands or paths. Two texts do not: what an approval asks about
(`approval`) and the model's live reply."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from acp.schema import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AvailableCommand,
    AvailableCommandInput,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    ContentToolCallContent,
    CurrentModeUpdate,
    ElicitationSchema,
    ElicitationStringPropertySchema,
    EnumOption,
    FileEditToolCallContent,
    PlanEntry,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionMode,
    SessionModeState,
    SessionUpdateNotice,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UnstructuredCommandInput,
    UsageUpdate,
    UserMessageChunk,
)
from sdk.guardrails.redact import drop_partial_tail
from sdk.guardrails.setup import Guardrails
from sdk.text import escape_display, one_line
from sdk.tools.base import Preview, ToolResult

from engine.approval import ApprovalRequest
from engine.commands.loader import Command
from engine.events import ToolFinished, ToolStarted
from engine.mode import Mode
from engine.questions import Question
from engine.todo import TodoItem

Kind = Literal["read", "edit", "search", "execute", "think", "fetch", "other"]
Content = ContentToolCallContent | FileEditToolCallContent

WITHHELD = "(withheld: redaction failed)"
TITLE_LIMIT = 300  # characters of a tool call's title; an approval shows the whole command below it
FULL_TEXT_BELOW = " (full text below)"  # ends an approval's title that is not the whole label
MODE_OPTION = "mode"  # the config option's id and category
MODEL_OPTION = "model"  # the same
FAILURES = ("error", "denied", "denied by rule", "redaction failed", "timeout", "interrupted")  # summaries of saved calls
EDIT_TOOLS = ("write", "edit", "multi_edit")
KINDS: dict[str, Kind] = {
    "read": "read",
    **dict.fromkeys(EDIT_TOOLS, "edit"),
    "grep": "search",
    "glob": "search",
    "bash": "execute",
    "web_fetch": "fetch",
    "web_search": "fetch",
    "task": "think",
    "todo": "think",
}
MODES: dict[Mode, tuple[str, str]] = {
    Mode.BUILD: ("Build", "Asks before edits and commands"),
    Mode.EDITS: ("Edits", "Applies file edits in the workspace without asking; still asks before commands"),
    Mode.PLAN: ("Plan", "Reads and plans; changes no files"),
}
_HUNK = re.compile(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_FILE = re.compile(r"^--- .*\n\+\+\+ b/(.*)(?=\n@@ |\n?\Z)", re.MULTILINE)  # a file's header, not a line that looks like one
_EXIT = re.compile(r"exit (-?\d+)")
_PLAN_STATUS: dict[str, Literal["pending", "in_progress", "completed"]] = {
    "pending": "pending",
    "in_progress": "in_progress",
    "done": "completed",
}


def sendable(text: str) -> str:
    """`text` without lone surrogates, which cannot be sent."""
    return text.encode("utf-8", "replace").decode()


class Clean:
    """Text as the editor may see it: secrets replaced, and nothing at all when redaction fails."""

    def __init__(self, guard: Guardrails) -> None:
        self._guard = guard

    def __call__(self, text: str) -> str:
        try:
            return self._guard.redactor.redact(sendable(text))[0]
        except Exception:  # not its text: it can quote what was being redacted
            return WITHHELD

    def cut(self, text: str) -> str:
        """`text` that the engine may have cut before it got here (it ends with an ellipsis). A secret at the cut is
        only a part, which no pattern knows, so the last word goes too."""
        shown = self(text)
        if shown == WITHHELD or not text.endswith("…"):
            return shown
        return drop_partial_tail(shown.removesuffix("…"))[0] + "…"


def written(text: str) -> str:
    """`text` with control and reordering characters written out, so nothing in it hides from the user."""
    return re.sub(r"[^\n\t]+", lambda run: escape_display(run.group()), text)


def fenced(text: str) -> str:
    """`text` as a Markdown code block that nothing in it can close."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{text.removesuffix('\n')}\n{fence}"


def _text(text: str) -> ContentToolCallContent:
    return ContentToolCallContent(type="content", content=TextContentBlock(type="text", text=text))


def title(label: str, clean: Clean) -> str:
    return one_line(clean.cut(label), TITLE_LIMIT) or "tool call"


def failed(name: str, result: ToolResult) -> bool:
    """An error, or a command that ended with another code than 0 (the engine does not call that an error)."""
    code = _EXIT.fullmatch(result.summary) if name == "bash" else None
    return result.is_error or (code is not None and code.group(1) != "0")


def replayed_call(call_id: str, name: str, label: str, summary: str, output: str, clean: Clean) -> ToolCallStart:
    """A call of a saved session, in one update: it ended long ago, and only its texts were kept."""
    bad = summary in FAILURES or failed(name, ToolResult("", False, summary))
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=call_id,
        title=title(label or name, clean),
        kind=KINDS.get(name, "other"),
        status="failed" if bad else "completed",
        content=[_text(fenced(clean(output)))] if output else [],
    )


# diffs


def _absolute(raw: str, root: Path) -> str:
    return os.path.normpath(os.path.join(root, os.path.expanduser(raw)))


def hunks(body: str, root: Path) -> list[FileEditToolCallContent] | None:
    """A unified diff as one old and new text per hunk. None when any of it does not add up (it was cut, or a secret of
    several lines was replaced): then the diff's own text is shown instead of a wrong edit."""
    lines = body.splitlines(keepends=True)  # as `unified_diff` split them
    edits: list[FileEditToolCallContent] = []
    path = ""
    at = 0
    while at < len(lines):
        line = lines[at]
        at += 1
        if line.startswith("--- ") and at < len(lines) and lines[at].startswith("+++ b/"):
            path = _absolute(lines[at].removeprefix("+++ b/").rstrip("\n"), root)
            at += 1
        elif path and (header := _HUNK.match(line)) is not None:
            old_left, new_left = (int(count) if count else 1 for count in header.groups())
            old: list[str] = []
            new: list[str] = []
            while old_left > 0 or new_left > 0:  # the header's counts, not what a line looks like
                if at >= len(lines):
                    return None
                mark, text = lines[at][0], lines[at][1:]
                at += 1
                if mark == "-" and old_left == 1:
                    added = next((i for i, later in enumerate(lines[at:]) if not later.startswith("+")), len(lines) - at)
                    if new_left - min(added, new_left) == 1:
                        # The old file has no newline at its end, so its last line and the next one are one line here.
                        if text.count("+") != 1:
                            return None
                        text, _, first = text.partition("+")
                        new.append(first)
                        new_left -= 1
                if mark in " -":
                    old.append(text)
                    old_left -= 1
                if mark in " +":
                    new.append(text)
                    new_left -= 1
                if mark not in " +-":
                    return None
            if old_left or new_left:
                return None
            edits.append(FileEditToolCallContent(type="diff", path=path, old_text="".join(old), new_text="".join(new)))
        elif line.strip():  # an empty line stands between two files of a `multi_edit`
            return None
    return edits or None


def _new_file(name: str, preview: Preview, body: str, root: Path, clean: Clean) -> FileEditToolCallContent:
    path = _absolute(clean(preview.title).removeprefix(f"{name} "), root)
    return FileEditToolCallContent(type="diff", path=path, old_text=None, new_text=body)


def edits_of(name: str, preview: Preview | None, root: Path, clean: Clean) -> list[Content]:
    """What a file change looks like: its diff, or the diff's text when it cannot be split into hunks."""
    if preview is None or name not in EDIT_TOOLS:
        return []
    body = clean(preview.body)
    if preview.kind == "content":
        return [_new_file(name, preview, body, root, clean)]
    return [*(hunks(body, root) or [_text(fenced(written(body)))])]


def paths_of(name: str, preview: Preview | None, root: Path, clean: Clean) -> list[str]:
    """The files of a change, also of a diff that is shown as text: then they come from its file headers."""
    edits = edits_of(name, preview, root, clean)
    paths = [item.path for item in edits if isinstance(item, FileEditToolCallContent)]
    if edits and not paths and preview is not None:
        paths = [_absolute(raw, root) for raw in _FILE.findall(clean(preview.body))]
    return list(dict.fromkeys(paths))


def _locations(paths: Sequence[str]) -> list[ToolCallLocation] | None:
    return [ToolCallLocation(path=path) for path in dict.fromkeys(paths)] or None


# tool calls


def tool_started(call_id: str, event: ToolStarted, clean: Clean) -> ToolCallStart:
    return ToolCallStart(
        session_update="tool_call",
        tool_call_id=call_id,
        title=title(event.label, clean),
        kind=KINDS.get(event.name, "other"),
        status="in_progress",
    )


def tool_finished(
    call_id: str,
    name: str,
    event: ToolFinished,
    root: Path,
    clean: Clean,
    before: Sequence[Content] = (),
    paths: Sequence[str] = (),
) -> ToolCallProgress:
    """The end of a call: `before` (what a `task` call showed so far, with the files' `paths`), the applied change, then
    the output."""
    applied = event.preview if event.applied else None
    content: list[Content] = [*before, *edits_of(name, applied, root, clean)]
    if event.result.output:
        content.append(_text(fenced(clean(event.result.output))))
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=call_id,
        status="failed" if failed(name, event.result) else "completed",
        content=content,
        locations=_locations([*paths, *paths_of(name, applied, root, clean)]),
    )


def tool_ended(call_id: str) -> ToolCallProgress:
    """A call the turn's end cut short."""
    return ToolCallProgress(session_update="tool_call_update", tool_call_id=call_id, status="failed")


def child_line(event: ToolStarted | ToolFinished, label: str, name: str, clean: Clean) -> str:
    """One call of a subagent, as a line of its `task` call."""
    if isinstance(event, ToolStarted):
        return f"… {label}"
    summary = one_line(clean(event.result.summary), TITLE_LIMIT)
    return f"{'✗' if failed(name, event.result) else '✓'} {label}" + (f" ({summary})" if summary else "")


def task_content(lines: Sequence[str], changes: Sequence[Content]) -> list[Content]:
    return [*([_text(fenced("\n".join(lines)))] if lines else ()), *changes]


def task_progress(
    call_id: str, lines: Sequence[str], changes: Sequence[Content], paths: Sequence[str]
) -> ToolCallProgress:
    """A `task` call so far, whole each time: an update's content replaces the one before."""
    return ToolCallProgress(
        session_update="tool_call_update",
        tool_call_id=call_id,
        content=task_content(lines, changes),
        locations=_locations(paths),
    )


def _asked(name: str, preview: Preview, root: Path, clean: Clean) -> list[Content]:
    """The change or command to approve. A diff holds lines of the file, so it is redacted. Anything else is the model's
    own text and is shown exactly, never redacted or cut: redaction can hide part of what runs."""
    if preview.kind == "diff":
        return edits_of(name, preview, root, clean) or [_text(fenced(written(clean(preview.body))))]
    body = written(preview.body)
    if preview.kind == "content" and name in EDIT_TOOLS:
        return [_new_file(name, preview, body, root, clean)]
    return [_text(fenced(body))]


def approval(call_id: str, request: ApprovalRequest, root: Path, clean: Clean) -> ToolCallUpdate:
    """What the user decides about: the tool, the whole command or diff, the protected path and the subagent. A title
    that redaction or its limit changed says so, and the content then has all of it."""
    content: list[Content] = []
    name = title(request.label, clean)
    if name != (one_line(request.label, sys.maxsize) or name):
        name += FULL_TEXT_BELOW
        if request.preview is None or request.preview.kind != "command":  # a command is below anyway
            content.append(_text(fenced(written(request.label))))
    if request.protected_path:
        content.append(_text(f"Protected path: {written(clean(request.protected_path))}"))
    if request.subagent:
        content.append(_text(f"Asked by the subagent {written(clean(request.subagent))}"))
    if request.preview is not None:
        content += _asked(request.tool, request.preview, root, clean)
    return ToolCallUpdate(
        tool_call_id=call_id,
        title=name,
        kind=KINDS.get(request.tool, "other"),
        content=content,
        locations=_locations(paths_of(request.tool, request.preview, root, clean)),
    )


# text, notices, the plan, the options


def message(text: str, message_id: str) -> AgentMessageChunk:
    return AgentMessageChunk(
        session_update="agent_message_chunk",
        content=TextContentBlock(type="text", text=text),
        message_id=message_id,
    )


def user_message(text: str, message_id: str) -> UserMessageChunk:
    return UserMessageChunk(
        session_update="user_message_chunk",
        content=TextContentBlock(type="text", text=text),
        message_id=message_id,
    )


def notice(level: str, text: str) -> SessionUpdateNotice:
    """A notice; its first line is the title."""
    first, _, rest = text.strip().partition("\n")
    return SessionUpdateNotice(
        session_update="notice",
        severity="warning" if level == "warn" else level,
        title=first or "(empty notice)",
        description=rest or None,
    )


def notice_text(level: str, text: str) -> str:
    """A notice as a message of its own, for an editor that has no notices."""
    return f"**{'Error' if level == 'error' else 'Warning'}:** {text.strip()}\n\n"


def plan(items: Sequence[TodoItem], clean: Clean) -> AgentPlanUpdate:
    return AgentPlanUpdate(
        session_update="plan",
        entries=[PlanEntry(content=clean(i.content), priority="medium", status=_PLAN_STATUS[i.status]) for i in items],
    )


def mode_state(mode: Mode) -> SessionModeState:
    modes = [SessionMode(id=m.value, name=name, description=text) for m, (name, text) in MODES.items()]
    return SessionModeState(current_mode_id=mode.value, available_modes=modes)


def config_options(mode: Mode, model: str, models: Iterable[str]) -> list[SessionConfigOptionSelect]:
    """Both selectors. `model` and `models` are names as the editor may see them."""
    return [
        SessionConfigOptionSelect(
            type="select",
            id=MODE_OPTION,
            name="Mode",
            category="mode",
            current_value=mode.value,
            options=[SessionConfigSelectOption(value=m.value, name=n, description=t) for m, (n, t) in MODES.items()],
        ),
        SessionConfigOptionSelect(
            type="select",
            id=MODEL_OPTION,
            name="Model",
            category="model",
            current_value=model,
            options=[SessionConfigSelectOption(value=name, name=name) for name in models],
        ),
    ]


def options_changed(options: list[SessionConfigOptionSelect]) -> ConfigOptionUpdate:
    return ConfigOptionUpdate(session_update="config_option_update", config_options=[*options])


def mode_changed(mode: Mode) -> CurrentModeUpdate:
    return CurrentModeUpdate(session_update="current_mode_update", current_mode_id=mode.value)


def usage(used: int, window: int) -> UsageUpdate:
    return UsageUpdate(session_update="usage_update", used=used, size=window)


def commands(found: Sequence[Command], clean: Clean) -> AvailableCommandsUpdate:
    """The custom commands. One whose name the redactor changes could not be called by it, so it is left out."""
    return AvailableCommandsUpdate(
        session_update="available_commands_update",
        available_commands=[
            AvailableCommand(
                name=command.name,
                description=one_line(clean(command.description or ""), TITLE_LIMIT) or "Custom command",
                input=AvailableCommandInput(root=UnstructuredCommandInput(hint="arguments")),
            )
            for command in found
            if clean(command.name) == command.name
        ],
    )


# questions


def question_form(question: Question, clean: Clean) -> tuple[str, ElicitationSchema, dict[str, str]]:
    """The message and the form for a question, and what each choice it offers stands for. Nothing is required and
    nothing preselected: an empty form is no answer."""
    choices: dict[str, str] = {}
    for option in question.options:
        choices.setdefault(written(clean(option)), option)
    properties: dict[str, ElicitationStringPropertySchema] = {}
    if choices:
        offered = [EnumOption(const=shown, title=shown) for shown in choices]
        properties["choice"] = ElicitationStringPropertySchema(type="string", title="Answer", one_of=offered)
    typed = "Another answer (used instead of the choice)" if choices else "Answer"
    properties["answer"] = ElicitationStringPropertySchema(type="string", title=typed)
    return written(clean(question.question)), ElicitationSchema(type="object", properties={**properties}), choices


def answer_of(content: object, choices: dict[str, str]) -> str | None:
    """The answer in a form's content: the typed text, else an option that was offered, else none."""
    if not isinstance(content, dict):
        return None
    typed, choice = content.get("answer"), content.get("choice")
    if isinstance(typed, str) and typed.strip():
        return typed
    return choices.get(choice) if isinstance(choice, str) else None
