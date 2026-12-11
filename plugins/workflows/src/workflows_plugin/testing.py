"""Test helpers: workflow data, fake tools and a fake `Operation`. Nothing here runs a model, a process or the network.

The app's /workflow tests (`apps/cli/tests/ui/test_workflow_command.py`) use the data and the fake tools too."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from sdk.events import ToolProgress
from sdk.provider import Done, Message, ProviderError, TextDelta, ToolCall
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult, Work
from sdk.tools.paths import resolve_path

from workflows_plugin.recipes.loader import parse_workflow
from workflows_plugin.recipes.model import Workflow

SCHEMA = {
    "type": "object",
    "properties": {
        "scenes": {
            "type": "array",
            "minItems": 1,
            "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {"image_prompt": {"type": "string"}, "narration": {"type": "string"}},
                "required": ["image_prompt", "narration"],
            },
        }
    },
    "required": ["scenes"],
}


def reel_data(pic_path: str = "{folder}/s{index}.png", folder: str | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "description": "make a reel",
        "steps": [
            {"id": "story", "kind": "model", "prompt": "Write scenes about {input}", "schema": SCHEMA},
            {
                "id": "pic",
                "kind": "each",
                "over": "story.scenes",
                "tool": "generate_image",
                "args": {"prompt": "{item.image_prompt}", "path": pic_path},
            },
            {
                "id": "voice",
                "kind": "each",
                "over": "story.scenes",
                "tool": "speak",
                "args": {"prompt": "{item.narration}", "path": "{folder}/v{index}.wav"},
            },
            {
                "id": "video",
                "kind": "tool",
                "tool": "assemble_video",
                "args": {
                    "path": "{folder}/reel.mp4",
                    "scenes": {"$map": "story.scenes", "to": {"image": "{folder}/s{index}.png"}},
                },
            },
        ],
    }
    if folder is not None:
        data["folder"] = folder
    return data


def workflow(data: dict[str, Any] | None = None, tmp: Path = Path("/w/reel.json")) -> Workflow:
    return parse_workflow("reel", "project", tmp, json.dumps(data or reel_data()).encode())


def scenes(n: int) -> str:
    return json.dumps({"scenes": [{"image_prompt": f"p{i}", "narration": f"n{i}"} for i in range(1, n + 1)]})


def answer(text: str) -> list[Any]:
    return [TextDelta(text), Done(20, 10)]


def scenes_with(narrations: list[str]) -> str:
    return json.dumps(
        {"scenes": [{"image_prompt": f"p{i}", "narration": n} for i, n in enumerate(narrations, 1)]}
    )


@dataclass
class Gate:
    """A point where a fake reply stops until the test lets it go (`reached` is set on arrival)."""

    reached: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


# --- fake tools -------------------------------------------------------------------------------


class WriteFileTool(Tool):
    """Writes `content` (default: the prompt, else the tool name) to `path`; fails when `fail` is true."""

    name: ClassVar[str] = "write_file"
    description: ClassVar[str] = "writes a file"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "prompt": {"type": "string"},
            "path": {"type": "string"},
            "fail": {"type": "boolean"},
        },
        "required": ["path"],
    }
    needs_approval: ClassVar[bool] = True
    mutating: ClassVar[bool] = True

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_on: set[str] = set()  # paths whose call fails
        self.invalid_on: dict[str, str] = {}  # path -> error text of an `invalid` refusal
        self.timeout_on: set[str] = set()  # paths whose call fails with a timeout
        self.log: list[str] | None = None  # shared by several tools: "<tool>:<file name>" per call, in call order

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        async def execute() -> ToolResult:
            self.calls.append(dict(args))
            if self.log is not None:
                self.log.append(f"{self.name}:{Path(args['path']).name}")
            if ctx.progress is not None:
                ctx.progress(ToolProgress("halfway"))
            if args["path"] in self.invalid_on:
                return ToolResult(self.invalid_on[args["path"]], True, "invalid")
            if args["path"] in self.timeout_on:
                return ToolResult("timed out after 900 s", True, "failed")
            if args.get("fail") or args["path"] in self.fail_on:
                return ToolResult("it broke", True, "failed")
            path = resolve_path(ctx, args["path"])
            if ctx.journal is not None:
                ctx.journal.before(path)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(args.get("prompt") or self.name))
            finally:
                if ctx.journal is not None:
                    ctx.journal.after(path)
            return ToolResult(f"wrote {args['path']}", False, "1 file")

        return Prepared(None, execute)


class GenerateImage(WriteFileTool):
    name: ClassVar[str] = "generate_image"

    def work(self, args: dict[str, Any], ctx: ToolContext, done: bool = False) -> Work | None:
        return Work(float(args.get("width", 1024) * args.get("height", 1024) * args.get("steps", 9)), 4.24e-5)


class Speak(WriteFileTool):
    name: ClassVar[str] = "speak"

    def work(self, args: dict[str, Any], ctx: ToolContext, done: bool = False) -> Work | None:
        return Work(1.0, 4.0)


class AssembleVideo(WriteFileTool):
    name: ClassVar[str] = "assemble_video"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "scenes": {"type": "array"}},
        "required": ["path"],
    }

    def work(self, args: dict[str, Any], ctx: ToolContext, done: bool = False) -> Work | None:
        scenes = args.get("scenes")
        return Work(float(len(scenes) if isinstance(scenes, list) and scenes else 1), 6.5)


class SlowTool(WriteFileTool):
    """Waits at a `Gate` before writing, so a test can cancel it mid-call."""

    name: ClassVar[str] = "slow"
    mutating: ClassVar[bool] = False
    uncancellable: ClassVar[bool | None] = False  # a cancel interrupts the wait at once

    def __init__(self, gate: Gate) -> None:
        super().__init__()
        self.gate = gate

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        inner = await super().prepare(args, ctx)
        assert isinstance(inner, Prepared)

        async def execute() -> ToolResult:
            self.gate.reached.set()
            await asyncio.wait_for(self.gate.release.wait(), 5)
            return await inner.execute()

        return Prepared(None, execute)


class ReadOnlyTool(Tool):
    name: ClassVar[str] = "peek"
    description: ClassVar[str] = "reads"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        return ToolResult("seen")


def tools_by_name(*tools: Tool) -> dict[str, Tool]:
    return {t.name: t for t in tools}


def make_workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


class _Unit:
    keep = False


class FakeOperation:
    """A scripted `sdk.operations.Operation`: replies come from `script` (a reply is a list of provider events, a
    `Gate` in the list stops there), calls run the offered tools directly, the plan dialog answers `answer_yes` and
    records what it was shown."""

    def __init__(
        self,
        ctx: ToolContext,
        tools: Sequence[Tool],
        script: list[list[Any]],
        *,
        answer_yes: Callable[[], bool] = lambda: True,
        denied: Callable[[Tool, Mapping[str, Any]], str | None] = lambda tool, args: None,
        plan: bool = False,
    ) -> None:
        self.ctx = ctx
        self._tools = list(tools)
        self.script = script
        self.requests: list[list[Message]] = []
        self.plans: list[tuple[str, str, tuple[str, ...]]] = []
        self.units: list[str] = []  # every unit entered
        self.kept: list[str] = []  # the units left in the undo log (`keep` true when they ended)
        self.statuses: list[str | None] = []
        self.lines: list[tuple[str, str]] = []
        self.approved: set[str] = set()
        self._answer_yes = answer_yes
        self._denied = denied
        self._plan = plan

    def tools(self) -> Sequence[Tool]:
        return self._tools

    def denied(self, tool: Tool, args: Mapping[str, Any]) -> str | None:
        return self._denied(tool, args)

    def plan_mode(self) -> bool:
        return self._plan

    @asynccontextmanager
    async def unit(self, prompt: str) -> AsyncGenerator[_Unit]:
        self.units.append(prompt)
        unit = _Unit()
        try:
            yield unit
        finally:
            if unit.keep:
                self.kept.append(prompt)

    async def ask(self, messages: Sequence[Message]) -> str | ProviderError:
        self.requests.append(list(messages))
        if not self.script:
            return ProviderError("no scripted reply")
        text = ""
        for event in self.script.pop(0):
            if isinstance(event, Gate):
                event.reached.set()
                await event.release.wait()
            elif isinstance(event, TextDelta):
                text += event.text
        return text

    async def approve(self, title: str, text: str, ids: Collection[str]) -> bool:
        self.plans.append((title, text, tuple(ids)))
        if self._answer_yes():
            self.approved.update(ids)
            return True
        return False

    async def call(self, call: ToolCall, progress: Callable[[str], None]) -> ToolResult:
        tool = next(t for t in self._tools if t.name == call.name)
        ctx = ToolContext(
            workspace=self.ctx.workspace,
            bash_timeout=self.ctx.bash_timeout,
            progress=lambda event: progress(event.text) if isinstance(event, ToolProgress) else None,
        )
        prepared = await tool.prepare(dict(call.arguments), ctx)
        if isinstance(prepared, ToolResult):
            return prepared
        return await prepared.execute()

    def status(self, text: str | None) -> None:
        self.statuses.append(text)

    def line(self, level: Literal["info", "warn", "error"], text: str) -> None:
        self.lines.append((level, text))
