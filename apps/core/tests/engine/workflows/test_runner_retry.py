"""Retry on resume: the error is saved, `resume` asks the model again, re-plans and reuses finished calls."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any, ClassVar

import pytest
from core.engine.workflows.manifest import load, save
from core.engine.workflows.model import Workflow
from core.engine.workflows.timings import TimingStore
from core.testing.workflow_data import answer, reel_data, scenes, scenes_with, workflow
from core.testing.workflow_fakes import WriteFileTool

from tests.engine.workflows.test_runner import (
    FOLDER,
    Env,
    Sink,
    build,
    lookup,
    run,
)

ERR = "scene 2 is 0.8 s; at least 1 s"


async def invalid_run(tmp_path: Path, second: str, error: str = ERR, **kwargs: Any) -> tuple[Env, Workflow]:
    """A 3-scene run whose video was refused as `invalid`; the provider will answer `second` to the re-ask."""
    env = build(tmp_path, [answer(scenes(3)), answer(second)], **kwargs)
    env.video.invalid_on = {f"{FOLDER}/reel.mp4": error}
    wf = workflow()
    await run(env, wf)
    env.video.invalid_on = {}
    clear(env)
    env.approved.clear()
    return env, wf


def clear(env: Env) -> None:
    for tool in (env.img, env.voice, env.video):
        tool.calls.clear()


def names(tool: Any) -> list[str]:
    return [Path(c["path"]).name for c in tool.calls]


async def test_resume_asks_only_the_story_with_prompt_answer_and_error(tmp_path: Path) -> None:
    env, wf = await invalid_run(tmp_path, scenes_with(["n1", "a longer narration", "n3"]))

    result = await env.runner.resume(lookup(wf), None, Sink(), env.approve)

    assert result.ok, result.line
    assert len(env.provider.requests) == 2
    messages = env.provider.requests[1][0]
    assert [m.role for m in messages] == ["system", "user", "assistant", "user"]
    assert "only one JSON value" in messages[0].content
    assert messages[1].content == "Write scenes about cats"
    assert json.loads(messages[2].content) == json.loads(scenes(3))
    assert f"The tool assemble_video refused the call video: {ERR}" in messages[3].content






























async def test_esc_in_the_reask_after_a_declined_redo_leaves_the_manifest_alone(tmp_path: Path) -> None:
    from core.testing.fakes import Gate

    gate = Gate()
    env, wf = await invalid_run(tmp_path, scenes(4))
    before = (env.run_folder / "manifest.json").read_bytes()
    env.provider.script.append([gate])  # the first re-ask used the answer `invalid_run` queued
    env.answer_yes = False
    await env.runner.resume(lookup(wf), None, Sink(), env.approve)
    assert (env.run_folder / "manifest.json").read_bytes() == before

    task = asyncio.ensure_future(env.runner.resume(lookup(wf), None, Sink(), env.approve))
    await gate.reached.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (env.run_folder / "manifest.json").read_bytes() == before
    assert not env.runner.saved and not env.agent.busy
    assert await env.agent.undo(Sink()) == "/workflow run reel cats"


# --- the dialog says what else changed --------------------------------------------------------


















class BrokenStore(TimingStore):
    def add(self, key: str, value: float) -> None:
        raise OSError(28, "No space left on device")


# --- timings ------------------------------------------------------------------------------------










def chained_data() -> dict[str, Any]:
    data = reel_data()
    data["steps"].insert(
        1,
        {
            "id": "caption",
            "kind": "model",
            "prompt": "One caption for {story.scenes}",
            "schema": {"type": "object", "properties": {"c": {"type": "string"}}, "required": ["c"]},
        },
    )
    data["steps"].append({"id": "cap", "kind": "tool", "tool": "write_file", "args": {"path": "{folder}/cap.txt", "prompt": "{caption.c}"}})
    return data






async def test_a_huge_hand_edited_error_is_capped_and_redacted_in_the_request_and_the_dialog(tmp_path: Path) -> None:
    token = "ghp_" + "b" * 36
    env, wf = await invalid_run(tmp_path, scenes(4))
    manifest = load(env.run_folder)
    assert manifest is not None
    last = [c for c in manifest["calls"] if c["state"] == "failed"][-1]
    last["error"] = "x" * 100_000 + token
    last["tool"] = token + "t" * 100_000
    last["key"] = "video/" + "k" * 100_000 + token
    save(env.run_folder, manifest)

    await env.runner.resume(lookup(wf), None, Sink(), env.approve)

    request = env.provider.requests[1][0][3].content
    assert len(request) < 2_000 and token not in request
    assert all(len(n) < 1_000 and token not in n for n in env.approved[0].notes)


def break_saves(monkeypatch: pytest.MonkeyPatch) -> None:
    import core.engine.workflows.runner as runner_module

    def broken(folder: Path, manifest: dict[str, Any]) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(runner_module, "save", broken)








def png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"


def upscale_workflow() -> Workflow:
    data = {
        "description": "upscale",
        "steps": [
            {
                "id": "up",
                "kind": "tool",
                "tool": "upscale_image",
                "args": {"image": "src.png", "path": "{folder}/up.png", "scale": 2},
            }
        ],
    }
    return workflow(data)


class UpscaleImage(WriteFileTool):
    name: ClassVar[str] = "upscale_image"
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {"image": {"type": "string"}, "path": {"type": "string"}, "scale": {"type": "integer"}},
        "required": ["image", "path"],
    }










class OddStore(TimingStore):
    def add(self, key: str, value: float) -> None:
        raise OverflowError("int too large")






_ = (Sink, lookup)
