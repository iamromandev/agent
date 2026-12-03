from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from core.engine.permissions.setup import Rules
from core.engine.tools.base import Tool, ToolContext
from core.engine.workflows.model import Step, Workflow
from core.engine.workflows.plan import PlanError, plan_calls
from core.engine.workflows.template import Scope
from core.testing.workflow_fakes import AssembleVideo, GenerateImage, Speak, make_workspace, tools_by_name

FOLDER = "workflows/reel/r1"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return make_workspace(tmp_path)


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(workspace=workspace, bash_timeout=5.0)


def workflow(pic_path: str = "{folder}/s{index}.png", prompt: str = "{item.image_prompt}") -> Workflow:
    steps = (
        Step("story", "model", prompt="x", schema={"type": "object"}),
        Step("pic", "each", tool="generate_image", over="story.scenes", args={"prompt": prompt, "path": pic_path}),
        Step("voice", "each", tool="speak", over="story.scenes", args={"prompt": "{item.narration}", "path": "{folder}/v{index}.wav"}),
        Step(
            "video",
            "tool",
            tool="assemble_video",
            args={"path": "{folder}/reel.mp4", "scenes": {"$map": "story.scenes", "to": {"image": "{folder}/s{index}.png"}}},
        ),
    )
    return Workflow("reel", "project", Path("/w/reel.json"), "0" * 64, "d", "", "workflows/{name}/{run}", steps)


def scope(scenes: int = 5, prompt: str = "a cat") -> Scope:
    story = {"scenes": [{"image_prompt": f"{prompt} {i}", "narration": f"n{i}"} for i in range(scenes)]}
    return Scope({"folder": FOLDER, "run": "r1", "name": "reel", "input": "cats", "story": story})


def tools() -> dict[str, Tool]:
    return tools_by_name(GenerateImage(), Speak(), AssembleVideo())


def plan(workspace: Path, ctx: ToolContext, wf: Workflow | None = None, s: Scope | None = None, rules: Rules | None = None, **kw: Any):
    folder = workspace / FOLDER
    return plan_calls(wf or workflow(**kw), s or scope(), tools(), ctx, rules or Rules.empty(), folder)














def test_the_run_folder_itself_is_not_a_valid_path(workspace: Path, ctx: ToolContext) -> None:
    with pytest.raises(PlanError, match="path leaves the run folder"):
        plan(workspace, ctx, wf=workflow(pic_path="{folder}"))
















# --- input confinement ------------------------------------------------------------------------


def video_wf(scene: dict[str, Any], model_text: str = "x") -> Workflow:
    steps = (
        Step("story", "model", prompt="x", schema={"type": "object"}),
        Step(
            "video",
            "tool",
            tool="assemble_video",
            args={"path": "{folder}/reel.mp4", "scenes": {"$map": "story.scenes", "to": scene}},
        ),
    )
    return Workflow("reel", "project", Path("/w/reel.json"), "0" * 64, "d", "", "workflows/{name}/{run}", steps)


def plan_video(workspace: Path, ctx: ToolContext, scene: dict[str, Any], **kw: Any):
    return plan(workspace, ctx, wf=video_wf(scene), s=scope(1, **kw))






def test_an_input_in_a_list_is_checked(workspace: Path, ctx: ToolContext) -> None:
    with pytest.raises(PlanError, match="input"):
        plan_video(workspace, ctx, {"image": "{folder}/a.png", "references": ["{folder}/a.png", ".agent/x.png"]})










