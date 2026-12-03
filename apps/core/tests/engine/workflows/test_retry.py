from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.engine.workflows.model import PlannedCall, Step, Workflow
from core.engine.workflows.retry import merge_calls, redo_targets


def wf(*steps: Step) -> Workflow:
    return Workflow("w", "project", Path("/w/w.json"), "f" * 64, "d", "", "workflows/{name}/{run}", steps)


def chain() -> Workflow:
    return wf(
        Step("a", "model", prompt="about {input}", schema={}),
        Step("b", "model", prompt="more of {a.title}", schema={}),
        Step("pic", "each", tool="t", args={"path": "{folder}/p{index}", "prompt": "{item}"}, over="a.items"),
        Step("vid", "tool", tool="t", args={"path": "{folder}/v", "x": {"$map": "b.items", "to": {"i": "{item}"}}}),
        Step("const", "tool", tool="t", args={"path": "{folder}/c"}),
    )








def test_redo_of_a_includes_b_which_uses_it() -> None:
    assert redo_targets(chain(), {"a"}) == ["a", "b"]












def pc(key: str, digest: str = "d") -> PlannedCall:
    return PlannedCall(key, key.split("/")[0], None, "t", {"path": f"{key}.png"}, digest)


def entry(key: str, digest: str = "d", state: str = "done") -> dict[str, Any]:
    return {"key": key, "tool": "t", "args": {}, "digest": digest, "state": state, "summary": "ok", "output_sha256": "x"}


def merge(
    calls: list[PlannedCall],
    saved: list[dict[str, Any]],
    unchanged: Callable[[PlannedCall, dict[str, Any]], bool] = lambda c, e: True,
    fed: Callable[[PlannedCall, set[Path]], bool] = lambda c, r: False,
):
    return merge_calls(calls, saved, unchanged, fed, lambda c: {Path(c.key)})












