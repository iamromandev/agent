from __future__ import annotations

from pathlib import Path
from typing import Any

from sdk.tools.base import Tool, ToolContext, Work

from workflows_plugin.plan.estimates import GUESS, OTHER_RATE, WorkOf, estimate_plan, unit
from workflows_plugin.recipes.model import PlannedCall
from workflows_plugin.runs.timings import TimingStore
from workflows_plugin.testing import AssembleVideo, GenerateImage, Speak


def pc(tool: str, args: dict[str, Any] | None = None, key: str = "k") -> PlannedCall:
    return PlannedCall(key, key, None, tool, args or {}, "d")


def reel(scenes: int) -> list[PlannedCall]:
    img = {"width": 576, "height": 1024}
    return [
        *(pc("generate_image", img, f"pic/{i}") for i in range(scenes)),
        *(pc("speak", {}, f"voice/{i}") for i in range(scenes)),
        pc("assemble_video", {"scenes": [{}] * scenes}, "video"),
    ]


def work_of(tmp_path: Path, *tools: Tool) -> WorkOf:
    by_name = {t.name: t for t in tools}
    ctx = ToolContext(tmp_path, 5.0)

    def of(tool: str, args: dict[str, Any], done: bool) -> Work | None:
        found = by_name.get(tool)
        return found.work(args, ctx, done) if found else None

    return of


def test_unit_takes_the_amount_and_rate_from_the_tool_and_keys_by_name() -> None:
    seen: list[tuple[str, dict[str, Any], bool]] = []

    def of(tool: str, args: dict[str, Any], done: bool) -> Work | None:
        seen.append((tool, args, done))
        return Work(2.5, 0.5)

    assert unit("t", {"a": 1}, of, True) == ("t", 2.5, 0.5)
    assert seen == [("t", {"a": 1}, True)]


def test_no_work_a_raising_hook_or_a_bad_number_counts_as_one_call_at_30_s() -> None:
    def boom(tool: str, args: dict[str, Any], done: bool) -> Work | None:
        raise OSError

    bad = [Work(0, 1), Work(1, 0), Work(float("nan"), 1), Work(1, float("inf")), Work(-1, 1)]
    one = ("t", 1.0, OTHER_RATE)
    assert unit("t", {}, lambda *_: None) == one
    assert unit("t", {}, boom) == one
    assert all(unit("t", {}, lambda *_, w=w: w) == one for w in bad)


def test_a_reel_plan_is_a_rough_guess_from_the_tools_rates(tmp_path: Path) -> None:
    of = work_of(tmp_path, GenerateImage(), Speak(), AssembleVideo())
    seconds, source = estimate_plan(reel(3), TimingStore(None), of)
    assert source == GUESS
    assert seconds == round(3 * 576 * 1024 * 9 * 4.24e-5 + 3 * 4.0 + 3 * 6.5)


def test_learned_and_partly_learned_sources(tmp_path: Path) -> None:
    of = work_of(tmp_path, GenerateImage(), Speak(), AssembleVideo())
    timings = TimingStore(tmp_path / "t.json")
    timings.add("speak", 10.0)
    calls = [pc("speak"), pc("generate_image", {"width": 256, "height": 256, "steps": 1})]
    assert estimate_plan(calls, timings, of)[1] == "partly learned (1 of 2 calls)"
    assert estimate_plan(calls[:1], timings, of) == (10, "learned from 1 calls")


def test_a_result_of_the_wrong_shape_or_size_counts_as_one_call_at_30_s() -> None:
    wrong: list[Any] = [("a", 1.0), Work(10**400, 1.0), (1.0,), "xy", Work(1.0, None)]  # ty: ignore[invalid-argument-type]
    assert all(unit("t", {}, lambda *_, w=w: w) == ("t", 1.0, OTHER_RATE) for w in wrong)
