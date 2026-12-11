"""`Tool` defaults: a tool takes no pasted images and gives no workflow estimate unless it says so."""

from __future__ import annotations

from typing import Any, ClassVar

from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult, Work


class _Plain(Tool):
    name: ClassVar[str] = "plain"
    description: ClassVar[str] = "d"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        return ToolResult("x")


def test_a_tool_takes_no_pasted_images_and_has_no_work_by_default(tmp_path) -> None:
    tool = _Plain()
    ctx = ToolContext(tmp_path, 5.0)
    assert tool.takes_pasted is False
    assert tool.for_children is False
    assert tool.work({}, ctx) is None
    assert tool.work({}, ctx, True) is None


def test_work_names_its_amount_and_rate() -> None:
    assert Work(2.0, 3.0) == (2.0, 3.0)


async def _nothing() -> ToolResult:
    return ToolResult("x")


def test_prepared_files_are_the_targets_when_given_else_the_one_target(tmp_path) -> None:
    # Bug caught: a call that changes several files reporting none to the loop, or a one-file call reporting none.
    many = Prepared(None, _nothing, targets=(tmp_path / "a", tmp_path / "b"))
    one = Prepared(None, _nothing, target=tmp_path / "c")
    none = Prepared(None, _nothing)
    assert many.files == (tmp_path / "a", tmp_path / "b")
    assert one.files == (tmp_path / "c",)
    assert none.files == ()
