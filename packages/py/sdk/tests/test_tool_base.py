"""`Tool` defaults: tool defaults."""

from __future__ import annotations

from typing import Any, ClassVar

from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult


class _Plain(Tool):
    name: ClassVar[str] = "plain"
    description: ClassVar[str] = "d"
    parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        return ToolResult("x")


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
