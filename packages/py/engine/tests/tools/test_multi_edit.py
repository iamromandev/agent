"""`multi_edit`: several replacements in one call, checked as a whole before any file is written."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sdk.tools.base import Prepared, ToolContext, ToolResult

from engine.tools.fs import MultiEditTool

SHAPE = "multi_edit: edits must be a list of 1 to 50 objects with path, old_string and new_string"
ENTRY = "multi_edit: edit {} must be an object whose path, old_string and new_string are text and whose replace_all, if given, is true or false"


def _edit(path: str, old: str, new: str, **extra: Any) -> dict[str, Any]:
    return {"path": path, "old_string": old, "new_string": new, **extra}


def _snapshot(workspace: Path) -> dict[str, bytes]:
    return {p.relative_to(workspace).as_posix(): p.read_bytes() for p in workspace.rglob("*") if p.is_file()}


async def _run(ctx: ToolContext, args: dict[str, Any]) -> Prepared | ToolResult:
    return await MultiEditTool().prepare(args, ctx)


async def test_invalid_arguments_are_refused_and_name_the_first_bad_entry(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: a malformed list reaching the replacement, or the error naming the wrong entry.
    (workspace / "a.py").write_text("one\n")
    before = _snapshot(workspace)
    cases: list[tuple[dict[str, Any], str]] = [
        ({}, SHAPE),
        ({"edits": []}, SHAPE),
        ({"edits": "one"}, SHAPE),
        ({"edits": [1]}, ENTRY.format(1)),
        ({"edits": [_edit("a.py", "one", "1"), {"path": "a.py", "old_string": "one"}]}, ENTRY.format(2)),
        ({"edits": [_edit("a.py", "one", "1", replace_all="yes")]}, ENTRY.format(1)),
        ({"edits": [_edit("a.py", "one", "1")] * 51}, "multi_edit: at most 50 edits per call (got 51)"),
    ]
    for args, message in cases:
        result = await _run(ctx, args)
        assert isinstance(result, ToolResult), args
        assert result.is_error and result.summary == "invalid arguments"
        assert result.output == message
    assert _snapshot(workspace) == before


async def test_entries_that_together_build_a_redaction_placeholder_are_refused_and_nothing_is_written(
    ctx: ToolContext, workspace: Path
) -> None:
    # Bug caught: two entries that are each fine alone building a placeholder that one edit would refuse.
    (workspace / "a.py").write_text("pX\n")
    before = _snapshot(workspace)
    edits = [_edit("a.py", "p", "[redacted:op"), _edit("a.py", "X", "enai]")]

    result = await _run(ctx, {"edits": edits})

    assert isinstance(result, ToolResult) and result.is_error
    assert result.summary == "edit 2: redaction placeholder"
    assert result.output.startswith("edit 2 (a.py): new_string would add the text '[redacted:")
    assert _snapshot(workspace) == before


async def test_entries_that_remove_a_placeholder_and_build_another_are_refused_and_nothing_is_written(
    ctx: ToolContext, workspace: Path
) -> None:
    # Bug caught: the check comparing how many placeholders the file had and has, so an entry that removed one that
    # was already there let two later entries build a new one over real text.
    (workspace / "a.py").write_text("[redacted:openai]\npX\n")
    before = _snapshot(workspace)
    edits = [_edit("a.py", "[redacted:openai]\n", ""), _edit("a.py", "p", "[redacted:op"), _edit("a.py", "X", "enai]")]

    result = await _run(ctx, {"edits": edits})

    assert isinstance(result, ToolResult) and result.is_error
    assert result.summary == "edit 3: redaction placeholder"
    assert _snapshot(workspace) == before


async def test_a_file_changed_after_the_check_is_refused_and_no_file_is_written(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: the writes going ahead over a file another process changed after it was checked.
    (workspace / "a.py").write_text("one\n")
    (workspace / "b.py").write_text("two\n")
    prepared = await _run(ctx, {"edits": [_edit("a.py", "one", "1"), _edit("b.py", "two", "2")]})
    assert isinstance(prepared, Prepared)
    (workspace / "a.py").write_text("other\n")

    result = await prepared.execute()

    assert result.is_error and result.summary == "file changed"
    assert result.output == "a.py changed since the edit was prepared"
    assert (workspace / "a.py").read_text() == "other\n" and (workspace / "b.py").read_text() == "two\n"
