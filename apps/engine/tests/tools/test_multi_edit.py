"""`multi_edit`: several replacements in one call, checked as a whole before any file is written."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from sdk.tools.base import Prepared, ToolContext, ToolResult
from src.tools import default_tools
from src.tools.fs import EditTool, MultiEditTool

SHAPE = "multi_edit: edits must be a list of 1 to 50 objects with path, old_string and new_string"
ENTRY = "multi_edit: edit {} must be an object whose path, old_string and new_string are text and whose replace_all, if given, is true or false"


def _edit(path: str, old: str, new: str, **extra: Any) -> dict[str, Any]:
    return {"path": path, "old_string": old, "new_string": new, **extra}


def _snapshot(workspace: Path) -> dict[str, bytes]:
    return {p.relative_to(workspace).as_posix(): p.read_bytes() for p in workspace.rglob("*") if p.is_file()}


def _scenario(workspace: Path) -> None:
    (workspace / "app").mkdir()
    (workspace / "tests").mkdir()
    (workspace / "app" / "items.py").write_text("def load_items(\n    return 1\nload_items()\n")
    (workspace / "tests" / "test_items.py").write_text("load_items\nload_items\nload_items\n")


SCENARIO = [
    _edit("app/items.py", "def load_items(", "def read_items("),
    _edit("app/items.py", "load_items(", "read_items(", replace_all=True),
    _edit("tests/test_items.py", "load_items", "read_items", replace_all=True),
]


async def _run(ctx: ToolContext, args: dict[str, Any]) -> Prepared | ToolResult:
    return await MultiEditTool().prepare(args, ctx)


def test_the_default_tool_set_offers_it_as_a_mutating_tool_that_needs_approval() -> None:
    # Bug caught: the tool built but never registered, so the main agent never sees it.
    tools = {tool.name: tool for tool in default_tools()}
    assert "multi_edit" in tools
    assert tools["multi_edit"].mutating and tools["multi_edit"].needs_approval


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


async def test_the_tool_is_mutating_and_needs_approval_and_says_how_entries_apply(ctx: ToolContext) -> None:
    # Bug caught: a description that leaves out the in-order and all-or-nothing rules the model relies on.
    tool = MultiEditTool()
    text = tool.description
    assert tool.mutating and tool.needs_approval
    assert "in order" in text and "changes no file" in text and "replace_all" in text


async def test_two_files_are_changed_as_in_the_scenario_and_listed_once_each(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: a later entry on a file starting from the original text, or the per-file counts being wrong.
    _scenario(workspace)

    prepared = await _run(ctx, {"edits": SCENARIO})
    assert isinstance(prepared, Prepared)
    result = await prepared.execute()

    assert (workspace / "app" / "items.py").read_text() == "def read_items(\n    return 1\nread_items()\n"
    assert (workspace / "tests" / "test_items.py").read_text() == "read_items\nread_items\nread_items\n"
    assert result.output == "app/items.py: 2 replaced\ntests/test_items.py: 3 replaced"
    assert result.summary == "2 files, 5 replaced"


@pytest.mark.parametrize(
    ("path", "edit2_args"),
    [
        ("b.py", _edit("b.py", "zzz", "y")),  # not found
        ("b.py", _edit("b.py", "x", "y")),  # ambiguous: "x x"
        ("../outside.py", _edit("../outside.py", "a", "b")),  # outside the workspace
        (".env", _edit(".env", "x", "y")),  # protected
        ("missing.py", _edit("missing.py", "a", "b")),  # missing
        ("sub", _edit("sub", "a", "b")),  # a directory
        ("bin.dat", _edit("bin.dat", "a", "b")),  # binary
        ("b.py", _edit("b.py", "", "y")),  # empty old_string
        ("b.py", _edit("b.py", "x", "[redacted:env:TOKEN]")),  # redaction placeholder
    ],
    ids=["not-found", "ambiguous", "outside", "protected", "missing", "directory", "binary", "empty-old", "placeholder"],
)
async def test_a_refused_second_entry_names_it_and_changes_no_file(
    ctx: ToolContext, workspace: Path, path: str, edit2_args: dict[str, Any]
) -> None:
    # Bug caught: a batch with one bad entry writing the valid entry's file, or the refusal not using edit's reason.
    (workspace / "a.py").write_text("one\n")
    (workspace / "b.py").write_text("x x\n")
    (workspace / ".env").write_text("TOKEN=1\n")
    (workspace / "sub").mkdir()
    (workspace / "bin.dat").write_bytes(b"\x00\x01abc")
    before = _snapshot(workspace)
    edit = await EditTool().prepare(dict(edit2_args), ctx)
    assert isinstance(edit, ToolResult), "the case must be refused by edit too"

    result = await _run(ctx, {"edits": [_edit("a.py", "one", "1"), edit2_args]})

    assert isinstance(result, ToolResult) and result.is_error
    assert result.output == f"edit 2 ({path}): {edit.output}"
    assert result.summary == f"edit 2: {edit.summary}"
    assert _snapshot(workspace) == before


@pytest.mark.parametrize(
    "second", ["./a.py", "b.py", "link.py"], ids=["same-spelling", "hard-link", "symlink"]
)
async def test_entries_on_one_file_apply_in_order_and_the_file_is_listed_once(
    ctx: ToolContext, workspace: Path, second: str
) -> None:
    # Bug caught: the second entry matching the original text, or one file listed twice, when the file is named
    # by another spelling, a hard link or a symlink.
    (workspace / "a.py").write_text("one two\n")
    if second == "b.py":
        os.link(workspace / "a.py", workspace / "b.py")
    if second == "link.py":
        os.symlink(workspace / "a.py", workspace / "link.py")
    edits = [_edit("a.py", "one", "1"), _edit(second, "1 two", "1 2")]

    prepared = await _run(ctx, {"edits": edits})
    assert isinstance(prepared, Prepared)
    result = await prepared.execute()

    assert result.output == "a.py: 2 replaced"
    assert result.summary == "1 file, 2 replaced"
    assert (workspace / "a.py").read_text() == "1 2\n"
    if second != "./a.py":
        assert (workspace / second).read_text() == "1 2\n"


async def test_a_case_variant_spelling_of_one_file_is_one_file_on_a_case_insensitive_disk(
    ctx: ToolContext, workspace: Path
) -> None:
    # Bug caught: two names of one file on a case-insensitive disk listed twice, or applied from the same old text.
    (workspace / "a.py").write_text("one two\n")
    if not (workspace / "A.py").exists():
        pytest.skip("the file system is case-sensitive: A.py is another file")
    edits = [_edit("a.py", "one", "1"), _edit("A.py", "1 two", "1 2")]

    prepared = await _run(ctx, {"edits": edits})
    assert isinstance(prepared, Prepared)
    result = await prepared.execute()

    assert result.output == "a.py: 2 replaced"
    assert (workspace / "a.py").read_text() == "1 2\n"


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


async def test_a_one_entry_call_is_titled_one_edit_in_one_file(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: the preview title's plural forms wrong for a single entry and a single file.
    (workspace / "a.py").write_text("one\n")

    prepared = await _run(ctx, {"edits": [_edit("a.py", "one", "1")]})

    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert prepared.preview.title == "multi_edit 1 edit in 1 file"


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


async def test_a_failed_write_names_the_files_already_written_and_stops(
    ctx: ToolContext, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a write error on the second file letting the third one be attempted, or the result not saying
    # which files went in.
    for name in ("a.py", "b.py", "c.py"):
        (workspace / name).write_text("old\n")
    original = Path.write_bytes

    def fails_on_b(self: Path, data: bytes) -> int:
        if self.name == "b.py":
            raise OSError(5, "Input/output error")
        return original(self, data)

    monkeypatch.setattr(Path, "write_bytes", fails_on_b)
    edits = [_edit("a.py", "old", "new"), _edit("b.py", "old", "new"), _edit("c.py", "old", "new")]
    prepared = await _run(ctx, {"edits": edits})
    assert isinstance(prepared, Prepared)

    result = await prepared.execute()

    assert result.is_error and result.summary == "write failed"
    assert result.output == "could not write b.py: Input/output error; wrote a.py"
    assert (workspace / "a.py").read_text() == "new\n"
    assert (workspace / "b.py").read_text() == "old\n" and (workspace / "c.py").read_text() == "old\n"


async def test_the_preview_is_one_diff_per_file_under_the_call_title(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: a file's diff showing only its first entry, or the diffs running together without a blank line.
    _scenario(workspace)

    prepared = await _run(ctx, {"edits": SCENARIO})

    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert prepared.preview.kind == "diff" and prepared.preview.title == "multi_edit 3 edits in 2 files"
    body = prepared.preview.body
    first, second = body.index("--- a/app/items.py"), body.index("--- a/tests/test_items.py")
    assert first < second and body[second - 2 : second] == "\n\n"
    assert "+def read_items(" in body[first:second] and "+read_items\n" in body[second:]


async def test_the_label_counts_one_file_for_two_spellings_of_it(ctx: ToolContext, workspace: Path) -> None:
    # Bug caught: the label counting spellings of one file, so it disagrees with the preview title.
    (workspace / "a.py").write_text("one two\n")
    edits = [_edit("a.py", "one", "1"), _edit("./a.py", "two", "2")]

    prepared = await _run(ctx, {"edits": edits})

    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert MultiEditTool().label({"edits": edits}) == prepared.preview.title == "multi_edit 2 edits in 1 file"


async def test_the_label_counts_spellings_and_the_title_counts_files_on_disk(ctx: ToolContext, workspace: Path) -> None:
    # The label is made before the entries are resolved, so it cannot know that a symlink and its target are one file.
    (workspace / "a.py").write_text("one two\n")
    os.symlink(workspace / "a.py", workspace / "link.py")
    edits = [_edit("a.py", "one", "1"), _edit("link.py", "two", "2")]

    prepared = await _run(ctx, {"edits": edits})

    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert MultiEditTool().label({"edits": edits}) == "multi_edit 2 edits in 2 files"
    assert prepared.preview.title == "multi_edit 2 edits in 1 file"


def test_the_label_counts_edits_and_files_with_singular_and_plural() -> None:
    # Bug caught: a label that counts entries as files, or that is wrong for one entry and one file.
    tool = MultiEditTool()
    assert tool.label({"edits": SCENARIO}) == "multi_edit 3 edits in 2 files"
    assert tool.label({"edits": [_edit("a.py", "x", "y")]}) == "multi_edit 1 edit in 1 file"


async def test_each_file_is_opened_the_same_number_of_times_however_many_entries_name_it(
    ctx: ToolContext, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: an open of the file for every entry that names it (work growing with entries, not files). The spy
    # counts the real opens (`io.open`, which `Path.open` and `Path.read_bytes` use, and `os.open`) of that file.
    import io

    target = str(workspace / "a.py")
    opened: list[str] = []
    real_io_open, real_os_open = io.open, os.open

    def spy_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == target:
            opened.append(target)
        return real_io_open(file, *args, **kwargs)

    def spy_os_open(path: Any, *args: Any, **kwargs: Any) -> int:
        if isinstance(path, (str, os.PathLike)) and os.fspath(path) == target:
            opened.append(target)
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy_io_open)
    monkeypatch.setattr(os, "open", spy_os_open)
    counts: dict[int, int] = {}
    for entries in (1, 10):
        (workspace / "a.py").write_text(" ".join(f"l{i}" for i in range(10)) + "\n")
        opened.clear()
        edits = [_edit("a.py", f"l{i}", f"m{i}") for i in range(entries)]
        assert isinstance(await _run(ctx, {"edits": edits}), Prepared)
        counts[entries] = len(opened)
    assert counts[1] == counts[10] and counts[1] > 0
