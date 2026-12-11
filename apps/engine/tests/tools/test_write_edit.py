from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult
from src.tools.fs import EditTool, WriteTool


async def _prepare(tool: Tool, ctx: ToolContext, **args: Any) -> Prepared | ToolResult:
    return await tool.prepare(dict(args), ctx)


async def _prepared(tool: Tool, ctx: ToolContext, **args: Any) -> Prepared:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, Prepared), result
    return result


async def _refused(tool: Tool, ctx: ToolContext, **args: Any) -> ToolResult:
    result = await _prepare(tool, ctx, **args)
    assert isinstance(result, ToolResult), "a refusal must not produce a Prepared"
    assert result.is_error
    return result


# --- edit (AC13) -----------------------------------------------------------------

PLACEHOLDER_REFUSAL = (
    "new_string would add the text '[redacted:...]': that is a placeholder the agent puts where a tool result "
    "held a secret, not the secret's value. Writing it would replace the real value with the placeholder. Leave "
    "that part out, or take the value from where it is kept (an environment variable, a secrets manager) in the "
    "code. Placeholders that the file already has can stay."
)

# (what the call names, old_string, new_string, the output, the summary): today's `edit` texts, pinned because
# `multi_edit` shares these checks with it.
EDIT_REFUSALS = [
    ("OUTSIDE", "one", "x", "refused: outside workspace", "refused: outside workspace"),
    (".env", "x", "y", "protected path", "refused: protected path"),
    ("sub", "a", "b", "sub is a directory", "directory"),
    ("missing.txt", "a", "b", "No such file: missing.txt", "not found"),
    ("pipe", "a", "b", "pipe is not a regular file", "not a regular file"),
    ("bin.dat", "abc", "y", "bin.dat is binary or not UTF-8", "binary"),
    ("a.txt", "", "x", "old_string must not be empty", "empty old_string"),
    ("a.txt", "one", "[redacted:env:TOKEN]", PLACEHOLDER_REFUSAL, "redaction placeholder"),
    ("a.txt", "one", "[redacted:bearer-token]", PLACEHOLDER_REFUSAL, "redaction placeholder"),
    ("a.txt", "one", "[redacted:url-password]", PLACEHOLDER_REFUSAL, "redaction placeholder"),
    ("a.txt", "one", "[redacted:secret-param]", PLACEHOLDER_REFUSAL, "redaction placeholder"),
    ("a.txt", "one", "\ud800", "new_string is not valid UTF-8 text", "invalid text"),
    ("a.txt", "zzz", "x", "old_string not found in a.txt", "not found"),
    ("dup.txt", "x", "y", "old_string occurs 2 times in dup.txt; add context or set replace_all", "ambiguous"),
]


def _edit_files(workspace: Path, tmp_path: Path) -> None:
    (workspace / "a.txt").write_text("one two\n")
    (workspace / "dup.txt").write_text("x x\n")
    (workspace / "bin.dat").write_bytes(b"\x00\x01abc")
    (workspace / ".env").write_text("TOKEN=1\n")
    (workspace / "sub").mkdir()
    os.mkfifo(workspace / "pipe")
    (tmp_path / "outside.txt").write_text("one\n")


@pytest.mark.parametrize(("path", "old", "new", "output", "summary"), EDIT_REFUSALS, ids=lambda v: str(v)[:24])
async def test_edit_refuses_with_its_text_and_summary(
    workspace: Path, ctx: ToolContext, tmp_path: Path, path: str, old: str, new: str, output: str, summary: str
) -> None:
    # Bug caught: a shared check changed in a way that alters edit's message or summary.
    _edit_files(workspace, tmp_path)
    if path == "OUTSIDE":
        path = str(tmp_path / "outside.txt")

    result = await _refused(EditTool(), ctx, path=path, old_string=old, new_string=new)

    assert result.output == output and result.summary == summary


@pytest.mark.parametrize(
    ("path", "old", "new", "replace_all", "output", "summary"),
    [
        ("a.txt", "one", "1", False, "replaced 1 occurrence(s) in a.txt", "1 replaced"),
        ("dup.txt", "x", "y", True, "replaced 2 occurrence(s) in dup.txt", "2 replaced"),
    ],
    ids=["one", "replace-all"],
)
async def test_edit_replaces_and_reports_the_count(
    workspace: Path,
    ctx: ToolContext,
    tmp_path: Path,
    path: str,
    old: str,
    new: str,
    replace_all: bool,
    output: str,
    summary: str,
) -> None:
    # Bug caught: the replacement count or the text of the result changed by the shared helpers.
    _edit_files(workspace, tmp_path)

    prepared = await _prepared(EditTool(), ctx, path=path, old_string=old, new_string=new, replace_all=replace_all)
    result = await prepared.execute()

    assert result.output == output and result.summary == summary and not result.is_error


# --- write (AC13) ----------------------------------------------------------------


# --- confinement (AC16, R18, NFR3) -----------------------------------------------


@pytest.fixture(params=["write", "edit"])
def mutate(request: pytest.FixtureRequest) -> Any:
    """Build the same kind of call for either tool; both must be confined alike."""

    def build(path: str) -> tuple[Tool, dict[str, Any]]:
        if request.param == "write":
            return WriteTool(), {"path": path, "content": "PWNED\n"}
        return EditTool(), {"path": path, "old_string": "secret", "new_string": "PWNED"}

    return build


# --- metadata --------------------------------------------------------------------


# --- unresolved workspace (S5) ---------------------------------------------------


# --- odd model input (S6, N2) ----------------------------------------------------


async def test_write_refuses_an_existing_fifo_without_hanging(workspace: Path, ctx: ToolContext) -> None:
    os.mkfifo(workspace / "pipe")

    result = await asyncio.wait_for(_refused(WriteTool(), ctx, path="pipe", content="x"), 2)

    assert result.output == "pipe is not a regular file"


# --- protected paths (guardrails AC7) -------------------------------------------------


# --- the redaction placeholder is never written ---------------------------------------------------------------------
