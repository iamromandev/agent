"""Filesystem tools: read, write and edit."""

from __future__ import annotations

import asyncio
import itertools
import posixpath
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from sdk.guardrails.redact import PLACEHOLDER, adds_placeholder
from sdk.guardrails.setup import guard_of
from sdk.images import ImageError, describe, read_image_fd
from sdk.models import shown_name
from sdk.provider import Image
from sdk.tools.base import Prepared, Preview, Tool, ToolContext, ToolResult
from sdk.tools.paths import InvalidPath, inside_workspace, invalid_path_result, refuse_outside, resolve_path
from sdk.tools.protected import NotRegular, ProtectedFile, as_text, open_checked, refuse_protected
from sdk.tools.text import is_binary, unified_diff

READ_MAX_LINES = 2000


class ReadTool(Tool):
    name: ClassVar[str] = "read"
    description: ClassVar[str] = (
        "Read a text file and return its lines with line numbers, or show an image (PNG, JPEG, GIF, WebP) to a model with vision. "
        "Use offset (1-based first line) and limit (max 2000) for large files."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path, relative to the workspace or absolute."},
            "offset": {"type": "integer", "description": "First line to read, 1-based. Default 1."},
            "limit": {"type": "integer", "description": "Number of lines to read. Default and maximum 2000."},
        },
        "required": ["path"],
    }

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        raw: str = args["path"]
        offset = max(1, args.get("offset", 1))
        limit = max(1, min(args.get("limit", READ_MAX_LINES), READ_MAX_LINES))
        try:
            path = resolve_path(ctx, raw)
        except InvalidPath as exc:
            return invalid_path_result(exc)
        result = await asyncio.to_thread(_read, path, raw, offset, limit, ctx)
        if not isinstance(result, Image):
            return result
        if ctx.has_vision is None or not await ctx.has_vision():  # asked only now: a text read never waits on it
            message = f"{raw} is an image and the model '{shown_name(ctx.model)}' has no vision"
            return ToolResult(message, is_error=True, summary="no vision")
        described = describe(result)
        return ToolResult(f"image {raw} ({described})", summary=described, images=(result,))


def _read(path: Path, raw: str, offset: int, limit: int, ctx: ToolContext) -> ToolResult | Image:
    if path.is_dir():
        return ToolResult(f"{raw} is a directory", is_error=True, summary="directory")
    if not path.exists():
        return ToolResult(f"No such file: {raw}", is_error=True, summary="not found")
    if not path.is_file():  # a FIFO or device would block the read forever
        return ToolResult(f"{raw} is not a regular file", is_error=True, summary="not a regular file")
    try:
        # One open, and the open file is what gets checked: the path check in the loop is not enough on its own.
        raw_handle = open_checked(path, ctx)
        try:
            try:
                image = read_image_fd(raw_handle.fileno(), raw)
            except ImageError as exc:
                raw_handle.close()
                return ToolResult(f"{raw}: {exc.reason}", is_error=True, summary="image too large")
            if image is not None:
                raw_handle.close()
                return image
            handle, binary = as_text(raw_handle)  # the same open file: no second open to race
        except BaseException:
            raw_handle.close()
            raise
        with handle:
            if binary:
                return ToolResult(f"{raw} is binary or not UTF-8", is_error=True, summary="binary")
            window = itertools.islice(handle, offset - 1, offset - 1 + limit)
            lines = [f"{n:>6}\t{line.rstrip('\r\n')}" for n, line in enumerate(window, start=offset)]
            if not lines and offset > 1:
                handle.seek(0)
                total = sum(1 for _ in handle)
                message = f"offset {offset} is past the end of the file ({total} lines)"
                return ToolResult(message, summary="0 lines")
    except ProtectedFile:
        return refuse_protected()
    except NotRegular:
        return ToolResult(f"{raw} is not a regular file", is_error=True, summary="not a regular file")
    except UnicodeDecodeError:  # invalid UTF-8 past the first 8 KB
        return ToolResult(f"{raw} is binary or not UTF-8", is_error=True, summary="binary")
    except OSError as exc:
        return ToolResult(f"Cannot read {raw}: {exc.strerror or exc}", is_error=True, summary="unreadable")
    return ToolResult("\n".join(lines), summary=f"{len(lines)} lines")


# Confinement caveat (TOCTOU): write and edit resolve the path once, in `prepare`, and
# `execute` writes to that resolved path after the user approves. A symlink swapped in
# between prepare and execute is not defended against. That is acceptable for a
# single-user local tool whose model cannot race the user; bash can do anything anyway.


class WriteTool(Tool):
    name: ClassVar[str] = "write"
    description: ClassVar[str] = (
        "Create a file or replace its whole content. Creates missing folders. "
        "Only paths inside the workspace are allowed. Prefer edit for changes to existing files."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path inside the workspace."},
            "content": {"type": "string", "description": "The full new content of the file."},
        },
        "required": ["path", "content"],
    }
    mutating: ClassVar[bool] = True
    needs_approval: ClassVar[bool] = True

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        raw: str = args["path"]
        content: str = args["content"]
        try:
            path = resolve_path(ctx, raw)
        except InvalidPath as exc:
            return invalid_path_result(exc)
        if not inside_workspace(path, ctx):
            return refuse_outside()
        if guard_of(ctx).paths.is_protected(path):
            return refuse_protected()
        if path.is_dir():
            return ToolResult(f"{raw} is a directory", is_error=True, summary="directory")
        if path.exists() and not path.is_file():
            return _not_regular(raw)
        try:
            data = content.encode("utf-8")  # before any mkdir: a lone surrogate must leave no trace
        except UnicodeEncodeError:
            return ToolResult("content is not valid UTF-8 text", is_error=True, summary="invalid text")
        title = f"write {raw}"
        old = await asyncio.to_thread(_read_lenient, path) if path.exists() else None
        if adds_placeholder(old or "", content):
            return _refuse_placeholder("content")
        if old is not None:
            preview = Preview("diff", title, unified_diff(old, content, raw))
        else:
            preview = Preview("content", title, content)

        async def execute() -> ToolResult:
            def write() -> None:
                if ctx.journal is not None:
                    ctx.journal.before(path)
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                finally:
                    if ctx.journal is not None:
                        ctx.journal.after(path)

            try:
                await asyncio.to_thread(write)
            except OSError as exc:
                return ToolResult(f"Cannot write {raw}: {exc.strerror or exc}", is_error=True, summary="write failed")
            lines = len(content.splitlines())
            return ToolResult(f"wrote {lines} lines to {raw}", summary=f"{lines} lines")

        return Prepared(preview, execute, target=path)


def _refuse_placeholder(argument: str) -> ToolResult:
    return ToolResult(
        f"{argument} would add the text '{PLACEHOLDER}...]': that is a placeholder the agent puts where a tool result "
        "held a secret, not the secret's value. Writing it would replace the real value with the placeholder. Leave "
        "that part out, or take the value from where it is kept (an environment variable, a secrets manager) in the "
        "code. Placeholders that the file already has can stay.",
        is_error=True,
        summary="redaction placeholder",
    )


def _not_regular(raw: str) -> ToolResult:
    return ToolResult(f"{raw} is not a regular file", is_error=True, summary="not a regular file")


def _read_lenient(path: Path) -> str:
    """Existing content for a diff preview; undecodable bytes are replaced, not fatal."""
    return path.read_bytes().decode("utf-8", errors="replace")


class EditTool(Tool):
    name: ClassVar[str] = "edit"
    description: ClassVar[str] = (
        "Replace old_string with new_string in an existing file. old_string must match exactly "
        "once (include surrounding lines for context) unless replace_all is true. "
        "Read the file first. Only paths inside the workspace are allowed."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path inside the workspace."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence. Default false."},
        },
        "required": ["path", "old_string", "new_string"],
    }
    mutating: ClassVar[bool] = True
    needs_approval: ClassVar[bool] = True

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        raw: str = args["path"]
        old_string: str = args["old_string"]
        new_string: str = args["new_string"]
        replace_all: bool = args.get("replace_all", False)
        try:
            path = resolve_path(ctx, raw)
        except InvalidPath as exc:
            return invalid_path_result(exc)
        if (refusal := _check_target(path, raw, ctx)) is not None:
            return refusal
        if (refusal := _text_refusal(old_string, new_string)) is not None:
            return refusal
        try:
            original = await asyncio.to_thread(_read_strict, path)
        except UnicodeDecodeError:
            return ToolResult(f"{raw} is binary or not UTF-8", is_error=True, summary="binary")
        except OSError as exc:
            return ToolResult(f"Cannot read {raw}: {exc.strerror or exc}", is_error=True, summary="unreadable")

        replaced_or = _replacement(original, old_string, new_string, replace_all, raw)
        if isinstance(replaced_or, ToolResult):
            return replaced_or
        updated, replaced = replaced_or
        preview = Preview("diff", f"edit {raw}", unified_diff(original, updated, raw))

        async def execute() -> ToolResult:
            def apply() -> bool:
                if _read_strict(path) != original:
                    return False
                if ctx.journal is not None:
                    ctx.journal.before(path)
                try:
                    path.write_bytes(updated.encode("utf-8"))
                finally:
                    if ctx.journal is not None:
                        ctx.journal.after(path)
                return True

            try:
                applied = await asyncio.to_thread(apply)
            except (OSError, UnicodeDecodeError) as exc:
                return ToolResult(f"Cannot edit {raw}: {exc}", is_error=True, summary="edit failed")
            if not applied:
                return ToolResult(
                    f"{raw} changed since the edit was prepared", is_error=True, summary="file changed"
                )
            return ToolResult(f"replaced {replaced} occurrence(s) in {raw}", summary=f"{replaced} replaced")

        return Prepared(preview, execute, target=path)


@dataclass
class _File:
    """One file of a `multi_edit` call: its first entry's path string, the text it had when checked, and the text
    its entries have made of it so far."""

    raw: str
    path: Path
    original: str
    text: str
    replaced: int = 0


_SHAPE_MESSAGE = "multi_edit: edits must be a list of 1 to 50 objects with path, old_string and new_string"
_ENTRY_MESSAGE = (
    "multi_edit: edit {} must be an object whose path, old_string and new_string are text and whose replace_all, "
    "if given, is true or false"
)


def _invalid(message: str) -> ToolResult:
    return ToolResult(message, is_error=True, summary="invalid arguments")


def _entry_ok(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    if not all(isinstance(entry.get(key), str) for key in ("path", "old_string", "new_string")):
        return False
    return "replace_all" not in entry or isinstance(entry["replace_all"], bool)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _refused(index: int, raw: str, refusal: ToolResult) -> ToolResult:
    """The refusal of entry `index` (1-based): the reason `edit` gives for that entry, with the entry's number."""
    return ToolResult(
        f"edit {index} ({raw}): {refusal.output}", is_error=True, summary=f"edit {index}: {refusal.summary}"
    )


class MultiEditTool(Tool):
    """Several replacements, in one or several files, in one call. Every entry is checked, in order, before any file is
    written: one invalid entry changes no file. Entries on one file apply one after another to that file's text."""

    name: ClassVar[str] = "multi_edit"
    MAX_EDITS: ClassVar[int] = 50
    description: ClassVar[str] = (
        "Replace text in one or more files in one call. Use it for several replacements instead of several edit calls. "
        "Entries apply in order, and a later entry on a file sees the changes of the earlier ones. One invalid entry "
        "changes no file: every entry is checked before anything is written. Each old_string must match exactly once "
        "unless replace_all is true. Read the files first. Only paths inside the workspace are allowed."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "edits": {
                "type": "array",
                "description": "The replacements, in order: 1 to 50 objects with path, old_string, new_string and replace_all.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path inside the workspace."},
                        "old_string": {"type": "string", "description": "Exact text to replace."},
                        "new_string": {"type": "string", "description": "Replacement text."},
                        "replace_all": {"type": "boolean", "description": "Replace every occurrence. Default false."},
                    },
                    "required": ["path", "old_string", "new_string"],
                },
            }
        },
        "required": ["edits"],
    }
    mutating: ClassVar[bool] = True
    needs_approval: ClassVar[bool] = True

    def label(self, args: dict[str, Any]) -> str:
        edits = args.get("edits")
        if not isinstance(edits, list):
            return self.name
        # `./a.py` and `sub/../a.py` name the file `a.py`: spellings are normalised before they are counted
        paths = {
            posixpath.normpath(entry["path"])
            for entry in edits
            if isinstance(entry, dict) and isinstance(entry.get("path"), str)
        }
        return f"multi_edit {_count(len(edits), 'edit')} in {_count(len(paths), 'file')}"

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        edits = args.get("edits")
        if not isinstance(edits, list) or not edits:  # check_args checks only the top level: the list is checked here
            return _invalid(_SHAPE_MESSAGE)
        if len(edits) > self.MAX_EDITS:
            return _invalid(f"multi_edit: at most {self.MAX_EDITS} edits per call (got {len(edits)})")
        for index, entry in enumerate(edits, start=1):
            if not _entry_ok(entry):
                return _invalid(_ENTRY_MESSAGE.format(index))

        files: list[_File] = []
        by_identity: dict[tuple[int, int], _File] = {}
        for index, entry in enumerate(edits, start=1):
            raw: str = entry["path"]
            try:
                path = resolve_path(ctx, raw)
            except InvalidPath as exc:
                return _refused(index, raw, invalid_path_result(exc))
            if (refusal := _check_target(path, raw, ctx)) is not None:
                return _refused(index, raw, refusal)
            if (refusal := _text_refusal(entry["old_string"], entry["new_string"])) is not None:
                return _refused(index, raw, refusal)
            try:
                st = await asyncio.to_thread(path.stat)  # the same file under another name has the same identity
                identity = (st.st_dev, st.st_ino)
                file = by_identity.get(identity)
                if file is None:
                    original = await asyncio.to_thread(_read_strict, path)
                    file = _File(raw, path, original, original)
                    by_identity[identity] = file
                    files.append(file)
            except UnicodeDecodeError:
                return _refused(index, raw, ToolResult(f"{raw} is binary or not UTF-8", is_error=True, summary="binary"))
            except OSError as exc:
                message = f"Cannot read {raw}: {exc.strerror or exc}"
                return _refused(index, raw, ToolResult(message, is_error=True, summary="unreadable"))
            replaced_or = _replacement(
                file.text, entry["old_string"], entry["new_string"], entry.get("replace_all", False), raw
            )
            if isinstance(replaced_or, ToolResult):
                return _refused(index, raw, replaced_or)
            updated, count = replaced_or
            # A placeholder this entry adds to the file is refused as one edit would refuse it. The text before the
            # entry is compared with the text after it, so entries that build one together are caught, and so are
            # entries that remove one that was there and build another in its place.
            if adds_placeholder(file.text, updated):
                return _refused(index, raw, _refuse_placeholder("new_string"))
            file.text = updated
            file.replaced += count

        return self._prepared(len(edits), files, ctx)

    def _prepared(self, edit_count: int, files: list[_File], ctx: ToolContext) -> Prepared:
        title = f"multi_edit {_count(edit_count, 'edit')} in {_count(len(files), 'file')}"
        body = "\n".join(unified_diff(f.original, f.text, f.raw) for f in files if f.text != f.original)
        preview = Preview("diff", title, body)
        total = sum(f.replaced for f in files)
        summary = f"{_count(len(files), 'file')}, {total} replaced"
        lines = "\n".join(f"{f.raw}: {f.replaced} replaced" for f in files)

        async def execute() -> ToolResult:
            def apply() -> ToolResult:
                for file in files:  # re-read every file: a file changed since it was checked is not written at all
                    try:
                        current: str | None = _read_strict(file.path)
                    except (OSError, UnicodeDecodeError):
                        current = None
                    if current != file.original:
                        return ToolResult(
                            f"{file.raw} changed since the edit was prepared", is_error=True, summary="file changed"
                        )
                written: list[str] = []
                for file in files:
                    if ctx.journal is not None:
                        ctx.journal.before(file.path)
                    try:
                        file.path.write_bytes(file.text.encode("utf-8"))
                    except OSError as exc:
                        done = f"; wrote {', '.join(written)}" if written else ""
                        message = f"could not write {file.raw}: {exc.strerror or exc}{done}"
                        return ToolResult(message, is_error=True, summary="write failed")
                    finally:
                        if ctx.journal is not None:
                            ctx.journal.after(file.path)
                    written.append(file.raw)
                return ToolResult(lines, summary=summary)

            return await asyncio.to_thread(apply)

        return Prepared(preview, execute, targets=tuple(f.path for f in files))


def _read_strict(path: Path) -> str:
    """Decode without newline translation, so CRLF files are written back unchanged."""
    if is_binary(path):
        raise UnicodeDecodeError("utf-8", b"", 0, 1, "binary file")
    return path.read_bytes().decode("utf-8")


def _check_target(path: Path, raw: str, ctx: ToolContext) -> ToolResult | None:
    """`edit`'s path and file checks: outside the workspace, protected, a directory, missing, not a regular file.
    The refusal `edit` gives, or None."""
    if not inside_workspace(path, ctx):
        return refuse_outside()
    if guard_of(ctx).paths.is_protected(path):
        return refuse_protected()
    if path.is_dir():
        return ToolResult(f"{raw} is a directory", is_error=True, summary="directory")
    if not path.exists():
        return ToolResult(f"No such file: {raw}", is_error=True, summary="not found")
    if not path.is_file():
        return _not_regular(raw)
    return None


def _text_refusal(old_string: str, new_string: str) -> ToolResult | None:
    """`edit`'s checks on the two strings that need no file: `new_string` is valid UTF-8 and adds no redaction
    placeholder, and `old_string` is not empty. Run before the file is read, as `edit` always has. The refusal, or None."""
    try:
        new_string.encode("utf-8")
    except UnicodeEncodeError:
        return ToolResult("new_string is not valid UTF-8 text", is_error=True, summary="invalid text")
    if adds_placeholder(old_string, new_string):
        return _refuse_placeholder("new_string")
    if not old_string:
        return ToolResult("old_string must not be empty", is_error=True, summary="empty old_string")
    return None


def _replacement(original: str, old_string: str, new_string: str, replace_all: bool, raw: str) -> tuple[str, int] | ToolResult:
    """`edit`'s match and replacement: `(updated text, occurrences replaced)`, or the refusal `edit` gives when
    `old_string` is not found or occurs more than once without `replace_all`."""
    count = original.count(old_string)
    if count == 0:
        return ToolResult(f"old_string not found in {raw}", is_error=True, summary="not found")
    if count > 1 and not replace_all:
        return ToolResult(
            f"old_string occurs {count} times in {raw}; add context or set replace_all",
            is_error=True,
            summary="ambiguous",
        )
    replaced = count if replace_all else 1
    return original.replace(old_string, new_string, -1 if replace_all else 1), replaced
