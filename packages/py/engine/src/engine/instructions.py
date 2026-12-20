"""Instructions: the global AGENTS.md, files named in settings, and every AGENTS.md (else CLAUDE.md) from the git root
down to the workspace, fitted to a budget."""

from __future__ import annotations

import codecs
import math
import os
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sdk.guardrails.paths import ProtectedPaths
from sdk.text import escape

from engine.compaction import CHARS_PER_TOKEN
from engine.instruction_settings import KEY, Entry, FetchedText, InstructionSources
from engine.permissions.config import global_settings_path

AGENTS_MD = "AGENTS.md"
CLAUDE_MD = "CLAUDE.md"
MAX_GLOB_SCAN = 1000  # path candidates examined for one glob entry at most
GLOB_LIMIT = 20  # files read from one glob entry at most
AGENTS_MD_LIMIT = 32 * 1024  # bytes read from one file at most
MIN_KEPT = 200  # a cut file keeps at least this many characters, else it is omitted
PRECEDENCE = "Instruction files are listed from the outermost folder to this one; where they conflict, the later one wins."

State = Literal["whole", "cut", "omitted"]


def _tokens(chars: int) -> int:
    return math.ceil(chars / CHARS_PER_TOKEN)


@dataclass(frozen=True)
class InstructionFile:
    label: str  # path relative to the git root, POSIX separators
    tokens: int  # estimated tokens of this file's text in the prompt (0 when omitted)
    original: int  # estimated tokens of the whole file
    state: State
    capped: bool = False  # cut by the 32 KB read cap alone (it fits the budget), not by the budget


@dataclass(frozen=True)
class Instructions:
    text: str  # the instructions part of the system prompt; "" when there is none
    files: tuple[InstructionFile, ...]  # outermost first; only files that exist with content
    budget: int | None  # tokens; None = no budget (only the 32 KB cap)
    refused: tuple[str, ...] = ()  # "<label> (<reason>)" of files that were not read: a symlink or a protected path
    warnings: tuple[str, ...] = ()  # bad `instructions` entries and globs that matched too many files

    @property
    def tokens(self) -> int:
        return _tokens(len(self.text))

    @property
    def key(self) -> tuple[tuple[str, str], ...]:
        """What a notice reports: the files and their states, not their sizes."""
        return (
            *((f.label, f.state) for f in self.files),
            *((entry, "refused") for entry in self.refused),
            *((warning, "warning") for warning in self.warnings),
        )

    def notice(self) -> tuple[Literal["info", "warn"], str] | None:
        refused = ", ".join(escape(entry) for entry in self.refused)
        warned = "".join(f"; {escape(warning)}" for warning in self.warnings)
        if not self.files:
            if refused:
                return "warn", f"Instructions refused: {refused}{warned}"
            return ("warn", f"Instructions: {warned[2:]}") if warned else None
        entries = []
        for f in self.files:
            label = escape(f.label)
            if f.state == "omitted":
                entries.append(f"{label} (omitted, ~{f.original})")
            elif f.capped:
                entries.append(f"{label} (~{f.tokens}, first 32 KB of ~{f.original})")
            elif f.state == "cut":
                entries.append(f"{label} (~{f.tokens}, cut from ~{f.original})")
            else:
                entries.append(f"{label} (~{f.tokens})")
        tail = f"~{self.tokens} tokens" if self.budget is None else f"~{self.tokens} of ~{self.budget} tokens"
        level = "warn" if refused or warned or any(f.state != "whole" for f in self.files) else "info"
        return level, f"Instructions: {', '.join(entries)} · {tail}" + (f"; refused: {refused}" if refused else "") + warned


def _chain(workspace: Path) -> tuple[Path | None, list[Path]]:
    """The git root (None without one) and the folders from there down to the workspace (just it without a root)."""
    folders = [workspace, *workspace.parents]
    root: Path | None = None
    for folder in folders:
        try:
            os.lstat(folder / ".git")
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:  # a folder that cannot be examined: stop, never guess a root further up
            break
        root = folder
        break
    if root is None:
        return None, [workspace]
    return root, folders[: folders.index(root) + 1][::-1]


def levels(workspace: Path) -> list[tuple[str, Path]]:
    """`(label, path to AGENTS.md)` from the git root down to the workspace; just the workspace without a root."""
    root, chain = _chain(workspace)
    if root is None:
        return [(AGENTS_MD, workspace / AGENTS_MD)]
    return [((folder / AGENTS_MD).relative_to(root).as_posix(), folder / AGENTS_MD) for folder in chain]


def config_dir(env: Mapping[str, str] = os.environ) -> Path:
    """The folder of the global settings file, which also holds the global AGENTS.md."""
    return global_settings_path(env).parent


def _repo_chain(workspace: Path) -> list[tuple[str, Path]]:
    """Like `levels`, but a folder without an AGENTS.md (not even a symlink) gives its CLAUDE.md, when there is one."""
    root, chain = _chain(workspace)
    found: list[tuple[str, Path]] = []
    for folder in chain:
        path = folder / AGENTS_MD
        if not os.path.lexists(path) and os.path.lexists(folder / CLAUDE_MD):
            path = folder / CLAUDE_MD
        found.append((path.relative_to(root or workspace).as_posix(), path))
    return found


def fingerprint(path: Path) -> tuple[int, int] | None:
    """`(size, mtime_ns)` of a regular file; None when it is missing or not regular. Never raises."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_size, info.st_mtime_ns) if stat.S_ISREG(info.st_mode) else None


def read_head(path: Path, limit: int, *, nofollow: bool = False) -> tuple[bytes, int] | None:
    """Up to `limit` bytes of a regular file and its size; None for anything else (FIFO, device, directory, and
    with `nofollow` a symlink)."""
    try:
        # O_NONBLOCK so opening a FIFO returns at once; the fstat then rejects it (no TOCTOU).
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | (getattr(os, "O_NOFOLLOW", 0) if nofollow else 0)
        fd = os.open(path, flags)
    except (OSError, ValueError):  # missing, unreadable, or a NUL byte in the path
        return None
    try:
        file = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            return None
        return file.read(limit), info.st_size


@dataclass(frozen=True)
class _Read:
    label: str
    text: str  # decoded, without any truncation note
    capped: bool  # longer than the read cap
    original: int  # estimated tokens of the whole file


def _refusal(path: Path, paths: ProtectedPaths) -> str | None:
    """Why `path` must not be read into the prompt: a symlink (it can point at anything) or a protected file. Never raises."""
    try:
        if stat.S_ISLNK(os.lstat(path).st_mode):
            return "symlink"
        return "protected path" if paths.is_protected(path.resolve()) else None
    except (OSError, RuntimeError, ValueError):  # missing, or not examinable: reading it fails the same way
        return None


def _read(label: str, path: Path, paths: ProtectedPaths) -> _Read | str | None:
    """The file's text; the reason it was refused (a `str`); None when it is missing, empty or not a regular file."""
    if (reason := _refusal(path, paths)) is not None:
        return f"{label} ({reason})"
    try:
        head = read_head(path, AGENTS_MD_LIMIT + 1, nofollow=True)
    except OSError:
        return None
    if head is None:
        return None
    raw, size = head
    capped = len(raw) > AGENTS_MD_LIMIT
    if capped:
        raw = raw[:AGENTS_MD_LIMIT]
    # Not final when cut: a character split by the limit is dropped, while invalid bytes before
    # it become U+FFFD instead of vanishing.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    text = decoder.decode(raw, final=not capped)
    if not text.strip():
        return None
    # In characters throughout: a capped file is scaled by the characters-per-byte of what was read.
    chars = len(text) if not capped else round(size * len(text) / len(raw))
    return _Read(label, text, capped, _tokens(chars))


def _from_url(got: FetchedText) -> _Read | None:
    """A fetched URL's text as a read file; None when it is empty."""
    return _Read(got.label, got.text, got.capped, _tokens(len(got.text))) if got.text.strip() else None


def _heading(label: str) -> str:
    return f"## {escape(label)}\n"


def _omitted_line(label: str) -> str:
    return f"[{escape(label)} omitted: no room in the instruction budget]"


# Who gets room first when the budget is short (R9); output order is the order of the list the sources are in.
WORKSPACE, PROJECT_ENTRY, PARENT, GLOBAL_ENTRY, GLOBAL_FILE = range(5)


@dataclass(frozen=True)
class _Source:
    label: str
    path: Path
    role: int
    fetched: FetchedText | None = None  # a URL's kept text: nothing is read from `path`


def _key(path: Path) -> str:
    """What makes two sources the same file; a symlink counts as itself, since it is refused and never read."""
    try:
        return str(path.absolute() if stat.S_ISLNK(os.lstat(path).st_mode) else path.resolve())
    except (OSError, RuntimeError, ValueError):
        return str(path)


def _global_label(path: Path) -> str:
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except (ValueError, RuntimeError):
        return str(path)


def _under_symlink(folder: Path, path: Path) -> bool:
    """Is a folder between `folder` (excluded) and `path` (excluded) a symlink?"""
    for parent in path.parents:
        if parent == folder or folder not in parent.parents:
            return False
        try:
            if stat.S_ISLNK(os.lstat(parent).st_mode):
                return True
        except (OSError, ValueError):
            return False
    return False


def _matches(base: Path, pattern: str, warnings: list[str]) -> list[Path]:
    """Regular files and symlinks to one that match, sorted; a bad pattern matches nothing."""
    found: list[Path] = []
    examined = 0
    try:
        for match in base.glob(pattern):
            examined += 1
            if examined > MAX_GLOB_SCAN:
                warnings.append(
                    f'{KEY}: "{escape(pattern)}" matched more than {MAX_GLOB_SCAN} paths; only the first are considered'
                )
                break
            if not {"node_modules", ".git"}.intersection(match.relative_to(base).parts) and os.path.isfile(match):
                found.append(match)
    except (OSError, ValueError, NotImplementedError, RuntimeError):  # a bad pattern, or a folder that cannot be read
        pass
    return sorted(found)


def _entry_items(
    entry: Entry, workspace: Path, root: Path | None, config: Path, warnings: list[str], sources: InstructionSources | None
) -> list[_Source | str]:
    """The sources one entry names, in order; a `str` is a refusal (`<label> (<reason>)`). A URL is its kept text, or
    nothing when it was not fetched (yet), failed, or waits for the project's trust."""
    if entry.kind == "url":
        got = sources.fetched(entry.value) if sources is not None else None
        if got is None:
            return []
        return [_Source(got.label, Path(entry.value), GLOBAL_ENTRY if entry.origin == "global" else PROJECT_ENTRY, got)]
    if entry.origin == "global":
        try:
            path = Path(entry.value).expanduser() if entry.value.startswith("~") else Path(entry.value)
        except (RuntimeError, ValueError):  # no home folder to expand `~` to
            return [f"{escape(entry.value)} (not a usable path)"]
        base, role = config, GLOBAL_ENTRY
        if entry.kind == "file":
            target = path if path.is_absolute() else config / path
            return [_Source(_global_label(target), target, role)]
        if path.is_absolute():
            base, pattern = Path(path.anchor), str(path.relative_to(path.anchor))
        else:
            pattern = str(path)
        return _glob_items(entry.value, _matches(base, pattern, warnings), warnings, lambda m: _global_label(m), role)
    pattern_path = Path(entry.value)
    if pattern_path.is_absolute() or (entry.kind == "glob" and ".." in pattern_path.parts):
        return [f"{entry.value} (outside the workspace)"]
    target = Path(os.path.normpath(workspace / entry.value))
    if target != workspace and workspace not in target.parents:
        return [f"{entry.value} (outside the workspace)"]

    def label(path: Path) -> str:
        return path.relative_to(root or workspace).as_posix()

    if entry.kind == "file":
        if _under_symlink(workspace, target):
            return [f"{label(target)} (symlink)"]
        return [_Source(label(target), target, PROJECT_ENTRY)]
    items: list[_Source | str] = []
    for item in _glob_items(entry.value, _matches(workspace, entry.value, warnings), warnings, label, PROJECT_ENTRY):
        # A match reached through a symlinked folder is refused; `_read` refuses a symlink as the file itself.
        symlinked = isinstance(item, _Source) and _under_symlink(workspace, item.path)
        items.append(f"{item.label} (symlink)" if isinstance(item, _Source) and symlinked else item)
    return items


def _glob_items(pattern: str, matches: list[Path], warnings: list[str], label: Callable[[Path], str], role: int) -> list[_Source | str]:
    if len(matches) > GLOB_LIMIT:
        warnings.append(f'{KEY}: "{escape(pattern)}" matched {len(matches)} files; the first {GLOB_LIMIT} are read')
    return [_Source(label(m), m, role) for m in matches[:GLOB_LIMIT]]


def _items(workspace: Path, sources: InstructionSources | None, warnings: list[str]) -> list[_Source | str]:
    """Everything to read, outermost first (R8): the global AGENTS.md, global entries, the repo chain, project entries."""
    config = config_dir()
    root, _ = _chain(workspace)
    global_file = config / AGENTS_MD
    entries: list[Entry] = []
    if sources is not None:
        entries, bad = sources.entries()
        warnings.extend(bad)
    items: list[_Source | str] = [_Source(_global_label(global_file), global_file, GLOBAL_FILE)]
    for entry in entries:
        if entry.origin == "global":
            items += _entry_items(entry, workspace, root, config, warnings, sources)
    chain = _repo_chain(workspace)
    items += [_Source(label, path, WORKSPACE if index == len(chain) - 1 else PARENT) for index, (label, path) in enumerate(chain)]
    for entry in entries:
        if entry.origin == "project":
            items += _entry_items(entry, workspace, root, config, warnings, sources)
    return items


def load_instructions(
    workspace: Path,
    budget: int | None,
    paths: ProtectedPaths | None = None,
    sources: InstructionSources | None = None,
) -> Instructions:
    """Read every source and fit the files into `budget` tokens; the workspace's file gets room first.

    The sources are the global AGENTS.md, each folder's AGENTS.md (else CLAUDE.md) from the git root down, and with
    `sources` the files and globs its settings list. A symlinked file, or one that is a protected path (`paths`; the
    built-in ones by default), or a project entry outside the workspace, is not read: the result names it in
    `refused`."""
    paths = paths if paths is not None else ProtectedPaths(Path.home(), ())
    warnings: list[str] = []
    found: list[tuple[_Read, int]] = []  # outermost first
    refused: list[str] = []
    seen: set[str] = set()
    for item in _items(workspace, sources, warnings):
        if isinstance(item, str):
            refused.append(item)
            continue
        if (key := item.fetched.label if item.fetched is not None else _key(item.path)) in seen:
            continue
        seen.add(key)
        read = _from_url(item.fetched) if item.fetched is not None else _read(item.label, item.path, paths)
        if isinstance(read, str):
            refused.append(read)
        elif read is not None:
            found.append((read, item.role))
    sections: dict[str, str] = {}  # label -> text for whole / cut / omitted-line entries
    states: dict[str, State] = {}
    capped_only: set[str] = set()  # cut by the read cap alone, not by the budget
    included: dict[str, str] = {}  # label -> text in the prompt, for whole and cut files

    remaining = None if budget is None else max(budget, 0) * CHARS_PER_TOKEN
    precedence = len(PRECEDENCE) + 2
    # Who gets room first: the workspace's file, project entries (last first), parents (innermost first), global entries
    # (last first), the global AGENTS.md. For a tree of AGENTS.md files alone that is the reverse of the output order.
    order = sorted(range(len(found)), key=lambda i: (found[i][1], -i))
    for position, index in enumerate(order):
        r = found[index][0]
        # The precedence line is paid by the second section that gets included.
        extra = precedence if included else 0
        capped_note = f"\n[{r.label} truncated at 32 KB]"
        text = r.text + (capped_note if r.capped else "")
        heading = _heading(r.label)
        if remaining is None or extra + len(heading) + len(text) + 2 <= remaining:
            states[r.label] = "cut" if r.capped else "whole"
            if r.capped:
                capped_only.add(r.label)
            included[r.label] = text
            sections[r.label] = heading + text
            if remaining is not None:
                remaining -= extra + len(heading) + len(text) + 2
            continue
        note = f"\n[{r.label} cut to fit the instruction budget]"
        reserve = sum(len(_omitted_line(found[o][0].label)) + 2 for o in order[position + 1 :])
        base = remaining - extra - len(heading) - len(note) - 2
        keep = base - reserve
        if keep < MIN_KEPT:  # the workspace's content has priority over the notes
            keep = base
        if keep >= MIN_KEPT:
            text = r.text[:keep] + note
            states[r.label] = "cut"
            included[r.label] = text
            sections[r.label] = heading + text
            remaining -= extra + len(heading) + len(text) + 2
            continue
        states[r.label] = "omitted"
        line = _omitted_line(r.label)
        if len(line) + 2 <= remaining:
            sections[r.label] = line
            remaining -= len(line) + 2

    parts: list[str] = []
    if sum(1 for s in states.values() if s != "omitted") > 1:
        parts.append(PRECEDENCE)
    parts.extend(sections[r.label] for r, _ in found if r.label in sections)
    text = "\n\n".join(parts)
    files = tuple(
        InstructionFile(
            r.label,
            _tokens(len(included[r.label])) if r.label in included else 0,
            r.original,
            states[r.label],
            r.label in capped_only,
        )
        for r, _ in found
    )
    return Instructions(text, files, budget, tuple(refused), tuple(warnings))
