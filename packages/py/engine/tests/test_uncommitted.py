"""The user's uncommitted work, read from real repositories in the test's folder: what is listed, what is never opened,
and that nothing the repository names is run and nothing in it changes."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.paths import ProtectedPaths
from sdk.guardrails.setup import Guardrails
from sdk.programs import isolated_git_env
from sdk.testing.helpers import assert_all_gone, wait_until

from engine import uncommitted
from engine.checkpoints.store import CheckpointStore
from engine.turn_diff import ChangeSet, FileDiff, build_diff
from engine.uncommitted import (
    Entry,
    NotAvailable,
    Uncommitted,
    load_uncommitted,
    parse_index,
    read_uncommitted,
)
from engine.undo import UndoTurn

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
A40, B64 = "a" * 40, "b" * 64


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The user's own git config is read: an empty one of this test, never the developer's."""
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(folder))
    return folder


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = (tmp_path / "repo").resolve()
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    return root


def git(cwd: Path, *args: str, check: bool = True) -> str:
    env = {**isolated_git_env(), "GIT_CONFIG_COUNT": "0"}
    identity = ["-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgSign=false"]
    return subprocess.run(["git", *identity, *args], cwd=cwd, env=env, check=check, capture_output=True, text=True).stdout


def commit(root: Path, files: dict[str, str | bytes]) -> None:
    for name, content in files.items():
        write(root / name, content)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "c")


def write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode() if isinstance(content, str) else content)


async def read(workspace: Path) -> Uncommitted:
    return await read_uncommitted(workspace, Guardrails.off(workspace).paths)


Row = tuple[str, str, int | None, int | None, str | None]


def rows(diff: ChangeSet) -> list[Row]:
    return [(i.status, i.path, i.added, i.removed, i.note) for i in diff.items]


async def opened(diff: Uncommitted, path: str) -> FileDiff:
    item = next(i for i in diff.items if i.path == path)
    return await load_uncommitted(diff, item, Guardrails.off(diff.workspace).paths)


STAT = b"  ctime: 1:2\n  mtime: 7:8\n  dev: 1\tino: 2\n  uid: 3\tgid: 4\n  size: 5\tflags: 0\n"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            b"H 100644 " + A40.encode() + b" 0\ta\nb\0" + STAT + b"S 100755 " + A40.encode() + b" 0\tc\0" + STAT,
            [
                Entry("a\nb", "H", 0o100644, A40, 0, (7, 8), 5, (1, 2)),
                Entry("c", "S", 0o100755, A40, 0, (7, 8), 5, (1, 2)),
            ],
            id="a newline in a name, and skip-worktree",
        ),
        pytest.param(
            b"h 100644 " + B64.encode() + b" 0\ta\0H 120000 " + B64.encode() + b" 0\tb\0mtime=7\n",
            [Entry("a", "h", 0o100644, B64, 0, None, None, None), Entry("b", "H", 0o120000, B64, 0, None, None, None)],
            id="sha256 ids, and debug lines that are missing or unknown",
        ),
        pytest.param(
            b"M 100644 " + A40.encode() + b" 1\ta\0" + STAT + b"M 100644 " + A40.encode() + b" 2\ta\0" + STAT,
            [Entry("a", "M", 0o100644, A40, n, (7, 8), 5, (1, 2)) for n in (1, 2)],
            id="a conflict's stages",
        ),
    ],
)
def test_the_index_listing_is_parsed(raw: bytes, expected: list[Entry]) -> None:
    # Bug caught: a git that prints the debug lines in another way making `/diff` fail or skip files.
    assert parse_index(raw) == expected


@needs_git
@pytest.mark.parametrize(
    "case",
    ["no git", "no repository", "fails", "hangs", "other work tree", "split index", "outside path", "broken branch"],
)
async def test_a_repository_that_cannot_be_read_says_why(
    case: str, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a git error reaching the app, a hanging git left running, another folder's files listed.
    commit(repo, {"a": "a\n"})
    monkeypatch.setattr(uncommitted, "GIT_TIMEOUT", 0.5 if case == "hangs" else 5.0)
    programs = tmp_path / "bin"
    pid = tmp_path / "pid"
    expected = "git could not read this repository: "
    if case == "no git":
        programs.mkdir()
        monkeypatch.setenv("PATH", str(programs))
        expected = "Uncommitted changes need a git repository"
    elif case == "no repository":
        shutil.rmtree(repo / ".git")
        expected = "Uncommitted changes need a git repository"
    elif case in ("fails", "hangs"):
        script = "echo 'fatal: \x1bboom' >&2; exit 3" if case == "fails" else f"sleep 60 & echo $! > '{pid}'; wait"
        write(programs / "git", f"#!/bin/sh\n{script}\n")
        (programs / "git").chmod(0o755)
        monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
        expected += "fatal: \\x1bboom" if case == "fails" else "git rev-parse took longer than 0.5 s"
    elif case == "other work tree":
        (tmp_path / "elsewhere").mkdir()
        git(repo, "config", "core.worktree", str(tmp_path / "elsewhere"))
        expected += "its files are in another folder"
    elif case == "split index":
        git(repo, "update-index", "--split-index")
        expected += "it uses a split index, which git changes when it reads it"
    elif case == "outside path":  # git never writes such an index: `pkg/xx/top.txt` becomes `pkg/../top.txt`
        commit(repo, {"top.txt": "top\n", "pkg/in": "a\n"})
        git(repo, "update-index", "--add", "--cacheinfo", f"100644,{'1' * 40},pkg/xx/top.txt")
        index = repo / ".git/index"
        patched = index.read_bytes()[:-20].replace(b"pkg/xx/top.txt", b"pkg/../top.txt")
        index.write_bytes(patched + hashlib.sha1(patched).digest())
        expected += "it names a file outside its folder"
    else:
        write(repo / ".git/refs/heads/main", "garbage\n")
        expected += "its HEAD or its current branch is broken"

    with pytest.raises(NotAvailable) as raised:
        await read(repo / "pkg" if case == "outside path" else repo)

    assert str(raised.value) == expected
    if case == "hangs":
        await assert_all_gone(int(pid.read_text()))


@needs_git
async def test_cancelling_a_read_kills_a_git_that_hangs_and_its_child(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: Escape while the untracked files are listed leaving git, and what it started, running.
    commit(repo, {"a": "a\n"})
    pids = tmp_path / "pids"
    hang = f"sleep 60 & echo $$ $! > '{pids}.new'; mv '{pids}.new' '{pids}'; wait"
    write(tmp_path / "bin/git", f"#!/bin/sh\ncase \"$*\" in *'ls-files -o'*) {hang};; esac\nexec '{shutil.which('git')}' \"$@\"\n")
    (tmp_path / "bin/git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    reading = asyncio.create_task(read(repo))
    await wait_until(pids.exists)

    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading

    await assert_all_gone(*map(int, pids.read_text().split()))


@needs_git
async def test_cancelling_a_read_stops_the_comparison(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a thread that goes on reading thousands of files after the viewer was closed.
    names = [f"f{n}" for n in range(20)]
    commit(repo, dict.fromkeys(names, "a\n"))
    for name in names:
        os.utime(repo / name, (1, 1))
    opened_files: list[str] = []
    started, release = threading.Event(), threading.Event()
    real = os.open

    def waiting(path: Any, *args: Any, **kwargs: Any) -> int:
        if os.path.basename(os.fsdecode(path)) in names:
            opened_files.append(os.fsdecode(path))
            started.set()
            release.wait(5)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", waiting)
    reading = asyncio.create_task(read(repo))
    await wait_until(started.is_set)

    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading
    release.set()
    await asyncio.get_running_loop().shutdown_default_executor()  # waits for the thread to end

    assert len(opened_files) == 1


# --- what is listed ----------------------------------------------------------------------------------------------


@needs_git
async def test_what_differs_from_the_last_commit_is_listed_as_the_last_turn_lists_it(repo: Path, tmp_path: Path) -> None:
    # Bug caught: the index compared instead of the files, a touched file listed, other counts or notes than Last turn's.
    big = b"x" * (1024 * 1024 + 1)
    names = ("staged", "edited", "deleted", "mode", "touched", "undone", "old time")
    commit(repo, {**{n: "one\ntwo\n" for n in names}, "bin": b"\0a", "big": big})
    (repo / "link").symlink_to("edited")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "link")
    store = CheckpointStore(repo, tmp_path / "data", Guardrails.off(repo), dict(os.environ))
    before = await store.snapshot()
    write(repo / "staged", "one\nTWO\n")
    write(repo / "undone", "one\nTWO, longer\n")
    git(repo, "add", "-A")
    write(repo / "undone", "one\ntwo\n")
    write(repo / "edited", "one\ntwo\nthree")
    write(repo / "sub/new file", "n\n")
    (repo / "deleted").unlink()
    (repo / "mode").chmod(0o755)
    os.utime(repo / "touched", (1, 1))
    time = (repo / "old time").stat().st_mtime_ns
    write(repo / "old time", "one\nTWO\n")  # as long as before, and with the time git recorded
    os.utime(repo / "old time", ns=(time, time))
    write(repo / "bin", b"\0b")
    write(repo / "big", big + b"x")
    (repo / "link").unlink()
    (repo / "link").symlink_to("staged")

    diff = await read(repo)

    assert rows(diff) == [
        ("M", "big", None, None, "too large to compare"),
        ("M", "bin", None, None, "binary"),
        ("D", "deleted", 0, 2, None),
        ("M", "edited", 1, 0, None),
        ("M", "link", 1, 1, None),
        ("M", "mode", 0, 0, "mode 100644 \u2192 100755"),
        ("M", "old time", 1, 1, None),
        ("M", "staged", 1, 1, None),
        ("A", "sub/new file", 1, 0, None),
    ]
    after = await store.snapshot()
    assert before is not None and after is not None
    assert rows(await build_diff(UndoTurn(0, "p", before=before.commit, after=after.commit), store, repo)) == rows(diff)
    store.close()
    assert [line for line in (await opened(diff, "staged")).lines if line[0] in "+-"][2:] == ["-two", "+TWO"]
    assert (await opened(diff, "link")).meta == ("old -> edited", "new -> staged")


@needs_git
@pytest.mark.parametrize("place", ["default place", ".gitconfig", "git/config"])
async def test_ignored_files_are_not_listed(place: str, repo: Path, home: Path) -> None:
    # Bug caught: the isolated git environment dropping the user's own ignore file, or one of the user's two config
    # files hiding what the other one sets.
    commit(repo, {".gitignore": "by-repo\n"})
    write(repo / ".git/info/exclude", "by-exclude\n")
    config = Path(os.environ["XDG_CONFIG_HOME"]) / "git"
    write(home / "ignored", "by-user\n")
    write(home / "overruled", "seen\n")
    if place == "default place":
        write(config / "ignore", "by-user\n")
    elif place == ".gitconfig":
        write(config / "config", "[core]\n\texcludesFile = ~/overruled\n")
        write(home / ".gitconfig", "[core]\n\texcludesFile = ~/ignored\n")
    else:
        write(config / "config", "[core]\n\texcludesFile = ~/ignored\n")
        write(home / ".gitconfig", "[user]\n\tname = t\n")
    for name in ("by-repo", "by-exclude", "by-user", "seen"):
        write(repo / name, "x\n")

    assert rows(await read(repo)) == [("A", "seen", 1, 0, None)]


@needs_git
async def test_a_workspace_in_a_subfolder_lists_only_its_own_files(repo: Path) -> None:
    # Bug caught: paths relative to the repository, or changes outside the workspace listed; a newline in the folder's
    # name taken for the end of git's answer.
    pkg = repo / "p\nkg"
    files = {"out": "a\n", ".gitattributes": "/p?kg/raw filter=x\n"}
    commit(repo, {**files, **{f"{pkg.name}/{n}": "a\n" for n in ("in", "gone", "raw")}})
    for path in (repo / "out", repo / "out-new", pkg / "in", pkg / "new", pkg / "raw"):
        write(path, "changed\n")
    (pkg / "gone").unlink()

    diff = await read(pkg)

    assert [(i.status, i.path) for i in diff.items] == [("D", "gone"), ("M", "in"), ("A", "new"), ("M", "raw")]
    assert diff.items[3].note == "uses a git filter: not compared"
    assert "+changed" in (await opened(diff, "in")).lines


@needs_git
async def test_protected_and_filtered_files_are_listed_from_facts_and_never_opened(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: hashing or counting a protected file, or running or bypassing a filter to compare.
    attributes = "*.lfs filter=mark\n*.id ident\n*.enc working-tree-encoding=UTF-16\n"
    kept = {".gitattributes": attributes, "same.lfs": "s\n", "sub/.env": "K=same\n"}
    facts = {"mode.key": "secret\n", "staged.pem": "old-secret\n"}  # size and time are the ones git recorded
    commit(repo, {**kept, **facts, ".env": "K=old-secret\n", "a.lfs": "old-raw\n", "b.id": "old-raw\n", "plain": "p\n"})
    (repo / "mode.key").chmod(0o755)
    write(repo / "staged.pem", "new-secret\n")
    git(repo, "add", "staged.pem")
    ran = tmp_path / "ran"
    git(repo, "config", "filter.mark.clean", f"touch '{ran}'; cat")
    write(repo / ".env", "K=new-secret\n")
    write(repo / "id_rsa", "new-secret\n")
    for name in ("a.lfs", "b.id", "new.enc"):
        write(repo / name, "new-raw\n")
    write(repo / "plain", "q\n")
    touched: list[str] = []
    real = os.open

    def recording(path: Any, *args: Any, **kwargs: Any) -> int:
        touched.append(os.path.basename(os.fsdecode(path)))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording)

    diff = await read(repo)
    shown = [await opened(diff, i.path) for i in diff.items]

    note = "uses a git filter: not compared"
    assert rows(diff) == [
        ("M", ".env", None, None, "protected"),
        ("M", "a.lfs", None, None, note),
        ("M", "b.id", None, None, note),
        ("A", "id_rsa", None, None, "protected"),
        ("M", "mode.key", None, None, "protected"),
        ("A", "new.enc", None, None, note),
        ("M", "plain", 1, 1, None),
        ("M", "staged.pem", None, None, "protected"),
    ]
    assert "secret" not in repr(shown) and "raw" not in repr(shown)
    assert "plain" in touched  # the recording works
    assert not {".env", "id_rsa", "a.lfs", "b.id", "new.enc", "same.lfs", *facts} & set(touched)
    assert not ran.exists()


@needs_git
async def test_a_file_swapped_or_protected_after_listing_shows_nothing_of_the_other_one(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the check of a path trusted for the file that is opened a moment later, when it, or its folder, is a
    # link to a protected or an outside file by then.
    names = ("file", "guarded/a", "outside/a", "named.conf", "vault/a", "removed.conf")
    commit(repo, {**dict.fromkeys(names, "old-secret\n"), "other": "o\n"})
    for name in names[:-1]:
        write(repo / name, "changed\n")
    (repo / "removed.conf").unlink()
    write(repo / "other", "other-secret\n")
    write(repo / "keys/a", "keys-secret\n")
    write(tmp_path / "elsewhere/a", "elsewhere-secret\n")
    paths = ProtectedPaths(tmp_path / "home", ["keys/**"], repo)
    later = ProtectedPaths(tmp_path / "home", ["keys/**", "*.conf", "vault/**"], repo)
    diff = await read_uncommitted(repo, paths)
    items = {i.path: i for i in diff.items}
    targets = {"file": repo / "other", "guarded": repo / "keys", "outside": tmp_path / "elsewhere"}
    opened_files: list[str] = []
    real = os.open

    def swapping(path: Any, *args: Any, **kwargs: Any) -> int:
        """The last moment before a file is opened."""
        name = os.path.relpath(os.fsdecode(path), repo)
        opened_files.append(name)
        if (target := targets.get(name.partition("/")[0])) is not None:
            swapped = repo / name.partition("/")[0]
            swapped.rename(tmp_path / f"was-{swapped.name}")
            swapped.symlink_to(target)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", swapping)

    shown = {n: await load_uncommitted(diff, items[n], paths if n.partition("/")[0] in targets else later) for n in names}

    assert "secret" not in repr([(s.meta, s.lines) for s in shown.values()])
    assert {n: s.meta[0].partition(":")[0] for n, s in shown.items()} == {
        "file": "unavailable",  # not followed
        "guarded/a": "protected",
        "outside/a": "unavailable",
        "named.conf": "protected",
        "vault/a": "protected",
        "removed.conf": "protected",
    }
    assert not {"named.conf", "vault/a"} & set(opened_files)


@needs_git
@pytest.mark.parametrize(
    ("where", "setting", "converted"),
    [
        (".gitattributes", "* text=auto\n", "text"),
        (".gitattributes", "* eol=crlf\n", "all"),
        (".git/config", "[core]\n\tautocrlf = true\n", "text"),
        ("../home/.gitconfig", "[core]\n\tautocrlf = input\n", "text"),
        (".git/info/attributes", "* -text\n[attr]x text\n", "none"),
        (".git/info/exclude", "", "none"),
    ],
)
async def test_line_endings_alone_are_a_change_only_when_git_does_not_convert_them(
    where: str, setting: str, converted: str, repo: Path
) -> None:
    # Bug caught: a whole CRLF checkout listed as changed, or its one real edit shown as every line; a file git takes for
    # binary left out where git decides by content.
    binary = {"b-control": "\x01a\nb\n", "b-lone-cr": "a\rb\nc\n", "b-nul": "\0a\nb\n"}
    text = {"endings": "a\nb\n", "few-controls": "\x01" + "x" * 128 + "\t\n\x1a"}
    commit(repo, {".gitattributes": "", "edited": "a\nb\n", "was-crlf": "a\r\nb\r\n", **binary, **text})
    with (repo / where).open("a") as file:
        file.write(setting)
    if where == ".gitattributes":
        git(repo, "commit", "-qm", "attributes", "--", ".gitattributes")
    git(repo, "add", "--renormalize", "was-crlf")  # stages it with LF; the file still is the committed one
    for name, content in {**binary, **text}.items():
        write(repo / name, content.replace("\n", "\r\n"))
    write(repo / "edited", "a\r\nB\r\n")

    diff = await read(repo)

    as_binary = [("M", "b-control", 2, 2, None), ("M", "b-lone-cr", 2, 2, None), ("M", "b-nul", None, None, "binary")]
    if converted == "none":
        endings = [("M", "endings", 2, 2, None), ("M", "few-controls", 1, 1, None)]
        assert rows(diff) == [*as_binary, ("M", "edited", 2, 2, None), *endings]
    else:
        assert rows(diff) == [*(as_binary if converted == "text" else []), ("M", "edited", 1, 1, None)]
        assert (await opened(diff, "edited")).lines[3:] == (" a", "-b", "+B")


def _no_commit(root: Path) -> list[Row]:
    write(root / "staged", "a\n")
    git(root, "add", "-A")
    write(root / "loose", "a\n")
    return [("A", "loose", 1, 0, None), ("A", "staged", 1, 0, None)]


def _conflict(root: Path) -> list[Row]:
    commit(root, {"a": "base\n"})
    git(root, "checkout", "-q", "-b", "other")
    commit(root, {"a": "theirs\n"})
    git(root, "checkout", "-q", "main")
    commit(root, {"a": "ours\n"})
    git(root, "merge", "other", check=False)
    return [("M", "a", 4, 0, None)]


def _nested(root: Path) -> list[Row]:
    commit(root, {"a": "a\n"})
    (root / "inner").mkdir()
    git(root / "inner", "init", "-q")
    commit(root / "inner", {"x": "x\n"})
    (root / "linked").mkdir()
    git(root / "linked", "init", "-q")
    commit(root / "linked", {"x": "x\n"})
    git(root, "add", "linked")  # a submodule in the index
    return []


def _folder_to_symlink(root: Path) -> list[Row]:
    commit(root, {"dir/a": "a\n", "other/a": "changed\n"})
    shutil.rmtree(root / "dir")
    (root / "dir").symlink_to("other")
    return [("A", "dir", 1, 0, None), ("D", "dir/a", 0, 1, None)]


def _marked(root: Path) -> list[Row]:
    commit(root, {"assumed": "a\n", "sparse": "a\n"})
    git(root, "update-index", "--assume-unchanged", "assumed")
    git(root, "update-index", "--skip-worktree", "sparse")
    write(root / "assumed", "b\n")
    (root / "sparse").unlink()
    return []


def _no_file_mode(root: Path) -> list[Row]:
    commit(root, {"a": "a\n", "b": "b\n"})
    git(root, "config", "core.fileMode", "false")
    (root / "a").chmod(0o755)
    (root / "b").chmod(0o755)
    write(root / "b", "c\n")
    return [("M", "b", 1, 1, None)]


def _out_of_the_index(root: Path) -> list[Row]:
    commit(root, {"same": "a\n", "edited": "a\n", "gone": "a\n"})
    git(root, "rm", "-q", "--cached", "same", "edited", "gone")
    write(root / ".git/info/exclude", "same\nedited\n")
    write(root / "edited", "b\n")
    (root / "gone").unlink()
    write(root / "meant", "m\n")
    git(root, "add", "-N", "meant")
    return [("M", "edited", 1, 1, None), ("D", "gone", 0, 1, None), ("A", "meant", 1, 0, None)]


def _sha256(root: Path) -> list[Row]:
    shutil.rmtree(root / ".git")
    git(root, "init", "-q", "-b", "main", "--object-format=sha256")
    commit(root, {"touched": "a\n", "edited": "a\n"})
    os.utime(root / "touched", (1, 1))
    write(root / "edited", "b\n")
    return [("M", "edited", 1, 1, None)]


def _own_config_wins(root: Path) -> list[Row]:
    commit(root, {"endings": "a\n"})
    home = Path(os.environ["HOME"])
    write(home / ".gitconfig", "[core]\n\tautocrlf = true\n\texcludesFile = ~/ignored\n")
    write(home / "ignored", "new\n")
    write(home / "by-repository", "own\n")
    git(root, "config", "core.autocrlf", "false")
    git(root, "config", "core.excludesFile", str(home / "by-repository"))
    write(root / "endings", "a\r\n")
    write(root / "new", "n\n")
    write(root / "own", "o\n")
    return [("M", "endings", 1, 1, None), ("A", "new", 1, 0, None)]


def _replaced(root: Path) -> list[Row]:
    commit(root, {"a": "a\n", "other": "1\n2\n3\n"})
    git(root, "replace", *(git(root, "rev-parse", f"HEAD:{n}").strip() for n in ("a", "other")))
    write(root / "a", "b\n")
    return [("M", "a", 1, 1, None)]


@needs_git
@pytest.mark.parametrize(
    "arrange",
    [
        _no_commit, _conflict, _nested, _folder_to_symlink, _marked, _no_file_mode, _out_of_the_index,
        _sha256, _own_config_wins, _replaced,
    ],
)  # fmt: skip
async def test_unusual_repositories_list_what_differs_on_disk(arrange: Callable[[Path], list[Row]], repo: Path) -> None:
    # Bug caught: a crash or a wrong old side when the index has no plain entry for a file, or a link followed.
    expected = arrange(repo)

    assert rows(await read(repo)) == expected


# --- limits and one file -----------------------------------------------------------------------------------------


@needs_git
@pytest.mark.parametrize("limit", ["time", "files"])
async def test_past_a_limit_files_are_listed_without_counts_or_only_counted(
    limit: str, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the list waiting for every file to be read, or a file left out without a word.
    commit(repo, {n: "a\n" for n in "abcd"})
    for name in "abc":
        write(repo / name, "b\n")
    if limit == "time":
        monkeypatch.setattr(uncommitted, "LIST_SECONDS", 0.0)
        assert rows(await read(repo)) == [("M", n, None, None, None) for n in "abc"]
    else:
        monkeypatch.setattr(uncommitted, "FILE_LIST_LIMIT", 2)
        os.utime(repo / "d", (1, 1))  # not a change: it must not be counted as one
        diff = await read(repo)
        assert (rows(diff), diff.more) == ([("M", n, 1, 1, None) for n in "ab"], 1)


@needs_git
async def test_without_time_to_compare_only_what_needs_no_reading_is_listed(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: thousands of touched files listed as changed, or a new or deleted file left out, when time runs out.
    names = ("deleted", "edited", "longer", "touched", ".env", "a.lfs", "crlf.txt", "mode")
    commit(repo, {**dict.fromkeys(names, "a\n"), ".gitattributes": "*.lfs filter=x\n*.txt text\n"})
    (repo / "deleted").unlink()
    (repo / "mode").chmod(0o755)
    for name, content in {"edited": "b\n", "longer": "b\nb\n", ".env": "b\n", "a.lfs": "b\n", "new": "n\n"}.items():
        write(repo / name, content)
    write(repo / "crlf.txt", "a\r\n")
    for name in ("touched", "mode"):
        os.utime(repo / name, (1, 1))
    monkeypatch.setattr(uncommitted, "CHECK_SECONDS", 0.0)

    diff = await read(repo)

    assert [(i.status, i.path) for i in diff.items] == [
        ("M", ".env"), ("M", "a.lfs"), ("D", "deleted"), ("M", "longer"), ("M", "mode"), ("A", "new"),
    ]  # fmt: skip
    assert (diff.unchecked, diff.more) == (3, 0)  # edited, touched, crlf.txt


@needs_git
async def test_a_file_is_read_again_when_it_is_opened(repo: Path) -> None:
    # Bug caught: the pane showing old content, or raising when the file, or its committed content, is gone.
    commit(repo, {"a": "a\n", "gone": "a\n", "lost": "lost\n", "guarded": "a\n"})
    lost = git(repo, "rev-parse", "HEAD:lost").strip()
    (repo / ".git/objects" / lost[:2] / lost[2:]).unlink()
    for name in ("a", "gone", "lost", "guarded"):
        write(repo / name, "b\n")
    diff = await read(repo)
    assert [(i.path, i.added) for i in diff.items] == [("a", 1), ("gone", 1), ("guarded", 1), ("lost", None)]

    write(repo / "a", "later\n")
    (repo / "gone").unlink()
    write(repo / ".env", "K=secret\n")
    (repo / "guarded").unlink()
    (repo / "guarded").symlink_to(".env")

    assert (await opened(diff, "a")).lines[3:] == ("-a", "+later")
    assert (await opened(diff, "gone")).meta == ("the file is gone",)
    assert (await opened(diff, "lost")).meta[0].startswith("unavailable")
    assert "secret" not in repr(await opened(diff, "guarded"))


# --- nothing is run, nothing is written --------------------------------------------------------------------------


def _state(folder: Path) -> dict[str, tuple[int, int, str]]:
    found = {}
    for path in [folder, *folder.rglob("*")]:
        info = path.lstat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""
        found[str(path)] = (info.st_size if path.is_file() else 0, info.st_mtime_ns, digest)
    return found


@needs_git
async def test_no_program_of_the_repository_runs_and_nothing_in_it_changes(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a git command that runs a filter, monitor, hook, diff program or fetch, or that refreshes the index.
    names = ["same.f", "edited.f", "same.t", "edited.t", "missing.t"]
    commit(repo, {".gitattributes": "*.f filter=mark\n*.t diff=mark\n", **{n: "one\n" for n in names}})
    marks = tmp_path / "marks"
    marks.mkdir()

    def mark(name: str) -> str:
        script = tmp_path / f"mark-{name}"
        write(script, f"#!/bin/sh\ntouch '{marks / name}'\nexit 1\n")
        script.chmod(0o755)
        return str(script)

    missing = git(repo, "rev-parse", "HEAD:missing.t").strip()
    now = (repo / ".git/index").stat().st_mtime_ns
    for name in names:
        os.utime(repo / name, ns=(now, now))
    git(repo, "add", "-A")
    write(repo / "edited.f", "two\n")
    write(repo / "edited.t", "two\n")
    write(repo / "missing.t", "three\n")
    write(repo / "new.f", "new\n")
    for name in (*names, "../repo/.git/index"):  # everything as new as the index
        os.utime(repo / name, ns=(now, now))
    for key in ("filter.mark.clean", "filter.mark.smudge", "filter.mark.process", "core.fsmonitor", "diff.external"):
        git(repo, "config", key, mark(key))
    for key in ("diff.mark.textconv", "diff.mark.command", "core.sshCommand", "core.pager", "credential.helper"):
        git(repo, "config", key, mark(key))
    for hook in ("post-index-change", "reference-transaction", "pre-auto-gc", "post-checkout", "fsmonitor-watchman"):
        shutil.copy(mark("hook"), repo / ".git/hooks" / hook)
    # A partial clone without one committed file: git would fetch it over ssh.
    git(repo, "config", "core.repositoryFormatVersion", "1")
    git(repo, "config", "extensions.partialClone", "origin")
    git(repo, "config", "remote.origin.url", "ssh://localhost/x")
    git(repo, "config", "remote.origin.promisor", "true")
    # "one\n" is the content of every file above: only this one's object goes.
    (repo / ".git/objects" / missing[:2] / missing[2:]).unlink()
    before = _state(repo)
    asked: list[str] = []
    real = uncommitted.run_process

    async def recording(argv: Sequence[str], **options: Any) -> bytes:
        asked.append(next(a for a in argv[1:] if a != "-c" and "=" not in a))
        return await real(argv, **options)

    monkeypatch.setattr(uncommitted, "run_process", recording)

    diff = await read(repo)
    for item in diff.items:
        await opened(diff, item.path)

    assert [(i.status, i.path) for i in diff.items] == [("M", "edited.t"), ("M", "missing.t"), ("A", "new.f")]
    assert list(marks.iterdir()) == []
    assert _state(repo) == before
    assert set(asked) == {"rev-parse", "config", "ls-files", "diff-index", "check-attr", "cat-file"}

    # On a branch without a commit yet, one more command asks which branch that is.
    write(repo / ".git/HEAD", "ref: refs/heads/none\n")
    before = _state(repo)
    asked.clear()
    assert {i.status for i in (await read(repo)).items} == {"A"}
    assert list(marks.iterdir()) == []
    assert _state(repo) == before
    assert set(asked) == {"rev-parse", "config", "ls-files", "symbolic-ref", "check-attr"}
    write(repo / ".git/HEAD", "ref: refs/heads/main\n")

    git(repo, "status", check=False)  # the same repository does run its programs when git is asked the usual way
    assert "filter.mark.process" in {m.name for m in marks.iterdir()}
