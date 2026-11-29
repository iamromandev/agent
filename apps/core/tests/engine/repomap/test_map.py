"""`RepoMap.build`: what is read, what is cached, the deadline (R2, R6, NFR2, NFR3)."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.guardrails.setup import prepare as prepare_guardrails
from core.engine.repomap.map import BUILD_DEADLINE, RepoMap, Signals, _resolve_ts


def make(root: Path, files: dict[str, str]) -> list[str]:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return sorted(files)


def repomap(root: Path, **kwargs) -> RepoMap:
    return RepoMap(root, Guardrails.off(root), **kwargs)


def test_protected_large_and_outside_symlink_are_never_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET = 1\n")
    files = make(root, {"a.py": "X = 1\n", "big.py": "Y = 2\n" + "#" * (2 << 20)})
    (root / ".env").write_text("TOKEN=1\n")
    (root / "link.py").symlink_to(outside)
    opened: list[str] = []
    real = os.open

    def spy(path, *args, **kwargs):
        opened.append(str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    rm = repomap(root)
    rm.build([*files, ".env", "link.py"])
    assert all(not p.endswith((".env", "big.py", "link.py", "secret.py")) for p in opened)
    assert rm.ready and rm.parses == 1
    text = rm.render(Signals(set(), set()), 100_000) or ""
    assert "SECRET" not in text and "TOKEN" not in text and "link.py" not in text and ".env" not in text


def test_only_a_changed_file_is_parsed_again(tmp_path: Path) -> None:
    files = make(tmp_path, {"a.py": "A = 1\n", "b.py": "B = 1\n"})
    rm = repomap(tmp_path)
    rm.build(files)
    assert rm.parses == 2
    rm.build(files)
    assert rm.parses == 2
    (tmp_path / "b.py").write_text("B = 1\nC = 2\n")
    os.utime(tmp_path / "b.py", ns=(1, 1))
    rm.build(files)
    assert rm.parses == 3


def test_deadline_keeps_a_partial_map(tmp_path: Path) -> None:
    files = make(tmp_path, {f"f{i:03}.py": "X = 1\n" for i in range(200)})
    now = [0.0]

    def clock() -> float:
        now[0] += BUILD_DEADLINE / 2  # every look at the clock costs half the budget
        return now[0]

    rm = repomap(tmp_path, clock=clock)
    rm.build(files)
    assert rm.ready and 0 < rm.parses < 200


def test_the_deadline_is_checked_on_every_file(tmp_path: Path) -> None:
    files = make(tmp_path, {f"f{i:03}.py": "X = 1\n" for i in range(100)})
    holder: list[RepoMap] = []
    rm = repomap(tmp_path, clock=lambda: holder[0].parses * 1.0 if holder else 0.0)  # one second a parse
    holder.append(rm)
    rm.build(files)
    assert rm.ready and rm.parses <= BUILD_DEADLINE + 2


def test_after_the_deadline_changed_files_keep_their_old_outline(tmp_path: Path) -> None:
    files = make(tmp_path, {"a.py": "def old_name(): ...\n"})
    rm = repomap(tmp_path)
    rm.build(files)
    (tmp_path / "a.py").write_text("def new_name(): ...\n")
    os.utime(tmp_path / "a.py", ns=(1, 1))
    ticks = iter([0.0])
    late = repomap(tmp_path, clock=lambda: next(ticks, 1000.0))
    late._state = rm._state
    late.build(files)
    assert "old_name" in (late.render(Signals(set(), set()), 5000) or "")


def test_a_transient_read_error_is_retried_by_the_next_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = make(tmp_path, {"a.py": "def alpha(): ...\n"})
    real = os.open
    failing = [True]

    def flaky(path, *args, **kwargs):
        if failing[0] and str(path).endswith("a.py"):
            raise OSError("EMFILE")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", flaky)
    rm = repomap(tmp_path)
    rm.build(files)
    assert rm.parses == 0
    failing[0] = False
    rm.build(files)
    assert rm.parses == 1 and "alpha" in (rm.render(Signals(set(), set()), 5000) or "")


def test_a_bom_file_is_parsed(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"\xef\xbb\xbfdef alpha(): ...\n")
    rm = repomap(tmp_path)
    rm.build(["a.py"])
    assert "def alpha()" in (rm.render(Signals(set(), set()), 5000) or "")


def test_version_changes_only_when_content_changes(tmp_path: Path) -> None:
    files = make(tmp_path, {"a.py": "A = 1\n"})
    rm = repomap(tmp_path)
    assert rm.version == 0
    rm.build(files)
    first = rm.version
    assert first > 0
    os.utime(tmp_path / "a.py", ns=(5, 5))  # touched, same content
    rm.build(files)
    assert rm.version == first
    (tmp_path / "a.py").write_text("A = 1\nB = 2\n")
    rm.build(files)
    assert rm.version != first


def test_a_folder_swapped_for_a_symlink_leaks_nothing(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "sub").mkdir(parents=True)
    outside = tmp_path / "out"
    outside.mkdir()
    (outside / "a.py").write_text("SECRET_OUT = 1\n")
    (root / "sub" / "a.py").write_text("X = 1\n")
    (root / "sub" / "a.py").unlink()
    (root / "sub").rmdir()
    (root / "sub").symlink_to(outside, target_is_directory=True)
    rm = repomap(root)
    rm.build(["sub/a.py"])
    assert rm.parses == 0 and rm.indexed == 0


def test_a_fifo_swapped_in_after_the_check_does_not_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    regular = tmp_path / "real.txt"
    regular.write_text("x")
    real_stat = os.stat(regular)
    os.mkfifo(tmp_path / "f.py")
    real_lstat = os.lstat
    monkeypatch.setattr(os, "lstat", lambda p, *a, **k: real_stat if str(p).endswith("f.py") else real_lstat(p, *a, **k))
    rm = repomap(tmp_path)
    worker = threading.Thread(target=rm.build, args=(["f.py"],), daemon=True)
    worker.start()
    worker.join(5)
    if worker.is_alive():  # unblock the open so the thread ends
        fd = os.open(tmp_path / "f.py", os.O_WRONLY)
        os.close(fd)
        worker.join(5)
        pytest.fail("build blocked on a FIFO")
    assert rm.parses == 0


def test_a_protected_py_file_is_never_read_or_listed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    files = make(root, {"id_rsa_x.py": "SECRET_X = 1\n", "ok.py": "OK = 1\n"})
    guard = prepare_guardrails(root, None, None, {}, home=tmp_path / "home")
    rm = RepoMap(root, guard)
    rm.build(files)
    text = rm.render(Signals(set(), set()), 5000) or ""
    assert "SECRET_X" not in text and "id_rsa_x" not in text and "ok.py" in text


def test_a_symlink_inside_the_workspace_is_listed_by_name_only(tmp_path: Path) -> None:
    files = make(tmp_path, {"real.py": "INSIDE = 1\n"})
    (tmp_path / "link.py").symlink_to(tmp_path / "real.py")
    rm = repomap(tmp_path)
    rm.build([*files, "link.py"])
    text = rm.render(Signals(set(), set()), 5000) or ""
    assert "link.py" in text and text.count("INSIDE") == 1


def test_imports_credit_submodules_and_package_parents(tmp_path: Path) -> None:
    files = make(
        tmp_path,
        {
            "aa.py": "",
            "pkg/__init__.py": "",
            "pkg/mod.py": "",
            "pkg/sub/__init__.py": "",
            "pkg/sub/deep.py": "",
            "u.py": "from pkg import mod\nimport pkg.sub.deep\n",
        },
    )
    rm = repomap(tmp_path)
    rm.build(files)
    text = rm.render(Signals(set(), set()), 100_000) or ""
    for credited in ("pkg/mod.py", "pkg/sub/__init__.py", "pkg/sub/deep.py"):
        assert text.index(credited) < text.index("aa.py"), credited


@pytest.mark.parametrize("source", ["(" * 100_000, "+".join(["a"] * 300_000)])
def test_pathological_expressions_are_name_only(tmp_path: Path, source: str) -> None:
    files = make(tmp_path, {"a.py": source + "\n", "b.py": "B = 1\n"})
    rm = repomap(tmp_path)
    rm.build(files)
    text = rm.render(Signals(set(), set()), 5000) or ""
    assert "a.py" in text and "B" in text


def test_other_languages_get_outlines_and_ts_imports_raise_rank(tmp_path: Path) -> None:
    files = make(
        tmp_path,
        {
            "a.ts": "import { x } from './lib';\nexport function a() {}\n",
            "b.tsx": "import './lib/index';\nexport const b = 1;\n",
            "lib/index.ts": "export function lib() {}\n",
            "c.go": "package c\nfunc Go() {}\n",
            "d.rs": "fn rs() {}\n",
            "zz.py": "X = 1\n",
        },
    )
    rm = repomap(tmp_path)
    rm.build(files)
    text = rm.render(Signals(set(), set()), 100_000) or ""
    assert "function lib()" in text and "func Go()" in text and "fn rs()" in text
    assert text.index("lib/index.ts") < text.index("a.ts")  # two importers outrank the alphabetical order


@pytest.mark.parametrize(
    ("importer", "spec", "files", "expected"),
    [
        ("src/a.ts", "./b.js", {"src/b.ts"}, "src/b.ts"),
        ("src/a.ts", "./b.js", {"src/b.tsx"}, "src/b.tsx"),
        ("src/a.mts", "./b.mjs", {"src/b.mts"}, "src/b.mts"),
        ("src/a.cts", "./b.cjs", {"src/b.cts"}, "src/b.cts"),
        ("src/a.ts", "./b", {"src/b.mts"}, "src/b.mts"),
        ("src/a.ts", ".", {"src/index.ts"}, "src/index.ts"),
        ("src/sub/a.ts", "..", {"src/index.ts"}, "src/index.ts"),
        ("a.ts", ".", {"a.ts", "index.ts"}, "index.ts"),
        ("sub/a.ts", "..", {"index.ts"}, "index.ts"),
        ("sub/a.ts", "../..", {"index.ts"}, None),
    ],
)
def test_ts_imports_resolve_like_node(importer: str, spec: str, files: set[str], expected: str | None) -> None:
    assert _resolve_ts(importer, spec, files | {importer}) == expected
