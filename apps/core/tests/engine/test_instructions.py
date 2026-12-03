"""Finding, reading and fitting AGENTS.md files (spec R1-R6, AC1-AC7, AC17)."""

from __future__ import annotations

from pathlib import Path

from core.engine.instructions import (
    load_instructions,
)


def _root(path: Path) -> Path:
    (path / ".git").mkdir(parents=True)
    return path


def _write(folder: Path, text: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "AGENTS.md").write_text(text)


def _repo_with_cli(tmp_path: Path, root_text: str, cli_text: str) -> Path:
    root = _root(tmp_path / "repo")
    _write(root, root_text)
    _write(root / "cli", cli_text)
    return root / "cli"


# --- loading without a budget (R1-R3, AC1, AC2, AC4) ---


def test_the_refusals_are_part_of_the_key_and_the_notice_follows_the_files(tmp_path: Path) -> None:
    ws = _repo_with_cli(tmp_path, "root", "cli")
    (ws.parent / "AGENTS.md").unlink()
    (ws.parent / "real.md").write_text("x")
    (ws.parent / "AGENTS.md").symlink_to("real.md")
    result = load_instructions(ws, None)
    assert result.key == (("cli/AGENTS.md", "whole"), ("AGENTS.md (symlink)", "refused"))
    level, text = result.notice() or ("", "")
    assert level == "warn"
    assert text.startswith("Instructions: cli/AGENTS.md (~") and text.endswith("; refused: AGENTS.md (symlink)")


# --- fitting (R5, R6, AC6, AC7, AC17) ---


def _kept(budget: int) -> int:
    return budget * 4 - len("## AGENTS.md\n") - len("\n[AGENTS.md cut to fit the instruction budget]") - 2


SIZES = [0, 1, 199, 200, 1024, 8 * 1024, 32 * 1024, 100 * 1024]


def _tree(tmp_path: Path, sizes: list[int]) -> Path:
    root = _root(tmp_path / "repo")
    folder = root
    for index, size in enumerate(sizes):
        if index:
            folder = folder / f"d{index}"
        _write(folder, "é" * size if size % 2 else "y" * size)
    return folder


# --- the notice (R9, AC10) ---


# --- review fixes: omitted lines, precedence, capped report ---


# --- fingerprint (R14) -----------------------------------------------------------------------
