"""Engine events as ACP updates: kinds, diffs, status, and every text through the redactor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.guardrails.setup import prepare as prepare_guard
from sdk.tools.base import Preview, ToolResult
from sdk.tools.text import unified_diff

from engine.acp.updates import WITHHELD, Clean, approval, tool_finished, tool_started
from engine.approval import ApprovalRequest
from engine.events import ToolFinished, ToolStarted

SECRET = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"
ROOT = Path("/work/shop")


@pytest.fixture
def guard(tmp_path: Path) -> Guardrails:
    return prepare_guard(tmp_path, None, None, {}, home=tmp_path / "home")


def dump(update: Any) -> dict[str, Any]:
    return update.model_dump(mode="json", by_alias=True, exclude_none=True)


def finished(clean: Clean, name: str, result: ToolResult, preview: Preview | None = None, applied: bool = True) -> dict[str, Any]:
    return dump(tool_finished("1", name, ToolFinished("c", result, preview, applied), ROOT, clean))


def diffs(update: dict[str, Any]) -> list[tuple[str, str | None, str]]:
    return [(c["path"], c.get("oldText"), c["newText"]) for c in update["content"] if c["type"] == "diff"]


def texts(update: dict[str, Any]) -> str:
    return "\n".join(c["content"]["text"] for c in update["content"] if c["type"] == "content")


def test_every_tool_has_its_kind_and_raw_arguments_are_never_sent(guard: Guardrails) -> None:
    # Bug caught: a tool name that no longer matches the engine's shows as "other", or `rawInput` carries the arguments.
    kinds = {
        "read": "read", "write": "edit", "edit": "edit", "multi_edit": "edit", "grep": "search", "glob": "search",
        "bash": "execute", "web_fetch": "fetch", "web_search": "fetch", "task": "think", "todo": "think", "mcp_x": "other",
    }  # fmt: skip
    for name, kind in kinds.items():
        got = dump(tool_started("1", ToolStarted("c", f"{name} x", name=name, args={"key": "RAW"}), Clean(guard)))
        assert (got["kind"], got["title"], got["status"]) == (kind, f"{name} x", "in_progress")
        assert "RAW" not in str(got)


def test_an_applied_change_shows_one_diff_per_hunk_with_absolute_paths(guard: Guardrails) -> None:
    # Bug caught: hunks run together, a forged header inside a hunk moves the rest to another file, a file with no
    # newline at its end loses its new text, a new file shows as an edit, or a change that was not applied shows one.
    old = "".join(f"line {i}\n" for i in range(30))
    new = old.replace("line 2\n", "two\n").replace("line 25\n", "++ b/evil.py\n")
    second = unified_diff("total = 1", "subtotal = 1", "/work/shop/lib/b.py")
    clean, ok = Clean(guard), ToolResult("done")
    got = finished(clean, "multi_edit", ok, Preview("diff", "multi_edit", unified_diff(old, new, "a.py") + "\n" + second))
    shown = diffs(got)
    assert [path for path, _, _ in shown] == ["/work/shop/a.py", "/work/shop/a.py", "/work/shop/lib/b.py"]
    assert "line 1\nline 2\nline 3\n" in (shown[0][1] or "") and "line 1\ntwo\nline 3\n" in shown[0][2]
    assert "++ b/evil.py\n" in shown[1][2]
    assert shown[2][1:] == ("total = 1", "subtotal = 1")
    assert [loc["path"] for loc in got["locations"]] == ["/work/shop/a.py", "/work/shop/lib/b.py"]

    created = finished(clean, "write", ok, Preview("content", "write src/new.py", "x = 1\n"))
    assert diffs(created) == [("/work/shop/src/new.py", None, "x = 1\n")]
    for name in ("edit", "multi_edit"):  # cut at the preview's limit: shown as text, but the editor can still open the files
        cut = unified_diff(old, new, "a.py")[:-40] + "\n" + second + "\n[9 characters not shown]"
        got = finished(clean, name, ok, Preview("diff", name, cut))
        assert diffs(got) == [] and "characters not shown" in texts(got)
        assert [loc["path"] for loc in got["locations"]] == ["/work/shop/a.py", "/work/shop/lib/b.py"]
    denied = finished(clean, "write", ToolResult("no", True), Preview("content", "write src/new.py", "x = 1\n"), False)
    assert diffs(denied) == [] and denied["status"] == "failed"


def test_a_failing_command_is_failed_with_its_output_in_a_fence_it_cannot_close(guard: Guardrails) -> None:
    # Bug caught: a command that exits 1 shows as completed (the engine does not call it an error), or output with
    # backticks ends the block early.
    got = finished(Clean(guard), "bash", ToolResult("```\nboom\nexit 1", summary="exit 1"))
    assert got["status"] == "failed"
    assert texts(got) == "````\n```\nboom\nexit 1\n````"
    assert finished(Clean(guard), "bash", ToolResult("exit 0", summary="exit 0"))["status"] == "completed"


def test_an_approval_shows_exactly_what_runs_under_a_redacted_title(guard: Guardrails) -> None:
    # Bug caught: redaction hides part of a command, a new file or an MCP call the user approves, a carriage return
    # hides it, a title that is not whole does not say so, or a label, a path or an applied file goes out unredacted.
    clean = Clean(guard)
    started = dump(tool_started("1", ToolStarted("c", f"bash echo {SECRET}", name="bash"), clean))
    command = f"echo {SECRET}\nrm -rf x\rls"
    request = ApprovalRequest(
        "bash", f"bash {command}", Preview("command", "bash", command), True, protected_path=f"/k/{SECRET}", subagent="rev"
    )
    asked = dump(approval("1", request, ROOT, clean))
    assert SECRET not in f"{started}{asked['title']}"
    assert "rm -rf x\\x0dls" in texts(asked)  # the whole command, the carriage return written out
    assert "/k/[redacted" in texts(asked) and "rev" in texts(asked)

    evil = "PASSWORD=1&&./evil.sh"
    note = "(full text below)"
    long = "echo " + "x" * 400
    for tool, label, preview in (
        ("bash", f"bash {evil}", Preview("command", "bash", evil)),
        ("bash", f"bash {long}", Preview("command", "bash", long)),
        ("write", "write new.sh", Preview("content", "write new.sh", f"{evil}\n\u202els\n")),
        ("write", f"write {evil}", Preview("content", f"write {evil}", "x\n")),
        ("edit", f"edit {evil}", Preview("diff", f"edit {evil}", unified_diff("a\n", "b\n", "[redacted:password]"))),
        ("mcp_x", "mcp_x", Preview("content", "mcp_x", f'{{"run": "{evil}"}}')),
    ):
        asked = dump(approval("1", ApprovalRequest(tool, label, preview, True), ROOT, clean))
        shown = texts(asked) + "".join(new for _, _, new in diffs(asked))
        assert (long if label.endswith(long) else evil) in shown, label
        assert evil not in asked["title"]
        assert asked["title"].endswith(note) == (label not in ("write new.sh", "mcp_x")), label
        assert "\u202e" not in shown and ("\\u202els" in shown) == (label == "write new.sh")
    applied = finished(clean, "write", ToolResult("ok"), Preview("content", "write new.sh", f"{evil}\n"))
    assert "evil" not in str(applied)


def test_a_failing_redactor_withholds_every_text(guard: Guardrails, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: redaction that raises lets the text through, or its error text (which can quote it) is sent.
    def broken(self: object, text: str) -> tuple[str, int]:
        raise ValueError(text)

    monkeypatch.setattr(type(guard.redactor), "redact", broken)
    clean = Clean(guard)
    started = dump(tool_started("1", ToolStarted("c", "read notes", name="read"), clean))
    got = finished(clean, "write", ToolResult("wrote notes"), Preview("content", "write notes", "notes"))
    assert started["title"] == WITHHELD
    assert "notes" not in f"{started}{got}" and WITHHELD in texts(got)
