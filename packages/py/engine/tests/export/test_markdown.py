"""`render_markdown`: fences, inert inline text, the redaction note, turn headings. markdown-it-py is not installed in
the engine's environment, so the structure is checked on lines."""

from __future__ import annotations

from engine.export.document import ExportDocument, ExportMessage
from engine.export.markdown import render_markdown
from engine.usage import ModelUsage


def doc(*messages: ExportMessage, title: str = "T", usage: dict[str, ModelUsage] | None = None) -> ExportDocument:
    return ExportDocument(
        "01AAAAAAAAAAAAAAAAAAAAAAAA", title, "/ws", "2026-12-10T10:00:00Z", "2026-12-10T11:00:00Z",
        ("m",), False, usage or {}, messages, 0,
    )  # fmt: skip


def test_the_redaction_note_is_in_the_first_ten_lines_and_turns_are_numbered() -> None:
    # Bug caught: R8 note buried below the conversation; turn counter wrong.
    out = render_markdown(doc(ExportMessage("user", "a"), ExportMessage("assistant", "b"), ExportMessage("user", "c")))
    lines = out.split("\n")
    assert any("best-effort" in line for line in lines[:10])
    assert [line for line in lines if line.startswith("## ")] == ["## Turn 1", "## Turn 2"]


def test_a_hostile_title_is_shown_literally() -> None:
    # Bug caught: a title makes a link, live HTML or hidden bidi text in the header.
    out = render_markdown(doc(ExportMessage("user", "q"), title="[x](http://evil) <img src=x> a‮b"))
    heading = out.split("\n")[0]
    assert "‮" not in out
    assert "\\[x\\]\\(http://evil\\)" in heading and "\\<img src=x\\>" in heading
    assert "\\u202e" in heading


def test_hostile_model_and_usage_names_in_the_header_are_inert() -> None:
    # Bug caught: a model name from a record starts live HTML or a link in the header list.
    usage = {"<b>x</b>[l](http://e)": ModelUsage(calls=1, input_tokens=1, output_tokens=1)}
    out = render_markdown(doc(ExportMessage("user", "q"), usage=usage))
    header = "\n".join(out.split("\n")[:14])
    assert "<b>" not in header and "[l](" not in header
    assert "\\<b\\>x\\<" in header


def test_a_reply_cannot_forge_headings_turns_or_details_outside_a_fence() -> None:
    # Bug caught: reply text `## Turn 9`, `**You:**` or raw `<details>` becomes real structure.
    reply = "ok\n## Turn 9\n  # h\n**You:**\n<details><summary>x</summary>\n</details>\n```\n## inside\n<details>\n```"
    out = render_markdown(doc(ExportMessage("user", "a"), ExportMessage("assistant", reply)))
    lines = out.split("\n")
    assert [line for line in lines if line.startswith("## ") and line != "## inside"] == ["## Turn 1"]
    assert "\\## Turn 9" in lines and "\\<details><summary>x</summary>" in lines and "\\**You:**" in lines
    assert "## inside" in lines and "<details>" in lines  # inside a fence they stay as they are
