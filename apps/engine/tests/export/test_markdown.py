"""`render_markdown`: fences, inert inline text, the redaction note, turn headings. markdown-it-py is not installed in
the engine's environment, so the structure is checked on lines."""

from __future__ import annotations

import re

from src.export.document import ExportCall, ExportDocument, ExportMessage, ImageRef
from src.export.markdown import fenced, render_markdown
from src.usage import ModelUsage


def doc(*messages: ExportMessage, title: str = "T", usage: dict[str, ModelUsage] | None = None) -> ExportDocument:
    return ExportDocument(
        "01AAAAAAAAAAAAAAAAAAAAAAAA", title, "/ws", "2026-12-10T10:00:00Z", "2026-12-10T11:00:00Z",
        ("m",), False, usage or {}, messages, 0,
    )  # fmt: skip


def test_fence_is_longer_than_any_backtick_run_and_the_next_heading_survives() -> None:
    # Bug caught: a tool output with 6 backticks ends its block early and the rest is read as Markdown.
    out = render_markdown(
        doc(
            ExportMessage("user", "q"),
            ExportMessage("assistant", "", tool_calls=(ExportCall("c1", "bash", {"command": "x"}, True),)),
            ExportMessage("tool", "before ``````\n## injected\nafter", tool_call_id="c1", name="bash"),
            ExportMessage("user", "second"),
        )
    )
    lines = out.split("\n")
    opening = next(i for i, line in enumerate(lines) if re.fullmatch(r"`{7,}", line))
    close = next(i for i in range(opening + 1, len(lines)) if lines[i] == lines[opening])
    assert "## injected" in lines[opening + 1 : close]  # inside the fence, so not a heading
    assert any(line == "## Turn 2" for line in lines[close:])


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


def test_control_characters_inside_a_fence_are_written_out_but_tabs_and_newlines_stay() -> None:
    # Bug caught: `cat export.md` lets tool output drive the terminal.
    block = fenced("a\x1b[31mred\x00\tb\nc‮d", "txt")
    assert "\x1b" not in block and "\x00" not in block and "‮" not in block
    assert "\\x1b" in block and "\t" in block and block.startswith("```txt\n")


def test_hook_note_compaction_model_images_and_no_result() -> None:
    # Bug caught: a hook note shows as a prompt; an interrupted call looks answered; images vanish.
    out = render_markdown(
        doc(
            ExportMessage("user", "q", images=(ImageRef("a.png", "png", 214_000),)),
            ExportMessage("assistant", "hi", tool_calls=(ExportCall("c9", "read", {"p": "a"}, False),)),
            ExportMessage("hook_note", "go on"),
            ExportMessage("compaction", "the summary", pruned=1, summarized=2),
            ExportMessage("model", model="fake/m1", window=32768),
        )
    )
    assert "\\[image a\\.png \\(PNG, 209 KB\\)\\]" in out
    assert "**Stop hook note:**" in out
    assert "(no result)" in out
    assert "Compacted: Context compacted: pruned 1 tool output, summarized 2 messages" in out.replace("\\", "")
    assert "the summary" in out
    assert "Model: fake/m1 (window 32768)" in out.replace("\\", "")
    assert out.count("## Turn") == 1  # the hook note is not a turn


def test_results_pair_by_position_when_ids_repeat() -> None:
    # Bug caught: two turns reusing `call_0` show the second result twice and lose the first.
    out = render_markdown(
        doc(
            ExportMessage("user", "q1"),
            ExportMessage("assistant", "", tool_calls=(ExportCall("call_0", "read", {"p": 1}, True),)),
            ExportMessage("tool", "RESULT-ONE", tool_call_id="call_0", name="read"),
            ExportMessage("user", "q2"),
            ExportMessage("assistant", "", tool_calls=(ExportCall("call_0", "read", {"p": 2}, True),)),
            ExportMessage("tool", "RESULT-TWO", tool_call_id="call_0", name="read"),
        )
    )
    assert out.count("RESULT-ONE") == 1 and out.count("RESULT-TWO") == 1
    assert out.index("RESULT-ONE") < out.index("## Turn 2") < out.index("RESULT-TWO")


def test_an_unclosed_fence_in_a_reply_is_closed_and_the_next_turn_is_a_heading() -> None:
    # Bug caught: a reply cut inside a fence swallows the rest of the document as code.
    for opener in ("```py", "~~~~", "````"):
        out = render_markdown(doc(ExportMessage("user", "a"), ExportMessage("assistant", f"{opener}\nx = 1"), ExportMessage("user", "b")))
        lines = out.split("\n")
        start = lines.index(opener)
        closer = lines[start + 1 :].index(opener[0] * len(opener.rstrip("py")))
        assert "x = 1" in lines[start + 1 : start + 1 + closer] and "## Turn 2" in lines[start + 1 + closer :]


def test_a_reply_cannot_forge_headings_turns_or_details_outside_a_fence() -> None:
    # Bug caught: reply text `## Turn 9`, `**You:**` or raw `<details>` becomes real structure.
    reply = "ok\n## Turn 9\n  # h\n**You:**\n<details><summary>x</summary>\n</details>\n```\n## inside\n<details>\n```"
    out = render_markdown(doc(ExportMessage("user", "a"), ExportMessage("assistant", reply)))
    lines = out.split("\n")
    assert [line for line in lines if line.startswith("## ") and line != "## inside"] == ["## Turn 1"]
    assert "\\## Turn 9" in lines and "\\<details><summary>x</summary>" in lines and "\\**You:**" in lines
    assert "## inside" in lines and "<details>" in lines  # inside a fence they stay as they are
