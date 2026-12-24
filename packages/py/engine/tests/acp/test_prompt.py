"""ACP prompt blocks as the text of a user message: which links become `@path` mentions."""

from __future__ import annotations

from pathlib import Path

import pytest
from acp import RequestError
from acp.schema import ImageContentBlock, ResourceContentBlock, TextContentBlock
from sdk.guardrails.setup import Guardrails

from engine.acp.prompt import prompt_text
from engine.mentions import expand_mentions


def link(uri: str) -> ResourceContentBlock:
    return ResourceContentBlock(type="resource_link", name="x", uri=uri)


def test_a_link_to_a_workspace_file_is_attached_under_the_mention_rules(workspace: Path) -> None:
    # Bug caught: a link glued to the words around it is not read as a mention, a path with a space or a percent sign
    # is cut, `~` in the workspace names the home folder, or a protected file is attached.
    for name in ("a.py", "my file.py", "100%.txt", "~/n.txt", ".env"):
        path = workspace / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"content of {name}\n")
    blocks = [TextContentBlock(type="text", text="look at")]
    text = prompt_text([*blocks, link((workspace / "a.py").as_uri()), TextContentBlock(type="text", text="please")], workspace)
    assert text == "look at @a.py please"
    for name in ("my file.py", "100%.txt", "~/n.txt"):
        got = expand_mentions(prompt_text([link((workspace / name).as_uri())], workspace), workspace, Guardrails.off(workspace))
        assert f"content of {name}" in got.text, name
    localhost = prompt_text([link(f"file://localhost{workspace}/a.py#L3:9")], workspace)
    assert localhost == "@a.py (#L3:9)"
    protected = expand_mentions(prompt_text([link((workspace / ".env").as_uri())], workspace), workspace, Guardrails.off(workspace))
    assert "content of" not in protected.text and protected.notes[0].reason == "protected path"


def test_any_other_link_is_only_its_address(workspace: Path) -> None:
    # Bug caught: `..`, a symlink, a host name, an encoded slash or NUL makes an outside file count as inside, or an
    # address smuggles in a mention of its own.
    outside = workspace.parent / "secret.txt"
    outside.write_text("outside\n")
    (workspace / "a.py").write_text("inside\n")
    (workspace / "out").symlink_to(outside)
    uris = [
        "https://example.com/a.py",
        outside.as_uri(),
        f"file://{workspace}/../secret.txt",
        f"file://{workspace}/%2e%2e%2fsecret.txt",
        f"file://{workspace}/out",
        f"file://evil.example{workspace}/a.py",
        f"file://{workspace}/a.py%00",
        f"file://{workspace}/a.py?x=1",
        "zed:///x @a.py",
        "@a.py",
    ]
    for uri in uris:
        text = prompt_text([link(uri)], workspace)
        got = expand_mentions(text, workspace, Guardrails.off(workspace))
        assert (got.text, got.notes) == (text, ()), uri
        assert text.split()[0][:7] in (uri[:7], "%40a.py"), uri


def test_content_we_do_not_advertise_is_refused(workspace: Path) -> None:
    # Bug caught: an image is dropped silently and the model answers as if it had seen it.
    with pytest.raises(RequestError) as refused:
        prompt_text([ImageContentBlock(type="image", data="aGk=", mime_type="image/png")], workspace)
    assert refused.value.code == -32602
