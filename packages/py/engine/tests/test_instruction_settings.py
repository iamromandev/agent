"""The `instructions` settings key: parsing its entries and reading them from both settings files (spec R3, R7, AC6)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
import pytest
from sdk.guardrails.setup import prepare as prepare_guard

from engine.instruction_settings import Entry, InstructionSources, parse_entries
from engine.instructions import load_instructions


@pytest.mark.parametrize(
    ("data", "entries", "warnings"),
    [
        ({}, [], []),
        ({"instructions": "x"}, [], ["instructions must be a list of strings"]),
        (
            {"instructions": [1, "http://a", "", "ftp://h/x", "https://", "ok.md"]},
            [Entry("project", "file", "ok.md")],
            [
                'instructions: 1 is not a file, glob or https URL',
                'instructions: "http://a" is not a file, glob or https URL',
                'instructions: "" is not a file, glob or https URL',
                'instructions: "ftp://h/x" is not a file, glob or https URL',
                'instructions: "https://" is not a file, glob or https URL',
            ],
        ),
        (
            {"instructions": ["docs/a.md", "rules/*.md", "HTTPS://Example.com/r.md", "a\x1b.md"]},
            [
                Entry("project", "file", "docs/a.md"),
                Entry("project", "glob", "rules/*.md"),
                Entry("project", "url", "https://Example.com/r.md"),
                Entry("project", "file", "a\x1b.md"),
            ],
            [],
        ),
        (
            {"instructions": ["a\x00b.md", "~\x00/x", "a\x00*.md"]},
            [],
            [
                'instructions: "a\\x00b.md" is not a file, glob or https URL',
                'instructions: "~\\x00/x" is not a file, glob or https URL',
                'instructions: "a\\x00*.md" is not a file, glob or https URL',
            ],
        ),
    ],
    ids=["no key", "not a list", "bad items", "good items", "NUL bytes"],
)
def test_parse_entries_keeps_the_good_and_warns_once_per_bad_value(
    data: dict[str, object], entries: list[Entry], warnings: list[str]
) -> None:
    assert parse_entries(data, "project") == (entries, warnings)


@pytest.mark.parametrize("project_is_symlink", [False, True], ids=["plain", "symlinked project file"])
def test_entries_read_global_then_project_and_refuse_a_project_symlink(tmp_path: Path, project_is_symlink: bool) -> None:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    glob = tmp_path / "cfg" / "settings.json"
    glob.parent.mkdir()
    glob.write_text(json.dumps({"instructions": ["g.md"]}))
    target = tmp_path / "elsewhere.json" if project_is_symlink else ws / ".agent" / "settings.json"
    target.write_text(json.dumps({"instructions": ["p.md"]}))
    if project_is_symlink:
        (ws / ".agent" / "settings.json").symlink_to(target)
    entries, _ = InstructionSources(global_settings=glob, project_settings=ws / ".agent" / "settings.json").entries()
    assert entries == [Entry("global", "file", "g.md")] + ([] if project_is_symlink else [Entry("project", "file", "p.md")])


def test_a_symlinked_global_settings_file_is_followed(tmp_path: Path) -> None:
    real = tmp_path / "dotfiles.json"
    real.write_text(json.dumps({"instructions": ["g.md"]}))
    glob = tmp_path / "cfg" / "settings.json"
    glob.parent.mkdir()
    glob.symlink_to(real)
    entries, _ = InstructionSources(global_settings=glob, project_settings=tmp_path / "none.json").entries()
    assert entries == [Entry("global", "file", "g.md")]


def test_entries_ignore_a_settings_file_that_does_not_parse(tmp_path: Path) -> None:
    glob = tmp_path / "settings.json"
    glob.write_text("{nope")
    sources = InstructionSources(global_settings=glob, project_settings=tmp_path / ".agent" / "settings.json")
    assert sources.entries() == ([], [])


# --- URLs: fetched once per session, project ones only under trust, redacted (spec R12-R19, AC9, AC10, AC12, AC13) ---

GITHUB = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
URL = "https://x.test/rules.md"


def _redact(text: str) -> str:
    return prepare_guard(Path.cwd(), None, None, {}, home=Path.cwd()).redactor.redact(text)[0]


def _served(calls: list[str], body: str = "rules text", status: int = 200, kind: str = "text/plain") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status, content=body, headers=[(b"content-type", kind.encode())])

    return httpx.MockTransport(handler)


def _with_urls(
    tmp_path: Path, transport: httpx.MockTransport, *, glob: Sequence[str] = (), project: Sequence[str] = (), ok: Callable[[], bool] = lambda: False
) -> InstructionSources:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cfg").mkdir(exist_ok=True)
    (tmp_path / "cfg" / "settings.json").write_text(json.dumps({"instructions": list(glob)}))
    (ws / ".agent" / "settings.json").write_text(json.dumps({"instructions": list(project)}))
    return InstructionSources(
        global_settings=tmp_path / "cfg" / "settings.json", project_settings=ws / ".agent" / "settings.json", project_ok=ok, transport=transport
    )


async def test_a_global_url_is_fetched_once_for_the_session_redacted_and_labelled_with_its_redacted_url(tmp_path: Path) -> None:
    # Bug caught: a refetch every turn, a duplicate entry fetched twice, or a token (or URL password) reaching the prompt.
    calls: list[str] = []
    secret_url = "https://u:hunter2@x.test/rules.md"
    sources = _with_urls(tmp_path, _served(calls, f"key {GITHUB}"), glob=[secret_url, secret_url])
    warnings: list[str] = []
    for _ in range(2):
        await sources.fetch_pending(warnings.append, _redact)
    loaded = load_instructions(tmp_path / "ws", None, sources=sources)
    assert len(calls) == 1 and warnings == []
    assert [f.label for f in loaded.files] == ["https://u:[redacted:url-password]@x.test/rules.md"]
    assert "[redacted:github-token]" in loaded.text and GITHUB not in loaded.text and "hunter2" not in loaded.text


@pytest.mark.parametrize(
    ("status", "redact", "warning", "kind"),
    [
        (500, _redact, f"instructions {URL} could not be fetched (HTTP 500)", "text/plain"),
        (200, lambda text: text if text == URL else "", f"instructions {URL} was withheld (redaction failed)", "text/plain"),
        (200, _redact, f"instructions {URL} could not be fetched (not text (application/\\u202eevil))", "application/\u202eevil"),
    ],
    ids=["500", "redaction fails closed", "content type escaped"],
)
async def test_a_failed_fetch_warns_once_is_not_retried_and_adds_nothing(
    tmp_path: Path, status: int, redact: Callable[[str], str], warning: str, kind: str
) -> None:
    # Bug caught: a failure retried every turn (a warning each time), an unredacted body used when redaction fails, or
    # a server's Content-Type (bidi marks, escapes) written raw into the warning.
    calls: list[str] = []
    sources = _with_urls(tmp_path, _served(calls, status=status, kind=kind), glob=[URL])
    warnings: list[str] = []
    for _ in range(2):
        await sources.fetch_pending(warnings.append, redact)
    assert warnings == [warning]
    assert len(calls) == 1
    assert load_instructions(tmp_path / "ws", None, sources=sources).files == ()


async def test_a_project_url_waits_for_trust_and_is_listed_for_the_prompt_until_then(tmp_path: Path) -> None:
    # Bug caught: a project URL fetched before the user trusted the project (the trust gate).
    calls: list[str] = []
    trusted = {"yes": False}
    sources = _with_urls(tmp_path, _served(calls), project=[URL], ok=lambda: trusted["yes"])
    await sources.fetch_pending(lambda m: None, _redact)
    assert calls == [] and sources.project_urls() == [URL]
    assert load_instructions(tmp_path / "ws", None, sources=sources).files == ()
    trusted["yes"] = True  # accepted mid-session: the next turn's fetch picks it up
    await sources.fetch_pending(lambda m: None, _redact)
    assert len(calls) == 1 and sources.project_urls() == []
    assert [f.label for f in load_instructions(tmp_path / "ws", None, sources=sources).files] == [URL]


async def test_dropping_project_urls_removes_their_text_and_nothing_is_fetched_again_until_a_reset(tmp_path: Path) -> None:
    # Bug caught: project URL text surviving a config-watch revoke (R19), or being refetched in the same session.
    calls: list[str] = []
    sources = _with_urls(tmp_path, _served(calls), glob=["https://g.test/g.md"], project=[URL], ok=lambda: True)
    await sources.fetch_pending(lambda m: None, _redact)
    assert len(calls) == 2
    assert sources.drop_project() is True
    await sources.fetch_pending(lambda m: None, _redact)
    labels = [f.label for f in load_instructions(tmp_path / "ws", None, sources=sources).files]
    assert len(calls) == 2 and labels == ["https://g.test/g.md"] and sources.project_urls() == []
    sources.reset()
    await sources.fetch_pending(lambda m: None, _redact)
    assert len(calls) == 4  # /new fetches everything again


async def test_a_project_url_text_is_not_used_once_the_trust_is_gone_even_without_a_drop(tmp_path: Path) -> None:
    # Bug caught: kept project text still reaching the prompt after a revoke that did not call `drop_project`.
    trusted = {"yes": True}
    sources = _with_urls(tmp_path, _served([]), project=[URL], ok=lambda: trusted["yes"])
    await sources.fetch_pending(lambda m: None, _redact)
    assert len(load_instructions(tmp_path / "ws", None, sources=sources).files) == 1
    trusted["yes"] = False
    assert load_instructions(tmp_path / "ws", None, sources=sources).files == ()


async def test_a_project_url_is_not_kept_when_the_trust_goes_during_its_fetch(tmp_path: Path) -> None:
    # Bug caught: text fetched for a project that was revoked while the request ran being kept.
    trusted = {"yes": True}
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        trusted["yes"] = False  # the config watch fires while the request is out
        return httpx.Response(200, content="late", headers={"content-type": "text/plain"})

    sources = _with_urls(tmp_path, httpx.MockTransport(handler), project=[URL], ok=lambda: trusted["yes"])
    await sources.fetch_pending(lambda m: None, _redact)
    trusted["yes"] = True
    assert sources.fetched(URL) is None and len(calls) == 1


async def test_at_most_ten_urls_are_fetched_and_the_skipped_ones_are_one_warning(tmp_path: Path) -> None:
    # Bug caught: a settings file with many URLs holding every turn's start for 5 s each (no cap), or a warning per URL.
    calls: list[str] = []
    urls = [f"https://x.test/{n}.md" for n in range(13)]
    sources = _with_urls(tmp_path, _served(calls), glob=urls)
    warnings: list[str] = []
    for _ in range(2):
        await sources.fetch_pending(warnings.append, _redact)
    assert sorted(calls) == sorted(urls[:10])
    assert len(warnings) == 1 and "3 " in warnings[0] and "not fetched" in warnings[0]
