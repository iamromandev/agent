from __future__ import annotations

import json
from pathlib import Path

from core.engine.mcp.config import (
    ServerConfig,
    load_file,
)


def write(path: Path, content: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


def test_a_server_with_command_args_and_env_is_loaded(tmp_path: Path) -> None:
    path = write(
        tmp_path / "mcp.json",
        {"servers": {"fs-notes": {"command": "uvx", "args": ["notes-mcp"], "env": {"NOTES_DIR": "/n"}}}},
    )
    loaded = load_file(path, "global")
    assert loaded.warnings == []
    assert loaded.servers == [ServerConfig("fs-notes", "uvx", ("notes-mcp",), {"NOTES_DIR": "/n"}, "global")]


def test_a_file_that_is_not_text_gives_a_warning(tmp_path: Path) -> None:
    path = tmp_path / "mcp.json"
    path.write_bytes(b"\xff\xfe\x00")
    loaded = load_file(path, "global")
    assert loaded.servers == []
    assert [w.startswith(f"{path}: ") for w in loaded.warnings] == [True]


def test_a_top_level_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = write(tmp_path / "mcp.json", [1, 2])
    loaded = load_file(path, "global")
    assert loaded.servers == []
    assert loaded.warnings == [f"{path}: top level must be an object"]


def test_servers_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    path = write(tmp_path / "mcp.json", {"servers": ["a"]})
    loaded = load_file(path, "global")
    assert loaded.servers == []
    assert loaded.warnings == [f'{path}: "servers" must be an object']


def test_an_entry_without_command_is_skipped_and_the_valid_one_loads(tmp_path: Path) -> None:
    path = write(tmp_path / "mcp.json", {"servers": {"good": {"command": "x"}, "bad": {"args": []}}})
    loaded = load_file(path, "global")
    assert [s.name for s in loaded.servers] == ["good"]
    assert loaded.warnings == [f'{path}: server "bad": missing "command"']


def test_each_kind_of_bad_entry_gets_its_own_warning(tmp_path: Path) -> None:
    path = write(
        tmp_path / "mcp.json",
        {
            "servers": {
                "notobject": "x",
                "cmd": {"command": 3},
                "emptycmd": {"command": ""},
                "args": {"command": "x", "args": "a b"},
                "arg_item": {"command": "x", "args": ["a", 1]},
                "env": {"command": "x", "env": ["A=1"]},
                "env_value": {"command": "x", "env": {"A": 1}},
                "ok": {"command": "x"},
            }
        },
    )
    loaded = load_file(path, "global")
    assert [s.name for s in loaded.servers] == ["ok"]
    assert loaded.warnings == [
        f'{path}: server "notobject": must be an object',
        f'{path}: server "cmd": "command" must be a string',
        f'{path}: server "emptycmd": "command" must not be empty',
        f'{path}: server "args": "args" must be a list of strings',
        f'{path}: server "arg_item": "args" must be a list of strings',
        f'{path}: server "env": "env" must be an object of strings',
        f'{path}: server "env_value": "env" must be an object of strings',
    ]


def test_a_server_name_in_a_warning_is_escaped(tmp_path: Path) -> None:
    path = write(tmp_path / "mcp.json", {"servers": {"a\x1b[2J\nb": {"args": []}}})

    (warning,) = load_file(path, "project").warnings

    assert warning.isprintable()
    assert 'server "a\\x1b[2J\\x0ab"' in warning


# --- remote entries (R1-R3) ---

import pytest  # noqa: E402
from core.engine.mcp.config import check_url, normalise_url, resolve_headers, shown_url  # noqa: E402
from core.engine.mcp.contract import McpError  # noqa: E402


def load_one(tmp_path: Path, entry: object) -> tuple[list[ServerConfig], list[str]]:
    loaded = load_file(write(tmp_path / "mcp.json", {"servers": {"r": entry}}), "global")
    return loaded.servers, loaded.warnings


def test_a_url_entry_is_a_remote_server_with_http_by_default(tmp_path: Path) -> None:
    servers, warnings = load_one(tmp_path, {"url": "https://x.example/mcp", "headers": {"X-Org": "acme"}})
    assert warnings == []
    assert (servers[0].remote, servers[0].transport, servers[0].url) == (True, "http", "https://x.example/mcp")
    assert dict(servers[0].headers) == {"X-Org": "acme"}


@pytest.mark.parametrize(
    "entry",
    [
        {"url": "https://x.example/", "command": "x"},
        {},
        {"url": "https://x.example/", "transport": "ws"},
        {"url": "https://x.example/", "headers": {"A": 1}},
        {"url": "https://x.example/", "headers": {"X": "${foo}"}},
        {"url": "https://x.example/", "headers": {"Authorization": "Bearer abc"}},
        {"url": "https://x.example/", "headers": {"X-Api-Key": "abc"}},
        {"url": "https://x.example/", "headers": {"Proxy-Authorization": "Basic abc"}},
        {"url": "https://x.example/", "headers": {"X-Auth": "abc"}},
        {"url": "https://x.example/", "headers": {"X-Authorization-Id": "abc"}},
        {"url": "http://example.com/"},
        {"url": "https://u:p@x.example/"},
    ],
)
def test_a_bad_remote_entry_is_skipped_with_a_warning(tmp_path: Path, entry: object) -> None:
    servers, warnings = load_one(tmp_path, entry)
    assert servers == []
    assert len(warnings) == 1


def test_an_env_template_under_an_auth_header_is_accepted(tmp_path: Path) -> None:
    servers, warnings = load_one(
        tmp_path, {"url": "https://x.example/", "transport": "sse", "headers": {"Authorization": "Bearer ${env:TOK}"}}
    )
    assert warnings == []
    assert servers[0].transport == "sse"


def test_headers_are_resolved_from_the_environment() -> None:
    assert resolve_headers({"Authorization": "Bearer ${env:TOK}"}, {"TOK": "s3"}) == {"Authorization": "Bearer s3"}


def test_a_missing_variable_is_a_start_failure() -> None:
    with pytest.raises(McpError, match="missing environment variable TOK"):
        resolve_headers({"Authorization": "${env:TOK}"}, {})


@pytest.mark.parametrize(
    ("url", "refused"),
    [
        ("https://example.com/mcp", False),
        ("http://localhost:8000/mcp", False),
        ("http://127.5.0.1/mcp", False),
        ("http://[::1]:9/mcp", False),
        ("http://example.com/mcp", True),
        ("ftp://localhost/", True),
        ("https://u@example.com/", True),
        ("https:///nohost", True),
    ],
)
def test_check_url_applies_the_address_rule(url: str, refused: bool) -> None:
    assert (check_url(url) is not None) is refused


def test_shown_url_drops_query_fragment_and_user_details() -> None:
    assert shown_url("https://u:p@x.example:8443/mcp?token=abc#f") == "https://x.example:8443/mcp"
    assert "\x1b" not in shown_url("https://x.example/\x1b[31m")


def test_normalise_url_lowercases_and_drops_default_port_query_and_fragment() -> None:
    assert normalise_url("HTTPS://X.Example:443/Mcp/?a=1#f") == "https://x.example/Mcp/"
    assert normalise_url("http://localhost:80/m") == "http://localhost/m"
    assert normalise_url("http://localhost:8080/m") == "http://localhost:8080/m"


@pytest.mark.parametrize("value", ["tok\u2603", "a\r\nX-Evil: 1", "a\nb", "a\x00b"])
def test_a_header_value_that_cannot_be_sent_is_a_clear_error_that_hides_it(value: str) -> None:
    from core.engine.mcp.contract import McpError

    with pytest.raises(McpError, match=r'header "Authorization": .*not valid in an HTTP header') as info:
        resolve_headers({"Authorization": "Bearer ${env:TOK}"}, {"TOK": value})
    assert value not in str(info.value)
