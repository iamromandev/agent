"""`Authorization` / `Proxy-Authorization` credentials (Bearer, Basic, token) are redacted; references and code are not."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from sdk.guardrails import redact as redact_module
from sdk.guardrails.redact import Redactor, adds_placeholder

NONE = Redactor({})
B = "[redacted:bearer-token]"
BA = "[redacted:basic-auth]"

REDACTED = [
    ("Authorization: Bearer abcdef0123456789", f"Authorization: Bearer {B}"),
    ("> authorization: bearer abc.def-ghi_jkl", f"> authorization: bearer {B}"),
    ("-H 'Authorization: token 0123456789abcdef'", f"-H 'Authorization: token {B}'"),
    ('{"Authorization": "Basic dXNlcjpwYXNz"}', f'{{"Authorization": "Basic {BA}"}}'),
    (r'"{\"Authorization\": \"Bearer abcdefgh12\"}"', rf'"{{\"Authorization\": \"Bearer {B}\"}}"'),
    (
        r'"{\\\"Authorization\\\": \\\"Bearer abcdefgh12\\\"}"',
        rf'"{{\\\"Authorization\\\": \\\"Bearer {B}\\\"}}"',
    ),
    ("Proxy-Authorization: Basic dXNlcjpwYXNz", f"Proxy-Authorization: Basic {BA}"),
    ("AUTHORIZATION: BEARER abcdefgh1234", f"AUTHORIZATION: BEARER {B}"),
    ("authorization=TOKEN abcdefgh1234", f"authorization=TOKEN {B}"),
    ("Authorization: basic dXNlcjpwYXNzd29yZA==", f"Authorization: basic {BA}"),
    ("Authorization: Bearer abcdefgh1234, next", f"Authorization: Bearer {B}, next"),
    ('"Authorization": "Bearer ab\\"cdefgh12"', f'"Authorization": "Bearer {B}"'),
    ("Authorization: Bearer abcdefgh1234 Proxy-Authorization: Bearer zyxwvuts9876", f"Authorization: Bearer {B} Proxy-Authorization: Bearer {B}"),
    ("Authorization: BEARER YOUR_token", f"Authorization: BEARER {B}"),
    ("Authorization: Bearer 12345678", f"Authorization: Bearer {B}"),
    # an unquoted credential ends at a backslash, `&` and `|`: the next header is found
    (
        "GET / HTTP/1.1\\r\\nAuthorization: Bearer AAAAAAAA1111\\r\\nProxy-Authorization: Bearer BBBBBBBB2222\\r\\n",
        f"GET / HTTP/1.1\\r\\nAuthorization: Bearer {B}\\r\\nProxy-Authorization: Bearer {B}\\r\\n",
    ),
    ("Authorization: Bearer AAAAAAAA1111\\\"", f"Authorization: Bearer {B}\\\""),
    ("Authorization=Bearer AAAAAAAA1111&Authorization=Bearer BBBBBBBB2222", f"Authorization=Bearer {B}&Authorization=Bearer {B}"),
    ("Authorization: Bearer AAAAAAAA1111|Authorization: Bearer BBBBBBBB2222", f"Authorization: Bearer {B}|Authorization: Bearer {B}"),
    # other shapes of the same header
    ("map[Authorization:[Bearer AAAAAAAA1111]]", f"map[Authorization:[Bearer {B}]]"),
    ("{'Authorization': b'Bearer AAAAAAAA1111'}", f"{{'Authorization': b'Bearer {B}'}}"),
    ("[(b'authorization', b'Bearer AAAAAAAA1111')]", f"[(b'authorization', b'Bearer {B}')]"),
    ('req.setHeader("Authorization", "Bearer AAAAAAAA1111")', f'req.setHeader("Authorization", "Bearer {B}")'),
    ('"Authorization" => "Bearer AAAAAAAA1111"', f'"Authorization" => "Bearer {B}"'),
    ('Authorization: Bearer "abcdefghijkl"', f'Authorization: Bearer "{B}"'),
    ("Authorization: Bearer 'abcdefghijkl'", f"Authorization: Bearer '{B}'"),
    ("Authorization: Bearer AAAAAAAA1111\r\nHost: x", f"Authorization: Bearer {B}\r\nHost: x"),
    ("Authorization:\tBearer\tAAAAAAAA1111", f"Authorization:\tBearer\t{B}"),
    ("{'Authorization': 'Bearer AAAAAAAA1111'}", f"{{'Authorization': 'Bearer {B}'}}"),
    ("Authorization: Bearer 0123456789ABCDEF", f"Authorization: Bearer {B}"),
    ("Authorization: Bearer JBSWY3DPEHPK3PXP", f"Authorization: Bearer {B}"),
    ("Authorization: Bearer ABCD-EFGH-IJKL-MNOP", f"Authorization: Bearer {B}"),
    ("Authorization: Bearer Abcdef12-Ghijkl34", f"Authorization: Bearer {B}"),
]


@pytest.mark.parametrize(("text", "expected"), REDACTED)
def test_credential_is_replaced(text: str, expected: str) -> None:
    out, count = NONE.redact(text)
    assert out == expected
    assert count == text.lower().count("authorization")


UNCHANGED = [
    "Authorization: Bearer $TOKEN",
    "Bearer ${API_TOKEN}",
    "Authorization: Bearer ${API_TOKEN}",
    "Authorization: Bearer $(cat token.txt)",
    "Authorization: Bearer <token>",
    "Authorization: Bearer YOUR_TOKEN",
    "Authorization: Bearer API_TOKEN",
    '{"Authorization": f"Bearer {token}"}',
    '"Authorization": "Bearer " + token',
    "Authorization: Bearer abc",
    'Authorization: Digest username="x"',
    "Authorization header with a Bearer token",
    "Authorization: Bearer\nabcdefgh12345678",
    "Authorization: Bearer %(token)s",
    "Authorization: Bearer [redacted:github-token]",
    "Authorization: Bearer (abcdefghij)",
    'headers = {"Authorization": "Bearer %s" % token}',
    "Authorization, Bearer abcdefghijkl",
    "Authorization: Bearer YOUR-TOKEN-HERE",
    "Authorization: Bearer OAUTH-TOKEN",
    "Authorization: Bearer your_token_here",
    "Authorization: Bearer my-secret-key",
    "Authorization: Bearer xxxxxxxxxxxxxxxx",
    "Authorization: Bearer ****************",
    'headers = {"Authorization": "Bearer #{token}"}',
    'let h = ["Authorization": "Bearer \\(token)"]',
    'Authorization: Bearer "$TOKEN"',
    "export H='Authorization: Bearer '$TOKEN",
    'req.setHeader("Authorization", "Bearer " + token)',
    '"Authorization" => "Bearer #{token_value}"',
    '"Authorization: Bearer "+tokenvalue+"',
]


def test_references_and_code_are_left_alone() -> None:
    changed = [text for text in UNCHANGED if NONE.redact(text) != (text, 0)]
    assert not changed, changed


CORPUS = [
    "headers = {'Authorization': 'Bearer ' + token}",
    'req.headers.set("Authorization", `Bearer ${token}`);',
    'fetch(url, { headers: { Authorization: "Bearer " + token } })',
    'curl -H "Authorization: Bearer $API_TOKEN" https://api.example.com',
    "curl -H 'Authorization: Basic <base64>' https://x",
    "Send an Authorization: Bearer <token> header with every request.",
    "The Authorization header carries the scheme, e.g. Bearer or Basic, then the credential.",
    "Proxy-Authorization: Basic is rarely used.",
    'auth = f"Authorization: Bearer {self.token}"',
    "export AUTH_HEADER=\"Authorization: token $GITHUB_TOKEN\"",
]


def test_ordinary_code_and_prose_pass_through() -> None:
    changed = [text for text in CORPUS if NONE.redact(text) != (text, 0)]
    assert not changed, changed


def test_auth_pass_changes_nothing_in_the_repository_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the new pass redacts documentation (placeholders, examples) in the repository's own docs.
    root = Path(__file__).resolve().parents[5]
    docs = [root / "AGENTS.md", root / "README.md", *sorted((root / "docs").glob("*.md"))]
    text = "\n".join(p.read_text(encoding="utf-8") for p in docs)
    assert "## Security" in text  # the docs were really read, not an empty corpus
    with_pass = NONE.redact(text)
    monkeypatch.setattr(redact_module, "_PASSES", tuple(p for p in redact_module._PASSES if p.hint != "authorization"))
    assert NONE.redact(text) == with_pass


@pytest.mark.parametrize(
    ("credential", "kind"),
    [
        ("ghp_abcdefghijklmnopqrstuvwxyz0123456789", "github-token"),
        ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk", "jwt"),
    ],
)
def test_earlier_pass_placeholder_wins(credential: str, kind: str) -> None:
    out, count = NONE.redact(f"Authorization: Bearer {credential}")
    assert out == f"Authorization: Bearer [redacted:{kind}]"
    assert count == 1


def test_env_value_is_a_bearer_token_placeholder_not_nested() -> None:
    value = "abcdefgh12345678"
    out, _ = Redactor({"MY_VAR": value}).redact(f"Authorization: Bearer {value}")
    assert out == f"Authorization: Bearer {B}"


def test_redacting_twice_changes_nothing() -> None:
    changed = []
    for text, _ in REDACTED:
        once, _count = NONE.redact(text)
        if NONE.redact(once) != (once, 0):
            changed.append(text)
    assert not changed, changed


def test_adds_placeholder_refuses_new_auth_placeholders() -> None:
    assert adds_placeholder("", f"Authorization: Bearer {B}")
    assert adds_placeholder("x", f"Authorization: Basic {BA}")
    assert not adds_placeholder(f"Bearer {B}", f"Bearer {B} more")


def _seconds(text: str) -> float:
    # CPU time, not a wall clock: see `_seconds` in test_redact_more.py.
    start = time.process_time()
    NONE.redact(text)
    return time.process_time() - start


ADVERSARIAL = [
    "Authorization: Bearer " * 50_000,
    "authorization:" * 80_000,
    '\\\\\\"Authorization\\\\\\": ' * 30_000,
    'Authorization: "Bearer ' + "a" * 1_000_000,
    "Authorization: Bearer " + "x" * 1_000_000,
]


@pytest.mark.parametrize("text", ADVERSARIAL, ids=range(len(ADVERSARIAL)))
def test_adversarial_input_is_linear(text: str) -> None:
    small = min(_seconds(text) for _ in range(2))
    assert small < 0.5, small
    big = min(_seconds(text * 2) for _ in range(2))
    assert big < 0.5 + 2.5 * small, (small, big)


PASSWORDS = [
    # `&` stays inside: a password may hold one, so the rest of a query is hidden too rather than a tail leaking.
    ("password=abc12345&user=x", "password=[redacted:password]"),
    ("password=ab&cdefghij", "password=[redacted:password]"),
    ("password=abc12345\\r\\nuser=x", "password=[redacted:password]\\r\\nuser=x"),
    ("password=abc12345\\\"", 'password=[redacted:password]\\"'),
    ("password=ab|cd12345", "password=[redacted:password]"),
]


@pytest.mark.parametrize(("text", "expected"), PASSWORDS)
def test_bare_password_ends_at_backslash_only(text: str, expected: str) -> None:
    # Bug caught: a bare password reads through an escaped line end (`\\r\\n`, `\\"` in a repr); one holding `&` leaked its tail.
    assert NONE.redact(text)[0] == expected


def test_password_pass_then_env_pass_is_idempotent() -> None:
    # Bug caught: the env pass rewrites a `name(` call into `name[redacted:env:X](`, which the second run then sees
    # as a password value.
    redactor = Redactor({"X_SECRET": "zzzzzzzz1234"})
    once, _ = redactor.redact(',\\\\password=authorizationzzzzzzzz1234("')
    assert redactor.redact(once) == (once, 0)
