"""`Redactor`: secrets in tool output become `[redacted:<kind>]` (R14, R15); ordinary text stays as it is."""

from __future__ import annotations

from core.engine.guardrails.redact import Redactor

NONE = Redactor({})

GITHUB = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
PEM = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7\nabcdef==\n-----END RSA PRIVATE KEY-----"
















ORDINARY = [
    "commit 4b825dc642cb6eb9a060e54bf8d69288fbee4904",
    "id 123e4567-e89b-12d3-a456-426614174000",
    "sk-short",
    "sk-" + "a" * 19,
    "task-abcdefghijklmnopqrstuvwxyz",
    "risk-assessment-for-the-whole-system",
    "SGVsbG8gd29ybGQsIHRoaXMgaXMganVzdCBiYXNlNjQgdGV4dA==",
    "eyJhbGciOiJIUzI1NiJ9",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0",
    "ghp_tooshort",
    "gh_abcdefghijklmnopqrstuvwxyz0123456789",
    "AKIA1234",
    "AKIAIOSFODNN7EXAMPLEXTRA",
    "xoxb-short",
    "the password policy requires 12 characters",
    "def login(user, password):",
    "password = getpass()",
    "DB_PASSWORD=DB_PASSWORD",
    "password=None password=null password=true password=False",
]


def test_ordinary_text_is_not_touched() -> None:
    for text in ORDINARY:
        assert NONE.redact(text) == (text, 0), text




# --- review fixes -------------------------------------------------------------------------------------------------










# --- second review ------------------------------------------------------------------------------------------------














