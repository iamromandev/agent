"""URL passwords and secret parameters are redacted; references, code, templates and prose are not."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import pytest

from sdk.guardrails import redact as redact_module
from sdk.guardrails.redact import Redactor

NONE = Redactor({})
U = "[redacted:url-password]"
P = "[redacted:secret-param]"
A = "[redacted:api-key]"
C = "[redacted:cookie]"

URL_REDACTED = [
    ("postgres://app:s3cret@db.internal:5432/app", f"postgres://app:{U}@db.internal:5432/app"),
    ("redis://:abcdefgh12345678@localhost:6379/0", f"redis://:{U}@localhost:6379/0"),
    (
        "git clone https://oauth2:abcdefgh12345678@gitlab.com/o/r.git",
        f"git clone https://oauth2:{U}@gitlab.com/o/r.git",
    ),
    ("mongodb+srv://u:p%40ss@c0.example.net/db", f"mongodb+srv://u:{U}@c0.example.net/db"),
    ("https://u:p@ss@host/x", f"https://u:{U}@host/x"),
    ("amqp://guest:guest@localhost", f"amqp://guest:{U}@localhost"),
    ("a://u:p:q@h", f"a://u:{U}@h"),
    ("DATABASE_URL=postgres://app:s3cret@db/app and redis://:xyz@r", f"DATABASE_URL=postgres://app:{U}@db/app and redis://:{U}@r"),
    ("https://u:%40bc@host", f"https://u:{U}@host"),
    ("https://u:p@h", f"https://u:{U}@h"),
    ("https://u:7@h", f"https://u:{U}@h"),
]

URL_UNCHANGED = [
    "https://example.com:8080/a@b",
    "http://[::1]:8080/x@y",
    "git@github.com:owner/repo.git",
    "ssh://git@github.com:22/o/r",
    "https://user@host/x",
    "mailto:me@example.com",
    "postgres://user:password@host/db",
    "https://user:<password>@host",
    "postgres://app:$DB_PASS@db",
    "postgres://app:${DB_PASS}@db",
    'f"postgres://{user}:{password}@{host}"',
    "mysql://root:****@db",
    "http://localhost:3000 and me@x.com",
    "postgres://app:YOUR_PASSWORD@db",
    "postgres://app:%(pw)s@db",
    "postgres://app:%s@db",
    "https://u:@host",
    "https://host:8080/x?a=b@c",
    "://u:p@h",
    "http://u:*@h",
    "http://u:x@h",
    "http://u:X@h",
    "http://u:-@h",
    "http://u:•@h",
]


@pytest.mark.parametrize(("text", "expected"), URL_REDACTED)
def test_url_password_is_redacted(text: str, expected: str) -> None:
    # Bug caught: a connection string or clone URL reaches the model with its password.
    out, count = NONE.redact(text)
    assert out == expected
    assert count == expected.count(U)


def test_url_without_password_is_unchanged() -> None:
    # Bug caught: an URL with a port, a user only, a template or a placeholder word is masked.
    changed = [text for text in URL_UNCHANGED if NONE.redact(text) != (text, 0)]
    assert not changed, changed


PARAM_REDACTED = [
    ("GET /cb?access_token=abcdefgh12345678&state=1", f"GET /cb?access_token={P}&state=1"),
    ("https://api.x.com/v1?api_key=abcdefgh12345678", f"https://api.x.com/v1?api_key={P}"),
    ("STRIPE_API_KEY=abcdefgh12345678", f"STRIPE_API_KEY={P}"),
    ('{"clientSecret": "abcdefghijklmnop"}', f'{{"clientSecret": "{P}"}}'),
    ("client_secret: abcdefgh12345678", f"client_secret: {P}"),
    ("a=1&access_token=abcdefgh12345678&b=2", f"a=1&access_token={P}&b=2"),
    (r'"{\"api_key\": \"abcdefgh12345678\"}"', rf'"{{\"api_key\": \"{P}\"}}"'),
    ('("api_key", "abcdefgh12345678")', f'("api_key", "{P}")'),
    ("githubAccessToken=abcdefgh12345678", f"githubAccessToken={P}"),
    ("api_key=abcdefgh12345678 api_key=zyxwvuts87654321", f"api_key={P} api_key={P}"),
    ("api_key=sk_live_51HxAbC9dEfGhI", f"api_key={P}"),
    ("api_key=a1b2c3d4e5f6a7b8", f"api_key={P}"),
    ("api_key=abc123def456ghi7", f"api_key={P}"),
    ("api_key=abcdefgh_12345678", f"api_key={P}"),
    ("\u5bc6\u94a5api_key=abcdefgh12345678", f"\u5bc6\u94a5api_key={P}"),
    ("\u0130\u0130\u0130 api_key=abcdefgh12345678", f"\u0130\u0130\u0130 api_key={P}"),  # lower() changes the length
    ("stra\u00dfe api_key=abcdefgh12345678", f"stra\u00dfe api_key={P}"),
    ('setHeader("api_key", "abcdefgh12345678")', f'setHeader("api_key", "{P}")'),
]

PARAM_UNCHANGED = [
    "${API_KEY:-defaultvalue}",  # a shell default expansion is a reference
    "${ACCESS_TOKEN:=abcdefgh12345678}",
    "Client(api_key=settings.api_key)",
    "api_key=api_key",
    "api_key: str",
    "client_secret=None",
    'access_token = response.json()["access_token"]',
    'api_key = os.environ["API_KEY"]',
    "apiKey: config.apiKey,",
    "?api_key=YOUR_API_KEY",
    "access_token=$TOKEN",
    "access_token=<token>",
    "api_key=short1",
    "api_key_id=abcdefgh12345678",
    "access_token_url=https://example.com/oauth/token",
    "client_secret_file=abcdefgh12345678",
    "sort_key=created_at_desc1",
    "next_page_token=abcdefgh12345678",
    "csrf_token=abcdefgh12345678",
    "android_token=abcdefgh12345678",
    'print("access_token: " + token_value_1)',
    "access_token=%(token)s1234",
    "api_key=",
    "api_key=your_api_key_here",
    "api_key=[abcdefgh12345678]",
    "api_key=get_token(1234)",
    'Field(alias="api_key", description="the api key to use")',
    "parser.add_argument('--api-key', default=os.environ.get('API_KEY'))",
    'SENSITIVE_KEYS = ("api_key", "client_secret", "password")',
    '["access_token", "refresh_token", "id_token"]',
    'os.environ.pop("API_KEY", "default_value_xxxxx")',
    "client_secret: client_secret_value_123",
    "api_key = API_KEY_1",
    "client_secret=client_secret_1",
    "token=data.token2",
    "apiKey: process.env.API_KEY!,",
    "apiKey: config?.apiKey,",
]


@pytest.mark.parametrize(("text", "expected"), PARAM_REDACTED)
def test_secret_parameter_is_redacted(text: str, expected: str) -> None:
    # Bug caught: a token or key in a query, env line, JSON or YAML reaches the model.
    out, count = NONE.redact(text)
    assert out == expected
    assert count == expected.count(P)


def test_parameter_that_is_code_or_not_listed_is_unchanged() -> None:
    # Bug caught: code reading a key, a template, a longer key or an unlisted name is masked.
    changed = [text for text in PARAM_UNCHANGED if NONE.redact(text) != (text, 0)]
    assert not changed, changed


NAMES = [
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "private_token",
    "api_key",
    "apikey",
    "api_secret",
    "client_secret",
    "secret_key",
]


def _spellings(name: str) -> list[str]:
    words = name.split("_")
    camel = words[0] + "".join(word.title() for word in words[1:])
    return [name, name.upper(), "-".join(words), camel, "".join(words)]


@pytest.mark.parametrize("name", NAMES)
def test_every_listed_name_matches_in_every_spelling(name: str) -> None:
    # Bug caught: one spelling (camelCase, hyphenated, joined, or as the end of a longer key) slips through.
    missed = []
    for spelling in _spellings(name):
        for prefix in ("", "x.", "GITHUB_", "my-"):
            key = f"{prefix}{spelling}"
            kind = A if key.lower() in ("api-key", "private-token") else P  # a whole key that is a listed header
            if NONE.redact(f"{key}=abcdefgh12345678") != (f"{key}={kind}", 1):
                missed.append(key)
    assert not missed, missed


def test_camel_case_boundary_after_lower_case_letter() -> None:
    # Bug caught: a name that ends a camelCase key is missed, or one inside a word (`androidToken`... `myapikey`) is hit.
    assert NONE.redact("stripeApiKey=abcdefgh12345678") == (f"stripeApiKey={P}", 1)
    assert NONE.redact("myapikey=abcdefgh12345678") == ("myapikey=abcdefgh12345678", 0)


HEADER_NAMES = ["X-Api-Key", "Api-Key", "X-Auth-Token", "X-Access-Token", "X-Api-Token", "Private-Token"]

HEADER_REDACTED = [
    ("X-Api-Key: abcdefgh12345678", f"X-Api-Key: {A}"),
    ("{'x-api-key': 'abcdefgh12345678'}", f"{{'x-api-key': '{A}'}}"),
    ("PRIVATE-TOKEN: abcdefgh12345678", f"PRIVATE-TOKEN: {A}"),
    ("map[X-Api-Key:[abcdefgh12345678]]", f"map[X-Api-Key:[{A}]]"),
    ("> x-api-key: abcdefgh12345678\r\n", f"> x-api-key: {A}\r\n"),
    ('("X-Api-Key", "abcdefgh12345678")', f'("X-Api-Key", "{A}")'),
    (r'{\"x-auth-token\": \"abcdefgh12345678\"}', rf'{{\"x-auth-token\": \"{A}\"}}'),
    ("X-Goog-Api-Key: abcdefgh12345678", f"X-Goog-Api-Key: {P}"),  # ends in a listed name, not a listed header
    ("x_api_key=abcdefgh12345678", f"x_api_key={P}"),
    ("api-key=abcdefgh12345678&b=1", f"api-key={A}&b=1"),
    ("X-Api-Key: sk-" + "a" * 24, "X-Api-Key: [redacted:openai-key]"),
    ("X-Api-Key: eyJhbGciOi.eyJzdWIiOiIx.c2ln", "X-Api-Key: [redacted:jwt]"),
    ("Host: x\\r\\nX-Api-Token: abcdefgh12345678", f"Host: x\\r\\nX-Api-Token: {A}"),  # a literal `\\r\\n` in a repr
    ("Host: x\\nx-api-key: abcdefgh12345678", f"Host: x\\nx-api-key: {A}"),
    ("\\tprivate-token: abcdefgh12345678", f"\\tprivate-token: {A}"),
    ("X-Api-Key: Bearer abcdefgh12345678", f"X-Api-Key: Bearer {A}"),
    ("headers['X-Api-Key'] = 'abcdefgh12345678'", f"headers['X-Api-Key'] = '{A}'"),
    ('headers["Authorization"] = "Bearer abcdefgh12345678"', 'headers["Authorization"] = "Bearer [redacted:bearer-token]"'),
    ('{"name": "X-Api-Key", "value": "abcdefgh12345678"}', f'{{"name": "X-Api-Key", "value": "{A}"}}'),
    (
        '{"name": "Authorization", "value": "Bearer abcdefgh12345678"}',
        '{"name": "Authorization", "value": "Bearer [redacted:bearer-token]"}',
    ),
    (r'{\"name\": \"x-api-key\", \"value\": \"abcdefgh12345678\"}', rf'{{\"name\": \"x-api-key\", \"value\": \"{A}\"}}'),
]
HEADER_UNCHANGED = [
    "X-Api-Key: $API_KEY",
    '"X-Api-Key": f"{key}"',
    "X-Api-Key: YOUR_API_KEY",
    "X-Api-Key: short1",
    "X-Api-Key: settings.api_key",
    "X-Api-Key: <key>",
    "api_token=abcdefgh12345678",  # `x-api-token` is a header; `api_token` is not a listed parameter
    "my-api-token: abcdefgh12345678",
    "X-Api-Key: [redacted:api-key]",
    "X-Api-Key: Bearer short1",
    '{"name": "X-Api-Key", "value": "short1"}',
    '{"name": "Accept", "value": "abcdefgh12345678"}',
]


def test_api_key_header_is_redacted_with_its_own_kind() -> None:
    # Bug caught: a header value keeps the `secret-param` kind or is missed in one spelling, quoting or Go's map form.
    failures = []
    for text, expected in HEADER_REDACTED:
        out, count = NONE.redact(text)
        if out != expected or count != 1:
            failures.append((text, out, count))
    for name in HEADER_NAMES:
        for spelling in (name, name.lower(), name.upper()):
            text = f"{spelling}: abcdefgh12345678"
            if NONE.redact(text) != (f"{spelling}: {A}", 1):
                failures.append(text)
    assert not failures, failures


def test_api_key_header_that_is_code_or_a_placeholder_is_unchanged() -> None:
    # Bug caught: a header built from a variable, a template or a placeholder is masked.
    changed = [text for text in HEADER_UNCHANGED if NONE.redact(text) != (text, 0)]
    assert not changed, changed


COOKIE_REDACTED = [
    (
        "Cookie: session=abcdefgh12345678; theme=dark; csrf=zyxwvuts87654321",
        f"Cookie: session={C}; theme=dark; csrf={C}",
        2,
    ),
    (
        "Set-Cookie: sid=abcdefgh12345678; Path=/; Expires=Wed, 21 Oct 2026 07:28:00 GMT; HttpOnly",
        f"Set-Cookie: sid={C}; Path=/; Expires=Wed, 21 Oct 2026 07:28:00 GMT; HttpOnly",
        1,
    ),
    ('{"Cookie": "sid=abcdefgh12345678"}', f'{{"Cookie": "sid={C}"}}', 1),
    ("Cookie: a=abcdefgh12345678\\r\\nHost: x", f"Cookie: a={C}\\r\\nHost: x", 1),
    ('Cookie: sid="abcdefgh12345678"', f'Cookie: sid="{C}"', 1),
    ("cookie: a=abcdefgh12345678;b=zyxwvuts87654321", f"cookie: a={C};b={C}", 2),
    ("Set-Cookie: a=abcdefgh12345678; b=zyxwvuts87654321", f"Set-Cookie: a={C}; b=zyxwvuts87654321", 1),
    ("Cookie: x; a=abcdefgh12345678; ;; b=short", f"Cookie: x; a={C}; ;; b=short", 1),
    ("> Cookie: a=abcdefgh12345678\nCookie: b=zyxwvuts87654321", f"> Cookie: a={C}\nCookie: b={C}", 2),
    ("Cookie: session=eyJhbGciOi.eyJzdWIiOiIx.c2ln", "Cookie: session=[redacted:jwt]", 1),
    ("Cookie: access_token=abcdefgh12345678", f"Cookie: access_token={C}", 1),
    ("Set-Cookie: a=b; c=abcdefgh12345678", "Set-Cookie: a=b; c=abcdefgh12345678", 0),  # only the first pair
    ("Host: x\\r\\nCookie: sid=abcdefgh12345678\\r\\n", f"Host: x\\r\\nCookie: sid={C}\\r\\n", 1),
    ("a\\ncookie: sid=abcdefgh12345678", f"a\\ncookie: sid={C}", 1),
    ("a\\r\\nSet-Cookie: sid=abcdefgh12345678; Path=/", f"a\\r\\nSet-Cookie: sid={C}; Path=/", 1),
    ("'set-cookie': [ 'sid=abcdefgh12345678; Path=/' ]", f"'set-cookie': [ 'sid={C}; Path=/' ]", 1),
    ("map[Cookie:[sid=abcdefgh12345678]]", f"map[Cookie:[sid={C}]]", 1),  # the closing brackets stay
    ("(Cookie: sid=abcdefgh12345678)", f"(Cookie: sid={C})", 1),
    ('Cookie: sid="abcdefgh\\"12345678"', f'Cookie: sid="{C}"', 1),
    ("HTTP_COOKIE=sid=abcdefgh12345678", f"HTTP_COOKIE=sid={C}", 1),
    ("X_HTTP_COOKIE=sid=abcdefgh12345678", "X_HTTP_COOKIE=sid=abcdefgh12345678", 0),
    ("headers['Cookie'] = 'sid=abcdefgh12345678'", f"headers['Cookie'] = 'sid={C}'", 1),
    ('{"name": "Cookie", "value": "sid=abcdefgh12345678"}', f'{{"name": "Cookie", "value": "sid={C}"}}', 1),
    ("Cookie: a=ghp_" + "a" * 36, "Cookie: a=[redacted:github-token]", 1),
    ("Cookie: a=sk-" + "a" * 24, "Cookie: a=[redacted:openai-key]", 1),
    ("Cookie: a=Cookie: Cookie=abcdefgh12345678", f"Cookie: a=Cookie: Cookie={C}", 1),  # a head inside a short value
    ("Cookie: x=Cookie: sid=abcdefgh12345678", f"Cookie: x=Cookie: sid={C}", 1),
    ("Cookie: " + "a=abcdefgh12345678; " * 1000, "Cookie: " + f"a={C}; " * 999 + f"a={C}; ", 1000),
]
COOKIE_UNCHANGED = [
    "Cookie: theme=dark; lang=en",
    '"Cookie": f"session={sid}"',
    '"Cookie": "session=" + sid',
    "Set-Cookie: a=b; Domain=example.com; Max-Age=31536000",
    "Set-Cookie: Max-Age=3600000000; Path=/",  # the first pair is an attribute
    "${COOKIE:-abcdefgh12345678}",
    "The Cookie header carries the session identifier",
    "Cookie:",
    "Cookie: ;;",
    "Cookie: a=",
    "Cookie: a=$SESSION_ID_VALUE",
    "Cookie: a={session_id_value}",
    "Cookie: a=YOUR_SESSION_ID",
    "Cookie: a=[redacted:cookie]",
    "Set-Cookie: sid=short1; Path=/",
    "my_cookie=abcdefgh12345678",
    "cookies: abcdefgh=12345678",
    'print("Cookie: " + value)',
    "X-Cookie: a=abcdefgh12345678",
]


def test_cookie_values_are_redacted_and_counted() -> None:
    # Bug caught: a cookie value is missed (second pair, folded `;`, quoted, escaped line end), an attribute is masked,
    # or the count is wrong.
    failures = []
    for text, expected, count in COOKIE_REDACTED:
        out, got = NONE.redact(text)
        if out != expected or got != count:
            failures.append((text[:80], out[:80], got))
    assert not failures, failures


def test_cookie_that_is_code_short_or_prose_is_unchanged() -> None:
    # Bug caught: cookie code, templates, attributes, short values or prose is masked.
    changed = [text for text in COOKIE_UNCHANGED if NONE.redact(text) != (text, 0)]
    assert not changed, changed


EARLIER_KINDS = [
    (
        "https://x-access-token:ghp_" + "a" * 36 + "@github.com/o/r",
        "https://x-access-token:[redacted:github-token]@github.com/o/r",
    ),
    ("access_token=eyJhbGciOi.eyJzdWIiOiIx.c2ln", "access_token=[redacted:jwt]"),
    ("api_key=sk-" + "a" * 24, "api_key=[redacted:openai-key]"),
    ("api_key=https://u:p@h", f"api_key=https://u:{U}@h"),
    ("https://u:p@h/?api_key=abcdefgh12345678", f"https://u:{U}@h/?api_key={P}"),
]


@pytest.mark.parametrize(("text", "expected"), EARLIER_KINDS)
def test_earlier_kind_keeps_its_placeholder(text: str, expected: str) -> None:
    # Bug caught: a new pass runs before the specific ones, or re-masks their placeholder.
    assert NONE.redact(text)[0] == expected


def test_redacting_twice_changes_nothing() -> None:
    # Bug caught: a placeholder is read as a value and replaced again, or counted twice.
    changed = []
    texts = [t for t, _ in URL_REDACTED + PARAM_REDACTED + HEADER_REDACTED + EARLIER_KINDS]
    for text in texts + [t for t, _, _ in COOKIE_REDACTED]:
        once, _ = NONE.redact(text)
        if NONE.redact(once) != (once, 0):
            changed.append(text)
    assert not changed, changed


FRAGMENTS = [
    "postgres://u:",
    "p@ss",
    "@h",
    "/",
    "://",
    "api_key=",
    "access_token: ",
    '"client_secret": ',
    "abcdefgh12345678",
    "x-access-token:",
    "ghp_" + "a" * 36,
    "[redacted:jwt]",
    "$X",
    "{",
    "(",
    "<",
    '"',
    "'",
    "\\",
    "&",
    " ",
    "\n",
    "password=",
    "\\r\\n",
    "%(",
    "get_token(",
    "id_token",
    "https://u:",
    "@h/",
    "[redacted:url-password]",
    "[redacted:secret-param]",
    "ENVSECRET0123",
    "\u0130",
    "Cookie: ",
    "Set-Cookie: ",
    '"Cookie": "',
    "X-Api-Key: ",
    "x-api-token=",
    "map[x-api-key:[",
    "a=",
    "; ",
    ";",
    "sid=",
    "[redacted:cookie]",
    "[redacted:api-key]",
    "\\\"",
]


def test_random_fragments_are_stable_under_a_second_redaction() -> None:
    # Bug caught: some mix of the new shapes leaves a second redaction something to change.
    rng = random.Random(0)
    with_env = Redactor({"ENVV": "ENVSECRET0123"})
    unstable = []
    for _ in range(4000):
        text = "".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(1, 12)))
        for redactor in (NONE, with_env):
            once, _ = redactor.redact(text)
            if redactor.redact(once)[0] != once:
                unstable.append((text, once))
    assert not unstable, unstable[:10]


@pytest.mark.parametrize(
    "text",
    [
        "https://u:p@hpassword=@",  # the password pass rewrites an authority the URL pass skipped
        "%(https://u:p@h[redacted:jwt]api_key=u:{@h/api_key=",  # the secret pass does
        "https://u:p@hhttps://u:p@h",  # the second `://` starts with the colon that ends the first authority
    ],
)
def test_second_redaction_changes_nothing_for_urls_a_later_pass_rewrites(text: str) -> None:
    # Bug caught: a later pass edits an authority or a value the URL pass rejected, so redacting the result again finds more.
    once, _ = NONE.redact(text)
    assert U in once
    assert NONE.redact(once) == (once, 0)


def test_env_secret_before_a_key_name_is_stable() -> None:
    # Bug caught: the env value is cut out only after the key check, so the placeholder then lets the key match.
    redactor = Redactor({"ENVV": "ENVSECRET0123"})
    once, _ = redactor.redact("ENVSECRET0123api_key=abcdefgh12345678")
    assert redactor.redact(once) == (once, 0)
    # A value that is a cookie or key header's value: the pattern pass wins, and the result is stable.
    for text in ("Cookie: sid=ENVSECRET0123", "X-Api-Key: ENVSECRET0123", "ENVSECRET0123sk-" + "a" * 24):
        once, _ = redactor.redact(text)
        assert "ENVSECRET0123" not in once
        assert redactor.redact(once) == (once, 0), (text, once)
    assert redactor.redact("Cookie: sid=ENVSECRET0123")[0] == "Cookie: sid=[redacted:cookie]"


def test_password_in_a_query_keeps_the_password_rule() -> None:
    # Bug caught: the new passes change what the `password` rule does with a query.
    assert NONE.redact("https://h/x?password=hunter2hunter2&user=y") == ("https://h/x?password=[redacted:password]", 1)


def _seconds(text: str) -> float:
    # CPU time of this process: the redactor is single-threaded, and a wall clock would count the time other
    # processes (the parallel suites of `make test`) hold the CPU.
    start = time.process_time()
    NONE.redact(text)
    return time.process_time() - start


ADVERSARIAL = [
    "a://" * 250_000,
    "scheme://" + "a" * 1_000_000,
    "x://a:" + "@" * 1_000_000,
    "a" * 1_000_000 + "://u:p@h",
    "api_key=" * 120_000,
    "access_token=" + "x" * 1_000_000,
    '"api_key": "' + "a" * 1_000_000,
    "a_" * 500_000 + "api_key=x",
    "print('" + "access_token: ' + '" * 50_000,
    "api_key=" * 20_000 + "[redacted:jwt]",
    "access_token=xxxxx" + "api_key=" * 20_000 + "[redacted:jwt]",
    'api_key="' + "api_key=" * 20_000 + "[redacted:jwt]",
    "Cookie: " + "a=b; " * 200_000,
    "Cookie: a=" + "x" * 1_000_000,
    "Set-Cookie:" * 90_000,
    "Cookie: " + "a" * 1_000_000,
    '"Cookie": "' + "a=bbbbbbbbb; " * 80_000,
    "X-Api-Key: " * 90_000,
    "x-" * 500_000 + "api-key: abcdefgh12345678",
    'Cookie: a="' * 90_000,
    "Cookie:\\\"Cookie:\\\\\\\"" * 40_000,
    'Cookie: a="' + 'x\\"' * 300_000,
    "map[Cookie:[" * 90_000,
    "HTTP_COOKIE=" * 90_000,
    "\\r\\nx-api-key: " * 90_000,
    "'set-cookie': [ '" * 90_000,
    '"name": "Cookie", "value": "' * 40_000,
    "Cookie: a=" + "]" * 1_000_000,
]


def test_timing_counts_only_time_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a wall clock counts the time other processes hold the CPU, so the linearity checks failed under the
    # parallel `make test` (case 24 took 0.21 s alone and over 0.5 s with every core busy).
    class Sleeper:
        def redact(self, text: str) -> tuple[str, int]:
            time.sleep(0.3)
            return text, 0

    from tests.guardrails import test_redact_auth

    for module in (sys.modules[__name__], test_redact_auth):
        monkeypatch.setattr(module, "NONE", Sleeper())
        assert module._seconds("x") < 0.1, module.__name__


@pytest.mark.parametrize("text", ADVERSARIAL, ids=range(len(ADVERSARIAL)))
def test_adversarial_input_is_linear(text: str) -> None:
    # Bug caught: a quadratic scan (look-back from every `://`, a rescan of every key) on hostile text.
    small = min(_seconds(text) for _ in range(2))
    assert small < 0.5, small
    big = min(_seconds(text * 2) for _ in range(2))
    assert big < 0.5 + 2.5 * small, (small, big)


ORDINARY = [
    'url = f"postgres://{user}:{password}@{host}/{db}"',
    "const url = `https://${user}:${pass}@${host}`;",
    'dsn = "postgresql://" + user + ":" + pw + "@" + host',
    "curl -u $USER:$PASS https://example.com/api",
    "git remote add origin git@github.com:owner/repo.git",
    "headers = {'Authorization': auth, 'X-Request-Id': rid}",
    "token = request.args.get('access_token')",
    "client = Client(api_key=os.environ.get('API_KEY'), timeout=5)",
    "const apiKey = process.env.API_KEY;",
    "export API_KEY=$(cat ~/.key)",
    "def refresh(refresh_token: str, client_secret: str) -> None:",
    "self.access_token = access_token or self.load_token()",
    "The api_key parameter is required; set client_secret in the dashboard.",
    "See https://example.com/docs#api_key=value for details.",
    "secret_key = settings.SECRET_KEY",
    'id_token = jwt.decode(raw, options={"verify": False})',
    "response.set_cookie('session', session_id, httponly=True)",
    "cookie = request.cookies.get('session_id')",
    "headers = {'Cookie': '; '.join(parts), 'X-Api-Key': api_key}",
    "res.setHeader('Set-Cookie', `sid=${sid}; Path=/`);",
    "curl -H \"X-Api-Key: $API_KEY\" -b cookies.txt https://example.com",
    "document.cookie = 'theme=dark; path=/'",
]


def test_ordinary_code_and_prose_is_unchanged() -> None:
    # Bug caught: code that builds URLs and parameters from variables is masked.
    changed = [text for text in ORDINARY if NONE.redact(text) != (text, 0)]
    assert not changed, changed


# Source lines the new passes legitimately change, with the reason. Empty: none was found.
CORPUS_CHANGES: dict[str, str] = {}


def _corpus() -> list[Path]:
    root = Path(__file__).resolve().parents[5]
    files = [root / "AGENTS.md"]
    folders = ["packages/py/engine/src/engine", "packages/py/sdk/src/sdk", "apps/cli/src", "apps/api/src"]
    folders += sorted(str(p.parent.relative_to(root)) for p in root.glob("plugins/*/src/*/__init__.py"))
    for folder in folders:
        files += sorted(p for p in (root / folder).rglob("*.py") if "tests" not in p.relative_to(root).parts)
    return files


def test_repository_sources_are_unchanged_by_the_new_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a rule masks ordinary lines of real code and docs (the false-positive guard, NFR2).
    without = tuple(p for p in redact_module._PASSES if p not in redact_module._MORE_PASSES)
    assert len(without) == len(redact_module._PASSES) - len(redact_module._MORE_PASSES)
    files = _corpus()
    assert len(files) > 100
    withs: dict[Path, str] = {}
    for path in files:
        withs[path] = NONE.redact(path.read_text(encoding="utf-8", errors="replace"))[0]
    monkeypatch.setattr(redact_module, "_PASSES", without)
    changed: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        old = NONE.redact(text)[0]
        if withs[path] == old:
            continue
        for a, b in zip(old.splitlines(), withs[path].splitlines(), strict=False):
            if a != b and a.strip() not in CORPUS_CHANGES:
                changed.append(f"{path.name}: {a.strip()}")
    assert not changed, "\n".join(changed)
