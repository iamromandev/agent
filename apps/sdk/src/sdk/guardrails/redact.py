"""Redaction of secrets in tool output (R14, R15): what the model, the transcript and the session file get.

Deliberately narrow (the spec prefers missing a secret to masking ordinary output): every pattern needs a fixed
prefix or key name, and short or unmarked strings (git SHAs, UUIDs, `sk-` plus a few letters) are left alone.
Text only; nothing on disk changes. Values of environment variables are never part of a repr or an error text.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from sdk.guardrails.env import MIN_SECRET_LENGTH

PLACEHOLDER = "[redacted:"  # every placeholder starts with this: `[redacted:<kind>]`, `[redacted:env:<NAME>]`
# A quote of a key, or one escaped any number of times: JSON inside a JSON string has `\"`, one more level `\\\"`.
_QUOTE_OPTION = r"\\*+[\"']?"
_ASSIGN = rf"{_QUOTE_OPTION}[ \t]*[=:][ \t]*"
_NOT_DONE = r"(?!\[redacted:)"  # a value that is already a placeholder stays one
# A placeholder as the env pass skips it. The name is bounded: with `*`, a text of `[redacted:` without a `]` read to its
# end from each one (13 s for 200 KB). Kinds and variable names are far shorter than the bound.
_PLACEHOLDER_SKIP = r"\[redacted:[^\]\n]{0,128}\]"
_BASE64URL = "A-Za-z0-9_-"
_IDENT_LOOKBACK = 64  # how far back the key name of an assignment is read

# A bare password value that is not a secret: a type, a literal, the key's own name, a call, a shell reference.
_NOT_SECRETS = frozenset(
    {"str", "string", "none", "null", "true", "false", "int", "integer", "bytes", "bool", "boolean", "float"}
    | {"password", "secretstr", "any", "object", "optional"}
)
# What a value that is no secret looks like. Each is narrow: a password that only resembles one (`Summer(2024)`,
# `$ecretpass`, a bcrypt hash `$2b$12$...`) is still redacted.
_ANNOTATION = re.compile(r"(?:Optional|Union|Literal|list|dict|tuple|set)\[")  # `Optional[str`
_CALL = re.compile(r"[a-z_][a-z0-9_.]*\((?:[^()\n]{0,80}\))?")  # `getpass(`, `os.getenv('X')`, `input(prompt)`
_SHELL_REF = re.compile(r"\$(?:\(|\{?[A-Z_][A-Z0-9_]*(?![A-Za-z0-9_]))")  # `$(cmd`, `$DB_PASSWORD`, `${DB_PASSWORD`
_BRACED_REF = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*")  # `${password}`: braces make a reference of any name
_DOTTED = re.compile(r"[\w.]+")

# A placeholder as this module writes it: `[redacted:<kind>]` (kinds are lower case) or `[redacted:env:<NAME>]`.
_PLACEHOLDER_TEXT = re.compile(r"\[redacted:(?:[a-z-]+|env:[A-Za-z0-9_]+)\]")

Scan = Callable[[str, list[int]], str]  # (text, counter) -> text; the counter gets one per replacement


@dataclass(frozen=True)
class _Pass:
    hint: str  # lower case text every match contains: a cheap test before running the scan
    scan: Scan
    any_of: tuple[str, ...] = ()  # when set, the text must also hold one of these (lower case)


def adds_placeholder(old: str, new: str) -> bool:
    """Whether `new` holds an exact placeholder more often than `old` does (`write` over a file, `edit`'s two strings).

    A model that copies a result back into a file writes the placeholder over the real value, which is what
    this refuses; a file that documents placeholders, or an edit that leaves them where they are, is no concern."""
    if PLACEHOLDER not in new:
        return False
    found = Counter(_PLACEHOLDER_TEXT.findall(new))
    if not found:
        return False
    had = Counter(_PLACEHOLDER_TEXT.findall(old)) if PLACEHOLDER in old else Counter()
    return any(count > had[text] for text, count in found.items())


def _placeholder(kind: str) -> str:
    return f"[redacted:{kind}]"


def _regex_pass(
    kind: str,
    regex: str,
    hint: str,
    groups: tuple[str, ...] = (),
    flags: int = 0,
) -> _Pass:
    """A pass that replaces what `regex` matches (the part in the first matching group of `groups`, when given).

    Every regex here must run in linear time on any text (tests in `test_perf.py`): no nested or overlapping
    unbounded repeats, and a start that cannot match fails at once."""
    compiled = re.compile(regex, flags)
    placeholder = _placeholder(kind)

    def replace(match: re.Match[str], counter: list[int]) -> str:
        counter[0] += 1
        if not groups:
            return placeholder
        group = next(name for name in groups if match.start(name) != -1)
        start = match.start()
        return match.string[start : match.start(group)] + placeholder + match.string[match.end(group) : match.end()]

    def scan(text: str, counter: list[int]) -> str:
        return compiled.sub(lambda match: replace(match, counter), text)

    return _Pass(hint, scan)


def _jwt_pass() -> _Pass:
    """`eyJ` header, payload and signature (empty for an unsigned token), found without a regex over the header.

    A regex that starts at every `eyJ` rescans the whole run of base64url characters from each one (`eyJeyJeyJ...` is
    quadratic), and a lookbehind that rules those starts out would also drop a token that follows a letter. Here the
    run is measured once: when no `.` follows it, no `eyJ` inside it can start a token either."""
    run = re.compile(f"[{_BASE64URL}]+")  # the header after `eyJ`
    rest = re.compile(rf"\.[{_BASE64URL}]+\.[{_BASE64URL}]*")
    placeholder = _placeholder("jwt")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0  # text before this is in `out`
        position = 0
        while (start := text.find("eyJ", position)) != -1:
            header = run.match(text, start + 3)
            tail = rest.match(text, header.end()) if header is not None else None
            if header is None or tail is None:
                position = header.end() if header is not None else start + 3
                continue
            out.append(text[done:start])
            out.append(placeholder)
            counter[0] += 1
            done = position = tail.end()
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("eyj", scan)


_END_LINE = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")
_BASE64_LINE = re.compile(r"[A-Za-z0-9+/=]+")
_LINE_NUMBER = re.compile(r" {0,8}\d{1,9}\t")
_BASE64_MIN = 4  # a line of key material is at least this long (the last line of a body can be short: `abcdef==`)


def _without_line_number(line: str) -> str:
    """`line` without the number the `read` tool puts before each line (`     4<tab>`), and without blanks around it."""
    numbered = _LINE_NUMBER.match(line)
    return (line[numbered.end() :] if numbered else line).strip()


def _ends_a_base64_line(text: str, at: int, floor: int) -> bool:
    """Whether the END marker at `at` starts its line and the line before it is base64: prose, a test assertion that
    quotes the marker or a log line is not key material, and what comes before it is not touched."""
    newline = text.rfind("\n", floor, at)
    if newline == -1 or _without_line_number(text[newline + 1 : at]):
        return False
    previous_end = newline - 1 if newline > floor and text[newline - 1] == "\r" else newline
    previous_start = text.rfind("\n", floor, previous_end) + 1
    line = _without_line_number(text[previous_start:previous_end])
    return len(line) >= _BASE64_MIN and _BASE64_LINE.fullmatch(line) is not None


def _orphan_end_pass() -> _Pass:
    """An END line whose BEGIN line is not in the text (a tool window or `term_read(lines=N)` started inside the
    block): everything from the start of the text, or the last blank line, up to it is the key body. Runs after the
    whole-block pass, so every END line left is one without a BEGIN. Only an END line that starts its line after a
    line of base64 counts, so a sentence or an assertion that quotes the marker is left as it is."""
    placeholder = _placeholder("private-key")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0
        for end_line in _END_LINE.finditer(text):
            at = end_line.start()
            if not _ends_a_base64_line(text, at, done):
                continue
            start = done
            blank = text.rfind("\n\n", done, at)
            if blank != -1:
                start = blank + 2
            blank = text.rfind("\r\n\r\n", done, at)
            if blank != -1:
                start = max(start, blank + 4)
            out.append(text[done:start])
            out.append(placeholder)
            counter[0] += 1
            done = end_line.end()
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("private key-----", scan)


def _password_is_no_secret(text: str, key: int, bare: re.Match[str]) -> bool:
    """A bare value that is a type, a literal, a template, a reference or a call: not a secret. `key` is where the word
    `password` starts."""
    value = bare.group()
    lowered = value.lower()
    if PLACEHOLDER in value:  # a value an earlier pass cut into (`name[redacted:env:X](`): the first run saw it whole
        return True
    if all(part in _NOT_SECRETS for part in lowered.split("|")):
        return True
    if value[0] in "{[(<" or value.startswith("%("):  # a structure, a placeholder `<redacted>`, `%(pw)s`
        return True
    if _SHELL_REF.match(value) or _ANNOTATION.match(value):
        return True
    if _BRACED_REF.fullmatch(value) and text.startswith("}", bare.end()):
        return True
    call = _CALL.match(text, bare.start())
    if call is not None and call.end() >= bare.end():
        return True
    if "." in value and _DOTTED.fullmatch(value) and "password" in value.rpartition(".")[2].lower():
        return True  # `x.password = y.password`
    first = key
    while first > 0 and key - first < _IDENT_LOOKBACK and (text[first - 1].isalnum() or text[first - 1] == "_"):
        first -= 1
    return lowered == text[first : key + len("password")].lower()  # `check(password=password)`


class _QuoteParity:
    """Whether the number of unescaped quotes before a position on its line is odd. Asked for increasing positions, so
    the text is counted once (a count from the start of the line for every key would be quadratic)."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._at = 0
        self._counts = {'"': 0, "'": 0}

    def odd(self, quote: str, at: int) -> bool:
        text, start = self._text, self._at
        if at < start:
            start, self._counts = 0, {'"': 0, "'": 0}
        newline = text.rfind("\n", start, at)
        if newline != -1:
            start, self._counts = newline + 1, {'"': 0, "'": 0}
        for mark in self._counts:
            self._counts[mark] += text.count(mark, start, at) - text.count("\\" + mark, start, at)
        self._at = at
        return self._counts[quote] % 2 == 1


_PASSWORD_HEAD = re.compile(rf"password(?P<key_quote>{_QUOTE_OPTION})[ \t]*[=:][ \t]*", re.IGNORECASE)
_OPENING = re.compile(r"(\\*+)([\"']?)")  # at the start of a value: backslashes, then a quote when there is one
# A bare value is read up to `_BARE_CHECK` characters for the checks that can reject it, and to its end only when it
# is a secret: a text of many keys without a space in between must not read to its end from each of them.
_BARE_CHECK = 256
# A bare password value ends at whitespace, a quote, `,;)]}>` and a backslash (an escaped line end `\\r\\n` or quote
# `\\"` in a repr); leading backslashes belong to it. `&` and `|` stay inside: a password may hold one, so the rest of a
# query is hidden too rather than a password's tail leaking (and `str|None` is read whole).
_BARE = re.compile(rf"\\*+[^\s\"',;)\]}}>\\]{{1,{_BARE_CHECK}}}")
_BARE_REST = re.compile(r"[^\s\"',;)\]}>\\]*+")
_QUOTE_RUN = {
    '"': re.compile(r'(?<!\\)(\\*+)"|\n'),
    "'": re.compile(r"(?<!\\)(\\*+)'|\n"),
}


def _closing_quote(text: str, start: int, quote: str, escapes: int) -> int:
    """Where a quoted value that starts at `start` ends: its closing quote, the end of the line, or the end of the
    text. The quote is written with `escapes` backslashes (JSON inside JSON strings: 0, 1, 3, 7...). Inside the value
    a run of backslashes before a quote either escapes the quote or is the closing run plus pairs of backslashes that
    are one backslash of the value, so a run closes the value when it is `escapes` plus a multiple of
    `2 * (escapes + 1)` long; with no escapes that is an even run, the usual rule."""
    period = 2 * (escapes + 1)
    for match in _QUOTE_RUN[quote].finditer(text, start):
        run = match.group(1)
        if run is None:  # a line end
            return match.start()
        if len(run) >= escapes and (len(run) - escapes) % period == 0:
            return match.start()
    return len(text)


def _password_value(text: str, head: re.Match[str], parity: _QuoteParity) -> tuple[int, int] | None:
    """The span of the secret after a `password` key, or None when this one is not a value."""
    position = head.end()
    opening = _OPENING.match(text, position)
    assert opening is not None  # it can match the empty string
    backslashes, quote = opening.groups()
    if quote == "'" and backslashes:
        return None
    if not quote:  # a bare value (backslashes that precede no quote belong to it)
        if text.startswith(PLACEHOLDER, position):
            return None
        bare = _BARE.match(text, position)
        if bare is None or _password_is_no_secret(text, head.start(), bare):
            return None
        rest = _BARE_REST.match(text, bare.end())
        assert rest is not None  # it can match the empty string
        return position, rest.end()
    start = opening.end()
    if text.startswith(PLACEHOLDER, start):
        return None
    # `print('Password: ', end='')`: the quote after an unquoted key closes a string that opened before the key.
    if not head.group("key_quote") and not backslashes and parity.odd(quote, head.start()):
        return None
    end = _closing_quote(text, start, quote, len(backslashes))
    return (start, end) if end > start else None


def _password_pass() -> _Pass:
    """The value of a `password` assignment, replaced; the rest of the line stays.

    Done in code, not in one regex, so that the checks that need context (is the quote after the key the end of a
    string that started before it; does the value look like a reference) run before the value is read, and a rejected
    key costs nothing more: the search goes on right after it. A quoted value runs to its closing quote (see
    `_closing_quote`: any depth of JSON escaping), or to the end of the line when there is none."""
    placeholder = _placeholder("password")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0
        position = 0
        parity = _QuoteParity(text)
        while (head := _PASSWORD_HEAD.search(text, position)) is not None:
            position = head.end()
            span = _password_value(text, head, parity)
            if span is None:
                continue
            start, end = span
            out.append(text[done:start])
            out.append(placeholder)
            counter[0] += 1
            done = position = end
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("password", scan)


# The header name, then the key's closing quote (`Authorization"`, any escaping) and `:`, `=`, or, only after a quoted
# key, `,` and `=>` (`setHeader("Authorization", "Bearer ..."`, `"Authorization" => "Bearer ..."`, a Python tuple), or a
# bare `:`/`=`. Then an optional `[` or `(` (Go prints `map[Authorization:[Bearer x]]`), the value's opening quote (a
# `b` prefix before it is Python bytes) and the scheme.
# `headers['Cookie'] = '...'` (a subscript) and a HAR entry (`"name": "Cookie", "value": "..."`) are covered too.
_KEY_SEP = (
    r"(?:(?P<key_quote>\\*+[\"'])[ \t]*(?:\][ \t]*)?"
    r"(?:=>|[=:]|(?P<comma>,)(?:[ \t]*\\*+[\"']value\\*+[\"'][ \t]*:)?)|\\*+[ \t]*[=:])[ \t]*"  # after the key name
)
_OPENER = r"(?P<opener>[\[(][ \t]*)?"  # Go's map[K:[v]]
_VALUE_OPEN = r"(?P<open>(?:b(?=\\*+[\"']))?\\*+[\"']?)"  # the value's quote, with a `b` prefix
_AUTH_HEAD = re.compile(
    r"(?:proxy-)?authorization" + _KEY_SEP + _OPENER + _VALUE_OPEN + r"(?P<scheme>bearer|basic|token)[ \t]+",
    re.IGNORECASE,
)
_AUTH_MIN = MIN_SECRET_LENGTH
# An unquoted credential ends where a header, a parameter or an escape follows: `\r\n` or `\"` in a repr, `&`, `|`.
_AUTH_STOP = r"\s\"',;)\]}>\\&|"
_AUTH_BARE = re.compile(rf"[^{_AUTH_STOP}]{{1,{_BARE_CHECK}}}")
_AUTH_REST = re.compile(rf"[^{_AUTH_STOP}]*+")
# A name with an underscore in capitals (`YOUR_TOKEN`) or a bare word is a placeholder, not a credential; so is a
# hyphenated one with a placeholder word (`YOUR-TOKEN-HERE`, `OAUTH-TOKEN`: base32 groups `ABCD-EFGH` are not), a
# lower-case phrase of placeholder words (`your_token_here`) and a run of one character (`xxxxxxxx`, `********`).
_CAPS_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+|TOKEN|KEY|SECRET|APIKEY|PASSWORD|CREDENTIALS?")
_NAME_WORDS = frozenset(
    {"your", "my", "the", "token", "key", "secret", "here", "xxx", "api", "apikey", "access", "auth", "oauth"}
    | {"bearer", "password", "credential", "credentials", "placeholder", "example", "value", "insert", "replace"}
    | {"jwt", "id"}
)
_WORD_NAME = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)+")
_ONE_CHAR = re.compile(r"(.)\1*", re.DOTALL)


def _is_placeholder_name(value: str) -> bool:
    if _CAPS_NAME.fullmatch(value) or _ONE_CHAR.fullmatch(value):
        return True
    if _WORD_NAME.fullmatch(value) is None:
        return False
    words = re.split(r"[-_]", value.lower())
    if value.isupper():  # one placeholder word is enough: `YOUR-TOKEN-HERE`, `OAUTH-TOKEN`
        return any(word in _NAME_WORDS for word in words)
    # lower case only: every word must be one (`your_token_here`); a mixed-case value is a token
    return value == value.lower() and all(word in _NAME_WORDS for word in words)


def _auth_value(text: str, head: re.Match[str]) -> tuple[int, int] | None:
    """The span of the credential after an auth header head, or None when it is not a secret."""
    position = head.end()
    if position >= len(text):
        return None
    opening = head.group("open")
    quote = opening[-1] if opening[-1:] in ("'", '"') else ""
    backslashes = opening[: len(opening) - len(quote)].removeprefix("b")
    if (backslashes and not quote) or (quote == "'" and backslashes):
        return None
    inner = ""  # the credential's own quotes after the scheme (`Bearer "abc"`), when the header's value has none
    if not quote and text[position] in "'\"":
        inner = text[position]
        position += 1
        if position >= len(text):
            return None
    first = text[position]
    if (
        text.startswith(PLACEHOLDER, position)
        or first in "${<[("
        or text.startswith(("%(", "#{", "\\("), position)
        or first.isspace()
    ):
        return None
    if quote:
        if first == quote:
            return None
        end = _closing_quote(text, position, quote, len(backslashes))
        checked = text[position : min(end, position + _BARE_CHECK)]
    else:
        bare = _AUTH_BARE.match(text, position)
        if bare is None:
            return None
        rest = _AUTH_REST.match(text, bare.end())
        assert rest is not None
        end = rest.end()
        checked = bare.group()
        if inner and (not first.isalnum() or text[end : end + 1] != inner):
            return None  # `"Bearer "+token+"`: a quote that closes the header's own string, not a credential's
    if end - position < _AUTH_MIN or (end - position <= _BARE_CHECK and _is_placeholder_name(checked)):
        return None
    return position, end


def _auth_header_pass() -> _Pass:
    """The credential of an `Authorization` / `Proxy-Authorization` header (Bearer, token, Basic), replaced."""
    bearer, basic = _placeholder("bearer-token"), _placeholder("basic-auth")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0
        position = 0
        while (head := _AUTH_HEAD.search(text, position)) is not None:
            position = head.end()
            span = _auth_value(text, head)
            if span is None:
                continue
            start, end = span
            out.append(text[done:start])
            out.append(basic if head.group("scheme").lower() == "basic" else bearer)
            counter[0] += 1
            done = position = end
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("authorization", scan)


# --- URL passwords: `scheme://user:password@host` ---
_SCHEME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+.-")
_SCHEME_LOOKBACK = 32  # `://` is found with `str.find` and the scheme read back this far: no regex over the scheme
# The authority ends at the first `/`, `?`, `#`, white space, quote, `<`, `>` or backslash.
_AUTHORITY = re.compile(r"[^\s/?#\"'`<>\\]*+")
_URL_WORDS = frozenset({"password", "passwd", "pass", "pwd", "pw", "secret", "token", "key", "apikey"})
_URL_FORMATS = frozenset({"%s", "%d", "%v"})
_URL_MASKS = frozenset("*xX\u2022#-_.")  # a one-character password that is a mask, not a secret


def _url_password(text: str, at: int) -> tuple[int, int] | None:
    """`at` is the index of a `://`. The span of the password after the user name, or None when it is no URL with a
    password (or the password is a reference, a template or a placeholder word)."""
    first = at
    while first > 0 and at - first < _SCHEME_LOOKBACK and text[first - 1] in _SCHEME_CHARS:
        first -= 1
    while first < at and not text[first].isalpha():
        first += 1
    authority = _AUTHORITY.match(text, at + 3)
    assert authority is not None  # it can match the empty string
    if first == at:
        return None
    host = authority.group()
    last = host.rfind("@")
    if last == -1 or last == len(host) - 1:
        return None
    colon = host.find(":", 0, last)
    if colon == -1:
        return None
    password = host[colon + 1 : last]
    if (
        not password
        or PLACEHOLDER in password
        or password[0] in "${[(:<"
        or password.startswith(("%(", "%{"))
        or password in _URL_FORMATS
        or password in _URL_MASKS
        or password.lower() in _URL_WORDS
        or (len(password) > 1 and _is_placeholder_name(password))  # one character is a run, but no minimum length
    ):
        return None
    start = at + 3 + colon + 1
    return start, start + len(password)


def _url_password_pass() -> _Pass:
    placeholder = _placeholder("url-password")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0
        position = 0
        while (at := text.find("://", position)) != -1:
            found = _url_password(text, at)
            if found is None:
                position = at + 3  # an authority has no `://` in it (`/` ends it), but a failed one is cheap to skip
                continue
            start, end = found
            position = end  # on, not after the authority: the next `://` may start with the `:` that ends this one
            out.append(text[done:start])
            out.append(placeholder)
            counter[0] += 1
            done = end
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("://", scan)


# --- Secret parameters: a listed key name, a separator, a value ---
# The listed names all end in one of three words, so the search is for the word and what follows it (a regex of the
# whole names tries every letter of the text as a start, three times slower), then the name is checked backwards.
# It runs on the lower-cased text when that keeps the length (a few characters change it), else case-insensitively.
_SECRET_KEY_TAIL = _KEY_SEP + _OPENER + _VALUE_OPEN
# One pattern per word, each starting with a literal (the search skips ahead to it); the scan merges them by position.
_SECRET_KEY_HEADS = tuple(re.compile(rf"(?P<word>{word})" + _SECRET_KEY_TAIL) for word in ("token", "key", "secret"))
_SECRET_KEY_HEADS_ANY_CASE = tuple(re.compile(head.pattern, re.IGNORECASE) for head in _SECRET_KEY_HEADS)
# What comes before the word: `access_token`, `secret_key`, `api-secret`, `apikey`; the separator is optional.
_SECRET_KEY_PREFIXES = {
    "token": ("access", "refresh", "id", "auth", "private", "api"),  # `api` only for the header `x-api-token`
    "key": ("api", "secret"),
    "secret": ("api", "client"),
}
# The headers whose whole key is one of these get the `api-key` kind (and may hold Go's `[`/`(` opener); any other key
# that ends in a listed name (`X-Goog-Api-Key`, `x_api_key`) stays a `secret-param`.
_API_KEY_HEADERS = frozenset({"x-api-key", "api-key", "x-auth-token", "x-access-token", "x-api-token", "private-token"})
_BEARER = re.compile(r"bearer[ \t]+", re.IGNORECASE)
_EXPRESSION = re.compile(r"[A-Za-z_.]+")  # a bare value of only these is a variable, a literal or a type
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_IDENTIFIER_PART = re.compile(r"[A-Za-z]*[0-9]{0,4}")  # a word, then at most four digits: `value`, `API_KEY_1`, `token2`
_WORDS_ONLY = re.compile(r"[A-Za-z_.\-]+")  # a quoted value that is a name, not a secret (`"client_secret"`)
_CALL_OR_INDEX = re.compile(r"[A-Za-z_][\w.]*[(\[]")  # `get_token(`, `os.environ[`, `Optional[`


def _is_expression(value: str) -> bool:
    """Whether a bare value is a variable, an attribute path or a literal: letters, `_` and `.` only, or a dotted or
    underscored identifier whose parts are words with a few digits at their end (`client_secret_value_123`,
    `API_KEY_1`, `data.token2`), with TypeScript's `!` after a path and `?.` for optional access. A token with digits
    inside a part (`sk_live_51HxAbC9dEf`, `a1b2c3d4e5f6a7b8`) is not one."""
    if "." in value:
        value = value.removesuffix("!").replace("?.", ".")
    if _EXPRESSION.fullmatch(value):
        return True
    if _IDENTIFIER.fullmatch(value) is None or not ("_" in value or "." in value):
        return False
    return all(_IDENTIFIER_PART.fullmatch(part) for part in re.split(r"[_.]", value))


def _key_name_start(text: str, head: re.Match[str]) -> tuple[int, str] | None:
    """Where the listed key name that ends with the head's word starts, and its first word, or None when the word ends
    no listed name."""
    word = head.start("word")
    for separated in (1, 0):
        end = word - separated
        if end < 0 or (separated and text[end] not in "_-"):
            continue
        for prefix in _SECRET_KEY_PREFIXES[head.group("word").lower()]:
            start = end - len(prefix)
            if start >= 0 and text[start:end].lower() == prefix:
                return start, prefix
    return None


def _is_key_char(char: str) -> bool:
    return (char.isascii() and char.isalnum()) or char in "_-."


def _joined_before(text: str, at: int) -> bool:
    """Whether the character before `at` is part of a name that goes on at `at`: a key character, except the `n`, `r` or
    `t` of an escaped line end or tab (`Host: x\\r\\nCookie:` in a repr or a JSON dump), which separates."""
    if at <= 0:
        return False
    if text[at - 1] in "nrt" and at >= 2 and text[at - 2] == "\\":
        return False
    return _is_key_char(text[at - 1])


def _is_api_key_header(text: str, name: int, end: int) -> bool:
    """Whether the whole key, from the start of what is joined to the name to the end of the name, is one of the
    listed headers (`X-Api-Key`, not `X-Goog-Api-Key`)."""
    first = name
    while first > 0 and name - first < _IDENT_LOOKBACK and _joined_before(text, first):
        first -= 1
    return text[first:end].lower() in _API_KEY_HEADERS


def _after_expansion(text: str, name: int) -> bool:
    """Whether the key name at `name` is the name of a `${NAME...}` expansion."""
    first = name
    while first > 0 and name - first < _IDENT_LOOKBACK and _is_key_char(text[first - 1]):
        first -= 1
    return text[max(0, first - 2) : first] == "${"


def _name_starts_a_key(text: str, at: int) -> bool:
    """Whether a key name at `at` starts a word of its key: at the start of the text, after a character that is no
    letter or digit (`_`, `-`, `.`, `?`, `&`, a quote), or at a camelCase boundary (`githubAccessToken`). `android_token`
    holds `id_token` in the middle of a word, `myapikey` holds `apikey`: neither is the listed key."""
    if at == 0:
        return True
    before = text[at - 1]
    if before in "nrt" and at >= 2 and text[at - 2] == "\\":
        return True  # the end of an escaped `\\r\\n` or `\\t`
    if not (before.isascii() and before.isalnum()):  # only ASCII letters and digits join a name
        return True
    return text[at].isupper() and (before.islower() or before.isdigit())


def _secret_key_value(
    text: str, head: re.Match[str], parity: _QuoteParity, name: int, header: bool
) -> tuple[int, int] | None:
    """The span of the value after a listed key, or None when it is not a secret."""
    if head.group("opener") and not header:  # `api_key=[...]` and `api_key=(...)` are structures; a header may be Go's
        return None
    position = head.end()
    if position >= len(text):
        return None
    if head.group("opener") and text.startswith(PLACEHOLDER, head.start("opener")):
        return None  # `X-Api-Key: [redacted:...]`: the opener is the placeholder's own bracket
    opening = head.group("open")
    quote = opening[-1] if opening[-1:] in ("'", '"') else ""
    backslashes = opening[: len(opening) - len(quote)].removeprefix("b")
    if (backslashes and not quote) or (quote == "'" and backslashes):
        return None
    if header and (scheme := _BEARER.match(text, position)) is not None:
        position = scheme.end()  # `X-Api-Key: Bearer <key>`: the key is what follows the scheme
        if position >= len(text):
            return None
    first = text[position]
    if (
        text.startswith(PLACEHOLDER, position)
        or first in "${<[("
        or text.startswith(("%(", "#{", "\\("), position)
        or first.isspace()
    ):
        return None
    if head.group("comma") and not quote:
        return None  # `Field(alias="api_key", description=...)`: after a comma only a quoted value is a value
    if quote:
        if first == quote:
            return None
        # `print("access_token: " + value)`: the quote after an unquoted key closes a string opened before it.
        if not head.group("key_quote") and not backslashes and parity.odd(quote, name):
            return None
        end = _closing_quote(text, position, quote, len(backslashes))
        checked = text[position : min(end, position + _BARE_CHECK)]
        if head.group("comma") and end - position <= _BARE_CHECK and _WORDS_ONLY.fullmatch(checked):
            return None  # `("api_key", "client_secret")`: a list of names
    else:
        bare = _AUTH_BARE.match(text, position)
        if bare is None:
            return None
        rest = _AUTH_REST.match(text, bare.end())
        assert rest is not None
        end = rest.end()
        checked = bare.group()
        if end - position <= _BARE_CHECK and _is_expression(checked):
            return None  # `settings.api_key`, `None`, `some_variable`
        if _CALL_OR_INDEX.match(checked):
            return None  # `get_token()`, `os.environ["API_KEY"]`
    # The placeholder is looked for in the window that was read only: a long value is a secret, and a search of all of
    # it from every key inside it would be quadratic.
    if end - position < MIN_SECRET_LENGTH or text.find(PLACEHOLDER, position, min(end, position + _BARE_CHECK)) != -1:
        return None
    if end - position <= _BARE_CHECK and _is_placeholder_name(checked):
        return None
    return position, end


def _secret_key_pass() -> _Pass:
    """The value of a listed secret parameter (`access_token=...`, `"client_secret": "..."`), replaced.

    Code, like the password and Authorization passes: the checks that need context run before the value is read, and
    a rejected key costs nothing more, the search goes on right after it."""
    placeholder, header_placeholder = _placeholder("secret-param"), _placeholder("api-key")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0
        position = 0
        parity = _QuoteParity(text)
        source, regexes = text.lower(), _SECRET_KEY_HEADS
        if len(source) != len(text):
            source, regexes = text, _SECRET_KEY_HEADS_ANY_CASE
        nxt = [regex.search(source, 0) for regex in regexes]
        while True:
            for i, regex in enumerate(regexes):
                match = nxt[i]
                if match is not None and match.start() < position:  # inside what was consumed: search again after it
                    nxt[i] = regex.search(source, position)
            heads = [match for match in nxt if match is not None]
            if not heads:
                break
            head = min(heads, key=lambda match: match.start())
            position = head.end()
            found = _key_name_start(text, head)
            if found is None or not _name_starts_a_key(text, found[0]):
                continue
            name, prefix = found
            if _after_expansion(text, name):
                continue  # `${API_KEY:-default}`: a shell reference with a default, not a value
            header = _is_api_key_header(text, name, head.end("word"))
            if prefix == "api" and head.group("word").lower() == "token" and not header:
                continue  # `api_token` is no listed parameter, only the header `X-Api-Token`
            span = _secret_key_value(text, head, parity, name, header)
            if span is None:
                continue
            start, end = span
            out.append(text[done:start])
            out.append(header_placeholder if header else placeholder)
            counter[0] += 1
            done = position = end
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("", scan, any_of=("token", "key", "secret"))


# --- Cookies: `Cookie: a=b; c=d`, `Set-Cookie: a=b; Path=/` ---
# Searched for the word `cookie` (literal-led, on the lower-cased text when that keeps the length).
_COOKIE_HEAD = re.compile(r"cookie" + _KEY_SEP + _OPENER + _VALUE_OPEN)
_COOKIE_HEAD_ANY_CASE = re.compile(_COOKIE_HEAD.pattern, re.IGNORECASE)
_COOKIE_NAME = re.compile(r"[^\s=;,:\"'\\]{1,256}")  # RFC 6265 names are tokens: no `:`, so a second `Cookie:` ends one
_COOKIE_VALUE = re.compile(r"[^\s\"',;\\]*+")  # cookie-octets; `)]}` do not end a value
_COOKIE_HEAD_ROOM = 8  # the most of a head (`Cookie:` and a separator) that a value can hold
_COOKIE_QUOTED = re.compile(r'"((?:[^"\\\n]|\\.)*+)"')  # `sid="a\"b"`: an escaped quote stays inside
# A `Set-Cookie` header starts with the cookie, but a stray attribute first (`Max-Age=3600000000`) is no secret.
_COOKIE_ATTRIBUTES = frozenset(
    {"max-age", "expires", "path", "domain", "samesite", "secure", "httponly", "partitioned"}
)


def _cookie_is_secret(value: str) -> bool:
    if (
        len(value) < MIN_SECRET_LENGTH
        or PLACEHOLDER in value
        or value[0] in "${<[("
        or value.startswith(("%(", "#{", "\\("))
    ):
        return False
    return len(value) > _BARE_CHECK or not _is_placeholder_name(value)


def _cookie_values(
    text: str, start: int, limit: int, quote: str, first_only: bool
) -> tuple[list[tuple[int, int]], int]:
    """The spans of the secret values of the pairs of a header value that starts at `start` (a `Set-Cookie` has one
    pair that counts) and the end of the last `name=value` pair read: a later header may start in what a pair without a
    value read, so only the pairs with one are skipped by the search."""
    spans: list[tuple[int, int]] = []
    done = start
    position = start
    while True:
        while position < limit and text[position] in " \t":
            position += 1
        if position < limit and text[position] == ";" and not first_only:
            position += 1  # an empty pair
            continue
        name = _COOKIE_NAME.match(text, position, limit)
        if name is None:
            break
        position = name.end()
        if position < limit and text[position] == "=":
            position += 1
            if quote != '"' and text.startswith('"', position):  # `sid="abc"`: the value is what is inside the quotes
                quoted = _COOKIE_QUOTED.match(text, position, limit)
                if quoted is None:
                    break
                value, position = quoted.span(1), quoted.end()
            else:
                bare = _COOKIE_VALUE.match(text, position, limit)
                assert bare is not None  # it can match the empty string
                value, position = bare.span(), bare.end()
                while value[1] > value[0] and text[value[1] - 1] in ")]}":  # `map[Cookie:[sid=abc]]`: the closers stay
                    value = value[0], value[1] - 1
            done = position
            attribute = first_only and name.group().lower() in _COOKIE_ATTRIBUTES
            if not attribute and value[1] > value[0] and _cookie_is_secret(text[value[0] : value[1]]):
                spans.append(value)
        while position < limit and text[position] in " \t":
            position += 1
        if first_only or position >= limit or text[position] != ";":
            break
        position += 1
    return spans, done


def _cookie_pass() -> _Pass:
    """The values of the pairs of a `Cookie` header (all of them) or a `Set-Cookie` header (the first), replaced; names,
    separators and attributes stay. Several cookies folded into one `Set-Cookie` line with commas are a known gap."""
    placeholder = _placeholder("cookie")

    def scan(text: str, counter: list[int]) -> str:
        out: list[str] = []
        done = 0
        position = 0
        source, regex = text.lower(), _COOKIE_HEAD
        if len(source) != len(text):
            source, regex = text, _COOKIE_HEAD_ANY_CASE
        while (head := regex.search(source, position)) is not None:
            position = head.end()
            at = head.start()
            set_cookie = text[max(0, at - 4) : at].lower() == "set-"
            if set_cookie:
                at -= 4
            elif text[max(0, at - 5) : at].lower() == "http_":
                at -= 5  # `HTTP_COOKIE=...` in a WSGI or CGI environment dump
            if (_joined_before(text, at) and text[at - 1] != ".") or text[max(0, at - 2) : at] == "${":
                continue  # `my_cookie=`, `X-Cookie:`, `${COOKIE:-default}`
            if head.group("opener") and text.startswith(PLACEHOLDER, head.start("opener")):
                continue  # `Cookie: [redacted:...]`: the opener is the placeholder's own bracket
            opening = head.group("open")
            if head.group("comma") and opening[-1:] not in ("'", '"'):
                continue  # `Field(alias="cookie", ...)`: after a comma only a quoted value is a value
            quote = opening[-1] if opening[-1:] in ("'", '"') else ""
            backslashes = opening[: len(opening) - len(quote)].removeprefix("b")
            if (backslashes and not quote) or (quote == "'" and backslashes) or position >= len(text):
                continue
            limit = len(text)
            if quote:
                if text[position] == quote:
                    continue
                limit = _closing_quote(text, position, quote, len(backslashes))
            spans, stop = _cookie_values(text, position, limit, quote, set_cookie)
            for start, end in spans:
                out.append(text[done:start])
                out.append(placeholder)
                counter[0] += 1
                done = end
            # A head can start inside the last value read (`x=Cookie: sid=...`): resume a little before its end, never
            # before what was already replaced.
            position = max(position, stop - _COOKIE_HEAD_ROOM, done)
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)

    return _Pass("cookie", scan)


# A tuple of their own: the corpus test takes them out.
_MORE_PASSES: tuple[_Pass, ...] = (_url_password_pass(), _cookie_pass(), _secret_key_pass())

_PASSWORD_PASS = _password_pass()

# Order matters: the PEM block goes first (its body may hold anything), `sk-ant-` before the general `sk-`.
# Only `sk-` keeps a check on what comes before it (`task-<20 letters>` is no key): a lookbehind after the literal,
# so the search still skips ahead to the next `sk-`, and a rejected one never hides a real key behind it
# (`task-sk-<key>`). The other prefixes are distinctive: a token right after a letter is still a token.
_PASSES: tuple[_Pass, ...] = (
    # A block without its END line (output cut short) is redacted to the end of the text: fail closed.
    _regex_pass(
        "private-key",
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)",
        "private key-----",
        flags=re.DOTALL,
    ),
    _orphan_end_pass(),
    _regex_pass("github-token", r"github_pat_[A-Za-z0-9_]{22,}", "github_pat_"),
    _regex_pass("github-token", r"gh[pousr]_[A-Za-z0-9]{36,}", "gh"),
    _regex_pass("aws-access-key", r"(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])", ""),
    _regex_pass("slack-token", r"xox[abprs]-[A-Za-z0-9-]{10,}", "xox"),
    _regex_pass("anthropic-key", r"sk-ant-(?<![A-Za-z0-9]sk-ant-)[A-Za-z0-9_-]{20,}", "sk-ant-"),
    _regex_pass("openai-key", r"sk-(?<![A-Za-z0-9]sk-)[A-Za-z0-9_-]{20,}", "sk-"),
    _jwt_pass(),
    _regex_pass(
        "aws-secret-key",
        rf"aws_secret_access_key{_ASSIGN}(?:\\*+[\"'])?{_NOT_DONE}(?P<v>[^\s\"',;\\)\]}}>]+)",
        "aws_secret_access_key",
        ("v",),
        re.IGNORECASE,
    ),
    _auth_header_pass(),  # after the token passes, so a GitHub token or JWT keeps its own kind
    # URL first (a parameter whose value is a URL keeps the URL's placeholder); all after the specific kinds, before `password`.
    *_MORE_PASSES,
    _PASSWORD_PASS,
)


TAIL_RUN_MAX = 4_096  # the longest last word `drop_partial_tail` removes: JWTs and keys fit, a minified file does not


def drop_partial_tail(text: str) -> tuple[str, int]:
    """`(text without its last run of non-whitespace characters, how many characters that was)`.

    For text that was cut at a window: a secret that straddles the cut is not recognised from its first characters
    alone (`ghp_` and 20 more is under the length of a token) and, once the rest of the text has shrunk by redaction,
    would stay as the last thing in the output. The last word of a cut text is cut anyway. A run longer than
    `TAIL_RUN_MAX` is no token a pattern knows (a minified file, a long line of one character) and stays."""
    cut = max(text.rfind(space) for space in (" ", "\n", "\t", "\r")) + 1
    if len(text) - cut > TAIL_RUN_MAX:
        return text, 0
    return text[:cut], len(text) - cut


def _variants(value: str) -> set[str]:
    """The forms of a secret that can show up in output: as it is, trimmed, with CRLF line ends, as one line of a
    multi-line value, and inside a JSON string. Only those of at least `MIN_SECRET_LENGTH` characters."""
    forms = {value, value.strip()}
    if "\n" in value or "\r" in value:
        forms.add(value.replace("\r\n", "\n").replace("\n", "\r\n"))
        forms.update(line.strip() for line in value.splitlines())
    for form in tuple(forms):
        forms.add(json.dumps(form)[1:-1])
        forms.add(json.dumps(form, ensure_ascii=False)[1:-1])
    return {form for form in forms if len(form) >= MIN_SECRET_LENGTH}


def _applies(scan: _Pass, lowered: str) -> bool:
    return scan.hint in lowered and (not scan.any_of or any(word in lowered for word in scan.any_of))


@dataclass(frozen=True)
class Redactor:
    # name -> value of the variables left out of child environments. Never in the repr: it holds secrets.
    env_values: Mapping[str, str] = field(repr=False)
    _env_regex: re.Pattern[str] | None = field(init=False, repr=False, compare=False, default=None)
    _env_names: Mapping[str, str] = field(init=False, repr=False, compare=False, default_factory=dict)
    _env_first: frozenset[str] = field(init=False, repr=False, compare=False, default=frozenset())

    def __post_init__(self) -> None:
        # One alternation, longest form first: a secret that contains another one is replaced as a whole, and the
        # placeholders of this pass are never searched again. Equal lengths: by name, so the result is stable.
        usable = sorted(
            ((name, value) for name, value in self.env_values.items() if len(value) >= MIN_SECRET_LENGTH),
            key=lambda item: (-len(item[1]), item[0]),
        )
        names: dict[str, str] = {}
        for name, value in usable:
            for form in sorted(_variants(value)):
                names.setdefault(form, name)  # the same text under two names: the first by the order above
        if names:
            # Placeholders of the pattern pass are matched first only to be skipped: a value like "redacted" must not
            # be found inside them.
            ordered = sorted(names, key=lambda form: (-len(form), form))
            regex = re.compile("|".join([_PLACEHOLDER_SKIP, *(re.escape(form) for form in ordered)]))
            object.__setattr__(self, "_env_regex", regex)
            object.__setattr__(self, "_env_names", names)
            object.__setattr__(self, "_env_first", frozenset(form[0] for form in names))

    def redact(self, text: str) -> tuple[str, int]:
        """`(new text, number of replacements)`."""
        counter = [0]
        lowered = text.lower()
        late = -1  # the count after the URL pass: what the passes behind it change may call for another look at URLs
        for scan in _PASSES:
            if _applies(scan, lowered):
                changed = scan.scan(text, counter)
                if changed != text:
                    text, lowered = changed, changed.lower()
            if scan is _MORE_PASSES[0]:
                late = counter[0]
        if late == -1:
            late = counter[0]
        before_env = counter[0]
        if self._env_regex is not None:
            text = self._redact_env(text, self._env_regex, counter)
            if counter[0] != before_env:
                # A value cut out in front of a pattern (`<secret>sk-...`) ends a word the pattern needed: look again.
                for scan in _PASSES:
                    if _applies(scan, text.lower()):
                        text = scan.scan(text, counter)
        # A value cut out of a URL's authority, or in front of a key name (`<secret>` then `api_key=...`), can make
        # what the new passes skipped a match: look again until nothing changes (a few rounds at most), so that
        # redacting the result changes nothing. The URL pass is cheap and goes again; the parameter pass only when an
        # env value was cut out or the URL pass changed something.
        keys_too = counter[0] != before_env
        for _ in range(3):
            if counter[0] == late:
                break
            late = counter[0]
            if _applies(_MORE_PASSES[0], text.lower()):
                text = _MORE_PASSES[0].scan(text, counter)
            keys_too = keys_too or counter[0] != late
            if keys_too:
                for scan in _MORE_PASSES[1:]:
                    if _applies(scan, text.lower()):
                        text = scan.scan(text, counter)
        return text, counter[0]

    def _redact_env(self, text: str, regex: re.Pattern[str], counter: list[int]) -> str:
        """Every stretch covered by a value, as one span: values that overlap (`abcd1234` and `1234wxyz` in
        `abcd1234wxyz`) leave no tail, and a placeholder of the pattern pass is never touched."""
        names, first = self._env_names, self._env_first
        out: list[str] = []
        done = 0
        position = 0
        while (match := regex.search(text, position)) is not None:
            start, end = match.span()
            name = names.get(match.group())
            if name is None:  # a placeholder: keep it
                position = end
                continue
            inside = start + 1
            while inside < end:  # a value that starts inside this one and ends after it extends the span
                if text[inside] in first:
                    other = regex.match(text, inside)
                    if other is not None and other.end() > end and other.group() in names:
                        end = other.end()
                inside += 1
            counter[0] += 1
            out.append(text[done:start])
            out.append(_placeholder(f"env:{name}"))
            done = position = end
        if not out:
            return text
        out.append(text[done:])
        return "".join(out)
