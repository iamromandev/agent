"""API keys in memory. A key is only ever inside one of these objects, whose `repr` hides it: a crash screen and a log
print local variables."""

from __future__ import annotations

from sdk.guardrails.env import MIN_SECRET_LENGTH

MAX_KEY_LENGTH = 4096
_MASK = "…"


class Secret:
    """A key's text. Compared by identity, so nothing can probe it."""

    __slots__ = ("_text",)

    def __init__(self, text: str) -> None:
        self._text = text

    def reveal(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f"Secret({_MASK})"


class SavedKey:
    """The key a client sends, until `clear`: every request asks for it, so none can carry it afterwards."""

    __slots__ = ("_secret",)

    def __init__(self, secret: Secret) -> None:
        self._secret: Secret | None = secret

    def get(self) -> str:
        """The key; "" once cleared."""
        return "" if self._secret is None else self._secret.reveal()

    def clear(self) -> None:
        self._secret = None

    def __repr__(self) -> str:
        return f"SavedKey({_MASK if self._secret is not None else 'cleared'})"


def clean_key(text: str) -> Secret:
    """The key in `text`, without the spaces and line ends around it. Raises `ValueError` with a reason that never quotes
    the text."""
    key = text.strip()
    if not key:
        raise ValueError("no key was given")
    if any(char.isspace() for char in key):
        raise ValueError("the key must not contain spaces")
    if not all("!" <= char <= "~" for char in key):
        raise ValueError("the key must be printable ASCII")
    if len(key) < MIN_SECRET_LENGTH:
        raise ValueError(f"the key must have at least {MIN_SECRET_LENGTH} characters")
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError(f"the key must have at most {MAX_KEY_LENGTH:,} characters")
    return Secret(key)


def key_label(provider: str) -> str:
    """What a redacted key of `provider` is called: `[redacted:env:<label>]`."""
    return f"{provider.upper().replace('-', '_')}_API_KEY"
