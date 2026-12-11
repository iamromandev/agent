"""Which backend a model name goes to: `<provider>/<id>` for a configured provider, else Ollama. Pure."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from engine.provider.config import NAME, OLLAMA


@dataclass(frozen=True)
class Route:
    backend: str  # "ollama" or a provider name
    wire: str  # the model id sent on the wire


def route(name: str, providers: Collection[str]) -> Route:
    """`ollama/<id>` is Ollama's `<id>`; `<p>/<rest>` is provider `p`'s `<rest>` when `p` is configured (and loaded);
    any other name, `hf.co/u/m` and `library/x` included, goes to Ollama as it is."""
    prefix, slash, rest = name.partition("/")
    if slash and prefix == OLLAMA:
        return Route(OLLAMA, rest)
    if slash and prefix in providers:
        return Route(prefix, rest)
    return Route(OLLAMA, name)


def unknown_prefix(name: str, providers: Collection[str]) -> str | None:
    """The prefix of `name` when it looks like a provider (`x/y`, `x` shaped like a provider name, not `ollama`) but no
    such provider is loaded; else None. `hf.co/u/m` has a `.`, so it is an ordinary Ollama name."""
    prefix, slash, _ = name.partition("/")
    if slash and NAME.fullmatch(prefix) and prefix != OLLAMA and prefix not in providers:
        return prefix
    return None
