"""Model names: `provider/model` picks a configured provider, everything else is Ollama's (R8, R9, AC4)."""

from __future__ import annotations

import pytest
from src.provider.names import Route, route, unknown_prefix


@pytest.mark.parametrize(
    ("name", "providers", "expected"),
    [
        ("qwen3:8b", {"fake"}, Route("ollama", "qwen3:8b")),
        ("hf.co/u/m", {"fake"}, Route("ollama", "hf.co/u/m")),
        ("nope/x", {"fake"}, Route("ollama", "nope/x")),
        ("ollama/qwen3", {"fake"}, Route("ollama", "qwen3")),
        ("ollama/library/x", {"library"}, Route("ollama", "library/x")),
        ("fake/m1", {"fake"}, Route("fake", "m1")),
        ("library/x", set(), Route("ollama", "library/x")),
        ("library/x", {"library"}, Route("library", "x")),
        ("openrouter/anthropic/claude", {"openrouter"}, Route("openrouter", "anthropic/claude")),
    ],
)
def test_route(name: str, providers: set[str], expected: Route) -> None:
    # Bug caught: any `x/y` goes to a provider, `ollama/` is not stripped, or a nested id is cut at its second `/`.
    assert route(name, providers) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [("nope/x", "nope"), ("hf.co/u/m", None), ("fake/m1", None), ("ollama/x", None), ("qwen3:8b", None), ("Up/x", None)],
)
def test_unknown_prefix_only_for_a_provider_shaped_prefix_that_is_not_configured(name: str, expected: str | None) -> None:
    # Bug caught: `hf.co/u/m` (an ordinary Ollama name) warns, or a typo'd provider is silent.
    assert unknown_prefix(name, {"fake"}) == expected
