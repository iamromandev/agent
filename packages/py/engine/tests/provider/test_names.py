"""Model names: `provider/model` picks a configured provider, everything else is Ollama's (R8, R9, AC4)."""

from __future__ import annotations

from engine.provider.names import unknown_prefix


def test_unknown_prefix_only_for_a_provider_shaped_prefix_that_is_not_configured() -> None:
    # Bug caught: `hf.co/u/m` (an ordinary Ollama name) warns, or a typo'd provider is silent.
    for name, expected in (("nope/x", "nope"), ("hf.co/u/m", None)):
        assert unknown_prefix(name, {"fake"}) == expected
