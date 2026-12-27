"""How large a context window each model gets: Ollama's cap, a hosted model's own length, `AGENT_NUM_CTX` (R18, AC15)."""

from __future__ import annotations

from engine.provider.windows import Windows
from engine.testing.fakes import FakeCatalog


def _hosted(name: str) -> bool:
    return name.startswith("fake/")


TABLE = [  # name, AGENT_NUM_CTX, set by the user, context length -> window, how a warning names the one for no length
    ("qwen", 8192, False, 32_768, 8192, "AGENT_NUM_CTX (8192)"),
    ("qwen", 8192, False, 4096, 4096, "AGENT_NUM_CTX (8192)"),
    ("qwen", 16_000, True, None, 16_000, "AGENT_NUM_CTX (16000)"),
    ("fake/m", 8192, False, 200_000, 200_000, "32768 tokens"),
    ("fake/m", 8192, False, None, 32_768, "32768 tokens"),
    ("fake/m", 16_000, True, 200_000, 16_000, "AGENT_NUM_CTX (16000)"),
    ("fake/m", 16_000, True, None, 16_000, "AGENT_NUM_CTX (16000)"),
    ("fake/m", 100_000, True, None, 32_768, "32768 tokens"),
]


def test_the_window_of_a_model() -> None:
    # Bug caught: the default 8,192 caps a hosted model, an unset cap lets an Ollama model allocate its full length,
    # or a set `AGENT_NUM_CTX` stops being the upper limit.
    for name, num_ctx, explicit, length, window, fallback in TABLE:
        windows = Windows(num_ctx, explicit, _hosted)
        assert (windows.resolve(name, length), windows.fallback(name)) == (window, fallback), (name, num_ctx, length)


async def test_a_child_model_never_inherits_a_hosted_window_on_ollama() -> None:
    # Bug caught: an Ollama child of a 200,000-token parent asks Ollama to allocate 200,000 tokens, a hosted child is
    # squeezed into its Ollama parent's window, or an ordinary Ollama child costs a request it did not before.
    catalog = FakeCatalog([], lengths={"fake/big": 200_000, "small": 4096})
    catalog.fail_length = {"fake/broken"}
    windows = Windows(8192, False, _hosted, catalog)

    assert await windows.child("small", "qwen", 6000) == 6000
    assert await windows.child("small", "fake/big", 200_000) == 8192
    assert catalog.length_calls == []  # neither asked Ollama anything
    assert await windows.child("fake/big", "qwen", 8192) == 200_000
    assert await windows.child("fake/broken", "fake/big", 200_000) == 32_768
