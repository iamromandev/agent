"""The OpenAI-compatible HTTP client against a local fake server: SSE, errors, redirects, key secrecy, cancel."""

from __future__ import annotations

import pytest

from engine.client.openai import OpenAIClient, OpenAIUnreachable
from engine.provider.config import ProviderSpec
from tests.fixtures.openai_server import refused_url

KEY = "sk-test-0123456789abcdef"
ENV = {"FAKE_KEY": KEY, "ORG": "org-42"}


def _client(url: str, env: dict[str, str] | None = None, **spec: object) -> OpenAIClient:
    return OpenAIClient(ProviderSpec("fake", url, "FAKE_KEY", **spec), ENV if env is None else env)  # ty: ignore[invalid-argument-type]


async def _chat(client: OpenAIClient) -> list[dict]:
    try:
        return [chunk async for chunk in client.chat({"model": "m1", "messages": []})]
    finally:
        await client.aclose()


async def test_connection_refused_is_unreachable_with_the_shown_url() -> None:
    # Bug caught: a connect failure is a generic error, so the user is not told the server is down.
    with refused_url() as url, pytest.raises(OpenAIUnreachable) as info:
        await _chat(_client(url))

    assert str(info.value) == f"cannot reach fake at {url}"
