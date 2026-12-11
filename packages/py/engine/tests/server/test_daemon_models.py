"""The daemon's model list: the plain array stays as it was; `?detailed=1` adds the provider failure lines (R18)."""

from __future__ import annotations

from engine.client.openai import OpenAIClient
from engine.provider.config import ProviderSpec
from engine.provider.openai import OpenAICatalog
from engine.provider.router import RoutedCatalog
from engine.testing.fakes import FakeCatalog
from tests.fixtures.openai_server import refused_url, serve_openai


async def test_detailed_models_carry_the_failure_lines_and_the_plain_list_stays_an_array(serve) -> None:
    # Bug caught: the failure lines change the plain wire shape (an older client breaks), or are lost for a new one.
    served = await serve()
    with serve_openai() as ok, refused_url() as down:
        clients = [OpenAIClient(ProviderSpec("ok", ok.url), {}), OpenAIClient(ProviderSpec("down", down), {})]
        served.daemon.rt.catalog = RoutedCatalog(FakeCatalog(["fake"]), {c.spec.name: OpenAICatalog(c, 0.4) for c in clients}, 0.4)
        http = served.client("A")
        try:
            plain = await http.get("/v1/models")
            detailed = await http.get("/v1/models", params={"detailed": "1"})
        finally:
            for client in clients:
                await client.aclose()
    assert [m["name"] for m in plain.json()] == ["fake", "ok/m1"]
    body = detailed.json()
    assert [m["name"] for m in body["models"]] == ["fake", "ok/m1"]
    assert len(body["failures"]) == 1 and body["failures"][0].startswith("down: could not list models")
