"""The daemon's model list: the plain array stays as it was; `?detailed=1` adds the provider failure lines (R18)."""

from __future__ import annotations

from src.client.openai import OpenAIClient
from src.provider.config import ProviderSpec
from src.provider.openai import OpenAICatalog
from src.provider.router import RoutedCatalog
from src.testing.fakes import FakeCatalog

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


async def test_shared_lengths_come_with_the_listing_and_lookups_reuse_it(serve) -> None:
    # Bug caught: in `--shared`, every `/v1/model-length` downloads the provider's whole `/models` list again.
    served = await serve()
    models = {"data": [{"id": f"m{i}", "context_length": 100 + i} for i in range(5)]}
    with serve_openai(models=models) as ok:
        client = OpenAIClient(ProviderSpec("ok", ok.url), {})
        served.daemon.rt.catalog = RoutedCatalog(FakeCatalog(["fake"]), {"ok": OpenAICatalog(client, 0.4)}, 0.4)
        http = served.client("A")
        try:
            detailed = await http.get("/v1/models", params={"detailed": "1"})
            lengths = [(await http.get("/v1/model-length", params={"name": f"ok/m{i}"})).json() for i in range(5)]
        finally:
            await client.aclose()
    assert [m["context_length"] for m in detailed.json()["models"]] == [None, 100, 101, 102, 103, 104]
    assert lengths == [{"context_length": 100 + i} for i in range(5)]
    assert ok.paths().count("/v1/models") == 1
