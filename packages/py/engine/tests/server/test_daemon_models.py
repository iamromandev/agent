"""The daemon's models: the plain list stays an array, `?detailed=1` adds the provider failure lines (R18), and a
switch never reaches another session's running turn."""

from __future__ import annotations

import asyncio

from engine.client.openai import OpenAIClient
from engine.host.session import OTHER_SESSION
from engine.provider.config import ProviderSpec
from engine.provider.openai import OpenAICatalog
from engine.provider.router import RoutedCatalog
from engine.testing.fakes import FakeCatalog
from tests.fixtures.openai_server import refused_url, serve_openai


async def test_detailed_models_carry_the_failure_lines_and_the_plain_list_stays_an_array(serve) -> None:
    # Bug caught: the failure lines change the plain wire shape (an older client breaks), or are lost for a new one.
    served = await serve()
    listed = {"data": [{"id": "m1", "supported_parameters": ["tools"]}, {"id": "mute", "supported_parameters": []}]}
    with serve_openai(models=listed) as ok, refused_url() as down:
        clients = [OpenAIClient(ProviderSpec("ok", ok.url), {}), OpenAIClient(ProviderSpec("down", down), {})]
        served.daemon.rt.catalog = RoutedCatalog(FakeCatalog(["fake"]), {c.spec.name: OpenAICatalog(c, 0.4) for c in clients}, 0.4)
        http = served.client("A")
        try:
            plain = await http.get("/v1/models")
            detailed = await http.get("/v1/models", params={"detailed": "1"})
        finally:
            for client in clients:
                await client.aclose()
    assert [m["name"] for m in plain.json()] == ["fake", "ok/m1"]  # not the one that can't call tools
    assert {key for row in plain.json() for key in row} == {"name", "size", "parameters", "context_length"}
    body = detailed.json()
    assert [m["name"] for m in body["models"]] == ["fake", "ok/m1"]
    assert len(body["failures"]) == 1 and body["failures"][0].startswith("down: could not list models")


class HeldCatalog(FakeCatalog):
    """`context_length`, the last lookup of a switch, waits for `release`."""

    def __init__(self) -> None:
        super().__init__(["fake", "other:7b"])
        self.asked = asyncio.Event()
        self.release = asyncio.Event()

    async def context_length(self, name: str) -> int | None:
        self.asked.set()
        await self.release.wait()
        return await super().context_length(name)


async def test_a_switch_is_refused_when_another_session_starts_a_turn_during_the_lookup(serve) -> None:
    # Bug caught: the other sessions are checked only before the catalog is asked, so a turn that starts meanwhile
    # changes model midway (the provider is shared).
    served = await serve()
    catalog = HeldCatalog()
    http = served.client("A")
    mine, other = [(await served.open(http))["session_id"] for _ in range(2)]
    before = served.provider.model
    hosts = served.daemon.hosts
    hosts[mine].catalog = catalog

    switch = asyncio.create_task(http.post(f"/v1/sessions/{mine}/model", json={"name": "other:7b"}))
    await asyncio.wait_for(catalog.asked.wait(), 5)
    with hosts[other].hold_claim_for_test("turn"):
        catalog.release.set()
        refused = (await switch).json()
        assert served.provider.model == before
    assert refused == {"notices": [{"level": "warn", "text": OTHER_SESSION}], "model": None, "window": None}

    switched = (await http.post(f"/v1/sessions/{mine}/model", json={"name": "other:7b"})).json()  # the turn is over
    assert switched["model"] == served.provider.model == "other:7b"
