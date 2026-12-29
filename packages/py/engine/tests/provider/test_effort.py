"""`/effort` below the app: the choice in the provider, the levels in the model list, and that every request to the model
carries the choice (AC14-AC20)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest
from sdk.models import CatalogError
from sdk.provider import Message
from sdk.tools.base import ToolContext

from engine.agents.loader import AgentDef, Agents
from engine.client.ollama import OllamaClient
from engine.client.openai import OpenAIClient
from engine.loop import Agent
from engine.provider.config import ModelOverride, ProviderSpec
from engine.provider.effort import ListedEfforts, listed_efforts
from engine.provider.ollama import OllamaProvider
from engine.provider.openai import OpenAICatalog, OpenAIProvider
from engine.provider.router import RoutedCatalog, RoutedProvider
from engine.testing.fakes import FakeCatalog, RecordingApprover
from engine.tools import default_tools, read_only_tools
from tests.fixtures.openai_server import FakeOpenAI, Reply, serve_openai, sse, status

ROUTER, GATEWAY = "https://openrouter.ai/api/v1", "https://gateway.test/v1"
SEVEN = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


def _provider(fake: FakeOpenAI, base_url: str = ROUTER, name: str = "or", **efforts: str) -> OpenAIProvider:
    """A provider configured with `base_url` whose requests reach `fake`; `efforts` are its models' settings."""
    spec = ProviderSpec(name, base_url, models={m: ModelOverride(effort=e) for m, e in efforts.items()})
    return OpenAIProvider(OpenAIClient(ProviderSpec(name, fake.url), {}), spec, "m1", 4096)


def _routed(providers: dict[str, OpenAIProvider], model: str) -> RoutedProvider:
    return RoutedProvider(OllamaProvider(OllamaClient("http://127.0.0.1:1"), "", 4096), providers, model, 4096)


async def _asked(fake: FakeOpenAI, provider: OpenAIProvider | RoutedProvider) -> dict[str, Any]:
    """What one request asks for in the way of effort."""
    fake.chat.append(sse("text"))
    _ = [e async for e in provider.stream([Message("user", "hi")], [])]
    return _effort_of(fake.chats()[-1])


def _effort_of(body: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in body.items() if key.startswith("reasoning")}


async def test_the_choice_wins_over_the_settings_until_it_is_taken_back() -> None:
    # Bug caught (AC14, AC16, AC18): the settings' level is still sent, `default` leaves the choice or drops the setting
    # too, or a provider gets the field of the other kind.
    with serve_openai() as fake:
        for base_url, sent in (
            (ROUTER, lambda level: {"reasoning": {"effort": level}}),
            (GATEWAY, lambda level: {"reasoning_effort": level}),
        ):
            configured, plain = _provider(fake, base_url, m1="high"), _provider(fake, base_url)
            configured.choose_effort("low")
            plain.choose_effort("none")
            assert (configured.effort(), plain.effort()) == (("low", "high"), ("none", None))
            assert await _asked(fake, configured) == sent("low") and await _asked(fake, plain) == sent("none")
            configured.choose_effort(None)
            plain.choose_effort(None)
            assert (configured.effort(), plain.effort()) == ((None, "high"), (None, None))
            assert await _asked(fake, configured) == sent("high") and await _asked(fake, plain) == {}


async def test_each_model_keeps_its_own_choice_until_its_provider_is_replaced() -> None:
    # Bug caught (AC20, R18): a switch carries the level to another model or loses it, a provider of another name with the
    # same model gets it, one connected again still has it, or an Ollama model takes one.
    with serve_openai() as fake:
        routed = _routed({"or": _provider(fake), "gw": _provider(fake, GATEWAY, "gw")}, "or/m1")
        routed.choose_effort("low")
        for model, expected in (("or/m2", {}), ("gw/m1", {}), ("or/m1", {"reasoning": {"effort": "low"}})):
            routed.switch(model, 4096)
            assert await _asked(fake, routed) == expected, model
        routed.add("or", _provider(fake))
        assert routed.model == "or/m1" and routed.effort() == (None, None) and await _asked(fake, routed) == {}
        routed.switch("llama", 4096)
        routed.choose_effort("low")
        assert routed.effort() is None


def test_the_levels_of_a_model_come_from_its_entry() -> None:
    # Bug caught (AC15, AC17, NFR5): `none` is offered to a model that must think, text of the server becomes a level, a
    # model without the setting is offered some, or an odd type breaks the command.
    hostile = ["[red]low[/]", "low\x1b[31m", ["low"], {"low": 1}, "medium"]
    cases: list[tuple[object, ListedEfforts]] = [
        ({"supported_efforts": ["low", "max", "high", "low"], "default_effort": "high"}, ListedEfforts(("max", "high", "low"), "high")),
        ({"supported_efforts": ["high", "none"], "mandatory": True}, ListedEfforts(("high",), None)),
        ({"supported_efforts": ["high", "none"], "mandatory": "yes"}, ListedEfforts(("high", "none"), None)),
        ({"supported_efforts": None, "default_effort": "turbo"}, ListedEfforts(SEVEN, None)),
        ({"supported_efforts": None, "mandatory": True}, ListedEfforts(SEVEN[:-1], None)),
        ({"supported_efforts": hostile, "default_effort": ["low"]}, ListedEfforts(("medium",), None)),
        # nothing in it that can be used: all of them, said to be a guess
        ({"supported_efforts": ["[red]low[/]"], "default_effort": "low"}, ListedEfforts(SEVEN, "low", stated=False)),
        ({"supported_efforts": "low", "mandatory": True}, ListedEfforts(SEVEN[:-1], None, stated=False)),
        ({"mandatory": False}, ListedEfforts((), None)),
        (None, ListedEfforts((), None)),
        ("low", ListedEfforts((), None)),
    ]
    for reasoning, expected in cases:
        assert listed_efforts({"id": "m1", "reasoning": reasoning}) == expected, reasoning
    assert listed_efforts({"id": "m1"}) == ListedEfforts((), None)


async def test_only_openrouters_list_says_which_levels_a_model_takes() -> None:
    # Bug caught (AC16, NFR2): a model that the list doesn't hold counts as one without the setting, another provider's list
    # is downloaded or believed, or a list that never comes keeps the command waiting.
    entries = {"data": [{"id": "m1", "reasoning": {"supported_efforts": ["low"]}}, {"id": "bare"}]}

    def catalog(fake: FakeOpenAI, base_url: str) -> RoutedCatalog:
        client = OpenAIClient(ProviderSpec("or", fake.url), {})
        client.spec = ProviderSpec("or", base_url)
        return RoutedCatalog(FakeCatalog(["llama"]), {"or": OpenAICatalog(client)})

    with serve_openai(models=entries) as fake:
        listed = catalog(fake, ROUTER)
        assert await listed.efforts("or/m1") == ListedEfforts(("low",), None)
        assert await listed.efforts("or/bare") == ListedEfforts((), None)
        assert await listed.efforts("or/gone") is None and await listed.efforts("llama") is None
        assert fake.paths() == ["/v1/models"]
        assert await catalog(fake, GATEWAY).efforts("or/m1") is None and fake.paths() == ["/v1/models"]
    with serve_openai(replies={"/v1/models": status(500)}) as fake, pytest.raises(CatalogError, match="or: HTTP 500"):
        await catalog(fake, ROUTER).efforts("or/m1")

    class Hanging(FakeCatalog):
        async def efforts(self, name: str) -> None:
            await asyncio.sleep(60)

    with pytest.raises(CatalogError, match=r"or did not answer within 0\.05 s"):
        await RoutedCatalog(FakeCatalog(), {"or": Hanging()}, 0.05).efforts("or/m1")


async def test_ac19_subagents_and_compactions_send_the_choice_of_the_model_they_run_on(ctx: ToolContext) -> None:
    # Bug caught (R17): a subagent pinned to a model forgets what was chosen for it or gets its parent's, or a compaction is
    # sent with the settings' level.
    def delegate(agent: str) -> Reply:
        arguments = json.dumps({"description": "d", "prompt": "p", "agent": agent})
        calls = [{"index": 0, "id": f"to-{agent}", "function": {"name": "task", "arguments": arguments}}]
        return Reply(body=f"data: {json.dumps({'choices': [{'delta': {'tool_calls': calls}}]})}\n\ndata: [DONE]\n\n".encode())

    def agent_on(name: str) -> AgentDef:
        return AgentDef(name, name, "You help.", ("read",), None, f"or/{name}", "global", ctx.workspace / f"{name}.md")

    names = ("m1", "m2", "m3")
    with serve_openai(chat=[*(reply for name in names for reply in (delegate(name), sse("text"))), sse("text"), sse("text")]) as fake:
        routed = _routed({"or": _provider(fake, m1="high")}, "or/m2")
        routed.choose_effort("max")
        routed.switch("or/m1", 100_000)
        routed.choose_effort("low")
        agent = Agent(
            routed,
            default_tools(),
            RecordingApprover(None),
            ctx,
            5,
            task_tools=read_only_tools(None),
            agents=Agents({name: agent_on(name) for name in names}, ()),
            compact_keep_turns=1,
        )
        for text in ("old", "last"):
            agent._record(Message("user", text))
            agent._record(Message("assistant", "ok"))
        await agent.run_turn("go", lambda event: None)
        await agent.compact(lambda event: None)
        bodies = fake.chats()

    sent = [(body["model"], body.get("reasoning", {}).get("effort")) for body in bodies]
    assert sent[1:6:2] == [("m1", "low"), ("m2", "max"), ("m3", None)]  # the subagents
    assert [*sent[:6:2], *sent[6:]] == [("m1", "low")] * 5
    assert "tools" in bodies[6] and "tools" not in bodies[7]  # the last one is the summary
