"""The `providers` key of the global settings (R1-R6): what loads, what is a warning, what is held."""

from __future__ import annotations

import pytest

from engine.provider.config import ProviderSpec, load_providers
from engine.provider.connected import Connected
from engine.provider.keys import Secret

OK = {"baseURL": "http://127.0.0.1:1234/v1/"}


BAD_ENTRIES = [
    ("ollama", OK, "not be"),
    ("p", {}, '"baseURL"'),
    ("p", {"baseURL": "https://u:pw@h/v1"}, "user details"),
    ("p", {**OK, "apiKeyEnv": ""}, '"apiKeyEnv"'),
    ("p", {**OK, "apiKeyEnv": 3}, '"apiKeyEnv"'),
    ("p", {**OK, "headers": {"Authorization": "Bearer abc"}}, "credential"),
    ("p", {**OK, "headers": {"Bad Name": "v"}}, "not a valid header name"),
    ("p", {"baseURL": "http://127.0.0.1:1234/v1?key=x"}, "query"),
    *(("p", {"baseURL": f"https://{url}"}, "invisible") for url in (
        "h.example/a b", "h\tost.example/v1", "h.example/v1\x00x", "\u200bh.example/v1", "h.example/\u3164v1", "h.example/\u202ev1",
    )),
    ("p", {"baseURL": "https://h.example/" + "a" * 2048}, "2,048"),
    ("p", {"baseURL": "https://xn--/v1"}, "can't use this address"),  # httpx fails only when a request is sent
    ("p", {"baseURL": "https://\u0301.example/v1"}, "can't use this address"),
]


def test_each_bad_entry_is_one_escaped_warning_that_skips_it() -> None:
    # Bug caught: a wrong type crashes the launch or loads a half-checked entry (a literal credential in a header, a
    # header name httpx cannot encode, or a query that the request paths would be appended after).
    failures = []
    for name, entry, reason in BAD_ENTRIES:
        setup = load_providers({"providers": {name: entry, "ok": OK}}, None, held=False)
        good = [s.name for s in setup.specs] == ["ok"] and len(setup.warnings) == 1
        if not good or reason not in setup.warnings[0] or not setup.warnings[0].startswith(f"settings.json: providers.{name}: "):
            failures.append((name, entry, setup.warnings))
    assert not failures, failures


def test_held_providers_are_parsed_but_not_loaded_and_their_secrets_still_count() -> None:
    # Bug caught: a held provider is used before trust, or its key escapes the env filter while held.
    entry = {**OK, "apiKeyEnv": "MY_LLM", "headers": {"X-Org": "${env:ORG_ID}"}}
    setup = load_providers({"providers": {"p": entry}}, None, held=True)

    assert setup.specs == () and [s.name for s in setup.held] == ["p"]
    assert setup.secret_names == ("MY_LLM", "ORG_ID")
    assert setup.held[0].headers == (("X-Org", "${env:ORG_ID}"),)


def test_the_held_trust_row_shows_the_url_as_everywhere_else() -> None:
    # Bug caught: the trust row rebuilds the URL its own way (host case, default port, user details), so it drifts
    # from what `/providers` and the errors show for the same provider.
    spec = ProviderSpec("p", "https://Api.Example.COM:8443/v1", key_env="K")
    assert spec.held_text() == "p: https://api.example.com:8443/v1 (key: K)"
    assert spec.held_text() == f"p: {spec.shown_url()} (key: K)"


@pytest.mark.parametrize(
    ("key", "good", "bad", "reason"),
    [
        ("cache", (True, False), "yes", "must be true or false"),
        ("reasoning", (True, False), 1, "must be true or false"),
        ("effort", ("high", "none"), "huge", "must be one of none, minimal, low, medium, high, xhigh, max"),
    ],
)
def test_a_model_setting_loads_and_a_bad_one_is_one_warning_that_skips_the_model(
    key: str, good: tuple[object, object], bad: object, reason: str
) -> None:
    # Bug caught: a bad value turns the feature on or crashes the launch, or `false` is read as unset.
    models = {"on": {key: good[0]}, "off": {key: good[1]}, "unset": {}, "bad": {key: bad}}
    setup = load_providers({"providers": {"p": {**OK, "models": models}}}, None, held=False)

    loaded = {name: getattr(m, key) for name, m in setup.specs[0].models.items()}
    assert loaded == {"on": good[0], "off": good[1], "unset": None}
    assert setup.warnings == (f'settings.json: providers.p: models.bad: "{key}" {reason}; ignored',)


def test_a_connected_provider_joins_the_settings_and_a_hand_written_one_wins() -> None:
    # Bug caught (R16, AC13): the connected key goes to the hand-written address, the user's own entry is ignored, or
    # model settings for a connected provider are an error.
    connected = [Connected(name, "https://c.example/v1", Secret("fake-key-0123456789")) for name in ("mine", "plain", "tuned", "odd")]
    entries = {"mine": {**OK, "apiKeyEnv": "K"}, "tuned": {"models": {"m": {"context": 5000}}}, "odd": {"apiKeyEnv": "K"}}
    setup = load_providers({"providers": {**entries, "alone": {"models": {}}}}, None, held=False, connected=connected)

    mine, odd, plain, tuned = setup.specs
    assert (mine.base_url, mine.connected, mine.saved_key, mine.key_env) == ("http://127.0.0.1:1234/v1", False, False, "K")
    for spec in (odd, plain, tuned):
        assert (spec.base_url, spec.connected, spec.saved_key, spec.key_env) == ("https://c.example/v1", True, True, None)
    assert tuned.models["m"].context == 5000 and not plain.models
    assert plain.held_text() == "plain: https://c.example/v1 (key: saved)"
    assert setup.warnings == (
        'settings.json: providers.alone: "baseURL" must be a non-empty string',
        "settings.json: providers.mine is used instead of the provider of that name connected with /connect",
        'settings.json: providers.odd: "baseURL" must be a non-empty string',
    )
    held = load_providers(None, None, held=True, connected=connected[:1])
    assert held.specs == () and [spec.name for spec in held.held] == ["mine"]
