"""`/providers`: what is configured, whether each key variable is set, never a value (R26, AC12)."""

from __future__ import annotations

from engine.info import providers_summary
from engine.provider.config import load_providers
from engine.provider.connected import Connected
from engine.provider.keys import Secret

SECRET = "s3cretvalue123"


def _setup(entries: dict, *, held: bool = False):
    return load_providers({"providers": entries}, None, held=held)


def test_a_loaded_provider_shows_its_url_key_state_and_overrides_but_not_the_key() -> None:
    # Bug caught: the key's value leaks into the listing, or a set/unset variable is reported the wrong way round.
    setup = _setup(
        {
            "fake": {"baseURL": "http://127.0.0.1:1234/v1", "apiKeyEnv": "MY_LLM", "models": {"m1": {"context": 8000}, "m2": {}}},
            "bare": {"baseURL": "http://localhost:8080/v1"},
            "off": {"baseURL": "https://api.example.com/v1", "apiKeyEnv": "OTHER_KEY"},
        }
    )
    text = providers_summary(setup, {"MY_LLM": SECRET})
    assert text.splitlines() == [
        "bare http://localhost:8080/v1 key: none models: 0 overrides",
        "fake http://127.0.0.1:1234/v1 key: MY_LLM (set) models: 2 overrides",
        "off https://api.example.com/v1 key: OTHER_KEY (not set) models: 0 overrides",
    ]
    assert SECRET not in text


def test_a_connected_provider_is_marked_and_shows_only_what_kind_of_key_it_has() -> None:
    # Bug caught (R17, AC14): the saved key is shown, or a saved key reads as no key.
    url = "https://c.example/v1"
    connected = [Connected("a", url, Secret(SECRET)), Connected("b", url, key_env="MY_LLM"), Connected("c", url)]
    text = providers_summary(load_providers(None, None, held=False, connected=connected), {"MY_LLM": "x"})
    assert text.splitlines() == [
        "a https://c.example/v1 connected key: saved models: 0 overrides",
        "b https://c.example/v1 connected key: MY_LLM (set) models: 0 overrides",
        "c https://c.example/v1 connected key: none models: 0 overrides",
    ]
