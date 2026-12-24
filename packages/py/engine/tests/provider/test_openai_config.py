"""The `providers` key of the global settings (R1-R6): what loads, what is a warning, what is held."""

from __future__ import annotations

from engine.provider.config import ProviderSpec, load_providers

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


def test_a_models_cache_setting_loads_and_a_bad_one_is_one_warning_that_skips_the_model() -> None:
    # Bug caught: `"yes"` turns caching on or crashes the launch, or `false` is read as unset.
    models = {"on": {"cache": True}, "off": {"cache": False}, "unset": {}, "bad": {"cache": "yes"}}
    setup = load_providers({"providers": {"p": {**OK, "models": models}}}, None, held=False)

    assert {name: m.cache for name, m in setup.specs[0].models.items()} == {"on": True, "off": False, "unset": None}
    assert setup.warnings == ('settings.json: providers.p: models.bad: "cache" must be true or false; ignored',)
