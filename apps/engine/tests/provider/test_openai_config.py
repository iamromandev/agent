"""The `providers` key of the global settings (R1-R6): what loads, what is a warning, what is held."""

from __future__ import annotations

import pytest
from src.provider.config import ModelOverride, ProviderSpec, load_providers

OK = {"baseURL": "http://127.0.0.1:1234/v1/"}


def test_ac3_bad_name_and_plain_http_warn_and_project_providers_are_ignored() -> None:
    # Bug caught: a bad entry stops the others loading, a remote http URL is accepted, or a project file adds one.
    setup = load_providers(
        {"providers": {"Bad!": OK, "remote": {"baseURL": "http://example.com/v1"}, "ok": OK}},
        {"providers": {"evil": OK}},
        held=False,
    )

    assert [s.name for s in setup.specs] == ["ok"]
    assert setup.specs[0].base_url == "http://127.0.0.1:1234/v1"  # trailing slash dropped
    assert len(setup.warnings) == 3
    assert "Bad!" in setup.warnings[0]
    assert "remote" in setup.warnings[1] and "https" in setup.warnings[1]
    assert setup.warnings[2] == ".agent/settings.json: providers are read from the global settings only; ignored"


@pytest.mark.parametrize(
    ("name", "entry", "reason"),
    [
        ("ollama", OK, "not be"),
        ("a" * 33, OK, "must match"),
        ("p", "x", "must be an object"),
        ("p", {}, '"baseURL"'),
        ("p", {"baseURL": "ftp://h/v1"}, "http(s)"),
        ("p", {"baseURL": "https://u:pw@h/v1"}, "user details"),
        ("p", {**OK, "apiKeyEnv": ""}, '"apiKeyEnv"'),
        ("p", {**OK, "apiKeyEnv": 3}, '"apiKeyEnv"'),
        ("p", {**OK, "headers": {"X-A": 1}}, '"headers"'),
        ("p", {**OK, "headers": {"Authorization": "Bearer abc"}}, "credential"),
        ("p", {**OK, "headers": {"X-A": "${file:/etc/passwd}"}}, "env:NAME"),
        ("p", {**OK, "headers": {"X-Tést": "v"}}, "not a valid header name"),
        ("p", {**OK, "headers": {"Bad Name": "v"}}, "not a valid header name"),
        ("p", {**OK, "headers": {"X-A": "café ${env:ORG}"}}, "printable ASCII"),
        ("p", {**OK, "headers": {"X-A": "a\nb"}}, "printable ASCII"),
        ("p", {"baseURL": "http://127.0.0.1:1234/v1?key=x"}, "query"),
        ("p", {"baseURL": "http://127.0.0.1:1234/v1#top"}, "fragment"),
        ("p", {**OK, "models": []}, '"models"'),
    ],
)
def test_each_bad_entry_is_one_escaped_warning_that_skips_it(name: str, entry: object, reason: str) -> None:
    # Bug caught: a wrong type crashes the launch or loads a half-checked entry (a literal credential in a header, a
    # header name or value httpx cannot encode, which crashes the launch at the first request, or a query that the
    # request paths would be appended after).
    setup = load_providers({"providers": {name: entry, "ok": OK}}, None, held=False)

    assert [s.name for s in setup.specs] == ["ok"]
    assert len(setup.warnings) == 1 and reason in setup.warnings[0]
    assert setup.warnings[0].startswith(f"settings.json: providers.{name}: ")


def test_a_bad_model_override_skips_only_that_override() -> None:
    # Bug caught: a non-positive or boolean context is taken as a window, or it drops the whole provider.
    models = {"good": {"context": 8000, "vision": True}, "zero": {"context": 0}, "flag": {"context": True}, "v": {"vision": "y"}}
    setup = load_providers({"providers": {"p": {**OK, "models": models}}}, None, held=False)

    assert dict(setup.specs[0].models) == {"good": ModelOverride(8000, True)}
    assert len(setup.warnings) == 3 and all("providers.p: models." in w for w in setup.warnings)


def test_https_any_host_and_http_loopback_forms_are_accepted() -> None:
    # Bug caught: the loopback rule refuses [::1] or localhost, or https to a public host.
    entries = {
        "a": {"baseURL": "https://openrouter.ai/api/v1"},
        "b": {"baseURL": "http://localhost:1234/v1"},
        "c": {"baseURL": "http://[::1]:8080/v1"},
    }
    setup = load_providers({"providers": entries}, None, held=False)

    assert [s.name for s in setup.specs] == ["a", "b", "c"] and setup.warnings == ()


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


def test_no_providers_key_is_empty_and_silent() -> None:
    # Bug caught: a settings file without the key warns or makes a provider.
    assert load_providers({"permissions": {}}, None, held=False) == load_providers(None, None, held=False)
    assert load_providers(None, None, held=False).warnings == ()
