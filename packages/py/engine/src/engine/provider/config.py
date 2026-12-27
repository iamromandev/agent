"""The `providers` key of the global settings, merged with what `/connect` saved: OpenAI-compatible endpoints. No HTTP.

`{"providers": {"<name>": {"baseURL", "apiKeyEnv"?, "headers"?, "models"?: {"<id>": {"context"?, "vision"?, "cache"?, "reasoning"?, "effort"?}}}}}`.
A bad entry (or one model override) is one escaped launch warning that skips it; the project file's key is ignored
with one warning. Keys are never in the settings: `apiKeyEnv` names a variable of the agent's own environment, and a
header value that looks like a credential must come from `${env:NAME}`."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from sdk.text import escape

from engine.mcp.config import auth_like, bare_url, check_url, env_names, shown_url

if TYPE_CHECKING:
    from engine.provider.connected import Connected

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
OLLAMA = "ollama"
_TEMPLATE = re.compile(r"\$\{([^}]*)\}")
_ENV_REF = re.compile(r"env:([A-Za-z_][A-Za-z0-9_]*)")
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")  # an RFC 7230 token: what httpx and h11 can send
MAX_URL_LENGTH = 2048
# Letters, marks and symbols that show as nothing: fillers, the grapheme joiner, variation selectors
_BLANK = re.compile(r"[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
PROJECT_WARNING = ".agent/settings.json: providers are read from the global settings only; ignored"


@dataclass(frozen=True)
class ModelOverride:
    context: int | None = None
    vision: bool | None = None
    cache: bool | None = None  # prompt-cache markers; None: only for a Claude model on OpenRouter
    reasoning: bool | None = None  # send it back; None: only OpenRouter's `reasoning_details`
    effort: str | None = None  # one of `EFFORTS`; None: not asked for


@dataclass(frozen=True)
class ProviderSpec:
    name: str  # [a-z0-9][a-z0-9-]{0,31}, never "ollama"
    base_url: str  # checked (http only for loopback), without a trailing "/"
    key_env: str | None = None  # apiKeyEnv: the variable is read at each request, never stored here
    headers: tuple[tuple[str, str], ...] = ()  # templates as written: `${env:NAME}` is resolved at each request
    models: Mapping[str, ModelOverride] = field(default_factory=dict)
    connected: bool = False  # it came from `/connect`, not from the settings
    saved_key: bool = False  # and its key is saved: the client has it, never this object

    def shown_url(self) -> str:
        """The base URL as it is shown: no query, fragment or user details, escaped."""
        return shown_url(self.base_url)

    def held_text(self) -> str:
        """`<name>: <URL as shown_url builds it> (key: <VAR>)` (or `saved`) for the trust prompt (raw: the prompt escapes it)."""
        return f"{self.name}: {bare_url(self.base_url)} (key: {'saved' if self.saved_key else self.key_env or 'none'})"

    def env_names(self) -> tuple[str, ...]:
        """The variables this provider reads: the key's, then the headers' `${env:NAME}`, each once."""
        names = [self.key_env] if self.key_env else []
        return tuple(dict.fromkeys([*names, *env_names(dict(self.headers))]))


@dataclass(frozen=True)
class ProvidersSetup:
    specs: tuple[ProviderSpec, ...] = ()  # loaded, by name
    held: tuple[ProviderSpec, ...] = ()  # the global marker was set: parsed, not loaded until trusted
    warnings: tuple[str, ...] = ()  # escaped launch warnings

    @property
    def secret_names(self) -> tuple[str, ...]:
        """Every variable a loaded or held provider reads: stripped from child environments and redacted."""
        return tuple(dict.fromkeys(n for spec in (*self.specs, *self.held) for n in spec.env_names()))

    @classmethod
    def empty(cls) -> ProvidersSetup:
        return cls()


def _headers(raw: object) -> tuple[tuple[str, str], ...] | str:
    if not isinstance(raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw.items()):
        return '"headers" must be an object of strings'
    for key, value in raw.items():
        if not HEADER_NAME.fullmatch(key):
            return f'header "{key}" is not a valid header name'
        if not all(" " <= char <= "~" or char == "\t" for char in _TEMPLATE.sub("", value)):
            return f'header "{key}": the value must be printable ASCII'
        refs = _TEMPLATE.findall(value)
        if any(not _ENV_REF.fullmatch(ref) for ref in refs):
            return f'header "{key}": only ${{env:NAME}} may be used in a value'
        if auth_like(key) and not refs:
            return f'header "{key}" looks like a credential: its value must come from ${{env:NAME}}'
    return tuple(raw.items())


def _override(raw: object) -> ModelOverride | str:
    if not isinstance(raw, dict):
        return "must be an object"
    context: Any = raw.get("context")
    if context is not None and (not isinstance(context, int) or isinstance(context, bool) or context <= 0):
        return '"context" must be a positive whole number'
    vision: Any = raw.get("vision")
    if vision is not None and not isinstance(vision, bool):
        return '"vision" must be true or false'
    cache: Any = raw.get("cache")
    if cache is not None and not isinstance(cache, bool):
        return '"cache" must be true or false'
    reasoning: Any = raw.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, bool):
        return '"reasoning" must be true or false'
    effort: Any = raw.get("effort")
    if effort is not None and effort not in EFFORTS:
        return f'"effort" must be one of {", ".join(EFFORTS)}'
    return ModelOverride(context, vision, cache, reasoning, effort)


def _url_problem(url: str) -> str | None:
    """Why requests can't go to `url`, or None. Never quotes it."""
    if len(url) > MAX_URL_LENGTH:
        return f"the URL must have at most {MAX_URL_LENGTH:,} characters"
    if _BLANK.search(url) or any(unicodedata.category(char)[0] in "CZ" for char in url):
        return "the URL must not contain spaces, control or invisible characters"
    if (reason := check_url(url)) is not None:
        return reason
    if "?" in url or "#" in url:  # request paths are appended to it: a query or fragment would swallow them
        return "the URL must not contain a query or fragment"
    from engine.client.openai import address_problem  # only with an entry: a launch without one doesn't need the client

    return address_problem(url)


def provider_entry(name: str, raw: object, warn: list[str]) -> ProviderSpec | str:
    """The provider for one entry, or what is wrong with it. A bad model override is a warning of its own."""
    if not NAME.fullmatch(name) or name == OLLAMA:
        return f'the name must match [a-z0-9][a-z0-9-]{{0,31}} and must not be "{OLLAMA}"'
    if not isinstance(raw, dict):
        return "must be an object"
    url: Any = raw.get("baseURL")
    if not isinstance(url, str) or not url.strip():
        return '"baseURL" must be a non-empty string'
    if (reason := _url_problem(url.strip())) is not None:
        return f'"baseURL": {reason}'
    key_env: Any = raw.get("apiKeyEnv")
    if key_env is not None and (not isinstance(key_env, str) or not key_env.strip()):
        return '"apiKeyEnv" must be a non-empty string'
    headers = _headers(raw.get("headers", {}))
    if isinstance(headers, str):
        return headers
    models_raw: Any = raw.get("models", {})
    if not isinstance(models_raw, dict):
        return '"models" must be an object'
    models: dict[str, ModelOverride] = {}
    for model_id, value in models_raw.items():
        override = _override(value)
        if isinstance(override, str):
            warn.append(escape(f"settings.json: providers.{name}: models.{model_id}: {override}; ignored"))
        else:
            models[model_id] = override
    return ProviderSpec(name, url.strip().rstrip("/"), key_env.strip() if key_env else None, headers, models)


def hand_written(global_data: Mapping[str, object] | None) -> frozenset[str]:
    """The names the settings define whole (an entry with a `baseURL`, usable or not): `/connect` leaves them alone."""
    entries = global_data.get("providers") if global_data is not None else None
    if not isinstance(entries, dict):
        return frozenset()
    return frozenset(name for name, raw in entries.items() if isinstance(raw, dict) and "baseURL" in raw)


def _connected_spec(entry: Connected) -> ProviderSpec:
    return ProviderSpec(entry.name, entry.base_url, entry.key_env, connected=True, saved_key=entry.key is not None)


def load_providers(
    global_data: Mapping[str, object] | None,
    project_data: Mapping[str, object] | None,
    *,
    held: bool,
    connected: Sequence[Connected] = (),
) -> ProvidersSetup:
    """The providers of the global settings and those of `/connect` (`held`: the global marker is set, so they are parsed
    but not loaded) and the launch warnings. An entry with a `baseURL` replaces the connected provider of its name; one
    with only `models` adds its model settings to it. The project file's `providers` key never adds, replaces or
    changes one."""
    warnings: list[str] = []
    specs: dict[str, ProviderSpec] = {entry.name: _connected_spec(entry) for entry in connected}
    own = hand_written(global_data)
    entries = global_data.get("providers") if global_data is not None else None
    if entries is not None and not isinstance(entries, dict):
        warnings.append('settings.json: "providers" must be an object; ignored')
    elif entries:
        for name in sorted(entries):
            raw: Any = entries[name]
            saved = specs.get(name)
            if saved is not None and name in own:
                warnings.append(f"settings.json: providers.{name} is used instead of the provider of that name connected with /connect")
                del specs[name]
            elif saved is not None and isinstance(raw, dict) and raw.keys() == {"models"}:
                raw = {**raw, "baseURL": saved.base_url}
            entry = provider_entry(name, raw, warnings)
            if isinstance(entry, str):
                warnings.append(escape(f"settings.json: providers.{name}: {entry}"))
            else:
                specs[name] = entry if saved is None or name in own else replace(saved, models=entry.models)
    if project_data is not None and "providers" in project_data:
        warnings.append(PROJECT_WARNING)
    loaded = tuple(specs[name] for name in sorted(specs))
    return ProvidersSetup((), loaded, tuple(warnings)) if held else ProvidersSetup(loaded, (), tuple(warnings))
