"""What `/connect` and `/disconnect` change during a run: the private file, the provider clients, the router, the
catalog and the redactor. UI-free: the app shows the dialogs and switches the model.

Every change goes to the file first; when that fails, nothing else changes."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from sdk.guardrails.redact import Redactor
from sdk.guardrails.setup import Guardrails

from engine.client.openai import OpenAIClient, OpenAIError
from engine.config.settings import Settings, get_settings
from engine.host.session import offered, uninterrupted
from engine.provider.config import NAME, OLLAMA, ProviderSpec, ProvidersSetup, hand_written, load_providers
from engine.provider.connected import Connected, ConnectedStore, StoreRefused, add_secret, checked, with_saved_keys
from engine.provider.keys import SavedKey
from engine.provider.names import route
from engine.provider.openai import OpenAICatalog, OpenAIProvider
from engine.provider.presets import PRESETS
from engine.provider.router import RoutedCatalog, RoutedProvider
from engine.provider.windows import UNKNOWN_HOSTED

if TYPE_CHECKING:
    from sdk.models import ModelInfo

    from engine.permissions.setup import PermissionSetup

CHECK_TIMEOUT = 10.0  # seconds the server has to accept a key
Draft = Connected  # what the dialogs collected: checked and saved as it is


class Connections:
    def __init__(
        self,
        store: ConnectedStore,
        setup: ProvidersSetup,
        connected: Sequence[Connected],
        clients: dict[str, OpenAIClient],
        router: RoutedProvider,
        catalog: RoutedCatalog,
        guard: Guardrails,
        permissions: PermissionSetup,
        *,
        recheck: Callable[[], object] = lambda: None,
        env: Mapping[str, str] = os.environ,
    ) -> None:
        """`clients` is the run's own dict, which it closes at the end. `recheck` runs the config watch, whose reaction
        flips the switches in `permissions.rules`."""
        self.setup = setup  # live: what `/providers` shows
        self._store = store
        self._entries = {entry.name: entry for entry in connected}
        self._names = set(self._entries)  # every name connected at some time in this run
        self._clients = clients
        self._router = router
        self._catalog = catalog
        self._guard = guard
        self._permissions = permissions
        self._recheck = recheck
        self._env = env
        self._lock = asyncio.Lock()

    # what is allowed

    def _held(self) -> str | None:
        """Why the file may not be changed in this run."""
        rules = self._permissions.rules
        if rules.global_revoked:
            return "the agent's config was changed by a command in this run; start agent again to review it"
        if not rules.global_active:
            return "the global config is held until you trust it; start agent again and trust it first"
        if self.setup.held:
            return "providers are held until the next launch; start agent again"
        return None

    def refusal(self) -> str | None:
        """Why nothing can be connected now, or None: asked before the user types a key. Reads the file."""
        if (reason := self._held() or self._store.refusal()) is not None:
            return reason
        try:
            self._store.read()
        except StoreRefused as refused:
            return str(refused)
        return None

    def _allowed(self) -> None:
        self._recheck()
        if (reason := self._held()) is not None:
            raise StoreRefused(reason)

    def name_problem(self, name: str, *, custom: bool = False) -> str | None:
        """Why `name` can't be connected, or None. `custom`: the user made it up, so a listed provider's is taken."""
        if name in hand_written(self._permissions.global_data):
            return f"{name} is defined in the global settings.json; change it there"
        if name in PRESETS:
            return f"{name} is one of the listed providers; choose it there" if custom else None
        if not NAME.fullmatch(name) or name == OLLAMA:
            return f'the name must match [a-z0-9][a-z0-9-]{{0,31}} and must not be "{OLLAMA}"'
        return None

    def connected(self) -> tuple[ProviderSpec, ...]:
        """The providers `/disconnect` offers: those in use from the file."""
        return tuple(spec for spec in self.setup.specs if spec.connected)

    def hidden(self) -> tuple[str, ...]:
        """The saved providers that aren't used because the settings define one of that name. `/disconnect` offers them
        too: their key is still in the file."""
        own = hand_written(self._permissions.global_data)
        return tuple(sorted(name for name in self._entries if name in own))

    def local_model(self) -> str:
        """The Ollama model to go back to when a provider in use is removed: `AGENT_MODEL`, or the setting's default when
        that names a hosted one. No server is asked."""
        model = get_settings().model
        hosted = {*PRESETS, *self._names, *(spec.name for spec in self.setup.specs)}
        return model if route(model, hosted).backend == OLLAMA else Settings.model_fields["model"].default

    def _checked(self, draft: Draft) -> Connected | str:
        """The provider as it is saved and used, or why it may not be."""
        return self.name_problem(draft.name, custom=draft.name not in PRESETS) or checked(draft)

    # changes

    async def check(self, draft: Draft) -> None:
        """Ask the server whether it accepts the key. Saves nothing. Raises `OpenAIError` (`refused`: it is the key)."""
        entry = self._checked(draft)
        if isinstance(entry, str):
            raise OpenAIError(entry)
        preset = PRESETS.get(entry.name)
        path: Literal["/key", "/models"] = "/key" if preset is not None and preset.check == "key" else "/models"
        spec = load_providers(None, None, held=False, connected=[entry]).specs[0]
        client = self._client(entry, spec)
        try:
            await client.check(path, CHECK_TIMEOUT)
        finally:
            client.disconnect()
            await client.aclose()

    async def save(self, draft: Draft) -> None:
        """Save a checked provider and use it from the next request on; one of the same name is replaced. Raises
        `StoreRefused`, and nothing changed then. A cancel is raised only when all of it is done."""
        await uninterrupted(self._save(draft))

    async def models(self, name: str) -> list[ModelInfo]:
        """One provider's models to choose from, by full name. Raises `CatalogError`."""
        return offered(await self._catalog.backend_list(name))

    async def forget(self, name: str) -> None:
        """Delete a connected provider and its key from the file and from memory: no later request is sent to it, also by
        a subagent. The model in use may still be its own: switch away, then `drop` it. Of a `hidden` one only the saved
        entry goes: the settings' provider stays as it is, and there is nothing to drop. Raises `StoreRefused`, and
        nothing changed then."""
        await uninterrupted(self._forget(name))

    async def drop(self, name: str) -> None:
        """Take a forgotten provider out of the router and the model list. Raises `ValueError` while it is in use."""
        async with self._lock:
            if any(spec.name == name for spec in self.setup.specs):
                raise ValueError(f"{name} is still connected")
            self._router.remove(name)
            self._catalog.remove(name)
            client = self._clients.pop(name, None)
        if client is not None:
            await client.aclose()

    async def _save(self, draft: Draft) -> None:
        async with self._lock:
            entry = self._checked(draft)
            if (reason := self._held()) is not None:  # held providers have no client to build
                raise StoreRefused(reason)
            if isinstance(entry, str):
                raise StoreRefused(entry)
            entries = {**self._entries, entry.name: entry}
            setup = self._setup(entries)
            spec = next(spec for spec in setup.specs if spec.name == entry.name)
            client = await self._saved(entry, spec)
            self._keep_secret(entry)
            self._entries, self.setup = entries, setup
            self._names.add(entry.name)
            old = self._clients.get(entry.name)
            self._clients[entry.name] = client
            self._router.add(entry.name, OpenAIProvider(client, spec, "", UNKNOWN_HOSTED))
            self._catalog.add(entry.name, OpenAICatalog(client))
            if old is not None:
                old.disconnect()
        if old is not None:
            await old.aclose()

    async def _saved(self, entry: Connected, spec: ProviderSpec) -> OpenAIClient:
        """Write the file and return the provider's client, which is built first: one that can't be leaves no trace."""
        try:
            client = self._client(entry, spec)
        except OpenAIError as error:
            raise StoreRefused(str(error)) from None
        try:
            await asyncio.to_thread(self._store.save, entry, self._allowed)
        except BaseException:
            client.disconnect()
            await client.aclose()
            raise
        return client

    async def _forget(self, name: str) -> None:
        async with self._lock:
            used = name in {spec.name for spec in self.connected()}
            if not used and name not in self.hidden():
                raise StoreRefused(self.name_problem(name) or f"{name} is not connected")
            await asyncio.to_thread(self._store.remove, name, self._allowed)
            if used:  # else the client of that name is the settings' provider's
                self._clients[name].disconnect()
            del self._entries[name]
            self.setup = self._setup(self._entries)

    def _setup(self, entries: Mapping[str, Connected]) -> ProvidersSetup:
        """The settings' providers merged with these connected ones, as a launch would."""
        data = self._permissions
        held = bool(self.setup.held)
        return load_providers(data.global_data, data.project_data, held=held, connected=list(entries.values()))

    def _client(self, entry: Connected, spec: ProviderSpec) -> OpenAIClient:
        return OpenAIClient(spec, self._env, key=SavedKey(entry.key) if entry.key is not None else None)

    def _keep_secret(self, entry: Connected) -> None:
        """The guard knows the key from now on, beside every one it knew (also a replaced one: the conversation and a
        tool's output may still hold it)."""
        known = with_saved_keys(self._guard.redactor.env_values, [entry])
        if entry.key_env is not None:
            self._guard.env = self._guard.env.also([entry.key_env])
            self._guard.removed_env = tuple(self._guard.env.removed(self._env))
            for name, value in self._guard.env.secret_values({entry.key_env: self._env.get(entry.key_env, "")}).items():
                add_secret(known, name, value)
        self._guard.redactor = Redactor(known)
