"""One live session without a UI: the agent, the claims on it (a turn, a switch, an undo), the message queue, the event
bus and the asks, and the turn pipeline that used to live in the Textual app.

Everything a client draws comes back as host events on the bus (`engine.host.events`) or as return values; the host
waits for its subscribers (`EventBus.drained`) where the app used to wait for its widgets, so an Esc lands at the same
points as before."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Generator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from sdk.guardrails.setup import Guardrails
from sdk.images import describe
from sdk.models import (
    SHOW_TIMEOUT,
    CatalogError,
    ModelCatalog,
    ModelInfo,
    installed_name,
    shown_name,
)
from sdk.provider import Image, SwitchableProvider
from sdk.text import escape, escape_display, one_line

from engine import Agent, AgentBusy, AgentEvent, EventSink, Notice, TodosChanged, TurnEnded
from engine.approval import Approver
from engine.compaction import CHARS_PER_TOKEN
from engine.facts import FACTS_SHARE, init_check, render_facts, scan
from engine.hooks.setup import Hooks, hook_failed
from engine.host.asks import AskBroker, HostApprover
from engine.host.bus import EventBus
from engine.host.events import (
    Delivering,
    EntryEnd,
    JobEventsDone,
    JobKind,
    ModeChanged,
    ProviderState,
    QueueChanged,
    TurnOutcome,
    TurnUndone,
    UserEntry,
)
from engine.host.queue import MessageQueue, Queued, merge
from engine.instructions import fingerprint, levels
from engine.loop import NOT_SUMMARIZED, RedoOutcome, Steered, close_recorder
from engine.mentions import MentionNote, apply_vision, expand_mentions, note_text
from engine.permissions.setup import Rules, RuleSavedNotTrusted
from engine.prompt import build_init_prompt
from engine.provider.effort import DEFAULT, STRONGEST_FIRST, EffortMenu, ListedEfforts
from engine.provider.names import unknown_prefix
from engine.provider.presets import PRESETS
from engine.provider.vision import VisionCheck
from engine.provider.windows import Windows
from engine.session import (
    FileRecorder,
    LoadedSession,
    NullRecorder,
    Recorder,
    SessionError,
    SessionInfo,
    SessionStore,
    SessionWriteError,
    TranscriptItem,
)
from engine.session.records import CHOSEN_TITLE_LIMIT, clean_title, model_notice
from engine.session.store import UNTITLED
from engine.turn_diff import ChangeSet, DiffItem, FileDiff, TurnDiff
from engine.uncommitted import Uncommitted

SESSION_LOADING = "a session is loading"
TASKS_APPLY_RUNNING = "a /tasks apply is running"
# Turns of different sessions run at once; only a model switch (the provider is shared) waits for the others.
OTHER_SESSION = "busy — another session is running a turn; try again when it ends"
EFFORT_MODEL_CHANGED = "the model changed meanwhile; run /effort again"
OUTCOME_ACK_TIMEOUT = 2.0  # seconds the claim waits for a client to apply a turn's outcome (one that never does)
LOCAL_CLIENT = "local"  # the client id of the in-process TUI (a remote one sends its own in `X-Agent-Client`)
HOST = "host"  # the owner of a switch claim the host takes for itself (closing a replaced recorder)

Level = Literal["info", "warn", "error"]
SessionSource = Literal["startup", "resume", "new", "switch"]
# What a client hands over with a turn: the pasted images read now, and the warnings for those it could not read.
Attachments = Callable[[int], Awaitable[tuple[list[Image], list[str]]]]
AttachmentsBack = Callable[[int], None]  # the images it handed over for that turn's latest message were not used
NOTHING_TO_FORK = "Nothing to fork: this session has no messages yet"


def _title_of(loaded: LoadedSession) -> str | None:
    """The title a loaded session has for the host: None when it is untitled."""
    return None if loaded.info.title == UNTITLED else loaded.info.title


async def uninterrupted(work: Awaitable[Any]) -> None:
    """Run `work` to the end even if this task is cancelled meanwhile; the cancel is re-raised after."""
    task = asyncio.ensure_future(work)
    cancel: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancel = cancel or exc  # a repeated cancel must not abandon the work
        except Exception:
            break  # the task holds it; read below
    task.result()
    if cancel is not None:
        raise cancel


def offered(infos: Sequence[ModelInfo]) -> list[ModelInfo]:
    """The models to choose from: without those whose provider says they can't call tools (they can still be named)."""
    return [info for info in infos if info.tools is not False]


@dataclass(frozen=True)
class SendResult:
    status: Literal["started", "queued", "ignored", "refused"]
    reason: str = ""  # why it was refused (a warning to show)


@dataclass(frozen=True)
class UndoResult:
    prompt: str | None  # the undone turn's prompt (for the input box); None when nothing was undone
    events: list[AgentEvent]


@dataclass(frozen=True)
class RedoResult:
    prompt: str | None  # the redone turn's prompt (to clear the input box draft); None when nothing was redone
    items: tuple[TranscriptItem, ...]  # the transcript entries of the redone messages
    events: list[AgentEvent]


@dataclass(frozen=True)
class ModelSwitch:
    notices: list[tuple[Level, str]]
    model: str | None = None  # set when the provider was switched
    window: int | None = None


@dataclass(frozen=True)
class OpenedSession:
    loaded: LoadedSession | None  # None: not opened (the current session stays)
    notices: list[tuple[Level, str]]
    error: Exception | None = None  # why it was not opened (an `AgentBusy` when a turn or switch was in the way)


@dataclass(frozen=True)
class ForkResult:
    loaded: LoadedSession | None  # the new session, now live; None: nothing was forked (the notices say why)
    notices: list[tuple[Level, str]]


@dataclass(frozen=True)
class _Prepared:
    """A user message ready for the agent (see `SessionHost._prepare`)."""

    text: str  # what the hooks and the model get: the message plus the files its @mentions attach
    notes: tuple[MentionNote, ...] = ()
    images: tuple[Image, ...] = ()
    pasted: tuple[Image, ...] = ()  # those of the client's clipboard, sent or not
    image_warnings: tuple[str, ...] = ()  # images that were not attached, and why
    hook_events: tuple[AgentEvent, ...] = ()  # what the UserPromptSubmit hooks reported, shown once the prompt is
    context: tuple[str, ...] = ()  # and what they added for the model
    blocked: bool = False  # a hook blocked it: the agent must not get it


class SessionHost:
    def __init__(
        self,
        agent_factory: Callable[[Approver], Agent],
        provider: SwitchableProvider,
        workspace: Path,
        *,
        windows: Windows,
        store: SessionStore | None = None,
        recorder_factory: Callable[[], Recorder] | None = None,
        catalog: ModelCatalog | None = None,
        vision: VisionCheck | None = None,
        guard: Guardrails | None = None,
        permissions: Rules | None = None,
        hooks: Hooks | None = None,
        remember_model: bool = True,
    ) -> None:
        self.bus = EventBus()
        self.asks = AskBroker(self.bus)
        self.provider = provider
        self.workspace = workspace
        self.windows = windows  # the context window of each model
        self.remember_model = remember_model  # a model switch is saved in the project's settings file
        self.store = store
        self.recorder_factory: Callable[[], Recorder] = recorder_factory or NullRecorder
        self.catalog = catalog
        self.vision = vision if vision is not None else VisionCheck(catalog)  # one answer per model per run
        self.guard = guard if guard is not None else Guardrails.off(workspace)
        self.permissions = permissions if permissions is not None else Rules.empty()
        self.hooks = hooks if hooks is not None else Hooks.empty()
        self.agent = agent_factory(HostApprover(self.asks))
        # Messages sent while a job runs: added together to the running turn before its next model request (`_steer`),
        # or sent together as the next turn when the job ends `done`.
        self.queue = MessageQueue()
        self.turn_active = False  # held by a turn, a compaction, an undo or a `/tasks apply`
        self.turn_entered = False  # the job's task has run its first line
        # The switch claim (a session is being loaded or switched to: no turn may start meanwhile) and its client.
        self._switch_owner: str | None = None
        self.switch_reason = SESSION_LOADING  # what is said to be under way while a switch is claimed
        self.undoing = False  # /undo is running: an interrupt leaves it alone
        self.workflow_active = False  # a client-run job (`/tasks apply`; the claim kind is still `workflow` on the wire) holds the turn claim
        self._job_refusal = TASKS_APPLY_RUNNING  # what a message is told while that job runs
        self.interrupted = False  # an interrupt landed while the job was active: the queue is not sent
        self.interrupted_by = ""  # the client whose interrupt that was
        self.job_status: str | None = None  # how the running turn or compaction ended, once known
        self.not_ready = False  # the last provider check failed: the next turn asks again first
        self.closing = False  # the clients are going away: nothing more is sent
        self._attachments: dict[str, Attachments] = {}  # where each client's pasted images come from
        self._attachments_back: dict[str, AttachmentsBack] = {}  # and who takes back the unused ones
        self._attachments_asked = False  # the message being prepared took some: only then are there any to give back
        self._held: list[Queued] = []  # messages the running turn could not take: its end gives them back
        # Whether a client is attached now (the daemon: it has an event stream open); None: every client is (local).
        self.connected: Callable[[str], bool] | None = None
        # Whether another session of the same daemon holds a job (a turn, a compaction, an undo); None: no other.
        self.elsewhere: Callable[[], bool] | None = None
        self.on_job_end: Callable[[], None] | None = None  # every turn, compaction or client-job end (the daemon reindexes)
        self._draft: str | None = None  # the message until the turn really starts sending it
        self._draft_parts: tuple[tuple[str, str], ...] = ()  # (client, typed text) of that message
        self._origin = LOCAL_CLIENT  # the client that sent the running turn
        self._ending_client = ""  # the client whose outcome holds the claim
        self._job: JobKind = "turn"
        self._turn_no = 0
        self._task: asyncio.Task[None] | None = None  # the running turn or compaction
        self._hook_task: asyncio.Task[None] | None = None  # the running SessionStart hooks
        self._hooks_pending = False  # hooks were promised (`expect_hooks`) and `session_started` has not finished
        self._hooks_cancelled = False  # an interrupt came before the hook task existed
        self._outcomes = 0  # outcomes published with an ack
        self._ending = 0  # the ended job's outcome no client has applied yet (it holds the claim); 0: none
        self._ending_timer: asyncio.TimerHandle | None = None
        self._title: str | None = None  # set when a session is opened, made new, renamed or forked (see `title`)

    # state

    @property
    def session_id(self) -> str:
        recorder_id = getattr(self.agent.recorder, "session_id", "")
        return recorder_id if isinstance(recorder_id, str) else ""

    @property
    def title(self) -> str | None:
        """The live session's title, None when it has none. A session opened or renamed here has the title it was given;
        one whose first message was saved here has the automatic title that message made (the recorder knows it)."""
        if self._title is not None:
            return self._title
        recorder_title = getattr(self.agent.recorder, "saved_title", None)
        return recorder_title if isinstance(recorder_title, str) else None

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def switching(self) -> bool:
        """A session is being loaded or switched to (by some client): no turn may start meanwhile."""
        return self._switch_owner is not None

    def register_client(
        self,
        client: str,
        *,
        attachments: Attachments | None = None,
        attachments_back: AttachmentsBack | None = None,
    ) -> None:
        """A client's own sources: where its messages take their pasted images from (a local client only), and who is
        told when those of a message sent mid-turn were not used (`TurnOutcome` speaks for the turn's first one)."""
        if attachments is None:
            self._attachments.pop(client, None)
        else:
            self._attachments[client] = attachments
        if attachments_back is None:
            self._attachments_back.pop(client, None)
        else:
            self._attachments_back[client] = attachments_back

    def client_gone(self, client: str) -> None:
        """`client` disconnected: whatever it held is released (a switch claim, an outcome it was to apply), so it
        cannot hold the session forever. Its queued messages stay: they are part of the conversation's queue."""
        self._attachments.pop(client, None)
        self._attachments_back.pop(client, None)
        if self._switch_owner == client:
            self._switch_owner = None
        if self._ending and self._ending_client == client:
            self.outcome_applied(self._ending, client)

    def _can_apply(self, client: str) -> bool:
        """`client` is there to apply an outcome (always, unless the daemon says it has no stream open)."""
        return self.connected is None or self.connected(client)

    def begin_close(self) -> None:
        """The clients are going away: nothing more is sent (a queued message stays unsent)."""
        self.closing = True

    def job_entered(self) -> None:
        """The client's own job (a `/tasks apply`) has run its first line: an interrupt from now on reaches its `finally`."""
        self.turn_entered = True

    @property
    def queueing(self) -> bool:
        """A message sent now waits for the running turn, `/init` or `/compact` (not for an undo or a session load)."""
        return self.turn_active and not self.undoing and not self.switching and not self.workflow_active

    @property
    def session_starting(self) -> bool:
        return self._hooks_pending or (self._hook_task is not None and not self._hook_task.done())

    def expect_hooks(self) -> None:
        """`session_started` will be awaited soon: until it finishes the hooks count as running, and an interrupt in
        the gap before its task exists is remembered (it then starts nothing)."""
        self._hooks_pending = True
        self._hooks_cancelled = False

    def busy_text(self, command: str) -> str:
        hint = self.switch_reason if self.switching and not self.turn_active else f"press Esc to interrupt, then {command}"
        return f"busy — {hint}"

    def other_session_busy(self) -> bool:
        """Another session of this daemon runs a job now: a model switch (the provider is shared) must wait."""
        return self.elsewhere is not None and self.elsewhere()

    def refusal(self, command: str) -> str | None:
        """The busy line for `command` while a turn runs or a session loads in this session, else None."""
        if self.turn_active or self.switching:
            return self.busy_text(command)
        return None

    def _publish(self, event: object) -> None:
        self.bus.publish(event)

    def _emit(self, event: AgentEvent) -> None:
        if isinstance(event, TurnEnded):
            self.job_status = event.status
        self._publish(event)

    # turns

    def send(
        self,
        text: str,
        *,
        label: str | None = None,
        init: bool = False,
        draft: str | None = None,
        pasted: Sequence[Image] | None = None,
        client: str = LOCAL_CLIENT,
    ) -> SendResult:
        """Start a turn for `text`, queue it behind the running one, or refuse it. `draft` is what the input box gets
        back if it never sends (the typed text; `text` when None); `pasted` overrides the client's attachments.
        `client` sent it: a text that goes back goes back to that client."""
        typed = text if draft is None else draft
        if init:
            if (reason := self.refusal("/init")) is not None:
                return SendResult("refused", reason)
        elif self.queueing:
            if not text.strip():
                return SendResult("ignored")
            self.queue.add(Queued(typed, text, label, client))
            self._publish(QueueChanged(self.queue.entries))
            return SendResult("queued")
        elif (reason := self.message_refusal()) is not None:
            return SendResult("refused", reason)
        self._begin(text, typed, init=init, label=label, pasted=pasted, parts=((client, typed),))
        return SendResult("started")

    def message_refusal(self) -> str | None:
        """Why a message cannot start now (and is not queued either), or None."""
        if not (self.turn_active or self.switching):
            return None
        if self.workflow_active:
            return self._job_refusal
        return f"busy — {'press Esc to interrupt' if self.turn_active else self.switch_reason}"

    def _claim(self, kind: JobKind) -> None:
        self.turn_active = True
        self.job_status = None
        self.interrupted = False
        self.interrupted_by = ""
        self.turn_entered = False
        self._job = kind

    def _begin(
        self,
        text: str,
        draft: str,
        *,
        init: bool = False,
        label: str | None = None,
        pasted: Sequence[Image] | None = None,
        parts: tuple[tuple[str, str], ...],
    ) -> None:
        self._claim("turn")
        self._draft = draft
        self._draft_parts = parts
        self._origin = parts[0][0] if parts else LOCAL_CLIENT
        self._turn_no += 1
        self._task = asyncio.get_running_loop().create_task(self._turn(text, init, draft, label, pasted, self._turn_no))

    async def _take_attachments(
        self, client: str, pasted: Sequence[Image] | None, turn: int
    ) -> tuple[list[Image], list[str]]:
        if pasted is not None:
            return list(pasted), []
        source = self._attachments.get(client)  # the images pasted in the client that sent the message
        if source is None:
            return [], []
        self._attachments_asked = True
        return await source(turn)

    async def _prepare(self, text: str, client: str, given: Sequence[Image] | None, turn: int) -> _Prepared:
        """What a user message becomes before the agent gets it: the files its @mentions attach, the pasted images the
        model can take, and what the UserPromptSubmit hooks say. Publishes nothing."""
        expansion = await asyncio.to_thread(expand_mentions, text, self.workspace, self.guard)
        pasted, pasted_warnings = await self._take_attachments(client, given, turn)
        expansion = replace(expansion, images=(*expansion.images, *pasted))
        expansion, warnings = await apply_vision(expansion, self.vision, self.provider.model)
        hook_events: list[AgentEvent] = []
        decision = await self.agent.prompt_hooks(expansion.text, hook_events.append)
        return _Prepared(
            expansion.text,
            expansion.notes,
            tuple(expansion.images),
            tuple(pasted),
            (*pasted_warnings, *warnings),
            tuple(hook_events),
            tuple(decision.context),
            decision.blocked,
        )

    def _publish_blocked(self, message: _Prepared) -> None:
        """Say why a hook blocked a message (nothing of it is drawn)."""
        for warning in message.image_warnings:  # still true when it is sent again, so say it now
            self._publish(Notice("warn", warning))
        for hook_event in message.hook_events:
            if isinstance(hook_event, Notice):
                self._publish(hook_event)

    def _publish_entry(self, text: str, label: str | None, client: str, message: _Prepared) -> None:
        """The message goes into the conversation: its entry, then the notices about what it carries."""
        self._publish(UserEntry(text, label, client))
        for note in message.notes:
            self._publish(Notice("info" if note.attached else "warn", note_text(note)))
        for image in message.pasted:  # the pasted images that were sent (vision may have dropped some)
            if any(image is i for i in message.images):
                self._publish(Notice("info", f"image clipboard ({describe(image)})"))
        for warning in message.image_warnings:
            self._publish(Notice("warn", warning))

    async def _steer(self, emit: EventSink) -> Steered | None:
        """The agent asks before each further model request of a turn: everything queued, as one message, or None.

        The entries stay queued while they are prepared, so an interrupt meanwhile gives them back like any queued
        message. From the moment they are taken out until the agent has recorded the message nothing awaits: an
        interrupt finds the text in the queue or in the history, never in neither."""
        if not self.queue or self.closing or self.interrupted:
            return None
        entries = self.queue.entries
        merged = merge(entries)
        client = merged.parts[0][0]
        self._attachments_asked = False
        try:
            message = await self._prepare(merged.prompt, client, None, self._turn_no)
        except asyncio.CancelledError:
            self._return_attachments(client)
            raise
        except Exception as exc:  # it must not cost the running turn
            self._hold(entries, client)
            self._publish(Notice("error", f"Could not add the message to the turn: {one_line(str(exc), 200)}"))
            return None
        if message.blocked:
            self._hold(entries, client)
            self._publish_blocked(message)
            return None
        self._drop_queued(len(entries))
        self._publish_entry(merged.prompt, merged.label, client, message)
        for hook_event in message.hook_events:
            emit(hook_event)
        return Steered(message.text, merged.draft, message.context, message.images)

    def _drop_queued(self, count: int) -> None:
        self.queue.drop(count)
        self._publish(QueueChanged(self.queue.entries))

    def _hold(self, entries: Sequence[Queued], client: str) -> None:
        """The running turn cannot take these (the first ones queued): keep them for its end, which gives them back."""
        self._drop_queued(len(entries))
        self._held.extend(entries)
        self._return_attachments(client)

    def _return_attachments(self, client: str) -> None:
        """The images `client` handed over for the message that was being prepared are its again."""
        back = self._attachments_back.get(client)
        if back is not None and self._attachments_asked:
            with contextlib.suppress(Exception):  # the client's display bug must not cost the turn
                back(self._turn_no)

    async def _turn(
        self, text: str, init: bool, draft: str | None, label: str | None, given: Sequence[Image] | None, turn: int
    ) -> None:
        self.turn_entered = True
        agents_md = self.workspace / "AGENTS.md"
        before: tuple[int, int] | None = None
        sent = False
        shown = False  # the user entry was published (and is being drawn)
        started = False  # the agent was handed the message
        message = _Prepared(text)
        init_notice: tuple[str, str] | None = None

        async def work(emit: EventSink) -> None:
            nonlocal started
            started = True
            for hook_event in message.hook_events:
                emit(hook_event)
            await self.agent.run_turn(
                message.text,
                emit,
                draft=draft,
                context=message.context,
                images=message.images,
                steer=None if init else self._steer,  # /init's prompt is the app's own: a message waits for its end
            )

        try:
            if self.not_ready and not await self.check():  # re-check before giving up on the model
                return
            if not init:  # /init's prompt is the app's own, not something the user sent
                message = await self._prepare(text, self._origin, given, turn)
                if message.blocked:  # the prompt is dropped: the end puts it back in the box
                    self._publish_blocked(message)
                    await self.bus.drained()
                    return
            self._draft = None  # from here the message is part of the conversation
            sent = True
            before = fingerprint(agents_md)
            shown = True
            self._publish_entry(text, label, self._origin, message)
            self._publish(Delivering())
            await self.bus.drained()  # the entry is drawn: an interrupt until here keeps the message out
            await self._run_job(work)
        finally:
            try:
                if shown and not self.closing:
                    if not started:  # interrupted before the agent got the message: the text is kept
                        self._draft = draft if draft is not None else text
                    self._publish(EntryEnd(discard=not started))
                if init and sent and started and not self.closing:
                    await uninterrupted(self.bus.drained())  # the entry is closed before the check's notice
                    if fingerprint(agents_md) == before:
                        init_notice = ("info", "/init finished without changing AGENTS.md")
                        self._publish(Notice("info", init_notice[1]))
                    else:
                        init_notice = await self._check_init()
            finally:
                try:
                    await uninterrupted(self.bus.drained())
                finally:
                    self._end_turn(delivered=started, turn=turn, init_notice=init_notice)

    async def _check_init(self) -> tuple[str, str] | None:
        """After an `/init` turn that changed AGENTS.md: the commands the scan did not find (published too)."""
        try:
            notice: tuple[str, str] | None = await asyncio.to_thread(init_check, self.workspace)
        except Exception as error:
            notice = ("error", f"/init check failed: {error}")
        if notice is not None:
            level, text = notice
            self._publish(Notice(level, text))
        return notice

    async def _run_job(self, work: Callable[[EventSink], Awaitable[None]]) -> bool:
        """Run an agent job (a turn, a compaction) with its events on the bus; returns once they are drawn.
        False when the agent was busy and the job did not run."""
        ran = True
        try:
            await work(self._emit)
        except AgentBusy:
            ran = False
            self._publish(Notice("warn", "busy — a turn is already running"))
        finally:
            # Whatever ended the job, its events still reach the clients, and a repeated interrupt must not cut that
            # short.
            self._publish(JobEventsDone())
            await uninterrupted(self.bus.drained())
        return ran

    def compact(self) -> SendResult:
        """`/compact` as a job in the turn claim: an interrupt cancels it like a turn."""
        if (reason := self.refusal("/compact")) is not None:
            return SendResult("refused", reason)
        self._claim("compact")
        self._task = asyncio.get_running_loop().create_task(self._compact())
        return SendResult("started")

    async def _compact(self) -> None:
        self.turn_entered = True
        try:
            failed = False

            async def work(emit: EventSink) -> None:
                def watch(event: AgentEvent) -> None:
                    nonlocal failed
                    failed = failed or event == Notice("warn", NOT_SUMMARIZED)
                    emit(event)

                await self.agent.compact(watch)

            if await self._run_job(work) and not failed:  # a failed summary is not a finished compaction
                self.job_status = "done"
        finally:
            self._end_turn()

    def begin_workflow(self, refusal: str = TASKS_APPLY_RUNNING) -> None:
        """A job run by the client (a `/tasks apply`; named `workflow` since the claim kind is on the wire) takes the turn claim; it ends with `end_turn`.
        `refusal` is what a message is told meanwhile."""
        self._claim("workflow")
        self.workflow_active = True
        self._job_refusal = refusal

    def end_turn(self) -> None:
        self._end_turn()

    def outcome_applied(self, ack: int, client: str | None = None) -> bool:
        """The client that sent the turn applied the outcome `ack` (its text is back in the box): the claim is
        released, so "turn ended" is one step for the client. A message queued meanwhile is sent now; True when it
        started a turn. Called again, for another outcome, or by another client, it does nothing. `client` None is
        the host itself (the timeout, closing)."""
        if ack == 0 or ack != self._ending:
            return False
        if client is not None and client != self._ending_client:
            return False
        self._ending = 0
        self._ending_client = ""
        if self._ending_timer is not None:
            self._ending_timer.cancel()
            self._ending_timer = None
        kind, interrupted, by = self._job, self.interrupted, self.interrupted_by
        self.turn_active = False
        self.workflow_active = False
        self.interrupted = False
        self.interrupted_by = ""
        self.job_status = None
        queued = self._take_queue()  # sent after the outcome was decided, while the claim was still held
        if not queued or self.closing:
            return False
        merged = merge(queued)
        if interrupted:  # Esc came after them: they go back to the box, as for an interrupted turn
            self._publish(
                TurnOutcome(kind, "interrupted", queue_restore=merged.draft, interrupted_by=by, restores=merged.parts)
            )
            return False
        self._begin(merged.prompt, merged.draft, label=merged.label, parts=merged.parts)
        return True

    def _take_queue(self) -> tuple[Queued, ...]:
        """Everything queued, taken out (sent or given back); the clients are told when there was anything."""
        queued = self.queue.take()
        if queued:
            self._publish(QueueChanged(()))
        return queued

    def _hold_until_applied(self, client: str) -> int:
        """Keep the claim until `client` applies the outcome about to be published, at most OUTCOME_ACK_TIMEOUT (a
        client that never answers must not hold the session forever). Returns the outcome's ack."""
        self._outcomes += 1
        ack = self._ending = self._outcomes
        self._ending_client = client
        if self._ending_timer is not None:
            self._ending_timer.cancel()
        self._ending_timer = asyncio.get_running_loop().call_later(OUTCOME_ACK_TIMEOUT, self.outcome_applied, ack)
        return ack

    def _end_turn(self, *, delivered: bool = False, turn: int = 0, init_notice: tuple[str, str] | None = None) -> None:
        """Every job ends here: a `done` end sends the queue as one turn, any other gives it back to the client (and
        the claim stays until the client applied that, see `outcome_applied`). Messages the turn could not take
        (`_hold`) go back in every case, before the queued ones: they are never sent with them."""
        if self.on_job_end is not None:
            with contextlib.suppress(Exception):  # its owner's bug must not keep the turn from ending
                self.on_job_end()
        kind = self._job
        status = self.job_status
        origin = self._origin if kind == "turn" else LOCAL_CLIENT  # a compaction and a client job are the local client's
        by = self.interrupted_by
        done = status == "done" and not self.interrupted
        self.job_status = None
        self.interrupted = False
        self.interrupted_by = ""
        queued = self._take_queue()
        held, self._held = self._held, []
        draft, self._draft = self._draft, None  # set when the turn ended before it sent the message
        parts = self._draft_parts if draft is not None else ()
        self._draft_parts = ()
        if queued and done and draft is None and not self.closing:
            merged = merge(queued)
            back = merge(held)
            self.workflow_active = False
            self._begin(merged.prompt, merged.draft, label=merged.label, parts=merged.parts)  # the claim stays on
            self._publish(
                TurnOutcome(
                    kind,
                    status,
                    continued=True,
                    queue_restore=back.draft if held else None,
                    delivered=delivered,
                    turn=turn,
                    init_check=init_notice,
                    client=origin,
                    restores=back.parts,
                )
            )
            return
        merged_back = merge((*held, *queued)) if (held or queued) and not self.closing else None
        if self.closing or not self._can_apply(origin):  # no client will apply it
            self.turn_active = False
            self.workflow_active = False
            ack = 0
        else:
            ack = self._hold_until_applied(origin)
        self._publish(
            TurnOutcome(
                kind,
                status,
                restore_text=draft,
                queue_restore=None if merged_back is None else merged_back.draft,
                delivered=delivered,
                turn=turn,
                init_check=init_notice,
                ack=ack,
                client=origin,
                interrupted_by=by,
                restores=(*parts, *(() if merged_back is None else merged_back.parts)),
            )
        )

    def interrupt(self, client: str = LOCAL_CLIENT) -> None:
        """Esc in `client`: cancel the running turn or compaction and the SessionStart hooks. The queue is not
        sent."""
        if self.undoing:  # an undo is not a turn: there is nothing to cancel, and its guard must stay up
            return
        if self._hooks_pending:
            self._hooks_cancelled = True
        for task in (self._task, self._hook_task):
            if task is not None and not task.done():
                task.cancel()
        if self._ending:  # the job already ended; only its outcome is not applied yet: what was queued since goes back
            self.interrupted = True
            self.interrupted_by = client
            return
        if self.turn_active:
            self.interrupted = True  # also after `done`, while the job still finishes (`/init`'s file check)
            self.interrupted_by = client
        if self.turn_active and not self.turn_entered:
            # Cancelled before its first line ran: its `finally` never will.
            self._end_turn()

    # the provider

    async def check(self) -> bool:
        """Ask the provider whether it is ready (published as `ProviderState`); True when it is."""
        try:
            problem = await self.provider.check()
        except Exception as exc:  # the contract says it returns a message; a bug must not kill the session
            problem = f"Provider check failed: {exc}"
        self.not_ready = problem is not None
        self._publish(ProviderState(problem))
        return problem is None

    # commands

    def init_prompt(self) -> str:
        """The `/init` message: the file's state and the parent files already loaded (reads the disk)."""
        own = levels(self.workspace)[-1][0]
        chain = {label for label, _ in levels(self.workspace)[:-1]}  # the AGENTS.md parents; not CLAUDE.md or globals
        parents = [f.label for f in self.agent.instructions().files if f.label in chain and f.label != own and f.state != "omitted"]
        block = render_facts(scan(self.workspace), int(FACTS_SHARE * self.provider.context_window) * CHARS_PER_TOKEN)
        return build_init_prompt(self.workspace, (self.workspace / "AGENTS.md").is_file(), parents, facts=block)

    async def undo(self, client: str = LOCAL_CLIENT) -> UndoResult:
        """Undo the last turn, holding the turn claim meanwhile (nothing to interrupt). The other clients of the session
        are told (`TurnUndone`, then the todo list as it is now) so they drop the turn too."""
        if (reason := self.refusal("/undo")) is not None:
            return UndoResult(None, [Notice("warn", reason)])
        self.turn_active = True
        self.undoing = True
        events: list[AgentEvent] = []
        prompt: str | None = None
        try:
            prompt = await self.agent.undo(events.append)
        except AgentBusy:
            events.append(Notice("warn", self.busy_text("/undo")))
        except Exception as error:
            events.append(Notice("error", f"Undo failed: {error}"))
        finally:
            self.turn_active = False
            self.undoing = False
        if prompt is not None:
            self._publish(TurnUndone(client))
            self._publish(TodosChanged(self.agent.todos))
        return UndoResult(prompt, events)

    async def redo(self, client: str = LOCAL_CLIENT) -> RedoResult:
        """Redo the turn the last `/undo` took, holding the turn claim meanwhile like `undo`. Only a local session has
        it (the daemon has no such call), so no other client needs telling beyond the todo list."""
        if (reason := self.refusal("/redo")) is not None:
            return RedoResult(None, (), [Notice("warn", reason)])
        self.turn_active = True
        self.undoing = True
        events: list[AgentEvent] = []
        outcome = RedoOutcome(None)
        try:
            outcome = await self.agent.redo(events.append)
        except AgentBusy:
            events.append(Notice("warn", self.busy_text("/redo")))
        except Exception as error:
            events.append(Notice("error", f"Redo failed: {error}"))
        finally:
            self.turn_active = False
            self.undoing = False
        if outcome.prompt is not None:
            self._publish(TodosChanged(self.agent.todos))
        return RedoResult(outcome.prompt, outcome.items, events)

    def set_mode(self, mode: Any) -> None:
        self.agent.set_mode(mode)
        self._publish(ModeChanged(self.agent.mode))

    # sessions

    def begin_switch(self, client: str = LOCAL_CLIENT) -> bool:
        """Claim the right to switch sessions or models for `client`: False while a turn runs or another switch is
        under way. It is released by `end_switch` from the same client, or when that client disconnects."""
        if self.turn_active or self.switching:
            return False
        self._switch_owner = client  # no message is accepted until the switch ends
        return True

    def end_switch(self, client: str = LOCAL_CLIENT) -> None:
        """Release `client`'s switch claim; another client's stays."""
        if self._switch_owner == client:
            self._switch_owner = None

    @contextlib.contextmanager
    def _switch_held(self, client: str, command: str) -> Generator[str | None]:
        """For a switch: `client`'s own claim when it holds it, else the claim taken now and released at the end.
        Yields the busy line (and holds nothing) when another client holds it or a turn runs."""
        if self._switch_owner == client:
            yield None
            return
        if not self.begin_switch(client):
            yield self.busy_text(command)
            return
        try:
            yield None
        finally:
            self.end_switch(client)

    @contextlib.contextmanager
    def hold_claim_for_test(self, claim: Literal["turn", "switch"]) -> Generator[None]:
        """Tests only: hold the turn or the switch claim with no job behind it, as a running one would; released on
        exit."""
        if claim == "turn":
            self.turn_active = True
        else:
            self._switch_owner = HOST
        try:
            yield
        finally:
            if claim == "turn":
                self.turn_active = False
            else:
                self._switch_owner = None

    async def close_old(self, old: Recorder | None) -> None:
        """Close the replaced recorder in a thread (a final write must not block), holding the switch so no message
        is accepted meanwhile. The new recorder is already in place: nothing more is written to the old session."""
        if old is None:
            return
        held = not self.switching
        if held:
            self._switch_owner = HOST
        try:
            await uninterrupted(asyncio.to_thread(close_recorder, old))
        finally:
            if held and self._switch_owner == HOST:
                self._switch_owner = None

    async def new_session(self, command: str = "/new", client: str = LOCAL_CLIENT) -> str | None:
        """`/new` and `/clear`: a fresh session; the old file stays. Returns the busy line when refused. On success the
        switch claim is `client`'s (no message until it has redrawn); `end_switch(client)` releases it."""
        try:
            # Refused while a turn runs or a session loads: the history belongs to them until they end.
            if self.turn_active or self.switching:
                raise AgentBusy
            old = self.agent.reset(recorder=self.recorder_factory())
        except AgentBusy:
            return self.busy_text(command)
        if self.agent.instruction_sources is not None:
            # The URL cache is shared by every session of a daemon, so this resets it for all of them: each costs one refetch.
            self.agent.instruction_sources.reset()  # the URLs are fetched again for the new session
        self._title = None
        self._switch_owner = client
        try:
            await self.close_old(old)
        except BaseException:
            self.end_switch(client)
            raise
        return None

    async def open_session(self, info: SessionInfo, client: str = LOCAL_CLIENT) -> OpenedSession:
        """Load `info` and make it the live session. `client`'s switch claim is used when it holds it, else one is
        taken for the call (refused while another client's switch or a turn runs). `loaded` None: not opened."""
        store = self.store
        if store is None:
            return OpenedSession(None, [])
        with self._switch_held(client, "/sessions") as refused:
            if refused is not None:
                return OpenedSession(None, [("warn", refused)], AgentBusy())
            try:
                # In a thread: reading the file, and the session lock (which may wait out another process's probe).
                loaded, recorder = await asyncio.to_thread(self._load_and_lock, store, info.id)
            except (SessionError, SessionWriteError) as exc:  # stay on the session we have
                return OpenedSession(None, [("error", str(exc))], exc)
            try:
                if self.turn_active:  # a turn started while the file was read
                    raise AgentBusy
                old = self.agent.reset(
                    recorder=recorder,
                    history=loaded.history,
                    tool_meta=loaded.tool_meta,
                    todos=loaded.todos,
                    usage=loaded.usage,
                    unrecorded=loaded.unrecorded,
                )
            except AgentBusy as exc:
                close_recorder(recorder)  # releases its session lock: the session stays free
                return OpenedSession(None, [("warn", self.busy_text("/sessions"))], exc)
            self._title = _title_of(loaded)
            await self.close_old(old)
            return OpenedSession(loaded, [])

    def _load_and_lock(self, store: SessionStore, session_id: str) -> tuple[LoadedSession, FileRecorder]:
        loaded = store.load(session_id)
        return loaded, FileRecorder.resume(loaded.info.path, self.workspace)

    async def list_sessions(self) -> list[SessionInfo]:
        if self.store is None:
            return []
        return await asyncio.to_thread(self.store.list)

    def rename(self, text: str) -> list[tuple[Level, str]]:
        """`/rename <text>`: give the live session a title (one more title record). Empty text shows the current title
        and the usage instead. Returns the notices to show."""
        title = clean_title(text)
        if not title:
            if self.title is None:
                return [("info", "This session has no title yet (usage: /rename <title>)")]
            return [("info", f'This session is titled "{escape_display(self.title)}" (usage: /rename <new title>)')]
        if len(title) > CHOSEN_TITLE_LIMIT:
            return [("warn", f"/rename: a title may have at most {CHOSEN_TITLE_LIMIT} characters (got {len(title)})")]
        try:
            self.agent.recorder.title(title)
        except SessionWriteError as error:
            return [("error", f"Could not rename the session: {error}")]
        self._title = title
        return [("info", f'Renamed this session to "{escape_display(title)}"')]

    async def fork(self) -> ForkResult:
        """`/fork`: copy the live session's recorded records into a new session, and make the copy the live one (the
        original is not touched). The caller holds the switch claim. A fork that cannot be written leaves the original
        live and no new file behind."""
        store = self.store
        if store is None or not self.session_id or getattr(self.agent.recorder, "path", None) is None:
            # No saved session yet: nothing has been recorded (a chosen id alone, as the daemon gives one, is not a file)
            return ForkResult(None, [("info", NOTHING_TO_FORK)])
        if self.turn_active:  # checked before anything is copied, so a busy fork writes nothing
            return ForkResult(None, [("warn", self.busy_text("/fork"))])
        original_title = self.title
        try:
            info = await asyncio.to_thread(store.fork, self.session_id)
        except (SessionError, OSError) as exc:
            return ForkResult(None, [("error", f"Could not fork the session: {exc}")])
        if info is None:
            return ForkResult(None, [("info", NOTHING_TO_FORK)])
        try:
            loaded, recorder = await asyncio.to_thread(self._load_and_lock, store, info.id)
        except (SessionError, SessionWriteError) as exc:
            await asyncio.to_thread(store.discard, info)  # the copy was written: it must not stay behind
            return ForkResult(None, [("error", f"Could not fork the session: {exc}")])
        try:
            if self.turn_active:  # a turn started while the copy was written
                raise AgentBusy
            old = self.agent.reset(
                recorder=recorder,
                history=loaded.history,
                tool_meta=loaded.tool_meta,
                todos=loaded.todos,
                usage=loaded.usage,
                unrecorded=loaded.unrecorded,
            )
        except AgentBusy:
            close_recorder(recorder)
            await asyncio.to_thread(store.discard, info)
            return ForkResult(None, [("warn", self.busy_text("/fork"))])
        self._title = _title_of(loaded)
        await self.close_old(old)
        count = info.message_count
        if original_title is None:
            text = f"Forked an untitled session into a new session ({count} messages)"
        else:
            text = f'Forked "{escape_display(original_title)}" into a new session ({count} messages)'
        return ForkResult(loaded, [("info", text)])

    async def session_started(self, source: SessionSource) -> list[AgentEvent]:
        """Run the SessionStart hooks as the host's own task, which `interrupt` cancels (the runner then kills the
        hook's process group). Returns their notices; never raises but for the caller's own cancel."""
        try:
            return await self._run_session_start(source)
        finally:
            self._hooks_pending = False
            self._hooks_cancelled = False

    async def _run_session_start(self, source: SessionSource) -> list[AgentEvent]:
        if not self.hooks.has("SessionStart") or self.closing:
            return []  # nothing to run, so nothing to interrupt
        if self._hooks_cancelled:  # Esc came before the task existed
            return [Notice("info", "hook SessionStart interrupted")]
        events: list[AgentEvent] = []

        async def run() -> None:
            try:
                await self.agent.session_started(source, events.append)
            except Exception as exc:  # the agent does not raise; a bug here must not take the session down
                events.append(hook_failed("SessionStart", exc))

        task = asyncio.get_running_loop().create_task(run())
        self._hook_task = task
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()
            raise
        finally:
            if self._hook_task is task:
                self._hook_task = None
        if task.cancelled():
            events.append(Notice("info", "hook SessionStart interrupted"))
        return events

    # models

    async def list_models(self) -> list[ModelInfo]:
        """The installed models; raises CatalogError (also when there is no catalog)."""
        if self.catalog is None:
            raise CatalogError("No model catalog is available")
        return await self.catalog.list()

    async def list_models_detailed(self) -> tuple[list[ModelInfo], list[str]]:
        """The models of every backend and one line per provider that could not list (`<name>: could not list models
        (<reason>)`); with no router the plain listing and no lines. Models that can't call tools are left out
        (`offered`). Raises CatalogError when nothing answered."""
        if self.catalog is None:
            raise CatalogError("No model catalog is available")
        listing = getattr(self.catalog, "listing", None)
        if listing is None:
            return offered(await self.catalog.list()), []
        infos, failures = await listing()
        return offered(infos), failures

    def _backend_label(self, name: str) -> str:
        backend = getattr(self.catalog, "backend_of", None)
        label = backend(name) if backend is not None else "ollama"
        return "Ollama" if label == "ollama" else label

    async def model_length(self, name: str) -> int | None:
        if self.catalog is None:
            raise CatalogError("No model catalog is available")
        return await self.catalog.context_length(name)

    async def switch_model(
        self, name: str, looked: tuple[int | None, str | None] | None = None, client: str = LOCAL_CLIENT
    ) -> ModelSwitch:
        """Make `name` (an installed model) the one every later request uses, with a window that fits it, and
        remember it for the project (unless `remember_model` is off). Ollama failing leaves the old model and window in place. `client`'s switch
        claim is used when it holds it, else one is taken for the call (refused while another's is held)."""
        with self._switch_held(client, "/model") as refused:
            if refused is not None:
                return ModelSwitch([("warn", refused)])
            return await self._switch_model(name, looked)

    async def _switch_model(self, name: str, looked: tuple[int | None, str | None] | None) -> ModelSwitch:
        if self.catalog is None:
            return ModelSwitch([("error", "No model catalog is available")])
        try:
            scoped = getattr(self.catalog, "scoped", None)  # a router: ask only the backend `name` routes to
            infos = await (scoped(name) if scoped is not None else self.catalog).list()
            installed = [info.name for info in infos]
        except CatalogError as error:
            return ModelSwitch([("error", f"Could not list the installed models: {error}")])
        target = installed_name(name, installed)
        canonical: Callable[[str], str] = getattr(self.catalog, "canonical", str)  # a router's: `ollama/x` is `x`
        if target is not None:
            target = canonical(target)
        if target is None:
            # a router's Ollama listing also holds `ollama/<name>` for the installed check; each model is shown once
            shown = [n for n in installed if canonical(n) == n]
            listed = ", ".join(escape_display(n) for n in shown) or "none"
            return ModelSwitch([("error", f"Model {shown_name(name)} is not installed. Installed: {listed}")])
        if installed_name(self.provider.model, installed) == target and self.serves(target):
            return ModelSwitch([("info", f"Already using {escape_display(target)}.")])
        length: int | None = None
        failed: str | None = None
        listed_length = next((info.context_length for info in infos if info.name == target), None)
        if looked is not None:  # the picker already asked
            length, failed = looked
        elif listed_length is not None:  # the listing carries it (a provider's `/models`): no second request
            length = listed_length
        else:
            try:
                async with asyncio.timeout(SHOW_TIMEOUT):
                    length = await self.catalog.context_length(target)
            except CatalogError as error:
                failed = str(error)
            except TimeoutError:
                failed = f"{self._backend_label(target)} did not answer within {SHOW_TIMEOUT:g} s"
        warning = None
        if failed is not None:
            using = self.windows.fallback(target)
            warning = f"Could not read the context length of {escape_display(target)}; using {using}: {failed}"
        return self._use(target, self.windows.resolve(target, length), warning)

    def serves(self, model: str) -> bool:
        """Does a request reach the backend `model` names? One that shares only the current model's name doesn't count
        (see `RoutedProvider.serves`)."""
        serves: Callable[[str], bool] | None = getattr(self.provider, "serves", None)
        return serves is None or serves(model)

    async def use_model(self, target: str, window: int, client: str = LOCAL_CLIENT) -> ModelSwitch:
        """`switch_model` to a full name with a known window: no server is asked, so it works while Ollama is down."""
        with self._switch_held(client, "/model") as refused:
            if refused is not None:
                return ModelSwitch([("warn", refused)])
            return self._use(target, window)

    def _use(self, target: str, window: int, warning: str | None = None) -> ModelSwitch:
        """Switch, tell the agent and remember the choice; `warning` is said after the switch."""
        # Again, as a turn may have started there during the lookups. Nothing from here on awaits, so none can start
        # before the daemon has told every session.
        if self.other_session_busy():
            return ModelSwitch([("warn", OTHER_SESSION)])
        self.provider.switch(target, window)
        notices: list[tuple[Level, str]] = [("info", model_notice(target, window))]
        if warning is not None:
            notices.append(("warn", warning))
        recorded: list[AgentEvent] = []
        self.agent.model_switched(target, window, recorded.append)
        notices.extend((event.level, event.text) for event in recorded if isinstance(event, Notice))
        if not self.remember_model:
            return ModelSwitch(notices, target, window)
        try:
            self.permissions.save_project_key("model", target)
        except RuleSavedNotTrusted as error:
            notices.append(("warn", escape(str(error))))
        except (OSError, ValueError) as error:
            notices.append(("warn", f"Model saved for the run only: {escape(str(error))}"))
        return ModelSwitch(notices, target, window)

    # how hard the model thinks

    def _effort(self) -> tuple[str | None, str | None] | None:
        """What `/effort` chose for the current model and what the settings say; None: it has no such setting (Ollama)."""
        effort = getattr(self.provider, "effort", None)
        return effort() if effort is not None else None

    def _no_effort_on_ollama(self, model: str) -> str:
        """Why `/effort` offers nothing for an Ollama model, with the way out when its name says a hosted provider."""
        shown, name = escape_display(model), model.partition("/")[0]
        if not self.serves(model):  # named before its provider was connected
            return f"{shown} still runs on Ollama; run /model {shown} to use it on {name}"
        if unknown_prefix(model, ()) in PRESETS:
            return f"{shown} runs on Ollama, because {name} isn't connected; run /connect to use it there"
        return f"{shown} runs on Ollama; /effort is for hosted models"

    async def effort_menu(self) -> EffortMenu | str:
        """What `/effort` offers for the current model, or why it offers nothing."""
        model = self.provider.model
        if self._effort() is None:
            return self._no_effort_on_ollama(model)
        listed: ListedEfforts | None = None
        if (efforts := getattr(self.catalog, "efforts", None)) is not None:
            with contextlib.suppress(CatalogError):  # as if the provider didn't say
                listed = await efforts(model)
        if self.provider.model != model or (found := self._effort()) is None:
            return EFFORT_MODEL_CHANGED
        chosen, configured = found
        listed = listed or ListedEfforts(STRONGEST_FIRST, None, stated=False)
        if not listed.levels and chosen is None:  # one chosen while the list couldn't be read can still be taken back
            sent = f", but effort {configured} from the settings is still sent" if configured is not None else ""
            return f"{escape_display(model)} has no effort setting{sent}"
        return EffortMenu(
            model, listed.levels, listed.stated, chosen or configured, chosen is not None, configured, listed.default
        )

    def set_effort(self, menu: EffortMenu, level: str | None) -> tuple[Level, str]:
        """Send `level`, one of `menu.levels`, with every later request to the menu's model in this run (None: what the
        settings say again), and return what to tell the user. Awaits nothing: no turn can start in between."""
        if (reason := self.refusal("/effort")) is not None:
            return "warn", reason
        found = self._effort()
        if self.provider.model != menu.model or found is None:
            return "warn", EFFORT_MODEL_CHANGED
        model = escape_display(menu.model)
        if level is not None and level not in menu.levels:
            offered = f"{', '.join(menu.levels)} or {DEFAULT}" if menu.levels else DEFAULT
            return "error", f"Effort '{one_line(level, 40)}' is not offered for {model}; choose {offered}"
        chosen, configured = found
        name = level or menu.default_name
        before, after = chosen or configured, level or configured
        if before == after and (level is not None or chosen is None):
            return "info", f"Already using effort {name} for {model}"
        choose: Callable[[str | None], None] = getattr(self.provider, "choose_effort", lambda level: None)
        choose(level)
        text = f"Effort {name} for {model} until you quit"
        if self.agent.history and before != after:
            text += "; the next request may cost more, because the prompt cache can be lost"
        return "info", text

    # the last turn's diff, and the uncommitted changes

    async def diff_list(self) -> TurnDiff | None:
        return await self.agent.last_turn_diff()

    async def uncommitted(self) -> Uncommitted:
        return await self.agent.uncommitted()

    async def diff_file(self, diff: ChangeSet, item: DiffItem) -> FileDiff:
        return await self.agent.load_diff_file(diff, item)

    # life cycle

    def busy_tasks(self) -> list[asyncio.Task[None]]:
        """The job and hook tasks still running."""
        return [t for t in (self._task, self._hook_task) if t is not None and not t.done()]

    async def idle(self) -> None:
        """Wait until no job or hook task runs and every subscriber has drawn what it was given."""
        while True:
            if tasks := self.busy_tasks():
                await asyncio.wait(tasks)
                continue
            await self.bus.drained()
            if not self.busy_tasks():
                return

    def close(self) -> None:
        """The client is going away: cancel the job and the hooks and withdraw every ask (as the app's workers are
        cancelled when it quits; their cleanup runs on its own). Never raises."""
        self.closing = True
        self.outcome_applied(self._ending)  # no client will apply it now: release the claim (nothing is sent)
        self.asks.cancel_all("closing")
        for task in (self._task, self._hook_task):
            if task is not None and not task.done():
                task.cancel()

    async def aclose(self) -> None:
        """`close`, then wait until the cancelled job and hooks have run their cleanup (the daemon awaits this before it
        closes the runtime). Never raises but for the caller's own cancel."""
        self.close()
        tasks = self.busy_tasks()
        if tasks:
            await asyncio.wait(tasks)
