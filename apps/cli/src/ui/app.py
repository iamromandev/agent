"""The Textual app: layout, keys, the turn worker and the slash commands."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

from engine import (
    Agent,
    AgentBusy,
    AgentEvent,
    AssistantText,
    Compacting,
    EventSink,
    Notice,
    Phase,
    TaskProgress,
    TodosChanged,
    ToolFinished,
    ToolStarted,
    TurnEnded,
    UsageUpdate,
    info,
)
from engine.agents.loader import Agents
from engine.approval import ApplyDecision, ApplyJob, ApplyRequest, ApprovalRequest, Choice, Decision
from engine.client import clipboard
from engine.client.clipboard import ClipboardError, ClipboardUnsupported, PasteFolder
from engine.client.daemon import DaemonError, DaemonUnavailable, ProtocolMismatch
from engine.commands.builtins import BUILTINS
from engine.commands.loader import Command, Commands
from engine.compaction import turn_starts
from engine.configguard import ConfigGuard, HeldGlobal
from engine.configwatch import Cause
from engine.hooks.setup import Hooks
from engine.host.asks import AnswerResult, AskEvent, AskResolved
from engine.host.events import (
    Delivering,
    EntryEnd,
    JobEventsDone,
    ModeChanged,
    ModelChanged,
    ProviderState,
    QueueChanged,
    TurnOutcome,
    TurnUndone,
    UserEntry,
)
from engine.host.port import LocalPort
from engine.host.session import (
    SESSION_LOADING,
    TASKS_APPLY_RUNNING,
    ModelSwitch,
    SendResult,
    SessionHost,
    uninterrupted,
)
from engine.instruction_settings import InstructionSources
from engine.lsp.hub import LspHub
from engine.lsp.lines import lsp_line
from engine.mcp.hub import HubEvent, McpHub
from engine.memory.feature import MemoryFeature
from engine.mentions_index import FileIndex
from engine.mode import Mode
from engine.permissions.setup import Rules
from engine.provider.config import OLLAMA, ProvidersSetup
from engine.provider.connect import Connections, Draft
from engine.provider.connected import StoreRefused
from engine.provider.effort import DEFAULT as DEFAULT_EFFORT
from engine.provider.names import route, unknown_prefix
from engine.provider.presets import CUSTOM, PRESETS
from engine.questions import Question, Questions
from engine.session import (
    LoadedSession,
    SessionError,
    SessionInfo,
    SessionStore,
)
from engine.skills.loader import Skills
from engine.tasks.apply import ChosenJob, apply_jobs
from engine.tasks.manage import NO_COPIES, format_copy, match_copies, render_applied, summarize
from engine.tasks.runner import format_item
from engine.tasks.worktree import KeptCopy, WorktreeError, WorktreeStore
from engine.terminal.manager import TerminalError, TerminalManager
from engine.trust import TrustAsk, TrustOutcome, apply_trust
from engine.turn_diff import BANNER, NO_FILES, NOTHING, TurnDiff
from engine.uncommitted import NotAvailable, Uncommitted
from engine.usage import short_cost, summary
from engine.wire import models as wm
from sdk.events import ToolProgress
from sdk.guardrails.paths import strip_firmlink
from sdk.guardrails.setup import Guardrails, guard_of
from sdk.images import MAX_IMAGES, ImageError, read_image_fd, size_text, sniff
from sdk.models import (
    SHOW_TIMEOUT,
    CatalogError,
    ModelCatalog,
    ModelInfo,
    installed_name,
)
from sdk.provider import Image, SwitchableProvider
from sdk.text import escape, escape_display, one_line
from textual import events
from textual.app import App, ComposeResult, ScreenStackError, SuspendNotSupported
from textual.binding import Binding, BindingType
from textual.css.query import NoMatches
from textual.dom import DOMNode
from textual.message import Message
from textual.theme import BUILTIN_THEMES
from textual.widgets import Input, OptionList, Tabs, TextArea
from textual.worker import WorkerCancelled

from src.config.keymap import ACTIONS, TEXTUAL_QUIT, Keymap
from src.config.keymap import DEFAULT as DEFAULT_KEYMAP
from src.config.keymap import describe as describe_keys
from src.config.prefs import Prefs, pick_theme
from src.config.themes import CustomTheme
from src.ui import NEW, StartChoice, copy, editor, notify
from src.ui.find import Cursor, matches
from src.ui.hints import MIN_ROWS, hint_text
from src.ui.history import PromptHistory
from src.ui.later import Later
from src.ui.remote import NOT_SHARED, DaemonGone, Reconnected, RemotePort
from src.ui.screens.apply_tasks import ApplyTasksScreen
from src.ui.screens.approval import ApprovalScreen
from src.ui.screens.connect import ConnectPicker, CustomScreen, DisconnectPicker, DisconnectScreen, KeyScreen
from src.ui.screens.daemon_gone import DaemonGoneScreen
from src.ui.screens.diff import DiffScreen
from src.ui.screens.discard_tasks import DiscardTasksScreen
from src.ui.screens.effort import EffortPicker
from src.ui.screens.global_trust import GlobalTrustScreen
from src.ui.screens.mcp_trust import McpTrustScreen
from src.ui.screens.models import ModelPicker
from src.ui.screens.permission_trust import PermissionTrustScreen
from src.ui.screens.question import QuestionScreen
from src.ui.screens.sessions import SessionPicker
from src.ui.screens.themes import ThemePicker
from src.ui.screens.usage import UsageScreen
from src.ui.styles import ANSI, palette_of, set_palette
from src.ui.widgets.attachment_panel import AttachmentPanel
from src.ui.widgets.chat_input import PLACEHOLDER, ChatInput, InputRow
from src.ui.widgets.command_suggestions import CommandSuggestions
from src.ui.widgets.find_bar import FindBar, FindInput
from src.ui.widgets.key_hints import KeyHints
from src.ui.widgets.path_suggestions import PathSuggestions
from src.ui.widgets.queue_panel import QueuePanel
from src.ui.widgets.status import StatusBar, display_path
from src.ui.widgets.terminal import TerminalPane, TerminalView
from src.ui.widgets.todo_panel import TodoPanel
from src.ui.widgets.transcript import Entry, ToolEntry, Transcript
from src.ui.widgets.transcript import UserEntry as UserMessage

DIALOGS = (ApprovalScreen, ApplyTasksScreen, DiscardTasksScreen, DaemonGoneScreen, SessionPicker, ModelPicker, EffortPicker, McpTrustScreen, PermissionTrustScreen, GlobalTrustScreen, DiffScreen, UsageScreen, ThemePicker, QuestionScreen, ConnectPicker, CustomScreen, KeyScreen, DisconnectPicker, DisconnectScreen)  # modal screens (and the diff viewer): the app's own keys leave them alone
KEY_GUARD = 0.5  # seconds an approval dialog that opens over a terminal ignores keys: they were meant for it


_HELP_NAMES = {"escape": "Esc", "tab": "Tab"}


def _help_key(key: str) -> str:
    """A key as the help has always written it: `Esc`, `Tab`, `ctrl+\\`."""
    key = _HELP_NAMES.get(key, key)
    return key[: -len("backslash")] + "\\" if key.endswith("backslash") else key


class ExportFailure(Exception):
    """A user-facing `/export` refusal whose text is already escaped."""


_ESCAPE_TOKEN = re.compile(r"\\\\|\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}|.", re.DOTALL)


def _cut_escaped(text: str, limit: int) -> str:
    """The longest prefix of already escaped `text` with at most `limit` characters that never ends inside a
    `\\xNN`, `\\uNNNN` or `\\UNNNNNNNN` escape."""
    out = 0
    for match in _ESCAPE_TOKEN.finditer(text):
        if match.end() > limit:
            break
        out = match.end()
    return text[:out]


def _export_inside(parent: Path, root: Path) -> Path | None:
    """`parent` relative to `root` when it lies inside, compared as the guardrails compare paths (no macOS
    `/System/Volumes/Data` prefix, case-insensitive on macOS); None when outside."""
    a, b = strip_firmlink(str(parent)), strip_firmlink(str(root))
    if sys.platform == "darwin":
        a, b = a.lower(), b.lower()
    b = b.rstrip("/")
    if a != b and not a.startswith(b + "/"):
        return None
    return Path(strip_firmlink(str(parent))[len(strip_firmlink(str(root)).rstrip("/")) :].lstrip("/"))


def help_text(keymap: Keymap) -> str:
    """The key and command help; every key named is the one the action has in `keymap`."""

    def keys(action: str) -> str:
        return " / ".join(_help_key(k) for k in keymap.keys_for(action)) or "(no key)"

    scrolling = (
        f"{keys('chat.page_up')} / {keys('chat.page_down')} scroll the conversation · {keys('chat.bottom')} go to the newest text · "
        f"{keys('chat.find')} find in the conversation (Up / Down older / newer match, with nothing typed your own messages; Enter stay, Esc back, "
        f"{keys('chat.copy_found')} copy the entry) · /copy copy the last reply · "
    )
    later = f"/queue <text> or {keys('input.queue')} send a message after this turn (/queue alone takes the waiting ones back; so does an interrupt) · "
    return (
        f"Enter send · {keys('input.newline')} new line · {keys('input.paste_image')} paste an image (macOS) · Up / Down recall earlier prompts (on the first / last row) · {keys('input.editor')} or /editor [text] edit the prompt in $EDITOR · {keys('app.interrupt')} on an empty input clears pasted images · {keys('app.mode')} switch BUILD/PLAN · Enter during a turn adds the message to it after the running tool calls ({keys('app.interrupt')} before that puts it back) · {keys('app.interrupt')} interrupt · "
        f"{keys('app.quit')} copy the selected text, and with none interrupt (quit when idle) · " + later + scrolling +
        f"{keys('app.terminal')} terminal pane (show, hide, back to chat) · "
        f"{keys('app.focus_chat')} back to chat · {keys('terminal.prev_tab')} / {keys('terminal.next_tab')} switch terminal tab (these four work inside a terminal too) · "
        f"{keys('terminal.close_tab')} close an exited terminal's tab (or the clicked one) · / suggests commands · /new or /clear new session · "
        "/sessions switch session · /rename <title> name this session (/rename <title>) · /fork fork this session into a new one · "
        "/mcp MCP servers and their tools · /permissions saved permission rules · "
        "/guardrails protected paths, environment filter and redaction · /hooks configured hooks · /lsp language servers and their state · /providers configured and connected model providers · /connect [openrouter|openai|lmstudio|custom] set up a hosted model · /disconnect [name] remove a connected provider and its key · /skills loaded skills · /agents loaded subagents · /compact shrink the context · /model switch model · /effort [level] how hard a hosted model thinks, until you quit (/effort default goes back) · /theme pick a theme · /keys show the key bindings · /init write AGENTS.md · /undo undo the last turn · /redo bring back what /undo took · /diff show the last turn's changes · /usage session token totals · /export [md|json] [path] export this session · /tasks kept task copies (list, apply, discard) · !cmd run a shell command (no model turn, one /undo step) · /help this help · /quit exit"
    )


HELP = help_text(DEFAULT_KEYMAP)

MCP_USAGE = "usage: /mcp [login <name> | logout <name>]"


def open_browser(url: str) -> bool:
    """Open `url` in the user's browser: one argument to `open` or `xdg-open`, never a shell. Tests replace this."""
    program = {"darwin": "open", "linux": "xdg-open"}.get(sys.platform)
    if program is None:
        import webbrowser

        return webbrowser.open(url)
    try:
        subprocess.Popen([program, url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True


SHARED_INFO = frozenset({"/mcp", "/permissions", "/guardrails", "/hooks", "/memory", "/providers", "/skills", "/agents"})  # the daemon's
TASKS_USAGE = "usage: /tasks [apply <id> | discard <id|all>]"
TASKS_APPLY_USAGE = "usage: /tasks apply <id>"
SHELL_LOCAL_ONLY = "! commands only work in local sessions (not with --shared)"
SHELL_RUNNING = "a ! command is running"
QUEUE_PLAIN = "only a plain message can be queued, not a / or ! command"
QUEUE_IMAGES = "a message with pasted images cannot be queued"
NOTIFY_AFTER = 10.0  # seconds a turn must have run for its end to notify
NOTIFY_GAP = 1.0  # asks that open at once share one notification
TASKS_LIST_PARALLEL = 4  # copies whose diff is asked to git at once
LOOKUP_GRACE = 0.5  # seconds the picker waits past SHOW_TIMEOUT, so the catalog's own timeout error is the one said
FAILED_SHOWN = 200

CONNECT_CHOICES = (*PRESETS, CUSTOM)
CONNECT_USAGE = f"/connect takes nothing or one of {', '.join(CONNECT_CHOICES[:-1])} or {CONNECT_CHOICES[-1]}; it asks for the key itself"
USE_CONNECT = "run /connect to use a hosted model"
USE_MODEL = "run /model to pick a hosted one"

NOT_CONNECTED = "that provider is not connected; /disconnect alone lists those that are"

_CONNECT = re.compile(r"(\s*(?:/queue\s+)*)(/(?:dis)?connect)(\S*)(.*)", re.DOTALL | re.IGNORECASE)
_COMMAND = re.compile(r"/(\S+)(\s.*)?\Z", re.DOTALL)


NOTICE_LIMIT = 4000  # characters of one `/memory` notice, before redaction


def without_connect_text(text: str, commands: Commands, providers: Collection[str]) -> tuple[str, str] | None:
    """What of a sent text may be kept, and its command, when something follows `/connect` or `/disconnect` that isn't a
    choice of the one or one of `providers` for the other, also joined to it: it may be a key. None: all of it may be
    kept. The user's own `/connect-x` is another command."""
    if (found := _CONNECT.fullmatch(text)) is None:
        return None
    before, command, joined, rest = found.groups()
    if joined:
        if commands.get(f"{command}{joined}"[1:]) is not None:
            return None
    elif rest.strip() in ("", *(CONNECT_CHOICES if command.lower() == "/connect" else providers)):
        return None
    return f"{before}{command}", command.lower()


def _reason(error: BaseException | str) -> str:
    """An error's text for one notice: cut first, then escaped, so the cut never splits an escape. Text the daemon
    already escaped is printable ASCII, which `escape` leaves as it is."""
    return escape(str(error)[:FAILED_SHOWN])


class AgentApp(App[None]):
    CSS = """
    #transcript { height: 1fr; }
    """
    ENABLE_COMMAND_PALETTE = False  # it would open over a pending approval dialog
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("tab", "toggle_mode", "Mode", priority=True, id="app.mode"),
        Binding("escape", "interrupt_turn", "Interrupt", priority=True, id="app.interrupt"),
        Binding("ctrl+c", "interrupt_or_quit", "Interrupt / quit", priority=True, show=False, id="app.quit"),
        Binding("ctrl+t", "toggle_terminal", "Terminal", priority=True, id="app.terminal"),
        Binding("ctrl+backslash", "focus_input", "Chat", priority=True, show=False, id="app.focus_chat"),
        Binding("ctrl+pageup", "terminal_tab(-1)", "Previous terminal", priority=True, show=False, id="terminal.prev_tab"),
        Binding("ctrl+pagedown", "terminal_tab(1)", "Next terminal", priority=True, show=False, id="terminal.next_tab"),
        Binding("ctrl+w", "close_terminal_tab", "Close terminal tab", priority=True, show=False, id="terminal.close_tab"),
        Binding("pageup", "chat_page(-1)", "Scroll up", priority=True, show=False, id="chat.page_up"),
        Binding("pagedown", "chat_page(1)", "Scroll down", priority=True, show=False, id="chat.page_down"),
        Binding("ctrl+end", "chat_bottom", "Bottom", priority=True, show=False, id="chat.bottom"),
        Binding("ctrl+f", "chat_find", "Find", priority=True, show=False, id="chat.find"),
        Binding("ctrl+y", "copy_found", "Copy", priority=True, show=False, id="chat.copy_found"),
    ]
    # Tab, Esc and Ctrl+C are the app's, except while a terminal has focus: they belong to its process then.
    TERMINAL_KEYS: ClassVar[frozenset[str]] = frozenset({"toggle_mode", "interrupt_turn", "interrupt_or_quit"})

    def __init__(
        self,
        port: LocalPort | RemotePort,
        *,
        start: StartChoice = NEW,
        on_close: Callable[[], Awaitable[None]] | None = None,
        terminals: TerminalManager | None = None,
        mcp: McpHub | None = None,
        lsp: LspHub | None = None,
        instruction_sources: InstructionSources | None = None,
        mcp_trust: Callable[[], None] | None = None,
        permission_warnings: Sequence[str] = (),
        commands: Commands | None = None,
        skills: Skills | None = None,
        agents: Agents | None = None,
        launch_notices: Sequence[str] = (),
        paste: PasteFolder | None = None,
        tasks: WorktreeStore | None = None,
        config_guard: ConfigGuard | None = None,
        held: HeldGlobal | None = None,
        memory: MemoryFeature | None = None,
        providers: ProvidersSetup | None = None,
        connections: Connections | None = None,
        model: str | None = None,
        prefs: Prefs | None = None,
        themes: Sequence[CustomTheme] = (),
        save_theme: Callable[[str], Awaitable[None]] | None = None,
        keymap: Keymap | None = None,
        questions: Questions | None = None,
        history: PromptHistory | None = None,
    ) -> None:
        super().__init__()
        self.prompts = history if history is not None else PromptHistory(None, str)  # None: kept in memory only
        self.questions = questions  # `ask_user`: this app is who answers (None: the tool is not offered)
        self.keymap = keymap if keymap is not None else DEFAULT_KEYMAP
        self.diff_split: bool | None = None  # `v` in /diff, until the app closes; None: by the pane's width
        # The live session: its turn pipeline, claims and queue are the host's; this app draws them and keeps the
        # input box, the pasted images, the terminals and the image pull.
        self.port = port
        # What the marker holds until the next launch besides the allow rules, hooks and servers (shown and asked about
        # with them): the global keepEnv and the global commands, skills and agents.
        self._held = held if held is not None else HeldGlobal()
        self._daemon_memory = False  # `--shared`: the daemon runs with memory (read with its custom commands)
        self.memory = memory  # `/memory` (None: memory is off, or --shared, where the daemon answers)
        self.connections = connections  # `/connect` and `/disconnect` (None: --shared)
        self._launch_providers = providers if providers is not None else ProvidersSetup()
        # The config watch's reaction object: its warnings go to the transcript, `/guardrails` lists its changes, and
        # its marker (an earlier run's change to the global config) opens the global trust dialog at launch.
        self.config_guard = config_guard
        self._loop_thread: int | None = None  # the thread the app's event loop runs on, once mounted
        self.tasks = tasks  # `/tasks`: the kept copies of the `tasks` tool (None: no such tool in this run)
        self._on_close = on_close
        self.terminals = terminals
        self.mcp = mcp
        self.lsp = lsp  # the language servers (None: off, or --shared, where there are none)
        self.instruction_sources = instruction_sources  # the project's instruction URLs wait on its trust (None: --shared)
        self._mcp_trust = mcp_trust  # remembers that the user trusted the project's servers
        self._permission_warnings = (*permission_warnings, *self.keymap.warnings)  # the key warnings show with the rest
        self.prefs = prefs  # the `tui` key of the settings files (None: none were read)
        self._save_theme = save_theme  # None: there is no settings file to save to in this mode
        self._theme_picking = False
        self._custom_themes = tuple(themes)  # registered at mount, before the launch theme is picked
        self._theme_chosen = False  # the palette follows the theme only once settings or /theme chose one
        self.commands = commands if commands is not None else Commands({}, ())
        self._shown_command_warnings: set[str] = set()  # the daemon's command warnings already in the transcript
        self.skills = skills if skills is not None else Skills({}, ())
        self.agents = agents if agents is not None else Agents.empty()
        self.workspace = port.workspace
        if isinstance(port, LocalPort):  # the host's own, under the names the app has always used for them
            host = port.host
            self.permissions = host.permissions
            self.guard = host.guard
            self.hooks = host.hooks
            self.store: SessionStore | None = host.store
        else:  # `--shared`: the rules, hooks and guardrails are the daemon's (its `info` route lists them)
            self.permissions = Rules.empty()
            self.guard = Guardrails.off(self.workspace)
            self.hooks = Hooks.empty()
            self.store = None
            port.on_suggestions = self._paths_refreshed
        self.start = start
        self._wanted_model = model  # `--shared --model`: the daemon's session decides; a different one is said
        self._launch_notices = tuple(launch_notices)  # info lines for the transcript, already escaped
        self._indexing = False
        self._reindex_pending = False
        self._shutting_down = False
        self.paste = paste if paste is not None else PasteFolder(self.workspace)  # removed when the app quits
        self._pending: list[tuple[Path, str, tuple[int, int, int, int]]] = []  # pasted images waiting: (file, chip label, identity)
        self._taken: tuple[int, list[tuple[Path, str, tuple[int, int, int, int]]]] | None = None  # (turn, chips it took)
        # Images of messages the running turn could not take: no other message may take them until they are pending again.
        self._held_images: list[tuple[Path, str, tuple[int, int, int, int]]] = []
        self._ask_screens: dict[str, ApprovalScreen | ApplyTasksScreen | PermissionTrustScreen] = {}  # open ask dialogs by ask id
        self._progress_call: str | None = None  # the call whose live line the status bar shows
        self._finished_since_toggle = False  # a tool finished after a mid-turn mode toggle
        self._signals_before: dict[signal.Signals, Any] = {}  # what SIGTERM and SIGHUP did before the app
        self._keys_ignored_until = 0.0  # time.monotonic() until which an approval dialog takes no keys
        self._clock: Callable[[], float] = time.monotonic  # of the notifications; tests replace it and the write
        self._terminal_write: Callable[[str], None] = self._write_terminal
        self._turn_started: float | None = None  # when the running turn's first message was delivered
        self._notified = float("-inf")
        self._closing_tabs: set[str] = set()  # terminals whose tab is being closed (they are being stopped)
        self._platform = sys.platform  # how the clipboard is reached; tests replace it
        self.later = Later()  # messages held until the running job has ended, sent one by one (`_send_later`)
        self._later_due = False  # a job ended normally: the first held message goes next
        self._job_failed = False  # the app's own job (a `!command`, `/tasks apply`) did not end well; read by its outcome
        self._later_stop = False  # the user interrupted the running job: however it ends, nothing held is sent
        self._find_bar = FindBar()
        self._find_cursor: Cursor[Entry] = Cursor()
        self._find_view: object = None  # the view from before the bar opened
        self._find_marked: Entry | None = None
        self._find_opened: ToolEntry | None = None  # the folded tool call find opened

    @property
    def shared(self) -> bool:
        """The session lives in the workspace's daemon (`agent --shared`)."""
        return not isinstance(self.port, LocalPort)

    @property
    def providers(self) -> ProvidersSetup:
        """The providers of this moment: `/connect` changes them during the run."""
        return self.connections.setup if self.connections is not None else self._launch_providers

    def _local(self) -> LocalPort:
        """The in-process port; what only it has (the host, the agent, the file index) is never used in shared mode."""
        if not isinstance(self.port, LocalPort):
            raise RuntimeError("not available in --shared mode")
        return self.port

    @property
    def host(self) -> SessionHost:
        return self._local().host

    @property
    def agent(self) -> Agent:
        return self._local().host.agent

    @property
    def provider(self) -> SwitchableProvider:
        return self._local().host.provider

    @property
    def catalog(self) -> ModelCatalog | None:
        return self._local().host.catalog

    @property
    def file_index(self) -> FileIndex:
        return self._local().file_index

    class McpEvent(Message):
        """An MCP server became ready, failed or exited, or the hub has a warning."""

        def __init__(self, event: HubEvent) -> None:
            super().__init__()
            self.event = event

    class QuestionAsked(Message):
        """The model's `ask_user`: show the dialog and set `answer` (None: skipped)."""

        def __init__(self, screen: QuestionScreen, answer: asyncio.Future[str | None]) -> None:
            super().__init__()
            self.screen = screen
            self.answer = answer

    class HistoryProblem(Message):
        """The prompt history could not be saved (posted by its writer thread)."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def compose(self) -> ComposeResult:
        yield Transcript(id="transcript")
        if self.terminals is not None:
            yield TerminalPane(self.terminals)
        yield TodoPanel(id="todos")
        yield QueuePanel(id="queue")
        yield AttachmentPanel(id="attachments")
        yield CommandSuggestions(id="suggestions")  # above the input
        yield PathSuggestions(id="path-suggestions")
        yield self._find_bar
        yield InputRow(ChatInput(id="input", placeholder=PLACEHOLDER))
        yield KeyHints(id="hints")
        yield StatusBar()

    def handle_bindings_clash(self, clashed_bindings: set[Binding], node: DOMNode) -> None:
        """Clashes are warned about once at launch (`build_keymap`), not on every key press."""

    def on_mount(self) -> None:
        self.set_keymap(self.keymap.textual())
        self.query_one(ChatInput).keymap = self.keymap
        for custom in self._custom_themes:
            self.register_theme(custom.theme)
        self.theme_changed_signal.subscribe(self, lambda _theme: self._sync_palette())
        self._sync_palette()  # ANSI unless a theme is chosen: the palette is process-wide, so reset it first
        self._apply_launch_theme()
        status = self.query_one(StatusBar)
        status.model = escape_display(self.port.model)
        status.window = self.port.window
        status.workspace = display_path(self.workspace)
        status.mode = self.port.mode
        self.query_one(ChatInput).suggestions = self.query_one(CommandSuggestions)
        self.query_one(ChatInput).paths = self.query_one(PathSuggestions)
        self.query_one(ChatInput).focus()
        self.query_one(ChatInput).prompts = self.prompts
        self.prompts.on_problem = self._history_problem
        self.run_worker(self.prompts.load, thread=True, group="history", exit_on_error=False)
        self.watch(status, "busy", lambda _: self._refresh_hints(), init=False)
        self._find_timer = self.set_interval(0.2, self._find_again, pause=True)  # entries change while the bar is open
        # A failed check shows `not ready` (a `ProviderState`); the host itself asks again before the next turn.
        self._refresh_hints()
        self._apply_height(self.size.height)
        self._reindex()
        self._stop_on_signals()
        self._loop_thread = threading.get_ident()
        if self.questions is not None:
            self.questions.handler = self._ask_user
        if self.config_guard is not None:  # a reaction on another thread tells its listeners on this loop
            self.config_guard.attach_loop(asyncio.get_running_loop())
        self.port.begin_switch()  # claimed before any worker runs (nothing else can hold it yet): `_start` releases it
        if isinstance(self.port, RemotePort):  # the session is opened (and its stream subscribed) by the worker
            self.run_worker(self._start_remote(self.port), group="start")
            return
        # the host's events, drawn one after the other; a turn sent here takes the pasted images
        self.port.subscribe(self._on_port_event, self._on_ask, self._attachments, self._attachments_back)
        self.run_worker(self._run_check(), group="check")
        self.run_worker(self._start(), group="start")

    def _refresh_hints(self) -> None:
        """Recompute the key-hints line; called wherever one of its inputs changes."""
        try:
            chat = self.query_one(ChatInput)
            hints = self.query_one(KeyHints)
            self.query_one(StatusBar)
        except NoMatches:  # an early event, before `compose` finished
            return
        hints.show(
            hint_text(
                busy=self._queueing(),  # exactly when Esc interrupts and Enter queues
                popup_open=chat.popup_open,
                terminal_focused=isinstance(self.focused, TerminalView),
                has_terminals=self.terminals is not None,
                keymap=self.keymap,
                below=self.query_one(Transcript).below,
                finding=isinstance(self.focused, FindInput),
            )
        )
        self._apply_height(self.size.height)

    def _apply_height(self, rows: int) -> None:
        try:
            hints = self.query_one(KeyHints)
            # A low window drops the line, but not while it has news.
            hints.display = rows >= MIN_ROWS or self.query_one(Transcript).below or hints.news
        except NoMatches:
            return

    def on_resize(self, event: events.Resize) -> None:
        self._apply_height(event.size.height)

    async def _run_check(self) -> bool:
        """Ask the provider whether it is ready (the host publishes the answer, shown by `_on_host_event`)."""
        return await self.port.check()

    async def _start(self) -> None:
        source: Literal["startup", "resume"] = "startup"
        try:  # the switch claimed in `on_mount` is held until the hook is done: no turn can overlap it
            try:
                source = await self._open_start_session()
                await self._announce_instructions()
            finally:
                self._start_mcp()  # after the session is drawn (a redraw would wipe the servers' notices), before the hook
                self._listen_config()  # also after the draw: a change seen during the launch is shown now
                self._start_trust()
            await self._session_started(source)
        finally:
            self.port.end_switch()

    # shared mode (`agent --shared`): the session is the daemon's

    async def _start_remote(self, port: RemotePort) -> None:
        """Reach the daemon, open the session the command line asked for, draw it from its snapshot, then follow its
        stream. The switch claimed in `on_mount` is held until then, so no message is sent before the session is."""
        transcript = self.query_one(Transcript)
        try:
            while True:  # unreachable: ask whether to keep waiting (a daemon of another version: quit, naming it)
                try:
                    await port.connect()
                    opened = await self._open_remote_start(port)
                except ProtocolMismatch as exc:
                    self.exit(return_code=1, message=f"agent --shared: {exc}")
                    return
                except (DaemonUnavailable, DaemonError) as exc:
                    opened, reason = None, f"the agent daemon cannot be reached: {exc}"
                else:
                    reason = "the agent daemon cannot be reached"
                if opened is not None:
                    break
                if not await self.push_screen_wait(DaemonGoneScreen(reason)):
                    self.exit(return_code=1, message=f"agent --shared: {reason}")
                    return
            snapshot, title, count = opened
            await self._show_snapshot(snapshot)
            if title:
                await transcript.add_notice("info", f'Resumed "{title}" ({count} messages)')
            if self._wanted_model is not None and snapshot.model != self._wanted_model:
                await transcript.add_notice(
                    "info", f"this session runs {escape_display(snapshot.model)}; /model switches it for every client"
                )
            await self._load_daemon_commands(port)
            port.subscribe(self._on_port_event, self._on_ask)
            for ask in port.pending_asks():  # asked while no client was attached: shown now
                self._on_ask(ask)
        except Exception as exc:  # a bug or a bad answer must not take the app down: it says so and stays usable
            with contextlib.suppress(Exception):
                await transcript.add_notice("error", f"agent --shared: could not open the session: {escape(str(exc))[:200]}")
        finally:
            port.end_switch()

    async def _load_daemon_commands(self, port: RemotePort) -> None:
        """The daemon's custom commands, for the suggestions and `/help`; their bodies stay on the daemon, which expands
        `/name args` itself."""
        transcript = self.query_one(Transcript)
        try:
            rows, warnings = await port.commands()
        except (DaemonError, DaemonUnavailable) as exc:  # the previous set stays: suggestions must not vanish
            await transcript.add_notice(
                "warn", f"could not read the daemon's custom commands ({escape(str(exc))[:200]}); the list may be out of date"
            )
            return
        self._daemon_memory = port.memory_on
        self.commands = Commands({n: Command(n, "", d or None, "global" if s == "global" else "project") for n, s, d in rows}, ())
        for warning in warnings:  # as the launch of a plain app shows them; a refetch does not repeat one
            if warning not in self._shown_command_warnings:
                self._shown_command_warnings.add(warning)
                await transcript.add_notice("warn", warning)

    async def _open_remote_start(self, port: RemotePort) -> tuple[wm.Snapshot, str, int] | None:
        """The start session as `--continue`, `--resume` or the picker chose it (a new one otherwise, also when the
        chosen one cannot be opened: the notice says why). `(snapshot, title, message count)`; None: unreachable."""
        transcript = self.query_one(Transcript)
        kind = self.start.kind
        resume: str | None = None
        title, count = "", 0
        if kind == "continue":
            resume = "latest"
        elif kind == "resume":
            resume = self.start.session_id or ""
        elif kind == "pick":
            try:
                infos = await port.list_sessions()
            except (DaemonError, DaemonUnavailable) as exc:
                await transcript.add_notice("warn", f"could not list the sessions: {escape(str(exc))}")
                infos = []
            if not infos:
                await transcript.add_notice("info", "No saved sessions for this folder")
            else:
                chosen = await self.push_screen_wait(SessionPicker(infos))
                info = next((i for i in infos if i.id == chosen), None)
                if info is not None:
                    resume, title, count = info.id, info.title, info.message_count
        try:
            try:
                return await port.open(resume, self._wanted_model, "resume" if resume else "startup"), title, count
            except DaemonError as exc:
                if resume is None:
                    raise
                await transcript.add_notice("error", escape(exc.text))
                return await port.open(None, self._wanted_model, "startup"), "", 0
        except (DaemonError, DaemonUnavailable) as exc:
            await transcript.add_notice("error", f"agent daemon: {escape(str(exc))}")
            return None

    async def _show_snapshot(self, snapshot: wm.Snapshot) -> None:
        """Redraw the transcript, the panels and the status bar from a snapshot of the daemon's session."""
        port = self._remote()
        transcript = self.query_one(Transcript)
        self._close_find()
        await transcript.clear_all()
        await transcript.replay(port.snapshot_session(snapshot).items)
        if port.turn_active and not port.undoing:  # an undo draws no turn and has no outcome that would close one
            transcript.join_running()
        self.query_one(TodoPanel).show(port.todos)
        self._show_queue()
        status = self.query_one(StatusBar)
        status.model = escape_display(port.model)
        status.window = port.window
        status.mode = port.mode
        status.pending_mode = False
        status.busy = port.turn_active
        self._refresh_hints()

    def _remote(self) -> RemotePort:
        if not isinstance(self.port, RemotePort):
            raise RuntimeError("only in --shared mode")
        return self.port

    async def _daemon_gone(self, gone: DaemonGone) -> None:
        """The daemon did not come back: quit, or keep waiting (the typed text stays in the box either way)."""
        keep = await self.push_screen_wait(DaemonGoneScreen(gone.reason))
        if keep:
            self._remote().keep_waiting()
        else:
            self.exit()

    async def _refuse_shared(self) -> None:
        await self.query_one(Transcript).add_notice("warn", NOT_SHARED)

    def _paths_refreshed(self) -> None:
        """A `--shared` path lookup came back: show it if the input still asks for it."""
        with contextlib.suppress(NoMatches, ScreenStackError):
            self._update_paths(self.query_one(ChatInput))

    def _start_mcp(self) -> None:
        """Start the configured MCP servers in the background; their events become notices."""
        if self.mcp is None:
            return
        self.mcp.listen(self._post_mcp_event)
        self.mcp.start()  # never the untrusted ones

    def _listen_config(self) -> None:
        if self.config_guard is not None:
            self.config_guard.listen(self._config_changed)

    def _config_changed(self, text: str) -> None:
        """A config watch warning (already escaped) for the transcript; from any thread."""
        if self._shutting_down:
            raise RuntimeError("the app is closing")  # the guard keeps the text: it is printed after the app
        if self._loop_thread is None or threading.get_ident() == self._loop_thread:
            self.call_later(self._show_config_change, text)
        else:
            self.call_from_thread(self._show_config_change, text)  # raises when the app is not running: kept

    async def _show_config_change(self, text: str) -> None:
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            await self.query_one(Transcript).add_notice("warn", text)

    def _global_waiting(self) -> bool:
        """An earlier run saw the global config change (the marker), and its rules, hooks and servers wait for a yes."""
        return (
            self.config_guard is not None
            and self.config_guard.marker_set
            and not self.permissions.global_active
            and not self.permissions.global_revoked
        )

    def _project_urls(self) -> list[str]:
        """The project's instruction URLs that wait for its trust (the prompt lists them)."""
        return self.instruction_sources.project_urls() if self.instruction_sources is not None else []

    def _start_trust(self) -> None:
        """One worker for everything to show or ask at launch: the permission warnings, then the global config
        prompt, then the MCP prompt, then the permission prompt. One after the other, so two prompts never overlap."""
        if (
            self._permission_warnings
            or self._launch_notices
            or self.commands.warnings
            or self.skills.warnings
            or self.permissions.untrusted_allow
            or self.hooks.untrusted()
            or (self.mcp is not None and self.mcp.untrusted("project"))
            or (self.lsp is not None and self.lsp.untrusted_project())
            or self._project_urls()
            or self._global_waiting()
        ):
            self.run_worker(self._ask_trust(), group="trust")

    async def _ask_trust(self) -> None:
        transcript = self.query_one(Transcript)
        for warning in (*self._permission_warnings, *self.commands.warnings, *self.skills.warnings):
            await transcript.add_notice("warn", warning)
        for line in self._launch_notices:
            await transcript.add_notice("info", line)
        if self._global_waiting():
            await self._ask_global_trust()
        if self.mcp is not None and self.mcp.untrusted("project"):
            await self._ask_mcp_trust()
        await self._ask_permission_trust()

    async def _ask_global_trust(self) -> None:
        """Ask once whether to use the global allow rules, hooks and MCP servers again; only a yes clears the marker
        (the agent's own write) and turns them on. No, or Esc, keeps them off for this run and keeps the marker."""
        guard = self.config_guard
        if guard is None:
            return
        servers = self.mcp.untrusted("global") if self.mcp is not None else []
        hooks = [entry for entry in self.hooks.entries if entry.source == "global"]
        marker = await asyncio.to_thread(guard.marker_info)
        transcript = self.query_one(Transcript)
        for line in self._held.notices():  # one per kind, with its count (names come from files: counts only here)
            await transcript.add_notice("warn", line)
        self._keys_ignored_until = time.monotonic() + KEY_GUARD  # keys typed for the chat must not answer it
        self._attention("trust")
        screen = GlobalTrustScreen(
            self.permissions.global_allow,
            hooks,
            servers,
            marker,
            deny=self.permissions.global_deny,
            held=self._held,
            lsp=[lsp_line(s) for s in self.lsp.untrusted_global()] if self.lsp is not None else [],
        )
        trusted = await self.push_screen_wait(screen)
        # the marker is removed (and the store written) off the event loop
        outcome = await asyncio.to_thread(
            apply_trust,
            "global_trust",
            bool(trusted),
            guard=guard,
            servers=[s.name for s in servers],
            held_any=self._held.any,
        )
        await self._show_trust(outcome)

    async def _ask_permission_trust(self) -> None:
        """Ask once whether to trust the project's allow rules and hooks (one decision for the file's bytes); only a
        yes turns them on."""
        rules = self.permissions.untrusted_allow
        hooks = self.hooks.untrusted()
        servers = self.lsp.untrusted_project() if self.lsp is not None else []
        urls = self._project_urls()
        if not rules and not hooks and not servers and not urls:
            return
        self._keys_ignored_until = time.monotonic() + KEY_GUARD  # keys typed for the chat must not answer it
        self._attention("trust")
        trusted = await self.push_screen_wait(PermissionTrustScreen(rules, hooks, lsp=[lsp_line(s) for s in servers], urls=urls))
        outcome = await asyncio.to_thread(  # writes the trust store: not on the event loop
            apply_trust,
            "permission_trust",
            bool(trusted),
            permissions=self.permissions,
            has_rules=bool(rules),
            has_hooks=bool(hooks),
            has_lsp=bool(servers),
            has_urls=bool(urls),
        )
        await self._show_trust(outcome)

    async def _ask_mcp_trust(self) -> None:
        """Ask once whether to start the project's MCP servers; only a yes starts them."""
        if self.mcp is None:
            return
        servers = self.mcp.untrusted("project")  # the global ones held by the marker have their own prompt
        self._keys_ignored_until = time.monotonic() + KEY_GUARD  # keys typed for the chat must not answer it
        self._attention("trust")
        trusted = await self.push_screen_wait(McpTrustScreen(servers))
        outcome = await asyncio.to_thread(
            apply_trust, "mcp_trust", bool(trusted), mcp_trust=self._mcp_trust, servers=[s.name for s in servers]
        )
        await self._show_trust(outcome)

    async def _show_trust(self, outcome: TrustOutcome) -> None:
        """The notices of a trust decision, then the MCP servers it turned on (on the event loop)."""
        transcript = self.query_one(Transcript)
        for level, text in outcome.notices:
            await transcript.add_notice(level, text)
        if self.mcp is not None and outcome.start:
            self.mcp.start(outcome.start)

    def _post_mcp_event(self, event: HubEvent) -> None:
        self.post_message(self.McpEvent(event))

    async def on_agent_app_mcp_event(self, message: McpEvent) -> None:
        kind, server, text = message.event
        match kind:
            case "ready":
                level, line = "info", f"mcp {server} ready · {text}"
            case "failed":
                level, line = "warn", f"mcp {server} failed: {text}"
            case "exited":
                level, line = "warn", f"mcp {server} exited: {text}"
            case "warn":
                level, line = "warn", f"mcp {server}: {text}" if server else text
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            await self.query_one(Transcript).add_notice(level, line)

    async def _announce_instructions(self) -> None:
        """Show which AGENTS.md files are in effect; never raises. The caller holds the switch claim."""
        try:
            notice = await asyncio.to_thread(self.port.instructions_notice)
            if notice is not None:
                await self.query_one(Transcript).add_notice(notice.level, notice.text)
        except Exception as exc:  # a failure here must not take the app down
            self.port.forget_instructions_notice()  # not shown: the next turn announces it again
            with contextlib.suppress(Exception):
                await self.query_one(Transcript).add_notice("error", f"Could not read AGENTS.md: {exc}")

    async def _session_started(self, source: Literal["startup", "resume", "new", "switch"]) -> None:
        """Run the SessionStart hooks (the session is drawn and its notices are in); never raises. The caller holds the
        switch claim, so no message is accepted while a hook runs. The hook runs as the host's own task, which Esc
        cancels: the runner then kills the hook's process group."""
        if not self.hooks.has("SessionStart"):
            return  # nothing to run, so nothing for Esc or ctrl+c to interrupt
        events = await self.port.session_started(source)
        with contextlib.suppress(Exception):
            transcript = self.query_one(Transcript)
            for event in events:
                if isinstance(event, Notice):
                    await transcript.add_notice(event.level, event.text)

    async def _finish_new_session(self) -> None:
        """The end of `/new` and `/clear`: the SessionStart hook, then release the claim the command took."""
        try:
            await self._session_started("new")
        finally:
            self.port.end_switch()

    async def _open_start_session(self) -> Literal["startup", "resume"]:
        """Begin as the command line asked: the latest session, one by id prefix, or a new one. Returns the source
        for the SessionStart hooks: `resume` when a saved session was opened, else `startup`."""
        store, kind = self.store, self.start.kind
        if store is None or kind == "new":
            return "startup"
        # `on_mount` claimed the switch; `_start` releases it
        if kind == "pick":
            return "resume" if await self._pick_session() else "startup"
        transcript = self.query_one(Transcript)
        info: SessionInfo | None = None
        try:
            if kind == "continue":
                info = await asyncio.to_thread(store.latest)
                if info is None:
                    await transcript.add_notice("info", "No previous session for this folder")
            else:
                info = await asyncio.to_thread(store.find, self.start.session_id or "")
        except SessionError as exc:
            await transcript.add_notice("error", str(exc))
        shown = False
        if info is not None:
            shown = await self._show_session(info)  # redraws the transcript, so the warning comes after it
        await self._warn_skipped(store)
        return "resume" if shown else "startup"

    async def _warn_skipped(self, store: SessionStore) -> None:
        if store.skipped:
            await self.query_one(Transcript).add_notice("warn", f"Skipped {len(store.skipped)} unreadable session file(s)")

    def _cancel_diff(self) -> None:
        """A turn, an undo or a switch is starting: a diff still being built would describe the turn before it."""
        self.workers.cancel_group(self, "diff")

    def _begin_switch(self) -> bool:
        """Claim the right to switch sessions: False while a turn runs or another switch is under way."""
        if not self.port.begin_switch():  # no message is accepted until the switch ends
            return False
        self._cancel_diff()
        return True

    def _busy_text(self, command: str) -> str:
        return self.port.busy_text(command)

    async def _refuse_switch(self) -> None:
        await self.query_one(Transcript).add_notice("warn", self._busy_text("/sessions"))

    async def _pick_session(self) -> bool:
        """List this folder's sessions in a picker (a worker: it waits for the screen), then switch to the choice.
        True when a session was switched to.

        The caller has claimed the switch (`_begin_switch`, or `on_mount` for the start) and releases it.
        """
        store, transcript = self.store, self.query_one(Transcript)
        if store is None and not self.shared:
            return False
        try:
            infos = await self.port.list_sessions()
        except (DaemonError, DaemonUnavailable) as exc:  # only the daemon's port raises
            await transcript.add_notice("warn", f"could not list the sessions: {escape(str(exc))}")
            return False
        if store is not None:
            await self._warn_skipped(store)
        if not infos:
            await transcript.add_notice("info", "No saved sessions for this folder")
            return False
        chosen = await self.push_screen_wait(SessionPicker(infos))
        if chosen is None:
            return False
        return await self._show_session(next(info for info in infos if info.id == chosen))

    async def _mcp_account(self, words: Sequence[str]) -> None:
        """`/mcp login <name>` and `/mcp logout <name>`: the app only (the daemon never opens a browser)."""
        transcript = self.query_one(Transcript)
        action = words[0]
        if self.shared:
            await transcript.add_notice("warn", f"/mcp {action} is {NOT_SHARED}")
            return
        if len(words) != 2:
            await transcript.add_notice("warn", MCP_USAGE)
            return
        name = words[1]
        if self.mcp is None or not any(s.config.name == name for s in self.mcp.states()):
            await transcript.add_notice("warn", f"no MCP server named {escape(name)}")
            return
        self.run_worker(self._mcp_login(name) if action == "login" else self._mcp_logout(name), group="mcp-login", exit_on_error=False)

    async def _mcp_login(self, name: str) -> None:
        transcript = self.query_one(Transcript)
        assert self.mcp is not None
        await transcript.add_notice("info", f"mcp {escape(name)}: opening the browser to log in (Esc cancels)")
        try:
            outcome = await self.mcp.login(name, lambda url: open_browser(url))
        except asyncio.CancelledError:
            await transcript.add_notice("warn", f"mcp {escape(name)}: login cancelled; nothing was stored")
            raise
        if outcome == "ok":
            await transcript.add_notice("info", f"mcp {escape(name)}: logged in")
        else:
            await transcript.add_notice("warn", f"mcp {escape(name)}: login failed: {escape(outcome)}")

    async def _mcp_logout(self, name: str) -> None:
        assert self.mcp is not None
        problem = await self.mcp.logout(name)
        transcript = self.query_one(Transcript)
        if problem is not None:
            await transcript.add_notice("warn", f"mcp {escape(name)}: {problem}")
        await transcript.add_notice("info", f"mcp {escape(name)}: logged out (the server needs a login again)")

    async def _model_command(self, name: str) -> None:
        """The `/model <name>` worker: switch, then release the claim `_begin_switch` took."""
        try:
            await self._switch_model(name)
        except Exception as error:  # a bug must not leave the app claimed or kill it
            await self.query_one(Transcript).add_notice("error", f"Model switch failed: {escape(str(error))}")
        finally:
            self.port.end_switch()

    def _picking(self) -> bool:
        """A bare `/model` is loading or its picker is open."""
        return any(w.group == "model-pick" and not w.is_finished for w in self.workers) or any(
            isinstance(screen, ModelPicker) for screen in self.screen_stack
        )

    def _theme_names(self) -> list[str]:
        """Every available theme: Textual's own in its order, then the others."""
        available = self.available_themes
        return [*(n for n in BUILTIN_THEMES if n in available), *(n for n in available if n not in BUILTIN_THEMES)]

    def _set_theme(self, name: str) -> None:
        self.theme = name

    def _sync_palette(self) -> None:
        """ANSI colours until a theme was chosen (or is being previewed); then the theme's own."""
        if self._theme_chosen or self._theme_picking:
            set_palette(palette_of(self.current_theme))
        else:
            set_palette(ANSI)

    def _apply_launch_theme(self) -> None:
        """The theme the settings name (project, then global), before the first paint; with none, Textual's default
        stays. Warnings (a bad name, a bad `tui` key) join the launch warnings."""
        if self.prefs is None:
            return
        chosen, warnings = pick_theme(self.prefs, self._theme_names(), self.theme)
        self._permission_warnings = (*self._permission_warnings, *self.prefs.warnings, *warnings)
        if chosen is None:
            return
        self._theme_chosen = True
        try:
            self._set_theme(chosen)
            self._sync_palette()
        except Exception as error:
            self._permission_warnings = (*self._permission_warnings, f"theme '{escape_display(chosen[:64])}' not applied: {_reason(error)}")

    async def _theme_command(self, rest: str) -> None:
        transcript = self.query_one(Transcript)
        names = self._theme_names()
        if not rest:
            if self._theme_picking or self._picking() or len(self.screen_stack) > 1:
                await transcript.add_notice("warn", "Another dialog is open; run /theme again after closing it")
                return
            self._theme_picking = True
            self.run_worker(self._pick_theme(names), group="theme-pick", exit_on_error=False)
            return
        if rest not in names:
            listed = ", ".join(escape_display(n) for n in names)
            await transcript.add_notice("error", f"unknown theme '{escape_display(rest[:64])}'; available: {listed}")
            return
        await self._apply_theme(rest, self.theme)

    async def _pick_theme(self, names: list[str]) -> None:
        transcript = self.query_one(Transcript)
        previous = self.theme
        try:
            picker = ThemePicker(names, previous, {c.theme.name: c.source for c in self._custom_themes})
            chosen = await self.push_screen_wait(picker)
            if picker.failed is not None:
                await transcript.add_notice("warn", f"theme not applied: {_reason(picker.failed)}")
            if chosen is None:
                with contextlib.suppress(Exception):
                    self._set_theme(previous)
                return
            await self._apply_theme(chosen, previous)
        except Exception as error:  # a bug must not kill the app
            await transcript.add_notice("error", f"Theme switch failed: {_reason(error)}")
        finally:
            self._theme_picking = False
            self._sync_palette()

    async def _apply_theme(self, name: str, previous: str) -> None:
        """Switch to `name` and save it as the user's theme. A theme that cannot be applied is undone with one
        warning; a save that fails is a warning and the theme holds for this run."""
        transcript = self.query_one(Transcript)
        try:
            self._set_theme(name)
            self._theme_chosen = True
            self._sync_palette()
        except Exception as error:
            with contextlib.suppress(Exception):
                self._set_theme(previous)
            await transcript.add_notice("warn", f"theme not applied: {_reason(error)}")
            return
        if self._save_theme is None:
            await transcript.add_notice("warn", "theme not saved: no settings file in this mode; it holds for this run")
        else:
            try:
                await self._save_theme(name)
            except (OSError, ValueError) as error:
                await transcript.add_notice("warn", f"theme not saved: {_reason(error)}; it holds for this run")
        project = self.prefs.project_theme if self.prefs is not None else None
        if project is not None and project != name and project in self._theme_names():  # an unknown one never wins
            await transcript.add_notice("info", f"the project sets theme '{escape_display(project[:64])}'; it will win at the next launch")

    async def _pick_model(self) -> None:
        """The bare `/model` worker: list, read the lengths, pick, then switch. The input stays usable until the
        switch itself, which takes the claim."""
        transcript = self.query_one(Transcript)
        try:
            if not self.shared and self.catalog is None:
                await transcript.add_notice("error", "No model catalog is available")
                return
            try:
                infos, failures = await self.port.list_models_detailed()
            except CatalogError as error:
                hint = f" — {USE_CONNECT}" if self._can_connect() else ""
                await transcript.add_notice("error", f"Could not list the installed models: {error}{hint}")
                return
            for line in failures:  # a provider that did not answer: say so, the others are still listed
                await transcript.add_notice("warn", escape_display(line))
            if not infos:
                hint = f" Pull one with `ollama pull`, or {USE_CONNECT}" if self._can_connect() else ""
                await transcript.add_notice("info", f"No models installed.{hint}")
                return
            port = self.port

            async def look(info: ModelInfo) -> tuple[ModelInfo, tuple[int | None, str | None]]:
                if info.context_length is not None:  # the listing has it (a provider's `/models`): no second request
                    return info, (info.context_length, None)
                try:
                    # a little past the catalog's own limit, so its error (which names a provider) arrives first
                    async with asyncio.timeout(SHOW_TIMEOUT + LOOKUP_GRACE):
                        length = await port.model_length(info.name)
                    return replace(info, context_length=length), (length, None)
                except CatalogError as error:
                    return info, (None, str(error))
                except TimeoutError:
                    return info, (None, f"Ollama did not answer within {SHOW_TIMEOUT:g} s")

            looked = await asyncio.gather(*(look(info) for info in infos))
            known = {info.name: result for info, (_, result) in zip(infos, looked, strict=True)}
            if (reason := self.port.refusal("/model")) is not None:
                await transcript.add_notice("warn", reason)
                return
            if len(self.screen_stack) > 1 or self._theme_picking:  # another dialog came up while the list loaded
                await transcript.add_notice("warn", "Another dialog is open; run /model again after closing it")
                return
            current = self._current_of(infos)
            chosen = await self.push_screen_wait(ModelPicker([info for info, _ in looked], current))
            if chosen is None:
                return
            if not self._begin_switch():
                await transcript.add_notice("warn", self._busy_text("/model"))
                return
            try:
                await self._switch_model(chosen, known.get(chosen))
            finally:
                self.port.end_switch()
        except Exception as error:  # a bug must not kill the app
            await transcript.add_notice("error", f"Model switch failed: {escape(str(error))}")

    async def _switch_model(self, name: str, looked: tuple[int | None, str | None] | None = None) -> None:
        """Switch through the host (which remembers the model for the project), then show the new model."""
        await self._show_switch(await self.port.switch_model(name, looked))

    def _choosing_effort(self) -> bool:
        """An `/effort` is asking for the levels or its list is open."""
        return any(w.group == "effort" and not w.is_finished for w in self.workers)

    def _effort_refusal(self) -> str | None:
        """Why `/effort` can't go on now: asked before the levels load and again after."""
        if (reason := self.port.refusal("/effort")) is not None:
            return reason
        if len(self.screen_stack) > 1 or self._theme_picking:
            return "Another dialog is open; run /effort again after closing it"
        return None

    async def _effort_command(self, typed: str) -> None:
        """The `/effort [level]` worker: read the levels, pick one unless it was typed, then set it."""
        transcript = self.query_one(Transcript)
        try:
            menu = await self._local().effort_menu()
            if (reason := self._effort_refusal()) is not None:
                await transcript.add_notice("warn", reason)
                return
            if isinstance(menu, str):
                await transcript.add_notice("warn", menu)
                return
            level = typed or await self.push_screen_wait(EffortPicker(menu))
            if level is None:
                return
            await transcript.add_notice(*self._local().set_effort(menu, None if level == DEFAULT_EFFORT else level))
        except Exception as error:  # a bug must not kill the app
            await transcript.add_notice("error", f"/effort failed: {_reason(error)}")

    async def _show_switch(self, result: ModelSwitch) -> None:
        transcript, status = self.query_one(Transcript), self.query_one(StatusBar)
        if result.model is not None and result.window is not None:
            status.model = escape_display(result.model)
            status.window = result.window
        for level, text in result.notices:
            await transcript.add_notice(level, text)

    # connecting a provider

    def _uses_ollama(self) -> bool:
        """The model in use is an Ollama one (a local session's; a client doesn't know the daemon's providers), also one
        named like a provider's that was connected since."""
        model = self.port.model
        return route(model, [spec.name for spec in self.providers.specs]).backend == OLLAMA or not self.host.serves(model)

    def _current_of(self, infos: Sequence[ModelInfo]) -> str | None:
        """The listed model in use, which a picker marks."""
        current = installed_name(self.port.model, [info.name for info in infos])
        return current if current is None or self.shared or self.host.serves(current) else None

    def _can_connect(self) -> bool:
        return self.connections is not None and self._uses_ollama()

    async def _hint_hosted(self, port: RemotePort) -> None:
        """`--shared`, after "Ollama isn't ready": name `/model` when the daemon lists a hosted model. Asked apart, since
        the daemon may wait for Ollama to answer."""
        with contextlib.suppress(CatalogError, NoMatches):
            infos, _ = await port.list_models_detailed()
            # Ollama says how large each of its models is; a provider never does, and its models have a prefix
            hosted = {info.name for info in infos if info.size is None and unknown_prefix(info.name, ()) is not None}
            in_use = port.model in hosted
            if port.model not in {info.name for info in infos}:  # not pulled, or one its provider doesn't list
                in_use = unknown_prefix(port.model, ()) in {unknown_prefix(name, ()) for name in hosted}
            if hosted and not in_use:
                await self.query_one(Transcript).add_notice("info", f"or {USE_MODEL}")

    async def _begin_connect(self, command: str) -> Connections | None:
        """Claim the switch for `/connect` or `/disconnect`, or say why it can't run now."""
        transcript = self.query_one(Transcript)
        if self.shared:
            await transcript.add_notice("warn", f"{command} is {NOT_SHARED}")
        elif self.connections is None:
            await transcript.add_notice("warn", f"{command} is not available in this run")
        elif self._picking() or self._theme_picking or len(self.screen_stack) > 1:
            await transcript.add_notice("warn", f"Another dialog is open; run {command} again after closing it")
        elif not self._begin_switch():
            await transcript.add_notice("warn", self._busy_text(command))
        else:
            return self.connections
        return None

    async def _connecting(self, command: str, work: Callable[[], Awaitable[None]]) -> None:
        """The worker of `/connect` and `/disconnect`: `work`, then release the claim `_begin_connect` took."""
        assert self.connections is not None
        transcript = self.query_one(Transcript)
        try:
            if (reason := await asyncio.to_thread(self.connections.refusal)) is not None:
                await transcript.add_notice("error", f"{command}: {reason}")
                return
            await work()
        except Exception as error:  # a bug must not leave the app claimed or kill it: the crash screen prints variables
            await transcript.add_notice("error", f"{command} failed ({type(error).__name__})")
        finally:
            self.port.end_switch()

    async def _connect(self, connections: Connections, choice: str) -> None:
        """Choose, enter the key, have it checked, save, pick a model. Nothing here asks Ollama."""
        transcript = self.query_one(Transcript)
        if not choice:
            picked = await self.push_screen_wait(ConnectPicker([spec.name for spec in connections.connected()]))
            if picked is None:
                return
            choice = picked
        preset = PRESETS.get(choice)
        if preset is None:
            target = await self.push_screen_wait(CustomScreen(functools.partial(connections.name_problem, custom=True)))
            if target is None:
                return
        else:
            if (problem := connections.name_problem(choice)) is not None:
                await transcript.add_notice("error", f"/connect: {problem}")
                return
            target = Draft(preset.name, preset.base_url)
        variable = preset.env if preset is not None and preset.env is not None and os.environ.get(preset.env) else None
        draft = await self.push_screen_wait(KeyScreen(target, preset, connections.check, variable))
        if draft is None:
            return
        try:
            await connections.save(draft)
        except StoreRefused as refused:
            await transcript.add_notice("error", f"{draft.name} is not connected: {refused}")
            return
        await transcript.add_notice("info", f"Connected {draft.name}.")
        if (reason := await asyncio.to_thread(connections.refusal)) is not None:  # changed by others right after
            await transcript.add_notice("warn", reason)
        await self._pick_connected(connections, draft.name)

    async def _pick_connected(self, connections: Connections, name: str) -> None:
        """The model list of the provider just connected. Whatever happens here, it stays connected."""
        transcript = self.query_one(Transcript)
        infos: list[ModelInfo] = []

        async def ask() -> str:
            try:
                infos.extend(await connections.models(name))
            except CatalogError as error:
                return str(error)
            return "" if infos else "it lists no models"

        waiting = f"the model list of {name} is loading; Esc stops it"
        self.host.switch_reason = waiting
        try:  # a worker of its own: Esc stops only this wait
            with self.query_one(KeyHints).waiting(waiting):
                problem = await self.run_worker(ask(), group="connect-models", exit_on_error=False).wait()
        except WorkerCancelled:
            problem = "its model list was not read"
        finally:
            self.host.switch_reason = SESSION_LOADING
        if problem:
            await transcript.add_notice("warn", f"{name} stays connected, but {problem}; pick a model with /model later")
            return
        if len(self.screen_stack) > 1 or self._theme_picking:  # another dialog came up while the list loaded
            await transcript.add_notice("info", f"{name} stays connected; pick a model with /model after closing the open dialog")
            return
        current = self._current_of(infos)
        chosen = await self.push_screen_wait(ModelPicker(infos, current, f"Pick a model of {name}"))
        if chosen is None:
            using = escape_display(self.port.model)
            await transcript.add_notice("info", f"{name} stays connected; still using {using}. Pick one of its models with /model")
            return
        length = next(info.context_length for info in infos if info.name == chosen)
        await self._switch_model(chosen, (length, None))
        self._check_again()

    def _check_again(self) -> None:
        """Is the model just switched to ready? An answer still awaited is about the old one: a slow Ollama must not
        mark a hosted model as not ready."""
        self.workers.cancel_group(self, "check")
        self.run_worker(self._run_check(), group="check")

    async def _disconnect(self, connections: Connections, name: str) -> None:
        transcript = self.query_one(Transcript)
        used = {spec.name: spec for spec in connections.connected()}
        hidden = connections.hidden()
        if not name:
            rows = {n: f"{n}  {spec.shown_url()}" for n, spec in used.items()}
            rows |= {n: f"{n} (saved, not used: settings.json defines it)" for n in hidden}
            if not rows:
                await transcript.add_notice("info", "Nothing is connected; /connect sets up a provider")
                return
            picked = await self.push_screen_wait(DisconnectPicker(sorted(rows.items())))
            if picked is None:
                return
            name = picked
        if name not in used and name not in hidden:
            own = name in {spec.name for spec in connections.setup.specs}
            # not what was typed: it may be a key
            problem = connections.name_problem(name) if own else NOT_CONNECTED
            await transcript.add_notice("error", f"/disconnect: {problem}")
            return
        question = (
            f"Remove what /connect saved for {name}, with its key? The provider of that name in settings.json stays as it is."
            if name in hidden
            else f"Disconnect {name}?{' Its key is removed from this computer.' if used[name].saved_key else ''}"
        )
        if not await self.push_screen_wait(DisconnectScreen(question)):
            return
        try:
            await connections.forget(name)
        except StoreRefused as refused:
            await transcript.add_notice("error", f"{name} is still connected: {refused}")
            return
        if name in hidden:
            await transcript.add_notice("info", f"Removed what /connect saved for {name}; {name} in settings.json stays as it is")
            return
        await transcript.add_notice("info", f"Disconnected {name}{'; its key was removed' if used[name].saved_key else ''}.")
        if route(self.port.model, [name]).backend == name:
            target = connections.local_model()  # Ollama isn't asked: it may be down
            result = await self.host.use_model(target, self.host.windows.resolve(target, None))
            await self._show_switch(result)
            if result.model is None:
                await transcript.add_notice("error", f"the model in use is still {name}'s, which no longer answers; pick another with /model")
                return
            self._check_again()
        await connections.drop(name)

    async def _sessions_command(self) -> None:
        """The `/sessions` worker: pick and switch, then release the claim `_begin_switch` took."""
        try:
            if await self._pick_session():
                await self._session_started("switch")
        finally:
            self.port.end_switch()

    async def _rename_command(self, rest: str) -> None:
        """`/rename <title>`: name this session (or, with no title, show its current one). Refused while busy."""
        transcript = self.query_one(Transcript)
        if (reason := self.port.refusal("/rename")) is not None:
            await transcript.add_notice("warn", reason)
            return
        for level, text in self._local().rename(rest):
            await transcript.add_notice(level, text)

    async def _export_command(self, rest: str) -> None:
        """`/export [md|json] [path]`: write the saved session as redacted Markdown or JSON into the workspace. Allowed
        while busy (it only reads the session file); it touches no history, undo log or recorder."""
        transcript = self.query_one(Transcript)
        usage = "usage: /export [md|json] [path]"
        try:
            tokens = shlex.split(rest)
        except ValueError:
            await transcript.add_notice("warn", usage)
            return
        explicit: str | None = None
        if tokens and tokens[0].lower() in ("md", "json"):
            explicit = tokens.pop(0).lower()
        if len(tokens) > 1:
            await transcript.add_notice("warn", usage)
            return
        suffix = Path(tokens[0]).suffix.lower() if tokens else ""
        by_extension = {".md": "md", ".json": "json"}.get(suffix)
        if explicit is not None and by_extension not in (None, explicit):
            shown = escape_display(tokens[0][:100])
            await transcript.add_notice("warn", f"/export: {shown} does not match the format {explicit}")
            return
        fmt = explicit or by_extension or "md"
        host = self.host
        session_id = host.session_id
        if not session_id or host.store is None:
            await transcript.add_notice("warn", "/export: nothing to export yet")
            return
        root = host.workspace.resolve()
        guard = host.guard
        store = host.store
        try:
            text, count = await asyncio.to_thread(self._export_session, store, session_id, root, guard, fmt, tokens)
        except Exception as error:
            if not isinstance(error, ExportFailure):
                logging.getLogger(__name__).exception("unexpected error while exporting")
            # An ExportFailure text is already escaped by the engine (its paths); anything else is escaped here.
            shown = _cut_escaped(str(error), 300) if isinstance(error, ExportFailure) else escape(str(error)[:200])
            await transcript.add_notice("warn", f"/export: {shown}")
            return
        await transcript.add_notice(
            "info", f"exported session {session_id[:8]} to {escape_display(text)} ({'JSON' if fmt == 'json' else 'Markdown'}, {count} messages)"
        )

    @staticmethod
    def _export_session(
        store: SessionStore, session_id: str, root: Path, guard: Guardrails, fmt: str, tokens: list[str]
    ) -> tuple[str, int]:
        """The `/export` worker: build, render and write; returns (path shown, message count). Raises on any refusal."""
        from engine.export.document import RedactionFailed, build_document, guard_redact
        from engine.export.jsonfmt import render_json
        from engine.export.markdown import render_markdown
        from engine.export.write import ExportWriteError, write_export
        from engine.session import SessionError
        from engine.session.timeline import MessageEntry

        raw = Path(tokens[0]).expanduser() if tokens else Path(f"session-{session_id[:8]}.{fmt}")
        candidate = raw if raw.is_absolute() else root / raw
        parent = candidate.parent.resolve(strict=False)
        inside = _export_inside(parent, root)
        if inside is None:
            raise ExportFailure(f"{escape_display(str(raw)[:60])} is outside the workspace")
        target = parent / candidate.name
        try:
            info, timeline, unrecorded = store.timeline(session_id)
            count = sum(isinstance(entry, MessageEntry) for entry in timeline.entries)
            doc = build_document(info, timeline, unrecorded, guard_redact(guard), str(root))
            rendered = render_json(doc) if fmt == "json" else render_markdown(doc)
            write_export(target, rendered, force=None, is_protected=guard.paths.is_protected)
        except (SessionError, RedactionFailed, ExportWriteError) as error:
            raise ExportFailure(str(error)) from None
        return str(inside / candidate.name), count

    async def _fork_command(self, rest: str) -> None:
        """`/fork`: take the switch claim and fork in a worker (which releases the claim)."""
        transcript = self.query_one(Transcript)
        if rest.strip():
            await transcript.add_notice("warn", "/fork takes no arguments")
            return
        if not self._begin_switch():
            await transcript.add_notice("warn", self._busy_text("/fork"))
            return
        self.run_worker(self._fork_switch(), group="fork", exit_on_error=False)

    async def _fork_switch(self) -> None:
        """The `/fork` worker: copy the session, redraw from the copy, announce it, run the SessionStart hooks as a
        switch, and release the claim `_begin_switch` took. Nothing changes when the copy cannot be made. Only the
        host's fork is caught here (an unexpected error there is one notice and a logged traceback); a failure while
        redrawing or announcing goes to the worker, as it does for a session switch."""
        transcript: Transcript | None = None
        try:
            try:
                transcript = self.query_one(Transcript)
                result = await self._local().fork()
            except Exception as error:
                logging.getLogger(__name__).exception("unexpected error while forking")
                if transcript is not None:
                    await transcript.add_notice("error", f"Could not fork the session: {escape(str(error))}")
                return
            if result.loaded is None:
                for level, text in result.notices:
                    await transcript.add_notice(level, text)
                return
            await self._draw_opened(result.loaded)
            for level, text in result.notices:
                await transcript.add_notice(level, text)
            self.port.forget_instructions_notice()  # the transcript was redrawn: show the notice in it
            await self._announce_instructions()
            await self._session_started("switch")
        finally:
            self.port.end_switch()

    async def _show_session(self, info: SessionInfo) -> bool:
        """Load `info`, make it the live session and redraw its transcript. The switching flag is held by the caller.
        False when the session could not be opened (the current one stays)."""
        transcript = self.query_one(Transcript)
        if isinstance(self.port, RemotePort):  # the session as the daemon has it now: turn, queue and asks included
            try:
                snapshot = await self.port.switch_to(info.id)
            except (DaemonError, DaemonUnavailable) as exc:
                await transcript.add_notice("error", escape(exc.text if isinstance(exc, DaemonError) else str(exc)))
                return False
            self._pending.clear()
            self._show_pending()
            self._give_back_later()
            await self._close_stale_dialogs()
            await self._show_snapshot(snapshot)
            await transcript.add_notice("info", f'Resumed "{info.title}" ({info.message_count} messages)')
            for ask in self.port.pending_asks():
                self._on_ask(ask)
            return True
        opened = await self.port.open_session(info)
        for level, text in opened.notices:
            await transcript.add_notice(level, text)
        loaded = opened.loaded
        if loaded is None:
            return False
        await self._draw_opened(loaded)
        await transcript.add_notice("info", f'Resumed "{info.title}" ({info.message_count} messages)')
        self.port.forget_instructions_notice()  # the transcript was redrawn: show the notice in it
        await self._announce_instructions()
        return True

    async def _draw_opened(self, loaded: LoadedSession) -> None:
        """Redraw the transcript, panels and status bar for the session that is now live. The caller adds its own
        notice (and the instructions announcement) after, in that order."""
        transcript = self.query_one(Transcript)
        self.query_one(TodoPanel).show(self.port.todos)
        self._pending.clear()  # pasted images belong to the old session
        self._show_pending()
        self._give_back_later()  # and so do the held messages
        status = self.query_one(StatusBar)
        status.mode = self.port.mode
        status.pending_mode = False
        status.used = self.port.estimate()
        status.estimated = True
        self._show_cost()
        self._close_find()
        await transcript.clear_all()
        await transcript.replay(loaded.items)

    def guard_keys(self) -> None:
        """Called as an approval dialog opens: keys the user is typing into a terminal must not answer it.

        With a terminal focused, an Up and an Enter typed for the shell would otherwise pick "Allow once".
        """
        if isinstance(self.focused, TerminalView):
            self._keys_ignored_until = time.monotonic() + KEY_GUARD

    async def on_event(self, event: events.Event) -> None:
        if isinstance(event, events.Key | events.Paste) and not event.is_forwarded and time.monotonic() < self._keys_ignored_until:
            top = next(iter(reversed(self.screen_stack)), None)  # None: empty on shutdown
            if isinstance(event, events.Key):
                guarded = event.key not in self.keymap.keys_for("app.quit") and isinstance(  # it interrupts: it never approves
                    top, ApprovalScreen | ApplyTasksScreen | DiscardTasksScreen | McpTrustScreen | PermissionTrustScreen | GlobalTrustScreen | QuestionScreen
                )
            else:  # only the question dialog has a box a paste could fill
                guarded = isinstance(top, QuestionScreen)
            if guarded:
                if isinstance(top, QuestionScreen):  # someone is still typing for the chat: wait for a pause
                    self._keys_ignored_until = time.monotonic() + KEY_GUARD
                event.stop()
                return
        await super().on_event(event)

    def exit(self, *args: Any, **kwargs: Any) -> None:
        self._shutting_down = True  # from here on the widgets are going away: stop applying agent events
        self.port.begin_close()  # and the host sends no queued message
        super().exit(*args, **kwargs)

    def _stop_on_signals(self) -> None:
        """Quit properly on SIGTERM and SIGHUP (closing the window), which stops the terminals' processes too.

        Without a handler the process would die at once and leave processes that ignore SIGHUP behind, or the
        editor's temporary file (`--shared` too; quitting never stops the daemon's session). A signal that comes
        while the editor runs is handled once it returns. The exit code is 128 + the signal, as for a process the
        signal kills.
        """
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):  # not the main thread, or no signals
                previous = signal.getsignal(sig)
                loop.add_signal_handler(sig, functools.partial(self.exit, return_code=128 + sig))
                self._signals_before[sig] = previous

    def _restore_signals(self) -> None:
        """Put back what the signals did before the app (`nohup agent` ignores SIGHUP; the default would kill it)."""
        loop = asyncio.get_running_loop()
        for sig, previous in self._signals_before.items():
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)  # leaves the default action behind
                if previous is not None:  # None: it was not installed from Python; the default stays
                    signal.signal(sig, previous)
        self._signals_before.clear()

    async def on_unmount(self) -> None:
        self._shutting_down = True
        self.port.begin_close()
        if self.config_guard is not None:  # the transcript is going away: what is said now is printed after the app
            self.config_guard.unlisten(self._config_changed)
        if isinstance(self.port, RemotePort):  # the session goes on in the daemon: only this client's stream ends
            with contextlib.suppress(Exception):
                await self.port.close()
        else:
            with contextlib.suppress(Exception):  # a failing check must not keep the cleanup below from running
                self.agent.watch.check(Cause.background())  # first: the shell tab and background processes still run
            self.file_index.cancel()  # the build thread stops at its next check instead of walking on
            with contextlib.suppress(Exception):  # the host's job and asks go with the app, as its workers do
                await self.port.close()
                self.host.close()
            self.agent.close()
        with contextlib.suppress(Exception):  # the queued prompts are written before the slow cleanup below
            await asyncio.to_thread(self.prompts.close)
        if self.questions is not None:  # only now: with no handler a question counts as skipped
            self.questions.handler = None
        self.paste.remove()
        try:
            if self.mcp is not None:
                await self.mcp.close_all()  # no server process outlives the app, whatever ended it
        finally:
            try:
                if self.terminals is not None:
                    await self.terminals.close_all()  # nor any terminal process
            finally:
                try:
                    if self._on_close is not None:
                        await self._on_close()
                finally:
                    self._restore_signals()  # until here a second signal is absorbed too

    # keys

    async def on_terminal_pane_started_hidden(self, message: TerminalPane.StartedHidden) -> None:
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            await self.query_one(Transcript).add_notice("info", f"terminal {message.name} started" + (f" · {keys[0]} to show" if (keys := self.keymap.keys_for("app.terminal")) else ""))

    def action_toggle_mode(self) -> None:
        self.port.set_mode(self.port.mode.next())
        status = self.query_one(StatusBar)
        status.mode = self.port.mode
        if self.port.turn_active and not self.port.undoing:  # a step already running keeps the mode it started with
            self._finished_since_toggle = False
            status.pending_mode = True
        else:
            status.pending_mode = False

    def action_interrupt_turn(self) -> None:
        if self._find_bar.display and not isinstance(self.focused, FindInput):  # focus went to the conversation: Esc still only closes the bar
            self.on_find_input_cancelled(FindInput.Cancelled())
            return
        self.interrupt_turn()

    async def action_toggle_terminal(self) -> None:
        """Show the pane (starting a shell if it is empty) and focus it; from a terminal go back to the input,
        and from the input hide the pane. Hidden terminals keep running."""
        if self.shared:
            await self._refuse_shared()
            return
        if self.terminals is None:
            return
        pane = self.query_one(TerminalPane)
        focused = self.focused
        if not pane.display:
            if not self.terminals.names():
                try:
                    self.terminals.start("shell", None)
                except TerminalError as exc:
                    await self.query_one(Transcript).add_notice("error", f"Could not start a shell: {exc}")
                    return
            pane.display = True
            await pane.focus_active()
        elif isinstance(focused, TerminalView):
            self.query_one(ChatInput).focus()
        elif isinstance(focused, ChatInput):
            pane.display = False
        else:
            await pane.focus_active()

    def action_chat_page(self, direction: int) -> None:
        transcript = self.query_one(Transcript)
        if transcript.max_scroll_y <= 0:  # it all fits: a page key has nowhere to go
            return
        if direction < 0:
            transcript.scroll_page_up(animate=False)
        else:
            transcript.scroll_page_down(animate=False)

    def action_chat_bottom(self) -> None:
        self.query_one(Transcript).to_bottom()
        self._refresh_hints()

    def on_transcript_below_changed(self, event: Transcript.BelowChanged) -> None:
        self._refresh_hints()

    # copy

    def _copy(self, text: str) -> None:
        """Put `text` on the clipboard. Only a user's key or command may get here."""
        self.run_worker(self._copy_job(text), group="copy", exit_on_error=False)

    async def _copy_job(self, text: str) -> None:
        problem = None
        if len(text.encode("utf-8", "replace")) > copy.MAX_BYTES:
            problem = "not copied: the text is over 1 MB"
        else:
            try:
                if copy.uses_pbcopy(os.environ, self._platform):
                    await copy.pbcopy(text)
                    done = f"copied {len(text):,} characters"
                else:
                    self._terminal_write(copy.osc52(text))
                    done = f"sent {len(text):,} characters to the terminal's clipboard"  # success cannot be known
            except copy.CopyError as error:
                problem = f"could not copy: {error}"
            except Exception:  # a fixed reason: never the text
                problem = "could not copy: the clipboard could not be reached"
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            if problem is not None:
                await self.query_one(Transcript).add_notice("warn", problem)
                return
            hints = self.query_one(KeyHints)
            hints.flash(done, lambda: self._apply_height(self.size.height))
            self._apply_height(self.size.height)

    async def _copy_command(self, rest: str) -> None:
        transcript = self.query_one(Transcript)
        if rest.strip():
            await transcript.add_notice("warn", "usage: /copy (it takes no arguments)")
        elif (reply := transcript.last_reply()) is None:
            await transcript.add_notice("warn", "nothing to copy: there is no finished reply yet")
        else:
            self._copy(reply)

    def action_copy_found(self) -> None:
        if (entry := self._find_cursor.current) is not None:
            self._copy(entry.copy_text())

    # find

    def action_chat_find(self) -> None:
        bar = self._find_bar
        if not bar.display:
            transcript, chat = self.query_one(Transcript), self.query_one(ChatInput)
            self._find_view = transcript.view()
            transcript.set_finding(True)
            transcript.hold()  # new entries do not move the view while the bar is open
            for popup in (chat.suggestions, chat.paths):
                if popup is not None:
                    popup.hide()
            bar.display = True
            bar.input.value = ""
            self._find_typed("")
            self._find_timer.resume()
        bar.input.focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if isinstance(event.input, FindInput) and self._find_bar.display:
            self._find_typed(event.value)

    def _find_items(self, needle: str) -> tuple[list[Entry], list[Entry]]:
        """(what the bar steps through, all entries): the matches, or with nothing typed the user's messages."""
        entries = self.query_one(Transcript).entries()
        if needle:
            return [entries[i] for i in matches([e.folded() for e in entries], needle)], entries
        return [e for e in entries if isinstance(e, UserMessage)], entries

    def _find_typed(self, needle: str) -> None:
        self._find_cursor.reset(self._find_items(needle)[0])
        if not needle:
            self._find_cursor.unset()
        self._find_show(needle)

    def _find_again(self) -> None:
        if not self._find_bar.display:
            return
        needle = self._find_bar.input.value
        current = self._find_cursor.current
        self._find_cursor.update(*self._find_items(needle))
        if self._find_cursor.current is current:
            self._find_count(needle)
        else:  # it was removed, or it is the first match: that one is marked, and the view stays
            self._find_show(needle, reveal=current is not None)

    def _find_count(self, needle: str) -> None:
        index, total = self._find_cursor.position
        if needle:
            self._find_bar.show_count(f"{index}/{total}" if total else "no matches")
        else:
            self._find_bar.show_count(f"{index}/{total}" if index else "")

    def _find_show(self, needle: str, reveal: bool = True) -> None:
        """Mark the current entry and (`reveal`) bring it into view; what find opened before folds again."""
        current = self._find_cursor.current
        if self._find_marked is not None:
            self._find_marked.remove_class("found")
        self._find_marked = current
        if self._find_opened is not None and self._find_opened is not current:
            self._find_opened.collapsed = True
            self._find_opened = None
        if current is not None:
            current.add_class("found")
            if reveal and self.query_one(Transcript).reveal(current, needle):
                self._find_opened = cast("ToolEntry", current)
        self._find_count(needle)

    def on_find_input_step(self, event: FindInput.Step) -> None:
        needle = self._find_bar.input.value
        item = self._find_cursor.older() if event.by < 0 else self._find_cursor.newer()
        if item is not None:
            self._find_show(needle)
        elif event.by > 0 and not needle:  # past the newest message: the bottom
            self._find_cursor.unset()
            self._find_show(needle)
            self.query_one(Transcript).to_bottom()
        elif self._find_cursor.current is not None:  # at an end: show it again
            self._find_show(needle)

    def on_find_input_accepted(self, event: FindInput.Accepted) -> None:
        self._close_find()
        self.query_one(ChatInput).focus()

    def on_find_input_cancelled(self, event: FindInput.Cancelled) -> None:
        self._close_find(back=True)
        self.query_one(ChatInput).focus()

    def _close_find(self, back: bool = False) -> None:
        """Close the bar: `back` to the view from before it, else stay here."""
        if not self._find_bar.display:
            return
        transcript = self.query_one(Transcript)
        self._find_timer.pause()
        self._find_bar.display = False
        if self._find_marked is not None:
            self._find_marked.remove_class("found")
        if back and self._find_opened is not None:
            self._find_opened.collapsed = True
        self._find_marked = self._find_opened = None
        self._find_cursor.reset([])
        if back:
            transcript.restore_view(self._find_view)
        transcript.set_finding(False)  # after the restore: a view at the end follows again

    def action_focus_input(self) -> None:
        self.query_one(ChatInput).focus()

    async def action_terminal_tab(self, step: int) -> None:
        await self.query_one(TerminalPane).switch(step)

    def action_close_terminal_tab(self) -> None:
        """Stop the active terminal if it runs, close its tab, and go on in the pane (the input if it was the last).

        A worker: stopping a process that ignores SIGTERM takes the grace period, and the app must stay responsive.
        """
        name = self.query_one(TerminalPane).active_name
        if self.terminals is None or name is None or self._closing_tabs:
            return  # one close at a time: while it runs, the focus (and so what ctrl+w may close) is not settled
        self._closing_tabs.add(name)
        self.run_worker(self._close_terminal_tab(name), group="terminal-close")

    async def _close_terminal_tab(self, name: str) -> None:
        pane = self.query_one(TerminalPane)
        try:
            if self.terminals is not None:
                await self.terminals.close(name)
            await pane.settled()
            focused = self.focused
            if pane.tab_count:
                # Focus goes on in the pane only if the user is still there (or nowhere): a slow close must not
                # pull them back from the chat input they moved to meanwhile.
                if focused is None or pane in focused.ancestors_with_self:
                    await pane.focus_active()
            else:  # nothing left to show: back to the chat (Ctrl+T starts a fresh shell)
                pane.display = False
                self.query_one(ChatInput).focus()
        finally:
            self._closing_tabs.discard(name)  # only now: until the focus has settled, no other tab may be closed

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        stack = self.screen_stack  # empty while shutting down; `self.screen` would raise then
        if action in ("chat_page", "chat_bottom"):
            return not any(isinstance(s, DIALOGS) for s in stack) and not isinstance(stack[-1].focused if stack else None, TerminalView)
        if action == "chat_find":  # from the box or the conversation only: never over a dialog or into a terminal
            focused = stack[-1].focused if stack else None
            return not any(isinstance(s, DIALOGS) for s in stack) and (
                focused is None
                or isinstance(focused, ChatInput | FindInput)
                or any(isinstance(node, Transcript) for node in focused.ancestors_with_self)
            )
        if action in ("toggle_mode", "interrupt_turn") and stack and isinstance(stack[-1].focused, FindInput):
            return False  # Esc and Tab are the find bar's
        if action == "copy_found":  # the input's own ctrl+y (redo) everywhere else
            return bool(stack) and isinstance(stack[-1].focused, FindInput)
        if action == "quit":  # Textual's own ctrl+q: it yields once the keymap uses that key for an action
            return not any(TEXTUAL_QUIT in self.keymap.keys_for(a.id) for a in ACTIONS)
        if action == "toggle_terminal" and self.shared:  # said, not silently ignored
            return not any(isinstance(s, DIALOGS) for s in stack)
        if action in ("toggle_terminal", "focus_input"):
            return self.terminals is not None and not any(isinstance(s, DIALOGS) for s in stack)
        if action in ("terminal_tab", "close_terminal_tab"):
            return self._tab_key_applies(action, stack)
        if action in self.TERMINAL_KEYS and stack and isinstance(stack[-1].focused, TerminalView):
            return False  # the key goes on to the terminal
        if action in ("toggle_mode", "interrupt_turn") and stack:
            focused = stack[-1].focused
            if isinstance(focused, ChatInput) and focused.popup_open:
                return False  # Tab and Esc belong to the open suggestions: the input handles them
        if action == "interrupt_turn":  # with a dialog open Escape belongs to it (the approval denies, then interrupts)
            return not (stack and isinstance(stack[-1], DIALOGS))
        if action == "toggle_mode":  # the mode is not changed under a dialog, nor Tab taken from it
            return not any(isinstance(screen, DIALOGS) for screen in stack)
        return True

    def _tab_key_applies(self, action: str, stack: list[Any]) -> bool:
        """Ctrl+PageUp/PageDown and Ctrl+W work while the pane is shown. Ctrl+W is also readline's and the
        input's "delete word", so it closes only a tab nobody types into: that of an exited terminal that has
        focus, or any tab while the tab bar has it (not the input, the transcript, a running terminal or nothing)."""
        if self.terminals is None or not stack or any(isinstance(s, DIALOGS) for s in stack):
            return False
        pane = self.query_one(TerminalPane)
        if not pane.display or not pane.tab_count:
            return False
        if action == "terminal_tab":
            return True
        focused = stack[-1].focused
        if isinstance(focused, TerminalView):
            return focused.terminal.status[0] == "exited"
        return isinstance(focused, Tabs)  # a running tab closes only from the tab bar, never from the input or transcript

    def _take_selection(self) -> bool:
        """Copy the selected text, of the box that has focus, of the screen (conversation or dialog) or, with no dialog
        open, of the input box, and clear that selection. False when nothing with text is selected."""
        if self._take_box_selection(self.focused):
            return True
        text = self.screen.get_selected_text()
        if text and text.strip():
            self._copy(text)
            self.screen.clear_selection()
            return True
        if any(isinstance(s, DIALOGS) for s in self.screen_stack):
            return False
        return self._take_box_selection(self.query_one(ChatInput))

    def _take_box_selection(self, box: object) -> bool:
        if not isinstance(box, TextArea | Input) or not box.selected_text.strip():
            return False
        self._copy(box.selected_text)
        if isinstance(box, TextArea):
            box.move_cursor(box.cursor_location)
        else:
            box.cursor_position = box.cursor_position
        return True

    def action_interrupt_or_quit(self) -> None:
        if self._take_selection():
            return
        if self.port.turn_active or self.port.session_starting or self._later_due:
            self.interrupt_turn()
        else:
            self.exit()

    def interrupt_turn(self) -> None:
        host = self.port
        if host.undoing:  # an undo is not a turn: there is nothing to cancel, and its guard must stay up
            return
        if host.queueing or host.workflow_active:
            self._later_stop = True  # also when the job is done and only its outcome is still on the way
        elif self._later_due:
            self._give_back_later()
        if self._pending and not host.turn_active and not host.switching and self._input_empty():
            self._pending.clear()  # Esc on an empty input: only the pasted images go
            self._show_pending()
            return
        self.workers.cancel_group(self, "turn")  # a `/tasks apply` (the app runs it)
        self.workers.cancel_group(self, "mcp-login")  # a login waiting for the browser
        self.workers.cancel_group(self, "connect-models")  # the model list of a provider just connected
        self.workers.cancel_group(self, "model-pick")  # only while the list loads: an open picker takes Esc itself
        self.workers.cancel_group(self, "effort")  # the same
        # The host's turn or compaction and its SessionStart hooks; a job cancelled before its first line is ended
        # at once (its `finally` never runs).
        self.port.interrupt()

    def _input_empty(self) -> bool:
        with contextlib.suppress(NoMatches):
            return not self.query_one(ChatInput).text
        return False

    def _show_pending(self) -> None:
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            self.query_one(AttachmentPanel).show([label for _, label, _ in self._pending])

    async def on_chat_input_paste_image(self, event: ChatInput.PasteImage) -> None:
        if self.shared:  # images never go to the daemon: the text paste still works
            await self.query_one(Transcript).add_notice("warn", f"pasting images is {NOT_SHARED}")
            self.query_one(ChatInput).action_paste()
            return
        self.run_worker(self._paste_image(), group="paste")

    async def _paste_image(self) -> None:
        """ctrl+v: an image on the clipboard becomes a chip; anything else is the input's ordinary text paste."""
        transcript = self.query_one(Transcript)
        chat = self.query_one(ChatInput)
        try:
            if len(self._pending) >= MAX_IMAGES:
                await transcript.add_notice("warn", f"not attached clipboard (image limit ({MAX_IMAGES} per message))")
                return
            try:
                path = await clipboard.read_clipboard_image(self.paste.path())
            except ClipboardUnsupported:
                await transcript.add_notice("info", "clipboard images need macOS")
            except ClipboardError as error:
                await transcript.add_notice("warn", f"could not read the clipboard: {escape(error.reason)}")
            else:
                if path is not None:
                    try:
                        label, ident = await asyncio.to_thread(_label_and_identity, path)
                    except OSError:
                        _unlink(path)
                        raise
                    if len(self._pending) >= MAX_IMAGES:  # another paste filled the list while this one read
                        _unlink(path)
                        await transcript.add_notice("warn", f"not attached clipboard (image limit ({MAX_IMAGES} per message))")
                        return
                    self._pending.append((path, label, ident))
                    self._show_pending()
                    return
            chat.action_paste()  # no image: today's text paste
        except OSError as error:  # the paste folder or the file could not be used
            with contextlib.suppress(NoMatches):
                await transcript.add_notice("warn", f"could not read the clipboard: {escape(str(error))[:200]}")
                chat.action_paste()
        except NoMatches:
            pass

    async def _attachments(self, turn: int) -> tuple[list[Image], list[str]]:
        """The host's turn `turn` takes the pending pasted images; they come back if the agent never gets the message."""
        self._taken = (turn, list(self._pending))
        return await self._take_pasted()

    def _attachments_back(self, turn: int) -> None:
        """The images taken for a message sent during the host's turn `turn` were not used. They are held, not pending:
        a message sent before this one's text is back in the box would take them."""
        self._held_images.extend(self._untake(turn))

    def _untake(self, turn: int) -> list[tuple[Path, str, tuple[int, int, int, int]]]:
        """The images taken last, when that was for `turn`; they are nobody's then."""
        if self._taken is None or self._taken[0] != turn:
            return []
        taken, self._taken = self._taken[1], None
        return taken

    def _release_images(self) -> None:
        """The held images wait for the next message again, before those pasted since."""
        held, self._held_images = self._held_images, []
        if held:
            self._pending[:0] = held
            self._show_pending()

    async def _take_pasted(self) -> tuple[list[Image], list[str]]:
        """The pending images, read now; the chips go. A file that is gone or no image is a warning."""
        taken, self._pending = self._pending, []
        self._show_pending()
        images: list[Image] = []
        warnings: list[str] = []
        for path, _, ident in taken:
            try:
                if await asyncio.to_thread(_identity, path) != ident:
                    warnings.append("not attached clipboard (file changed)")
                    continue
                image = await asyncio.to_thread(_read_pasted, path)
            except FileNotFoundError:
                warnings.append("not attached clipboard (file is gone)")
            except ImageError as error:
                warnings.append(f"not attached clipboard ({error.reason})")
            except OSError:
                warnings.append("not attached clipboard (unreadable)")
            else:
                if image is None:
                    warnings.append("not attached clipboard (not an image)")
                else:
                    images.append(image)
        return images, warnings

    def _restore_draft(self, text: str) -> None:
        """Put a message that was not sent back in the input, ahead of anything typed since. An unedited recalled
        prompt is not typed text: the draft the history holds is."""
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            chat = self.query_one(ChatInput)
            typed = chat.text
            if chat.recalled == typed and self.prompts.browsing:
                typed = self.prompts.draft
                chat.recalled = None
                self.prompts.stop()
            chat.load_text(f"{text}\n{typed}" if typed else text)
            chat.move_cursor(chat.document.end)

    def _queueing(self) -> bool:
        """A message sent now waits for the running turn, `/init` or `/compact` (not for an undo or a session load)."""
        return self.port.queueing

    def _show_queue(self) -> None:
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            self.query_one(QueuePanel).show(self.port.queue_entries, self.later.entries)

    async def _queue_later(self, text: str) -> str | None:
        """Hold `text` until the running job has ended; with nothing running, send it like Enter. The reason when it
        cannot be held (the caller puts what was typed back in the box)."""
        if text.strip().startswith("/") or text.startswith("!"):
            return QUEUE_PLAIN
        if not (self.port.queueing or self.port.workflow_active):
            if (reason := self.port.message_refusal()) is not None:  # an undo or a session load: no outcome would send it
                return reason
            if not self.later.entries:  # else it goes behind those about to be sent
                await self._submit(text, text)
                return None
        if self._pending:
            return QUEUE_IMAGES
        self.later.add(text)
        self._show_queue()
        return None

    async def on_chat_input_queue_later(self, event: ChatInput.QueueLater) -> None:
        if await self._refuse_connect_text(event.text):
            return
        self.prompts.add(event.text)
        await self._queue_command(event.text, event.text, key=True)

    async def _queue_command(self, text: str, typed: str, key: bool = False) -> None:
        """`/queue <text>` and its key; `typed` is what left the box. A bare `/queue` takes the held messages back."""
        if not text.strip():
            if not key and self._give_back_later():
                return
            key_names = " or ".join(self.keymap.keys_for("input.queue"))
            reason: str | None = "usage: /queue <text>" + (f" (or {key_names} on the box's text)" if key_names else "")
            reason += " sends it after this turn; /queue alone takes the waiting ones back"
        elif (reason := await self._queue_later(text)) is not None:
            self._restore_draft(typed)
        if reason is not None:
            await self.query_one(Transcript).add_notice("warn", reason)

    def _give_back_later(self) -> bool:
        """Everything held goes back in the box, above what was typed since. False when nothing was held."""
        self._later_due = self._later_stop = False
        text = self.later.take()
        if text is None:
            return False
        self._restore_draft(text)
        self._show_queue()
        return True

    async def _send_later(self) -> None:
        """Send the first held message as a turn of its own, once a job ended normally. It counts as held until the
        session accepted it. In a shared session this runs as a message of the app, like keys and commands, so
        none of them comes in between; the stream's events do."""
        port = self.port
        if not self._later_due or self._shutting_down:
            return
        if port.queueing or port.workflow_active or port.queue_entries or (text := self.later.first) is None:
            self._later_due = False  # another job runs, or is about to with the waiting messages: its end decides
            return
        reason = port.message_refusal()  # a session is loading: nothing would try again when it is done
        accepted: SendResult | None = None
        if reason is None:
            self._later_due = False  # before the call: this turn's own end may come before the answer
            self.later.sending = True
            try:
                # No pasted images: those waiting now are for a message typed since.
                result = await port.send_message(text, draft=text, pasted=())
            except Exception as exc:
                reason = f"could not send the queued message: {_reason(exc)}"
            else:
                if result.status in ("started", "queued"):
                    accepted = result
                else:
                    reason = result.reason or "the queued message was not accepted"
        if accepted is None:
            self.later.sending = False
            self._give_back_later()
            await self.query_one(Transcript).add_notice("warn", reason or "")
            return
        self.later.sent()
        self._show_queue()
        self._sent(accepted, follow=False)

    def _apply_outcome(self, outcome: TurnOutcome) -> None:
        """Every turn, compaction and client job (`/tasks apply`) ends here: after a `done` end the host sent the queue as one turn (busy
        stays on); any other end puts the message that was not sent and the queue back in the box. A message the turn
        could not take goes back in both cases. The host holds its claim until this has run (`outcome_applied`), so a
        message sent before cannot start a turn the old text then lands on."""
        started = False
        # A client's job (a `!command`, `/tasks apply`) reports no status: the app, which ran it, knows how it went.
        failed, self._job_failed = self._job_failed, False
        normal = outcome.status == "done" or (outcome.kind == "workflow" and outcome.status is None and not failed)
        if self._later_stop or outcome.interrupted_by or not normal:
            stop = self._later_stop and outcome.continued  # the Esc is for the turn that goes on
            self._give_back_later()  # first: what the session gives back goes above it
            self._later_stop = stop
        elif not outcome.continued:
            self._later_due = self.later.first is not None
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            self.query_one(Transcript).close_turn()
        if (back := outcome.restore_for(self.port.client_id)) is not None:  # only what this client sent
            self._restore_draft(back)
        if not outcome.continued:  # when it starts a turn, that turn's end decides about the held messages
            started = self.port.outcome_applied(outcome.ack)  # a message queued meanwhile is sent now
        self._refresh_hints()
        taken = self._untake(outcome.turn)
        if taken and not outcome.delivered:
            self._pending[:0] = taken  # the agent never got the message: its images wait for the next one
            self._show_pending()
        if not (outcome.continued or started):  # else the turn that follows takes its own first (see `Delivering`)
            self._release_images()
        with contextlib.suppress(NoMatches):  # the status bar is gone when the app is shutting down
            self.query_one(StatusBar).compacting = False
        if outcome.continued or started:
            self._show_queue()
            self._cancel_diff()  # the merged turn has started
            return
        self._show_queue()
        with contextlib.suppress(NoMatches):
            self.query_one(StatusBar).busy = self.port.turn_active  # a turn sent meanwhile keeps it on

    # turns

    def _history_problem(self, text: str) -> None:
        self.post_message(self.HistoryProblem(text))  # from the history's writer thread

    async def on_agent_app_history_problem(self, message: HistoryProblem) -> None:
        with contextlib.suppress(NoMatches):  # gone when the app is shutting down
            await self.query_one(Transcript).add_notice("warn", escape(message.text))

    def _write_terminal(self, data: str) -> None:
        if self._driver is not None and not self.is_headless:
            self._driver.write(data)

    def _attention(self, kind: notify.Attention) -> None:
        """Tell a user who is looking elsewhere. `app_focus` stays true until the terminal reports losing focus."""
        if self._shutting_down or self.app_focus or self._clock() - self._notified < NOTIFY_GAP:
            return
        mode = self.prefs.notify if self.prefs is not None else True
        if data := notify.sequence(kind, mode, os.environ):
            self._notified = self._clock()
            with contextlib.suppress(Exception):  # a terminal that cannot be written to must not break the dialog
                self._terminal_write(data)

    async def on_chat_input_open_editor(self, event: ChatInput.OpenEditor) -> None:
        await self._edit_prompt(self.query_one(ChatInput).text)

    async def _edit_prompt(self, text: str, typed: str | None = None) -> None:
        """Edit `text` in the user's editor; the result replaces the box's text, unsent. `typed` is the `/editor` line
        that left the box: it goes back when there is no result (with the key, the box was never touched)."""
        reason = self.port.refusal("/editor")  # suspending pauses the whole app, a running turn with it
        if reason is None and self.port.session_starting:
            reason = "busy — a session is loading"
        if reason is None and (len(self.screen_stack) > 1 or self._picking() or self._choosing_effort() or self._theme_picking):
            reason = "Another dialog is open; open the editor again after closing it"
        if reason is None and any(w.group == "mcp-login" and not w.is_finished for w in self.workers):
            reason = "busy — an MCP login or logout is running"  # suspended, the browser login would time out
        result, level, problem = None, "warn", reason
        if reason is None:
            level = "error"
            try:
                argv = editor.command(os.environ)
                if argv is None:
                    raise editor.EditorError("set $VISUAL or $EDITOR to your editor")
                with self.suspend():
                    try:  # inside: Textual takes the terminal back only when nothing passes through `suspend`
                        result = editor.edit(text, argv)
                    except Exception as exc:
                        problem = f"editor: {_reason(exc)}"
            except editor.EditorError as exc:
                problem = f"editor: {_reason(exc)}"
            except SuspendNotSupported:
                problem = "editor: this terminal cannot suspend the app"
            self.refresh(layout=True)
        if result is None:
            if typed is not None:
                self._restore_draft(typed)
            await self.query_one(Transcript).add_notice(level, problem or "editor: no result")
            return
        chat = self.query_one(ChatInput)
        chat.load_text(result)
        chat.move_cursor(chat.document.end)
        chat.focus()

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        text = event.text
        if await self._refuse_connect_text(text):
            return
        self.prompts.add(text)  # everything sent with Enter, also what is then refused
        if text.startswith("!"):
            await self._shell_command(text)
            return
        if text.strip().startswith("/"):
            await self._command(text)
            return
        await self._submit(text, text)

    async def _refuse_connect_text(self, text: str) -> bool:
        """`/connect <anything else>` and `/disconnect <no provider>` may hold a key: nothing past this sees it, and the box can't bring it back with
        undo. True when it was refused."""
        connections = self.connections
        providers = (*(spec.name for spec in self.providers.specs), *(connections.hidden() if connections is not None else ()))
        if (found := without_connect_text(text, self.commands, providers)) is None:
            return False
        kept, command = found
        self.prompts.add(kept)
        self.query_one(ChatInput).history.clear()
        if self.shared:
            problem = f"{command} is {NOT_SHARED}"
        elif command == "/connect":
            problem = CONNECT_USAGE
        else:  # none is known while the file can't be used: say that
            reason = await asyncio.to_thread(connections.refusal) if connections is not None else None
            problem = f"{command}: {reason or NOT_CONNECTED}"
        await self.query_one(Transcript).add_notice("error", problem)
        return True

    async def _shell_command(self, text: str) -> None:
        """`!cmd`: run a shell command for the user, with no model turn (local sessions only). A refused one goes back in
        the box, with a notice."""
        command = text[1:].strip()
        if not command:
            self._restore_draft(text)  # a bare `!`: nothing to run, the input is kept
            return
        if self.shared:
            self._restore_draft(text)
            await self.query_one(Transcript).add_notice("warn", SHELL_LOCAL_ONLY)
            return
        if await self._refuse_if_busy(text):
            return
        self.host.begin_workflow(SHELL_RUNNING)  # the claim of a client-run job: no message starts a turn meanwhile
        self._cancel_diff()
        self.query_one(StatusBar).busy = True
        self.query_one(Transcript).to_bottom()
        self._refresh_hints()
        self.run_worker(functools.partial(self._shell_job, text, command), group="turn", exit_on_error=False)

    async def _shell_job(self, text: str, command: str) -> None:
        self.host.job_entered()
        transcript = self.query_one(Transcript)
        agent = self.agent
        before = len(agent.history)
        token = 0
        try:
            token = await transcript.add_user(text)

            async def work(emit: EventSink) -> None:
                await agent.shell(command, emit)

            await self._run_with_events(work)
        finally:
            recorded = len(agent.history) > before
            with contextlib.suppress(Exception):
                if recorded:  # whatever its exit code: one undo step, one transcript turn
                    transcript.end_turn(token)
                    self.query_one(StatusBar).used = self.port.estimate()
                    self.query_one(StatusBar).estimated = True
                else:  # refused, denied or cancelled first: no step, so no entry; the text goes back
                    if token:
                        await uninterrupted(transcript.remove_turn(token))
                    self._restore_draft(text)
            self._job_failed = not recorded
            self.host.end_turn()
            with contextlib.suppress(Exception):
                await uninterrupted(self.host.bus.drained())

    async def _submit(self, prompt: str, typed: str, label: str | None = None) -> None:
        """Send, queue or refuse a message; a refused one goes back in the box, with a notice."""
        result = await self._send(prompt, typed, label=label)
        if result.status == "refused":
            self._restore_draft(typed)  # not accepted: the message stays in the box
            await self.query_one(Transcript).add_notice("warn", result.reason)

    async def _refuse_if_busy(self, text: str) -> bool:
        """A message cannot start now: it goes back in the box, with a notice. True when it was refused."""
        reason = self.port.message_refusal()
        if reason is None:
            return False
        self._restore_draft(text)  # not accepted: the message stays in the box
        await self.query_one(Transcript).add_notice("warn", reason)
        return True

    async def _send(self, text: str, draft: str, init: bool = False, label: str | None = None) -> SendResult:
        """`_begin_turn` for either port: the local one takes it at once (no await before it), the daemon's over the
        socket."""
        if isinstance(self.port, LocalPort):
            return self._begin_turn(text, draft, init=init, label=label)
        return self._sent(await self.port.send_message(text, label=label, init=init, draft=draft))

    def _begin_turn(self, text: str, draft: str, init: bool = False, label: str | None = None) -> SendResult:
        """Hand `text` to the host (a turn, or the queue while one runs); `draft` is what the box gets back if it
        never sends."""
        return self._sent(self._local().send(text, label=label, init=init, draft=draft))

    def _sent(self, result: SendResult, follow: bool = True) -> SendResult:
        """`follow` False: the app sent it by itself, so the user's view stays where it is."""
        if follow and result.status in ("started", "queued"):  # the user's own message: back to the newest text
            self.query_one(Transcript).to_bottom()
        if result.status == "started":
            self._refresh_hints()
            self._cancel_diff()
            self.query_one(StatusBar).busy = self.port.turn_active  # a daemon's turn may have ended before its answer came
        elif result.status == "queued":
            self._show_queue()
        return result

    async def _command(self, original: str) -> None:
        transcript = self.query_one(Transcript)
        found = _COMMAND.match(original.strip())
        name = f"/{found.group(1)}" if found else "/"
        rest = (found.group(2) or "") if found else ""
        if name == "/mcp" and rest.split()[:1] in (["login"], ["logout"]):
            await self._mcp_account(rest.split())
            return
        if name == "/memory" and self.shared and not self._daemon_memory:  # off there: a custom command may own the name
            pass
        elif name == "/memory" and self.shared and rest.strip():  # the listing is the daemon's; a delete is not offered there
            await self._refuse_shared()
            return
        if self.shared and name in SHARED_INFO and (name != "/memory" or self._daemon_memory):  # the daemon's runtime has the rules, hooks, servers and skills
            for level, text in await self._remote().info(name[1:]):
                await transcript.add_notice(level, text)
            return
        match name:
            case "/help":
                await transcript.add_notice("info", self._help())
            case "/mcp":
                if rest.strip():
                    await transcript.add_notice("warn", MCP_USAGE)
                else:
                    await transcript.add_notice("info", info.mcp_summary(self.mcp))
            case "/permissions":
                await transcript.add_notice("info", info.permissions_summary(self.permissions))
            case "/guardrails":
                await transcript.add_notice("info", info.guardrails_summary(self.guard, self.config_guard))
            case "/hooks":
                await transcript.add_notice("info", info.hooks_summary(self.hooks))
            case "/lsp":
                await transcript.add_notice("info", info.lsp_summary(self.lsp, self.shared))
            case "/memory" if self.memory is not None:  # off (share 0): no such command, a custom one may use the name
                await self._memory_command(rest)
            case "/providers":
                await transcript.add_notice("info", info.providers_summary(self.providers, os.environ))
            case "/connect":
                if (connections := await self._begin_connect(name)) is not None:  # `rest` is one of the choices or blank
                    work = functools.partial(self._connect, connections, rest.strip())
                    self.run_worker(self._connecting(name, work), group="connect", exit_on_error=False)
            case "/disconnect":
                if (connections := await self._begin_connect(name)) is not None:
                    work = functools.partial(self._disconnect, connections, rest.strip())
                    self.run_worker(self._connecting(name, work), group="connect", exit_on_error=False)
            case "/skills":
                await transcript.add_notice("info", info.skills_summary(self.skills))
            case "/agents":
                await transcript.add_notice("info", info.agents_summary(self.agents))
            case "/copy":
                await self._copy_command(rest)
            case "/queue":
                await self._queue_command(rest.strip(), original)
            case "/quit":
                self.exit()
            case "/sessions":
                if not self._begin_switch():
                    await self._refuse_switch()
                    return
                self.run_worker(self._sessions_command, group="sessions")
            case "/rename" if self.shared:
                await self._refuse_shared()
            case "/rename":
                await self._rename_command(rest)
            case "/fork" if self.shared:
                await self._refuse_shared()
            case "/fork":
                await self._fork_command(rest)
            case "/new" | "/clear":  # the old session's file stays as it is; the next message starts a new one
                # Refused while a turn runs or a session loads: the history belongs to them until they end. Otherwise
                # the host holds the switch claim until the notice is back in the new transcript.
                refused = await self.port.new_session(name)
                if refused is not None:
                    await transcript.add_notice("warn", refused)
                    return
                handed = False  # the worker that runs the SessionStart hook releases the claim
                try:
                    self.query_one(TodoPanel).show(self.port.todos)
                    self._pending.clear()  # pasted images belong to the old session
                    self._show_pending()
                    self._give_back_later()
                    self._cancel_diff()
                    self._close_find()
                    await transcript.clear_all()
                    status = self.query_one(StatusBar)
                    status.used = 0
                    status.estimated = False
                    self._show_cost()
                    status.mode = self.port.mode
                    status.pending_mode = False
                    self.port.forget_instructions_notice()
                    await self._announce_instructions()
                    self.run_worker(self._finish_new_session(), group="new-session", exit_on_error=False)
                    handed = True
                finally:
                    if not handed:
                        self.port.end_switch()
            case "/init":
                if (reason := self.port.refusal("/init")) is not None:
                    await transcript.add_notice("warn", reason)
                    return
                if self.port.mode is Mode.PLAN:
                    await transcript.add_notice("warn", "/init needs BUILD mode — press Tab to switch")
                    return
                if self.shared:  # the daemon builds the prompt from its own scan
                    result = await self._send("/init", draft="/init", init=True)
                    if result.status == "refused":
                        await transcript.add_notice("warn", result.reason)
                    return
                try:
                    prompt = await asyncio.to_thread(self._init_prompt)
                except Exception as error:
                    await transcript.add_notice("error", f"Could not start /init: {error}")
                    return
                # Keys and messages were handled while the prompt was built: check again, with no await before the start.
                if (reason := self.port.refusal("/init")) is not None:
                    await transcript.add_notice("warn", reason)
                    return
                if self.port.mode is Mode.PLAN:
                    await transcript.add_notice("warn", "/init needs BUILD mode — press Tab to switch")
                    return
                await self._send(prompt, draft="/init", init=True)
            case "/compact":
                # Like a turn: Esc cancels it, and the same events reach the transcript.
                result = await self.port.start_compact()
                if result.status == "refused":
                    await transcript.add_notice("warn", result.reason)
                    return
                self._cancel_diff()
                self.query_one(StatusBar).busy = True
            case "/undo":
                await self._undo_command()
            case "/redo":
                await self._redo_command()
            case "/diff":
                await self._diff_command(rest)
            case "/usage":
                await self._usage_command(rest)
            case "/export" if self.shared:
                await self._refuse_shared()
            case "/export":
                await self._export_command(rest)
            case "/tasks" if self.shared:
                await self._refuse_shared()
            case "/tasks":
                await self._tasks_command(rest)
            case "/theme":
                await self._theme_command(rest.strip())
            case "/editor":
                await self._edit_prompt(rest[1:], typed=original)
            case "/keys":
                if rest.strip():
                    await transcript.add_notice("warn", "usage: /keys (it takes no arguments)")
                else:
                    await transcript.add_notice("info", describe_keys(self.keymap))
            case "/model":
                if not rest.strip():
                    if (reason := self.port.refusal("/model")) is not None:
                        await transcript.add_notice("warn", reason)
                        return
                    if self._picking():
                        await transcript.add_notice("warn", "The model list is already open or loading")
                        return
                    if self._theme_picking:  # the theme picker is open or about to open
                        await transcript.add_notice("warn", "Another dialog is open; run /model again after closing it")
                        return
                    self.run_worker(self._pick_model, group="model-pick", exit_on_error=False)
                    return
                if not self._begin_switch():
                    await transcript.add_notice("warn", self._busy_text("/model"))
                    return
                self.run_worker(functools.partial(self._model_command, rest.strip()), group="model", exit_on_error=False)
            case "/effort" if self.shared:
                await self._refuse_shared()
            case "/effort":
                if (reason := self._effort_refusal()) is not None:
                    await transcript.add_notice("warn", reason)
                    return
                if self._choosing_effort():
                    await transcript.add_notice("warn", "The effort list is already open or loading")
                    return
                self.run_worker(functools.partial(self._effort_command, rest.strip().casefold()), group="effort", exit_on_error=False)
            case _:
                custom = self.commands.get(name[1:])
                if self.shared:  # the daemon looks the name up in its own commands, expands it and says if it is unknown
                    queueing = self._queueing()
                    if not queueing and await self._refuse_if_busy(original):
                        return
                    result = self._sent(await self._remote().send_message(original.strip(), command=True))
                    if result.status == "refused":
                        self._restore_draft(original)
                        await transcript.add_notice("warn", result.reason)
                    return
                if custom is None:
                    await transcript.add_notice("warn", f"Unknown command: {name} (try /help)")
                    return
                queueing = self._queueing()
                if not queueing and await self._refuse_if_busy(original):
                    return
                prompt = custom.expand(rest)
                if not prompt.strip():
                    await transcript.add_notice("warn", f"{name} is empty")
                    return
                await self._submit(prompt, original, label=f"{name} ({custom.source})")  # queued while a turn runs

    def _suggestion_entries(self) -> list[tuple[str, str, str | None]]:
        entries: list[tuple[str, str, str | None]] = [
            (name, text, None) for name, text in BUILTINS.items() if name != "memory" or self._memory_listed()
        ]
        entries.extend((c.name, c.description or "", c.source) for c in self.commands.sorted())
        return entries

    def _reindex(self) -> None:
        """Build the `@` index in a thread (once at mount, again after each turn). A request that arrives while a
        build runs makes it run once more when it ends, so files created meanwhile are not missed."""
        if self._shutting_down or self.shared:  # the daemon keeps its own index
            return
        if self._indexing:
            self._reindex_pending = True
            return
        self._indexing = True
        self.run_worker(self._build_index(), group="file-index", exit_on_error=False)

    async def _build_index(self) -> None:
        self._indexing = True
        try:
            while True:
                self._reindex_pending = False
                await asyncio.to_thread(self.file_index.build)
                if self._shutting_down:
                    return
                with contextlib.suppress(NoMatches, ScreenStackError):  # the app may be closing
                    self._update_suggestions(self.query_one(ChatInput))
                if not self._reindex_pending:
                    return
        finally:
            self._indexing = False

    def _update_suggestions(self, box: ChatInput) -> None:
        """Command names for a bare `/prefix`, otherwise paths for the `@token` at the cursor; never both."""
        if box.suggestions is not None and box.recalled == box.text:  # a recalled prompt keeps Up and Down
            box.suggestions.hide()
        elif box.suggestions is not None:
            box.suggestions.update_for(box.text, self._suggestion_entries())
        self._update_paths(box)

    def _update_paths(self, box: ChatInput) -> None:
        if box.paths is None:
            return
        if box.recalled == box.text:
            box.paths.hide()
            return
        token = None if box.suggestions is not None and box.suggestions.is_open else box.token_before_cursor()
        box.paths.update_for(self.port.suggest_paths(token) if token is not None else [])

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if isinstance(event.text_area, ChatInput):
            event.text_area.forget_recall()  # the recall's own change event matches, and ends nothing
            self._update_suggestions(event.text_area)

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        if isinstance(event.text_area, ChatInput) and event.text_area.paths is not None:
            self._update_paths(event.text_area)  # a cursor move only changes the token; the command list reads the text

    def on_command_suggestions_toggled(self, event: CommandSuggestions.Toggled) -> None:
        self._refresh_hints()

    def on_path_suggestions_toggled(self, event: PathSuggestions.Toggled) -> None:
        self._refresh_hints()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        if isinstance(event.widget, ChatInput):
            if event.widget.suggestions is not None:
                event.widget.suggestions.hide()  # the popup belongs to the focused input
            if event.widget.paths is not None:
                event.widget.paths.hide()
        self._refresh_hints()

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        if isinstance(event.widget, ChatInput):
            self._close_find()  # a click into the box: stay where the bar got to
            self._update_suggestions(event.widget)
        self._refresh_hints()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if isinstance(event.option_list, CommandSuggestions):
            event.stop()
            chat = self.query_one(ChatInput)
            if (name := event.option_list.name_at(event.option_index)) is not None:
                chat.complete(name)
            chat.focus()
        elif isinstance(event.option_list, PathSuggestions):
            event.stop()
            chat = self.query_one(ChatInput)
            if (choice := event.option_list.at(event.option_index)) is not None:
                chat.complete_path(choice)
            chat.focus()

    def _memory_listed(self) -> bool:
        """`/memory` is offered: memory is on in this run (or the daemon, which answers it, may have it)."""
        return self.memory is not None or (self.shared and self._daemon_memory)

    async def _memory_command(self, rest: str) -> None:
        """`/memory` lists, `/memory delete <name>` deletes: notices with secrets out of them (fail closed), display only."""
        assert self.memory is not None
        transcript = self.query_one(Transcript)
        for level, text in await self.memory.command(rest, self.port.refusal):
            try:
                shown = "\n".join(escape_display(line) for line in self.guard.redactor.redact(str(text)[:NOTICE_LIMIT])[0].split("\n"))
            except Exception:
                level, shown = "warn", "memory: notice withheld (redaction failed)"
            await transcript.add_notice(level, shown)

    def _help(self) -> str:
        """The key and command help, plus the custom commands (names, descriptions and paths come from files: escaped)."""
        text = help_text(self.keymap)
        if self._memory_listed():
            text += f"\n/memory {BUILTINS['memory']}"
        if self.commands.by_name:
            lines = [
                f"/{escape(c.name)}" + (f"  {escape(c.description)}" if c.description else "") + f" ({c.source})"
                for c in self.commands.sorted()
            ]
            text += "\nCustom commands:\n" + "\n".join(lines)
        return text

    # kept `tasks` copies

    async def _tasks_command(self, rest: str) -> None:
        """`/tasks` lists the kept copies; `apply <id>` and `discard <id|all>` work on them (each in a worker: both ask)."""
        transcript = self.query_one(Transcript)
        store = self.tasks
        if store is None:
            await transcript.add_notice("warn", "tasks are not available here (the app in a git repository only)")
            return
        words = rest.split()
        if not words:
            await self._tasks_list(store)
            return
        if len(words) != 2 or words[0] not in ("apply", "discard"):
            await transcript.add_notice("warn", TASKS_USAGE)
            return
        if words[0] == "apply":
            if words[1] == "all":
                await transcript.add_notice("warn", TASKS_APPLY_USAGE)
                return
            await self._tasks_apply_command(store, words[1])
        else:
            await self._tasks_discard_command(store, words[1])

    async def _tasks_list(self, store: WorktreeStore) -> None:
        copies, unreadable = await asyncio.to_thread(store.scan)
        if not copies and not unreadable:
            await self.query_one(Transcript).add_notice("info", NO_COPIES)
            return
        limit = asyncio.Semaphore(TASKS_LIST_PARALLEL)  # each diff is git processes: a long list must not start them all

        async def summary(kept: KeptCopy) -> str:
            if kept.problem is not None or kept.end is None:
                return "changes unknown"
            try:
                async with limit:
                    return summarize(await store.diff(kept.wt, kept.end))
            except Exception:
                return "diff unavailable"

        summaries = await asyncio.gather(*(summary(k) for k in copies))
        now = time.time()
        rows: list[str] = []
        for kept, text in zip(copies, summaries, strict=True):
            try:
                rows.append(format_copy(kept, text, now))
            except Exception as exc:  # one odd entry must not hide the others
                rows.append(f"{escape_display(kept.wt.id)} unreadable: {escape(type(exc).__name__)}")
        rows += [f"{escape_display(bad.folder)[:40]} unreadable: {escape_display(bad.reason)}" for bad in unreadable]
        await self.query_one(Transcript).add_notice("info", "\n".join(rows))

    async def _tasks_pick(self, store: WorktreeStore, key: str) -> list[KeptCopy]:
        """The copies `key` names; one notice and nothing when it names none, or `apply` needs exactly one."""
        copies = await asyncio.to_thread(store.kept)
        if key == "all":
            return copies
        found = match_copies(copies, key)
        shown = escape_display(key)[:40]
        if not found:
            await self.query_one(Transcript).add_notice("warn", f"no task copy matches '{shown}' (/tasks lists them)")
        return found

    async def _tasks_apply_command(self, store: WorktreeStore, key: str) -> None:
        transcript = self.query_one(Transcript)
        if (reason := self.port.refusal("/tasks apply")) is not None:
            await transcript.add_notice("warn", reason)
            return
        if self.port.mode is Mode.PLAN:
            await transcript.add_notice("warn", "/tasks apply needs build or edits mode — press Tab to switch")
            return
        found = await self._tasks_pick(store, key)
        if not found:
            return
        if len(found) > 1:
            names = ", ".join(escape_display(k.wt.id) for k in found[:10])
            await transcript.add_notice("warn", f"'{escape_display(key)[:40]}' matches more than one task copy: {names}")
            return
        kept = found[0]
        ident = escape_display(kept.wt.id)
        reason = kept.problem or store.in_use(kept.wt)
        if reason is not None:
            await transcript.add_notice("warn", f"cannot apply {ident}: {reason}")
            return
        if (busy := self.port.refusal("/tasks apply")) is not None:  # a turn started while the list was read
            await transcript.add_notice("warn", busy)
            return
        # The apply holds the host's job claim: no message starts a turn meanwhile.
        self.host.begin_workflow(TASKS_APPLY_RUNNING)
        self._cancel_diff()
        self.query_one(StatusBar).busy = True
        self._refresh_hints()
        text = f"/tasks apply {kept.wt.id}"
        self.run_worker(functools.partial(self._tasks_apply_job, store, kept, text), group="turn", exit_on_error=False)

    async def _tasks_apply_job(self, store: WorktreeStore, kept: KeptCopy, text: str) -> None:
        self.host.job_entered()
        store.begin_call()  # no discard of this copy meanwhile
        ended_well = False
        try:

            async def work(emit: EventSink) -> None:
                nonlocal ended_well
                try:
                    ended_well = await self._tasks_apply_body(store, kept, text, emit)
                except asyncio.CancelledError:
                    emit(Notice("warn", f"apply of {escape_display(kept.wt.id)} cancelled"))
                    raise
                except Exception as exc:
                    try:
                        shown = self.guard.redactor.redact(str(exc))[0]
                    except Exception:
                        shown = ""
                    emit(Notice("error", f"/tasks apply failed: {one_line(shown, FAILED_SHOWN)}"))

            await self._run_with_events(work)
        finally:
            store.end_call()
            self._job_failed = not ended_well
            self.host.end_turn()
            with contextlib.suppress(Exception):
                await uninterrupted(self.host.bus.drained())

    async def _tasks_apply_body(self, store: WorktreeStore, kept: KeptCopy, text: str, emit: EventSink) -> bool:
        """True when files were applied or the user chose to apply nothing; False when it could not be done."""
        wt, end = kept.wt, kept.end
        if end is None:
            emit(Notice("warn", f"cannot apply {escape_display(wt.id)}: it has no end snapshot"))
            return False
        try:
            items = await store.diff(wt, end)
        except WorktreeError as exc:
            emit(Notice("warn", f"cannot apply {escape_display(wt.id)}: {exc}"))
            return False
        job = ApplyJob(wt.job or 1, wt.id, " ".join(wt.description.split())[:80], kept.status, tuple(format_item(i) for i in items))
        chosen = await self._ask_apply(ApplyRequest((job,)))
        if wt.id not in chosen:
            emit(Notice("info", f"nothing applied from {escape_display(wt.id)}"))
            return True
        if self.port.mode is Mode.PLAN:  # Tab while the dialog was open
            emit(Notice("warn", "/tasks apply needs build or edits mode — press Tab to switch"))
            return False
        ctx = self.agent.ctx
        async with self.agent.operation(text, emit) as op:  # one undo unit, with the turn checkpoints
            try:
                report = await apply_jobs(
                    store, [ChosenJob(job.number, wt, end)], self.workspace, guard_of(ctx).paths.is_protected, ctx.journal
                )
            except WorktreeError as exc:
                op.keep = False
                emit(Notice("warn", f"not applied: {exc}"))
                return False
            op.keep = bool(report.applied)
        emit(Notice("info" if report.applied else "warn", render_applied(wt.id, report, job.number)))
        return bool(report.applied)

    async def _ask_apply(self, request: ApplyRequest) -> tuple[str, ...]:
        """The apply dialog for one copy (nothing ticked; Esc and Skip choose nothing)."""
        done: asyncio.Future[tuple[str, ...]] = asyncio.get_running_loop().create_future()
        screen = ApplyTasksScreen(request)
        self._keys_ignored_until = time.monotonic() + KEY_GUARD
        def answered(chosen: tuple[str, ...] | None) -> None:
            if not done.done():
                done.set_result(chosen or ())

        self.push_screen(screen, callback=answered)
        try:
            return await done
        finally:
            if not done.done() or screen in self.screen_stack:
                await self._close_dialog(screen)

    async def _tasks_discard_command(self, store: WorktreeStore, key: str) -> None:
        transcript = self.query_one(Transcript)
        found = await self._tasks_pick(store, key)
        if not found:
            if key == "all":
                await transcript.add_notice("info", NO_COPIES)
            return
        if key != "all" and len(found) > 1:
            names = ", ".join(escape_display(k.wt.id) for k in found[:10])
            await transcript.add_notice("warn", f"'{escape_display(key)[:40]}' matches more than one task copy: {names}")
            return
        if key == "all":  # asks first (a dialog: it waits in a worker)
            self.run_worker(functools.partial(self._tasks_discard_all, store, found), group="tasks-discard", exit_on_error=False)
        else:
            await self._tasks_discard(store, found)

    async def _tasks_discard_all(self, store: WorktreeStore, copies: list[KeptCopy]) -> None:
        done: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        screen = DiscardTasksScreen(len(copies))
        self._keys_ignored_until = time.monotonic() + KEY_GUARD
        def answered(yes: bool | None) -> None:
            if not done.done():
                done.set_result(bool(yes))

        self.push_screen(screen, callback=answered)
        try:
            confirmed = await done
        finally:
            if screen in self.screen_stack:
                await self._close_dialog(screen)
        if confirmed:
            await self._tasks_discard(store, copies)

    async def _tasks_discard(self, store: WorktreeStore, copies: list[KeptCopy]) -> None:
        transcript = self.query_one(Transcript)
        gone: list[KeptCopy] = []
        for kept in copies:
            try:
                await asyncio.to_thread(store.discard, kept.wt)
            except WorktreeError as exc:
                await transcript.add_notice("warn", f"could not discard {escape_display(kept.wt.id)}: {exc}")
                continue
            gone.append(kept)
        if gone:
            what = escape_display(gone[0].wt.id) if len(gone) == 1 else f"{len(gone)} task copies"
            await transcript.add_notice("info", f"discarded {what}")

    async def _usage_command(self, rest: str) -> None:
        """Open the totals now: they are in memory, so there is nothing to wait for and a running turn is no obstacle."""
        if rest.strip():
            await self.query_one(Transcript).add_notice("warn", "/usage takes no arguments")
            return
        if isinstance(self.port, RemotePort):
            try:
                await self.push_screen(UsageScreen(await self.port.usage()))
            except Exception as error:
                await self.query_one(Transcript).add_notice("warn", f"/usage: {escape(str(error))[:200]}")
            return
        status = self.query_one(StatusBar)
        data = summary(
            self.agent.usage,
            session_id=self.port.session_id,
            model=self.port.model,
            context_used=status.used,
            window=status.window,
            turns=len(turn_starts(self.agent.history)),
            unrecorded=self.agent.usage_unrecorded,
            estimated=status.estimated,
        )
        await self.push_screen(UsageScreen(data))

    async def _diff_command(self, rest: str) -> None:
        transcript = self.query_one(Transcript)
        if rest.strip():
            await transcript.add_notice("warn", "/diff takes no arguments")
            return
        if (reason := self.port.refusal("/diff")) is not None:
            await transcript.add_notice("warn", reason)
            return
        self.run_worker(self._diff, group="diff", exclusive=True, exit_on_error=False)

    async def _diff(self) -> None:
        """Build the change set off the UI path, then open the viewer (or say why not)."""
        transcript = self.query_one(Transcript)
        hints = self.query_one(KeyHints)
        try:
            diff = await self.port.diff_list()
        except AgentBusy:
            await transcript.add_notice("warn", self._busy_text("/diff"))
            return
        except Exception as error:
            await transcript.add_notice("error", f"Could not build the diff: {escape(str(error)[:200])}")
            return
        uncommitted: Uncommitted | None = None
        if diff is None or not diff.items:  # nothing of the last turn to show: the uncommitted changes, if any
            try:
                if self.port.local:
                    with hints.waiting("reading uncommitted changes…"):
                        self._apply_height(self.size.height)
                        uncommitted = await self.port.uncommitted()
            except NotAvailable:
                pass
            except AgentBusy:
                await transcript.add_notice("warn", self._busy_text("/diff"))
                return
            except Exception as error:
                await transcript.add_notice("error", f"Could not build the diff: {escape(str(error)[:200])}")
                return
            finally:
                self._apply_height(self.size.height)
            if uncommitted is None:
                await self._no_diff(diff)
                return
            if not uncommitted.items and not uncommitted.unchecked:
                await transcript.add_notice("info", f"{NOTHING}: no uncommitted changes")
                return
        # Keys and messages were handled while the list was built: look again, with no await before the push.
        if (reason := self.port.refusal("/diff")) is not None:
            await transcript.add_notice("warn", reason)
            return
        if diff is not None and not self.port.is_current_diff(diff):  # a newer turn, an undo or a reset: this is not the turn to show
            return
        read = self.port.uncommitted if self.port.local else None
        await self.push_screen(DiffScreen(diff, self.port.diff_file, uncommitted=uncommitted, read_uncommitted=read))

    async def _no_diff(self, diff: TurnDiff | None) -> None:
        """Say why `/diff` has nothing to show where there is no repository to compare with."""
        transcript = self.query_one(Transcript)
        if diff is None:
            await transcript.add_notice("info", NOTHING)
            return
        await transcript.add_notice("info", NO_FILES)
        if diff.fallback:
            await transcript.add_notice("warn", BANNER)

    async def _undo_command(self) -> None:
        transcript = self.query_one(Transcript)
        if (reason := self.port.refusal("/undo")) is not None:
            await transcript.add_notice("warn", reason)
            return
        status = self.query_one(StatusBar)
        self._cancel_diff()
        status.busy = True
        try:
            result = await self.port.undo()  # the host holds the turn claim (and the undo flag) until it is done
        finally:
            status.busy = False
            self._refresh_hints()
        prompt, events = result.prompt, result.events
        if prompt is not None:
            await transcript.remove_last_turn()
            self.query_one(TodoPanel).show(self.port.todos)
            self._restore_draft(prompt)
            status.used = self.port.estimate()
            status.estimated = True
        for event in events:
            if isinstance(event, Notice):
                await transcript.add_notice(event.level, event.text)

    async def _redo_command(self) -> None:
        """`/redo`: bring back the turn the last `/undo` took (local sessions, this run only), as one ended turn."""
        transcript = self.query_one(Transcript)
        if (reason := self.port.refusal("/redo")) is not None:
            await transcript.add_notice("warn", reason)
            return
        status = self.query_one(StatusBar)
        self._cancel_diff()
        status.busy = True
        try:
            result = await self.port.redo()  # the host holds the turn claim (and the undo flag) until it is done
        finally:
            status.busy = False
            self._refresh_hints()
        if result.prompt is not None:
            await transcript.replay_turn(result.items)
            self.query_one(TodoPanel).show(self.port.todos)
            chat = self.query_one(ChatInput)
            if chat.text == result.prompt:  # the draft `/undo` put back, still as it was
                chat.clear()
            status.used = self.port.estimate()
            status.estimated = True
        for event in result.events:
            if isinstance(event, Notice):
                await transcript.add_notice(event.level, event.text)

    def _init_prompt(self) -> str:
        """The `/init` message: the file's state and the parent files already loaded (reads the disk)."""
        return self.host.init_prompt()

    async def _run_with_events(self, work: Callable[[EventSink], Awaitable[None]]) -> bool:
        """Run an agent job (a turn, a compaction) with its events applied to the widgets in order.
        False when the agent was busy and the job did not run."""
        # The loop's sink is synchronous; a consumer task applies the events to the widgets in order.
        events: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        consumer = asyncio.create_task(self._consume(events))
        ran = True
        try:
            await work(events.put_nowait)
        except AgentBusy:
            ran = False
            events.put_nowait(Notice("warn", "busy — a turn is already running"))
        finally:
            # Whatever ended the job, the queued events still reach the transcript, and a
            # repeated Esc must not cut that short.
            await uninterrupted(self._finish_turn(events, consumer))
        return ran

    async def _on_port_event(self, event: object) -> None:
        """One event of the host's bus (they come one at a time, in order); a bad one is a display error."""
        if self._shutting_down:
            return  # shutting down: the widgets are going away
        try:
            await self._on_host_event(event)
        except Exception as exc:  # one bad event must not drop the ones behind it
            with contextlib.suppress(Exception):
                await self.query_one(Transcript).add_notice("error", f"Display error: {exc}")
        # After every event, not just an outcome: in a shared session another client's message may be waiting then.
        if self._later_due:
            if self.shared:
                self.call_later(self._send_later)
            else:
                await self._send_later()  # with no await before it is sent: nothing can start in between

    async def _on_host_event(self, event: object) -> None:
        match event:
            case ProviderState(problem):
                status = self.query_one(StatusBar)
                status.error = None if problem is None else "not ready"
                if problem is not None:
                    if self._can_connect():
                        problem += f", or {USE_MODEL if self.providers.specs else USE_CONNECT}"
                    await self.query_one(Transcript).add_notice("error", problem)
                    if isinstance(self.port, RemotePort):
                        self.run_worker(self._hint_hosted(self.port), group="hint", exclusive=True, exit_on_error=False)
            case UserEntry(text, label):
                self.query_one(StatusBar).busy = True  # also a turn another client of the session sent
                self._refresh_hints()
                transcript = self.query_one(Transcript)
                try:
                    await (transcript.add_user(text, label=label) if label else transcript.add_user(text))
                except asyncio.CancelledError:
                    if (task := asyncio.current_task()) is not None and task.cancelling():
                        raise  # the app is closing
                    self.port.interrupt()  # the entry was not drawn: the turn stops before the agent gets the message
            case Delivering():
                self._finished_since_toggle = False
                self._turn_started = self._clock()
                self.query_one(StatusBar).pending_mode = False
                self.query_one(Transcript).turn_started()  # it comes for a turn's first message only
                if not self.port.queue_entries:  # a waiting message was sent without them: the turn's end gives them back
                    self._release_images()
            case JobEventsDone():
                transcript = self.query_one(Transcript)
                await transcript.end_assistant()
                await transcript.close_open_tools("ended")
            case EntryEnd(discard):
                transcript = self.query_one(Transcript)
                with contextlib.suppress(Exception):
                    if discard:  # the agent never got the message: no turn, so no entry (the text is kept)
                        await uninterrupted(transcript.remove_turn(transcript.latest_turn))
                    else:
                        transcript.end_turn(transcript.latest_turn)  # what follows is not part of the turn
            case TurnOutcome() as outcome:
                self._apply_outcome(outcome)
            case QueueChanged():
                self._show_queue()
                self._refresh_hints()
            case ModeChanged(mode):  # also from another client of the session
                self.query_one(StatusBar).mode = mode
            case ModelChanged(model, window):  # in a daemon the provider is every session's
                status = self.query_one(StatusBar)
                status.model = escape_display(model)
                status.window = window
            case DaemonGone() as gone:
                self._give_back_later()  # how the turn ended is not known
                self.run_worker(self._daemon_gone(gone), group="daemon-gone", exclusive=True, exit_on_error=False)
            case TurnUndone(client) if client != self.port.client_id:  # its own undo already redrew this client
                transcript = self.query_one(Transcript)
                await transcript.remove_last_turn()
                self.query_one(StatusBar).used = self.port.estimate()
                await transcript.add_notice("info", "the last turn was undone in another client")
            case Reconnected(snapshot):
                # A redraw means the end was missed, also when another turn runs by now, and it may have been a bad one.
                if snapshot is not None or not self.port.queueing:
                    self._give_back_later()
                if snapshot is not None:  # the gap was too old to replay (or the daemon started over)
                    await self._close_stale_dialogs()
                    await self._show_snapshot(snapshot)
                await self.query_one(Transcript).add_notice("info", "reconnected to the agent daemon")
                if snapshot is not None and isinstance(self.port, RemotePort):  # maybe another daemon: its commands may differ
                    self.run_worker(self._load_daemon_commands(self.port), group="commands", exclusive=True, exit_on_error=False)
                for ask in self.port.pending_asks():  # still open: shown again (one already shown is skipped)
                    self._on_ask(ask)
            case AskResolved(ask_id, by, _):
                screen = self._ask_screens.pop(ask_id, None)
                if screen is not None:
                    await self._close_dialog(screen)
                    if by and by != self.port.client_id:  # answered in another client of the same session
                        await self.query_one(Transcript).add_notice("info", "answered in another client")
            case _:
                await self._on_agent_event(event)  # ty: ignore[invalid-argument-type]

    def _on_ask(self, event: AskEvent) -> None:
        """An approval for the user: the dialog opens over whatever is shown, and its choice answers the ask. Esc denies
        and interrupts the turn."""
        request = event.request
        if event.ask_id in self._ask_screens:  # already shown (it was in the snapshot and in the stream)
            return
        if isinstance(request, ApplyRequest):
            self._on_apply_ask(event.ask_id, request)
            return
        if not isinstance(request, ApprovalRequest):
            if self.shared:  # the daemon's launch trust prompts; in-process they are asked by `_ask_trust`
                self._on_trust_ask(event.ask_id, request)
            return
        if self._shutting_down:  # the screens are going away: no dialog, and the ask must not wait for one
            if not self.shared:  # in a daemon another client (or the next one) answers it
                self.port.answer(event.ask_id, Decision(Choice.DENY, "shutting down"))
            return
        screen = ApprovalScreen(request)
        self.guard_keys()  # before the dialog is shown: keys typed from now on are not meant for it
        self._ask_screens[event.ask_id] = screen
        self.push_screen(screen, callback=functools.partial(self._approval_answered, event.ask_id))
        self._attention("approval")

    def _on_apply_ask(self, ask_id: str, request: ApplyRequest) -> None:
        """Which `tasks` jobs to apply. Nothing is ticked, Esc is Skip (it does not interrupt the turn: the model
        just hears that nothing was applied), and keys typed as the dialog opens are ignored for a moment."""
        if self._shutting_down:
            if not self.shared:
                self.port.answer(ask_id, ApplyDecision(()))
            return
        screen = ApplyTasksScreen(request)
        self._keys_ignored_until = time.monotonic() + KEY_GUARD
        self._ask_screens[ask_id] = screen
        self.push_screen(screen, callback=functools.partial(self._apply_answered, ask_id))
        self._attention("choice")

    def _apply_answered(self, ask_id: str, chosen: tuple[str, ...] | None) -> None:
        if self._ask_screens.pop(ask_id, None) is None:
            return  # withdrawn (the turn was cancelled) or answered in another client
        self._answered(ask_id, self.port.answer(ask_id, ApplyDecision(chosen or ())))

    async def _ask_user(self, question: Question) -> str | None:
        """The dialog for one `ask_user` call. It runs in the host's turn task, so the screen is pushed by a message
        handler; a cancelled turn closes a dialog still open."""
        answer: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        screen = QuestionScreen(question)
        # While the app quits nobody answers: no result, not even a skip. The close cancels the turn and this wait.
        if not self._shutting_down and not self.post_message(self.QuestionAsked(screen, answer)):
            return None
        try:
            return await answer
        finally:
            if not self._shutting_down and screen in self.screen_stack:
                await self._close_dialog(screen)

    def on_agent_app_question_asked(self, message: QuestionAsked) -> None:
        answer = message.answer
        if answer.done() or self._shutting_down:  # cancelled before the dialog was shown, or quitting (see `_ask_user`)
            return

        def answered(text: str | None) -> None:
            if not answer.done():
                answer.set_result(text)

        self._keys_ignored_until = time.monotonic() + KEY_GUARD  # keys typed for the chat must not answer it
        self.push_screen(message.screen, callback=answered)
        self._attention("question")

    async def _close_stale_dialogs(self) -> None:
        """Close the ask dialogs whose ask the daemon no longer has (answered or withdrawn while this client was away,
        or of the session it left)."""
        pending = {ask.ask_id for ask in self.port.pending_asks()}
        for ask_id in [a for a in self._ask_screens if a not in pending]:
            screen = self._ask_screens.pop(ask_id)
            await self._close_dialog(screen)

    def _on_trust_ask(self, ask_id: str, ask: TrustAsk) -> None:
        """One of the daemon's trust prompts (its texts are built there); only a yes trusts. A stray key is ignored for
        a moment, as for the in-process prompts."""
        if self._shutting_down:
            return  # left open in the daemon: another client (or the next one) answers it
        screen = PermissionTrustScreen(ask=ask)
        self._keys_ignored_until = time.monotonic() + KEY_GUARD
        self._ask_screens[ask_id] = screen
        self.push_screen(screen, callback=functools.partial(self._trust_answered, ask_id))
        self._attention("trust")

    def _trust_answered(self, ask_id: str, trusted: bool | None) -> None:
        if self._ask_screens.pop(ask_id, None) is None:
            return  # answered in another client meanwhile
        self._answered(ask_id, self.port.answer(ask_id, bool(trusted)))

    def _approval_answered(self, ask_id: str, result: Decision | None) -> None:
        if self._ask_screens.pop(ask_id, None) is None:
            return  # the ask was withdrawn (its turn was cancelled) and the dialog closed for it: nothing to answer
        if result is None:  # Escape: deny, and stop the turn
            self.interrupt_turn()  # the cancel lands at once, so the answer below only counts if nothing was cancelled
            self._answered(ask_id, self.port.answer(ask_id, Decision(Choice.DENY, "interrupted")))
            return
        self._answered(ask_id, self.port.answer(ask_id, result))

    def _answered(self, ask_id: str, result: AnswerResult) -> None:
        """What the host said to an answer: a refused one is said, and an ask still open gets its dialog again."""
        if result in ("ok", "already_answered"):
            return
        self.call_later(self._report_answer, result)
        if result == "invalid":
            for event in self.port.pending_asks():
                if event.ask_id == ask_id:
                    self._on_ask(event)

    async def _report_answer(self, result: str) -> None:
        with contextlib.suppress(NoMatches):
            await self.query_one(Transcript).add_notice("warn", f"could not answer the approval ({result})")

    async def _close_dialog(self, screen: ApprovalScreen | ApplyTasksScreen | DiscardTasksScreen | PermissionTrustScreen | QuestionScreen) -> None:
        """Take a withdrawn dialog off the stack even when another screen sits above it."""
        try:
            while screen in (stack := self.screen_stack) and len(stack) > 1:
                if self.screen is screen:
                    screen.dismiss(None)
                else:
                    self.pop_screen()
        except Exception as exc:  # report it: a dialog that cannot be closed must not fail silently
            with contextlib.suppress(Exception):
                await self.query_one(Transcript).add_notice("error", f"Could not close the dialog: {exc}")
        if screen in self.screen_stack:
            with contextlib.suppress(Exception):
                await self.query_one(Transcript).add_notice("error", "The dialog is still open")

    async def _finish_turn(self, events: asyncio.Queue[AgentEvent | None], consumer: asyncio.Task[None]) -> None:
        events.put_nowait(None)
        await consumer
        if self._shutting_down:
            return
        transcript = self.query_one(Transcript)
        await transcript.end_assistant()
        await transcript.close_open_tools("ended")

    async def _consume(self, events: asyncio.Queue[AgentEvent | None]) -> None:
        while (event := await events.get()) is not None:
            if self._shutting_down:
                continue  # shutting down: drain the queue without touching the torn-down widgets
            try:
                await self._on_agent_event(event)
            except Exception as exc:  # one bad event must not drop the ones behind it
                with contextlib.suppress(Exception):
                    await self.query_one(Transcript).add_notice("error", f"Display error: {exc}")

    def _show_cost(self) -> None:
        """The session's cost so far in the status bar. A `--shared` client isn't told it."""
        if self.shared:
            return
        cost = self.agent.usage.cost
        self.query_one(StatusBar).cost = short_cost(cost) if cost is not None else ""

    async def _on_agent_event(self, event: AgentEvent) -> None:
        transcript = self.query_one(Transcript)
        status = self.query_one(StatusBar)
        # A model call of the agent or of a subagent may have ended: a finished one, a summary, a broken attempt (its
        # notice) or a stopped one (the turn's end). Not on every event: text comes in hundreds of pieces.
        ended = event.event if isinstance(event, TaskProgress) else event
        if isinstance(ended, UsageUpdate | Compacting | Notice | TurnEnded):
            self._show_cost()
        match event:
            case AssistantText(delta):
                if self._finished_since_toggle:  # text after a tool result: a new request has started
                    status.pending_mode = False
                status.add_reply_chars(len(delta))
                await transcript.write_assistant(delta)
            case Phase() as phase:
                status.set_phase(phase)
            case ToolStarted(call_id, label, task):
                await transcript.add_tool(call_id, label, task=task)
            case ToolFinished(call_id, result, preview, applied):
                self._finished_since_toggle = True
                if call_id == self._progress_call:
                    status.progress, self._progress_call = "", None
                if (entry := transcript.tool(call_id)) is not None:
                    await entry.finish(result, preview, applied)
            case Notice(level, text):
                await transcript.add_notice(level, text)
            case TaskProgress(call_id, inner):
                # The child's context size and compaction are not the parent's: the status bar keeps the parent's.
                entry = transcript.tool(call_id)  # None: the block is gone (undone, cleared); its progress is dropped
                match inner:
                    case ToolStarted(child_id, label) if entry is not None:
                        await entry.add_child(child_id, label)
                    case ToolFinished(child_id, result, _, _) if entry is not None:
                        await entry.finish_child(child_id, result)
                    case ToolProgress(text) if entry is not None and not entry.finished:
                        status.progress, self._progress_call = text, call_id  # shown in the status bar
                    case Notice("warn" | "info" as level, text):  # an error ends the call: its result shows it
                        await transcript.add_notice(level, f"task: {text}")
            case TodosChanged(items):
                self.query_one(TodoPanel).show(items)
            case Compacting(active):
                status.compacting = active
            case UsageUpdate(used, window, estimated, _, completion_tokens):
                status.used = used
                status.window = window
                status.estimated = estimated
                if not estimated and completion_tokens:
                    status.set_reply_tokens(completion_tokens)
            case TurnEnded(turn_status):
                started, self._turn_started = self._turn_started, None
                if turn_status != "interrupted" and started is not None and self._clock() - started >= NOTIFY_AFTER:
                    self._attention("failed" if turn_status == "error" else "done")
                status.clear_phase()
                self._reindex()
                status.pending_mode = False
                await transcript.end_assistant()
                await transcript.close_open_tools(turn_status.replace("_", " "))
                if turn_status == "interrupted":
                    await transcript.add_notice("info", "interrupted", icon="⏹")


def _chip_label(path: Path) -> str:
    """`clipboard (PNG, 214 KB)` for a pasted file (its first bytes decide the format)."""
    size = path.stat().st_size
    with path.open("rb") as f:
        fmt = sniff(f.read(12)) or "png"
    return f"clipboard ({fmt.upper()}, {size_text(size)})"


def _identity(path: Path) -> tuple[int, int, int, int]:
    """What a pasted file was when it was added: a replaced or rewritten file differs."""
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _label_and_identity(path: Path) -> tuple[str, tuple[int, int, int, int]]:
    return _chip_label(path), _identity(path)


def _unlink(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def _read_pasted(path: Path) -> Image | None:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        return read_image_fd(fd, "clipboard")
    finally:
        os.close(fd)
