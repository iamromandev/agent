"""The built-in slash commands of the app."""

from __future__ import annotations

# Built-in commands and what `/` suggests for them. Must equal the cases of `AgentApp._command` (a test checks).
BUILTINS: dict[str, str] = {
    "help": "this help",
    "new": "new session",
    "clear": "new session",
    "copy": "copy the last reply",
    "queue": "send a message after this turn (/queue <text>), or take the waiting ones back",
    "sessions": "switch session",
    "rename": "name this session (/rename <title>)",
    "fork": "fork this session into a new one",
    "mcp": "MCP servers and their tools",
    "permissions": "saved permission rules",
    "guardrails": "protected paths, environment filter and redaction",
    "hooks": "configured hooks",
    "lsp": "language servers and their state",
    "memory": "saved memories (/memory delete <name>)",
    "providers": "configured and connected model providers",
    "connect": "set up a hosted model: OpenRouter, OpenAI, LM Studio or your own server",
    "disconnect": "remove a connected provider and its key (/disconnect <name>)",
    "skills": "loaded skills",
    "agents": "loaded subagents",
    "compact": "shrink the context",
    "model": "switch model (/model <name>)",
    "theme": "pick a theme (/theme <name>)",
    "keys": "show the key bindings",
    "editor": "edit the prompt in $EDITOR (/editor [text])",
    "init": "write AGENTS.md",
    "undo": "undo the last turn",
    "redo": "bring back the turn /undo took (this run only)",
    "diff": "show what the last turn changed",
    "usage": "show the session's token totals",
    "export": "export this session as Markdown or JSON (/export [md|json] [path])",
    "tasks": "kept task copies: list, apply, discard",
    "quit": "exit",
}
