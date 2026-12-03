"""The built-in slash commands of the app."""

from __future__ import annotations

# Built-in commands and what `/` suggests for them. Must equal the cases of `AgentApp._command` (a test checks).
BUILTINS: dict[str, str] = {
    "help": "this help",
    "new": "new session",
    "clear": "new session",
    "sessions": "switch session",
    "mcp": "MCP servers and their tools",
    "permissions": "saved permission rules",
    "guardrails": "protected paths, environment filter and redaction",
    "hooks": "configured hooks",
    "lsp": "language servers",
    "plugins": "installed plugins and their tools",
    "format": "formatters that run after write and edit",
    "skills": "loaded skills",
    "memory": "saved memories (/memory delete <name>)",
    "agents": "loaded subagents",
    "compact": "shrink the context",
    "model": "switch model (/model <name>)",
    "init": "write AGENTS.md",
    "undo": "undo the last turn",
    "diff": "show what the last turn changed",
    "usage": "show the session's token totals",
    "images": "image models: status, pull, cancel",
    "workflow": "run a workflow: list, run, resume, cancel",
    "tasks": "kept task copies: list, apply, discard",
    "quit": "exit",
}
