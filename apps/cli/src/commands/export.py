"""`agent export`: one saved session of this folder as Markdown or JSON, on stdout or in a file. Everything is
redacted again on the way out; the work is the engine's (`engine.export`), this module only wires the arguments."""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from sdk.text import escape_display

FORMATS = ("md", "json")


def _fail(text: str) -> typer.Exit:
    typer.echo(f"agent export: {escape_display(text)}", err=True)
    return typer.Exit(1)


def export_command(
    prefix: str | None = typer.Argument(None, help="Session id or prefix (at least 6 characters); default: the latest."),
    format_: str = typer.Option("md", "--format", help="md (default) or json."),
    output: Path | None = typer.Option(None, "-o", "--output", help="Write to this file instead of stdout."),
    force: bool = typer.Option(False, "--force", help="Replace an existing output file."),
) -> None:
    """Export a saved session of this folder, redacted, as Markdown or JSON."""
    fmt = format_.strip().lower()
    if fmt not in FORMATS:
        raise typer.BadParameter(f"{format_!r} is not one of: {', '.join(FORMATS)}", param_hint="--format")
    if force and output is None:
        raise typer.BadParameter("--force needs -o", param_hint="--force")

    from engine.config import get_settings
    from engine.export import document
    from engine.export.jsonfmt import render_json
    from engine.export.markdown import render_markdown
    from engine.export.setup import export_guard
    from engine.export.write import ExportWriteError, write_export
    from engine.session import SessionError, SessionStore, sessions_root
    from engine.session.timeline import MessageEntry

    root = Path.cwd()
    store = SessionStore(sessions_root(get_settings().sessions_dir), root)
    try:
        if prefix is not None:
            info = store.find(prefix)
        else:
            latest = store.latest()
            if latest is None:
                raise _fail("no saved session for this folder")
            info = latest
        info, timeline, unrecorded = store.timeline(info.id)
        if not any(isinstance(entry, MessageEntry) for entry in timeline.entries):
            raise _fail(f"session {info.id} has no messages")
        guard = export_guard(root)
        doc = document.build_document(info, timeline, unrecorded, document.guard_redact(guard), str(root.resolve()))
        text = render_json(doc) if fmt == "json" else render_markdown(doc)
        if output is None:
            _stdout(text)
        else:
            path = output.expanduser()
            write_export(path if path.is_absolute() else root / path, text, force=force, is_protected=guard.paths.is_protected)
    except typer.Exit:
        raise
    except SessionError as error:
        raise _fail(str(error)) from None
    except document.RedactionFailed as error:
        raise _fail(str(error)) from None
    except ExportWriteError as error:
        raise _fail(str(error)) from None
    except Exception as error:  # never a traceback: one line, and nothing was written (the file is written last)
        raise _fail(f"{type(error).__name__}: {str(error)[:200]}") from None
    if timeline.skipped:
        n = timeline.skipped
        typer.echo(f"agent export: {n} record{' could' if n == 1 else 's could'} not be read and {'was' if n == 1 else 'were'} left out", err=True)


def _stdout(text: str) -> None:
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write(text.encode("utf-8", "replace"))
        buffer.flush()
    else:
        sys.stdout.write(text)
        sys.stdout.flush()
