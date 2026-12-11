"""AC20: a 2,000-message, 5 MB session exports in under 2 s in both formats."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from sdk.guardrails.redact import Redactor
from sdk.provider import Message

from engine.export.document import build_document
from engine.export.jsonfmt import render_json
from engine.export.markdown import render_markdown
from engine.session.paths import workspace_dir
from engine.session.recorder import FileRecorder
from engine.session.store import SessionStore


def test_a_large_session_exports_within_two_seconds(tmp_path: Path) -> None:
    # Bug caught: a quadratic loop or a per-character slow path makes a big session take far too long.
    root, workspace = tmp_path / "root", tmp_path / "ws"
    workspace.mkdir()
    directory = workspace_dir(root, workspace)
    directory.mkdir(parents=True)
    rec = FileRecorder(directory, workspace, lambda: datetime(2026, 12, 10, tzinfo=UTC))
    body = ("line of ordinary text, some `code` and symbols #*_ é\n" * 60)[:2500]
    for i in range(2000):
        rec.message(Message("user" if i % 2 == 0 else "assistant", f"{i} {body}"), None)
    store = SessionStore(root, workspace)
    started = time.process_time()  # CPU time: a wall clock counts the other suites of `make test`
    info, timeline, unrecorded = store.timeline(rec.session_id)
    redactor = Redactor({f"SECRET_{n}": f"secret-value-{n:03d}-xyz" for n in range(100)})  # a realistic environment
    document = build_document(info, timeline, unrecorded, lambda t: redactor.redact(t)[0])
    markdown, json_text = render_markdown(document), render_json(document)
    elapsed = time.process_time() - started
    assert len(markdown) > 5_000_000 and len(json_text) > 5_000_000
    assert elapsed < 2.0, elapsed
