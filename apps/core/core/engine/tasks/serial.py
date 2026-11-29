"""Serial approvals: the dialogs of parallel children are shown one at a time."""

from __future__ import annotations

import asyncio

from core.engine.approval import ApprovalRequest, Approver, Decision


class SerialApprover:
    """Wraps the parent's approver so only one child's ask is open at a time. `asyncio.Lock` wakes its waiters in the
    order they arrived; a cancel while waiting or while asking leaves the lock free for the next one."""

    def __init__(self, inner: Approver) -> None:
        self._inner = inner
        self._lock = asyncio.Lock()

    async def ask(self, request: ApprovalRequest) -> Decision:
        async with self._lock:
            return await self._inner.ask(request)
