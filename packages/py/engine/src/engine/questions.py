"""The question the model puts to the user mid-turn, and who answers it."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Question:
    question: str
    options: tuple[str, ...] = ()


class Questions:
    """In process only: the app sets `handler`; a run with no handler answers as a skip."""

    handler: Callable[[Question], Awaitable[str | None]] | None = None

    async def ask(self, question: Question) -> str | None:
        """The answer, or None when the user skipped the question or nobody is there to ask."""
        if self.handler is None:
            return None
        return await self.handler(question)
