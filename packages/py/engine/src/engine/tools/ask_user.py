"""The `ask_user` tool: the model asks the user one question and goes on with the answer."""

from __future__ import annotations

from typing import Any, ClassVar

from sdk.guardrails.setup import REDACTION_FAILED, guard_of
from sdk.text import one_line
from sdk.tools.base import Prepared, Tool, ToolContext, ToolResult

from engine.questions import Question, Questions

MAX_QUESTION = 1000
MAX_OPTION = 200
SHOWN = 200  # of the question and of the answer, in the transcript and in what pruning leaves
DECLINED = "The user declined to answer. Go on with your best judgment."


def _parse(args: dict[str, Any]) -> Question:
    """The question of a call, its texts stripped; a ValueError says what is wrong with it."""
    question = args["question"].strip()
    if not question:
        raise ValueError("the question is empty")
    if len(question) > MAX_QUESTION:
        raise ValueError(f"the question is over {MAX_QUESTION} characters")
    options = args.get("options")
    if options is None:
        return Question(question)
    # `check_args` does not look into arrays, so the types are checked here.
    if not isinstance(options, list) or not all(isinstance(option, str) for option in options):
        raise ValueError('"options" must be a list of strings')
    if not 2 <= len(options) <= 4:
        raise ValueError("give 2 to 4 options, or none")
    options = tuple(option.strip() for option in options)
    if not all(options):
        raise ValueError("an option is empty")
    if len(set(options)) != len(options):
        raise ValueError("an option is repeated")
    if any(len(option) > MAX_OPTION for option in options):
        raise ValueError(f"an option is over {MAX_OPTION} characters")
    return Question(question, options)


class AskUserTool(Tool):
    name: ClassVar[str] = "ask_user"
    description: ClassVar[str] = (
        "Ask the user one question and wait for the answer. Use it only for a decision that you cannot settle "
        "from the request, the code or a sensible default."
    )
    parameters: ClassVar[dict[str, Any]] = {
        "type": "object",
        "properties": {
            "question": {"type": "string", "description": f"The question, up to {MAX_QUESTION} characters."},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": f"Optional: 2 to 4 different answers to pick from, up to {MAX_OPTION} characters each. "
                "The user can also type another one.",
            },
        },
        "required": ["question"],
    }

    def __init__(self, questions: Questions) -> None:
        self.questions = questions

    def label(self, args: dict[str, Any]) -> str:
        return one_line(f"{self.name} {args.get('question', '')}", SHOWN)

    async def prepare(self, args: dict[str, Any], ctx: ToolContext) -> Prepared | ToolResult:
        try:
            question = _parse(args)
        except ValueError as exc:
            return ToolResult(f"{self.name}: {exc}", True, "invalid question")
        # Waited for here, not in `execute`: a cancel ends the wait at once and the loop answers the call.
        answer = await self.questions.ask(question)
        if answer is None:
            return ToolResult(DECLINED, False, "skipped")
        # Redacted here, before the summary is cut: the loop redacts the output only, and a key that straddles the
        # cut would leave its first characters in the transcript, the session file and the pruning stub.
        guard = guard_of(ctx)
        try:
            answer, count = guard.redactor.redact(answer.strip())
        except Exception:  # fail closed, like a tool's output
            return ToolResult(REDACTION_FAILED, True, "redaction failed")
        guard.redactions += count
        return ToolResult(f"The user answered: {answer}", False, one_line(answer, SHOWN))
