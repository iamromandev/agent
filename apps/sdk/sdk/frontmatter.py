"""The `---` front matter of a prompt file (commands, skills, agents, memories): no YAML."""

from __future__ import annotations


def front_matter(text: str) -> tuple[dict[str, str] | None, str]:
    """`(keys, body)`: the `name:`, `description:`, `tools:` and `model:` lines of a leading `---` block. `None` keys when there is no block.

    Raises `ValueError` when the block is opened and never closed.
    """
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").split("\n")
    if lines[0].rstrip() != "---":
        return None, "\n".join(lines)
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].rstrip() == "---")
    except StopIteration:
        raise ValueError("front matter is not closed") from None
    keys: dict[str, str] = {}
    for line in lines[1:end]:
        for key in ("name", "description", "tools", "model"):
            if line.startswith(f"{key}:"):
                keys[key] = line[len(key) + 1 :].strip()
    return keys, "\n".join(lines[end + 1 :])
