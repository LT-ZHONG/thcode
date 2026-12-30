"""Small dependency-free line-diff helper for tool previews."""

from __future__ import annotations

import difflib


def diff_lines(old: str, new: str) -> list[str]:
    """Return unified-diff style lines (without ---/+++ headers)."""
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    return list(
        difflib.unified_diff(old_lines, new_lines, n=2, lineterm="\n", fromfile="", tofile="")
    )


def diff_summary(path: str, old: str, new: str, max_lines: int = 40) -> str:
    """Compact diff preview: header line plus at most ``max_lines`` diff lines."""
    diff = diff_lines(old, new)
    if not diff:
        return f"{path}: 无变化"
    added = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    lines = [f"{path} (+{added}/-{removed})"]
    shown = [line.rstrip("\n") for line in diff if not line.startswith("@@")]
    if len(shown) > max_lines:
        head = shown[: max_lines // 2]
        tail = shown[-(max_lines // 2) :]
        lines.extend(head)
        lines.append(f"... 省略 {len(shown) - max_lines} 行 ...")
        lines.extend(tail)
    else:
        lines.extend(shown)
    return "\n".join(lines)
