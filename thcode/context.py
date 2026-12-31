"""Conversation history and tool-output budget management."""

from __future__ import annotations

import json
from typing import Any

TRUNCATION_MARKER = "[thcode: 较早的工具输出已截断]"


def _content_chars(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    total += len(block.get("text") or "")
                elif block.get("type") == "image_url":
                    total += len(str((block.get("image_url") or {}).get("url") or ""))
        return total
    return 0


def _tool_content_len(message: dict[str, Any]) -> int:
    return _content_chars(message.get("content"))


def shrink_tool_outputs(
    messages: list[dict[str, Any]],
    budget_chars: int = 60000,
    keep_recent: int = 4,
    per_message_limit: int = 8000,
) -> list[dict[str, Any]]:
    """Trim older ``role: tool`` outputs in place-copy when total size is over budget.

    The most recent ``keep_recent`` tool results are left untouched so the model
    can still reason about what it just did. Older ones keep only a short head.
    """
    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    protected = set(tool_indices[-keep_recent:]) if keep_recent > 0 else set()

    def total() -> int:
        return sum(_tool_content_len(m) for m in messages)

    if total() <= budget_chars:
        return messages

    result = list(messages)
    for idx in tool_indices:
        if idx in protected:
            continue
        message = dict(result[idx])
        content = message.get("content")
        if isinstance(content, list):
            # Image-bearing tool results: replace image blocks with a short note.
            image_count = sum(
                1 for b in content if isinstance(b, dict) and b.get("type") == "image_url"
            )
            text = " ".join(
                (b.get("text") or "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
            message["content"] = (
                f"{text[:800]}\n... {TRUNCATION_MARKER} (移除 {image_count} 张图片) ..."
            )
            result[idx] = message
            if total_of(result) <= budget_chars:
                break
            continue
        if not isinstance(content, str) or len(content) <= 1200:
            continue
        head = content[:800]
        message["content"] = (
            f"{head}\n... {TRUNCATION_MARKER} (原始 {len(content)} 字符) ..."
        )
        result[idx] = message
        if total_of(result) <= budget_chars:
            break
    return result


def total_of(messages: list[dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += _content_chars(message.get("content"))
        for call in message.get("tool_calls") or []:
            try:
                total += len(call.get("function", {}).get("arguments") or "")
            except AttributeError:
                continue
    return total


def assistant_message_with_tool_calls(content: str | None, tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content or "",
        "tool_calls": [
            {
                "id": call.get("id") or f"call_{i}",
                "type": call.get("type") or "function",
                "function": {
                    "name": call.get("function", {}).get("name") or "",
                    "arguments": call.get("function", {}).get("arguments") or "",
                },
            }
            for i, call in enumerate(tool_calls)
        ],
    }


def tool_message(tool_call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": tool_call_id, "content": content}


def dumps_args(args: Any) -> str:
    return json.dumps(args, ensure_ascii=False, default=str)
