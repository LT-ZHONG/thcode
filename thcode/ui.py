"""Terminal UI helpers built on rich (with a plain-text fallback)."""

from __future__ import annotations

import sys
from typing import Iterable

from .diff import diff_summary

try:  # pragma: no cover - rich is a hard dependency, fallback is defensive
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax
except Exception:  # pragma: no cover
    Console = None  # type: ignore


class UI:
    def __init__(self, plain: bool = False) -> None:
        self.plain = plain or Console is None
        if not self.plain:
            self.console = Console()
        self._streaming = False
        self._streamed_chars = 0

    # ---------------------------------------------------------------- output
    def _write(self, text: str) -> None:
        if self.plain:
            sys.stdout.write(text)
            sys.stdout.flush()

    def print(self, text: str = "", style: str | None = None, **kwargs) -> None:
        if self.plain:
            print(text)
            return
        self.console.print(text, style=style, **kwargs)

    def info(self, text: str) -> None:
        self.print(f"[dim]{text}[/dim]" if not self.plain else text)

    def warn(self, text: str) -> None:
        if self._streaming:
            if self.plain:
                sys.stdout.write("\n")
                sys.stdout.flush()
            else:
                self.console.print()
            self._streaming = False
        self.print(f"[yellow]! {text}[/yellow]" if not self.plain else f"! {text}")

    def error(self, text: str) -> None:
        if self.plain:
            print(f"错误：{text}", file=sys.stderr)
        else:
            self.console.print(f"[bold red]错误：[/bold red]{text}", highlight=False)

    # ------------------------------------------------------------- streaming
    @property
    def streamed_chars(self) -> int:
        return self._streamed_chars

    def begin_stream(self) -> None:
        self._streaming = True
        self._streamed_chars = 0

    def stream_text(self, text: str) -> None:
        self._streamed_chars += len(text)
        self._write(text)

    def end_stream(self) -> None:
        if self._streaming:
            self._streaming = False
            if self.plain:
                sys.stdout.write("\n")
                sys.stdout.flush()

    def assistant_message(self, text: str) -> None:
        """Render a completed assistant message, unless it was already streamed."""
        if self._streamed_chars:
            self._streamed_chars = 0
            return
        if self.plain or not text.strip():
            if text:
                print(text)
            return
        self.console.print(Markdown(text), highlight=False)

    # --------------------------------------------------------------- tools
    def tool_call(self, name: str, args: dict, summary: str) -> None:
        label = f"[cyan]{name}[/cyan]" if not self.plain else name
        self.print(f"{label} {summary}" if summary else label, highlight=False)

    def tool_result(self, ok: bool, summary: str) -> None:
        mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
        if self.plain:
            print(("  ok " if ok else "  fail ") + summary)
            return
        self.print(f"  {mark} {summary}", highlight=False)

    def diff(self, path: str, old: str, new: str) -> None:
        if self.plain:
            print(diff_summary(path, old, new))
            return
        self.print(diff_summary(path, old, new), highlight=False)

    def code(self, text: str, language: str = "text") -> None:
        if self.plain:
            print(text)
            return
        self.console.print(Syntax(text, language, theme="ansi_dark", word_wrap=True))

    def usage(self, turn_usage, session_usage=None) -> None:
        """Show per-turn token usage (and optionally the session total)."""
        turn_line = f"本轮 {turn_usage.format()}"
        if session_usage is not None and not session_usage.is_empty:
            turn_line += f" · 会话累计 {session_usage.format()}"
        self.info(turn_line)

    # --------------------------------------------------------------- prompts
    def ask(self, prompt: str, choices: Iterable[str] = ("y", "n", "a")) -> str:
        allowed = "/".join(choices)
        while True:
            try:
                answer = input(f"{prompt} [{allowed}]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return "n"
            if answer in choices:
                return answer
            if answer == "":
                return "n"
            self.warn(f"请输入 {'/'.join(choices)} 之一。")
