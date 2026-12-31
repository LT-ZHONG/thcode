"""The agent tool-calling loop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .client import GatewayError, StreamResult, TokenHubClient, Usage
from .config import Config
from .context import assistant_message_with_tool_calls, shrink_tool_outputs, tool_message
from .images import build_user_content
from .instructions import load_instructions, render_instructions
from .sessions import SessionStore, new_session_id
from .tools import ToolExecutor, openai_tools

SYSTEM_PROMPT = """你是一个运行在用户终端里的编程助手 (thcode)。

工作目录: {workspace}

你可以使用以下工具来读取、修改代码并执行命令：
- read_file: 读取文件（带行号）
- write_file: 新建或覆盖文件
- replace_in_file: 精确替换文件中的一段文本
- search_files: 搜索代码
- run_shell: 在 workspace 内执行 shell 命令

规则：
1. 修改文件前先用 read_file 确认内容；替换时 old_text 必须唯一匹配。
2. 路径一律相对于工作目录，不要使用绝对路径或 ../ 越界访问。
3. 工具调用参数必须是合法 JSON。若工具返回 ERROR，请阅读错误信息并修正后重试。
4. 回答使用简洁的中文，代码和命令保持原样。完成任务后简述你做了什么。
{instructions_section}{skills_section}
"""


def parse_tool_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    """Parse tool_call arguments with tolerance for gateway quirks.

    Returns ``(args, error)``. On failure ``args`` is empty and ``error`` is a
    human/model readable message.
    """
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return {}, f"无法解析的 arguments 类型：{type(raw).__name__}"
    text = raw.strip()
    # Strip markdown code fences some models wrap arguments in.
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
        text = text.strip()
        if text.startswith("json"):
            text = text[4:].lstrip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {}, (
            f"arguments 不是合法 JSON（{exc.msg} at pos {exc.pos}）。"
            f"请重新以合法 JSON 对象调用工具。收到的原始参数：{raw[:500]}"
        )
    if not isinstance(parsed, dict):
        return {}, f"arguments 必须是 JSON 对象，收到的是 {type(parsed).__name__}。原始参数：{raw[:300]}"
    return parsed, None


SKILLS_SECTION = """
可用技能（skill）：
{skills_catalog}

当任务与某个技能匹配时，先调用 use_skill(name="技能名") 读取完整说明再按步骤执行；
不要凭名字臆测技能内容。
"""


def build_system_prompt(workspace: Any, skills: Any = None, instructions: Any = None) -> str:
    catalog = ""
    if skills:
        catalog = skills.catalog_text()
    section = SKILLS_SECTION.format(skills_catalog=catalog) if catalog else ""
    instructions_section = ""
    if instructions:
        instructions_section = render_instructions(instructions, workspace)
    return SYSTEM_PROMPT.format(
        workspace=workspace, skills_section=section, instructions_section=instructions_section
    )


@dataclass
class Agent:
    config: Config
    client: TokenHubClient
    executor: ToolExecutor
    ui: Any
    messages: list[dict[str, Any]] = field(default_factory=list)
    session_store: SessionStore | None = None
    session_id: str | None = None
    autosave: bool = True
    turn_usage: Usage = field(default_factory=Usage)
    session_usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        if not self.messages:
            self.reset()
        if self.session_store is None:
            self.session_store = SessionStore()
        if not self.session_id:
            self.session_id = new_session_id()
        self._bind_undo()

    def _bind_undo(self) -> None:
        store = self.session_store
        if store is None or not self.session_id:
            return
        self.executor.undo_path = store.undo_path(self.session_id, self.executor.workspace)
        self.executor.undo_stack = []
        self.executor.load_undo()

    def reset(self) -> None:
        self.messages = [
            {
                "role": "system",
                "content": build_system_prompt(
                    self.executor.workspace,
                    getattr(self.executor, "skills", None),
                    load_instructions(self.executor.workspace),
                ),
            }
        ]

    def start_new_session(self) -> None:
        """Reset context and begin a fresh session file (used by /clear)."""
        self.reset()
        self.session_id = new_session_id()
        self.session_usage = Usage()
        self._bind_undo()

    def _record_usage(self, result: StreamResult) -> None:
        if result.usage is None:
            return
        self.turn_usage.add(result.usage)
        self.session_usage.add(result.usage)

    def _report_usage(self) -> None:
        if self.turn_usage.is_empty and self.session_usage.is_empty:
            return
        self.ui.usage(self.turn_usage, self.session_usage)

    def save_session(self) -> None:
        if self.session_store is None or not self.session_id:
            return
        self.session_store.save(
            self.session_id, self.executor.workspace, self.config.model, self.messages
        )

    def load_session(self, session_id: str) -> None:
        assert self.session_store is not None
        meta, messages = self.session_store.load(session_id, self.executor.workspace)
        if not messages:
            raise ValueError(f"会话 {session_id} 没有可恢复的消息")
        # Keep the fresh system prompt (skills/flags may have changed since).
        self.messages = [self.messages[0]] + [m for m in messages if m.get("role") != "system"]
        self.session_id = session_id
        self._bind_undo()
        if meta.get("model"):
            self.config.model = str(meta["model"])

    def _autosave(self) -> None:
        if self.autosave:
            try:
                self.save_session()
            except OSError as exc:
                self.ui.warn(f"会话保存失败：{exc}")

    def _tool_schemas(self) -> list[dict[str, Any]]:
        skills = getattr(self.executor, "skills", None)
        return openai_tools(include_use_skill=bool(skills))

    def set_model(self, model: str) -> None:
        self.config.model = model

    def run_turn(self, user_input: str, images: list[str] | None = None) -> str:
        """Run one user turn, including any tool-calling loop. Returns final text."""
        content = build_user_content(
            user_input,
            images,
            workspace=self.executor.workspace,
            extra_roots=self.executor._skill_roots() if hasattr(self.executor, "_skill_roots") else (),
        )
        self.messages.append({"role": "user", "content": content})
        checkpoint = len(self.messages) - 1
        tools = self._tool_schemas()
        rounds = 0
        final_text = ""
        self.turn_usage = Usage()

        try:
            return self._run_loop(tools)
        except BaseException:
            # Roll back any partial turn (unanswered user message, dangling
            # tool_calls without matching tool results, trailing tool output)
            # so the history stays valid for the next request.
            del self.messages[checkpoint:]
            try:
                self._autosave()
            except Exception:
                pass
            raise

    def _run_loop(self, tools: list[dict[str, Any]]) -> str:
        rounds = 0
        final_text = ""

        while True:
            self.messages = shrink_tool_outputs(
                self.messages,
                budget_chars=self.config.tool_history_budget_chars,
                keep_recent=self.config.keep_recent_tool_results,
            )
            self.ui.begin_stream()
            try:
                result = self.client.stream_chat(
                    model=self.config.model,
                    messages=self.messages,
                    tools=tools,
                    on_text=self.ui.stream_text,
                    on_warning=self.ui.warn,
                    on_retry=self.ui.warn,
                )
            finally:
                self.ui.end_stream()
            self._record_usage(result)

            if not result.tool_calls:
                final_text = result.content
                self.messages.append({"role": "assistant", "content": final_text or ""})
                self._autosave()
                self._report_usage()
                return final_text

            self.messages.append(assistant_message_with_tool_calls(result.content, result.tool_calls))
            if rounds >= self.config.max_tool_rounds:
                note = (
                    f"已达到最大工具调用轮次（{self.config.max_tool_rounds}），停止继续调用工具。"
                )
                self.ui.warn(note)
                for call in result.tool_calls:
                    self.messages.append(
                        tool_message(
                            call.get("id") or "call_0",
                            f"ERROR: {note} 请直接总结当前进展并结束回答。",
                        )
                    )
                # Give the model one final chance to wrap up without tools.
                self.ui.begin_stream()
                try:
                    result = self.client.stream_chat(
                        model=self.config.model,
                        messages=self.messages,
                        tools=None,
                        on_text=self.ui.stream_text,
                        on_warning=self.ui.warn,
                        on_retry=self.ui.warn,
                    )
                finally:
                    self.ui.end_stream()
                self._record_usage(result)
                final_text = result.content
                self.messages.append({"role": "assistant", "content": final_text or ""})
                self._autosave()
                self._report_usage()
                return final_text

            rounds += 1
            self._execute_tool_calls(result)

    def _execute_tool_calls(self, result: StreamResult) -> None:
        for index, call in enumerate(result.tool_calls):
            call_id = call.get("id") or f"call_{index}"
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments")

            self.ui.print()
            args, error = parse_tool_arguments(raw_args)
            if error:
                self.ui.tool_call(name or "<unknown>", {}, "(参数解析失败)")
                self.ui.tool_result(False, error.splitlines()[0])
                self.messages.append(tool_message(call_id, f"ERROR: {error}"))
                continue

            summary = _args_summary(name, args)
            self.ui.tool_call(name, args, summary)
            if not name:
                self.messages.append(tool_message(call_id, "ERROR: 工具调用缺少 function.name。"))
                continue

            detail = _args_detail(name, args)
            if detail:
                self.ui.info(detail)
            outcome = self.executor.execute(name, args)
            self.ui.tool_result(outcome.ok, outcome.summary)
            if outcome.images:
                # Tool results with images use multimodal content blocks.
                blocks: list[dict[str, Any]] = [{"type": "text", "text": outcome.content}]
                blocks.extend(outcome.images)
                self.messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": blocks}
                )
            else:
                self.messages.append(tool_message(call_id, outcome.content))


def _args_summary(name: str, args: dict[str, Any]) -> str:
    if name == "use_skill":
        return str(args.get("name", ""))
    if name in ("read_file", "write_file", "replace_in_file", "search_files") and "path" in args:
        return f"{args.get('path')}"
    if name == "search_files":
        return repr(args.get("pattern"))
    if name == "run_shell":
        cmd = str(args.get("cmd", ""))
        return cmd if len(cmd) <= 100 else cmd[:100] + "…"
    return ""


def _args_detail(name: str, args: dict[str, Any]) -> str:
    if name == "read_file":
        return f"  行 {args.get('start_line') or 1}..{args.get('end_line') or 'end'}"
    if name == "replace_in_file":
        old = str(args.get("old_text", ""))
        return f"  替换：{old[:80]!r}" + ("…" if len(old) > 80 else "")
    if name == "search_files":
        return f"  路径：{args.get('path') or '.'}"
    return ""


__all__ = ["Agent", "GatewayError", "parse_tool_arguments", "SYSTEM_PROMPT", "build_system_prompt"]
