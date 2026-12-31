"""Built-in tools: schemas, execution, path boundary, and approval."""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .diff import diff_summary
from .images import ImageError, load_image_block
from .security import PathEscapeError, display_path, resolve_in_workspace
from .skills import SkillRegistry

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "dist",
    "build",
    ".idea",
    ".next",
}

APPROVAL_REQUIRED = {"write_file", "replace_in_file", "run_shell"}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


def _tool_specs(include_use_skill: bool = False) -> list[ToolSpec]:
    specs = [
        ToolSpec(
            name="read_file",
            description=(
                "Read a text file inside the workspace. Returns lines with line numbers. "
                "Optionally specify 1-based start_line and end_line."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace."},
                    "start_line": {"type": "integer", "description": "1-based first line to read."},
                    "end_line": {"type": "integer", "description": "1-based last line to read (inclusive)."},
                },
                "required": ["path"],
            },
        ),
        ToolSpec(
            name="write_file",
            description=(
                "Create a new file or overwrite an existing file inside the workspace "
                "with the given content. A diff preview is shown before writing."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace."},
                    "content": {"type": "string", "description": "Complete new file content."},
                },
                "required": ["path", "content"],
            },
        ),
        ToolSpec(
            name="replace_in_file",
            description=(
                "Replace an exact text snippet in a workspace file. old_text must match "
                "exactly once; include enough surrounding context to make it unique."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace."},
                    "old_text": {"type": "string", "description": "Exact text to find (must be unique)."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        ),
        ToolSpec(
            name="search_files",
            description=(
                "Search files inside the workspace for a regex/substring pattern. "
                "Uses ripgrep when available, otherwise a pure-Python fallback. "
                "Skips .git, node_modules, __pycache__ and similar directories."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Pattern to search for."},
                    "path": {"type": "string", "description": "Directory or file to search (default '.')."},
                },
                "required": ["pattern"],
            },
        ),
        ToolSpec(
            name="run_shell",
            description=(
                "Run a shell command in the workspace directory. Captures stdout/stderr "
                "and exit code. Long output is truncated head+tail."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "cmd": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                },
                "required": ["cmd"],
            },
        ),
    ]
    specs.append(
        ToolSpec(
            name="view_image",
            description=(
                "Load an image file from the workspace and return it to you as a viewable "
                "image (PNG/JPEG/GIF/WEBP/BMP, max 10 MB). Use it to inspect screenshots, "
                "diagrams, UI mockups, or images referenced by the user."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Image file path relative to workspace."},
                },
                "required": ["path"],
            },
        )
    )
    if include_use_skill:
        specs.append(
            ToolSpec(
                name="use_skill",
                description=(
                    "Load the full instructions of a skill (a reusable playbook such as "
                    "'release-notes' or 'code-review'). Call it before following that skill; "
                    "the returned text tells you the steps to perform."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Skill name from the catalog."},
                    },
                    "required": ["name"],
                },
            )
        )
    return specs


def openai_tools(include_use_skill: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in _tool_specs(include_use_skill)
    ]


def truncate_head_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars < 40:
        return text[:max_chars]
    edge = max_chars // 2
    omitted = len(text) - edge * 2
    return (
        text[:edge]
        + f"\n... [中间省略 {omitted} 字符，共 {len(text)} 字符] ...\n"
        + text[-edge:]
    )


@dataclass
class ToolResult:
    ok: bool
    content: str
    summary: str = ""
    images: list[dict[str, Any]] = field(default_factory=list)


class ToolError(Exception):
    pass


class ToolExecutor:
    """Executes built-in tools with workspace boundary checks and approval."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        auto_approve: bool = False,
        approve_fn: Callable[[str, str], str] | None = None,
        max_read_lines: int = 2000,
        max_output_chars: int = 30000,
        skills: SkillRegistry | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.auto_approve = auto_approve
        self.approve_fn = approve_fn
        self.max_read_lines = max_read_lines
        self.max_output_chars = max_output_chars
        self.skills = skills if skills is not None else SkillRegistry()
        self.session_approved: set[str] = set()
        # Undo stack: each entry is a snapshot of a file before it was modified.
        self.undo_stack: list[dict[str, Any]] = []
        self.undo_path: Path | None = None
        self.max_undo_entries: int = 200

    # ------------------------------------------------------------ approval
    def needs_approval(self, name: str) -> bool:
        if name not in APPROVAL_REQUIRED:
            return False
        if self.auto_approve or name in self.session_approved:
            return False
        return True

    def _decide(self, name: str, preview: str) -> bool:
        if not self.needs_approval(name):
            return True
        if self.approve_fn is None:
            return False
        decision = (self.approve_fn(name, preview) or "n").strip().lower()
        if decision in ("y", "yes"):
            return True
        if decision in ("a", "always"):
            self.session_approved.add(name)
            return True
        return False

    # ------------------------------------------------------------ dispatch
    def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        handlers = {
            "read_file": self._read_file,
            "write_file": self._write_file,
            "replace_in_file": self._replace_in_file,
            "search_files": self._search_files,
            "run_shell": self._run_shell,
            "view_image": self._view_image,
        }
        if self.skills:
            handlers["use_skill"] = self._use_skill
        else:
            handlers.pop("use_skill", None)
        handler = handlers.get(name)
        if handler is None:
            return ToolResult(False, f"ERROR: 未知工具 {name!r}。可用工具：{', '.join(handlers)}")
        try:
            return handler(arguments or {})
        except (ToolError, PathEscapeError) as exc:
            return ToolResult(False, f"ERROR: {exc}")
        except OSError as exc:
            return ToolResult(False, f"ERROR: 文件系统错误：{exc}")
        except Exception as exc:  # keep the agent loop alive
            return ToolResult(False, f"ERROR: 工具执行异常：{type(exc).__name__}: {exc}")

    def _resolve(self, path: Any, extra_roots: tuple[Path, ...] = ()) -> Path:
        if not isinstance(path, str) or not path.strip():
            raise ToolError("缺少有效的 path 参数")
        return resolve_in_workspace(path, self.workspace, extra_roots=extra_roots)

    def _skill_roots(self) -> tuple[Path, ...]:
        return tuple(skill.root for skill in self.skills.skills.values())

    # --------------------------------------------------------------- tools
    def _read_file(self, args: dict[str, Any]) -> ToolResult:
        path = self._resolve(args.get("path"), extra_roots=self._skill_roots())
        if not path.exists():
            raise ToolError(f"文件不存在：{display_path(path, self.workspace)}")
        if path.is_dir():
            raise ToolError(f"路径是目录：{display_path(path, self.workspace)}")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise ToolError(f"无法读取文件：{exc}") from exc
        lines = text.splitlines()
        total = len(lines)
        start = args.get("start_line")
        end = args.get("end_line")
        start = 1 if start is None else max(1, int(start))
        end = total if end is None else min(total, int(end))
        limit = self.max_read_lines
        truncated_note = ""
        if end - start + 1 > limit:
            end = start + limit - 1
            truncated_note = (
                f"\n... [输出已截断至 {limit} 行，请用 start_line/end_line 继续读取至第 {total} 行]"
            )
        numbered = [f"{i:6d}\t{lines[i - 1]}" for i in range(start, min(end, total) + 1)]
        if not numbered:
            body = f"(空文件或范围无效；共 {total} 行)"
        else:
            body = "\n".join(numbered) + truncated_note
        summary = f"{display_path(path, self.workspace)} 第 {start}-{end} 行 / 共 {total} 行"
        return ToolResult(True, body, summary)

    def _write_file(self, args: dict[str, Any]) -> ToolResult:
        path = self._resolve(args.get("path"))
        content = args.get("content")
        if not isinstance(content, str):
            raise ToolError("缺少 content 参数（应为字符串）")
        old = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        preview = diff_summary(display_path(path, self.workspace), old, content)
        if not self._decide("write_file", preview):
            return ToolResult(False, "用户拒绝了写入操作。", "已拒绝")
        self._record_undo(path, "write_file")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        summary = f"已写入 {display_path(path, self.workspace)}（{len(content.splitlines())} 行，{len(content.encode('utf-8'))} 字节）"
        return ToolResult(True, summary + "\n" + preview, summary)

    def _replace_in_file(self, args: dict[str, Any]) -> ToolResult:
        path = self._resolve(args.get("path"))
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        if not isinstance(old_text, str) or old_text == "":
            raise ToolError("缺少非空的 old_text 参数")
        if not isinstance(new_text, str):
            raise ToolError("缺少 new_text 参数（应为字符串）")
        if not path.is_file():
            raise ToolError(f"文件不存在：{display_path(path, self.workspace)}")
        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_text)
        if count == 0:
            raise ToolError("未找到 old_text；请先读取文件确认精确内容（包括缩进和空白）。")
        if count > 1:
            raise ToolError(f"old_text 匹配到 {count} 处；请提供更多上下文使其唯一。")
        new_content = text.replace(old_text, new_text, 1)
        preview = diff_summary(display_path(path, self.workspace), text, new_content)
        if not self._decide("replace_in_file", preview):
            return ToolResult(False, "用户拒绝了替换操作。", "已拒绝")
        self._record_undo(path, "replace_in_file")
        path.write_text(new_content, encoding="utf-8")
        summary = f"已替换 {display_path(path, self.workspace)}"
        return ToolResult(True, summary + "\n" + preview, summary)

    # ---------------------------------------------------------------- undo
    def _record_undo(self, path: Path, tool: str) -> None:
        """Snapshot ``path`` before modification so /undo can restore it."""
        rel = display_path(path, self.workspace)
        existed = path.is_file()
        content = path.read_text(encoding="utf-8", errors="replace") if existed else ""
        entry = {
            "path": rel,
            "tool": tool,
            "existed": existed,
            "content": content,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.undo_stack.append(entry)
        if len(self.undo_stack) > self.max_undo_entries:
            del self.undo_stack[: len(self.undo_stack) - self.max_undo_entries]
        self._save_undo()

    def _save_undo(self) -> None:
        if self.undo_path is None:
            return
        try:
            self.undo_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.undo_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.undo_stack, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.undo_path)
        except OSError:
            pass

    def load_undo(self) -> None:
        if self.undo_path is None or not self.undo_path.is_file():
            return
        try:
            data = json.loads(self.undo_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(data, list):
            self.undo_stack = [e for e in data if isinstance(e, dict) and "path" in e]

    def undo(self) -> ToolResult:
        """Restore the file from the most recent snapshot."""
        if not self.undo_stack:
            return ToolResult(False, "没有可撤销的修改。", "无可撤销")
        entry = self.undo_stack.pop()
        rel = str(entry.get("path", ""))
        tool = entry.get("tool", "修改")
        try:
            path = self._resolve(rel)
        except (ToolError, PathEscapeError) as exc:
            self.undo_stack.append(entry)
            return ToolResult(False, f"ERROR: {exc}", "已拒绝")
        if entry.get("existed"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(entry.get("content", "")), encoding="utf-8")
            message = f"已撤销 {tool}：{rel} 已恢复为修改前内容"
        else:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            message = f"已撤销 {tool}：{rel}（该文件为新建，已删除）"
        self._save_undo()
        return ToolResult(True, message, f"已撤销 {rel}")

    def undo_describe(self) -> str:
        if not self.undo_stack:
            return "没有可撤销的修改。"
        lines = [f"可撤销的修改（{len(self.undo_stack)}，最近在前）："]
        for entry in reversed(self.undo_stack[-10:]):
            lines.append(
                f"  [{entry.get('timestamp', '')}] {entry.get('tool', '')}  {entry.get('path', '')}"
            )
        return "\n".join(lines)

    def _search_files(self, args: dict[str, Any]) -> ToolResult:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or pattern == "":
            raise ToolError("缺少非空的 pattern 参数")
        target = self._resolve(args.get("path") or ".")
        rg = shutil.which("rg")
        if rg:
            output, error, ok = self._search_rg(rg, pattern, target)
            if ok:
                return ToolResult(True, output, self._search_summary(pattern, output))
            # Invalid regex or rg failure: fall back to Python search.
        output = self._search_python(pattern, target)
        return ToolResult(True, output, self._search_summary(pattern, output))

    def _search_summary(self, pattern: str, output: str) -> str:
        count = len(output.splitlines()) if output else 0
        return f"搜索 {pattern!r}：{count} 条结果"

    def _search_rg(self, rg: str, pattern: str, target: Path) -> tuple[str, str, bool]:
        cmd = [rg, "--line-number", "--no-heading", "--color=never", "--max-count=200"]
        for ignored in sorted(IGNORED_DIRS):
            cmd += ["--glob", f"!{ignored}/**"]
            cmd += ["--glob", f"!**/{ignored}/**"]
        cmd += ["--regexp", pattern, str(target)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return "", "", False
        if proc.returncode == 0:
            lines = self._relativize(proc.stdout.splitlines())
            return truncate_head_tail("\n".join(lines), self.max_output_chars), "", True
        if proc.returncode == 1:
            return "(无匹配结果)", "", True
        return "", proc.stderr, False

    def _relativize(self, lines: list[str]) -> list[str]:
        root = str(self.workspace) + os.sep
        return [line.replace(root, "") for line in lines]

    def _search_python(self, pattern: str, target: Path) -> str:
        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))
        matches: list[str] = []
        files: list[Path] = []
        if target.is_file():
            files = [target]
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
                for filename in filenames:
                    files.append(Path(dirpath) / filename)
        max_matches = 200
        for file_path in sorted(files):
            try:
                if file_path.stat().st_size > 2_000_000:
                    continue
                data = file_path.read_bytes()
                if b"\0" in data[:1024]:
                    continue
                text = data.decode("utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    rel = display_path(file_path, self.workspace)
                    matches.append(f"{rel}:{lineno}:{line.strip()[:300]}")
                    if len(matches) >= max_matches:
                        matches.append(f"... [结果过多，已限制为 {max_matches} 条] ...")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else "(无匹配结果)"

    def _run_shell(self, args: dict[str, Any]) -> ToolResult:
        cmd = args.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            raise ToolError("缺少非空的 cmd 参数")
        timeout = args.get("timeout", 60)
        try:
            timeout = float(timeout)
        except (TypeError, ValueError):
            timeout = 60.0
        timeout = max(1.0, min(timeout, 600.0))
        if not self._decide("run_shell", f"$ {cmd}\n(cwd: {self.workspace}, timeout: {timeout:g}s)"):
            return ToolResult(False, "用户拒绝了该 shell 命令。", "已拒绝")

        # Start the command in its own process group so that Ctrl-C in the
        # terminal does not kill thcode itself; we forward the interrupt to the
        # whole group instead, then return a normal "interrupted" tool result.
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.workspace,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            self._terminate_process_group(proc)
            stdout, stderr = self._collect_after_kill(proc)
            body = (
                f"命令超时（{timeout:g}s），已被终止。\nstdout:\n"
                f"{truncate_head_tail(stdout, self.max_output_chars)}\n"
                f"stderr:\n{truncate_head_tail(stderr, self.max_output_chars)}"
            )
            return ToolResult(False, body, f"超时 ({timeout:g}s)")
        except KeyboardInterrupt:
            self._terminate_process_group(proc)
            stdout, stderr = self._collect_after_kill(proc)
            body = (
                f"命令被用户中断（Ctrl-C），子进程已被终止。\nstdout:\n"
                f"{truncate_head_tail(stdout, self.max_output_chars)}\n"
                f"stderr:\n{truncate_head_tail(stderr, self.max_output_chars)}"
            )
            return ToolResult(False, body, "被用户中断")

        body = (
            f"exit_code: {proc.returncode}\n"
            f"stdout:\n{truncate_head_tail(stdout, self.max_output_chars)}\n"
            f"stderr:\n{truncate_head_tail(stderr, self.max_output_chars)}"
        )
        ok = proc.returncode == 0
        summary = f"exit_code={proc.returncode}"
        return ToolResult(ok, body, summary)

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen) -> None:
        """SIGTERM then SIGKILL the child's whole process group."""
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass

    @staticmethod
    def _collect_after_kill(proc: subprocess.Popen) -> tuple[str, str]:
        try:
            stdout, stderr = proc.communicate(timeout=2)
        except Exception:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            stdout, stderr = "", ""
        return stdout or "", stderr or ""

    def _use_skill(self, args: dict[str, Any]) -> ToolResult:
        name = args.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ToolError("缺少非空的 name 参数")
        skill = self.skills.get(name)
        if skill is None:
            available = "、".join(self.skills.names()) or "（当前没有可用技能）"
            raise ToolError(f"未找到技能 {name!r}。可用技能：{available}")
        header = (
            f"技能：{skill.name}\n"
            f"描述：{skill.description or '(无)'}\n"
            f"来源：{skill.source}\n"
            f"技能目录：{skill.root}\n"
            "（该技能若有 scripts/、references/ 等附带文件，可直接用 read_file 读取该目录下的文件，"
            "或用 run_shell 运行其中的脚本）\n\n"
        )
        body = truncate_head_tail(skill.body, self.max_output_chars)
        return ToolResult(True, header + body, f"已加载技能 {skill.name}")

    def _view_image(self, args: dict[str, Any]) -> ToolResult:
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            raise ToolError("缺少有效的 path 参数")
        try:
            block = load_image_block(path, workspace=self.workspace)
        except ImageError as exc:
            raise ToolError(str(exc)) from exc
        resolved = resolve_in_workspace(path, self.workspace)
        size_kb = max(1, resolved.stat().st_size // 1024)
        summary = f"已加载图片 {display_path(resolved, self.workspace)}（{size_kb} KB）"
        return ToolResult(
            True,
            f"图片 {display_path(resolved, self.workspace)} 已随本条工具结果提供，请直接查看。",
            summary,
            images=[block],
        )
