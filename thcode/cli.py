"""Command line entry point: REPL, one-shot exec, and gateway doctor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .agent import Agent, SYSTEM_PROMPT
from .client import GatewayError, TokenHubClient
from .config import Config, DEFAULT_CONFIG_PATH, load_config
from .skills import SkillRegistry
from .tools import ToolExecutor
from .ui import UI

HELP_TEXT = """\
可用命令：
  /help            显示帮助
  /clear           清空会话上下文
  /model [name]    查看或切换模型（例：/model openai/gpt-6.2-sol）
  /skills          列出可用技能（skill）
  /image <path>    为下一条消息附加图片（可多次使用；清除用 /image clear）
  /exit, /quit     退出（也可 Ctrl-D）

输入多行：Alt+Enter 换行，Enter 提交；行尾输入 \\ 再回车也可换行。
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thcode",
        description="终端 AI 编程助手（原生兼容私有 TokenHub 网关）",
    )
    parser.add_argument("--version", action="version", version=f"thcode {__version__}")
    parser.add_argument("--model", help="覆盖本次会话使用的模型")
    parser.add_argument("--base-url", help="覆盖网关 BASE_URL（默认 https://tokenhub.susu-ai.xyz/v1）")
    parser.add_argument("--auto-approve", action="store_true", help="跳过写文件/执行命令的人工确认")
    parser.add_argument("-C", "--workspace", default=".", help="工作目录（默认当前目录）")
    parser.add_argument("--plain", action="store_true", help="纯文本输出（无颜色/Markdown 渲染）")
    parser.add_argument("--max-rounds", type=int, help="连续工具调用最大轮次（默认 15）")
    parser.add_argument("--config", help=f"配置文件路径（默认 {DEFAULT_CONFIG_PATH}）")
    parser.add_argument(
        "--image",
        action="append",
        metavar="PATH",
        help="随本次任务附带一张图片（可重复；PNG/JPEG/GIF/WEBP/BMP）",
    )

    sub = parser.add_subparsers(dest="command")
    exec_p = sub.add_parser("exec", help="非交互执行单个任务")
    exec_p.add_argument("task", help="任务描述")
    sub.add_parser("doctor", help="检查配置并测试网关连通性")
    return parser


def _make_config(args: argparse.Namespace) -> Config:
    config = load_config(Path(args.config) if args.config else None)
    if args.model:
        config.model = args.model
    if args.base_url:
        config.base_url = args.base_url
    if args.auto_approve:
        config.auto_approve = True
    if args.max_rounds:
        config.max_tool_rounds = args.max_rounds
    return config


def _require_credentials(config: Config, ui: UI) -> bool:
    missing = []
    if not config.api_key:
        missing.append("TOKENHUB_API_KEY (Authorization: Bearer)")
    if not config.proxy_token:
        missing.append("TOKENHUB_PROXY_TOKEN (X-Proxy-Token)")
    if missing:
        ui.error(
            "缺少凭据：" + "、".join(missing) + "。请设置环境变量或写入 ~/.thcode/config.toml。"
        )
        return False
    return True


def _make_agent(config: Config, workspace: Path, ui: UI, approve_fn) -> Agent:
    client = TokenHubClient(
        base_url=config.base_url,
        api_key=config.api_key,
        proxy_token=config.proxy_token,
        timeout=config.request_timeout,
    )
    skills = SkillRegistry.default(workspace)
    executor = ToolExecutor(
        workspace,
        auto_approve=config.auto_approve,
        approve_fn=approve_fn,
        max_read_lines=config.max_read_lines,
        max_output_chars=config.max_tool_output_chars,
        skills=skills,
    )
    return Agent(config=config, client=client, executor=executor, ui=ui)


def _approve_prompt(ui: UI):
    def approve(tool: str, preview: str) -> str:
        ui.print()
        ui.print(f"[bold yellow]需要确认：[/bold yellow]{tool}" if not ui.plain else f"需要确认：{tool}")
        ui.print(preview)
        return ui.ask("是否执行？[y] 执行 / [n] 拒绝 / [a] 本会话自动放行该工具", ("y", "n", "a"))

    return approve


# --------------------------------------------------------------------- REPL
def _read_input(session, prompt: str) -> str | None:
    try:
        return session.prompt(prompt)
    except EOFError:
        return None
    except KeyboardInterrupt:
        print()
        return ""


def _make_session():
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.key_binding import KeyBindings
    except Exception:  # pragma: no cover
        return None

    bindings = KeyBindings()

    @bindings.add("enter")
    def _submit(event):
        buffer = event.current_buffer
        text = buffer.text
        if text.endswith("\\"):
            buffer.delete_before_cursor(1)
            buffer.insert_text("\n")
            return
        buffer.validate_and_handle()

    @bindings.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(multiline=True, key_bindings=bindings)


def _handle_slash(line: str, agent: Agent, ui: UI, pending_images: list[str] | None = None) -> bool:
    """Handle a slash command. Returns False when the user wants to exit."""
    command, _, rest = line.partition(" ")
    rest = rest.strip()
    if command in ("/exit", "/quit"):
        return False
    if command == "/help":
        ui.print(HELP_TEXT.rstrip())
    elif command == "/clear":
        agent.reset()
        ui.info("会话上下文已清空。")
    elif command == "/model":
        if rest:
            agent.set_model(rest)
            ui.info(f"模型已切换为 {rest}")
        else:
            ui.info(f"当前模型：{agent.config.model}")
    elif command == "/skills":
        _list_skills(agent, ui)
    elif command == "/image":
        if pending_images is None:
            ui.warn("/image 仅在交互模式下可用。")
        elif rest.lower() in ("clear", "none"):
            pending_images.clear()
            ui.info("已清除待发送的图片。")
        elif not rest:
            if pending_images:
                ui.info("待发送图片：" + "、".join(pending_images))
            else:
                ui.info("用法：/image <path>（可多次使用，发送下一条消息时一并附带）")
        else:
            try:
                from .images import load_image_block

                load_image_block(rest, workspace=agent.executor.workspace)
            except Exception as exc:
                ui.error(str(exc))
            else:
                pending_images.append(rest)
                ui.info(f"已附加图片：{rest}（{len(pending_images)} 张待发送）")
    else:
        ui.warn(f"未知命令：{command}，输入 /help 查看可用命令。")
    return True


def _list_skills(agent: Agent, ui: UI) -> None:
    skills = getattr(agent.executor, "skills", None)
    if not skills:
        ui.info("当前没有可用技能。")
        ui.info("在 ~/.thcode/skills/<名称>/SKILL.md 或 .thcode/skills/<名称>/SKILL.md 下创建即可。")
        return
    ui.print(f"可用技能（{len(skills)}）：")
    for skill in skills.skills.values():
        line = f"  {skill.name} [{skill.source}]"
        if skill.description:
            line += f" — {skill.description}"
        ui.print(line)
    for error in skills.load_errors:
        ui.warn(f"技能加载失败：{error}")


def run_repl(config: Config, workspace: Path, ui: UI) -> int:
    agent = _make_agent(config, workspace, ui, _approve_prompt(ui))
    session = _make_session() if sys.stdin.isatty() else None
    ui.info(f"thcode {__version__} · 模型 {config.model} · 工作目录 {workspace}")
    if config.auto_approve:
        ui.warn("已开启 --auto-approve：写文件与执行命令将不再询问。")
    ui.info("输入 /help 查看命令，/exit 退出。")

    pending_images: list[str] = []
    while True:
        if session is None:
            try:
                line = input("\n❯ ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
        else:
            line = _read_input(session, "\n❯ ")
            if line is None:
                break
        if line is None:
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            if not _handle_slash(line, agent, ui, pending_images):
                break
            continue
        try:
            text = agent.run_turn(line, images=pending_images or None)
            pending_images.clear()
        except GatewayError as exc:
            ui.error(str(exc))
            # Drop the unanswered user turn so history stays valid.
            if agent.messages and agent.messages[-1].get("role") == "user":
                agent.messages.pop()
            continue
        except KeyboardInterrupt:
            ui.warn("已中断当前请求。")
            continue
        ui.print()
        if text:
            ui.assistant_message(text)
    ui.info("再见。")
    return 0


# --------------------------------------------------------------------- exec
def run_exec(config: Config, workspace: Path, ui: UI, task: str, images: list[str] | None = None) -> int:
    agent = _make_agent(config, workspace, ui, _approve_prompt(ui))
    try:
        text = agent.run_turn(task, images=images)
    except GatewayError as exc:
        ui.error(str(exc))
        return 1
    ui.print()
    if text:
        ui.assistant_message(text)
    return 0


# ------------------------------------------------------------------- doctor
def run_doctor(config: Config, ui: UI) -> int:
    ui.info(f"配置：base_url={config.base_url} model={config.model}")
    if not _require_credentials(config, ui):
        return 1
    client = TokenHubClient(
        base_url=config.base_url,
        api_key=config.api_key,
        proxy_token=config.proxy_token,
        timeout=config.request_timeout,
        max_retries=0,
    )
    ui.info("正在向网关发送流式测试请求…")
    try:
        result = client.stream_chat(
            model=config.model,
            messages=[{"role": "user", "content": "ping, reply with OK"}],
            on_text=lambda chunk: None,
        )
    except GatewayError as exc:
        ui.error(str(exc))
        return 1
    finally:
        client.close()
    ui.print(f"✓ 网关连通，返回 {len(result.content)} 字符：{result.content[:120]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ui = UI(plain=args.plain or not sys.stdout.isatty())
    workspace = Path(args.workspace).expanduser().resolve()
    if not workspace.is_dir():
        ui.error(f"工作目录不存在：{workspace}")
        return 2
    config = _make_config(args)

    if args.command == "doctor":
        return run_doctor(config, ui)
    if not _require_credentials(config, ui):
        return 1
    if args.command == "exec":
        return run_exec(config, workspace, ui, args.task, images=args.image)
    return run_repl(config, workspace, ui)


if __name__ == "__main__":
    sys.exit(main())
