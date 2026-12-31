"""Tests for image loading, view_image tool, --image CLI flow, and multimodal messages."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from thcode.agent import Agent
from thcode.client import StreamResult
from thcode.config import Config
from thcode.images import (
    ImageError,
    build_user_content,
    describe_content,
    load_image_block,
)
from thcode.tools import ToolExecutor

# 1x1 transparent PNG
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    return path


# ------------------------------------------------------------- load_image_block
def test_load_png_returns_openai_image_url_block(tmp_path: Path):
    img = write_png(tmp_path / "shot.png")
    block = load_image_block(img, workspace=tmp_path)
    assert block["type"] == "image_url"
    url = block["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    payload = base64.b64decode(url.split(",", 1)[1])
    assert payload == PNG_BYTES


def test_load_jpeg_gif_webp_mime_by_extension(tmp_path: Path):
    for name, mime in [
        ("a.jpg", "image/jpeg"),
        ("b.jpeg", "image/jpeg"),
        ("c.gif", "image/gif"),
        ("d.webp", "image/webp"),
        ("e.bmp", "image/bmp"),
    ]:
        p = tmp_path / name
        p.write_bytes(b"x" * 10)
        block = load_image_block(p, workspace=tmp_path)
        assert block["image_url"]["url"].startswith(f"data:{mime};base64,")


def test_load_image_rejects_escape(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = write_png(tmp_path / "secret.png")
    with pytest.raises(ImageError) as info:
        load_image_block(str(outside), workspace=workspace)
    assert "越界" in str(info.value)


def test_load_image_rejects_relative_escape(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    write_png(tmp_path / "outside.png")
    with pytest.raises(ImageError):
        load_image_block("../outside.png", workspace=workspace)


def test_load_image_rejects_missing_and_directory(tmp_path: Path):
    with pytest.raises(ImageError):
        load_image_block(tmp_path / "nope.png", workspace=tmp_path)
    (tmp_path / "dir.png").mkdir()
    with pytest.raises(ImageError):
        load_image_block("dir.png", workspace=tmp_path)


def test_load_image_rejects_unsupported_type_and_empty(tmp_path: Path):
    txt = tmp_path / "note.txt"
    txt.write_text("hello")
    with pytest.raises(ImageError) as info:
        load_image_block(txt, workspace=tmp_path)
    assert "不支持的图片类型" in str(info.value)

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ImageError):
        load_image_block(empty, workspace=tmp_path)


def test_load_image_rejects_too_large(tmp_path: Path):
    big = tmp_path / "big.png"
    big.write_bytes(PNG_BYTES + b"x" * 100)
    with pytest.raises(ImageError) as info:
        load_image_block(big, workspace=tmp_path, max_bytes=50)
    assert "图片过大" in str(info.value)


def test_build_user_content_plain_string_without_images():
    assert build_user_content("hello", None) == "hello"
    assert build_user_content("hello", []) == "hello"


def test_build_user_content_blocks_with_images(tmp_path: Path):
    write_png(tmp_path / "a.png")
    content = build_user_content("看图", ["a.png"], workspace=tmp_path)
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "看图"}
    assert content[1]["type"] == "image_url"
    assert describe_content(content).endswith("<1 张图片>")


# --------------------------------------------------------------- view_image tool
def test_view_image_tool_returns_image_block(tmp_path: Path):
    write_png(tmp_path / "shots" / "ui.png")
    ex = ToolExecutor(tmp_path)
    result = ex.execute("view_image", {"path": "shots/ui.png"})
    assert result.ok
    assert len(result.images) == 1
    assert result.images[0]["type"] == "image_url"
    assert "shots/ui.png" in result.summary


def test_view_image_tool_auto_approved_and_blocked_outside(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    write_png(tmp_path / "secret.png")

    def approve(name, preview):
        raise AssertionError("view_image must not ask for approval")

    ex = ToolExecutor(workspace, approve_fn=approve)
    blocked = ex.execute("view_image", {"path": "../secret.png"})
    assert not blocked.ok
    assert "越界" in blocked.content


def test_view_image_tool_error_on_non_image(tmp_path: Path):
    (tmp_path / "a.txt").write_text("text")
    ex = ToolExecutor(tmp_path)
    result = ex.execute("view_image", {"path": "a.txt"})
    assert not result.ok
    assert "不支持的图片类型" in result.content


# ------------------------------------------------------------------ agent
class ScriptedClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def stream_chat(self, model, messages, tools=None, on_text=None, **kw):
        self.calls.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        return self.script.pop(0)


class DummyUI:
    def __getattr__(self, name):
        return lambda *a, **k: None


def make_agent(tmp_path: Path, script) -> tuple[Agent, ScriptedClient]:
    client = ScriptedClient(script)
    config = Config(api_key="k", proxy_token="p")
    from thcode.sessions import SessionStore

    agent = Agent(
        config=config,
        client=client,
        executor=ToolExecutor(tmp_path, auto_approve=True),
        ui=DummyUI(),
        session_store=SessionStore(tmp_path / "sessions"),
        autosave=False,
    )
    return agent, client


def test_agent_run_turn_attaches_images_to_user_message(tmp_path: Path):
    write_png(tmp_path / "img.png")
    agent, client = make_agent(tmp_path, [StreamResult(content="看到了", tool_calls=[])])
    agent.run_turn("这是什么", images=["img.png"])
    user_msg = client.calls[0]["messages"][-1]
    assert user_msg["role"] == "user"
    assert isinstance(user_msg["content"], list)
    assert user_msg["content"][0] == {"type": "text", "text": "这是什么"}
    assert user_msg["content"][1]["type"] == "image_url"


def test_agent_tool_result_with_image_uses_content_blocks(tmp_path: Path):
    write_png(tmp_path / "shot.png")
    tool_call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "view_image", "arguments": '{"path": "shot.png"}'},
    }
    agent, client = make_agent(
        tmp_path,
        [
            StreamResult(content="", tool_calls=[tool_call]),
            StreamResult(content="图里是 1x1 像素", tool_calls=[]),
        ],
    )
    final = agent.run_turn("看看 shot.png")
    assert final == "图里是 1x1 像素"
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert isinstance(tool_msg["content"], list)
    assert tool_msg["content"][0]["type"] == "text"
    assert tool_msg["content"][1]["type"] == "image_url"
    assert "view_image" in {t["function"]["name"] for t in client.calls[0]["tools"]}


def test_agent_view_image_error_is_returned_as_text(tmp_path: Path):
    tool_call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "view_image", "arguments": '{"path": "missing.png"}'},
    }
    agent, client = make_agent(
        tmp_path,
        [
            StreamResult(content="", tool_calls=[tool_call]),
            StreamResult(content="文件不存在", tool_calls=[]),
        ],
    )
    agent.run_turn("看图")
    tool_msg = client.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert isinstance(tool_msg["content"], str)
    assert tool_msg["content"].startswith("ERROR:")
