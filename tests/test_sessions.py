"""Tests for session persistence (save/load/list/resume and image packaging)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from thcode.agent import Agent
from thcode.client import StreamResult
from thcode.config import Config
from thcode.sessions import SessionStore, new_session_id, workspace_key
from thcode.tools import ToolExecutor

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

IMAGE_BLOCK = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()},
}


def sample_messages() -> list[dict]:
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "帮我看看项目结构"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": '{"cmd": "ls"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "exit_code: 0\nstdout:\na.py\n"},
        {"role": "assistant", "content": "项目里只有 a.py。"},
    ]


# ------------------------------------------------------------------ store
def test_save_and_load_roundtrip(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    sid = new_session_id()
    messages = sample_messages()

    path = store.save(sid, ws, "openai/gpt-6.2-sol", messages)
    assert path.is_file()
    assert path.suffix == ".jsonl"

    meta, loaded = store.load(sid, ws)
    assert loaded == messages
    assert meta["session_id"] == sid
    assert meta["model"] == "openai/gpt-6.2-sol"
    assert meta["workspace"] == str(ws.resolve())
    assert meta["title"].startswith("帮我看看项目结构")
    assert meta["created_at"] and meta["updated_at"]


def test_save_is_atomic_and_overwrites_in_place(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    sid = "fixed"
    store.save(sid, ws, "m", [{"role": "system", "content": "s"}])
    store.save(sid, ws, "m", sample_messages())
    _, loaded = store.load(sid, ws)
    assert len(loaded) == 5
    assert not list(store.workspace_root(ws).glob("*.tmp"))
    # created_at is preserved across saves, updated_at moves forward
    meta, _ = store.load(sid, ws)
    assert meta["created_at"] <= meta["updated_at"]


def test_workspace_key_is_stable_and_separates_workspaces(tmp_path: Path):
    a = tmp_path / "proj-a"
    b = tmp_path / "proj-b"
    a.mkdir()
    b.mkdir()
    assert workspace_key(a) == workspace_key(a)
    assert workspace_key(a) != workspace_key(b)
    assert "/" not in workspace_key(a)


def test_sessions_are_scoped_per_workspace(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    store.save("s1", ws1, "m", sample_messages())
    store.save("s2", ws2, "m", sample_messages())

    assert [s.session_id for s in store.list_sessions(ws1)] == ["s1"]
    assert [s.session_id for s in store.list_sessions(ws2)] == ["s2"]
    with pytest.raises(FileNotFoundError):
        store.load("s2", ws1)


def test_list_sessions_reports_counts_and_latest(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    store.save("old", ws, "m", [{"role": "system", "content": "s"}])
    store.save("new", ws, "m", sample_messages())
    # make "old" look older
    path = store.session_path("old", ws)
    text = path.read_text().replace('"updated_at": "', '"updated_at": "0000-')
    path.write_text(text)

    infos = store.list_sessions(ws)
    assert [i.session_id for i in infos] == ["new", "old"]
    assert infos[0].message_count == 5
    assert store.latest(ws).session_id == "new"


def test_load_corrupt_line_reports_value_error(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    path = store.save("bad", ws, "m", [{"role": "system", "content": "s"}])
    with path.open("a") as fh:
        fh.write("{not json\n")
    with pytest.raises(ValueError) as info:
        store.load("bad", ws)
    assert "不是合法 JSON" in str(info.value)


def test_image_blocks_are_externalized_and_rehydrated(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "看图"}, IMAGE_BLOCK]},
    ]
    path = store.save("img", ws, "m", messages)

    raw = path.read_text(encoding="utf-8")
    assert "base64," not in raw  # data URL not stored inline
    assets = list(store.assets_dir("img", ws).glob("*.png"))
    assert len(assets) == 1
    assert assets[0].read_bytes() == PNG_BYTES

    _, loaded = store.load("img", ws)
    assert loaded[1]["content"][1] == IMAGE_BLOCK


def test_missing_image_asset_becomes_text_note(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": [IMAGE_BLOCK]}]
    store.save("img", ws, "m", messages)
    for asset in store.assets_dir("img", ws).glob("*"):
        asset.unlink()
    _, loaded = store.load("img", ws)
    block = loaded[1]["content"][0]
    assert block["type"] == "text"
    assert "历史图片文件缺失" in block["text"]


# ------------------------------------------------------------------ agent
class ScriptedClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def stream_chat(self, model, messages, tools=None, on_text=None, **kw):
        self.calls.append(json.loads(json.dumps(messages)))
        return self.script.pop(0)


class DummyUI:
    def __init__(self):
        self.warnings = []

    def __getattr__(self, name):
        if name == "warn":
            return self.warnings.append
        return lambda *a, **k: None


def make_agent(tmp_path: Path, ws: Path, script, store: SessionStore, **kwargs) -> tuple[Agent, ScriptedClient]:
    client = ScriptedClient(script)
    config = Config(api_key="k", proxy_token="p", model="m")
    return (
        Agent(
            config=config,
            client=client,
            executor=ToolExecutor(ws, auto_approve=True),
            ui=DummyUI(),
            session_store=store,
            **kwargs,
        ),
        client,
    )


def test_agent_autosaves_after_each_turn(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    agent, _ = make_agent(
        tmp_path,
        ws,
        [StreamResult(content="hi", tool_calls=[]), StreamResult(content="again", tool_calls=[])],
        store,
    )
    agent.run_turn("first question")
    assert store.exists(agent.session_id, ws)
    _, messages = store.load(agent.session_id, ws)
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]

    agent.run_turn("second question")
    _, messages = store.load(agent.session_id, ws)
    assert len(messages) == 5


def test_autosave_disabled_with_flag(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    agent, _ = make_agent(
        tmp_path, ws, [StreamResult(content="hi", tool_calls=[])], store, autosave=False
    )
    agent.run_turn("q")
    assert not store.exists(agent.session_id, ws)


def test_load_session_restores_history_and_skips_stale_system(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    agent1, _ = make_agent(tmp_path, ws, [StreamResult(content="answer", tool_calls=[])], store)
    agent1.run_turn("remember the magic word: pineapple")
    sid = agent1.session_id

    agent2, client2 = make_agent(tmp_path, ws, [StreamResult(content="it is pineapple", tool_calls=[])], store)
    agent2.load_session(sid)
    assert agent2.session_id == sid
    roles = [m["role"] for m in agent2.messages]
    assert roles == ["system", "user", "assistant"]
    assert agent2.messages[1]["content"] == "remember the magic word: pineapple"

    agent2.run_turn("what was the magic word?")
    sent = client2.calls[0]
    assert len(sent) == 4 and sent[-1]["content"] == "what was the magic word?"


def test_start_new_session_changes_id(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    agent, _ = make_agent(tmp_path, ws, [StreamResult(content="hi", tool_calls=[])], store)
    agent.run_turn("q")
    old_id = agent.session_id
    agent.start_new_session()
    assert agent.session_id != old_id
    assert len(agent.messages) == 1
    # old session file still exists
    assert store.exists(old_id, ws)
