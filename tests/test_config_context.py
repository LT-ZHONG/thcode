"""Tests for config precedence and history shrinking."""

from __future__ import annotations

from pathlib import Path

from thcode.config import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_completions_url, load_config
from thcode.context import TRUNCATION_MARKER, shrink_tool_outputs, total_of


def write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults(tmp_path: Path):
    config = load_config(tmp_path / "missing.toml", env={})
    assert config.base_url == DEFAULT_BASE_URL
    assert config.model == DEFAULT_MODEL
    assert config.max_tool_rounds == 15
    assert config.auto_approve is False


def test_file_overrides_defaults_and_env_overrides_file(tmp_path: Path):
    path = write_config(
        tmp_path,
        """
base_url = "https://file.example/v1"
api_key = "file-key"
proxy_token = "file-proxy"
model = "file/model"
max_tool_rounds = 5
""",
    )
    config = load_config(path, env={})
    assert config.api_key == "file-key"
    assert config.max_tool_rounds == 5

    config = load_config(
        path,
        env={
            "TOKENHUB_API_KEY": "env-key",
            "TOKENHUB_PROXY_TOKEN": "env-proxy",
            "TOKENHUB_MODEL": "env/model",
            "TOKENHUB_BASE_URL": "https://env.example/v1/",
        },
    )
    assert config.api_key == "env-key"
    assert config.proxy_token == "env-proxy"
    assert config.model == "env/model"
    assert config.base_url == "https://env.example/v1"  # trailing slash trimmed


def test_chat_completions_url_forms():
    assert chat_completions_url("https://h/v1") == "https://h/v1/chat/completions"
    assert chat_completions_url("https://h") == "https://h/v1/chat/completions"
    assert chat_completions_url("https://h/v1/") == "https://h/v1/chat/completions"


def _tool(content: str) -> dict:
    return {"role": "tool", "tool_call_id": "c", "content": content}


def test_shrink_keeps_short_histories_untouched():
    messages = [{"role": "user", "content": "hi"}, _tool("x" * 100)]
    assert shrink_tool_outputs(messages, budget_chars=60000) is messages


def test_shrink_truncates_oldest_tool_outputs_first():
    big = "A" * 5000
    messages = [
        {"role": "user", "content": "task"},
        _tool("old" + big),
        _tool("mid" + big),
        _tool("recent" + big),
    ]
    out = shrink_tool_outputs(messages, budget_chars=8000, keep_recent=1)
    assert big in out[3]["content"]  # protected recent result untouched
    assert TRUNCATION_MARKER in out[1]["content"]
    assert total_of(out) < total_of(messages)


def test_shrink_protects_recent_and_reports_marker():
    big = "B" * 4000
    messages = [_tool(f"m{i}" + big) for i in range(6)]
    out = shrink_tool_outputs(messages, budget_chars=9000, keep_recent=2)
    for msg in out[-2:]:
        assert big in msg["content"]
    assert sum(TRUNCATION_MARKER in m["content"] for m in out) >= 1
