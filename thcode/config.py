"""Configuration loading.

Priority (highest first):
  1. Environment variables: TOKENHUB_BASE_URL, TOKENHUB_API_KEY,
     TOKENHUB_PROXY_TOKEN, TOKENHUB_MODEL
  2. Config file: ~/.thcode/config.toml
  3. Built-in defaults
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

DEFAULT_BASE_URL = "https://tokenhub.susu-ai.xyz/v1"
DEFAULT_MODEL = "openai/gpt-6.2-sol"
DEFAULT_CONFIG_PATH = Path.home() / ".thcode" / "config.toml"


@dataclass
class Config:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    proxy_token: str = ""
    model: str = DEFAULT_MODEL
    auto_approve: bool = False
    max_tool_rounds: int = 15
    request_timeout: float = 120.0
    max_read_lines: int = 2000
    max_tool_output_chars: int = 30000
    tool_history_budget_chars: int = 60000
    keep_recent_tool_results: int = 4


ENV_MAP = {
    "TOKENHUB_BASE_URL": "base_url",
    "TOKENHUB_API_KEY": "api_key",
    "TOKENHUB_PROXY_TOKEN": "proxy_token",
    "TOKENHUB_MODEL": "model",
}


def load_config(
    path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load config from ~/.thcode/config.toml, overridden by environment variables."""
    env = os.environ if env is None else env
    config = Config()

    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if cfg_path.is_file():
        with cfg_path.open("rb") as fh:
            data = tomllib.load(fh)
        for key in (
            "base_url",
            "api_key",
            "proxy_token",
            "model",
            "auto_approve",
            "max_tool_rounds",
            "request_timeout",
            "max_read_lines",
            "max_tool_output_chars",
            "tool_history_budget_chars",
            "keep_recent_tool_results",
        ):
            if key in data and data[key] is not None:
                setattr(config, key, data[key])

    for env_name, attr in ENV_MAP.items():
        value = env.get(env_name)
        if value:
            setattr(config, attr, value)

    config.max_tool_rounds = int(config.max_tool_rounds)
    config.request_timeout = float(config.request_timeout)
    config.max_read_lines = int(config.max_read_lines)
    config.max_tool_output_chars = int(config.max_tool_output_chars)
    config.tool_history_budget_chars = int(config.tool_history_budget_chars)
    config.keep_recent_tool_results = int(config.keep_recent_tool_results)
    config.auto_approve = bool(config.auto_approve)
    config.base_url = str(config.base_url).rstrip("/")
    return config


def chat_completions_url(base_url: str) -> str:
    """Build the Chat Completions endpoint from a base URL.

    Accepts both ``https://host/v1`` and ``https://host`` forms.
    """
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"
