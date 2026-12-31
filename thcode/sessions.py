"""On-disk session persistence.

Each session is a JSONL file at::

    ~/.thcode/sessions/<workspace-hash>/<session-id>.jsonl

The first line is a metadata record (``_type: "meta"``); every following line
is one chat message (``_type: "message"``) exactly as stored in
``Agent.messages``.

Image data URLs are written as files next to the session
(``<session-id>.assets/<sha1>.<ext>``) so the JSONL stays small and readable;
they are re-inlined from disk when the session is loaded.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

META_TYPE = "meta"
MESSAGE_TYPE = "message"
EXCERPT_LEN = 80

_DATA_URL_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.S)
_EXT_BY_MIME = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
    "image/bmp": "bmp",
}


def default_sessions_root(home: Path | str | None = None) -> Path:
    base = Path.home() if home is None else Path(home)
    return base / ".thcode" / "sessions"


def workspace_key(workspace: Path | str) -> str:
    """Stable, filesystem-safe directory name for a workspace path."""
    resolved = str(Path(workspace).expanduser().resolve())
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(resolved).name or "root").strip("-")[:40]
    return f"{slug}-{digest}" if slug else digest


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


@dataclass
class SessionInfo:
    session_id: str
    path: Path
    workspace: str
    model: str
    created_at: str
    updated_at: str
    message_count: int
    title: str

    def display(self) -> str:
        return (
            f"{self.session_id}  [{self.updated_at}]  {self.message_count:>3} 条  "
            f"{self.title or '(无标题)'}"
        )


class SessionStore:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else default_sessions_root()

    # ------------------------------------------------------------ paths
    def workspace_root(self, workspace: Path | str) -> Path:
        return self.root / workspace_key(workspace)

    def session_path(self, session_id: str, workspace: Path | str) -> Path:
        return self.workspace_root(workspace) / f"{session_id}.jsonl"

    def assets_dir(self, session_id: str, workspace: Path | str) -> Path:
        return self.workspace_root(workspace) / f"{session_id}.assets"

    def undo_path(self, session_id: str, workspace: Path | str) -> Path:
        return self.workspace_root(workspace) / f"{session_id}.undo.json"

    def exists(self, session_id: str, workspace: Path | str) -> bool:
        return self.session_path(session_id, workspace).is_file()

    # ------------------------------------------------------------ write
    def save(
        self,
        session_id: str,
        workspace: Path | str,
        model: str,
        messages: list[dict[str, Any]],
    ) -> Path:
        """Atomically write the full session (metadata + all messages)."""
        path = self.session_path(session_id, workspace)
        path.parent.mkdir(parents=True, exist_ok=True)

        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        created_at = now
        if path.is_file():
            try:
                existing = self._read_meta(path)
                created_at = existing.get("created_at") or now
            except (OSError, ValueError):
                pass

        title = _session_title(messages)
        lines = [
            json.dumps(
                {
                    "_type": META_TYPE,
                    "session_id": session_id,
                    "workspace": str(Path(workspace).expanduser().resolve()),
                    "model": model,
                    "created_at": created_at,
                    "updated_at": now,
                    "title": title,
                },
                ensure_ascii=False,
            )
        ]
        for message in messages:
            payload = _externalize_images(message, self.assets_dir(session_id, workspace))
            lines.append(json.dumps({"_type": MESSAGE_TYPE, **payload}, ensure_ascii=False))

        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path

    # ------------------------------------------------------------- read
    def load(
        self, session_id: str, workspace: Path | str
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Return ``(meta, messages)`` with image data URLs re-inlined."""
        path = self.session_path(session_id, workspace)
        if not path.is_file():
            raise FileNotFoundError(f"会话不存在：{session_id}")
        meta: dict[str, Any] = {}
        messages: list[dict[str, Any]] = []
        assets = self.assets_dir(session_id, workspace)
        with path.open("r", encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, 1):
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from None
                if not isinstance(record, dict):
                    continue
                kind = record.pop("_type", MESSAGE_TYPE)
                if kind == META_TYPE:
                    meta = record
                    continue
                messages.append(_internalize_images(record, assets))
        return meta, messages

    def list_sessions(self, workspace: Path | str) -> list[SessionInfo]:
        """Sessions for this workspace, most recently updated first."""
        root = self.workspace_root(workspace)
        if not root.is_dir():
            return []
        infos: list[SessionInfo] = []
        for path in root.glob("*.jsonl"):
            try:
                meta = self._read_meta(path)
            except (OSError, ValueError):
                continue
            session_id = meta.get("session_id") or path.stem
            infos.append(
                SessionInfo(
                    session_id=session_id,
                    path=path,
                    workspace=meta.get("workspace", ""),
                    model=meta.get("model", ""),
                    created_at=meta.get("created_at", ""),
                    updated_at=meta.get("updated_at", ""),
                    message_count=_count_messages(path),
                    title=meta.get("title", ""),
                )
            )
        infos.sort(key=lambda info: (info.updated_at, info.session_id), reverse=True)
        return infos

    def latest(self, workspace: Path | str) -> SessionInfo | None:
        infos = self.list_sessions(workspace)
        return infos[0] if infos else None

    @staticmethod
    def _read_meta(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as fh:
            first = fh.readline()
        record = json.loads(first) if first.strip() else {}
        if not isinstance(record, dict) or record.get("_type") != META_TYPE:
            raise ValueError(f"{path} 缺少 meta 记录")
        return record


def _count_messages(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if '"role"' in raw and raw.lstrip().startswith("{"):
                try:
                    if json.loads(raw).get("_type") == MESSAGE_TYPE:
                        count += 1
                except json.JSONDecodeError:
                    continue
    return count


def _session_title(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        text = ""
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = " ".join(
                b.get("text", "")
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            )
        text = " ".join(text.split())
        if text:
            text = text.replace("\n", " ")
            return text[:EXCERPT_LEN] + ("…" if len(text) > EXCERPT_LEN else "")
    return ""


# --------------------------------------------------------- image packaging
def _externalize_images(message: dict[str, Any], assets: Path) -> dict[str, Any]:
    """Copy the message, writing ``data:image/...`` URLs to files on disk."""
    content = message.get("content")
    if not isinstance(content, list):
        return dict(message)
    changed = False
    new_blocks: list[Any] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "image_url":
            url = (block.get("image_url") or {}).get("url") or ""
            match = _DATA_URL_RE.match(url)
            if match:
                data = match.group(2)
                digest = hashlib.sha1(data.encode("ascii")).hexdigest()[:16]
                ext = _EXT_BY_MIME.get(match.group(1).lower(), "img")
                assets.mkdir(parents=True, exist_ok=True)
                asset_path = assets / f"{digest}.{ext}"
                if not asset_path.exists():
                    import base64

                    asset_path.write_bytes(base64.b64decode(data))
                new_blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"asset:{asset_path.name}"},
                    }
                )
                changed = True
                continue
        new_blocks.append(block)
    if not changed:
        return dict(message)
    result = dict(message)
    result["content"] = new_blocks
    return result


def _internalize_images(message: dict[str, Any], assets: Path) -> dict[str, Any]:
    """Inverse of :func:`_externalize_images`; missing assets become text notes."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    new_blocks: list[Any] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "image_url":
            url = (block.get("image_url") or {}).get("url") or ""
            if url.startswith("asset:"):
                name = url[len("asset:") :]
                asset_path = assets / name
                if asset_path.is_file():
                    ext = asset_path.suffix.lstrip(".") or "png"
                    mime = {
                        "jpg": "image/jpeg",
                        "png": "image/png",
                        "gif": "image/gif",
                        "webp": "image/webp",
                        "bmp": "image/bmp",
                    }.get(ext, "image/png")
                    import base64

                    data = base64.b64encode(asset_path.read_bytes()).decode("ascii")
                    new_blocks.append(
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
                    )
                    continue
                new_blocks.append(
                    {"type": "text", "text": f"[历史图片文件缺失：{name}]"}
                )
                continue
        new_blocks.append(block)
    result = dict(message)
    result["content"] = new_blocks
    return result
