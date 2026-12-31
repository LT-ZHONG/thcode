"""Image helpers: validation, base64 encoding, and OpenAI image_url blocks."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

from .security import PathEscapeError, resolve_in_workspace

SUPPORTED_MIMES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/gif",
    "image/webp",
    "image/bmp",
}

# Guard against accidentally inlining huge files into the conversation.
DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


class ImageError(Exception):
    pass


def guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime and mime.lower() in SUPPORTED_MIMES:
        return mime.lower()
    # Fall back to sniffing common magic bytes.
    try:
        head = path.read_bytes()[:12]
    except OSError:
        return mime or "application/octet-stream"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"BM"):
        return "image/bmp"
    return mime or "application/octet-stream"


def load_image_block(
    path: str | Path,
    *,
    workspace: Path | None = None,
    extra_roots: tuple[Path, ...] = (),
    max_bytes: int = DEFAULT_MAX_IMAGE_BYTES,
) -> dict:
    """Read an image and return an OpenAI chat content block.

    When ``workspace`` is given, the path must resolve inside it (or an
    ``extra_roots`` directory such as a skill folder), preventing traversal.
    """
    if workspace is not None:
        try:
            resolved = resolve_in_workspace(path, workspace, extra_roots=extra_roots)
        except PathEscapeError as exc:
            raise ImageError(str(exc)) from None
    else:
        resolved = Path(path).expanduser().resolve()

    if not resolved.exists():
        raise ImageError(f"图片不存在：{path}")
    if not resolved.is_file():
        raise ImageError(f"不是文件：{path}")

    size = resolved.stat().st_size
    if size > max_bytes:
        raise ImageError(
            f"图片过大：{resolved.name}（{size} 字节，上限 {max_bytes} 字节）"
        )
    if size == 0:
        raise ImageError(f"图片为空文件：{path}")

    mime = guess_mime(resolved)
    if mime not in SUPPORTED_MIMES:
        raise ImageError(
            f"不支持的图片类型：{resolved.name}（{mime}）。支持 PNG/JPEG/GIF/WEBP/BMP。"
        )
    data = resolved.read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }


def image_data_url(path: str | Path, **kwargs) -> str:
    """Return just the data URL for an image (used by CLI --image)."""
    return load_image_block(path, **kwargs)["image_url"]["url"]


def is_image_block(block: object) -> bool:
    return isinstance(block, dict) and block.get("type") == "image_url"


def build_user_content(text: str, images: list[str] | None = None, **load_kwargs) -> str | list[dict]:
    """Build ``content`` for a user message, plain string when no images."""
    if not images:
        return text
    blocks: list[dict] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for image_path in images:
        blocks.append(load_image_block(image_path, **load_kwargs))
    return blocks


def describe_content(content: object) -> str:
    """Human-readable summary for a message content (string or block list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        images = [b for b in content if is_image_block(b)]
        return " ".join(texts) + (f" <{len(images)} 张图片>" if images else "")
    return str(content)
