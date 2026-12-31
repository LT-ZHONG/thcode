"""Workspace path validation and approval helpers."""

from __future__ import annotations

import os
from pathlib import Path


class PathEscapeError(ValueError):
    """Raised when a path resolves outside the workspace."""


def resolve_in_workspace(
    path: str | os.PathLike[str],
    workspace: Path | str,
    extra_roots: tuple[Path | str, ...] = (),
) -> Path:
    """Resolve ``path`` relative to ``workspace`` and ensure it stays inside.

    Symlinks are resolved on both sides so that a link pointing outside the
    workspace cannot be used to escape it. ``extra_roots`` are additional
    directories that may be read (e.g. skill directories); they are matched by
    absolute path as well as relative to ``workspace``.
    """
    root = Path(workspace).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=False)
    allowed = [root] + [Path(r).expanduser().resolve() for r in extra_roots]
    for allowed_root in allowed:
        try:
            resolved.relative_to(allowed_root)
            return resolved
        except ValueError:
            continue
    raise PathEscapeError(
        f"路径越界：{path!r} 不在工作目录 {root} 内（解析为 {resolved}）"
    )


def is_within(path: str | os.PathLike[str], workspace: Path | str) -> bool:
    try:
        resolve_in_workspace(path, workspace)
        return True
    except PathEscapeError:
        return False


def display_path(path: Path, workspace: Path | str) -> str:
    """Short path shown to the model/user (relative when inside workspace)."""
    root = Path(workspace).resolve()
    try:
        return str(path.resolve().relative_to(root)) or "."
    except ValueError:
        return str(path)
