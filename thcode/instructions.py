"""Project instruction files (AGENTS.md) auto-loaded into the system prompt.

Discovery walks up from the workspace looking for a project root (a directory
containing ``.git``) and collects, in top-down order:

  1. ``AGENTS.md`` in the workspace itself
  2. ``AGENTS.md`` in the enclosing repo root (found via ``.git`` or
     ``pyproject.toml`` / ``package.json``)
  3. ``CLAUDE.md`` as a fallback when ``AGENTS.md`` is absent in the same dir

Only fixed filenames are read, and symlinks that resolve outside the search
ancestry are ignored, so a malicious repo cannot pull in arbitrary files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")
ROOT_MARKERS = (".git", "pyproject.toml", "package.json", "setup.py", "go.mod", "Cargo.toml")
DEFAULT_MAX_BYTES = 16 * 1024
DEFAULT_MAX_CHARS = 12000


@dataclass
class InstructionFile:
    path: Path
    text: str
    truncated: bool = False


def find_repo_root(workspace: Path, stop_at: Path | None = None) -> Path:
    """Walk up from ``workspace`` to the nearest directory with a project marker."""
    workspace = workspace.resolve()
    stop = stop_at.resolve() if stop_at is not None else None
    current = workspace
    while True:
        for marker in ROOT_MARKERS:
            if (current / marker).exists():
                return current
        if current.parent == current:
            return workspace
        if stop is not None and current == stop:
            return workspace
        current = current.parent


def _candidate_dirs(workspace: Path) -> list[Path]:
    workspace = workspace.resolve()
    root = find_repo_root(workspace)
    dirs: list[Path] = []
    # Repo root first (top-down), then intervening dirs down to the workspace.
    if root != workspace:
        dirs.append(root)
    dirs.append(workspace)
    # Deduplicate preserving order.
    seen: set[Path] = set()
    unique = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return unique


def _within(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved == r or r in resolved.parents for r in roots)


def load_instructions(
    workspace: Path | str,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[InstructionFile]:
    """Return project instruction files relevant to ``workspace``."""
    workspace_path = Path(workspace).expanduser().resolve()
    dirs = _candidate_dirs(workspace_path)
    allowed_roots = [d for d in dirs] + [workspace_path]
    loaded: list[InstructionFile] = []
    for directory in dirs:
        chosen: Path | None = None
        for name in INSTRUCTION_FILES:
            candidate = directory / name
            if candidate.is_file() and _within(candidate, allowed_roots):
                chosen = candidate
                break
        if chosen is None:
            continue
        try:
            size = chosen.stat().st_size
            if size > max_bytes:
                data = chosen.read_bytes()[:max_bytes]
                text = data.decode("utf-8", errors="replace")
                truncated = True
            else:
                text = chosen.read_text(encoding="utf-8", errors="replace")
                truncated = False
        except OSError:
            continue
        text = text.strip()
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + "\n... [项目说明过长，已截断]"
            truncated = True
        if text:
            loaded.append(InstructionFile(path=chosen, text=text, truncated=truncated))
    return loaded


def render_instructions(files: list[InstructionFile], workspace: Path | str) -> str:
    """Render instruction files as a system prompt section (empty when none)."""
    if not files:
        return ""
    ws = Path(workspace).expanduser().resolve()
    sections: list[str] = []
    for item in files:
        try:
            label = str(item.path.relative_to(ws))
        except ValueError:
            label = str(item.path)
        sections.append(f"### {label}\n{item.text}")
    body = "\n\n".join(sections)
    return (
        "\n项目说明（来自仓库内的 AGENTS.md，请遵守其中的构建命令、代码规范与禁改约定）：\n"
        f"{body}\n"
    )
