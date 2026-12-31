"""Skill loading.

A skill is a directory containing a ``SKILL.md`` file with a minimal YAML-ish
frontmatter block (``name``, ``description``) followed by a markdown body::

    ---
    name: commit-helper
    description: 按 Conventional Commits 规范编写提交信息
    ---
    这里写完整的操作说明……

Discovery order, loaded as ``{source: Skill, ...}``; skills with the same name
from a higher-priority source override lower ones:

  1. ``<workspace>/.thcode/skills/<dir>/SKILL.md``  (source: project)
  2. ``~/.thcode/skills/<dir>/SKILL.md``            (source: user)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SKILL_FILENAME = "SKILL.md"
SKILLS_DIR = Path(".thcode") / "skills"


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse simple ``---`` delimited frontmatter. Returns ``(meta, body)``."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return {}, text.strip()

    meta: dict[str, str] = {}
    block = lines[1:end]
    i = 0
    while i < len(block):
        raw = block[i]
        i += 1
        if not raw.strip() or raw.lstrip().startswith("#") or ":" not in raw:
            continue
        key, _, value = raw.partition(":")
        key = key.strip()
        value = value.strip()
        if value in (">", "|", ">-", "|-", ">+", "|+"):
            style = value[0]
            chunk: list[str] = []
            while i < len(block) and (block[i].startswith((" ", "\t")) or not block[i].strip()):
                chunk.append(block[i].strip())
                i += 1
            while chunk and not chunk[-1]:
                chunk.pop()
            meta[key] = (" " if style == ">" else "\n").join(chunk)
        else:
            meta[key] = _unquote(value)
    body = "\n".join(lines[end + 1 :]).strip()
    return meta, body


@dataclass
class Skill:
    name: str
    description: str
    body: str
    path: Path
    source: str  # "project" | "user"

    @property
    def root(self) -> Path:
        return self.path.parent


@dataclass
class SkillRegistry:
    roots: list[tuple[Path, str]] = field(default_factory=list)
    skills: dict[str, Skill] = field(default_factory=dict)
    load_errors: list[str] = field(default_factory=list)
    _by_lower: dict[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def default(cls, workspace: Path | str, home: Path | str | None = None) -> "SkillRegistry":
        home_dir = Path.home() if home is None else Path(home)
        registry = cls(
            [
                (Path(workspace).resolve() / SKILLS_DIR, "project"),
                (home_dir / SKILLS_DIR, "user"),
            ]
        )
        registry.reload()
        return registry

    def reload(self) -> None:
        found: dict[str, Skill] = {}
        by_lower: dict[str, str] = {}
        self.load_errors = []
        for root, source in self.roots:
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if not entry.is_dir():
                    continue
                skill_file = entry / SKILL_FILENAME
                if not skill_file.is_file():
                    continue
                try:
                    text = skill_file.read_text(encoding="utf-8")
                except OSError as exc:
                    self.load_errors.append(f"{skill_file}: {exc}")
                    continue
                meta, body = parse_frontmatter(text)
                name = (meta.get("name") or entry.name).strip()
                if not name or name.lower() in by_lower:
                    continue
                description = " ".join((meta.get("description") or "").split())
                found[name] = Skill(
                    name=name,
                    description=description,
                    body=body,
                    path=skill_file,
                    source=source,
                )
                by_lower[name.lower()] = name
        self.skills = found
        self._by_lower = by_lower

    def get(self, name: str) -> Skill | None:
        key = self._by_lower.get((name or "").strip().lower())
        return self.skills.get(key) if key else None

    def names(self) -> list[str]:
        return list(self.skills)

    def __bool__(self) -> bool:
        return bool(self.skills)

    def __len__(self) -> int:
        return len(self.skills)

    def catalog_lines(self) -> list[str]:
        lines = []
        for skill in self.skills.values():
            desc = skill.description or "(无描述)"
            if len(desc) > 300:
                desc = desc[:300] + "…"
            lines.append(f"- {skill.name} [{skill.source}]: {desc}")
        return lines

    def catalog_text(self) -> str:
        return "\n".join(self.catalog_lines())
