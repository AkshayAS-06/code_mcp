"""Configuration management for Code Context MCP Server."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from code_mcp.models import ConfigurationError

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".sql": "sql",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
}

DEFAULT_IGNORED_DIRS: set[str] = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".code_mcp",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    ".idea",
    ".vscode",
    "coverage",
    ".tox",
    ".eggs",
}

DEFAULT_EXCLUDE_PATTERNS: list[str] = [
    "*.min.js",
    "*.min.css",
    "*.lock",
    "package-lock.json",
    "*.pyc",
    "*.pyo",
    "*.so",
    "*.dylib",
    "*.dll",
    "*.exe",
    "*.bin",
    "*.db",
    "*.sqlite",
    "*.sqlite3",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.ico",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
]


def derive_repo_id(root_path: str | Path) -> str:
    """Create a deterministic short identifier from a canonical repository path."""
    resolved = Path(root_path).expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
    slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in resolved.name).strip("-")
    slug = slug or "repo"
    return f"{slug}-{digest}"


class RepositoryConfig(BaseModel):
    """Configuration for indexing and querying a local source-code repository."""

    root_path: str
    repo_id: str | None = None
    db_path: str | None = None
    include_extensions: list[str] = Field(
        default_factory=lambda: sorted(EXTENSION_LANGUAGE_MAP.keys())
    )
    exclude_dirs: list[str] = Field(default_factory=lambda: sorted(DEFAULT_IGNORED_DIRS))
    exclude_patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDE_PATTERNS))
    respect_gitignore: bool = True
    max_file_size_bytes: int = 1_048_576
    max_chunk_lines: int = 120
    chunk_overlap_lines: int = 15
    embedding_provider: str = Field(
        default_factory=lambda: os.environ.get("CODE_MCP_EMBEDDING_PROVIDER", "local")
    )
    embedding_dim: int = 384
    embedding_model: str | None = Field(
        default_factory=lambda: os.environ.get("CODE_MCP_EMBEDDING_MODEL")
    )

    @field_validator("root_path")
    @classmethod
    def validate_root_path(cls, value: str) -> str:
        resolved = Path(value).expanduser().resolve()
        if not resolved.exists():
            raise ValueError(f"Repository path does not exist: {resolved}")
        if not resolved.is_dir():
            raise ValueError(f"Repository path is not a directory: {resolved}")
        return str(resolved)

    @field_validator("include_extensions")
    @classmethod
    def normalize_extensions(cls, exts: list[str]) -> list[str]:
        normalized = []
        for ext in exts:
            ext = ext.strip().lower()
            if ext and not ext.startswith("."):
                ext = f".{ext}"
            if ext:
                normalized.append(ext)
        return sorted(set(normalized))

    def model_post_init(self, __context: object) -> None:
        if not self.repo_id:
            self.repo_id = derive_repo_id(self.root_path)
        if not self.db_path:
            env_db = os.environ.get("CODE_MCP_DB_PATH")
            if env_db:
                self.db_path = str(Path(env_db).expanduser().resolve())
            else:
                self.db_path = str(Path(self.root_path) / ".code_mcp" / "index.db")
        else:
            self.db_path = str(Path(self.db_path).expanduser().resolve())

    @property
    def config_file_path(self) -> Path:
        return Path(self.root_path) / ".code_mcp" / "config.json"

    def save(self) -> Path:
        """Persist repository configuration inside `<root>/.code_mcp/config.json`."""
        target = self.config_file_path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        except OSError as exc:
            raise ConfigurationError(
                f"Failed to save repository configuration to {target}: {exc}"
            ) from exc
        return target

    @classmethod
    def load_or_create(
        cls,
        root_path: str | Path,
        db_path: str | None = None,
        **overrides: object,
    ) -> RepositoryConfig:
        """Load `<root>/.code_mcp/config.json` if present, or build a new config."""
        resolved_root = Path(root_path).expanduser().resolve()
        if not resolved_root.exists() or not resolved_root.is_dir():
            raise ConfigurationError(
                f"Invalid repository directory: {resolved_root}"
            )
        config_file = resolved_root / ".code_mcp" / "config.json"
        data: dict[str, object] = {}
        if config_file.exists():
            try:
                data = json.loads(config_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigurationError(
                    f"Corrupted configuration file at {config_file}: {exc}"
                ) from exc

        data["root_path"] = str(resolved_root)
        if db_path is not None:
            data["db_path"] = db_path
        for key, value in overrides.items():
            if value is not None:
                data[key] = value
        try:
            return cls(**data)
        except Exception as exc:
            raise ConfigurationError(f"Invalid repository configuration: {exc}") from exc
