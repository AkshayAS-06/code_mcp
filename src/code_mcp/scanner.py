"""Repository file discovery, filtering, and change-detection hashing."""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

from code_mcp.config import EXTENSION_LANGUAGE_MAP, RepositoryConfig


@dataclass
class ScannedFile:
    """Result of inspecting a single file in the target repository."""

    rel_path: str
    abs_path: Path
    language: str
    size_bytes: int
    mtime_ns: int
    sha256: str = ""
    content: str | None = None
    status: str = "supported"  # supported | unsupported | error
    error_message: str | None = None


def _load_gitignore_patterns(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return []
    try:
        lines = gitignore.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    patterns: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue
        patterns.append(line.rstrip("/"))
    return patterns


def _matches_any_pattern(rel_path: str, name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        clean = pat.lstrip("/")
        if not clean:
            continue
        if fnmatch.fnmatch(name, clean) or fnmatch.fnmatch(rel_path, clean):
            return True
        if clean in rel_path.split("/"):
            return True
        if rel_path.startswith(f"{clean}/"):
            return True
    return False


def _is_binary_bytes(raw: bytes) -> bool:
    if not raw:
        return False
    sample = raw[:4096]
    if b"\x00" in sample:
        return True
    # Heuristic: high proportion of non-text control bytes
    text_bytes = set(range(32, 127)) | {9, 10, 13, 12}
    non_text = sum(1 for b in sample if b < 128 and b not in text_bytes)
    return (non_text / len(sample)) > 0.30


def scan_repository(config: RepositoryConfig) -> list[ScannedFile]:
    """Scan a repository directory and classify supported, unsupported, and errored files."""
    root = Path(config.root_path).resolve()
    excluded_dirs = set(config.exclude_dirs)
    exclude_patterns = list(config.exclude_patterns)
    if config.respect_gitignore:
        exclude_patterns.extend(_load_gitignore_patterns(root))

    allowed_exts = set(config.include_extensions)
    scanned: list[ScannedFile] = []

    for dirpath, dirnames, filenames in os.walk(root):
        current_dir = Path(dirpath)
        rel_dir = current_dir.relative_to(root)
        rel_dir_str = "" if str(rel_dir) == "." else rel_dir.as_posix()

        # Prune excluded directories in-place
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in excluded_dirs:
                continue
            d_rel = f"{rel_dir_str}/{dname}" if rel_dir_str else dname
            if _matches_any_pattern(d_rel, dname, exclude_patterns):
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            rel_path = f"{rel_dir_str}/{fname}" if rel_dir_str else fname
            abs_path = current_dir / fname

            if _matches_any_pattern(rel_path, fname, exclude_patterns):
                continue

            try:
                stat = abs_path.stat()
            except OSError as exc:
                scanned.append(
                    ScannedFile(
                        rel_path=rel_path,
                        abs_path=abs_path,
                        language="unknown",
                        size_bytes=0,
                        mtime_ns=0,
                        status="error",
                        error_message=f"Unable to stat file: {exc}",
                    )
                )
                continue

            ext = abs_path.suffix.lower()
            language = EXTENSION_LANGUAGE_MAP.get(ext, "unknown")

            if ext not in allowed_exts or language == "unknown":
                scanned.append(
                    ScannedFile(
                        rel_path=rel_path,
                        abs_path=abs_path,
                        language="unknown",
                        size_bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        status="unsupported",
                        error_message=f"Unsupported file extension '{ext or '(none)'}'",
                    )
                )
                continue

            if stat.st_size > config.max_file_size_bytes:
                scanned.append(
                    ScannedFile(
                        rel_path=rel_path,
                        abs_path=abs_path,
                        language=language,
                        size_bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        status="unsupported",
                        error_message=(
                            f"File size ({stat.st_size} bytes) exceeds limit "
                            f"({config.max_file_size_bytes} bytes)"
                        ),
                    )
                )
                continue

            try:
                raw_bytes = abs_path.read_bytes()
            except OSError as exc:
                scanned.append(
                    ScannedFile(
                        rel_path=rel_path,
                        abs_path=abs_path,
                        language=language,
                        size_bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        status="error",
                        error_message=f"Failed to read file: {exc}",
                    )
                )
                continue

            if _is_binary_bytes(raw_bytes):
                scanned.append(
                    ScannedFile(
                        rel_path=rel_path,
                        abs_path=abs_path,
                        language=language,
                        size_bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        status="unsupported",
                        error_message="Binary content detected; skipped",
                    )
                )
                continue

            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                scanned.append(
                    ScannedFile(
                        rel_path=rel_path,
                        abs_path=abs_path,
                        language=language,
                        size_bytes=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                        status="error",
                        error_message=f"Invalid UTF-8 encoding: {exc}",
                    )
                )
                continue

            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            scanned.append(
                ScannedFile(
                    rel_path=rel_path,
                    abs_path=abs_path,
                    language=language,
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    sha256=sha256,
                    content=text,
                    status="supported",
                )
            )

    return scanned
