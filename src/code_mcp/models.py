"""Core data models and domain exceptions for Code Context MCP Server."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class CodeMcpError(Exception):
    """Base exception for all Code Context MCP errors."""


class ConfigurationError(CodeMcpError):
    """Raised when repository or server configuration is invalid."""


class StorageError(CodeMcpError):
    """Raised when SQLite storage operations fail."""


class EmbeddingError(CodeMcpError):
    """Raised when vector embedding generation fails."""


class IndexingError(CodeMcpError):
    """Raised when repository scanning or indexing fails critically."""


class SearchError(CodeMcpError):
    """Raised when a search or context lookup fails."""


class ChunkMetadata(BaseModel):
    """Structured metadata preserved for every indexed code chunk."""

    decorators: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    calls: list[str] = Field(default_factory=list)
    bases: list[str] = Field(default_factory=list)
    parameters: list[str] = Field(default_factory=list)
    return_type: str | None = None
    parent_symbol: str | None = None
    token_estimate: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class CodeChunk(BaseModel):
    """A structural unit of source code (class, method, function, block, etc.)."""

    chunk_id: str
    repo_id: str
    file_path: str
    language: str
    symbol_name: str
    qualified_name: str
    chunk_type: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    content: str
    content_hash: str
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class CodeRelationship(BaseModel):
    """Directed structural or dependency edge between code elements."""

    source_chunk_id: str
    source_symbol: str
    target_symbol: str
    target_chunk_id: str | None = None
    relation_type: Literal["contains", "inherits", "imports", "calls", "references"]
    file_path: str
    line_number: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexedFileRecord(BaseModel):
    """Tracking state for a scanned repository file."""

    file_path: str
    language: str = "unknown"
    sha256: str = ""
    size_bytes: int = 0
    mtime_ns: int = 0
    status: Literal["indexed", "skipped_unchanged", "unsupported", "error"] = "indexed"
    error_message: str | None = None
    chunk_count: int = 0
    last_indexed_at: str = Field(default_factory=utc_now_iso)


class KnowledgeNote(BaseModel):
    """Reusable note or architectural insight discovered about the codebase."""

    note_id: str
    repo_id: str
    title: str
    content: str
    category: str = "insight"
    file_paths: list[str] = Field(default_factory=list)
    symbols: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    usage_count: int = 0
    helpfulness_score: float = 1.0
    verified: bool = False
    stale: bool = False
    stale_reason: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class SearchResultItem(BaseModel):
    """Ranked code search result with metadata and score breakdown."""

    chunk_id: str
    file_path: str
    language: str
    symbol_name: str
    qualified_name: str
    chunk_type: str
    start_line: int
    end_line: int
    signature: str = ""
    docstring: str = ""
    snippet: str
    hybrid_score: float
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    match_reasons: list[str] = Field(default_factory=list)
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class KnowledgeSearchItem(BaseModel):
    """Ranked reusable knowledge note returned by search or context lookup."""

    note: KnowledgeNote
    score: float
    match_reasons: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Complete search response returned to CLI or MCP clients."""

    query: str
    mode: Literal["hybrid", "semantic", "keyword"]
    total_results: int
    results: list[SearchResultItem] = Field(default_factory=list)
    related_knowledge: list[KnowledgeSearchItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SyncSummary(BaseModel):
    """Summary of an index or incremental sync operation."""

    repo_id: str
    root_path: str
    incremental: bool = True
    files_scanned: int = 0
    files_indexed: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    files_unsupported: int = 0
    files_errored: int = 0
    chunks_added_or_updated: int = 0
    chunks_reused: int = 0
    chunks_removed: int = 0
    relationships_indexed: int = 0
    stale_notes_flagged: int = 0
    warnings: list[str] = Field(default_factory=list)
    errors: list[dict[str, str]] = Field(default_factory=list)
    duration_ms: float = 0.0
    completed_at: str = Field(default_factory=utc_now_iso)


class IndexStatusReport(BaseModel):
    """Visibility into repository indexing state, counts, and file errors."""

    repo_id: str
    root_path: str
    db_path: str
    status: str
    embedding_provider: str
    embedding_dim: int
    total_tracked_files: int = 0
    indexed_files: int = 0
    unsupported_files: int = 0
    error_files: int = 0
    total_chunks: int = 0
    total_relationships: int = 0
    total_knowledge_notes: int = 0
    languages: dict[str, int] = Field(default_factory=dict)
    last_indexed_at: str | None = None
    last_sync_summary: dict[str, Any] | None = None
    file_errors: list[dict[str, str]] = Field(default_factory=list)
