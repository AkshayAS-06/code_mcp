"""High-level orchestration engine for Code Context MCP Server."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np

from code_mcp.config import RepositoryConfig
from code_mcp.embeddings import EmbeddingProvider, create_embedding_provider
from code_mcp.models import (
    CodeChunk,
    ConfigurationError,
    EmbeddingError,
    IndexedFileRecord,
    IndexStatusReport,
    KnowledgeNote,
    KnowledgeSearchItem,
    SearchError,
    SearchResponse,
    SyncSummary,
    utc_now_iso,
)
from code_mcp.parser import parse_source_file
from code_mcp.scanner import scan_repository
from code_mcp.search import search_code_chunks, search_knowledge_notes
from code_mcp.storage import CodeContextStorage


class CodeContextEngine:
    """Coordinates repository configuration, incremental indexing, hybrid search, relationships, and knowledge."""

    def __init__(
        self,
        root_path: str | Path,
        db_path: str | None = None,
        config: RepositoryConfig | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.config = config or RepositoryConfig.load_or_create(root_path, db_path=db_path)
        self.storage = CodeContextStorage(self.config.db_path)
        self._embedder_init_error: str | None = None
        if embedder is not None:
            self.embedder = embedder
        else:
            try:
                self.embedder = create_embedding_provider(
                    provider_name=self.config.embedding_provider,
                    dimension=self.config.embedding_dim,
                    model=self.config.embedding_model,
                )
            except EmbeddingError as exc:
                # Fall back to local embedder while recording the configuration issue clearly
                self._embedder_init_error = str(exc)
                self.embedder = create_embedding_provider("local", dimension=self.config.embedding_dim)

        self.storage.upsert_repository(
            repo_id=self.config.repo_id or "",
            root_path=self.config.root_path,
            config_json=self.config.model_dump_json(),
            status=None,
            embedding_provider=self.embedder.provider_name,
            embedding_dim=self.embedder.dimension,
        )

    def close(self) -> None:
        self.storage.close()

    @classmethod
    def configure_repository(
        cls,
        root_path: str | Path,
        db_path: str | None = None,
        include_extensions: list[str] | None = None,
        exclude_dirs: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        respect_gitignore: bool | None = None,
        max_file_size_bytes: int | None = None,
        max_chunk_lines: int | None = None,
        chunk_overlap_lines: int | None = None,
        embedding_provider: str | None = None,
        embedding_dim: int | None = None,
        embedding_model: str | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> CodeContextEngine:
        """Configure a repository, persist `.code_mcp/config.json`, and initialize its storage."""
        cfg = RepositoryConfig.load_or_create(
            root_path,
            db_path=db_path,
            include_extensions=include_extensions,
            exclude_dirs=exclude_dirs,
            exclude_patterns=exclude_patterns,
            respect_gitignore=respect_gitignore,
            max_file_size_bytes=max_file_size_bytes,
            max_chunk_lines=max_chunk_lines,
            chunk_overlap_lines=chunk_overlap_lines,
            embedding_provider=embedding_provider,
            embedding_dim=embedding_dim,
            embedding_model=embedding_model,
        )
        cfg.save()
        return cls(root_path=cfg.root_path, config=cfg, embedder=embedder)

    # ------------------------------------------------------------------
    # Indexing & incremental synchronization
    # ------------------------------------------------------------------

    def index_repository(
        self, incremental: bool = True, force_reindex: bool = False
    ) -> SyncSummary:
        """Scan, parse, chunk, embed, and store the repository (incrementally by default)."""
        started = time.perf_counter()
        repo_id = self.config.repo_id or ""
        do_incremental = incremental and not force_reindex

        summary = SyncSummary(
            repo_id=repo_id,
            root_path=self.config.root_path,
            incremental=do_incremental,
        )
        if self._embedder_init_error:
            summary.warnings.append(
                f"Configured embedding provider fell back to local: {self._embedder_init_error}"
            )

        if not do_incremental:
            self.storage.clear_repo_index(repo_id)

        tracked = self.storage.get_tracked_files(repo_id) if do_incremental else {}
        scanned_files = scan_repository(self.config)
        summary.files_scanned = len(scanned_files)

        seen_paths: set[str] = set()
        changed_files: set[str] = set()
        now_iso = utc_now_iso()

        for sf in scanned_files:
            seen_paths.add(sf.rel_path)

            if sf.status == "unsupported":
                summary.files_unsupported += 1
                self.storage.upsert_file_record(
                    repo_id,
                    IndexedFileRecord(
                        file_path=sf.rel_path,
                        language=sf.language,
                        size_bytes=sf.size_bytes,
                        mtime_ns=sf.mtime_ns,
                        status="unsupported",
                        error_message=sf.error_message,
                        chunk_count=0,
                        last_indexed_at=now_iso,
                    ),
                )
                continue

            if sf.status == "error":
                summary.files_errored += 1
                summary.errors.append(
                    {"file_path": sf.rel_path, "error": sf.error_message or "Unknown read error"}
                )
                self.storage.upsert_file_record(
                    repo_id,
                    IndexedFileRecord(
                        file_path=sf.rel_path,
                        language=sf.language,
                        size_bytes=sf.size_bytes,
                        mtime_ns=sf.mtime_ns,
                        status="error",
                        error_message=sf.error_message,
                        chunk_count=0,
                        last_indexed_at=now_iso,
                    ),
                )
                continue

            prev = tracked.get(sf.rel_path)
            if (
                do_incremental
                and prev is not None
                and prev.status in {"indexed", "skipped_unchanged"}
                and prev.sha256 == sf.sha256
            ):
                summary.files_unchanged += 1
                continue

            changed_files.add(sf.rel_path)
            parse_res = parse_source_file(
                repo_id=repo_id,
                file_path=sf.rel_path,
                language=sf.language,
                content=sf.content or "",
                max_chunk_lines=self.config.max_chunk_lines,
                overlap_lines=self.config.chunk_overlap_lines,
            )
            summary.warnings.extend(parse_res.warnings)

            chunks = parse_res.chunks
            hashes = [c.content_hash for c in chunks]
            cached_vecs = (
                self.storage.get_cached_embeddings_by_hash(repo_id, hashes)
                if do_incremental
                else {}
            )

            embeddings: list[np.ndarray | None] = [None] * len(chunks)
            to_embed_indices: list[int] = []
            to_embed_texts: list[str] = []

            for idx, chunk in enumerate(chunks):
                cached = cached_vecs.get(chunk.content_hash)
                if cached is not None and cached.shape[0] == self.embedder.dimension:
                    embeddings[idx] = cached
                    summary.chunks_reused += 1
                else:
                    to_embed_indices.append(idx)
                    to_embed_texts.append(self.embedder.format_chunk_text(chunk))

            if to_embed_texts:
                try:
                    mat = self.embedder.embed_texts(to_embed_texts)
                    for row_i, chunk_idx in enumerate(to_embed_indices):
                        embeddings[chunk_idx] = mat[row_i]
                except Exception as exc:
                    err_msg = f"Embedding generation failed for {sf.rel_path}: {exc}"
                    summary.warnings.append(
                        f"{err_msg} (stored chunks with keyword FTS fallback)"
                    )
                    summary.errors.append({"file_path": sf.rel_path, "error": err_msg})

            self.storage.replace_file_chunks_and_relationships(
                repo_id=repo_id,
                file_path=sf.rel_path,
                chunks=chunks,
                embeddings=embeddings,
                relationships=parse_res.relationships,
            )
            self.storage.upsert_file_record(
                repo_id,
                IndexedFileRecord(
                    file_path=sf.rel_path,
                    language=sf.language,
                    sha256=sf.sha256,
                    size_bytes=sf.size_bytes,
                    mtime_ns=sf.mtime_ns,
                    status="indexed",
                    error_message="; ".join(parse_res.warnings) if parse_res.warnings else None,
                    chunk_count=len(chunks),
                    last_indexed_at=now_iso,
                ),
            )
            summary.files_indexed += 1
            summary.chunks_added_or_updated += len(to_embed_indices)
            summary.relationships_indexed += len(parse_res.relationships)

        # Detect and remove deleted files
        if do_incremental:
            for old_path in list(tracked.keys()):
                if old_path not in seen_paths:
                    removed_chunks = self.storage.delete_file_and_artifacts(repo_id, old_path)
                    summary.files_removed += 1
                    summary.chunks_removed += removed_chunks
                    changed_files.add(old_path)

        # Resolve cross-file relationships & check stale knowledge notes
        if changed_files or not do_incremental:
            self.storage.resolve_relationship_targets(repo_id)
        if do_incremental and changed_files:
            summary.stale_notes_flagged = self.storage.mark_notes_stale_for_files(
                repo_id, changed_files
            )

        summary.duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        summary.completed_at = utc_now_iso()

        repo_status = "indexed_with_warnings" if (summary.errors or summary.warnings) else "indexed"
        self.storage.upsert_repository(
            repo_id=repo_id,
            root_path=self.config.root_path,
            config_json=self.config.model_dump_json(),
            status=repo_status,
            embedding_provider=self.embedder.provider_name,
            embedding_dim=self.embedder.dimension,
            last_indexed_at=summary.completed_at,
            last_sync_summary=summary.model_dump(),
        )
        return summary

    def sync_repository(self) -> SyncSummary:
        """Incrementally detect and process repository changes."""
        return self.index_repository(incremental=True, force_reindex=False)

    def get_index_status(self) -> IndexStatusReport:
        """Return current repository indexing status, counts, and error details."""
        report = self.storage.get_status_report(self.config.repo_id or "")
        if report is None:
            raise ConfigurationError("Repository is not initialized in storage.")
        return report

    # ------------------------------------------------------------------
    # Search & context retrieval
    # ------------------------------------------------------------------

    def search_code(
        self,
        query: str,
        mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
        top_k: int = 10,
        language: str | None = None,
        chunk_type: str | None = None,
        file_pattern: str | None = None,
        include_knowledge: bool = True,
    ) -> SearchResponse:
        """Search indexed codebase using semantic, keyword, or hybrid ranking."""
        return search_code_chunks(
            storage=self.storage,
            embedder=self.embedder,
            repo_id=self.config.repo_id or "",
            query=query,
            mode=mode,
            top_k=top_k,
            language=language,
            chunk_type=chunk_type,
            file_pattern=file_pattern,
            include_knowledge=include_knowledge,
        )

    def get_code_context(
        self,
        chunk_id: str | None = None,
        file_path: str | None = None,
        symbol_name: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        context_lines: int = 8,
        include_related: bool = True,
    ) -> dict[str, Any]:
        """Retrieve complete source code for a selected chunk, symbol, or file line range."""
        repo_id = self.config.repo_id or ""
        chunk: CodeChunk | None = None

        if chunk_id:
            chunk = self.storage.get_chunk(chunk_id)
            if chunk is None:
                raise SearchError(f"Chunk '{chunk_id}' was not found in the index.")
        elif symbol_name:
            matches = self.storage.find_chunks_by_symbol_or_file(
                repo_id, symbol_name=symbol_name, file_path=file_path, limit=5
            )
            if not matches:
                raise SearchError(f"No indexed chunk found for symbol '{symbol_name}'.")
            chunk = matches[0]
        elif not file_path:
            raise SearchError(
                "Provide at least one of 'chunk_id', 'symbol_name', or 'file_path'."
            )

        target_rel_path = chunk.file_path if chunk else (file_path or "")
        abs_path = (Path(self.config.root_path) / target_rel_path).resolve()
        root_resolved = Path(self.config.root_path).resolve()
        if root_resolved not in abs_path.parents and abs_path != root_resolved:
            raise SearchError(f"Access outside repository root is not allowed: {target_rel_path}")

        file_lines: list[str] = []
        disk_error: str | None = None
        if abs_path.is_file():
            try:
                file_lines = abs_path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError) as exc:
                disk_error = f"Could not read source file from disk: {exc}"
        else:
            disk_error = f"Source file does not exist on disk: {target_rel_path}"

        if chunk is not None:
            s_line = start_line or chunk.start_line
            e_line = end_line or chunk.end_line
            full_code = (
                "\n".join(file_lines[max(0, s_line - 1) : min(len(file_lines), e_line)])
                if file_lines
                else chunk.content
            )
        else:
            if not file_lines:
                raise SearchError(disk_error or f"Unable to read {target_rel_path}")
            s_line = max(1, start_line or 1)
            e_line = min(len(file_lines), end_line or min(len(file_lines), s_line + 199))
            full_code = "\n".join(file_lines[s_line - 1 : e_line])

        before_ctx = ""
        after_ctx = ""
        if file_lines and context_lines > 0:
            before_start = max(0, s_line - 1 - context_lines)
            before_end = max(0, s_line - 1)
            if before_end > before_start:
                before_ctx = "\n".join(file_lines[before_start:before_end])
            after_start = min(len(file_lines), e_line)
            after_end = min(len(file_lines), e_line + context_lines)
            if after_end > after_start:
                after_ctx = "\n".join(file_lines[after_start:after_end])

        relationships: dict[str, Any] = {"outgoing": [], "incoming": []}
        if include_related and chunk is not None:
            relationships = self.storage.get_relationships_for_chunk(
                repo_id, chunk.chunk_id, chunk.symbol_name, chunk.qualified_name
            )
        elif include_related and target_rel_path:
            relationships = {
                "outgoing": self.storage.get_relationships_for_file(repo_id, target_rel_path),
                "incoming": [],
            }

        related_notes = search_knowledge_notes(
            self.storage,
            self.embedder,
            repo_id,
            query=(chunk.qualified_name if chunk else target_rel_path),
            file_path=target_rel_path,
            top_k=3,
        )

        return {
            "chunk_id": chunk.chunk_id if chunk else None,
            "file_path": target_rel_path,
            "language": chunk.language if chunk else "unknown",
            "symbol_name": chunk.symbol_name if chunk else None,
            "qualified_name": chunk.qualified_name if chunk else None,
            "chunk_type": chunk.chunk_type if chunk else "file_slice",
            "start_line": s_line,
            "end_line": e_line,
            "total_file_lines": len(file_lines),
            "signature": chunk.signature if chunk else "",
            "docstring": chunk.docstring if chunk else "",
            "metadata": chunk.metadata.model_dump() if chunk else {},
            "source_code": full_code,
            "before_context": before_ctx,
            "after_context": after_ctx,
            "relationships": relationships,
            "related_knowledge": [item.model_dump() for item in related_notes],
            "warnings": [disk_error] if disk_error else [],
        }

    # ------------------------------------------------------------------
    # Relationship & dependency exploration
    # ------------------------------------------------------------------

    def explore_related_code(
        self,
        chunk_id: str | None = None,
        symbol_name: str | None = None,
        file_path: str | None = None,
    ) -> dict[str, Any]:
        """Explore incoming/outgoing dependencies, callers, inheritance, and sibling code elements."""
        repo_id = self.config.repo_id or ""
        target_chunk: CodeChunk | None = None

        if chunk_id:
            target_chunk = self.storage.get_chunk(chunk_id)
            if target_chunk is None:
                raise SearchError(f"Chunk '{chunk_id}' not found.")
        elif symbol_name:
            matches = self.storage.find_chunks_by_symbol_or_file(
                repo_id, symbol_name=symbol_name, file_path=file_path, limit=5
            )
            if not matches:
                raise SearchError(f"Symbol '{symbol_name}' not found in index.")
            target_chunk = matches[0]
        elif not file_path:
            raise SearchError(
                "Provide 'chunk_id', 'symbol_name', or 'file_path' to explore related code."
            )

        if target_chunk is not None:
            rels = self.storage.get_relationships_for_chunk(
                repo_id,
                target_chunk.chunk_id,
                target_chunk.symbol_name,
                target_chunk.qualified_name,
            )
            file_rels = self.storage.get_relationships_for_file(repo_id, target_chunk.file_path)
            siblings = [
                {
                    "chunk_id": c.chunk_id,
                    "symbol_name": c.symbol_name,
                    "qualified_name": c.qualified_name,
                    "chunk_type": c.chunk_type,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "signature": c.signature,
                }
                for c in self.storage.find_chunks_by_symbol_or_file(
                    repo_id, file_path=target_chunk.file_path, limit=50
                )
                if c.chunk_id != target_chunk.chunk_id
            ]
        else:
            rels = {"outgoing": self.storage.get_relationships_for_file(repo_id, file_path or ""), "incoming": []}
            file_rels = rels["outgoing"]
            siblings = [
                {
                    "chunk_id": c.chunk_id,
                    "symbol_name": c.symbol_name,
                    "qualified_name": c.qualified_name,
                    "chunk_type": c.chunk_type,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "signature": c.signature,
                }
                for c in self.storage.find_chunks_by_symbol_or_file(
                    repo_id, file_path=file_path, limit=50
                )
            ]

        # Enrich edges with resolved target/source chunk summaries
        def _enrich(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
            enriched: list[dict[str, Any]] = []
            for edge in edges:
                item = dict(edge)
                tid = edge.get("target_chunk_id")
                sid = edge.get("source_chunk_id")
                if tid:
                    tc = self.storage.get_chunk(tid)
                    if tc:
                        item["target_location"] = {
                            "file_path": tc.file_path,
                            "start_line": tc.start_line,
                            "end_line": tc.end_line,
                            "signature": tc.signature,
                        }
                if sid:
                    sc = self.storage.get_chunk(sid)
                    if sc:
                        item["source_location"] = {
                            "file_path": sc.file_path,
                            "start_line": sc.start_line,
                            "end_line": sc.end_line,
                            "signature": sc.signature,
                        }
                enriched.append(item)
            return enriched

        file_imports = [r for r in file_rels if r["relation_type"] == "imports"]

        return {
            "target": (
                {
                    "chunk_id": target_chunk.chunk_id,
                    "file_path": target_chunk.file_path,
                    "symbol_name": target_chunk.symbol_name,
                    "qualified_name": target_chunk.qualified_name,
                    "chunk_type": target_chunk.chunk_type,
                    "start_line": target_chunk.start_line,
                    "end_line": target_chunk.end_line,
                    "signature": target_chunk.signature,
                }
                if target_chunk
                else {"file_path": file_path}
            ),
            "outgoing_dependencies": _enrich(rels["outgoing"]),
            "incoming_references": _enrich(rels["incoming"]),
            "file_imports": file_imports,
            "same_file_symbols": siblings,
        }

    # ------------------------------------------------------------------
    # Reusable knowledge base
    # ------------------------------------------------------------------

    def save_knowledge_note(
        self,
        title: str,
        content: str,
        category: str = "insight",
        file_paths: list[str] | None = None,
        symbols: list[str] | None = None,
        tags: list[str] | None = None,
        verified: bool = False,
        note_id: str | None = None,
    ) -> KnowledgeNote:
        """Store or update reusable codebase knowledge so context improves over time."""
        if not title.strip() or not content.strip():
            raise ConfigurationError("Knowledge note 'title' and 'content' cannot be empty.")
        repo_id = self.config.repo_id or ""
        now = utc_now_iso()
        existing = self.storage.get_knowledge_note(note_id) if note_id else None
        nid = note_id or hashlib.sha256(
            f"{repo_id}::{title.strip()}::{now}".encode("utf-8")
        ).hexdigest()[:16]

        note = KnowledgeNote(
            note_id=nid,
            repo_id=repo_id,
            title=title.strip(),
            content=content.strip(),
            category=category.strip() or "insight",
            file_paths=list(file_paths or []),
            symbols=list(symbols or []),
            tags=list(tags or []),
            usage_count=existing.usage_count if existing else 0,
            helpfulness_score=existing.helpfulness_score if existing else 1.0,
            verified=verified or (existing.verified if existing else False),
            stale=False,
            stale_reason=None,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )

        embed_text = "\n".join(
            [
                note.title,
                note.category,
                note.content,
                " ".join(note.tags),
                " ".join(note.symbols),
                " ".join(note.file_paths),
            ]
        )
        vec: np.ndarray | None = None
        try:
            vec = self.embedder.embed_query(embed_text)
        except Exception:
            vec = None

        self.storage.upsert_knowledge_note(note, vec)
        return note

    def search_knowledge(
        self,
        query: str = "",
        category: str | None = None,
        file_path: str | None = None,
        top_k: int = 5,
    ) -> list[KnowledgeSearchItem]:
        """Retrieve previously stored reusable knowledge notes."""
        return search_knowledge_notes(
            storage=self.storage,
            embedder=self.embedder,
            repo_id=self.config.repo_id or "",
            query=query,
            category=category,
            file_path=file_path,
            top_k=top_k,
        )

    def rate_knowledge_note(
        self,
        note_id: str,
        helpfulness_delta: float = 1.0,
        verified: bool | None = None,
        updated_content: str | None = None,
        clear_stale: bool = False,
    ) -> KnowledgeNote:
        """Refine, verify, or rate a knowledge note so future retrieval ranks better insights higher."""
        note = self.storage.get_knowledge_note(note_id)
        if note is None:
            raise SearchError(f"Knowledge note '{note_id}' not found.")

        note.helpfulness_score = round(max(0.0, note.helpfulness_score + helpfulness_delta), 3)
        if verified is not None:
            note.verified = verified
        if updated_content is not None and updated_content.strip():
            note.content = updated_content.strip()
            note.stale = False
            note.stale_reason = None
        if clear_stale:
            note.stale = False
            note.stale_reason = None
        note.updated_at = utc_now_iso()

        vec: np.ndarray | None = None
        try:
            embed_text = "\n".join(
                [
                    note.title,
                    note.category,
                    note.content,
                    " ".join(note.tags),
                    " ".join(note.symbols),
                ]
            )
            vec = self.embedder.embed_query(embed_text)
        except Exception:
            vec = None

        self.storage.upsert_knowledge_note(note, vec)
        return note
