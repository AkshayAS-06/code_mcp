"""SQLite + FTS5 + vector embedding storage backend."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from code_mcp.models import (
    ChunkMetadata,
    CodeChunk,
    CodeRelationship,
    IndexedFileRecord,
    IndexStatusReport,
    KnowledgeNote,
    StorageError,
    utc_now_iso,
)

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def expand_code_terms(text: str) -> str:
    """Split camelCase and snake_case identifiers into searchable tokens while keeping originals."""
    if not text:
        return ""
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)
    expanded: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok not in seen:
            expanded.append(tok)
            seen.add(tok)
        snake_parts = [p for p in tok.split("_") if p]
        for part in snake_parts:
            camel_parts = _CAMEL_RE.sub(" ", part).split()
            for sub in [part, *camel_parts]:
                low = sub.lower()
                if len(low) >= 2 and low not in seen:
                    expanded.append(low)
                    seen.add(low)
    return " ".join(expanded)


def vector_to_blob(vec: np.ndarray | None) -> bytes | None:
    """Serialize a 1D float32 numpy array into bytes."""
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def blob_to_vector(blob: bytes | None) -> np.ndarray | None:
    """Deserialize bytes back into a 1D float32 numpy array."""
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32)


class CodeContextStorage:
    """Persistent SQLite storage for repository files, chunks, embeddings, relationships, and knowledge."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._init_schema()
        except (sqlite3.Error, OSError) as exc:
            raise StorageError(f"Failed to initialize database at {self.db_path}: {exc}") from exc

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:
            pass

    def _init_schema(self) -> None:
        try:
            with self._conn:
                self._conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS repositories (
                        repo_id TEXT PRIMARY KEY,
                        root_path TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'configured',
                        embedding_provider TEXT NOT NULL DEFAULT 'local',
                        embedding_dim INTEGER NOT NULL DEFAULT 384,
                        last_indexed_at TEXT,
                        last_sync_summary_json TEXT
                    );

                    CREATE TABLE IF NOT EXISTS files (
                        repo_id TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        language TEXT NOT NULL,
                        sha256 TEXT NOT NULL DEFAULT '',
                        size_bytes INTEGER NOT NULL DEFAULT 0,
                        mtime_ns INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL,
                        error_message TEXT,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        last_indexed_at TEXT NOT NULL,
                        PRIMARY KEY (repo_id, file_path)
                    );

                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id TEXT PRIMARY KEY,
                        repo_id TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        language TEXT NOT NULL,
                        symbol_name TEXT NOT NULL,
                        qualified_name TEXT NOT NULL,
                        chunk_type TEXT NOT NULL,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        signature TEXT NOT NULL DEFAULT '',
                        docstring TEXT NOT NULL DEFAULT '',
                        content TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        embedding BLOB
                    );

                    CREATE INDEX IF NOT EXISTS idx_chunks_repo_file
                        ON chunks(repo_id, file_path);
                    CREATE INDEX IF NOT EXISTS idx_chunks_repo_symbol
                        ON chunks(repo_id, symbol_name);
                    CREATE INDEX IF NOT EXISTS idx_chunks_repo_qname
                        ON chunks(repo_id, qualified_name);
                    CREATE INDEX IF NOT EXISTS idx_chunks_content_hash
                        ON chunks(repo_id, content_hash);

                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        repo_id UNINDEXED,
                        file_path,
                        symbol_name,
                        qualified_name,
                        signature,
                        docstring,
                        search_terms,
                        content,
                        tokenize='porter unicode61'
                    );

                    CREATE TABLE IF NOT EXISTS relationships (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        repo_id TEXT NOT NULL,
                        source_chunk_id TEXT NOT NULL,
                        source_symbol TEXT NOT NULL,
                        target_symbol TEXT NOT NULL,
                        target_chunk_id TEXT,
                        relation_type TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        line_number INTEGER NOT NULL DEFAULT 0,
                        metadata_json TEXT NOT NULL DEFAULT '{}'
                    );

                    CREATE INDEX IF NOT EXISTS idx_rel_repo_src
                        ON relationships(repo_id, source_chunk_id);
                    CREATE INDEX IF NOT EXISTS idx_rel_repo_tgt
                        ON relationships(repo_id, target_chunk_id);
                    CREATE INDEX IF NOT EXISTS idx_rel_repo_sym
                        ON relationships(repo_id, source_symbol, target_symbol);

                    CREATE TABLE IF NOT EXISTS knowledge_notes (
                        note_id TEXT PRIMARY KEY,
                        repo_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        category TEXT NOT NULL DEFAULT 'insight',
                        file_paths_json TEXT NOT NULL DEFAULT '[]',
                        symbols_json TEXT NOT NULL DEFAULT '[]',
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        usage_count INTEGER NOT NULL DEFAULT 0,
                        helpfulness_score REAL NOT NULL DEFAULT 1.0,
                        verified INTEGER NOT NULL DEFAULT 0,
                        stale INTEGER NOT NULL DEFAULT 0,
                        stale_reason TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        embedding BLOB
                    );

                    CREATE INDEX IF NOT EXISTS idx_knowledge_repo
                        ON knowledge_notes(repo_id);

                    CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                        note_id UNINDEXED,
                        repo_id UNINDEXED,
                        title,
                        content,
                        category,
                        tags,
                        symbols,
                        file_paths,
                        tokenize='porter unicode61'
                    );
                    """
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to create database schema: {exc}") from exc

    # ------------------------------------------------------------------
    # Repository state
    # ------------------------------------------------------------------

    def upsert_repository(
        self,
        repo_id: str,
        root_path: str,
        config_json: str,
        status: str | None,
        embedding_provider: str,
        embedding_dim: int,
        last_indexed_at: str | None = None,
        last_sync_summary: dict[str, Any] | None = None,
    ) -> None:
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO repositories (
                        repo_id, root_path, config_json, status,
                        embedding_provider, embedding_dim, last_indexed_at, last_sync_summary_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(repo_id) DO UPDATE SET
                        root_path = excluded.root_path,
                        config_json = excluded.config_json,
                        status = COALESCE(?, repositories.status),
                        embedding_provider = excluded.embedding_provider,
                        embedding_dim = excluded.embedding_dim,
                        last_indexed_at = COALESCE(excluded.last_indexed_at, repositories.last_indexed_at),
                        last_sync_summary_json = COALESCE(excluded.last_sync_summary_json, repositories.last_sync_summary_json)
                    """,
                    (
                        repo_id,
                        root_path,
                        config_json,
                        status or "configured",
                        embedding_provider,
                        embedding_dim,
                        last_indexed_at,
                        json.dumps(last_sync_summary) if last_sync_summary is not None else None,
                        status,
                    ),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to save repository metadata: {exc}") from exc

    def get_repository(self, repo_id: str) -> dict[str, Any] | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM repositories WHERE repo_id = ?", (repo_id,)
            ).fetchone()
            return dict(row) if row else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to load repository metadata: {exc}") from exc

    # ------------------------------------------------------------------
    # File tracking
    # ------------------------------------------------------------------

    def get_tracked_files(self, repo_id: str) -> dict[str, IndexedFileRecord]:
        try:
            rows = self._conn.execute(
                "SELECT * FROM files WHERE repo_id = ?", (repo_id,)
            ).fetchall()
            result: dict[str, IndexedFileRecord] = {}
            for r in rows:
                result[r["file_path"]] = IndexedFileRecord(
                    file_path=r["file_path"],
                    language=r["language"],
                    sha256=r["sha256"],
                    size_bytes=r["size_bytes"],
                    mtime_ns=r["mtime_ns"],
                    status=r["status"],
                    error_message=r["error_message"],
                    chunk_count=r["chunk_count"],
                    last_indexed_at=r["last_indexed_at"],
                )
            return result
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to fetch tracked files: {exc}") from exc

    def upsert_file_record(self, repo_id: str, record: IndexedFileRecord) -> None:
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO files (
                        repo_id, file_path, language, sha256, size_bytes, mtime_ns,
                        status, error_message, chunk_count, last_indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(repo_id, file_path) DO UPDATE SET
                        language = excluded.language,
                        sha256 = excluded.sha256,
                        size_bytes = excluded.size_bytes,
                        mtime_ns = excluded.mtime_ns,
                        status = excluded.status,
                        error_message = excluded.error_message,
                        chunk_count = excluded.chunk_count,
                        last_indexed_at = excluded.last_indexed_at
                    """,
                    (
                        repo_id,
                        record.file_path,
                        record.language,
                        record.sha256,
                        record.size_bytes,
                        record.mtime_ns,
                        record.status,
                        record.error_message,
                        record.chunk_count,
                        record.last_indexed_at,
                    ),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to upsert file record {record.file_path}: {exc}") from exc

    def delete_file_and_artifacts(self, repo_id: str, file_path: str) -> int:
        """Delete a file record along with its chunks, FTS entries, and outgoing relationships."""
        try:
            with self._conn:
                chunk_ids = [
                    r["chunk_id"]
                    for r in self._conn.execute(
                        "SELECT chunk_id FROM chunks WHERE repo_id = ? AND file_path = ?",
                        (repo_id, file_path),
                    ).fetchall()
                ]
                self._conn.execute(
                    "DELETE FROM chunks_fts WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )
                self._conn.execute(
                    "DELETE FROM chunks WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )
                self._conn.execute(
                    "DELETE FROM relationships WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )
                self._conn.execute(
                    "DELETE FROM files WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )
                return len(chunk_ids)
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to delete file data for {file_path}: {exc}") from exc

    def clear_repo_index(self, repo_id: str) -> None:
        """Remove all indexed files, chunks, and relationships for a repository (preserves knowledge notes)."""
        try:
            with self._conn:
                self._conn.execute("DELETE FROM chunks_fts WHERE repo_id = ?", (repo_id,))
                self._conn.execute("DELETE FROM chunks WHERE repo_id = ?", (repo_id,))
                self._conn.execute("DELETE FROM relationships WHERE repo_id = ?", (repo_id,))
                self._conn.execute("DELETE FROM files WHERE repo_id = ?", (repo_id,))
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to clear index for repository {repo_id}: {exc}") from exc

    # ------------------------------------------------------------------
    # Chunks & embeddings
    # ------------------------------------------------------------------

    def get_cached_embeddings_by_hash(
        self, repo_id: str, content_hashes: list[str]
    ) -> dict[str, np.ndarray]:
        """Return existing embeddings keyed by content_hash so unchanged chunks aren't re-embedded."""
        if not content_hashes:
            return {}
        try:
            placeholders = ",".join("?" for _ in content_hashes)
            rows = self._conn.execute(
                f"""
                SELECT content_hash, embedding FROM chunks
                WHERE repo_id = ? AND embedding IS NOT NULL
                  AND content_hash IN ({placeholders})
                """,
                [repo_id, *content_hashes],
            ).fetchall()
            cached: dict[str, np.ndarray] = {}
            for row in rows:
                vec = blob_to_vector(row["embedding"])
                if vec is not None:
                    cached[row["content_hash"]] = vec
            return cached
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to look up cached chunk embeddings: {exc}") from exc

    def replace_file_chunks_and_relationships(
        self,
        repo_id: str,
        file_path: str,
        chunks: list[CodeChunk],
        embeddings: list[np.ndarray | None],
        relationships: list[CodeRelationship],
    ) -> None:
        """Atomically replace all chunks, FTS rows, and relationships for a single file."""
        if len(chunks) != len(embeddings):
            raise StorageError("Chunks and embeddings length mismatch")
        try:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM chunks_fts WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )
                self._conn.execute(
                    "DELETE FROM chunks WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )
                self._conn.execute(
                    "DELETE FROM relationships WHERE repo_id = ? AND file_path = ?",
                    (repo_id, file_path),
                )

                for chunk, vec in zip(chunks, embeddings):
                    self._conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, repo_id, file_path, language, symbol_name, qualified_name,
                            chunk_type, start_line, end_line, signature, docstring,
                            content, content_hash, metadata_json, embedding
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            repo_id,
                            chunk.file_path,
                            chunk.language,
                            chunk.symbol_name,
                            chunk.qualified_name,
                            chunk.chunk_type,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.signature,
                            chunk.docstring,
                            chunk.content,
                            chunk.content_hash,
                            chunk.metadata.model_dump_json(),
                            vector_to_blob(vec),
                        ),
                    )
                    terms = expand_code_terms(
                        f"{chunk.symbol_name} {chunk.qualified_name} {chunk.signature} {chunk.docstring} {chunk.content}"
                    )
                    self._conn.execute(
                        """
                        INSERT INTO chunks_fts (
                            chunk_id, repo_id, file_path, symbol_name, qualified_name,
                            signature, docstring, search_terms, content
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            repo_id,
                            chunk.file_path,
                            chunk.symbol_name,
                            chunk.qualified_name,
                            chunk.signature,
                            chunk.docstring,
                            terms,
                            chunk.content,
                        ),
                    )

                for rel in relationships:
                    self._conn.execute(
                        """
                        INSERT INTO relationships (
                            repo_id, source_chunk_id, source_symbol, target_symbol,
                            target_chunk_id, relation_type, file_path, line_number, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            repo_id,
                            rel.source_chunk_id,
                            rel.source_symbol,
                            rel.target_symbol,
                            rel.target_chunk_id,
                            rel.relation_type,
                            rel.file_path,
                            rel.line_number,
                            json.dumps(rel.metadata),
                        ),
                    )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to store chunks for {file_path}: {exc}") from exc

    def resolve_relationship_targets(self, repo_id: str) -> None:
        """Resolve `target_chunk_id` for relationships matching indexed symbol/qualified names."""
        try:
            with self._conn:
                chunk_rows = self._conn.execute(
                    "SELECT chunk_id, symbol_name, qualified_name, file_path FROM chunks WHERE repo_id = ?",
                    (repo_id,),
                ).fetchall()
                by_qname: dict[str, str] = {}
                by_name: dict[str, list[str]] = {}
                for r in chunk_rows:
                    by_qname[r["qualified_name"]] = r["chunk_id"]
                    by_name.setdefault(r["symbol_name"], []).append(r["chunk_id"])

                rel_rows = self._conn.execute(
                    "SELECT id, target_symbol, target_chunk_id FROM relationships WHERE repo_id = ?",
                    (repo_id,),
                ).fetchall()
                for rel in rel_rows:
                    if rel["target_chunk_id"]:
                        continue
                    target_sym = rel["target_symbol"]
                    resolved = by_qname.get(target_sym)
                    if not resolved:
                        short_sym = target_sym.split(".")[-1]
                        candidates = by_name.get(short_sym) or by_name.get(target_sym)
                        if candidates and len(candidates) == 1:
                            resolved = candidates[0]
                    if resolved:
                        self._conn.execute(
                            "UPDATE relationships SET target_chunk_id = ? WHERE id = ?",
                            (resolved, rel["id"]),
                        )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to resolve relationships: {exc}") from exc

    def _row_to_chunk(self, row: sqlite3.Row) -> CodeChunk:
        return CodeChunk(
            chunk_id=row["chunk_id"],
            repo_id=row["repo_id"],
            file_path=row["file_path"],
            language=row["language"],
            symbol_name=row["symbol_name"],
            qualified_name=row["qualified_name"],
            chunk_type=row["chunk_type"],
            start_line=row["start_line"],
            end_line=row["end_line"],
            signature=row["signature"],
            docstring=row["docstring"],
            content=row["content"],
            content_hash=row["content_hash"],
            metadata=ChunkMetadata.model_validate_json(row["metadata_json"]),
        )

    def get_chunk(self, chunk_id: str) -> CodeChunk | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)
            ).fetchone()
            return self._row_to_chunk(row) if row else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to fetch chunk {chunk_id}: {exc}") from exc

    def get_chunks_for_search(
        self,
        repo_id: str,
        language: str | None = None,
        chunk_type: str | None = None,
        file_pattern: str | None = None,
    ) -> list[tuple[CodeChunk, np.ndarray | None]]:
        """Load filtered chunks and embeddings for semantic search."""
        try:
            clauses = ["repo_id = ?"]
            params: list[Any] = [repo_id]
            if language:
                clauses.append("LOWER(language) = LOWER(?)")
                params.append(language)
            if chunk_type:
                clauses.append("LOWER(chunk_type) = LOWER(?)")
                params.append(chunk_type)
            if file_pattern:
                clauses.append("file_path LIKE ?")
                params.append(f"%{file_pattern}%")
            sql = f"SELECT * FROM chunks WHERE {' AND '.join(clauses)}"
            rows = self._conn.execute(sql, params).fetchall()
            return [(self._row_to_chunk(r), blob_to_vector(r["embedding"])) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to load chunks for search: {exc}") from exc

    def fts_search_chunks(
        self,
        repo_id: str,
        fts_query: str,
        limit: int = 50,
        language: str | None = None,
        chunk_type: str | None = None,
        file_pattern: str | None = None,
    ) -> list[tuple[CodeChunk, float]]:
        """Perform FTS5 BM25 keyword search over chunks."""
        if not fts_query.strip():
            return []
        try:
            clauses = ["chunks_fts MATCH ?", "c.repo_id = ?"]
            params: list[Any] = [fts_query, repo_id]
            if language:
                clauses.append("LOWER(c.language) = LOWER(?)")
                params.append(language)
            if chunk_type:
                clauses.append("LOWER(c.chunk_type) = LOWER(?)")
                params.append(chunk_type)
            if file_pattern:
                clauses.append("c.file_path LIKE ?")
                params.append(f"%{file_pattern}%")
            params.append(limit)
            sql = f"""
                SELECT c.*, bm25(chunks_fts, 2.0, 4.0, 5.0, 3.0, 2.0, 2.5, 1.0) AS rank
                FROM chunks_fts
                JOIN chunks c ON chunks_fts.chunk_id = c.chunk_id
                WHERE {' AND '.join(clauses)}
                ORDER BY rank ASC
                LIMIT ?
            """
            rows = self._conn.execute(sql, params).fetchall()
            # SQLite bm25() returns negative values where smaller (more negative) is better.
            return [(self._row_to_chunk(r), float(-r["rank"])) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Keyword search query failed: {exc}") from exc

    def find_chunks_by_symbol_or_file(
        self,
        repo_id: str,
        symbol_name: str | None = None,
        file_path: str | None = None,
        limit: int = 20,
    ) -> list[CodeChunk]:
        try:
            clauses = ["repo_id = ?"]
            params: list[Any] = [repo_id]
            if symbol_name:
                clauses.append("(symbol_name = ? OR qualified_name = ? OR qualified_name LIKE ?)")
                params.extend([symbol_name, symbol_name, f"%.{symbol_name}"])
            if file_path:
                clauses.append("file_path = ?")
                params.append(file_path)
            params.append(limit)
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE {' AND '.join(clauses)} ORDER BY file_path, start_line LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_chunk(r) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to find chunks: {exc}") from exc

    # ------------------------------------------------------------------
    # Relationships
    # ------------------------------------------------------------------

    def get_relationships_for_chunk(
        self, repo_id: str, chunk_id: str, symbol_name: str, qualified_name: str
    ) -> dict[str, list[dict[str, Any]]]:
        """Return outgoing and incoming relationships for a chunk/symbol."""
        try:
            outgoing_rows = self._conn.execute(
                """
                SELECT * FROM relationships
                WHERE repo_id = ? AND (source_chunk_id = ? OR source_symbol IN (?, ?))
                ORDER BY line_number ASC
                """,
                (repo_id, chunk_id, symbol_name, qualified_name),
            ).fetchall()

            incoming_rows = self._conn.execute(
                """
                SELECT * FROM relationships
                WHERE repo_id = ? AND (
                    target_chunk_id = ?
                    OR target_symbol IN (?, ?)
                    OR target_symbol LIKE ?
                )
                ORDER BY file_path, line_number ASC
                """,
                (repo_id, chunk_id, symbol_name, qualified_name, f"%.{symbol_name}"),
            ).fetchall()

            def _serialize(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
                out = []
                for r in rows:
                    out.append(
                        {
                            "source_chunk_id": r["source_chunk_id"],
                            "source_symbol": r["source_symbol"],
                            "target_symbol": r["target_symbol"],
                            "target_chunk_id": r["target_chunk_id"],
                            "relation_type": r["relation_type"],
                            "file_path": r["file_path"],
                            "line_number": r["line_number"],
                            "metadata": json.loads(r["metadata_json"]),
                        }
                    )
                return out

            return {
                "outgoing": _serialize(outgoing_rows),
                "incoming": _serialize(incoming_rows),
            }
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to query relationships: {exc}") from exc

    def get_relationships_for_file(self, repo_id: str, file_path: str) -> list[dict[str, Any]]:
        try:
            rows = self._conn.execute(
                "SELECT * FROM relationships WHERE repo_id = ? AND file_path = ? ORDER BY line_number ASC",
                (repo_id, file_path),
            ).fetchall()
            return [
                {
                    "source_chunk_id": r["source_chunk_id"],
                    "source_symbol": r["source_symbol"],
                    "target_symbol": r["target_symbol"],
                    "target_chunk_id": r["target_chunk_id"],
                    "relation_type": r["relation_type"],
                    "file_path": r["file_path"],
                    "line_number": r["line_number"],
                    "metadata": json.loads(r["metadata_json"]),
                }
                for r in rows
            ]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to query file relationships: {exc}") from exc

    # ------------------------------------------------------------------
    # Knowledge base (reusable notes improving over time)
    # ------------------------------------------------------------------

    def _row_to_note(self, row: sqlite3.Row) -> KnowledgeNote:
        return KnowledgeNote(
            note_id=row["note_id"],
            repo_id=row["repo_id"],
            title=row["title"],
            content=row["content"],
            category=row["category"],
            file_paths=json.loads(row["file_paths_json"]),
            symbols=json.loads(row["symbols_json"]),
            tags=json.loads(row["tags_json"]),
            usage_count=row["usage_count"],
            helpfulness_score=row["helpfulness_score"],
            verified=bool(row["verified"]),
            stale=bool(row["stale"]),
            stale_reason=row["stale_reason"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def upsert_knowledge_note(
        self, note: KnowledgeNote, embedding: np.ndarray | None
    ) -> None:
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO knowledge_notes (
                        note_id, repo_id, title, content, category,
                        file_paths_json, symbols_json, tags_json,
                        usage_count, helpfulness_score, verified, stale, stale_reason,
                        created_at, updated_at, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(note_id) DO UPDATE SET
                        title = excluded.title,
                        content = excluded.content,
                        category = excluded.category,
                        file_paths_json = excluded.file_paths_json,
                        symbols_json = excluded.symbols_json,
                        tags_json = excluded.tags_json,
                        usage_count = excluded.usage_count,
                        helpfulness_score = excluded.helpfulness_score,
                        verified = excluded.verified,
                        stale = excluded.stale,
                        stale_reason = excluded.stale_reason,
                        updated_at = excluded.updated_at,
                        embedding = COALESCE(excluded.embedding, knowledge_notes.embedding)
                    """,
                    (
                        note.note_id,
                        note.repo_id,
                        note.title,
                        note.content,
                        note.category,
                        json.dumps(note.file_paths),
                        json.dumps(note.symbols),
                        json.dumps(note.tags),
                        note.usage_count,
                        note.helpfulness_score,
                        int(note.verified),
                        int(note.stale),
                        note.stale_reason,
                        note.created_at,
                        note.updated_at,
                        vector_to_blob(embedding),
                    ),
                )
                self._conn.execute(
                    "DELETE FROM knowledge_fts WHERE note_id = ?", (note.note_id,)
                )
                self._conn.execute(
                    """
                    INSERT INTO knowledge_fts (
                        note_id, repo_id, title, content, category, tags, symbols, file_paths
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        note.note_id,
                        note.repo_id,
                        note.title,
                        note.content,
                        note.category,
                        " ".join(note.tags),
                        " ".join(note.symbols),
                        " ".join(note.file_paths),
                    ),
                )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to save knowledge note {note.note_id}: {exc}") from exc

    def get_knowledge_note(self, note_id: str) -> KnowledgeNote | None:
        try:
            row = self._conn.execute(
                "SELECT * FROM knowledge_notes WHERE note_id = ?", (note_id,)
            ).fetchone()
            return self._row_to_note(row) if row else None
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to load knowledge note {note_id}: {exc}") from exc

    def list_knowledge_notes(
        self, repo_id: str, category: str | None = None
    ) -> list[tuple[KnowledgeNote, np.ndarray | None]]:
        try:
            if category:
                rows = self._conn.execute(
                    "SELECT * FROM knowledge_notes WHERE repo_id = ? AND LOWER(category) = LOWER(?) ORDER BY helpfulness_score DESC, updated_at DESC",
                    (repo_id, category),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM knowledge_notes WHERE repo_id = ? ORDER BY helpfulness_score DESC, updated_at DESC",
                    (repo_id,),
                ).fetchall()
            return [(self._row_to_note(r), blob_to_vector(r["embedding"])) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to list knowledge notes: {exc}") from exc

    def fts_search_knowledge(
        self, repo_id: str, fts_query: str, limit: int = 20
    ) -> list[tuple[KnowledgeNote, float]]:
        if not fts_query.strip():
            return []
        try:
            rows = self._conn.execute(
                """
                SELECT k.*, bm25(knowledge_fts, 4.0, 2.0, 1.5, 2.0, 3.0, 2.0) AS rank
                FROM knowledge_fts
                JOIN knowledge_notes k ON knowledge_fts.note_id = k.note_id
                WHERE knowledge_fts MATCH ? AND k.repo_id = ?
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, repo_id, limit),
            ).fetchall()
            return [(self._row_to_note(r), float(-r["rank"])) for r in rows]
        except sqlite3.Error as exc:
            raise StorageError(f"Knowledge keyword search failed: {exc}") from exc

    def increment_knowledge_usage(self, note_ids: list[str]) -> None:
        if not note_ids:
            return
        try:
            placeholders = ",".join("?" for _ in note_ids)
            with self._conn:
                self._conn.execute(
                    f"""
                    UPDATE knowledge_notes
                    SET usage_count = usage_count + 1
                    WHERE note_id IN ({placeholders})
                    """,
                    note_ids,
                )
        except sqlite3.Error:
            # Non-critical telemetry update should not fail search
            pass

    def mark_notes_stale_for_files(self, repo_id: str, changed_files: set[str]) -> int:
        """Flag knowledge notes whose referenced files were modified or removed."""
        if not changed_files:
            return 0
        try:
            rows = self._conn.execute(
                "SELECT note_id, file_paths_json, stale FROM knowledge_notes WHERE repo_id = ?",
                (repo_id,),
            ).fetchall()
            flagged = 0
            now = utc_now_iso()
            with self._conn:
                for row in rows:
                    paths = set(json.loads(row["file_paths_json"]))
                    overlap = sorted(paths & changed_files)
                    if overlap and not row["stale"]:
                        reason = f"Referenced file(s) changed during sync: {', '.join(overlap)}"
                        self._conn.execute(
                            """
                            UPDATE knowledge_notes
                            SET stale = 1, stale_reason = ?, updated_at = ?
                            WHERE note_id = ?
                            """,
                            (reason, now, row["note_id"]),
                        )
                        flagged += 1
            return flagged
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to check stale knowledge notes: {exc}") from exc

    # ------------------------------------------------------------------
    # Status report
    # ------------------------------------------------------------------

    def get_status_report(self, repo_id: str) -> IndexStatusReport | None:
        try:
            repo = self.get_repository(repo_id)
            if not repo:
                return None

            file_counts = {
                r["status"]: r["cnt"]
                for r in self._conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM files WHERE repo_id = ? GROUP BY status",
                    (repo_id,),
                ).fetchall()
            }
            languages = {
                r["language"]: r["cnt"]
                for r in self._conn.execute(
                    "SELECT language, COUNT(*) AS cnt FROM chunks WHERE repo_id = ? GROUP BY language ORDER BY cnt DESC",
                    (repo_id,),
                ).fetchall()
            }
            total_chunks = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE repo_id = ?", (repo_id,)
            ).fetchone()["cnt"]
            total_rels = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM relationships WHERE repo_id = ?", (repo_id,)
            ).fetchone()["cnt"]
            total_notes = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM knowledge_notes WHERE repo_id = ?", (repo_id,)
            ).fetchone()["cnt"]
            error_rows = self._conn.execute(
                """
                SELECT file_path, status, error_message
                FROM files
                WHERE repo_id = ? AND status IN ('error', 'unsupported') AND error_message IS NOT NULL
                ORDER BY file_path
                LIMIT 50
                """,
                (repo_id,),
            ).fetchall()
            file_errors = [
                {
                    "file_path": r["file_path"],
                    "status": r["status"],
                    "error": r["error_message"] or "",
                }
                for r in error_rows
            ]

            indexed_count = file_counts.get("indexed", 0) + file_counts.get("skipped_unchanged", 0)
            total_tracked = sum(file_counts.values())
            summary_json = repo["last_sync_summary_json"]

            return IndexStatusReport(
                repo_id=repo["repo_id"],
                root_path=repo["root_path"],
                db_path=str(self.db_path),
                status=repo["status"],
                embedding_provider=repo["embedding_provider"],
                embedding_dim=repo["embedding_dim"],
                total_tracked_files=total_tracked,
                indexed_files=indexed_count,
                unsupported_files=file_counts.get("unsupported", 0),
                error_files=file_counts.get("error", 0),
                total_chunks=total_chunks,
                total_relationships=total_rels,
                total_knowledge_notes=total_notes,
                languages=languages,
                last_indexed_at=repo["last_indexed_at"],
                last_sync_summary=json.loads(summary_json) if summary_json else None,
                file_errors=file_errors,
            )
        except sqlite3.Error as exc:
            raise StorageError(f"Failed to build index status report: {exc}") from exc
