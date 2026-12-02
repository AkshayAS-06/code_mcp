"""Semantic, keyword (BM25/FTS5), and hybrid search across code chunks and knowledge notes."""

from __future__ import annotations

import math
import re
from typing import Literal

import numpy as np

from code_mcp.embeddings import EmbeddingProvider, tokenize_for_embedding
from code_mcp.models import (
    CodeChunk,
    EmbeddingError,
    KnowledgeNote,
    KnowledgeSearchItem,
    SearchError,
    SearchResponse,
    SearchResultItem,
    StorageError,
)
from code_mcp.storage import CodeContextStorage

_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "was", "what", "when", "where", "which", "who",
    "why", "will", "with", "me", "my", "we", "our", "code", "find", "show",
}


def build_fts_query(query: str) -> str:
    """Convert an arbitrary natural-language or code query into a safe FTS5 MATCH query."""
    tokens = tokenize_for_embedding(query)
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if len(tok) < 2 or tok in _QUERY_STOPWORDS:
            continue
        safe = re.sub(r"[^a-zA-Z0-9_]", "", tok)
        if safe and safe not in seen:
            filtered.append(f'"{safe}"')
            seen.add(safe)
    if not filtered:
        # Fall back to any alphanumeric terms if everything was a stopword
        raw_terms = [
            f'"{t.lower()}"'
            for t in re.findall(r"[A-Za-z0-9_]+", query)
            if len(t) >= 2
        ]
        filtered = list(dict.fromkeys(raw_terms))
    return " OR ".join(filtered[:20])


def _make_snippet(content: str, max_lines: int = 16, max_chars: int = 900) -> str:
    lines = content.splitlines()
    if len(lines) <= max_lines and len(content) <= max_chars:
        return content
    clipped = "\n".join(lines[:max_lines])
    if len(clipped) > max_chars:
        clipped = clipped[: max_chars - 3].rstrip() + "..."
    elif len(lines) > max_lines:
        clipped = clipped + f"\n... ({len(lines) - max_lines} more lines)"
    return clipped


def _symbol_match_boost(query: str, chunk: CodeChunk) -> tuple[float, list[str]]:
    q_low = query.strip().lower()
    if not q_low:
        return 0.0, []
    sym_low = chunk.symbol_name.lower()
    qname_low = chunk.qualified_name.lower()
    reasons: list[str] = []
    boost = 0.0
    if q_low == sym_low or q_low == qname_low:
        boost = 0.35
        reasons.append("exact symbol match")
    elif sym_low in q_low or q_low in sym_low or q_low in qname_low:
        boost = 0.18
        reasons.append("partial symbol match")
    return boost, reasons


def search_knowledge_notes(
    storage: CodeContextStorage,
    embedder: EmbeddingProvider,
    repo_id: str,
    query: str,
    category: str | None = None,
    file_path: str | None = None,
    top_k: int = 5,
    track_usage: bool = True,
) -> list[KnowledgeSearchItem]:
    """Hybrid search over reusable codebase knowledge notes, boosted by helpfulness & usage."""
    notes_with_vecs = storage.list_knowledge_notes(repo_id, category=category)
    if file_path:
        notes_with_vecs = [
            (n, v)
            for n, v in notes_with_vecs
            if any(file_path in fp or fp in file_path for fp in n.file_paths)
        ]
    if not notes_with_vecs:
        return []

    if not query.strip():
        # Return highest-value notes directly
        ranked = sorted(
            notes_with_vecs,
            key=lambda item: (
                item[0].helpfulness_score + (0.5 if item[0].verified else 0.0) - (0.4 if item[0].stale else 0.0),
                item[0].usage_count,
            ),
            reverse=True,
        )[:top_k]
        results = [
            KnowledgeSearchItem(
                note=n,
                score=round(float(n.helpfulness_score), 4),
                match_reasons=["ranked by helpfulness"],
            )
            for n, _ in ranked
        ]
        if track_usage and results:
            storage.increment_knowledge_usage([r.note.note_id for r in results])
        return results

    # Keyword FTS scores
    fts_scores: dict[str, float] = {}
    fts_query = build_fts_query(query)
    if fts_query:
        for note, raw_bm25 in storage.fts_search_knowledge(repo_id, fts_query, limit=max(20, top_k * 3)):
            fts_scores[note.note_id] = max(0.0, raw_bm25)

    max_fts = max(fts_scores.values(), default=0.0) or 1.0

    # Semantic scores
    query_vec: np.ndarray | None = None
    try:
        query_vec = embedder.embed_query(query)
    except EmbeddingError:
        query_vec = None

    items: list[KnowledgeSearchItem] = []
    for note, vec in notes_with_vecs:
        reasons: list[str] = []
        sem_score = 0.0
        if query_vec is not None and vec is not None and vec.shape[0] == query_vec.shape[0]:
            sem_score = max(0.0, float(np.dot(query_vec, vec)))
            if sem_score > 0.15:
                reasons.append(f"semantic similarity ({sem_score:.2f})")

        kw_raw = fts_scores.get(note.note_id, 0.0)
        kw_score = kw_raw / max_fts if kw_raw > 0 else 0.0
        if kw_score > 0:
            reasons.append("keyword match")

        if sem_score < 0.08 and kw_score == 0.0:
            continue

        # Notes improve over time via helpfulness, verification, and usage count
        quality_boost = (
            min(0.25, 0.05 * max(0.0, note.helpfulness_score - 1.0))
            + (0.10 if note.verified else 0.0)
            + min(0.10, 0.02 * math.log1p(note.usage_count))
            - (0.15 if note.stale else 0.0)
        )
        if note.verified:
            reasons.append("verified insight")
        if note.stale:
            reasons.append("marked stale (linked file changed)")

        total = max(0.0, 0.55 * sem_score + 0.45 * kw_score + quality_boost)
        items.append(
            KnowledgeSearchItem(note=note, score=round(total, 4), match_reasons=reasons)
        )

    items.sort(key=lambda x: x.score, reverse=True)
    top_items = items[:top_k]
    if track_usage and top_items:
        storage.increment_knowledge_usage([item.note.note_id for item in top_items])
    return top_items


def search_code_chunks(
    storage: CodeContextStorage,
    embedder: EmbeddingProvider,
    repo_id: str,
    query: str,
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
    top_k: int = 10,
    language: str | None = None,
    chunk_type: str | None = None,
    file_pattern: str | None = None,
    include_knowledge: bool = True,
) -> SearchResponse:
    """Execute semantic, keyword, or hybrid search over indexed code chunks."""
    if not query or not query.strip():
        raise SearchError("Search query cannot be empty.")
    if mode not in {"hybrid", "semantic", "keyword"}:
        raise SearchError(f"Invalid search mode '{mode}'. Use 'hybrid', 'semantic', or 'keyword'.")

    top_k = max(1, min(top_k, 50))
    warnings: list[str] = []

    chunk_map: dict[str, CodeChunk] = {}
    sem_scores: dict[str, float] = {}
    kw_scores: dict[str, float] = {}
    sem_ranks: dict[str, int] = {}
    kw_ranks: dict[str, int] = {}

    # 1. Semantic scoring
    if mode in {"hybrid", "semantic"}:
        try:
            query_vec = embedder.embed_query(query)
        except Exception as exc:
            if mode == "semantic":
                raise SearchError(f"Semantic search failed during query embedding: {exc}") from exc
            warnings.append(
                f"Embedding generation failed ({exc}); degraded to keyword search."
            )
            query_vec = None

        if query_vec is not None:
            try:
                candidates = storage.get_chunks_for_search(
                    repo_id,
                    language=language,
                    chunk_type=chunk_type,
                    file_pattern=file_pattern,
                )
            except StorageError as exc:
                raise SearchError(f"Database read failed during semantic search: {exc}") from exc

            scored_sem: list[tuple[str, float]] = []
            missing_vecs = 0
            dim_mismatch = False
            for chunk, vec in candidates:
                chunk_map[chunk.chunk_id] = chunk
                if vec is None:
                    missing_vecs += 1
                    continue
                if vec.shape[0] != query_vec.shape[0]:
                    dim_mismatch = True
                    continue
                sim = float(np.dot(query_vec, vec))
                scored_sem.append((chunk.chunk_id, max(0.0, sim)))

            if missing_vecs and not scored_sem and mode == "semantic":
                warnings.append(
                    "Indexed chunks do not have vector embeddings stored; re-index with a working embedding provider."
                )
            if dim_mismatch:
                warnings.append(
                    "Some stored embeddings have a mismatched vector dimension and were skipped."
                )

            scored_sem.sort(key=lambda item: item[1], reverse=True)
            for rank_idx, (cid, sim) in enumerate(scored_sem, start=1):
                sem_scores[cid] = sim
                sem_ranks[cid] = rank_idx

    # 2. Keyword (BM25 / FTS5) scoring
    if mode in {"hybrid", "keyword"} or warnings:
        fts_query = build_fts_query(query)
        if fts_query:
            try:
                kw_hits = storage.fts_search_chunks(
                    repo_id,
                    fts_query,
                    limit=max(50, top_k * 5),
                    language=language,
                    chunk_type=chunk_type,
                    file_pattern=file_pattern,
                )
            except StorageError as exc:
                if mode == "keyword":
                    raise SearchError(f"Keyword search failed: {exc}") from exc
                warnings.append(f"Keyword search failed ({exc}); using semantic results only.")
                kw_hits = []

            max_bm25 = max((s for _, s in kw_hits), default=0.0) or 1.0
            for rank_idx, (chunk, raw_bm25) in enumerate(kw_hits, start=1):
                chunk_map[chunk.chunk_id] = chunk
                kw_scores[chunk.chunk_id] = max(0.0, raw_bm25) / max_bm25
                kw_ranks[chunk.chunk_id] = rank_idx

    # 3. Combine and rank
    candidate_ids = set(sem_scores.keys()) | set(kw_scores.keys())
    if not candidate_ids:
        related_notes = (
            search_knowledge_notes(storage, embedder, repo_id, query, top_k=3)
            if include_knowledge
            else []
        )
        return SearchResponse(
            query=query,
            mode=mode,
            total_results=0,
            results=[],
            related_knowledge=related_notes,
            warnings=warnings,
        )

    rrf_k = 60.0
    results: list[SearchResultItem] = []
    for cid in candidate_ids:
        chunk = chunk_map[cid]
        s_score = sem_scores.get(cid, 0.0)
        k_score = kw_scores.get(cid, 0.0)
        sym_boost, sym_reasons = _symbol_match_boost(query, chunk)

        reasons: list[str] = list(sym_reasons)
        if s_score > 0.12:
            reasons.append(f"semantic ({s_score:.2f})")
        if k_score > 0.0:
            reasons.append(f"keyword BM25 ({k_score:.2f})")

        if mode == "semantic":
            combined = s_score + sym_boost
            if s_score <= 0.0 and sym_boost == 0.0:
                continue
        elif mode == "keyword":
            combined = k_score + sym_boost
            if k_score <= 0.0 and sym_boost == 0.0:
                continue
        else:
            rrf = (
                (1.0 / (rrf_k + sem_ranks[cid]) if cid in sem_ranks else 0.0)
                + (1.0 / (rrf_k + kw_ranks[cid]) if cid in kw_ranks else 0.0)
            )
            type_boost = 0.05 if chunk.chunk_type in {"function", "method", "class", "interface", "struct"} else (
                -0.06 if chunk.chunk_type == "module" else 0.0
            )
            # Blend RRF rank signal with normalized semantic & keyword scores
            combined = (0.50 * s_score) + (0.35 * k_score) + (10.0 * rrf) + sym_boost + type_boost
            if s_score < 0.05 and k_score == 0.0 and sym_boost == 0.0:
                continue

        results.append(
            SearchResultItem(
                chunk_id=chunk.chunk_id,
                file_path=chunk.file_path,
                language=chunk.language,
                symbol_name=chunk.symbol_name,
                qualified_name=chunk.qualified_name,
                chunk_type=chunk.chunk_type,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                signature=chunk.signature,
                docstring=chunk.docstring,
                snippet=_make_snippet(chunk.content),
                hybrid_score=round(float(combined), 4),
                semantic_score=round(float(s_score), 4),
                keyword_score=round(float(k_score), 4),
                match_reasons=reasons or ["hybrid match"],
                metadata=chunk.metadata,
            )
        )

    results.sort(key=lambda r: r.hybrid_score, reverse=True)
    top_results = results[:top_k]

    related_notes: list[KnowledgeSearchItem] = []
    if include_knowledge:
        try:
            related_notes = search_knowledge_notes(
                storage, embedder, repo_id, query, top_k=3
            )
        except Exception as exc:
            warnings.append(f"Failed to retrieve related knowledge notes: {exc}")

    return SearchResponse(
        query=query,
        mode=mode,
        total_results=len(top_results),
        results=top_results,
        related_knowledge=related_notes,
        warnings=warnings,
    )
