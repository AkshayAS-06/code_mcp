"""Pluggable vector embedding generation for code chunks, queries, and knowledge notes."""

from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod

import numpy as np

from code_mcp.models import CodeChunk, ConfigurationError, EmbeddingError

_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

# Programming-domain concept clusters to bridge natural language queries and code symbols
_SEMANTIC_CONCEPTS: dict[str, set[str]] = {
    "auth": {
        "auth", "authenticate", "authentication", "authorize", "authorization",
        "login", "logout", "signin", "signup", "password", "passwd", "credential",
        "credentials", "token", "jwt", "oauth", "session", "cookie", "bearer",
        "permission", "permissions", "role", "rbac", "acl", "verify", "secret",
    },
    "database": {
        "db", "database", "sql", "sqlite", "postgres", "postgresql", "mysql",
        "mongo", "table", "schema", "query", "select", "insert", "update",
        "delete", "upsert", "row", "record", "transaction", "commit", "rollback",
        "migration", "orm", "storage", "persist", "persistence", "store",
    },
    "search": {
        "search", "find", "lookup", "retrieve", "retrieval", "query", "match",
        "rank", "ranking", "score", "scoring", "bm25", "fts", "fts5", "hybrid",
        "rrf", "filter", "relevant", "relevance", "discover", "snippet",
    },
    "vector": {
        "vector", "vectors", "embed", "embedding", "embeddings", "semantic",
        "cosine", "similarity", "distance", "dot", "norm", "dimension", "dense",
        "representation", "feature", "meaning",
    },
    "parse": {
        "parse", "parser", "parsing", "ast", "syntax", "tree", "chunk", "chunks",
        "chunking", "split", "splitting", "extract", "extraction", "tokenize",
        "lexer", "symbol", "symbols", "signature", "docstring", "construct",
    },
    "sync": {
        "sync", "synchronize", "synchronization", "incremental", "diff", "delta",
        "change", "changes", "changed", "modified", "unchanged", "detect",
        "watch", "refresh", "hash", "sha256", "checksum", "mtime", "stale",
    },
    "cache": {
        "cache", "caching", "cached", "memoize", "ttl", "evict", "lru", "reuse",
        "skip", "fast", "optimize", "memory",
    },
    "graph": {
        "graph", "edge", "node", "relation", "relationship", "relationships",
        "dependency", "dependencies", "import", "imports", "call", "calls",
        "caller", "callee", "inherit", "inherits", "subclass", "parent", "child",
        "hierarchy", "reference", "references", "related",
    },
    "error": {
        "error", "errors", "exception", "exceptions", "fail", "failure", "failed",
        "fallback", "graceful", "recover", "recovery", "retry", "retries",
        "timeout", "invalid", "corrupt", "corrupted", "warn", "warning", "catch",
    },
    "http_mcp": {
        "http", "https", "rest", "api", "endpoint", "route", "request",
        "response", "server", "client", "mcp", "stdio", "sse", "jsonrpc",
        "protocol", "tool", "tools", "resource", "prompt", "transport", "socket",
    },
    "filesystem": {
        "file", "files", "path", "paths", "dir", "directory", "folder", "scan",
        "walk", "glob", "gitignore", "read", "write", "binary", "utf8", "encoding",
    },
    "config": {
        "config", "configure", "configuration", "setting", "settings", "option",
        "options", "env", "environment", "json", "yaml", "toml", "parameter",
    },
    "knowledge": {
        "knowledge", "note", "notes", "insight", "insights", "memory", "learn",
        "learning", "history", "convention", "architecture", "gotcha", "tip",
        "helpful", "helpfulness", "feedback", "upvote", "verify",
    },
    "concurrency": {
        "async", "await", "asyncio", "anyio", "thread", "threading", "lock",
        "mutex", "semaphore", "queue", "worker", "background", "parallel",
        "concurrent", "task", "coroutine",
    },
    "rate_limit": {
        "rate", "limit", "limiter", "throttle", "throttling", "quota", "bucket",
        "sliding", "window", "backoff", "burst",
    },
    "payment": {
        "pay", "payment", "payments", "billing", "invoice", "charge", "refund",
        "stripe", "checkout", "subscription", "price", "currency", "order",
    },
}

_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for _concept, _words in _SEMANTIC_CONCEPTS.items():
    for _w in _words:
        _TOKEN_TO_CONCEPTS.setdefault(_w, []).append(_concept)


def _simple_stem(word: str) -> str:
    if len(word) <= 4:
        return word
    for suffix in (
        "ization",
        "ation",
        "ments",
        "ment",
        "ness",
        "ities",
        "ity",
        "ying",
        "ing",
        "ied",
        "ies",
        "ed",
        "es",
        "ly",
        "s",
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if len(word) >= 5 and word.endswith("e"):
        word = word[:-1]
    return word


def tokenize_for_embedding(text: str) -> list[str]:
    """Split code and prose into normalized sub-tokens."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        for snake_part in raw.split("_"):
            if not snake_part:
                continue
            camel_parts = _CAMEL_SPLIT_RE.sub(" ", snake_part).split()
            for part in camel_parts:
                low = part.lower()
                if len(low) >= 2:
                    tokens.append(low)
            whole = snake_part.lower()
            if len(whole) >= 2 and whole not in camel_parts:
                tokens.append(whole)
    return tokens


class EmbeddingProvider(ABC):
    """Abstract interface for vector embedding backends."""

    provider_name: str
    dimension: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return a float32 matrix of shape (len(texts), self.dimension) with L2-normalized rows."""

    def embed_query(self, query: str) -> np.ndarray:
        """Return a 1D normalized float32 embedding vector for a search query."""
        mat = self.embed_texts([query])
        return mat[0]

    def format_chunk_text(self, chunk: CodeChunk) -> str:
        """Format a code chunk with structural metadata weighted prominently for embedding."""
        parts = [
            f"{chunk.chunk_type} {chunk.qualified_name}",
            f"file {chunk.file_path} language {chunk.language}",
        ]
        if chunk.signature:
            parts.append(chunk.signature)
            parts.append(chunk.signature)  # boost signature semantics
        if chunk.docstring:
            parts.append(chunk.docstring)
            parts.append(chunk.docstring)  # boost docstring semantics
        if chunk.metadata.calls:
            parts.append("calls " + " ".join(chunk.metadata.calls[:20]))
        if chunk.metadata.bases:
            parts.append("inherits " + " ".join(chunk.metadata.bases))
        parts.append(chunk.content[:4000])
        return "\n".join(parts)


class LocalSemanticEmbedder(EmbeddingProvider):
    """Fast, offline deterministic semantic feature-hashing embedder powered by NumPy."""

    def __init__(self, dimension: int = 384) -> None:
        if dimension < 32:
            raise ConfigurationError("Embedding dimension must be at least 32")
        self.provider_name = "local"
        self.dimension = dimension

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        bucket = val % self.dimension
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        return bucket, sign

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        if not text or not text.strip():
            return vec

        tokens = tokenize_for_embedding(text)
        if not tokens:
            return vec

        feature_weights: dict[str, float] = {}

        def _add(feat: str, weight: float) -> None:
            feature_weights[feat] = feature_weights.get(feat, 0.0) + weight

        for idx, tok in enumerate(tokens):
            _add(f"tok:{tok}", 1.2)
            stem = _simple_stem(tok)
            if stem != tok:
                _add(f"stem:{stem}", 0.9)

            # Concept expansion
            concepts = _TOKEN_TO_CONCEPTS.get(tok) or _TOKEN_TO_CONCEPTS.get(stem)
            if concepts:
                for c in concepts:
                    _add(f"concept:{c}", 1.8)

            # Bigram context
            if idx + 1 < len(tokens):
                _add(f"bi:{tok}_{tokens[idx + 1]}", 0.7)

            # Subword char n-grams for morphological similarity
            if len(tok) >= 4:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for pos in range(len(padded) - n + 1):
                        _add(f"ng{n}:{padded[pos:pos + n]}", 0.25)

        for feat, raw_w in feature_weights.items():
            # Sublinear TF damping keeps repeated tokens from dominating
            w = 1.0 + math.log(raw_w) if raw_w > 1.0 else raw_w
            bucket, sign = self._hash_feature(feat)
            vec[bucket] += sign * w

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        rows = [self._embed_one(t) for t in texts]
        return np.vstack(rows).astype(np.float32)


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Optional OpenAI-compatible HTTP embeddings API provider."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.provider_name = "openai"
        self.model = model
        self.dimension = dimension
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_seconds = timeout_seconds
        if not self.api_key:
            raise EmbeddingError(
                "OPENAI_API_KEY is not set; cannot use 'openai' embedding provider."
            )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        try:
            import httpx2 as httpx
        except ImportError as exc:
            raise EmbeddingError("httpx2 is required for OpenAIEmbeddingProvider") from exc

        try:
            resp = httpx.post(
                f"{self.base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self.model, "input": texts},
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            payload = resp.json()
            vectors = [item["embedding"] for item in payload["data"]]
            mat = np.asarray(vectors, dtype=np.float32)
            if mat.ndim != 2 or mat.shape[0] != len(texts):
                raise EmbeddingError(f"Unexpected embedding matrix shape: {mat.shape}")
            self.dimension = mat.shape[1]
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            return mat / norms
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"OpenAI embedding request failed: {exc}") from exc


def create_embedding_provider(
    provider_name: str = "local",
    dimension: int = 384,
    model: str | None = None,
) -> EmbeddingProvider:
    """Instantiate an embedding provider by name."""
    name = (provider_name or "local").strip().lower()
    if name == "local":
        return LocalSemanticEmbedder(dimension=dimension)
    if name == "openai":
        return OpenAIEmbeddingProvider(
            model=model or "text-embedding-3-small",
            dimension=dimension if dimension != 384 else 1536,
        )
    raise ConfigurationError(
        f"Unsupported embedding provider '{provider_name}'. Supported providers: 'local', 'openai'."
    )
