"""Tests for graceful handling of unsupported files, invalid encodings, DB errors, and embedding failures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from code_mcp.embeddings import EmbeddingProvider
from code_mcp.engine import CodeContextEngine
from code_mcp.models import ConfigurationError, EmbeddingError, SearchError, StorageError
from code_mcp.storage import CodeContextStorage


class FailingEmbedder(EmbeddingProvider):
    """Test double that simulates an external embedding service outage."""

    def __init__(self) -> None:
        self.provider_name = "failing-test-embedder"
        self.dimension = 384

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        raise EmbeddingError("Simulated embedding backend timeout")


def test_unsupported_binary_and_invalid_utf8_files_handled_gracefully(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "good.py").write_text("def ok() -> int:\n    return 1\n", encoding="utf-8")
    (repo / "notes.xyz").write_text("unknown extension", encoding="utf-8")
    (repo / "fake_binary.py").write_bytes(b"def f():\x00\x01\x02pass")
    (repo / "bad_utf8.py").write_bytes(b"\xff\xfe\xfd\x80")

    engine = CodeContextEngine.configure_repository(repo)
    try:
        summary = engine.index_repository()
        assert summary.files_indexed == 1
        assert summary.files_unsupported == 2  # .xyz + fake_binary.py
        assert summary.files_errored == 1  # bad_utf8.py

        status = engine.get_index_status()
        assert status.indexed_files == 1
        assert status.unsupported_files == 2
        assert status.error_files == 1
        assert len(status.file_errors) == 3

        # Valid code is still fully searchable
        res = engine.search_code("ok", mode="keyword")
        assert res.total_results == 1
    finally:
        engine.close()


def test_embedding_failure_degrades_gracefully_to_keyword_search(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "service.py").write_text(
        'def process_refund(order_id: str) -> str:\n    """Issue customer refund."""\n    return order_id\n',
        encoding="utf-8",
    )

    engine = CodeContextEngine.configure_repository(repo, embedder=FailingEmbedder())
    try:
        summary = engine.index_repository()
        assert summary.files_indexed == 1
        assert len(summary.errors) == 1
        assert "Embedding generation failed" in summary.errors[0]["error"]

        # Hybrid search degrades gracefully to keyword search with a clear warning
        hyb = engine.search_code("process_refund", mode="hybrid")
        assert hyb.total_results == 1
        assert any("degraded to keyword search" in w.lower() for w in hyb.warnings)

        # Semantic-only mode surfaces a clear SearchError
        with pytest.raises(SearchError, match="Semantic search failed"):
            engine.search_code("issue refund", mode="semantic")
    finally:
        engine.close()


def test_invalid_paths_and_storage_errors_raise_clear_messages(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="Invalid repository directory"):
        CodeContextEngine.configure_repository(tmp_path / "does_not_exist")

    # Point DB path at a directory so sqlite open fails cleanly with StorageError
    bad_db_path = tmp_path / "dir_as_db"
    bad_db_path.mkdir()
    with pytest.raises(StorageError, match="Failed to initialize database"):
        CodeContextStorage(bad_db_path)
