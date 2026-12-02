"""Tests for embeddings, semantic search, keyword search, hybrid ranking, and relationships."""

from __future__ import annotations

import shutil
from pathlib import Path

from code_mcp.engine import CodeContextEngine


SAMPLE_REPO = Path(__file__).resolve().parents[1] / "examples" / "sample_repo"


def _copy_sample_repo(tmp_path: Path) -> Path:
    dest = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, dest)
    return dest


def test_semantic_keyword_and_hybrid_search(tmp_path: Path) -> None:
    repo = _copy_sample_repo(tmp_path)
    engine = CodeContextEngine.configure_repository(repo)
    try:
        summary = engine.index_repository()
        assert summary.files_indexed >= 5
        assert summary.chunks_added_or_updated > 5

        # Semantic search using conceptual natural-language query (no exact identifier words)
        sem_res = engine.search_code(
            "throttle burst traffic and enforce client quota", mode="semantic", top_k=3
        )
        assert sem_res.total_results >= 1
        assert sem_res.results[0].file_path == "rate_limiter.py"

        # Keyword search targeting exact identifier
        kw_res = engine.search_code("verify_bearer_token", mode="keyword", top_k=3)
        assert kw_res.total_results >= 1
        assert kw_res.results[0].symbol_name == "verify_bearer_token"
        assert kw_res.results[0].file_path == "auth.py"

        # Hybrid search combines both signals and includes file/location/metadata
        hyb_res = engine.search_code(
            "validate signed credential token expiration", mode="hybrid", top_k=5
        )
        assert hyb_res.total_results >= 1
        top = hyb_res.results[0]
        assert top.file_path == "auth.py"
        assert top.start_line > 0 and top.end_line >= top.start_line
        assert top.hybrid_score > 0
        assert top.signature != ""

        # Retrieve complete source code for selected result
        ctx = engine.get_code_context(chunk_id=top.chunk_id)
        assert ctx["file_path"] == top.file_path
        assert "def " in ctx["source_code"]

        # Explore relationships across files
        rel = engine.explore_related_code(symbol_name="ApiGateway.handle_get_profile")
        targets = {e["target_symbol"] for e in rel["outgoing_dependencies"]}
        assert any("allow_request" in t for t in targets)
        assert any("verify_bearer_token" in t for t in targets)
        assert any("fetch_user_profile" in t for t in targets)

        # Verify incoming references include both class containment and cross-file call from router.py
        db_rel = engine.explore_related_code(symbol_name="UserStore.fetch_user_profile")
        assert any(
            r["file_path"] == "router.py" and r["relation_type"] == "calls"
            for r in db_rel["incoming_references"]
        )
    finally:
        engine.close()
