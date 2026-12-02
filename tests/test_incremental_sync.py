"""Tests for incremental change detection and repository synchronization."""

from __future__ import annotations

from pathlib import Path

from code_mcp.engine import CodeContextEngine


def test_incremental_sync_detects_unchanged_modified_added_and_deleted_files(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.py").write_text(
        '''def unchanged_helper(x: int) -> int:
    """Keep this function stable across edits."""
    return x * 2


def mutable_handler() -> str:
    return "v1"
''',
        encoding="utf-8",
    )
    (repo / "obsolete.py").write_text(
        'def deprecated_endpoint() -> str:\n    return "old"\n',
        encoding="utf-8",
    )

    engine = CodeContextEngine.configure_repository(repo)
    try:
        first = engine.index_repository()
        assert first.files_indexed == 2
        assert first.files_unchanged == 0

        # Second sync with no changes skips everything
        no_op = engine.sync_repository()
        assert no_op.files_indexed == 0
        assert no_op.files_unchanged == 2
        assert no_op.chunks_added_or_updated == 0

        # Modify alpha.py (keeping unchanged_helper identical), delete obsolete.py, add beta.py
        (repo / "alpha.py").write_text(
            '''def unchanged_helper(x: int) -> int:
    """Keep this function stable across edits."""
    return x * 2


def mutable_handler() -> str:
    return "v2_updated_logic"
''',
            encoding="utf-8",
        )
        (repo / "obsolete.py").unlink()
        (repo / "beta.py").write_text(
            'def brand_new_service() -> bool:\n    return True\n',
            encoding="utf-8",
        )

        delta = engine.sync_repository()
        assert delta.files_indexed == 2  # alpha.py + beta.py
        assert delta.files_removed == 1  # obsolete.py
        assert delta.chunks_reused >= 1  # unchanged_helper reused cached embedding!

        # Old symbol is gone, new symbol is searchable, modified code reflects v2
        old_search = engine.search_code("deprecated_endpoint", mode="keyword")
        assert old_search.total_results == 0

        new_search = engine.search_code("brand_new_service", mode="keyword")
        assert new_search.total_results == 1
        assert new_search.results[0].file_path == "beta.py"

        mod_ctx = engine.get_code_context(symbol_name="mutable_handler")
        assert "v2_updated_logic" in mod_ctx["source_code"]
    finally:
        engine.close()
