"""Tests for reusable codebase knowledge notes and quality improvement over time."""

from __future__ import annotations

from pathlib import Path

from code_mcp.engine import CodeContextEngine


def test_knowledge_base_persists_improves_and_flags_stale(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "billing.py").write_text(
        'def charge_invoice(amount_cents: int) -> dict:\n    """Charge customer in integer cents."""\n    return {"cents": amount_cents}\n',
        encoding="utf-8",
    )

    engine = CodeContextEngine.configure_repository(repo)
    try:
        engine.index_repository()

        n1 = engine.save_knowledge_note(
            title="Billing Currency Units",
            content="All monetary amounts in billing.py must be passed as integer cents.",
            category="convention",
            file_paths=["billing.py"],
            symbols=["charge_invoice"],
            tags=["billing", "currency"],
        )
        n2 = engine.save_knowledge_note(
            title="Billing Currency Units Draft",
            content="All monetary amounts in billing.py use integer cents.",
            category="insight",
            file_paths=["billing.py"],
            tags=["billing"],
        )

        # Rate and verify n1 so it improves over time
        rated = engine.rate_knowledge_note(n1.note_id, helpfulness_delta=3.0, verified=True)
        assert rated.helpfulness_score == 4.0
        assert rated.verified is True

        # Future search retrieves n1 ranked above n2 and increments usage_count
        hits = engine.search_knowledge("monetary currency cents billing", top_k=2)
        assert len(hits) == 2
        assert hits[0].note.note_id == n1.note_id

        refreshed = engine.storage.get_knowledge_note(n1.note_id)
        assert refreshed is not None
        assert refreshed.usage_count >= 1

        # Code search also surfaces related knowledge automatically
        code_search = engine.search_code("charge customer invoice amount", top_k=3)
        assert len(code_search.related_knowledge) >= 1
        assert code_search.related_knowledge[0].note.note_id == n1.note_id

        # Modifying billing.py flags linked knowledge notes as stale during sync
        (repo / "billing.py").write_text(
            'def charge_invoice(amount_cents: int, currency: str = "USD") -> dict:\n    return {"cents": amount_cents, "currency": currency}\n',
            encoding="utf-8",
        )
        sync_summary = engine.sync_repository()
        assert sync_summary.stale_notes_flagged == 2

        stale_note = engine.storage.get_knowledge_note(n1.note_id)
        assert stale_note is not None
        assert stale_note.stale is True

        # Refining the note clears stale status
        updated = engine.rate_knowledge_note(
            n1.note_id,
            updated_content="Monetary amounts use integer cents and explicit ISO currency code.",
            clear_stale=True,
        )
        assert updated.stale is False
    finally:
        engine.close()
