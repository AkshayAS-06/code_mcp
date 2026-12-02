"""Tests for structural source-code parsing, chunking, metadata, and relationships."""

from __future__ import annotations

from code_mcp.parser import parse_source_file


def test_python_ast_structural_chunking_and_relationships() -> None:
    code = '''"""Sample auth module."""

import hmac
from hashlib import sha256


class BaseAuth:
    def check(self) -> bool:
        return True


class TokenAuth(BaseAuth):
    """Handles token authentication."""

    @staticmethod
    def verify_signature(payload: str, sig: str) -> bool:
        """Verify HMAC digest."""
        digest = hmac.new(b"k", payload.encode(), sha256).hexdigest()
        return hmac.compare_digest(digest, sig)


async def fetch_session(token: str) -> dict:
    """Async session loader."""
    ok = TokenAuth.verify_signature("p", token)
    return {"valid": ok}
'''
    res = parse_source_file("repo1", "auth.py", "python", code)
    assert res.warnings == []

    by_qname = {c.qualified_name: c for c in res.chunks}
    assert "BaseAuth" in by_qname
    assert "TokenAuth" in by_qname
    assert "TokenAuth.verify_signature" in by_qname
    assert "fetch_session" in by_qname

    method_chunk = by_qname["TokenAuth.verify_signature"]
    assert method_chunk.chunk_type == "method"
    assert method_chunk.file_path == "auth.py"
    assert method_chunk.start_line == 15
    assert method_chunk.end_line == 19
    assert "staticmethod" in method_chunk.metadata.decorators
    assert method_chunk.metadata.parent_symbol == "TokenAuth"
    assert method_chunk.docstring == "Verify HMAC digest."
    assert "hmac.compare_digest" in method_chunk.metadata.calls

    async_fn = by_qname["fetch_session"]
    assert async_fn.signature.startswith("async def fetch_session")
    assert "TokenAuth.verify_signature" in async_fn.metadata.calls

    rel_pairs = {(r.relation_type, r.source_symbol, r.target_symbol) for r in res.relationships}
    assert ("inherits", "TokenAuth", "BaseAuth") in rel_pairs
    assert ("contains", "TokenAuth", "TokenAuth.verify_signature") in rel_pairs
    assert ("imports", "auth", "hmac") in rel_pairs
    assert ("calls", "fetch_session", "TokenAuth.verify_signature") in rel_pairs


def test_typescript_and_markdown_structural_parsing() -> None:
    ts_code = """
import { Client } from "./client";

export class UserService extends BaseService {
  /** Load user profile */
  async getUser(id: string) {
    return Client.fetch(id);
  }
}

export function formatName(first: string, last: string): string {
  return `${first} ${last}`;
}
"""
    ts_res = parse_source_file("repo1", "user.ts", "typescript", ts_code)
    qnames = {c.qualified_name for c in ts_res.chunks}
    assert "UserService" in qnames
    assert "formatName" in qnames
    assert any(r.relation_type == "imports" and r.target_symbol == "./client" for r in ts_res.relationships)
    assert any(r.relation_type == "inherits" and r.target_symbol == "BaseService" for r in ts_res.relationships)

    md = "# Overview\nIntro text\n\n## Architecture\nDetails here\n"
    md_res = parse_source_file("repo1", "README.md", "markdown", md)
    assert [c.symbol_name for c in md_res.chunks] == ["Overview", "Architecture"]


def test_python_syntax_error_graceful_fallback() -> None:
    broken = "def broken_func(:\n    return 42\n"
    res = parse_source_file("repo1", "broken.py", "python", broken)
    assert len(res.warnings) == 1
    assert "syntax error" in res.warnings[0].lower()
    assert len(res.chunks) == 1
    assert res.chunks[0].chunk_type == "block"


def test_oversized_chunk_splits_with_overlap() -> None:
    body_lines = "\n".join(f"    x_{i} = {i}" for i in range(60))
    code = f"def huge_func():\n{body_lines}\n"
    res = parse_source_file("repo1", "big.py", "python", code, max_chunk_lines=25, overlap_lines=5)
    assert len(res.chunks) >= 3
    assert res.chunks[0].start_line == 1
    assert res.chunks[0].end_line == 25
    assert res.chunks[1].start_line == 21
