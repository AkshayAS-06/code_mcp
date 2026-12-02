"""MCP Server exposing Code Context indexing, hybrid search, relationship, and knowledge tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError

from code_mcp.engine import CodeContextEngine
from code_mcp.models import CodeMcpError


class _EngineRegistry:
    """Manages active CodeContextEngine instances across MCP tool calls."""

    def __init__(self, default_repo_path: str | None = None, default_db_path: str | None = None) -> None:
        self._engines: dict[str, CodeContextEngine] = {}
        self.default_repo_path: str | None = (
            str(Path(default_repo_path).expanduser().resolve())
            if default_repo_path
            else None
        )
        self.default_db_path = default_db_path

    def resolve_repo_path(self, repo_path: str | None) -> str:
        target = repo_path or self.default_repo_path
        if not target:
            raise ToolError(
                "No repository path is configured. Call 'configure_repository' or pass 'repo_path'."
            )
        return str(Path(target).expanduser().resolve())

    def get_engine(self, repo_path: str | None = None) -> CodeContextEngine:
        resolved = self.resolve_repo_path(repo_path)
        if resolved not in self._engines:
            self._engines[resolved] = CodeContextEngine(
                root_path=resolved,
                db_path=self.default_db_path,
            )
            if self.default_repo_path is None:
                self.default_repo_path = resolved
        return self._engines[resolved]

    def configure(self, repo_path: str, **kwargs: Any) -> CodeContextEngine:
        resolved = str(Path(repo_path).expanduser().resolve())
        if resolved in self._engines:
            self._engines[resolved].close()
            del self._engines[resolved]
        engine = CodeContextEngine.configure_repository(
            root_path=resolved,
            db_path=kwargs.pop("db_path", None) or self.default_db_path,
            **kwargs,
        )
        self._engines[resolved] = engine
        self.default_repo_path = resolved
        return engine


def create_mcp_server(
    default_repo_path: str | None = None,
    default_db_path: str | None = None,
    server_name: str = "code-context-mcp",
) -> MCPServer:
    """Construct and configure an MCPServer with all Code Context tools, resources, and prompts."""
    env_repo = default_repo_path or os.environ.get("CODE_MCP_REPO_PATH")
    env_db = default_db_path or os.environ.get("CODE_MCP_DB_PATH")
    registry = _EngineRegistry(default_repo_path=env_repo, default_db_path=env_db)

    mcp = MCPServer(
        name=server_name,
        title="Code Context MCP Server",
        description=(
            "Structural source-code indexing, hybrid semantic/keyword search, "
            "code relationship exploration, and reusable codebase knowledge."
        ),
        instructions=(
            "Use configure_repository / index_repository to index a local codebase, "
            "search_code to locate relevant functions/classes via hybrid semantic+keyword search, "
            "get_code_context to inspect full source code, explore_related_code to trace callers/imports/inheritance, "
            "and save_knowledge_note / search_knowledge to persist and reuse codebase insights over time."
        ),
        version="0.1.0",
    )

    @mcp.tool(
        description=(
            "Configure a local source-code repository for indexing, specifying optional extensions, "
            "ignored directories, chunk limits, and embedding provider."
        )
    )
    def configure_repository(
        repo_path: str,
        db_path: str | None = None,
        include_extensions: list[str] | None = None,
        exclude_dirs: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        respect_gitignore: bool = True,
        max_file_size_bytes: int | None = None,
        max_chunk_lines: int | None = None,
        embedding_provider: str | None = None,
    ) -> dict[str, Any]:
        try:
            engine = registry.configure(
                repo_path=repo_path,
                db_path=db_path,
                include_extensions=include_extensions,
                exclude_dirs=exclude_dirs,
                exclude_patterns=exclude_patterns,
                respect_gitignore=respect_gitignore,
                max_file_size_bytes=max_file_size_bytes,
                max_chunk_lines=max_chunk_lines,
                embedding_provider=embedding_provider,
            )
            return {
                "status": "configured",
                "repo_id": engine.config.repo_id,
                "root_path": engine.config.root_path,
                "db_path": engine.config.db_path,
                "config_file": str(engine.config.config_file_path),
                "embedding_provider": engine.embedder.provider_name,
                "embedding_dim": engine.embedder.dimension,
                "include_extensions_count": len(engine.config.include_extensions),
            }
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to configure repository: {exc}") from exc

    @mcp.tool(
        description=(
            "Scan and index a local repository into structural code chunks, metadata, embeddings, "
            "and dependency relationships. Uses incremental change detection by default."
        )
    )
    def index_repository(
        repo_path: str | None = None,
        incremental: bool = True,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        try:
            if repo_path and registry.default_repo_path is None:
                registry.default_repo_path = str(Path(repo_path).expanduser().resolve())
            engine = registry.get_engine(repo_path)
            summary = engine.index_repository(
                incremental=incremental, force_reindex=force_reindex
            )
            return summary.model_dump()
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Repository indexing failed: {exc}") from exc

    @mcp.tool(
        description=(
            "Detect added, modified, and deleted files in the repository and incrementally "
            "synchronize the stored index while avoiding re-analyzing unchanged code."
        )
    )
    def sync_repository(repo_path: str | None = None) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            return engine.sync_repository().model_dump()
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Repository sync failed: {exc}") from exc

    @mcp.tool(
        description=(
            "Return visibility into repository indexing status, including file counts, chunk counts, "
            "language breakdown, unsupported/errored files, and last sync summary."
        )
    )
    def get_index_status(repo_path: str | None = None) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            return engine.get_index_status().model_dump()
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to retrieve index status: {exc}") from exc

    @mcp.tool(
        description=(
            "Search the indexed codebase using natural-language or symbol queries. Supports 'hybrid' "
            "(semantic + keyword BM25), 'semantic', and 'keyword' modes, returning ranked chunks "
            "with source file paths, line locations, metadata, and related knowledge notes."
        )
    )
    def search_code(
        query: str,
        repo_path: str | None = None,
        mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
        top_k: int = 10,
        language: str | None = None,
        chunk_type: str | None = None,
        file_pattern: str | None = None,
        include_knowledge: bool = True,
    ) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            resp = engine.search_code(
                query=query,
                mode=mode,
                top_k=top_k,
                language=language,
                chunk_type=chunk_type,
                file_pattern=file_pattern,
                include_knowledge=include_knowledge,
            )
            return resp.model_dump()
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Code search failed: {exc}") from exc

    @mcp.tool(
        description=(
            "Retrieve the complete source code and surrounding file context for a selected chunk_id, "
            "symbol_name, or file_path (+ optional start_line/end_line), along with metadata and relationships."
        )
    )
    def get_code_context(
        chunk_id: str | None = None,
        file_path: str | None = None,
        symbol_name: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        context_lines: int = 8,
        include_related: bool = True,
        repo_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            return engine.get_code_context(
                chunk_id=chunk_id,
                file_path=file_path,
                symbol_name=symbol_name,
                start_line=start_line,
                end_line=end_line,
                context_lines=context_lines,
                include_related=include_related,
            )
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to retrieve code context: {exc}") from exc

    @mcp.tool(
        description=(
            "Explore relationships and dependencies for a chunk, symbol, or file: incoming callers/subclasses, "
            "outgoing calls/inheritance, file imports, and sibling symbols."
        )
    )
    def explore_related_code(
        chunk_id: str | None = None,
        symbol_name: str | None = None,
        file_path: str | None = None,
        repo_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            return engine.explore_related_code(
                chunk_id=chunk_id,
                symbol_name=symbol_name,
                file_path=file_path,
            )
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to explore related code: {exc}") from exc

    @mcp.tool(
        description=(
            "Store reusable knowledge, architectural notes, conventions, or discovered insights "
            "about the codebase so future searches and interactions benefit."
        )
    )
    def save_knowledge_note(
        title: str,
        content: str,
        category: str = "insight",
        file_paths: list[str] | None = None,
        symbols: list[str] | None = None,
        tags: list[str] | None = None,
        verified: bool = False,
        note_id: str | None = None,
        repo_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            note = engine.save_knowledge_note(
                title=title,
                content=content,
                category=category,
                file_paths=file_paths,
                symbols=symbols,
                tags=tags,
                verified=verified,
                note_id=note_id,
            )
            return note.model_dump()
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to save knowledge note: {exc}") from exc

    @mcp.tool(
        description=(
            "Search previously stored codebase knowledge notes by natural-language query, "
            "category, or linked file path."
        )
    )
    def search_knowledge(
        query: str = "",
        category: str | None = None,
        file_path: str | None = None,
        top_k: int = 5,
        repo_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            items = engine.search_knowledge(
                query=query, category=category, file_path=file_path, top_k=top_k
            )
            return {
                "query": query,
                "total_results": len(items),
                "notes": [item.model_dump() for item in items],
            }
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to search knowledge notes: {exc}") from exc

    @mcp.tool(
        description=(
            "Rate, verify, or refine an existing knowledge note so the codebase knowledge base "
            "improves over time."
        )
    )
    def rate_knowledge_note(
        note_id: str,
        helpfulness_delta: float = 1.0,
        verified: bool | None = None,
        updated_content: str | None = None,
        clear_stale: bool = False,
        repo_path: str | None = None,
    ) -> dict[str, Any]:
        try:
            engine = registry.get_engine(repo_path)
            note = engine.rate_knowledge_note(
                note_id=note_id,
                helpfulness_delta=helpfulness_delta,
                verified=verified,
                updated_content=updated_content,
                clear_stale=clear_stale,
            )
            return note.model_dump()
        except CodeMcpError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            raise ToolError(f"Failed to update knowledge note: {exc}") from exc

    @mcp.resource(
        "code-context://status",
        name="repository_status",
        description="Current indexing status and statistics for the active repository.",
        mime_type="application/json",
    )
    def resource_status() -> str:
        try:
            engine = registry.get_engine(None)
            return engine.get_index_status().model_dump_json(indent=2)
        except Exception as exc:
            raise ResourceError(str(exc)) from exc

    @mcp.resource(
        "code-context://knowledge",
        name="repository_knowledge",
        description="Stored reusable codebase knowledge notes for the active repository.",
        mime_type="application/json",
    )
    def resource_knowledge() -> str:
        try:
            engine = registry.get_engine(None)
            items = engine.search_knowledge(query="", top_k=50)
            return json.dumps([item.model_dump() for item in items], indent=2)
        except Exception as exc:
            raise ResourceError(str(exc)) from exc

    @mcp.prompt(
        description="Guide an AI coding assistant through exploring and understanding a codebase task using Code Context MCP tools."
    )
    def analyze_codebase_task(task_description: str, repo_path: str = "") -> str:
        repo_hint = f" on repository '{repo_path}'" if repo_path else ""
        return (
            f"You are analyzing a codebase{repo_hint} to accomplish: {task_description}\n\n"
            "Recommended Code Context MCP workflow:\n"
            "1. Check `get_index_status` (or `sync_repository`) to ensure the index is up to date.\n"
            "2. Call `search_knowledge` and `search_code` (mode='hybrid') with natural-language queries.\n"
            "3. Call `get_code_context` on top matching `chunk_id`s to inspect the complete source code.\n"
            "4. Call `explore_related_code` to trace callers, callees, inheritance, and imports.\n"
            "5. Persist useful architectural findings or conventions via `save_knowledge_note`."
        )

    return mcp


def run_server(
    repo_path: str | None = None,
    db_path: str | None = None,
    transport: Literal["stdio", "sse", "streamable-http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Create and run the Code Context MCP Server."""
    server = create_mcp_server(default_repo_path=repo_path, default_db_path=db_path)
    if transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(transport=transport, host=host, port=port)
