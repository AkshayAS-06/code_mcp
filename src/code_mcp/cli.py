"""Command-line interface for Code Context MCP Server."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from code_mcp.engine import CodeContextEngine
from code_mcp.models import CodeMcpError
from code_mcp.server import run_server


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2))


def _format_sync_summary(summary: dict[str, Any]) -> None:
    print(f"Repository: {summary['root_path']} (id: {summary['repo_id']})")
    print(
        f"Mode: {'incremental' if summary['incremental'] else 'full'} | "
        f"Duration: {summary['duration_ms']} ms"
    )
    print(
        f"Files -> scanned: {summary['files_scanned']}, "
        f"indexed: {summary['files_indexed']}, "
        f"unchanged: {summary['files_unchanged']}, "
        f"removed: {summary['files_removed']}, "
        f"unsupported: {summary['files_unsupported']}, "
        f"errored: {summary['files_errored']}"
    )
    print(
        f"Chunks -> added/updated: {summary['chunks_added_or_updated']}, "
        f"reused: {summary['chunks_reused']}, "
        f"removed: {summary['chunks_removed']} | "
        f"Relationships: {summary['relationships_indexed']}"
    )
    if summary.get("stale_notes_flagged"):
        print(f"Knowledge notes flagged stale: {summary['stale_notes_flagged']}")
    for warn in summary.get("warnings", []):
        print(f"[WARNING] {warn}")
    for err in summary.get("errors", []):
        print(f"[ERROR] {err.get('file_path')}: {err.get('error')}")


def _format_status(report: dict[str, Any]) -> None:
    print(f"Repository Status: {report['status']}")
    print(f"Root: {report['root_path']} (id: {report['repo_id']})")
    print(f"Database: {report['db_path']}")
    print(f"Embeddings: {report['embedding_provider']} ({report['embedding_dim']} dims)")
    print(
        f"Files -> total tracked: {report['total_tracked_files']}, "
        f"indexed: {report['indexed_files']}, "
        f"unsupported: {report['unsupported_files']}, "
        f"errors: {report['error_files']}"
    )
    print(
        f"Index -> chunks: {report['total_chunks']}, "
        f"relationships: {report['total_relationships']}, "
        f"knowledge notes: {report['total_knowledge_notes']}"
    )
    if report.get("languages"):
        langs = ", ".join(f"{k}: {v}" for k, v in report["languages"].items())
        print(f"Languages: {langs}")
    if report.get("last_indexed_at"):
        print(f"Last indexed: {report['last_indexed_at']}")
    if report.get("file_errors"):
        print("File warnings/errors:")
        for item in report["file_errors"][:10]:
            print(f"  - [{item['status']}] {item['file_path']}: {item['error']}")


def _format_search(resp: dict[str, Any]) -> None:
    print(f"Query: {resp['query']!r} | Mode: {resp['mode']} | Results: {resp['total_results']}")
    for warn in resp.get("warnings", []):
        print(f"[WARNING] {warn}")
    for idx, res in enumerate(resp.get("results", []), start=1):
        print(
            f"\n[{idx}] {res['qualified_name']} ({res['chunk_type']}, {res['language']}) "
            f"- {res['file_path']}:{res['start_line']}-{res['end_line']}"
        )
        print(
            f"    chunk_id={res['chunk_id']} | score={res['hybrid_score']} "
            f"(sem={res['semantic_score']}, kw={res['keyword_score']}) | {', '.join(res['match_reasons'])}"
        )
        if res.get("signature"):
            print(f"    signature: {res['signature']}")
        if res.get("docstring"):
            first_doc = res["docstring"].splitlines()[0]
            print(f"    docstring: {first_doc}")
        for line in res["snippet"].splitlines()[:8]:
            print(f"      | {line}")
    if resp.get("related_knowledge"):
        print("\nRelated Reusable Knowledge:")
        for k in resp["related_knowledge"]:
            note = k["note"]
            print(f"  * [{note['category']}] {note['title']} (id={note['note_id']}, score={k['score']})")
            print(f"    {note['content']}")


async def _run_mcp_demo(repo_path: str) -> None:
    """Demonstrate a real MCP client connecting over stdio and executing AI assistant workflows."""
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    repo_resolved = str(Path(repo_path).expanduser().resolve())
    server_script = str(Path(__file__).resolve().parents[2] / "mcp_server.py")
    params = StdioServerParameters(
        command=sys.executable,
        args=[server_script, "serve", "--repo", repo_resolved],
    )

    print(f"Starting MCP stdio client against repository: {repo_resolved}\n")
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            print(f"Connected! Exposed MCP tools ({len(tools_res.tools)}):")
            for t in tools_res.tools:
                print(f"  - {t.name}: {t.description}")

            print("\n1) Indexing repository via MCP tool `index_repository`...")
            idx_res = await session.call_tool("index_repository", {"repo_path": repo_resolved})
            idx_data = json.loads(idx_res.content[0].text)
            _format_sync_summary(idx_data)

            print("\n2) Searching codebase via MCP tool `search_code` (hybrid)...")
            search_res = await session.call_tool(
                "search_code",
                {"query": "authenticate token user verification", "mode": "hybrid", "top_k": 3},
            )
            search_data = json.loads(search_res.content[0].text)
            _format_search(search_data)

            if search_data.get("results"):
                top_chunk_id = search_data["results"][0]["chunk_id"]
                print(f"\n3) Retrieving full source context for chunk `{top_chunk_id}` via `get_code_context`...")
                ctx_res = await session.call_tool("get_code_context", {"chunk_id": top_chunk_id})
                ctx_data = json.loads(ctx_res.content[0].text)
                print(f"File: {ctx_data['file_path']}:{ctx_data['start_line']}-{ctx_data['end_line']}")
                print(ctx_data["source_code"])

                print(f"\n4) Exploring relationships via `explore_related_code`...")
                rel_res = await session.call_tool("explore_related_code", {"chunk_id": top_chunk_id})
                rel_data = json.loads(rel_res.content[0].text)
                print(
                    f"Outgoing edges: {len(rel_data['outgoing_dependencies'])}, "
                    f"Incoming references: {len(rel_data['incoming_references'])}"
                )

            print("\n5) Saving reusable knowledge note via `save_knowledge_note`...")
            note_res = await session.call_tool(
                "save_knowledge_note",
                {
                    "title": "Code Context MCP Demo Note",
                    "content": "Verified end-to-end MCP tool flow over stdio transport.",
                    "category": "convention",
                    "tags": ["mcp", "demo"],
                    "verified": True,
                },
            )
            note_data = json.loads(note_res.content[0].text)
            print(f"Saved knowledge note id={note_data['note_id']}: {note_data['title']}")

            print("\n6) Checking repository status via `get_index_status`...")
            status_res = await session.call_tool("get_index_status", {})
            status_data = json.loads(status_res.content[0].text)
            _format_status(status_data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="code-context-mcp",
        description="Code Context MCP Server CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Run the MCP server")
    p_serve.add_argument("--repo", default=None, help="Default repository path")
    p_serve.add_argument("--db", default=None, help="Override SQLite DB path")
    p_serve.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol",
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    # configure
    p_cfg = sub.add_parser("configure", help="Configure a local repository")
    p_cfg.add_argument("repo_path")
    p_cfg.add_argument("--db", default=None)
    p_cfg.add_argument("--provider", default=None, help="Embedding provider (local|openai)")
    p_cfg.add_argument("--json", action="store_true")

    # index
    p_idx = sub.add_parser("index", help="Index a repository")
    p_idx.add_argument("repo_path")
    p_idx.add_argument("--db", default=None)
    p_idx.add_argument("--force", action="store_true", help="Force full re-index")
    p_idx.add_argument("--json", action="store_true")

    # sync
    p_sync = sub.add_parser("sync", help="Incrementally synchronize repository changes")
    p_sync.add_argument("repo_path")
    p_sync.add_argument("--db", default=None)
    p_sync.add_argument("--json", action="store_true")

    # status
    p_status = sub.add_parser("status", help="Show repository index status")
    p_status.add_argument("repo_path")
    p_status.add_argument("--db", default=None)
    p_status.add_argument("--json", action="store_true")

    # search
    p_search = sub.add_parser("search", help="Search indexed code")
    p_search.add_argument("repo_path")
    p_search.add_argument("query")
    p_search.add_argument("--db", default=None)
    p_search.add_argument("--mode", choices=["hybrid", "semantic", "keyword"], default="hybrid")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--language", default=None)
    p_search.add_argument("--chunk-type", default=None)
    p_search.add_argument("--file-pattern", default=None)
    p_search.add_argument("--json", action="store_true")

    # show
    p_show = sub.add_parser("show", help="Retrieve complete source code for a chunk/symbol/file")
    p_show.add_argument("repo_path")
    p_show.add_argument("--db", default=None)
    p_show.add_argument("--chunk-id", default=None)
    p_show.add_argument("--symbol", default=None)
    p_show.add_argument("--file", default=None)
    p_show.add_argument("--start", type=int, default=None)
    p_show.add_argument("--end", type=int, default=None)
    p_show.add_argument("--json", action="store_true")

    # related
    p_rel = sub.add_parser("related", help="Explore relationships and dependencies")
    p_rel.add_argument("repo_path")
    p_rel.add_argument("--db", default=None)
    p_rel.add_argument("--chunk-id", default=None)
    p_rel.add_argument("--symbol", default=None)
    p_rel.add_argument("--file", default=None)
    p_rel.add_argument("--json", action="store_true")

    # note
    p_note = sub.add_parser("note", help="Save a reusable codebase knowledge note")
    p_note.add_argument("repo_path")
    p_note.add_argument("title")
    p_note.add_argument("content")
    p_note.add_argument("--db", default=None)
    p_note.add_argument("--category", default="insight")
    p_note.add_argument("--files", nargs="*", default=[])
    p_note.add_argument("--symbols", nargs="*", default=[])
    p_note.add_argument("--tags", nargs="*", default=[])
    p_note.add_argument("--verified", action="store_true")
    p_note.add_argument("--json", action="store_true")

    # notes
    p_notes = sub.add_parser("notes", help="Search stored reusable knowledge notes")
    p_notes.add_argument("repo_path")
    p_notes.add_argument("--db", default=None)
    p_notes.add_argument("--query", default="")
    p_notes.add_argument("--category", default=None)
    p_notes.add_argument("--top-k", type=int, default=10)
    p_notes.add_argument("--json", action="store_true")

    # demo
    p_demo = sub.add_parser("demo", help="Run an end-to-end MCP client demo over stdio")
    p_demo.add_argument("repo_path")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "serve":
            run_server(
                repo_path=args.repo,
                db_path=args.db,
                transport=args.transport,
                host=args.host,
                port=args.port,
            )
            return 0

        if args.command == "demo":
            asyncio.run(_run_mcp_demo(args.repo_path))
            return 0

        if args.command == "configure":
            engine = CodeContextEngine.configure_repository(
                root_path=args.repo_path,
                db_path=args.db,
                embedding_provider=args.provider,
            )
            try:
                data = {
                    "repo_id": engine.config.repo_id,
                    "root_path": engine.config.root_path,
                    "db_path": engine.config.db_path,
                    "config_file": str(engine.config.config_file_path),
                    "embedding_provider": engine.embedder.provider_name,
                }
                if args.json:
                    _print_json(data)
                else:
                    print(f"Configured {data['root_path']} -> {data['config_file']}")
            finally:
                engine.close()
            return 0

        engine = CodeContextEngine(root_path=args.repo_path, db_path=args.db)
        try:
            if args.command == "index":
                res = engine.index_repository(
                    incremental=not args.force, force_reindex=args.force
                ).model_dump()
                _print_json(res) if args.json else _format_sync_summary(res)
            elif args.command == "sync":
                res = engine.sync_repository().model_dump()
                _print_json(res) if args.json else _format_sync_summary(res)
            elif args.command == "status":
                res = engine.get_index_status().model_dump()
                _print_json(res) if args.json else _format_status(res)
            elif args.command == "search":
                res = engine.search_code(
                    query=args.query,
                    mode=args.mode,
                    top_k=args.top_k,
                    language=args.language,
                    chunk_type=args.chunk_type,
                    file_pattern=args.file_pattern,
                ).model_dump()
                _print_json(res) if args.json else _format_search(res)
            elif args.command == "show":
                res = engine.get_code_context(
                    chunk_id=args.chunk_id,
                    file_path=args.file,
                    symbol_name=args.symbol,
                    start_line=args.start,
                    end_line=args.end,
                )
                if args.json:
                    _print_json(res)
                else:
                    print(
                        f"=== {res['file_path']}:{res['start_line']}-{res['end_line']} "
                        f"({res['qualified_name'] or res['chunk_type']}) ==="
                    )
                    print(res["source_code"])
            elif args.command == "related":
                res = engine.explore_related_code(
                    chunk_id=args.chunk_id,
                    symbol_name=args.symbol,
                    file_path=args.file,
                )
                _print_json(res)
            elif args.command == "note":
                res = engine.save_knowledge_note(
                    title=args.title,
                    content=args.content,
                    category=args.category,
                    file_paths=args.files,
                    symbols=args.symbols,
                    tags=args.tags,
                    verified=args.verified,
                ).model_dump()
                _print_json(res)
            elif args.command == "notes":
                items = [
                    i.model_dump()
                    for i in engine.search_knowledge(
                        query=args.query, category=args.category, top_k=args.top_k
                    )
                ]
                _print_json(items)
        finally:
            engine.close()
        return 0
    except CodeMcpError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
