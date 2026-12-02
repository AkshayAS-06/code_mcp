"""End-to-end demonstration of an AI coding assistant using the Code Context MCP Server."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def run_assistant_workflow() -> None:
    project_root = Path(__file__).resolve().parents[1]
    source_sample = project_root / "examples" / "sample_repo"
    server_script = project_root / "mcp_server.py"

    with tempfile.TemporaryDirectory() as tmpdir:
        sample_repo = Path(tmpdir) / "sample_repo"
        shutil.copytree(source_sample, sample_repo)
        db_path = str(Path(tmpdir) / "demo_index.db")
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_script), "serve"],
            env={"CODE_MCP_DB_PATH": db_path},
        )

        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                print(f"[Assistant] Discovered {len(tools.tools)} MCP tools.")

                # Step 1: Configure & index repository
                await session.call_tool(
                    "configure_repository",
                    {"repo_path": str(sample_repo), "db_path": db_path},
                )
                idx = json.loads(
                    (await session.call_tool("index_repository", {})).content[0].text
                )
                print(
                    f"[Assistant] Indexed {idx['files_indexed']} files -> "
                    f"{idx['chunks_added_or_updated']} structural chunks, "
                    f"{idx['relationships_indexed']} relationships."
                )

                # Step 2: Natural-language semantic/hybrid query (without exact identifier names)
                query = "How does the API throttle burst traffic and check user credentials?"
                search_data = json.loads(
                    (
                        await session.call_tool(
                            "search_code",
                            {"query": query, "mode": "hybrid", "top_k": 4},
                        )
                    )
                    .content[0]
                    .text
                )
                print(f"\n[Assistant] Search results for: {query!r}")
                for rank, item in enumerate(search_data["results"], start=1):
                    print(
                        f"  {rank}. {item['qualified_name']} ({item['file_path']}:{item['start_line']}-{item['end_line']}) "
                        f"score={item['hybrid_score']}"
                    )

                # Step 3: Retrieve full source code for top hit & explore relationships
                top = search_data["results"][0]
                ctx = json.loads(
                    (
                        await session.call_tool(
                            "get_code_context", {"chunk_id": top["chunk_id"]}
                        )
                    )
                    .content[0]
                    .text
                )
                print(f"\n[Assistant] Full source for {ctx['qualified_name']}:")
                print(ctx["source_code"])

                rels = json.loads(
                    (
                        await session.call_tool(
                            "explore_related_code", {"symbol_name": "ApiGateway.handle_get_profile"}
                        )
                    )
                    .content[0]
                    .text
                )
                print(
                    f"\n[Assistant] ApiGateway.handle_get_profile outgoing dependencies: "
                    f"{[e['target_symbol'] for e in rels['outgoing_dependencies']]}"
                )

                # Step 4: Save reusable knowledge discovered during exploration
                saved = json.loads(
                    (
                        await session.call_tool(
                            "save_knowledge_note",
                            {
                                "title": "Gateway Request Pipeline Order",
                                "content": (
                                    "ApiGateway.handle_get_profile checks SlidingWindowLimiter.allow_request "
                                    "before TokenManager.verify_bearer_token so unauthenticated bursts are rejected early."
                                ),
                                "category": "architecture",
                                "file_paths": ["router.py", "rate_limiter.py", "auth.py"],
                                "symbols": ["ApiGateway.handle_get_profile", "SlidingWindowLimiter.allow_request"],
                                "tags": ["gateway", "rate-limit", "auth"],
                                "verified": True,
                            },
                        )
                    )
                    .content[0]
                    .text
                )
                print(f"\n[Assistant] Saved reusable note: {saved['note_id']} ({saved['title']})")

                # Step 5: Future interaction automatically retrieves saved knowledge
                followup = json.loads(
                    (
                        await session.call_tool(
                            "search_code",
                            {"query": "gateway request ordering rate limit before auth", "top_k": 2},
                        )
                    )
                    .content[0]
                    .text
                )
                print(
                    f"[Assistant] Follow-up search surfaced {len(followup['related_knowledge'])} "
                    f"reusable knowledge note(s): {[k['note']['title'] for k in followup['related_knowledge']]}"
                )

                # Step 6: Incremental sync avoids re-analyzing unchanged code
                sync_data = json.loads(
                    (await session.call_tool("sync_repository", {})).content[0].text
                )
                print(
                    f"[Assistant] Incremental sync: indexed={sync_data['files_indexed']}, "
                    f"unchanged_skipped={sync_data['files_unchanged']}"
                )


if __name__ == "__main__":
    asyncio.run(run_assistant_workflow())
