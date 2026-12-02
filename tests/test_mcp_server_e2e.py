"""End-to-end MCP protocol tests using real stdio_client + ClientSession."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = PROJECT_ROOT / "mcp_server.py"
SAMPLE_REPO = PROJECT_ROOT / "examples" / "sample_repo"


@pytest.mark.anyio
async def test_mcp_server_end_to_end_stdio_workflow(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    shutil.copytree(SAMPLE_REPO, repo)
    db_path = tmp_path / "test_mcp.db"

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT), "serve"],
        env={"CODE_MCP_DB_PATH": str(db_path)},
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1. Verify exposed tools, resources, and prompts
            tools = await session.list_tools()
            tool_names = {t.name for t in tools.tools}
            assert {
                "configure_repository",
                "index_repository",
                "sync_repository",
                "get_index_status",
                "search_code",
                "get_code_context",
                "explore_related_code",
                "save_knowledge_note",
                "search_knowledge",
                "rate_knowledge_note",
            }.issubset(tool_names)

            resources = await session.list_resources()
            assert {str(r.uri) for r in resources.resources} >= {
                "code-context://status",
                "code-context://knowledge",
            }
            prompts = await session.list_prompts()
            assert "analyze_codebase_task" in {p.name for p in prompts.prompts}

            # 2. Configure and index repository
            cfg_res = await session.call_tool(
                "configure_repository", {"repo_path": str(repo)}
            )
            assert not cfg_res.is_error
            cfg_data = json.loads(cfg_res.content[0].text)
            assert cfg_data["status"] == "configured"

            idx_res = await session.call_tool("index_repository", {})
            assert not idx_res.is_error
            idx_data = json.loads(idx_res.content[0].text)
            assert idx_data["files_indexed"] >= 5

            # 3. Search via MCP tool
            search_res = await session.call_tool(
                "search_code",
                {"query": "check bearer token expiration", "mode": "hybrid", "top_k": 3},
            )
            assert not search_res.is_error
            search_data = json.loads(search_res.content[0].text)
            assert search_data["total_results"] >= 1
            top_hit = search_data["results"][0]
            assert top_hit["file_path"] == "auth.py"

            # 4. Retrieve complete source code via get_code_context
            ctx_res = await session.call_tool(
                "get_code_context", {"chunk_id": top_hit["chunk_id"]}
            )
            assert not ctx_res.is_error
            ctx_data = json.loads(ctx_res.content[0].text)
            assert "def " in ctx_data["source_code"]

            # 5. Explore related code
            rel_res = await session.call_tool(
                "explore_related_code", {"symbol_name": "ApiGateway.handle_get_profile"}
            )
            assert not rel_res.is_error
            rel_data = json.loads(rel_res.content[0].text)
            assert len(rel_data["outgoing_dependencies"]) >= 3

            # 6. Save & retrieve reusable knowledge
            save_res = await session.call_tool(
                "save_knowledge_note",
                {
                    "title": "Token Format",
                    "content": "Tokens use 4 colon-separated parts: user_id:role:expires:hmac.",
                    "file_paths": ["auth.py"],
                    "symbols": ["TokenManager.verify_bearer_token"],
                    "tags": ["auth", "token"],
                },
            )
            assert not save_res.is_error
            saved_note = json.loads(save_res.content[0].text)

            k_res = await session.call_tool(
                "search_knowledge", {"query": "colon separated token format"}
            )
            k_data = json.loads(k_res.content[0].text)
            assert k_data["total_results"] >= 1
            assert k_data["notes"][0]["note"]["note_id"] == saved_note["note_id"]

            # 7. Read MCP resource & prompt
            res_read = await session.read_resource("code-context://status")
            status_json = json.loads(res_read.contents[0].text)
            assert status_json["total_chunks"] > 0

            prompt_res = await session.get_prompt(
                "analyze_codebase_task", {"task_description": "Audit auth flow"}
            )
            assert len(prompt_res.messages) >= 1

            # 8. Clear error message on invalid tool arguments
            err_res = await session.call_tool(
                "get_code_context", {"chunk_id": "nonexistent_chunk_123"}
            )
            assert err_res.is_error is True
            assert "not found" in err_res.content[0].text.lower()
