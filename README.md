# Code Context MCP Server

A Model Context Protocol (MCP) server and CLI that indexes local source-code repositories at structural language boundaries, generates searchable vector embeddings and FTS5 keyword indexes, performs hybrid search, maps code relationships, maintains incremental synchronization, and preserves reusable codebase knowledge that improves over time.

## Key Capabilities

- **Repository Configuration & Scanning** (`src/code_mcp/config.py`, `src/code_mcp/scanner.py`):
  - Configurable extensions, ignored directories, `.gitignore` support, and file size limits.
  - Gracefully handles unsupported extensions, binary files, oversized files, and invalid UTF-8 encodings without halting indexing.
- **Structural Parsing & Metadata** (`src/code_mcp/parser.py`):
  - Python `ast` parser extracting classes, methods, functions, async functions, module headers, signatures, decorators, parameters, return types, docstrings, imports, inheritance, and call targets.
  - Structural brace/heading parsers for TypeScript, JavaScript, Go, Rust, Java, C/C++, C#, Kotlin, Swift, Scala, PHP, and Markdown, plus overlapping line-window fallback for oversized chunks or syntax errors.
- **Vector Embeddings & Storage** (`src/code_mcp/embeddings.py`, `src/code_mcp/storage.py`):
  - Offline `LocalSemanticEmbedder` (NumPy 384-dim semantic feature hashing with identifier splitting, stemming, and programming-domain concept expansion) plus optional `OpenAIEmbeddingProvider`.
  - Persistent SQLite database with FTS5 BM25 virtual tables (`chunks_fts`, `knowledge_fts`), vector BLOB storage, file tracking, and relationship graph tables.
- **Hybrid Search & Context Retrieval** (`src/code_mcp/search.py`, `src/code_mcp/engine.py`):
  - Supports `semantic`, `keyword` (FTS5 BM25), and `hybrid` (Reciprocal Rank Fusion + blended scoring + symbol boost) search modes.
  - Retrieves full source code with surrounding context lines and cross-file relationship exploration (`calls`, `inherits`, `imports`, `contains`, and incoming callers/references).
- **Incremental Synchronization**:
  - SHA-256 content hashing skips unchanged files and reuses cached chunk embeddings even inside modified files, while detecting added/removed files and flagging stale knowledge notes.
- **Reusable Knowledge Base**:
  - Stores architectural notes, conventions, and gotchas (`save_knowledge_note`), surfaces them automatically alongside code search and context lookup, and improves ranking over time via `rate_knowledge_note` (`helpfulness_score`, `verified`, and `usage_count`).
- **Graceful Degradation**:
  - Embedding outages degrade hybrid search cleanly to keyword search with explicit warnings, and invalid paths/DB failures raise structured errors.

## Exposed MCP Tools, Resources & Prompts

| MCP Primitive | Name | Purpose |
| --- | --- | --- |
| Tool | `configure_repository` | Configure repo path, DB path, extensions, exclusions, and embedding provider |
| Tool | `index_repository` | Index repository into structural chunks, embeddings, and relationships |
| Tool | `sync_repository` | Incrementally process added, modified, and removed files |
| Tool | `get_index_status` | Inspect file counts, chunk counts, languages, and file errors/warnings |
| Tool | `search_code` | Run `hybrid`, `semantic`, or `keyword` search with optional filters |
| Tool | `get_code_context` | Retrieve full source code, surrounding lines, metadata, and notes |
| Tool | `explore_related_code` | Explore incoming/outgoing calls, inheritance, imports, and siblings |
| Tool | `save_knowledge_note` | Persist reusable codebase notes linked to files, symbols, and tags |
| Tool | `search_knowledge` | Query stored knowledge notes |
| Tool | `rate_knowledge_note` | Rate, verify, or refine notes so context quality improves over time |
| Resource | `code-context://status` | JSON repository indexing status |
| Resource | `code-context://knowledge` | JSON list of stored reusable knowledge notes |
| Prompt | `analyze_codebase_task` | Guided assistant workflow across index, search, context, and notes |

## Quick Start

### 1. Run Tests

```bash
.venv/bin/pytest -v
```

### 2. Run the End-to-End AI Assistant MCP Demo

Demonstrates a real MCP client connecting over `stdio` to index `examples/sample_repo`, run natural-language hybrid search, retrieve complete source code, explore cross-file dependencies, save & reuse knowledge notes, and perform incremental sync:

```bash
.venv/bin/python examples/mcp_assistant_demo.py
```

### 3. CLI Usage

```bash
# Index a repository
.venv/bin/python mcp_server.py index examples/sample_repo

# Hybrid search
.venv/bin/python mcp_server.py search examples/sample_repo "throttle burst traffic and verify token"

# Retrieve full source code for a symbol
.venv/bin/python mcp_server.py show examples/sample_repo --symbol TokenManager.verify_bearer_token

# Explore dependencies
.venv/bin/python mcp_server.py related examples/sample_repo --symbol ApiGateway.handle_get_profile

# Check indexing status
.venv/bin/python mcp_server.py status examples/sample_repo

# Run an interactive MCP stdio client demo
.venv/bin/python mcp_server.py demo examples/sample_repo
```

### 4. Integrating with an MCP-Compatible AI Coding Assistant

Add an entry like `mcp_config.example.json` to your MCP client configuration (Claude Desktop, Cursor, Antigravity, etc.):

```json
{
  "mcpServers": {
    "code-context": {
      "command": "/path/to/code_mcp/.venv/bin/python",
      "args": [
        "/path/to/code_mcp/mcp_server.py",
        "serve",
        "--repo",
        "/path/to/your/repository"
      ]
    }
  }
}
```
