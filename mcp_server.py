#!/usr/bin/env python3
"""Convenience entrypoint for Code Context MCP Server (works without package installation)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from code_mcp.cli import main  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Default to serving MCP over stdio when invoked directly by an MCP client
        sys.argv.append("serve")
    raise SystemExit(main())
