#!/usr/bin/env python3
"""Register VoxLatch across installed MCP clients (Claude Code, Cursor, Antigravity, OpenCode)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
PYTHON_BIN = PROJECT_ROOT / ".venv" / "bin" / "python"


def _upsert_standard_mcp_json(config_path: Path, server_name: str, dry_run: bool) -> bool:
    if not config_path.parent.exists():
        return False
    data: dict = {}
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[skip] Could not parse {config_path}: {exc}")
            return False
    servers = data.setdefault("mcpServers", {})
    servers[server_name] = {
        "command": str(PYTHON_BIN),
        "args": ["-m", "telegram_call_mcp.mcp_server"],
    }
    if dry_run:
        print(f"[dry-run] Would update {config_path} -> mcpServers.{server_name}")
    else:
        config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"[updated] {config_path} -> mcpServers.{server_name}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Register VoxLatch MCP server in local agent configs.")
    parser.add_argument("--name", default="voxlatch", help="MCP server key name (default: voxlatch)")
    parser.add_argument("--dry-run", action="store_true", help="Preview config paths without writing")
    args = parser.parse_args()

    if not PYTHON_BIN.exists():
        print(f"Error: {PYTHON_BIN} not found. Create .venv and install dependencies first.", file=sys.stderr)
        sys.exit(1)

    home = Path.home()
    candidates = [
        home / ".claude.json",
        home / ".cursor" / "mcp.json",
        home / ".gemini" / "config" / "mcp_config.json",
    ]
    updated = 0
    for path in candidates:
        if path.exists():
            if _upsert_standard_mcp_json(path, args.name, args.dry_run):
                updated += 1

    if updated == 0:
        print("No existing MCP config files found. Add this block to your MCP client:")
        print(
            json.dumps(
                {
                    "mcpServers": {
                        args.name: {
                            "command": str(PYTHON_BIN),
                            "args": ["-m", "telegram_call_mcp.mcp_server"],
                        }
                    }
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
