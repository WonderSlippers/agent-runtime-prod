"""A small MCP server exposing a note store (official Python SDK 2.x).

    python mcp_servers/notes_server.py              stdio
    python mcp_servers/notes_server.py --sse 8010   SSE on 127.0.0.1:8010

The store is a JSON file whose path comes from the NOTES_PATH environment variable,
so several servers can run side by side.
"""

import json
import os
import re
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

STORE = Path(os.environ.get("NOTES_PATH", "notes.json"))
server = MCPServer("notes")


def _load() -> list[dict]:
    return json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else []


def _save(notes: list[dict]) -> None:
    STORE.write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")


@server.tool()
def add_note(title: str, text: str) -> str:
    """Save a note with a title and text. A note with the same title is replaced."""
    notes = [n for n in _load() if n["title"].lower() != title.lower()]
    notes.append({"title": title, "text": text})
    _save(notes)
    return f"Saved note '{title}'."


def _word_hits(notes: list[dict], q: str) -> list[dict]:
    """Notes sharing at least one word of 3+ characters with the query, most shared words first."""
    words = {w for w in re.findall(r"[a-z0-9]+", q) if len(w) >= 3}
    scored = [
        (sum(w in f"{n['title']} {n['text']}".lower() for w in words), i, n) for i, n in enumerate(notes)
    ]
    return [n for s, _, n in sorted(scored, key=lambda x: (-x[0], x[1])) if s > 0]


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def search_notes(query: str) -> str:
    """Find notes whose title or text contains the query (case-insensitive)."""
    q = query.lower()
    notes = _load()
    hits = [n for n in notes if q in n["title"].lower() or q in n["text"].lower()]
    if not hits:  # nothing contains the whole query: fall back to its words
        hits = _word_hits(notes, q)
    if not hits:
        return f"No notes match '{query}'."
    return "\n".join(f"[{n['title']}] {n['text']}" for n in hits)


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def list_notes() -> str:
    """List the titles of all notes."""
    notes = _load()
    return f"{len(notes)} notes: " + ", ".join(n["title"] for n in notes) if notes else "No notes."


if __name__ == "__main__":
    if "--sse" in sys.argv:
        server.run("sse", host="127.0.0.1", port=int(sys.argv[sys.argv.index("--sse") + 1]))
    else:
        server.run()
