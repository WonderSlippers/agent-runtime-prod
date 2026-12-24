"""Permission rails: role-based allow / ask / deny rules on tool names and paths.

A rule maps a pattern to a decision. A pattern is a tool-name glob, optionally followed by a path
glob in parentheses, matched against the call's path-like arguments:

    {"delete_file": "ask", "write_file(protected/*)": "deny", "*": "allow"}

If several rules match, deny beats ask beats allow, so a broad allow never overrides a specific
deny. "ask" pauses the run until a human answers (see graph.py).
"""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

_RULE = re.compile(r"^([^()]+?)(?:\((.*)\))?$")
_RANK = {"deny": 3, "ask": 2, "allow": 1}
PATH_ARGS = ("path", "src", "dst", "source", "destination")


@dataclass(frozen=True)
class Decision:
    action: str  # allow | ask | deny
    rule: str  # the rule that decided, for the trace


class PermissionPolicy:
    def __init__(self, rules: dict[str, str] | None = None, default: str = "allow"):
        if default not in _RANK:
            raise ValueError(f"unknown default decision {default!r}")
        self.default = default
        self.rules: list[tuple[str, str | None, str, str]] = []
        for pattern, action in (rules or {}).items():
            m = _RULE.match(pattern.strip())
            if action not in _RANK or not m:
                raise ValueError(f"bad rule {pattern!r}: {action!r}")
            self.rules.append((m.group(1).strip(), m.group(2), action, pattern))

    def decide(self, tool: str, args: dict, workspace: bool = True) -> Decision:
        """workspace=False: the tool does not run here (declared by the client), so a path outside our
        workspace is no violation; rules still match on the path as written."""
        paths = []
        for key in PATH_ARGS:
            if isinstance(args.get(key), str) and args[key]:
                p = _normalise(args[key])
                if p is None and self.rules and workspace:
                    return Decision("deny", "path leaves the workspace")
                paths.append(posixpath.normpath(args[key].replace("\\", "/")) if p is None else p)
        hits = [
            (action, pattern)
            for tool_glob, path_glob, action, pattern in self.rules
            if fnmatchcase(tool, tool_glob)
            and (path_glob is None or any(fnmatchcase(p.casefold(), path_glob.casefold()) for p in paths))
        ]
        if not hits:
            return Decision(self.default, "default")
        return Decision(*max(hits, key=lambda h: _RANK[h[0]]))


def _normalise(raw: str) -> str | None:
    """Workspace-relative path ("./a//b/../c" -> "a/c"), or None if it points outside. Trailing dots
    and spaces are stripped per segment because Windows ignores them ("protected./x")."""
    path = posixpath.normpath(raw.replace("\\", "/"))
    if path == ".." or path.startswith(("../", "/")) or re.match(r"^[A-Za-z]:", path):
        return None
    return "/".join(s.rstrip(". ") or s for s in path.split("/")) if path != "." else ""


@dataclass(frozen=True)
class Role:
    name: str
    policy: PermissionPolicy
    can_approve: bool = False


DEFAULT_ROLES = {
    "viewer": {
        "default": "deny",
        "rules": {
            "read_file": "allow",
            "list_files": "allow",
            "calculator": "allow",
            "search_notes": "allow",
            "list_notes": "allow",
        },
        "can_approve": False,
    },
    "operator": {
        "default": "allow",
        "rules": {
            "delete_file": "ask",
            "write_file(protected/*)": "deny",
            "delete_file(protected/*)": "deny",
        },
        "can_approve": True,
    },
    "admin": {"default": "allow", "rules": {"*(protected/*)": "ask"}, "can_approve": True},
}


def load_roles(path: str | Path | None = None) -> dict[str, Role]:
    raw = json.loads(Path(path).read_text(encoding="utf-8")) if path else DEFAULT_ROLES
    return {
        name: Role(
            name,
            PermissionPolicy(r.get("rules"), r.get("default", "deny")),
            bool(r.get("can_approve")),
        )
        for name, r in raw.items()
    }
