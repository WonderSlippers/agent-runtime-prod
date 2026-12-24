"""Built-in tools on a workspace folder, plus a calculator."""

from __future__ import annotations

import ast
import operator
from pathlib import Path
from typing import Annotated

from .tools import ToolRegistry

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        base, exp = _evaluate(node.left), _evaluate(node.right)
        if abs(exp) > 64 or abs(base) > 1e6:
            raise ValueError("exponent or base too large")
        return base**exp
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / // % ** ( ) are allowed")


def register_builtin_tools(reg: ToolRegistry, workspace: str | Path) -> None:
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def inside(path: str) -> Path:
        # Second line of defence behind the policy: resolve() also follows symlinks.
        target = (root / path).resolve()
        if not target.is_relative_to(root) or any(s != s.rstrip(". ") for s in Path(path).parts if s != ".."):
            raise PermissionError(f"'{path}' is outside the workspace")
        return target

    @reg.register(idempotent=True)
    def list_files() -> str:
        """List all files in the workspace with their size in bytes."""
        files = sorted(p for p in root.rglob("*") if p.is_file())
        lines = [f"{p.relative_to(root).as_posix()} ({p.stat().st_size} bytes)" for p in files]
        return "\n".join(lines) or "The workspace is empty."

    @reg.register(idempotent=True)
    def read_file(path: Annotated[str, "Path relative to the workspace, e.g. reports/q3.csv"]) -> str:
        """Read a text file from the workspace."""
        return inside(path).read_text(encoding="utf-8")

    @reg.register
    def write_file(
        path: Annotated[str, "Path relative to the workspace"],
        content: Annotated[str, "Full new content of the file"],
    ) -> str:
        """Create or overwrite a text file in the workspace."""
        target = inside(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}."

    @reg.register
    def delete_file(path: Annotated[str, "Path relative to the workspace"]) -> str:
        """Delete a file from the workspace."""
        inside(path).unlink()
        return f"Deleted {path}."

    @reg.register(idempotent=True)
    def calculator(expression: Annotated[str, "Arithmetic expression, e.g. (12.5 + 3) * 4"]) -> str:
        """Evaluate an arithmetic expression exactly."""
        return f"{_evaluate(ast.parse(expression, mode='eval')):.12g}"
