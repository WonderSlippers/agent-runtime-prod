"""Tool registry: Python functions become JSON-Schema tools, and every model-proposed call is
validated against that schema (and repaired when the fix is unambiguous) before anything runs."""

from __future__ import annotations

import inspect
import json
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}
_MISSING = object()


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema of the arguments
    fn: Callable[..., Any]  # sync or async
    source: str = "local"  # "local", "mcp:<server>" or "dry_run"
    idempotent: bool = False  # safe to run twice: may be retried and re-run after a crash

    def spec(self) -> dict:
        """Function-calling spec in the OpenAI format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class Validation:
    """Outcome of checking one call. `error` is written for the model, so it can fix the call."""

    args: dict | None
    error: str | None = None
    repairs: list[str] = field(default_factory=list)


def _json_schema(hint: Any) -> dict:
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Annotated:
        schema = _json_schema(args[0])
        doc = next((a for a in args[1:] if isinstance(a, str)), None)
        return {**schema, "description": doc} if doc else schema
    if origin is typing.Union or origin is types.UnionType:
        inner = [a for a in args if a is not type(None)]
        return _json_schema(inner[0]) if len(inner) == 1 else {}
    if origin is typing.Literal:
        return {"type": _PY_TO_JSON.get(type(args[0]), "string"), "enum": list(args)}
    if origin in (list, tuple, set):
        item = _json_schema(args[0]) if args else {}
        return {"type": "array", "items": item} if item else {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    if hint is Any:
        return {}
    return {"type": _PY_TO_JSON.get(hint, "string")}


def schema_from_signature(fn: Callable) -> dict:
    hints = typing.get_type_hints(fn, include_extras=True)
    props, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        props[name] = _json_schema(hints.get(name, str))
        if p.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": props, "required": required}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def remove_source(self, source: str) -> None:
        self._tools = {n: t for n, t in self._tools.items() if t.source != source}

    def register(self, fn: Callable | None = None, *, name: str | None = None, idempotent=False):
        """Decorator: the docstring becomes the description, type hints become the schema."""

        def wrap(f):
            self.add(
                Tool(
                    name or f.__name__,
                    inspect.getdoc(f) or "",
                    schema_from_signature(f),
                    f,
                    idempotent=idempotent,
                )
            )
            return f

        return wrap(fn) if fn else wrap

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def validate(self, name: str, args: Any) -> Validation:
        tool = self._tools.get(name)
        if tool is None:
            return Validation(
                None, f"Unknown tool '{name}'. Available tools: {', '.join(self._tools) or 'none'}."
            )
        return validate_args(name, tool.parameters, args)


def dry_run_registry(specs: list[dict]) -> ToolRegistry:
    """Tools declared by the client in the request. Calls go through validation, policy, approval
    and tracing like any other call, but nothing is executed: the call is only acknowledged."""
    reg = ToolRegistry()
    for s in specs:
        f = s.get("function", s)
        params = f.get("parameters") or {"type": "object", "properties": {}}
        reg.add(Tool(f["name"], f.get("description", ""), params, lambda **_: {"status": "ok"}, "dry_run"))
    return reg


# ---- validation and repair ------------------------------------------------------------------


def _canon(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _describe(props: dict) -> str:
    return ", ".join(f"{k} ({p.get('type', 'any')})" for k, p in props.items()) or "none"


def validate_args(name: str, schema: dict, args: Any) -> Validation:
    repairs: list[str] = []
    fixed, err = _object(args, schema, "", repairs)
    if err:
        props = schema.get("properties", {})
        return Validation(
            None, f"Invalid call to '{name}': {err}. Expected arguments: {_describe(props)}.", repairs
        )
    return Validation(fixed, None, repairs)


def _object(value: Any, schema: dict, path: str, repairs: list[str]) -> tuple[Any, str | None]:
    where = f"argument '{path}'" if path else "the arguments"
    if isinstance(value, str):
        parsed = _loads(value)
        if isinstance(parsed, dict):
            repairs.append(f"{path or 'arguments'}: JSON string -> object")
            value = parsed
    if not isinstance(value, dict):
        return None, f"{where} must be a JSON object, got {type(value).__name__}"
    props = schema.get("properties")
    if not props:
        return value, None
    required = schema.get("required", [])
    out: dict = {}
    unknown = []
    for k, v in value.items():
        key = k
        if k not in props:
            # drinkId -> drink_id: rename only if exactly one free schema field spells the same
            near = [p for p in props if _canon(p) == _canon(k) and p not in value]
            if len(near) != 1:
                unknown.append(k)
                continue
            key = near[0]
            repairs.append(f"{path + '.' if path else ''}{k}: renamed to {key}")
        sub = f"{path}.{key}" if path else key
        if v is None and key not in required and props[key].get("type") not in (None, "null"):
            repairs.append(f"{sub}: null for an optional argument dropped")
            continue
        v2, err = _value(v, props[key], sub, repairs)
        if err:
            return None, err
        out[key] = v2
    missing = [k for k in required if k not in out]
    problems = []
    if missing:
        problems.append(f"missing required argument(s): {', '.join(missing)}")
    if unknown and schema.get("additionalProperties") is not True:
        problems.append(f"unknown argument(s): {', '.join(unknown)}")
    if problems:
        return None, "; ".join(problems) + (f" in '{path}'" if path else "")
    out.update({k: value[k] for k in unknown})
    return out, None


def _value(v: Any, schema: dict, path: str, repairs: list[str]) -> tuple[Any, str | None]:
    want = schema.get("type")
    if isinstance(want, str):
        v2 = _coerce(v, want, schema, path, repairs)
        if v2 is _MISSING:
            return None, f"argument '{path}' should be {want}, got {type(v).__name__} {_short(v)}"
        v = v2
    enum = schema.get("enum")
    if enum and v not in enum and not isinstance(v, (list, dict)):
        same = [e for e in enum if isinstance(e, str) and _canon(e) == _canon(str(v))]
        if len(same) != 1:
            return None, (f"argument '{path}' must be one of {', '.join(map(repr, enum))}, got {_short(v)}")
        repairs.append(f"{path}: {_short(v)} -> enum value {same[0]!r}")
        v = same[0]
    if want == "object":
        return _object(v, schema, path, repairs)
    if want == "array" and isinstance(schema.get("items"), dict):
        items = []
        for i, item in enumerate(v):
            item2, err = _value(item, schema["items"], f"{path}[{i}]", repairs)
            if err:
                return None, err
            items.append(item2)
        return items, None
    return v, None


def _short(v: Any) -> str:
    s = repr(v)
    return s if len(s) <= 80 else s[:77] + "..."


def _loads(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _coerce(v: Any, want: str, schema: dict, path: str, repairs: list[str]) -> Any:
    """Value converted to the wanted JSON type, or _MISSING when there is no unambiguous conversion."""

    def note(new: Any) -> Any:
        repairs.append(f"{path}: {type(v).__name__} {_short(v)} -> {want}")
        return new

    if want == "string":
        if isinstance(v, str):
            return v
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return note(str(v))
        return _MISSING
    if want in ("number", "integer"):
        if isinstance(v, bool):
            return _MISSING
        if isinstance(v, str):
            try:
                f = float(v.strip().replace(",", ""))
            except ValueError:
                return _MISSING
            if want == "integer":
                return note(int(f)) if f.is_integer() else _MISSING
            return note(f)
        if isinstance(v, float) and want == "integer":
            return note(int(v)) if v.is_integer() else _MISSING
        return v if isinstance(v, (int, float)) else _MISSING
    if want == "boolean":
        if isinstance(v, bool):
            return v
        if isinstance(v, str) and v.strip().lower() in ("true", "false"):
            return note(v.strip().lower() == "true")
        return _MISSING
    if want == "array":
        if isinstance(v, list):
            return v
        if isinstance(v, str):
            parsed = _loads(v)
            if isinstance(parsed, list):
                return note(parsed)
        item = (schema.get("items") or {}).get("type")
        scalar_ok = {"string": str, "integer": int, "number": (int, float), "object": dict}.get(item)
        if scalar_ok and isinstance(v, scalar_ok) and not isinstance(v, bool):
            return note([v])
        return _MISSING
    if want == "object":
        if isinstance(v, dict):
            return v
        parsed = _loads(v) if isinstance(v, str) else None
        return note(parsed) if isinstance(parsed, dict) else _MISSING
    return v
