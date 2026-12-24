"""Argument completeness review: optional arguments the user specified but the model left out.

Schema validation cannot see this mistake, because a call without an optional argument is valid. The
check is a cheap text heuristic that only decides whether to ask the model once more, with the suspicious
arguments marked as required. The second answer can add those arguments and nothing else, and only with
values that the request contains.
"""

from __future__ import annotations

import re

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_FILLER = {"the", "and", "for", "with", "from", "type", "name", "value", "number", "list", "flag", "include"}


def _numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _NUMBER.findall(text)]


def _words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        out |= {w, w.rstrip("s"), w.removesuffix("ing"), w.removesuffix("ed")}
    return out


def _name_words(name: str) -> list[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ").lower()
    return [w for w in spaced.split() if len(w) > 2 and w not in _FILLER]


def omitted_arguments(request: str, calls: list[tuple[dict, dict]]) -> list[dict[str, str]]:
    """For each (schema, args): optional arguments left out for which the request has evidence,
    as {argument: evidence}."""
    words, text = _words(request), " " + re.sub(r"[^a-z0-9]+", " ", request.lower()) + " "
    used = [n for _, args in calls for n in _numbers(str(args))]
    free = [
        n for n in _numbers(request) if not any(abs(n - u) < 1e-9 or abs(n / 100 - u) < 1e-9 for u in used)
    ]
    out = []
    for schema, args in calls:
        required, found = schema.get("required", []), {}
        for name, p in schema.get("properties", {}).items():
            if name in args or name in required or p.get("type") == "boolean":  # a flag cannot be grounded
                continue
            tokens = _name_words(name)
            named = bool(tokens) and all(t in words or t.rstrip("s") in words for t in tokens)
            choices = [
                e for e in p.get("enum") or (p.get("items") or {}).get("enum") or [] if isinstance(e, str)
            ]
            hit = next(
                (
                    e
                    for e in choices
                    if len(e) > 2 and f" {re.sub(r'[^a-z0-9]+', ' ', e.lower()).strip()} " in text
                ),
                None,
            )
            if hit and hit != p.get("default"):
                found[name] = f"'{hit}'"
            elif p.get("type") in ("integer", "number") and free and (named or len(free) == 1):
                found[name] = f"{free[0]:g}"
            elif named and not choices and p.get("type") not in ("integer", "number"):
                found[name] = f"'{' '.join(tokens)}'"
        out.append(found)
    return out


def tightened(specs: list[dict], omitted: dict[str, set[str]]) -> list[dict]:
    """The tool definitions with the omitted arguments (tool name -> arguments) marked as required."""
    out = []
    for s in specs:
        f = s["function"]
        if names := omitted.get(f["name"]):
            required = [*f["parameters"].get("required", []), *sorted(names)]
            s = {**s, "function": {**f, "parameters": {**f["parameters"], "required": required}}}
        out.append(s)
    return out


def _grounded(value: object, request: str, numbers: list[float]) -> bool:
    """The value can be found in the request."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return any(abs(value - n) < 1e-9 or abs(value - n / 100) < 1e-9 for n in numbers)
    if isinstance(value, str):
        words = re.findall(r"[a-z0-9]+", value.lower())
        return bool(words) and all(w in request for w in words)
    if isinstance(value, list):
        return bool(value) and all(_grounded(v, request, numbers) for v in value)
    return False


def merge(request: str, before: dict, answers: list[dict], omitted: dict[str, str], only_call: bool) -> dict:
    """`before` plus the asked-about arguments that a second answer supplies and the request supports.

    Existing arguments never change. With several calls to the same tool, an answer counts only for the
    call whose existing arguments it repeats; otherwise it is unclear which call it completes."""
    low, numbers = request.lower(), _numbers(request)
    for after in answers:
        if not only_call and any(k not in after or after[k] != v for k, v in before.items()):
            continue
        return before | {k: after[k] for k in omitted if k in after and _grounded(after[k], low, numbers)}
    return before
