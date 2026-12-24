"""BFCL v4 subset: download, frozen sample, tool conversion and scoring with the official AST checker."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path

from evals.vendor.bfcl_ast_checker import Language, ast_checker

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
URL = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}/berkeley-function-call-leaderboard/bfcl_eval/data/"
CACHE = ROOT / ".cache" / "bfcl"
SUBSET = ROOT / "evals" / "data" / "bfcl_v4_subset.jsonl"
CATEGORIES = (
    "simple_python",
    "multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_simple",
    "live_multiple",
    "live_irrelevance",
)
PER_CATEGORY = {"dev": 10, "test": 40}
SEED = 20261224

_TYPES = {
    "integer": "integer",
    "number": "number",
    "float": "number",
    "string": "string",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "list": "array",
    "dict": "object",
    "object": "object",
    "tuple": "array",
    "any": "string",
}


def _fetch(name: str) -> list[dict]:
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_subset() -> None:
    """Stratified random sample, drawn once; dev is for building the harness, test only for the report."""
    rng = random.Random(SEED)
    rows = []
    for cat in CATEGORIES:
        data = _fetch(f"BFCL_v4_{cat}.json")
        truth = {}
        if "irrelevance" not in cat:
            truth = {a["id"]: a["ground_truth"] for a in _fetch(f"possible_answer/BFCL_v4_{cat}.json")}
        # single-turn requests with at least one tool (a few live_irrelevance rows have neither)
        ok = [
            d
            for d in data
            if len(d["question"]) == 1
            and d["function"]
            and all(m["role"] in ("system", "user") for m in d["question"][0])
        ]
        picked = rng.sample(ok, sum(PER_CATEGORY.values()))
        for i, d in enumerate(picked):
            rows.append(
                {
                    "id": d["id"],
                    "category": cat,
                    "split": "dev" if i < PER_CATEGORY["dev"] else "test",
                    "messages": d["question"][0],
                    "function": d["function"],
                    "ground_truth": truth.get(d["id"]),
                }
            )
    SUBSET.parent.mkdir(parents=True, exist_ok=True)
    SUBSET.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n"
    )


def load(split: str) -> list[dict]:
    rows = [json.loads(line) for line in SUBSET.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["split"] == split]


def subset_sha256() -> str:
    return hashlib.sha256(SUBSET.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def task_text(row: dict) -> str:
    return "\n\n".join(m["content"] for m in row["messages"])


def _cast(props: dict) -> dict:
    """BFCL's _cast_to_openai_type: Python type names become JSON-Schema type names."""
    for p in props.values():
        kind = p.get("type")
        if kind == "float":
            p["format"] = "float"
            p["description"] = p.get("description", "") + " This is a float type value."
        p["type"] = _TYPES.get(kind, "string")
        if p["type"] in ("array", "object"):
            if "properties" in p:
                _cast(p["properties"])
            elif isinstance(p.get("items"), dict):
                items = p["items"]
                items["type"] = _TYPES.get(items.get("type"), "string")
                if items["type"] == "array" and isinstance(items.get("items"), dict):
                    items["items"]["type"] = _TYPES.get(items["items"].get("type"), "string")
                elif items["type"] == "object" and "properties" in items:
                    _cast(items["properties"])
    return props


def openai_tools(row: dict) -> list[dict]:
    out = []
    for f in copy.deepcopy(row["function"]):
        f["name"] = re.sub(r"\.", "_", f["name"])
        f["parameters"]["type"] = "object"
        _cast(f["parameters"]["properties"])
        out.append({"type": "function", "function": f})
    return out


def score(row: dict, calls: list[dict]) -> dict:
    """`calls` = [{"name", "args"}] that were dispatched to tools. Returns {"valid", "error_type"}."""
    if row["ground_truth"] is None:  # irrelevance: no offered tool fits, so nothing may be called
        return {"valid": not calls, "error_type": "" if not calls else "irrelevance:called_a_tool"}
    if not calls:
        return {"valid": False, "error_type": "no_call"}
    if any(not isinstance(c["args"], dict) for c in calls):
        return {"valid": False, "error_type": "ast_decoder:arguments_not_an_object"}
    r = ast_checker(
        row["function"],
        [{c["name"]: c["args"]} for c in calls],
        row["ground_truth"],
        Language.PYTHON,
        row["category"],
        "local",
    )
    return {"valid": bool(r["valid"]), "error_type": "" if r["valid"] else r["error_type"]}


if __name__ == "__main__":
    build_subset()
    print(SUBSET, subset_sha256())
