"""Model client. The runtime only needs `await model.chat(messages, tools) -> ModelReply`."""

from __future__ import annotations

import ast
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .resilience import TransientError


@dataclass
class RawCall:
    """A tool call as the model wrote it; the arguments are still text."""

    id: str
    name: str
    arguments: str


@dataclass
class ModelReply:
    content: str
    tool_calls: list[RawCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class ChatModel(Protocol):
    name: str

    async def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply: ...


class OpenAICompatModel:
    """Any OpenAI-compatible chat-completions endpoint (vLLM, Ollama, DeepSeek, DashScope, OpenAI)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        *,
        timeout_s: float = 120,
        max_tokens: int = 512,
        client: httpx.AsyncClient | None = None,
    ):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.name, self.api_key, self.max_tokens = model, api_key, max_tokens
        self.client = client or httpx.AsyncClient(timeout=timeout_s, trust_env=False)

    async def chat(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        body: dict[str, Any] = {
            "model": self.name,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.perf_counter()
        try:
            r = await self.client.post(self.url, json=body, headers=headers)
        except httpx.TransportError as e:
            raise TransientError(f"{type(e).__name__}: {e}") from e
        if r.status_code in (408, 409, 429) or r.status_code >= 500:
            after = r.headers.get("retry-after", "")
            raise TransientError(
                f"model endpoint returned {r.status_code}",
                float(after) if after.replace(".", "", 1).isdigit() else None,
            )
        if r.status_code >= 400:
            raise RuntimeError(f"model endpoint returned {r.status_code}: {r.text[:300]}")
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = [
            RawCall(c.get("id") or f"call_{i}", c["function"]["name"], c["function"].get("arguments") or "{}")
            for i, c in enumerate(msg.get("tool_calls") or [])
        ]
        usage = data.get("usage") or {}
        return ModelReply(
            msg.get("content") or "",
            calls,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            time.perf_counter() - t0,
        )

    async def aclose(self) -> None:
        await self.client.aclose()


# ---- tolerant parsing ------------------------------------------------------------------------

_TEXT_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|$)", re.S)


def recover_text_calls(content: str) -> tuple[str, list[RawCall]]:
    """Tool calls the serving layer could not parse and therefore left in the text."""
    calls = []
    for i, m in enumerate(_TEXT_CALL.finditer(content)):
        body = m.group(1).strip()
        obj, _ = parse_arguments(body)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters", {}))
            calls.append(
                RawCall(f"text_{i}", obj["name"], args if isinstance(args, str) else json.dumps(args))
            )
        elif body:
            name = re.search(r'"name"\s*:\s*"([^"]+)"', body)
            calls.append(RawCall(f"text_{i}", name.group(1) if name else "?", body))
    return (_TEXT_CALL.sub("", content).strip(), calls) if calls else (content, [])


def parse_arguments(text: str) -> tuple[Any, str | None]:
    """Parse the arguments of a call. Returns (value, repair) where repair says what had to be fixed;
    (None, None) if the text cannot be read as JSON."""
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    candidates = [
        ("code fence removed", s),
        ("trailing comma removed", re.sub(r",\s*([}\]])", r"\1", s)),
        ("missing closing brackets added", _close(re.sub(r",\s*$", "", s))),
        ("surplus closing bracket removed", s[:-1] if s[-1:] in "}]" else s),
    ]
    for what, c in candidates:
        try:
            return json.loads(c), what
        except json.JSONDecodeError:
            continue
    try:
        value = ast.literal_eval(s)  # {'a': True}: Python literals instead of JSON
        if isinstance(value, (dict, list)):
            return value, "Python literal -> JSON"
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    return None, None


def _close(s: str) -> str:
    stack, in_str, esc = [], False, False
    for ch in s:
        if esc:
            esc = False
        elif in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return s if in_str else s + "".join(reversed(stack))
