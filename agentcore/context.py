"""Context-window management.

Compaction is a view: the full history stays in the checkpoint and only the copy sent to the model
is shortened. A run can therefore be audited, resumed or replayed without having lost anything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass
class Compaction:
    messages: list[dict]
    before_tokens: int
    after_tokens: int
    digested: int = 0  # tool results shortened
    dropped_turns: int = 0  # old turns folded into the summary line

    @property
    def changed(self) -> bool:
        return bool(self.digested or self.dropped_turns)


class ContextManager:
    def __init__(
        self,
        window_tokens: int = 16000,
        threshold: float = 0.75,
        keep_turns: int = 2,
        digest_chars: int = 160,
    ):
        self.budget = int(window_tokens * threshold)
        self.keep_turns, self.digest_chars = keep_turns, digest_chars

    @staticmethod
    def estimate(obj: object, chars_per_token: float = 3.6) -> int:
        return int(len(json.dumps(obj, ensure_ascii=False)) / chars_per_token) + 1

    def fit(self, messages: list[dict], tools: list[dict]) -> Compaction:
        fixed = self.estimate(tools)
        before = fixed + self.estimate(messages)
        if before <= self.budget:
            return Compaction(messages, before, before)

        head, turns = _split(messages)
        old = turns[: -self.keep_turns] if self.keep_turns else turns
        recent = turns[len(old) :]
        # Stage 1: shorten tool results of old turns; the calls themselves stay readable.
        digested = 0
        short: list[list[dict]] = []
        for turn in old:
            new = []
            for m in turn:
                if m["role"] == "tool" and len(m["content"]) > self.digest_chars * 1.5:
                    m = {
                        **m,
                        "content": f"{m['content'][: self.digest_chars]}"
                        f" ...[compacted, {len(m['content'])} chars]",
                    }
                    digested += 1
                new.append(m)
            short.append(new)

        def size(ts: list[list[dict]], extra: list[dict]) -> int:
            return fixed + self.estimate(head + extra + [m for t in ts for m in t])

        # Stage 2: fold the oldest turns into one line each until the rest fits. Whole turns only,
        # so no tool result is ever left without the call it answers.
        folded: list[str] = []
        note: list[dict] = []
        while short and size(short + recent, note) > self.budget:
            folded.append(_one_line(short.pop(0)))
            note = [{"role": "user", "content": "[runtime] Earlier steps, compacted:\n" + "\n".join(folded)}]
        out = head + note + [m for t in short + recent for m in t]
        return Compaction(out, before, fixed + self.estimate(out), digested, len(folded))


def _split(messages: list[dict]) -> tuple[list[dict], list[list[dict]]]:
    """(system + first user message, turns). A turn starts at an assistant message."""
    first = next((i for i, m in enumerate(messages) if m["role"] == "assistant"), len(messages))
    head, turns = messages[:first], []
    for m in messages[first:]:
        if m["role"] == "assistant" or not turns:
            turns.append([])
        turns[-1].append(m)
    return head, turns


def _one_line(turn: list[dict]) -> str:
    results = {m.get("tool_call_id"): m["content"] for m in turn if m["role"] == "tool"}
    calls = turn[0].get("tool_calls") or []
    if not calls:
        return "- " + (turn[0].get("content") or "")[:120].replace("\n", " ")
    parts = []
    for c in calls:
        out = results.get(c["id"], "").replace("<data>", "").replace("</data>", "").strip()
        parts.append(
            f"- {c['function']['name']}({c['function']['arguments'][:120]}) -> " + out[:80].replace("\n", " ")
        )
    return "\n".join(parts)
