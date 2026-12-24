"""Settings from environment variables (prefix AGENTCORE_)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields


@dataclass
class Settings:
    llm_base_url: str = "http://127.0.0.1:8001/v1"
    llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    llm_api_key: str = ""
    llm_max_tokens: int = 512
    data_dir: str = "data"
    redis_url: str = ""  # empty: SQLite under data_dir
    workspace: str = "workspace"
    roles_file: str = ""  # empty: the built-in viewer / operator / admin roles
    api_keys: dict[str, str] = field(default_factory=dict)  # key -> role; empty: no authentication
    default_role: str = "operator"
    mcp_servers: dict[str, dict] = field(default_factory=dict)  # name -> {"command": [...]} | {"url": ...}
    max_concurrent_runs: int = 16
    max_queued_runs: int = 256
    max_steps: int = 10
    review_arguments: bool = True  # ask once more when the user specified an argument the model left out
    step_timeout_s: float = 60.0
    retry_attempts: int = 3
    retry_base_delay_s: float = 0.2
    breaker_threshold: int = 5
    breaker_cooldown_s: float = 15.0
    context_window_tokens: int = 16000
    lease_ttl_s: float = 30.0

    @classmethod
    def from_env(cls) -> Settings:
        values = {}
        for f in fields(cls):
            raw = os.environ.get(f"AGENTCORE_{f.name.upper()}")
            if raw is None or raw == "":
                continue
            kind = str(f.type)
            if kind.startswith("dict"):
                values[f.name] = json.loads(raw)
            elif kind == "bool":
                values[f.name] = raw.strip().lower() in ("1", "true", "yes", "on")
            elif kind in ("int", "float"):
                values[f.name] = (int if kind == "int" else float)(raw)
            else:
                values[f.name] = raw
        return cls(**values)
