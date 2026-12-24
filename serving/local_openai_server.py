"""OpenAI-compatible chat-completions endpoint for a local Hugging Face model (one GPU, one request at
a time). Tool calls are parsed strictly, like vLLM's hermes parser: if a <tool_call> block is not valid
JSON, the text is returned as content and the client sees no tool call.

    python serving/local_openai_server.py --model Qwen/Qwen2.5-1.5B-Instruct --port 8001
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse(text: str) -> tuple[str, list[dict]]:
    calls = []
    try:
        for body in _CALL.findall(text):
            obj = json.loads(body)
            args = obj["arguments"]
            calls.append(
                (obj["name"], args if isinstance(args, str) else json.dumps(args, ensure_ascii=False))
            )
    except (json.JSONDecodeError, KeyError, TypeError):
        return text, []
    if not calls:
        return text, []
    return _CALL.sub("", text).strip(), [
        {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": {"name": n, "arguments": a}}
        for n, a in calls
    ]


def template_messages(messages: list[dict]) -> list[dict]:
    """Qwen's template wants tool-call arguments as objects; unparseable ones stay a string."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c["function"])
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except (json.JSONDecodeError, TypeError):
                    pass
                calls.append({**c, "function": f})
            m["tool_calls"] = calls
        out.append(m)
    return out


_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def load_model(folder: Path, device: str, dtype: torch.dtype) -> torch.nn.Module:
    """Read the weights tensor by tensor straight to the device. from_pretrained maps the file and builds
    the model in RAM first, which needs several GB that a busy desktop may not have."""
    config = AutoConfig.from_pretrained(folder)
    with torch.device(device):
        model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
    # Rotary frequencies are computed, not stored. from_pretrained computes them on the CPU; on the GPU they
    # differ in the last bit, which is enough to change a greedy decoding now and then.
    model.model.rotary_emb = type(model.model.rotary_emb)(config).to(device)
    params, seen = dict(model.named_parameters()), set()
    for file in sorted(folder.glob("*.safetensors")):
        with file.open("rb") as f, torch.no_grad():
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            base = f.tell()
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                start, end = info["data_offsets"]
                f.seek(base + start)
                raw = torch.frombuffer(bytearray(f.read(end - start)), dtype=_DTYPES[info["dtype"]])
                params[name].copy_(raw.reshape(info["shape"]))
                seen.add(name)
    if missing := set(params) - seen:
        raise RuntimeError(f"weights missing in {folder}: {sorted(missing)[:5]}")
    model.generation_config = GenerationConfig.from_pretrained(folder)
    return model.eval()


def create_app(path: str, device: str, gpu_gb: float) -> FastAPI:
    tok = AutoTokenizer.from_pretrained(path)
    if device.startswith("cuda"):  # fail instead of spilling into shared memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb * 2**30 / torch.cuda.mem_get_info()[1]))
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    folder = Path(path) if Path(path).is_dir() else Path(snapshot_download(path))
    model = load_model(folder, device, dtype)
    lock = threading.Lock()
    app = FastAPI()

    @app.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": path, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict) -> dict:
        prompt = tok.apply_chat_template(
            template_messages(body["messages"]),
            tools=body.get("tools") or None,
            add_generation_prompt=True,
            tokenize=False,
        )
        with lock, torch.inference_mode():
            t0 = time.perf_counter()
            ids = tok(prompt, return_tensors="pt").to(device)
            n = ids["input_ids"].shape[1]
            out = model.generate(
                **ids,
                max_new_tokens=int(body.get("max_tokens") or 512),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.eos_token_id,
            )[0, n:]
            seconds = time.perf_counter() - t0
            if device.startswith("cuda") and torch.cuda.memory_reserved() > 3.6 * 2**30:
                torch.cuda.empty_cache()  # prompts of very different lengths fragment the cache
        content, calls = parse(tok.decode(out, skip_special_tokens=True))
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": path,
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": n, "completion_tokens": len(out), "total_tokens": n + len(out)},
            "generation_seconds": round(seconds, 4),
        }

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gpu-gb", type=float, default=5.0, help="hard limit on GPU memory")
    a = ap.parse_args()
    uvicorn.run(create_app(a.model, a.device, a.gpu_gb), host="127.0.0.1", port=a.port, log_level="warning")
