#!/usr/bin/env python3
"""Opt-in and wire-replay API conformance harness for ferrisLM (L14.24 & L146.D.1).

Validates ferrisLM server compliance against:
- The real `ollama` CLI (`ollama list`, `ollama show`) when installed
- The real `openai` Python SDK (models, completions, chat completions, streaming)
  when installed, or verified wire requests when in baseline mode
- Upstream `llama-server` wire replay checks (`/health`, `/props`, `/tokenize`,
  `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/slots`,
  `/v1/rerank`, `/v1/messages`, `/v1/responses`)
- Upstream `ollama` wire replay checks (`/api/version`, `/api/tags`, `/api/show`,
  `/api/ps`, `/api/generate`, `/api/chat`, `/api/embed`)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        parsed = json.loads(raw) if raw.strip() else None
        return resp.status, parsed


def check_ollama_cli(port: int, model: str) -> bool:
    """Run ollama CLI commands against the ferrisLM server."""
    ollama_path = shutil.which("ollama")
    if not ollama_path:
        print("[ollama-cli] SKIP: 'ollama' binary not found on PATH")
        return True

    env = dict(os.environ)
    env["OLLAMA_HOST"] = f"127.0.0.1:{port}"

    print(f"[ollama-cli] Running 'ollama list' against 127.0.0.1:{port}...")
    proc = subprocess.run(
        [ollama_path, "list"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"[ollama-cli] FAIL: 'ollama list' exited with {proc.returncode}")
        print(f"[ollama-cli] stderr: {proc.stderr}")
        return False

    if model not in proc.stdout:
        print(f"[ollama-cli] FAIL: '{model}' not in 'ollama list' output:\n{proc.stdout}")
        return False
    print("[ollama-cli] 'ollama list': PASS")

    print(f"[ollama-cli] Running 'ollama show {model}' against 127.0.0.1:{port}...")
    proc_show = subprocess.run(
        [ollama_path, "show", model],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_show.returncode != 0:
        print(f"[ollama-cli] FAIL: 'ollama show' exited with {proc_show.returncode}")
        print(f"[ollama-cli] stderr: {proc_show.stderr}")
        return False

    print("[ollama-cli] 'ollama show': PASS")
    return True


def check_openai_sdk(port: int, opt_in: bool, model: str) -> bool:
    """Run OpenAI Python SDK checks against the ferrisLM server."""
    try:
        import openai  # type: ignore[import-not-found]
    except ImportError:
        if opt_in:
            print(
                "[openai-sdk] FAIL: FLM_CONFORMANCE_OPT_IN is set but 'openai' package is not installed"
            )
            return False
        print(
            "[openai-sdk] SKIP: 'openai' Python package not installed (run `pip install openai` to opt in)"
        )
        return check_openai_wire_fallback(port, model)

    print(f"[openai-sdk] Initializing OpenAI client for http://127.0.0.1:{port}/v1...")
    client = openai.OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="mock-api-key",
    )

    try:
        models = client.models.list()
        model_ids = [m.id for m in models.data]
        if model not in model_ids:
            print(f"[openai-sdk] FAIL: '{model}' not found in models: {model_ids}")
            return False
        print("[openai-sdk] models.list(): PASS")
    except Exception as exc:
        print(f"[openai-sdk] FAIL models.list(): {exc}")
        return False

    try:
        chat_resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Hello from Python OpenAI SDK"}],
            stream=False,
        )
        if not chat_resp.choices or not chat_resp.choices[0].message.content:
            print(f"[openai-sdk] FAIL: chat.completions returned empty choices: {chat_resp}")
            return False
        print(
            f"[openai-sdk] chat.completions (non-stream): PASS (got: '{chat_resp.choices[0].message.content[:20]}...')"
        )
    except Exception as exc:
        print(f"[openai-sdk] FAIL chat.completions non-stream: {exc}")
        return False

    try:
        stream_resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Stream tokens please"}],
            stream=True,
        )
        chunks = list(stream_resp)
        if not chunks:
            print("[openai-sdk] FAIL: chat.completions streaming returned 0 chunks")
            return False
        print(
            f"[openai-sdk] chat.completions (stream): PASS (received {len(chunks)} chunks)"
        )
    except Exception as exc:
        print(f"[openai-sdk] FAIL chat.completions stream: {exc}")
        return False

    try:
        comp_resp = client.completions.create(
            model=model,
            prompt="Hello raw completion",
            max_tokens=16,
        )
        if not comp_resp.choices:
            print("[openai-sdk] FAIL: completions returned empty choices")
            return False
        print("[openai-sdk] completions.create(): PASS")
    except Exception as exc:
        print(f"[openai-sdk] FAIL completions: {exc}")
        return False

    return True


def check_openai_wire_fallback(port: int, model: str) -> bool:
    """Fallback wire checks when python openai SDK is not installed."""
    base_url = f"http://127.0.0.1:{port}"

    try:
        status, data = _http_json(base_url, "GET", "/v1/models")
        if status != 200 or data.get("object") != "list":
            print(f"[wire-fallback] FAIL: GET /v1/models status={status} data={data}")
            return False

        status, data = _http_json(
            base_url,
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Hello wire"}],
                "stream": False,
            },
        )
        if status != 200 or data.get("object") != "chat.completion":
            print(
                f"[wire-fallback] FAIL: POST /v1/chat/completions status={status} data={data}"
            )
            return False
    except urllib.error.URLError as exc:
        print(f"[wire-fallback] FAIL: Could not connect to {base_url}: {exc}")
        return False

    print("[wire-fallback] SDK wire equivalent requests: PASS")
    return True


def check_llama_server_conformance_wire(port: int, model: str) -> bool:
    """Replay core llama-server wire contracts against a live ferrisLM server."""
    base_url = f"http://127.0.0.1:{port}"
    try:
        status, health = _http_json(base_url, "GET", "/health")
        if status != 200 or health.get("status") != "ok":
            print(f"[llama-server-wire] FAIL /health: {status} {health}")
            return False

        status, props = _http_json(base_url, "GET", "/props")
        if status != 200 or props.get("total_slots", 0) < 1:
            print(f"[llama-server-wire] FAIL /props: {status} {props}")
            return False

        status, tok = _http_json(
            base_url,
            "POST",
            "/tokenize",
            {"content": "hello world", "add_special": False, "with_pieces": True},
        )
        if status != 200 or not tok.get("tokens"):
            print(f"[llama-server-wire] FAIL /tokenize: {status} {tok}")
            return False
        token_ids = [
            item["id"] if isinstance(item, dict) else int(item)
            for item in tok["tokens"]
        ]
        status, detok = _http_json(
            base_url, "POST", "/detokenize", {"tokens": token_ids}
        )
        if status != 200 or "hello" not in detok.get("content", "").lower():
            print(f"[llama-server-wire] FAIL /detokenize: {status} {detok}")
            return False

        status, tmpl = _http_json(
            base_url,
            "POST",
            "/apply-template",
            {"messages": [{"role": "user", "content": "TemplateCheck"}]},
        )
        if status != 200 or "TemplateCheck" not in tmpl.get("prompt", ""):
            print(f"[llama-server-wire] FAIL /apply-template: {status} {tmpl}")
            return False

        status, comp = _http_json(
            base_url,
            "POST",
            "/completion",
            {"prompt": "Hello llama-server", "n_predict": 4, "stream": False},
        )
        if (
            status != 200
            or comp.get("stop") is not True
            or comp.get("tokens_predicted", 0) < 1
            or "timings" not in comp
        ):
            print(f"[llama-server-wire] FAIL /completion: {status} {comp}")
            return False

        status, infill = _http_json(
            base_url,
            "POST",
            "/infill",
            {
                "input_prefix": "fn add(a: i32, b: i32) -> i32 {\n    ",
                "input_suffix": "\n}",
                "input_extra": [
                    {"filename": "math.rs", "text": "// extra context\n"}
                ],
                "prompt": "a + ",
                "n_predict": 4,
                "stream": False,
            },
        )
        if status != 200:
            print(f"[llama-server-wire] FAIL /infill status={status}: {infill}")
            return False
        rendered_prompt = infill.get("prompt", "")
        pos_extra = rendered_prompt.find("<|file_sep|>math.rs")
        pos_pre = rendered_prompt.find("<|fim_prefix|>")
        pos_suf = rendered_prompt.find("<|fim_suffix|>")
        pos_mid = rendered_prompt.find("<|fim_middle|>")
        if not (0 <= pos_extra < pos_pre < pos_suf < pos_mid):
            print(
                f"[llama-server-wire] FAIL /infill prompt ordering: {rendered_prompt!r}"
            )
            return False

        status, slots = _http_json(base_url, "GET", "/slots")
        if status != 200 or not isinstance(slots, list) or not slots:
            print(f"[llama-server-wire] FAIL /slots: {status} {slots}")
            return False

        status, rerank = _http_json(
            base_url,
            "POST",
            "/v1/rerank",
            {
                "model": model,
                "query": "rust borrow checker",
                "documents": [
                    "rust borrow checker ownership",
                    "chocolate cake baking",
                ],
                "top_n": 2,
            },
        )
        if status != 200 or len(rerank.get("results", [])) != 2:
            print(f"[llama-server-wire] FAIL /v1/rerank: {status} {rerank}")
            return False

        status, msg = _http_json(
            base_url,
            "POST",
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Hello anthropic"}],
            },
        )
        if status != 200 or msg.get("type") != "message":
            print(f"[llama-server-wire] FAIL /v1/messages: {status} {msg}")
            return False

        status, resp_obj = _http_json(
            base_url,
            "POST",
            "/v1/responses",
            {"model": model, "input": "Hello responses", "max_output_tokens": 8},
        )
        if status != 200 or resp_obj.get("object") != "response":
            print(f"[llama-server-wire] FAIL /v1/responses: {status} {resp_obj}")
            return False
    except urllib.error.URLError as exc:
        print(f"[llama-server-wire] FAIL connection error: {exc}")
        return False

    print("[llama-server-wire] All llama-server wire replay checks: PASS")
    return True


def check_ollama_conformance_wire(port: int, model: str) -> bool:
    """Replay core Ollama wire contracts against a live ferrisLM server."""
    base_url = f"http://127.0.0.1:{port}"
    try:
        status, ver = _http_json(base_url, "GET", "/api/version")
        if status != 200 or not ver.get("version"):
            print(f"[ollama-wire] FAIL /api/version: {status} {ver}")
            return False

        status, tags = _http_json(base_url, "GET", "/api/tags")
        if status != 200 or not isinstance(tags.get("models"), list):
            print(f"[ollama-wire] FAIL /api/tags: {status} {tags}")
            return False

        status, show = _http_json(
            base_url, "POST", "/api/show", {"model": model}
        )
        if (
            status != 200
            or "modelfile" not in show
            or not isinstance(show.get("capabilities"), list)
        ):
            print(f"[ollama-wire] FAIL /api/show: {status} {show}")
            return False

        status, ps_data = _http_json(base_url, "GET", "/api/ps")
        if status != 200 or not isinstance(ps_data.get("models"), list):
            print(f"[ollama-wire] FAIL /api/ps: {status} {ps_data}")
            return False

        status, gen = _http_json(
            base_url,
            "POST",
            "/api/generate",
            {"model": model, "prompt": "Hello ollama generate", "stream": False},
        )
        if (
            status != 200
            or gen.get("done") is not True
            or gen.get("done_reason") != "stop"
        ):
            print(f"[ollama-wire] FAIL /api/generate: {status} {gen}")
            return False

        status, chat = _http_json(
            base_url,
            "POST",
            "/api/chat",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Hello ollama chat"}],
                "stream": False,
            },
        )
        if (
            status != 200
            or chat.get("done") is not True
            or chat.get("message", {}).get("role") != "assistant"
        ):
            print(f"[ollama-wire] FAIL /api/chat: {status} {chat}")
            return False

        status, emb = _http_json(
            base_url,
            "POST",
            "/api/embed",
            {"model": model, "input": ["alpha", "beta"]},
        )
        if status != 200 or len(emb.get("embeddings", [])) != 2:
            print(f"[ollama-wire] FAIL /api/embed: {status} {emb}")
            return False
    except urllib.error.URLError as exc:
        print(f"[ollama-wire] FAIL connection error: {exc}")
        return False

    print("[ollama-wire] All Ollama wire replay checks: PASS")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="ferrisLM API Conformance Runner")
    parser.add_argument("--port", type=int, default=8080, help="Server port to test")
    parser.add_argument(
        "--model",
        type=str,
        default="mock-model",
        help="Model identifier registered on the server",
    )
    parser.add_argument(
        "--suite",
        type=str,
        choices=("all", "llama-server", "ollama"),
        default="all",
        help="Subset of conformance checks to run",
    )
    args = parser.parse_args()

    opt_in = os.environ.get("FLM_CONFORMANCE_OPT_IN", "0") in ("1", "true", "yes")

    print(
        f"=== Running ferrisLM API Conformance Harness against 127.0.0.1:{args.port} "
        f"(suite={args.suite}, model={args.model}, opt_in={opt_in}) ==="
    )

    ok = True
    if args.suite in ("all", "ollama"):
        ok = check_ollama_cli(args.port, args.model) and ok
        ok = check_ollama_conformance_wire(args.port, args.model) and ok
    if args.suite in ("all", "llama-server"):
        ok = check_openai_sdk(args.port, opt_in, args.model) and ok
        ok = check_llama_server_conformance_wire(args.port, args.model) and ok

    if not ok:
        print("=== API Conformance: FAILED ===")
        return 1

    print("=== API Conformance: ALL PASS ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
