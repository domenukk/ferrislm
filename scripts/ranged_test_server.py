#!/usr/bin/env python3
"""HTTP Range & HuggingFace Hub Test Server for in-browser OPFS & WebGPU validation (L21.31, L66.7, L67.7.3).

Provides:
- HuggingFace Hub Tree API (`GET /api/models/{org}/{repo}/tree/{rev}?recursive=true`)
- HuggingFace Hub Revision API (`GET /api/models/{org}/{repo}/revision/{rev}?blobs=true`)
- HuggingFace Resolve / CDN endpoint (`GET /{org}/{repo}/resolve/{rev}/{filename}`) with HTTP Range 206,
  `Accept-Ranges: bytes`, `ETag`, `X-Linked-ETag`, `X-Linked-Size`, and `If-Range` support
- Synthetic 2MB, throttled 512KB, non-ranged 1MB, and corruption-injection endpoints
- Static file serving for `app/build/web` and `app/web` (for `just serve-web` and Playwright E2E)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gen_tiny_hf_fixture import COMMIT_SHA, build_tiny_hf_fixture  # noqa: E402

SYNTHETIC_2MB_SIZE = 2 * 1024 * 1024  # 2097152 bytes
THROTTLED_512KB_SIZE = 512 * 1024  # 524288 bytes
NO_RANGES_1MB_SIZE = 1 * 1024 * 1024  # 1048576 bytes


def make_safetensors(
    metadata: dict[str, str],
    tensors: dict[str, tuple[str, list[int], bytes]],
) -> bytes:
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    data_parts: list[bytes] = []
    for name, (dtype, shape, raw_bytes) in tensors.items():
        data_len = len(raw_bytes)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + data_len],
        }
        offset += data_len
        data_parts.append(raw_bytes)
    header_json = json.dumps(header).encode("utf-8")
    header_len = len(header_json)
    header_len_bytes = header_len.to_bytes(8, byteorder="little")
    return header_len_bytes + header_json + b"".join(data_parts)


SYNTHETIC_2MB_DATA = bytes(((i * 31 + 17) & 0xFF) for i in range(SYNTHETIC_2MB_SIZE))
SYNTHETIC_2MB_SHA256 = hashlib.sha256(SYNTHETIC_2MB_DATA).hexdigest()

THROTTLED_512KB_DATA = bytes(
    ((i * 31 + 17) & 0xFF) for i in range(THROTTLED_512KB_SIZE)
)
THROTTLED_512KB_SHA256 = hashlib.sha256(THROTTLED_512KB_DATA).hexdigest()

NO_RANGES_1MB_DATA = bytes(((i * 13 + 7) & 0xFF) for i in range(NO_RANGES_1MB_SIZE))
NO_RANGES_1MB_SHA256 = hashlib.sha256(NO_RANGES_1MB_DATA).hexdigest()

CORRUPT_ALWAYS_DATA = b"\xFF" * SYNTHETIC_2MB_SIZE

TINY_PART1_DATA = make_safetensors(
    {"model": "flm-tiny-model", "part": "1"},
    {
        "token_embd.weight": ("U8", [2, 4], bytes([1, 2, 3, 4, 5, 6, 7, 8])),
    },
)
TINY_PART1_SIZE = len(TINY_PART1_DATA)
TINY_PART1_SHA256 = hashlib.sha256(TINY_PART1_DATA).hexdigest()

TINY_PART2_DATA = make_safetensors(
    {"model": "flm-tiny-model", "part": "2"},
    {
        "output.weight": ("U8", [4, 2], bytes([9, 10, 11, 12, 13, 14, 15, 16])),
        "norm.weight": ("U8", [4], bytes([1, 1, 1, 1])),
    },
)
TINY_PART2_SIZE = len(TINY_PART2_DATA)
TINY_PART2_SHA256 = hashlib.sha256(TINY_PART2_DATA).hexdigest()

TINY_HF_FIXTURE = build_tiny_hf_fixture()


_DISK_MODEL_CACHE: dict[str, dict[str, dict[str, object]]] = {}
_DISK_MODEL_LOCK = threading.Lock()


def _index_disk_model_dir(model_dir: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    if not model_dir.is_dir():
        return out
    verified_files: dict[str, dict[str, object]] = {}
    verified_path = model_dir / ".flm_verified.json"
    if verified_path.is_file():
        try:
            parsed = json.loads(verified_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("files"), dict):
                verified_files = parsed["files"]
        except (OSError, ValueError):
            verified_files = {}
    for fp in sorted(model_dir.iterdir()):
        if not fp.is_file():
            continue
        if fp.name == "fixture_manifest.json" or fp.name.startswith("."):
            continue
        if fp.suffix not in (".json", ".jinja", ".safetensors", ".txt"):
            continue
        size = fp.stat().st_size
        is_lfs = fp.name.endswith(".safetensors")
        cached = verified_files.get(fp.name)
        cached_digest = cached.get("digest") if isinstance(cached, dict) else None
        if (
            is_lfs
            and isinstance(cached, dict)
            and cached.get("size") == size
            and isinstance(cached_digest, dict)
            and cached_digest.get("algo") == "sha256"
            and isinstance(cached_digest.get("hex"), str)
            and len(cached_digest["hex"]) == 64
        ):
            out[fp.name] = {
                "file_path": fp,
                "size": size,
                "sha256": cached_digest["hex"],
                "git_oid": cached_digest["hex"][:40],
                "is_lfs": True,
            }
            continue
        h_sha256 = hashlib.sha256()
        h_git = hashlib.sha1()
        h_git.update(f"blob {size}\0".encode("ascii"))
        with fp.open("rb") as f:
            while True:
                blk = f.read(4 * 1024 * 1024)
                if not blk:
                    break
                h_sha256.update(blk)
                h_git.update(blk)
        out[fp.name] = {
            "file_path": fp,
            "size": size,
            "sha256": h_sha256.hexdigest(),
            "git_oid": h_git.hexdigest(),
            "is_lfs": is_lfs,
        }
    return out


REAL_LOCAL_HUB_MODEL_DIRS: dict[str, str] = {
    "mlx-community/Qwen3.5-0.8B-MLX-4bit": "qwen3.5-0.8b",
    "mlx-community/Qwen3.5-2B-MLX-4bit": "qwen3.5-2b",
    "mlx-community/Qwen3.5-9B-MLX-4bit": "qwen3.5-9b-q4km",
    "mlx-community/gemma-4-e2b-it-4bit": "gemma-4-e2b-it-4bit",
    "mlx-community/gemma-4-e4b-it-4bit": "gemma-4-e4b-it-4bit",
    "google/gemma-4-E4B-it": "gemma-4-e4b-it-4bit",
    "Edge0/Edge0-8B-A1B-preview": "edge0-8b",
    "Edge0/Edge0-35B-A3B-preview": "edge0-35b",
    "Edge0/Edge0-120B-A10B-preview": "edge0-120b",
    "ai-sage/GigaChat4-37B-A4B-bf16": "gigachat4-37b-a4b-4bit",
    "Inkling/Inkling-2-Mini-GGUF": "inkling-2-mini-q4km",
}

SYNTHETIC_TEST_REPO_PREFIXES: tuple[str, ...] = (
    "test-org/",
    "synthetic/",
    "fixture/",
)


def _is_synthetic_test_repo(repo_id: str) -> bool:
    return repo_id.startswith(SYNTHETIC_TEST_REPO_PREFIXES)


def _resolve_disk_model_fixture(repo_id: str) -> dict[str, dict[str, object]] | None:
    with _DISK_MODEL_LOCK:
        if repo_id in _DISK_MODEL_CACHE:
            return _DISK_MODEL_CACHE[repo_id]
        candidates: list[Path] = []
        if repo_id == "test-org/flm-tiny-english":
            tiny_dir = REPO_ROOT / "models" / "flm-tiny"
            if tiny_dir.is_dir() and not (tiny_dir / "fixture_manifest.json").is_file():
                candidates.append(tiny_dir)
            candidates.append(REPO_ROOT / "models" / "qwen3.5-0.8b")
            candidates.append(REPO_ROOT / "models" / "Qwen3.5-0.8B-MLX-4bit")
        elif repo_id == "test-org/flm-tiny":
            tiny_dir = REPO_ROOT / "models" / "flm-tiny"
            if tiny_dir.is_dir() and not (tiny_dir / "fixture_manifest.json").is_file():
                candidates.append(tiny_dir)
            candidates.append(REPO_ROOT / "models" / "qwen3.5-0.8b")
        elif repo_id == "bench/qwen3.5-0.8b":
            candidates.append(REPO_ROOT / "models" / "qwen3.5-0.8b")
            candidates.append(REPO_ROOT / "models" / "Qwen3.5-0.8B-MLX-4bit")
        elif repo_id == "bench/qwen3.5-2b":
            candidates.append(REPO_ROOT / "models" / "qwen3.5-2b")
        elif repo_id == "bench/gemma-4-e2b":
            candidates.append(REPO_ROOT / "models" / "gemma-4-e2b-it-4bit")
        elif repo_id == "bench/edge0-8b":
            candidates.append(REPO_ROOT / "models" / "edge0-8b")
        elif repo_id == "bench/edge0-35b":
            candidates.append(REPO_ROOT / "models" / "edge0-35b")
        elif os.environ.get("FLM_FORCE_TINY_FIXTURES") != "1":
            mapped_dir = REAL_LOCAL_HUB_MODEL_DIRS.get(repo_id)
            if mapped_dir:
                candidates.append(REPO_ROOT / "models" / mapped_dir)
        for cand in candidates:
            indexed = _index_disk_model_dir(cand)
            if indexed:
                _DISK_MODEL_CACHE[repo_id] = indexed
                return indexed
        return None


_FALLBACK_SYNTHETIC_HUB_FIXTURE: dict[str, dict[str, object]] | None = None
_MIN_NON_TEST_OPFS_FIXTURE_BYTES = 1024 * 1024


def _build_padded_fallback_hub_fixture() -> dict[str, dict[str, object]]:
    """Return a copy of TINY_HF_FIXTURE whose valid JSON metadata exceeds 1 MiB.

    Used strictly when `FLM_ALLOW_SYNTHETIC_HUB_FALLBACK=1` (offline Playwright E2E
    on port 8085) serves non-`test-org/` repo IDs so the browser's `< 1 MiB`
    stale-poisoned-OPFS eviction guard does not delete the active E2E fixture while
    keeping `test-org/tiny-flm` golden hashes untouched and real `:8086` strict.
    """
    global _FALLBACK_SYNTHETIC_HUB_FIXTURE
    if _FALLBACK_SYNTHETIC_HUB_FIXTURE is not None:
        return _FALLBACK_SYNTHETIC_HUB_FIXTURE
    padded = {k: dict(v) for k, v in TINY_HF_FIXTURE.items()}
    gen_meta = padded.get("generation_config.json")
    if gen_meta is not None and isinstance(gen_meta.get("bytes"), bytes):
        raw_json = gen_meta["bytes"]
        assert isinstance(raw_json, bytes)
        padded_bytes = raw_json + (b" " * _MIN_NON_TEST_OPFS_FIXTURE_BYTES) + b"\n"
        h_git = hashlib.sha1()
        h_git.update(f"blob {len(padded_bytes)}\0".encode("ascii"))
        h_git.update(padded_bytes)
        gen_meta["bytes"] = padded_bytes
        gen_meta["size"] = len(padded_bytes)
        gen_meta["sha256"] = hashlib.sha256(padded_bytes).hexdigest()
        gen_meta["git_oid"] = h_git.hexdigest()
    _FALLBACK_SYNTHETIC_HUB_FIXTURE = padded
    return padded


def _fixture_for_repo(repo_id: str) -> dict[str, dict[str, object]] | None:
    disk_fx = _resolve_disk_model_fixture(repo_id)
    if disk_fx:
        return disk_fx
    if _is_synthetic_test_repo(repo_id):
        return TINY_HF_FIXTURE
    if os.environ.get("FLM_ALLOW_SYNTHETIC_HUB_FALLBACK") == "1":
        return _build_padded_fallback_hub_fixture()
    return None

RANGE_HEADER_REGEX = re.compile(r"^bytes=(\d+)-(\d+)?$")
HF_TREE_REGEX = re.compile(r"^/api/models/((?:[^/]+/)?[^/]+)/tree/([^/]+)$")
HF_REVISION_REGEX = re.compile(r"^/api/models/((?:[^/]+/)?[^/]+)/revision/([^/]+)$")
HF_MODEL_INFO_REGEX = re.compile(r"^/api/models/((?:[^/]+/)?[^/]+)$")
HF_RESOLVE_REGEX = re.compile(r"^/((?:[^/]+/)?[^/]+)/resolve/([^/]+)/(.+)$")


class ServerState:
    """Thread-safe state tracking request counters and range stats."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.corrupt_then_valid_attempts = 0
        self.range_requests: list[dict[str, int | str]] = []
        self.last_range_start: int | None = None

    def record_range(self, path: str, raw_header: str, start: int, end: int) -> None:
        with self.lock:
            self.last_range_start = start
            self.range_requests.append(
                {
                    "path": path,
                    "range_header": raw_header,
                    "start": start,
                    "end": end,
                }
            )

    def next_corrupt_attempt(self) -> int:
        with self.lock:
            self.corrupt_then_valid_attempts += 1
            return self.corrupt_then_valid_attempts

    def reset(self) -> None:
        with self.lock:
            self.corrupt_then_valid_attempts = 0
            self.range_requests.clear()
            self.last_range_start = None

    def get_stats(self) -> dict[str, object]:
        with self.lock:
            return {
                "corrupt_then_valid_attempts": self.corrupt_then_valid_attempts,
                "last_range_start": self.last_range_start,
                "range_request_count": len(self.range_requests),
                "range_requests": list(self.range_requests),
            }


GLOBAL_STATE = ServerState()


class RangedTestHandler(BaseHTTPRequestHandler):
    """HTTP handler with support for Range, HuggingFace Hub API, static web assets, and CORS."""

    server_version = "FlmRangedTestServer/1.0"

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write(f"REQ: {self.command} {self.path}\n")
        sys.stderr.flush()

    def send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Range, Authorization, If-Range, Content-Type, Accept, Origin, User-Agent",
        )
        self.send_header(
            "Access-Control-Expose-Headers",
            "Content-Length, Content-Range, Accept-Ranges, ETag, X-Linked-ETag, X-Linked-Size",
        )
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_cors_headers()
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._dispatch_request(head_only=True)

    def do_GET(self) -> None:
        self._dispatch_request(head_only=False)

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        if path == "/reset":
            GLOBAL_STATE.reset()
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "reset"}')
        elif path == "/shutdown":
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "shutting_down"}')

            def trigger_shutdown() -> None:
                time.sleep(0.1)
                self.server.shutdown()

            threading.Thread(target=trigger_shutdown, daemon=True).start()
        else:
            self.send_error(404, "Endpoint not found")

    def _dispatch_request(self, head_only: bool) -> None:
        path = self.path.split("?")[0]
        if path == "/health":
            self._handle_health(head_only)
            return
        if path == "/stats":
            self._handle_stats(head_only)
            return
        if path in ("/synthetic_model.bin", "/changed_synthetic_model.bin"):
            self._handle_ranged_payload(
                SYNTHETIC_2MB_DATA, path, SYNTHETIC_2MB_SHA256, head_only
            )
            return
        if path == "/no_accept_ranges.bin":
            self._handle_no_ranges_payload(NO_RANGES_1MB_DATA, head_only)
            return
        if path == "/corrupt_always.bin":
            self._handle_ranged_payload(
                CORRUPT_ALWAYS_DATA, path, SYNTHETIC_2MB_SHA256, head_only
            )
            return
        if path == "/corrupt_then_valid.bin":
            self._handle_corrupt_then_valid(path, head_only)
            return
        if path == "/throttled.bin":
            self._handle_throttled_payload(THROTTLED_512KB_DATA, path, head_only)
            return
        if path == "/tiny_part1.safetensors":
            self._handle_ranged_payload(
                TINY_PART1_DATA, path, TINY_PART1_SHA256, head_only
            )
            return
        if path == "/tiny_part2.safetensors":
            self._handle_ranged_payload(
                TINY_PART2_DATA, path, TINY_PART2_SHA256, head_only
            )
            return
        if path == "/manifest.json":
            self._handle_manifest(head_only)
            return
        if path in ("/multipart_manifest.json", "/model_manifest.json"):
            self._handle_multipart_manifest(head_only)
            return

        if path == "/api/models":
            raw_query = self.path.split("?", 1)[1] if "?" in self.path else ""
            self._handle_hf_search(raw_query, head_only)
            return

        tree_match = HF_TREE_REGEX.match(path)
        if tree_match:
            self._handle_hf_tree(tree_match.group(1), tree_match.group(2), head_only)
            return

        rev_match = HF_REVISION_REGEX.match(path)
        if rev_match:
            self._handle_hf_revision(rev_match.group(1), rev_match.group(2), head_only)
            return

        info_match = HF_MODEL_INFO_REGEX.match(path)
        if info_match:
            self._handle_hf_revision(info_match.group(1), "main", head_only)
            return

        resolve_match = HF_RESOLVE_REGEX.match(path)
        if resolve_match:
            repo_id = resolve_match.group(1)
            filename = resolve_match.group(3)
            self._handle_hf_resolve(repo_id, path, filename, head_only)
            return

        if self._try_serve_static_web_asset(path, head_only):
            return

        self.send_error(404, "File not found")

    def _handle_hf_search(self, raw_query: str, head_only: bool) -> None:
        from urllib.parse import parse_qs

        params = parse_qs(raw_query)
        search_q = (params.get("search", [""])[0] or "").strip().lower()
        sort_key = (params.get("sort", ["trendingScore"])[0] or "trendingScore").strip()
        try:
            limit = max(1, min(60, int(params.get("limit", ["24"])[0])))
        except ValueError:
            limit = 24

        catalog: list[dict[str, object]] = [
            {
                "id": "mlx-community/Qwen3.5-4B-MLX-4bit",
                "author": "mlx-community",
                "downloads": 310000,
                "likes": 1180,
                "trendingScore": 91.0,
                "lastModified": "2026-12-04T10:00:00.000Z",
                "createdAt": "2026-12-01T10:00:00.000Z",
                "pipeline_tag": "text-generation",
                "tags": ["safetensors", "qwen3_5", "4-bit", "tools", "reasoning", "license:apache-2.0"],
                "safetensors": {"total": 4000000000, "parameters": {"U32": 4000000000}},
                "config": {"model_type": "qwen3_5", "max_position_embeddings": 131072},
                "cardData": {"license": "apache-2.0"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 3034300695}],
            },
            {
                "id": "Qwen/Qwen3-VL-4B-Instruct",
                "author": "Qwen",
                "downloads": 190000,
                "likes": 920,
                "trendingScore": 92.0,
                "lastModified": "2026-12-04T12:00:00.000Z",
                "createdAt": "2026-12-02T12:00:00.000Z",
                "pipeline_tag": "image-text-to-text",
                "tags": ["safetensors", "qwen3_vl", "vision", "video", "4-bit", "tools", "reasoning", "license:apache-2.0"],
                "safetensors": {"total": 4000000000, "parameters": {"U32": 4000000000}},
                "config": {"model_type": "qwen3_vl", "max_position_embeddings": 131072},
                "cardData": {"license": "apache-2.0"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 2830000000}],
            },
            {
                "id": "Qwen/Qwen2.5-Omni-7B",
                "author": "Qwen",
                "downloads": 230000,
                "likes": 1150,
                "trendingScore": 89.0,
                "lastModified": "2026-12-05T12:00:00.000Z",
                "createdAt": "2026-12-04T12:00:00.000Z",
                "pipeline_tag": "any-to-any",
                "tags": ["safetensors", "qwen2_5_omni", "vision", "audio", "video", "4-bit", "tools", "reasoning", "license:apache-2.0"],
                "safetensors": {"total": 7000000000, "parameters": {"U32": 7000000000}},
                "config": {"model_type": "qwen2_5_omni", "max_position_embeddings": 32768},
                "cardData": {"license": "apache-2.0"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 4650000000}],
            },
            {
                "id": "google/gemma-4-e4b-it",
                "author": "google",
                "downloads": 280000,
                "likes": 740,
                "trendingScore": 84.0,
                "lastModified": "2026-12-03T12:00:00.000Z",
                "createdAt": "2026-12-01T08:00:00.000Z",
                "pipeline_tag": "image-text-to-text",
                "tags": ["safetensors", "gemma4", "vision", "audio", "4-bit", "tools", "reasoning", "license:gemma"],
                "safetensors": {"total": 4200000000, "parameters": {"U32": 4200000000}},
                "config": {"model_type": "gemma4", "max_position_embeddings": 131072},
                "cardData": {"license": "gemma"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 4180000000}],
            },
            {
                "id": "Edge0/Edge0-35B-A3B-preview",
                "author": "Edge0",
                "downloads": 290000,
                "likes": 1120,
                "trendingScore": 82.0,
                "lastModified": "2026-12-02T12:00:00.000Z",
                "createdAt": "2026-11-28T12:00:00.000Z",
                "pipeline_tag": "text-generation",
                "tags": ["safetensors", "qwen3_5_moe", "moe", "vision", "audio", "4-bit", "tools", "reasoning", "license:apache-2.0"],
                "safetensors": {"total": 35000000000, "parameters": {"U32": 35000000000}},
                "config": {"model_type": "qwen3_5_moe", "max_position_embeddings": 262144},
                "cardData": {"license": "apache-2.0"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 19510000000}],
            },
            {
                "id": "openai/whisper-large-v3-turbo",
                "author": "openai",
                "downloads": 910000,
                "likes": 1420,
                "trendingScore": 76.0,
                "lastModified": "2026-11-29T12:00:00.000Z",
                "createdAt": "2026-11-20T12:00:00.000Z",
                "pipeline_tag": "automatic-speech-recognition",
                "tags": ["safetensors", "whisper", "audio", "fp16", "license:mit"],
                "safetensors": {"total": 809000000, "parameters": {"F16": 809000000}},
                "config": {"model_type": "whisper"},
                "cardData": {"license": "mit"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 1620000000}],
            },
            {
                "id": "meta-llama/Llama-3.2-3B-Instruct",
                "author": "meta-llama",
                "downloads": 540000,
                "likes": 980,
                "trendingScore": 74.0,
                "lastModified": "2026-11-28T09:00:00.000Z",
                "createdAt": "2026-11-18T09:00:00.000Z",
                "pipeline_tag": "text-generation",
                "tags": ["safetensors", "llama", "4-bit", "tools", "license:llama3.2"],
                "safetensors": {"total": 3210000000, "parameters": {"U32": 3210000000}},
                "config": {"model_type": "llama", "max_position_embeddings": 131072},
                "cardData": {"license": "llama3.2"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 2150000000}],
            },
            {
                "id": "mistralai/Mistral-Small-24B-Instruct",
                "author": "mistralai",
                "downloads": 360000,
                "likes": 890,
                "trendingScore": 72.0,
                "lastModified": "2026-11-27T09:00:00.000Z",
                "createdAt": "2026-11-15T09:00:00.000Z",
                "pipeline_tag": "text-generation",
                "tags": ["safetensors", "mistral", "4-bit", "tools", "code", "license:apache-2.0"],
                "safetensors": {"total": 24000000000, "parameters": {"U32": 24000000000}},
                "config": {"model_type": "mistral", "max_position_embeddings": 32768},
                "cardData": {"license": "apache-2.0"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 13800000000}],
            },
            {
                "id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
                "author": "deepseek-ai",
                "downloads": 620000,
                "likes": 1310,
                "trendingScore": 80.0,
                "lastModified": "2026-12-01T14:00:00.000Z",
                "createdAt": "2026-11-25T14:00:00.000Z",
                "pipeline_tag": "text-generation",
                "tags": ["safetensors", "qwen2", "reasoning", "code", "4-bit", "license:mit"],
                "safetensors": {"total": 7600000000, "parameters": {"U32": 7600000000}},
                "config": {"model_type": "qwen2", "max_position_embeddings": 131072},
                "cardData": {"license": "mit"},
                "siblings": [{"rfilename": "config.json", "size": 1024}, {"rfilename": "model.safetensors", "size": 4520000000}],
            },
        ]

        if search_q:
            filtered = [
                m
                for m in catalog
                if search_q in str(m["id"]).lower()
                or search_q in str(m["author"]).lower()
                or any(search_q in str(t).lower() for t in m["tags"])  # type: ignore[union-attr]
            ]
        else:
            filtered = list(catalog)

        if sort_key == "downloads":
            filtered.sort(key=lambda m: int(m["downloads"]), reverse=True)  # type: ignore[arg-type]
        elif sort_key == "likes":
            filtered.sort(key=lambda m: int(m["likes"]), reverse=True)  # type: ignore[arg-type]
        elif sort_key == "createdAt":
            filtered.sort(key=lambda m: str(m["createdAt"]), reverse=True)
        elif sort_key == "lastModified":
            filtered.sort(key=lambda m: str(m["lastModified"]), reverse=True)
        else:
            filtered.sort(key=lambda m: float(m["trendingScore"]), reverse=True)  # type: ignore[arg-type]

        self._send_json_bytes(
            json.dumps(filtered[:limit], indent=2).encode("utf-8"),
            head_only=head_only,
        )

    def _redirect_to_upstream_huggingface(self) -> None:
        upstream_url = f"https://huggingface.co{self.path}"
        self.send_response(307)
        self.send_cors_headers()
        self.send_header("Location", upstream_url)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _handle_hf_tree(self, repo_id: str, _rev: str, head_only: bool) -> None:
        fixture = _fixture_for_repo(repo_id)
        if fixture is None:
            self._redirect_to_upstream_huggingface()
            return
        entries: list[dict[str, object]] = []
        for filename in sorted(fixture.keys()):
            meta = fixture[filename]
            size = int(meta["size"])  # type: ignore[arg-type]
            sha256 = str(meta["sha256"])
            git_oid = str(meta["git_oid"])
            is_lfs = bool(meta.get("is_lfs", False))
            entry: dict[str, object] = {
                "type": "file",
                "path": filename,
                "oid": git_oid,
                "size": size,
            }
            if is_lfs:
                entry["lfs"] = {
                    "oid": sha256,
                    "size": size,
                    "pointerSize": 134,
                }
            entries.append(entry)
        self._send_json_bytes(
            json.dumps(entries, indent=2).encode("utf-8"), head_only=head_only
        )

    def _handle_hf_revision(self, repo_id: str, _rev: str, head_only: bool) -> None:
        fixture = _fixture_for_repo(repo_id)
        if fixture is None:
            self._redirect_to_upstream_huggingface()
            return
        siblings: list[dict[str, object]] = []
        for filename in sorted(fixture.keys()):
            meta = fixture[filename]
            size = int(meta["size"])  # type: ignore[arg-type]
            sha256 = str(meta["sha256"])
            git_oid = str(meta["git_oid"])
            is_lfs = bool(meta.get("is_lfs", False))
            # Mirrors the real `GET /api/models/{repo}/revision/{rev}?blobs=true` payload: every
            # sibling carries `blobId`, and LFS metadata names its digest `sha256` (not `oid`,
            # which only the tree API uses).
            sibling: dict[str, object] = {
                "rfilename": filename,
                "blobId": git_oid,
                "size": size,
            }
            if is_lfs:
                sibling["lfs"] = {
                    "sha256": sha256,
                    "size": size,
                    "pointerSize": 134,
                }
            siblings.append(sibling)
        payload = {
            "id": repo_id,
            "sha": COMMIT_SHA,
            "siblings": siblings,
        }
        self._send_json_bytes(
            json.dumps(payload, indent=2).encode("utf-8"), head_only=head_only
        )

    def _handle_hf_resolve(
        self, repo_id: str, path: str, filename: str, head_only: bool
    ) -> None:
        fixture = _fixture_for_repo(repo_id)
        if fixture is None:
            self._redirect_to_upstream_huggingface()
            return
        meta = fixture.get(filename)
        if meta is None:
            if filename == "README.md":
                readme_bytes = (
                    f"# {repo_id}\n\nOpen-weights model checkpoint served by ferrisLM local Hub mirror.\n"
                ).encode("utf-8")
                readme_sha = hashlib.sha256(readme_bytes).hexdigest()
                self._handle_ranged_payload(readme_bytes, path, readme_sha, head_only)
                return
            self.send_error(404, f"HuggingFace fixture file not found: {filename}")
            return
        sha256 = str(meta["sha256"])
        if "file_path" in meta:
            fp = meta["file_path"]
            assert isinstance(fp, Path)
            self._handle_ranged_file(fp, int(meta["size"]), path, sha256, head_only)
            return
        raw_bytes = meta["bytes"]
        assert isinstance(raw_bytes, bytes)
        self._handle_ranged_payload(raw_bytes, path, sha256, head_only)

    def _handle_ranged_file(
        self,
        fp: Path,
        total_len: int,
        path: str,
        etag_val: str,
        head_only: bool,
    ) -> None:
        quoted_etag = f'"{etag_val}"'
        range_header = self.headers.get("Range")
        if_range = self.headers.get("If-Range")
        if if_range and if_range.strip() not in (quoted_etag, etag_val):
            range_header = None

        start = 0
        end = total_len - 1
        status = 200
        if range_header:
            match = RANGE_HEADER_REGEX.match(range_header.strip())
            if not match:
                self.send_error(416, "Invalid Range Header")
                return
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else total_len - 1
            if start >= total_len or end >= total_len or start > end:
                self.send_response(416)
                self.send_cors_headers()
                self.send_header("Content-Range", f"bytes */{total_len}")
                self.end_headers()
                return
            GLOBAL_STATE.record_range(path, range_header, start, end)
            status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_cors_headers()
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", quoted_etag)
        self.send_header("X-Linked-ETag", quoted_etag)
        self.send_header("X-Linked-Size", str(total_len))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        if head_only:
            return
        try:
            with fp.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    blk = f.read(min(4 * 1024 * 1024, remaining))
                    if not blk:
                        break
                    self.wfile.write(blk)
                    remaining -= len(blk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _try_serve_static_web_asset(self, url_path: str, head_only: bool) -> bool:
        rel_clean = url_path.lstrip("/")
        if not rel_clean:
            rel_clean = "index.html"
        if ".." in rel_clean:
            return False

        candidates = [
            REPO_ROOT / "app" / "build" / "web" / rel_clean,
            REPO_ROOT / "app" / "web" / rel_clean,
        ]
        for candidate in candidates:
            if candidate.is_file():
                data = candidate.read_bytes()
                mime_type, _ = mimetypes.guess_type(str(candidate))
                if candidate.suffix == ".wasm":
                    content_type = "application/wasm"
                elif candidate.suffix in (".js", ".mjs"):
                    content_type = "application/javascript"
                elif mime_type:
                    content_type = mime_type
                else:
                    content_type = "application/octet-stream"

                self.send_response(200)
                self.send_cors_headers()
                self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if not head_only:
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                return True
        return False

    def _send_json_bytes(self, body: bytes, head_only: bool = False) -> None:
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _handle_health(self, head_only: bool = False) -> None:
        self._send_json_bytes(b'{"status": "ok"}', head_only=head_only)

    def _handle_stats(self, head_only: bool = False) -> None:
        stats = GLOBAL_STATE.get_stats()
        payload = json.dumps(stats).encode("utf-8")
        self._send_json_bytes(payload, head_only=head_only)

    def _handle_manifest(self, head_only: bool = False) -> None:
        manifest = {
            "model_id": "synthetic-model-test",
            "quant_scheme": "q4_k_s",
            "total_bytes": SYNTHETIC_2MB_SIZE,
            "artefacts": [
                {
                    "relative_path": "synthetic_model.bin",
                    "size_bytes": SYNTHETIC_2MB_SIZE,
                    "sha256": SYNTHETIC_2MB_SHA256,
                }
            ],
        }
        self._send_json_bytes(
            json.dumps(manifest, indent=2).encode("utf-8"), head_only=head_only
        )

    def _handle_multipart_manifest(self, head_only: bool = False) -> None:
        manifest = {
            "model_id": "flm-tiny-model",
            "quant_scheme": "q4_k_s",
            "total_bytes": TINY_PART1_SIZE + TINY_PART2_SIZE,
            "artefacts": [
                {
                    "relative_path": "tiny_part1.safetensors",
                    "size_bytes": TINY_PART1_SIZE,
                    "sha256": TINY_PART1_SHA256,
                },
                {
                    "relative_path": "tiny_part2.safetensors",
                    "size_bytes": TINY_PART2_SIZE,
                    "sha256": TINY_PART2_SHA256,
                },
            ],
        }
        self._send_json_bytes(
            json.dumps(manifest, indent=2).encode("utf-8"), head_only=head_only
        )

    def _handle_no_ranges_payload(self, data: bytes, head_only: bool = False) -> None:
        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def _handle_corrupt_then_valid(self, path: str, head_only: bool = False) -> None:
        attempt = GLOBAL_STATE.next_corrupt_attempt()
        if attempt == 1:
            corrupt = b"\x00" * SYNTHETIC_2MB_SIZE
            self._handle_ranged_payload(
                corrupt, path, SYNTHETIC_2MB_SHA256, head_only=head_only
            )
        else:
            self._handle_ranged_payload(
                SYNTHETIC_2MB_DATA, path, SYNTHETIC_2MB_SHA256, head_only=head_only
            )

    def _handle_ranged_payload(
        self,
        data: bytes,
        path: str,
        sha256_hex: str | None = None,
        head_only: bool = False,
    ) -> None:
        total_len = len(data)
        etag_val = sha256_hex or hashlib.sha256(data).hexdigest()
        quoted_etag = f'"{etag_val}"'
        range_header = self.headers.get("Range")
        if_range = self.headers.get("If-Range")
        if if_range and if_range.strip() not in (quoted_etag, etag_val):
            range_header = None

        if not range_header:
            self.send_response(200)
            self.send_cors_headers()
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", quoted_etag)
            self.send_header("X-Linked-ETag", quoted_etag)
            self.send_header("X-Linked-Size", str(total_len))
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(total_len))
            self.end_headers()
            if not head_only:
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return

        match = RANGE_HEADER_REGEX.match(range_header.strip())
        if not match:
            self.send_error(416, "Invalid Range Header")
            return

        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else total_len - 1

        if start >= total_len or end >= total_len or start > end:
            self.send_response(416)
            self.send_cors_headers()
            self.send_header("Content-Range", f"bytes */{total_len}")
            self.end_headers()
            return

        GLOBAL_STATE.record_range(path, range_header, start, end)

        chunk = data[start : end + 1]
        self.send_response(206)
        self.send_cors_headers()
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", quoted_etag)
        self.send_header("X-Linked-ETag", quoted_etag)
        self.send_header("X-Linked-Size", str(total_len))
        self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
        self.send_header("Content-Length", str(len(chunk)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _handle_throttled_payload(
        self, data: bytes, path: str, head_only: bool = False
    ) -> None:
        total_len = len(data)
        range_header = self.headers.get("Range")

        start = 0
        end = total_len - 1
        is_range = False

        if range_header:
            match = RANGE_HEADER_REGEX.match(range_header.strip())
            if match:
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else total_len - 1
                is_range = True

        chunk_payload = data[start : end + 1]
        if is_range:
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_len}")
            GLOBAL_STATE.record_range(path, range_header or "", start, end)
        else:
            self.send_response(200)

        self.send_cors_headers()
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(chunk_payload)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        if head_only:
            return

        chunk_size = 64 * 1024
        offset = 0
        while offset < len(chunk_payload):
            slice_data = chunk_payload[offset : offset + chunk_size]
            try:
                self.wfile.write(slice_data)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break
            offset += len(slice_data)
            if offset < len(chunk_payload):
                time.sleep(0.025)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    import socket as _socket

    address_family = _socket.AF_INET6
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def server_bind(self) -> None:
        import socket

        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def _ensure_self_signed_tls_files(cert_dir: Path) -> tuple[Path, Path]:
    """Generate (or reuse) a SAN self-signed TLS certificate for secure-context browser APIs."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / "ferrislm_dev_cert.pem"
    key_path = cert_dir / "ferrislm_dev_key.pem"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path
    fqdn = socket.getfqdn().strip()
    short_host = socket.gethostname().strip()
    san_entries: list[str] = ["DNS:localhost", "IP:127.0.0.1", "IP:::1"]
    for host_candidate in (fqdn, short_host):
        if host_candidate and host_candidate != "localhost":
            entry = f"DNS:{host_candidate}"
            if entry not in san_entries:
                san_entries.append(entry)
    cn = fqdn or short_host or "localhost"
    cmd = [
        "openssl",
        "req",
        "-x509",
        "-newkey",
        "ec",
        "-pkeyopt",
        "ec_paramgen_curve:prime256v1",
        "-nodes",
        "-days",
        "365",
        "-subj",
        f"/CN={cn}",
        "-addext",
        f"subjectAltName={','.join(san_entries)}",
        "-keyout",
        str(key_path),
        "-out",
        str(cert_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"openssl self-signed cert generation failed: {res.stderr.strip()}")
    os.chmod(key_path, 0o600)
    return cert_path, key_path


def run_server(
    port: int = 8765,
    *,
    tls_cert: str | None = None,
    tls_key: str | None = None,
    self_signed_tls: bool = False,
    tls_cache_dir: str | None = None,
) -> None:
    server_address = ("::", port)
    httpd = ReusableThreadingHTTPServer(server_address, RangedTestHandler)
    scheme = "http"
    if self_signed_tls or tls_cert or tls_key:
        if self_signed_tls and not (tls_cert and tls_key):
            cache_root = (
                Path(tls_cache_dir)
                if tls_cache_dir
                else Path(tempfile.gettempdir()) / f"ferrislm_tls_{os.getuid()}"
            )
            cert_path, key_path = _ensure_self_signed_tls_files(cache_root)
        else:
            if not (tls_cert and tls_key):
                raise ValueError("Both --tls-cert and --tls-key must be provided together.")
            cert_path, key_path = Path(tls_cert), Path(tls_key)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        scheme = "https"
        print(f"TLS enabled with certificate: {cert_path}")
    fqdn = socket.getfqdn().strip() or "127.0.0.1"
    print(f"Ranged test server running at {scheme}://{fqdn}:{port}/ ({scheme}://127.0.0.1:{port}/)")
    print(f"Synthetic 2MB SHA256: {SYNTHETIC_2MB_SHA256}")
    print(f"Throttled 512KB SHA256: {THROTTLED_512KB_SHA256}")
    sys.stdout.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ferrisLM Ranged HTTP/HTTPS Test Server")
    parser.add_argument(
        "port_pos",
        nargs="?",
        type=int,
        default=None,
        help="Optional positional port argument (e.g. 8085)",
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="Port to listen on (default 8765)"
    )
    parser.add_argument(
        "--tls-cert", type=str, default=None, help="Path to PEM TLS certificate file"
    )
    parser.add_argument(
        "--tls-key", type=str, default=None, help="Path to PEM TLS private key file"
    )
    parser.add_argument(
        "--self-signed-tls",
        action="store_true",
        help="Auto-generate a SAN self-signed TLS cert in /tmp for secure-context HTTPS",
    )
    parser.add_argument(
        "--tls-cache-dir",
        type=str,
        default=None,
        help="Optional directory for caching the generated self-signed TLS certificate",
    )
    args = parser.parse_args()
    chosen_port = args.port_pos if args.port_pos is not None else args.port
    run_server(
        chosen_port,
        tls_cert=args.tls_cert,
        tls_key=args.tls_key,
        self_signed_tls=args.self_signed_tls,
        tls_cache_dir=args.tls_cache_dir,
    )
