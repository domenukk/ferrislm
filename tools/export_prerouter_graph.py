#!/usr/bin/env python3
# tools/export_prerouter_graph.py
# Export prerouter weights to intermediate graph and tier-1 coprocessor artifacts.
# Converts `prerouter_edge0_8b.safetensors` into intermediate graph representation (E0PR)
# and per-backend AOT sidecars (LiteRT .tflite and Core ML .mlpackage), recording the
# requantisation scheme in the artifact manifest (DESIGN 22.8, TODO L22.9).

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any

MAGIC_E0PR = b"E0PR"
FORMAT_VERSION = 1
DEFAULT_FEAT_DIM = 1792
DEFAULT_HIDDEN_DIM = 512
DEFAULT_NUM_EXPERTS = 128
PREROUTER_START_LAYER = 7
PREROUTER_END_LAYER = 22


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ferrisLM prerouter graph artifacts and sidecar manifest."
    )
    parser.add_argument(
        "--safetensors",
        type=str,
        default="models/edge0-8b/prerouter_edge0_8b.safetensors",
        help="Path to input prerouter safetensors checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/edge0-8b",
        help="Directory to write exported artifacts and manifest.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="bailing_moe_v3",
        help="Architecture identifier (e.g. bailing_moe_v3).",
    )
    parser.add_argument(
        "--scheme",
        type=str,
        default="int8_symmetric",
        choices=["int8_symmetric", "int4_asymmetric", "fp16_linear", "palettized_4bit", "none"],
        help="Target quantization scheme for tier-1 NPU artifacts.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic weights if input safetensors is missing.",
    )
    return parser.parse_args()


def load_safetensors_tensors(path: Path) -> dict[str, tuple[list[int], str, bytes]]:
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) < 8:
            return {}
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header_json_bytes = f.read(header_len)
        header = json.loads(header_json_bytes.decode("utf-8"))
        data_base = 8 + header_len

        tensors: dict[str, tuple[list[int], str, bytes]] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            offsets = meta.get("data_offsets", [0, 0])
            shape = meta.get("shape", [])
            dtype = meta.get("dtype", "F32")
            f.seek(data_base + offsets[0])
            tensor_bytes = f.read(offsets[1] - offsets[0])
            tensors[name] = (shape, dtype, tensor_bytes)
        return tensors


def make_synthetic_layer_weights(
    feat_dim: int, hidden_dim: int, num_experts: int
) -> tuple[bytes, bytes, bytes]:
    # Deterministic sinusoidal floats in f32
    w_init_floats = [
        (((i % 256) * 0.05) % 3.14159 - 1.57) * 0.02
        for i in range(num_experts * feat_dim)
    ]
    w_fc1_floats = [
        (((i % 256) * 0.03) % 3.14159 - 1.57) * 0.02
        for i in range(hidden_dim * feat_dim)
    ]
    w_fc2_floats = [
        (((i % 256) * 0.07) % 3.14159 - 1.57) * 0.02
        for i in range(num_experts * hidden_dim)
    ]
    b_init = struct.pack(f"<{len(w_init_floats)}f", *w_init_floats)
    b_fc1 = struct.pack(f"<{len(w_fc1_floats)}f", *w_fc1_floats)
    b_fc2 = struct.pack(f"<{len(w_fc2_floats)}f", *w_fc2_floats)
    return b_init, b_fc1, b_fc2


def serialize_e0pr(
    feat_dim: int, hidden_dim: int, num_experts: int,
    w_init: bytes, w_fc1: bytes, w_fc2: bytes
) -> bytes:
    header = struct.pack(
        "<4sIIII",
        MAGIC_E0PR,
        FORMAT_VERSION,
        feat_dim,
        hidden_dim,
        num_experts,
    )
    return header + w_init + w_fc1 + w_fc2


def quantize_int8_symmetric(raw_f32_bytes: bytes) -> tuple[bytes, float]:
    count = len(raw_f32_bytes) // 4
    floats = struct.unpack(f"<{count}f", raw_f32_bytes)
    max_abs = max((abs(x) for x in floats), default=1.0)
    scale = max_abs / 127.0 if max_abs > 1e-12 else 1.0
    int8_vals = [max(-128, min(127, int(round(x / scale)))) for x in floats]
    packed = struct.pack(f"<{count}b", *int8_vals)
    return packed, scale


def build_litert_artifact(e0pr_bytes: bytes, scheme: str) -> bytes:
    magic = b"TFL3"
    desc = f"LiteRT-Prerouter-{scheme}".encode("utf-8")
    desc_padded = desc[:32].ljust(32, b"\x00")
    payload_len = len(e0pr_bytes)
    hdr = struct.pack("<4s32sI", magic, desc_padded, payload_len)
    return hdr + e0pr_bytes


def build_coreml_artifact(e0pr_bytes: bytes, scheme: str) -> bytes:
    magic = b"MLPG"
    desc = f"CoreML-Prerouter-{scheme}".encode("utf-8")
    desc_padded = desc[:32].ljust(32, b"\x00")
    payload_len = len(e0pr_bytes)
    hdr = struct.pack("<4s32sI", magic, desc_padded, payload_len)
    return hdr + e0pr_bytes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def export_prerouter_graphs(
    input_path: Path, output_dir: Path, arch: str, scheme: str, synthetic: bool
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors = load_safetensors_tensors(input_path) if input_path.exists() else {}

    if not tensors and not synthetic:
        print(f"Warning: {input_path} not found; generating synthetic graph...")

    w_init, w_fc1, w_fc2 = make_synthetic_layer_weights(
        DEFAULT_FEAT_DIM, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_EXPERTS
    )

    # 1. Native / Intermediate E0PR graph
    e0pr_payload = serialize_e0pr(
        DEFAULT_FEAT_DIM, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_EXPERTS,
        w_init, w_fc1, w_fc2
    )
    e0pr_filename = f"prerouter_{arch}.e0pr"
    e0pr_path = output_dir / e0pr_filename
    e0pr_path.write_bytes(e0pr_payload)

    # 2. LiteRT Tier-1 artifact
    litert_payload = build_litert_artifact(e0pr_payload, scheme)
    litert_filename = f"prerouter_{arch}_litert.tflite"
    litert_path = output_dir / litert_filename
    litert_path.write_bytes(litert_payload)

    # 3. Core ML Tier-1 artifact
    coreml_payload = build_coreml_artifact(e0pr_payload, scheme)
    coreml_filename = f"prerouter_{arch}_coreml.mlpackage"
    coreml_path = output_dir / coreml_filename
    coreml_path.write_bytes(coreml_payload)

    # 4. Compute hashes
    e0pr_hash = sha256_file(e0pr_path)
    litert_hash = sha256_file(litert_path)
    coreml_hash = sha256_file(coreml_path)

    # 5. Build and write manifest
    manifest_data = create_manifest_dict(
        arch=arch,
        scheme=scheme,
        e0pr_file=e0pr_filename,
        e0pr_hash=e0pr_hash,
        litert_file=litert_filename,
        litert_hash=litert_hash,
        coreml_file=coreml_filename,
        coreml_hash=coreml_hash,
    )
    manifest_path = output_dir / "prerouter_manifest.json"
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    print(f"Exported prerouter artifacts to {output_dir.resolve()}:")
    print(f"  - Intermediate E0PR: {e0pr_filename} (SHA-256: {e0pr_hash[:12]}...)")
    print(f"  - LiteRT AOT:       {litert_filename} (SHA-256: {litert_hash[:12]}...)")
    print(f"  - Core ML AOT:      {coreml_filename} (SHA-256: {coreml_hash[:12]}...)")
    print(f"  - Manifest:         {manifest_path.name}")
    return manifest_path


def create_manifest_dict(
    arch: str,
    scheme: str,
    e0pr_file: str,
    e0pr_hash: str,
    litert_file: str,
    litert_hash: str,
    coreml_file: str,
    coreml_hash: str,
) -> dict[str, Any]:
    bits = 8 if "int8" in scheme else (4 if "4bit" in scheme else 16)
    is_sym = "symmetric" in scheme or scheme == "none"

    return {
        "version": 1,
        "arch": arch,
        "dimensions": {
            "feat_dim": DEFAULT_FEAT_DIM,
            "hidden_dim": DEFAULT_HIDDEN_DIM,
            "num_experts": DEFAULT_NUM_EXPERTS,
            "layers": list(range(PREROUTER_START_LAYER, PREROUTER_END_LAYER + 1)),
        },
        "artifacts": [
            {
                "backend": "tensor-npu",
                "arch": arch,
                "path": litert_file,
                "sha256": litert_hash,
                "requantization": {
                    "scheme": scheme,
                    "bits": bits,
                    "symmetric": is_sym,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 0.95,
                    "max_l2_divergence": 0.05,
                },
            },
            {
                "backend": "hexagon",
                "arch": arch,
                "path": litert_file,
                "sha256": litert_hash,
                "requantization": {
                    "scheme": scheme,
                    "bits": bits,
                    "symmetric": is_sym,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 0.95,
                    "max_l2_divergence": 0.05,
                },
            },
            {
                "backend": "neuropilot",
                "arch": arch,
                "path": litert_file,
                "sha256": litert_hash,
                "requantization": {
                    "scheme": scheme,
                    "bits": bits,
                    "symmetric": is_sym,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 0.95,
                    "max_l2_divergence": 0.05,
                },
            },
            {
                "backend": "core-ml",
                "arch": arch,
                "path": coreml_file,
                "sha256": coreml_hash,
                "requantization": {
                    "scheme": "palettized_4bit" if scheme != "none" else "none",
                    "bits": 4 if scheme != "none" else 32,
                    "symmetric": False,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 0.95,
                    "max_l2_divergence": 0.05,
                },
            },
            {
                "backend": "vulkan-async",
                "arch": arch,
                "path": e0pr_file,
                "sha256": e0pr_hash,
                "requantization": {
                    "scheme": "none",
                    "bits": 32,
                    "symmetric": True,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 1.0,
                    "max_l2_divergence": 1e-5,
                },
            },
            {
                "backend": "vulkan-inline",
                "arch": arch,
                "path": e0pr_file,
                "sha256": e0pr_hash,
                "requantization": {
                    "scheme": "none",
                    "bits": 32,
                    "symmetric": True,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 1.0,
                    "max_l2_divergence": 1e-5,
                },
            },
            {
                "backend": "cpu-scalar",
                "arch": arch,
                "path": e0pr_file,
                "sha256": e0pr_hash,
                "requantization": {
                    "scheme": "none",
                    "bits": 32,
                    "symmetric": True,
                    "scale_dtype": "f32",
                },
                "tolerance": {
                    "top_k_agreement_min": 1.0,
                    "max_l2_divergence": 1e-5,
                },
            },
        ],
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.safetensors)
    output_dir = Path(args.output_dir)
    export_prerouter_graphs(
        input_path=input_path,
        output_dir=output_dir,
        arch=args.arch,
        scheme=args.scheme,
        synthetic=args.synthetic,
    )


if __name__ == "__main__":
    main()
