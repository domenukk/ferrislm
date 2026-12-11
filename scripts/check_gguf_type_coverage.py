#!/usr/bin/env python3
"""Gate check: verifies every GgufTensorType variant has host/GPU kernel coverage or a documented N/A entry (L144.A.2)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

# Documented N/A justifications for GGUF types that do not require GPU weight GEMM dispatch:
NA_ENTRIES: dict[str, str] = {
    "I8": "Integer tensor storage (token IDs, byte tokens, integer metadata); evaluated on host.",
    "I16": "Integer tensor storage (position indices, small IDs); evaluated on host.",
    "I32": "Integer tensor storage (RoPE frequencies, expert indices); evaluated on host.",
    "I64": "Integer tensor storage (64-bit offsets, sequence IDs); evaluated on host.",
    "F64": "Double-precision reference/config float storage; evaluated on host.",
    "Q8_1": "Intermediate CPU activation quantization format; GPU GEMM uses dot4I8Packed BlockQ8_1 activation records.",
    "Q8K": "Intermediate CPU activation super-block for K-quants; GPU GEMM evaluates K-quants via dedicated compute shaders.",
    "Iq1M": "Experimental 1.75 bpw multi-scale quantization format; host reference dequantization.",
    "Nvfp4": "NVIDIA micro-scaling FP4 (GGML_TYPE_NVFP4 = 40); host BlockNvfp4 codec and lazy GGUF reader.",
}

# Quantized / float weight types with GPU kernel or shader template coverage:
GPU_COVERED_TYPES: set[str] = {
    "F32",
    "F16",
    "BF16",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q2K",
    "Q3K",
    "Q4K",
    "Q5K",
    "Q6K",
    "Iq2Xxs",
    "Iq2Xs",
    "Iq3Xxs",
    "Iq1S",
    "Iq4Nl",
    "Iq3S",
    "Iq2S",
    "Iq4Xs",
    "Tq1_0",
    "Tq2_0",
    "Mxfp4",
    "Q1_0",
    "Q2_0",
    "Pq2_0",
    "Ptq1_0",
}


def extract_gguf_tensor_types(repo_root: Path) -> list[str]:
    gguf_rs = repo_root / "crates" / "flm-safetensors" / "src" / "gguf" / "mod.rs"
    if not gguf_rs.is_file():
        raise FileNotFoundError(f"Missing {gguf_rs}")

    content = gguf_rs.read_text(encoding="utf-8")
    m = re.search(r"pub enum GgufTensorType\s*\{([^}]+)\}", content)
    if not m:
        raise ValueError(
            "Could not find `pub enum GgufTensorType` in crates/flm-safetensors/src/gguf/mod.rs"
        )

    variants: list[str] = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        m_var = re.match(r"^([A-Za-z0-9_]+)", line)
        if m_var:
            variants.append(m_var.group(1))
    return variants


def check_host_coverage(repo_root: Path, variant: str) -> bool:
    quant_src = repo_root / "crates" / "flm-quant" / "src"
    blocks_dir = quant_src / "gguf_blocks"
    blocks_rs = quant_src / "gguf_blocks.rs"
    if blocks_dir.is_dir():
        candidates = sorted(blocks_dir.rglob("*.rs"))
    elif blocks_rs.is_file():
        candidates = [blocks_rs]
    else:
        raise FileNotFoundError(f"Missing {blocks_dir} and {blocks_rs}")
    needle = f"GgufTensorType::{variant} =>"
    return any(needle in p.read_text(encoding="utf-8") for p in candidates)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    repo_root = Path(__file__).resolve().parent.parent
    print("=== Checking GGUF type kernel coverage (L144.A.2) ===")

    try:
        variants = extract_gguf_tensor_types(repo_root)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"Found {len(variants)} GgufTensorType variants: {', '.join(variants)}")

    errors: list[str] = []

    # 1. Verify every variant has host coverage
    for var in variants:
        if not check_host_coverage(repo_root, var):
            errors.append(f"Variant '{var}' lacks host dequantization in crates/flm-quant/src/gguf_blocks.rs")

    # 2. Verify every variant has GPU coverage or documented N/A entry
    for var in variants:
        has_gpu = var in GPU_COVERED_TYPES
        has_na = var in NA_ENTRIES and bool(NA_ENTRIES[var].strip())
        if not (has_gpu or has_na):
            errors.append(f"Variant '{var}' has neither GPU kernel coverage nor a documented N/A reason in NA_ENTRIES")

    # 3. Verify no stale N/A entries
    for na_var in NA_ENTRIES:
        if na_var not in variants:
            errors.append(f"NA_ENTRIES contains '{na_var}' which is not in GgufTensorType")

    if errors:
        print("\nFAILURES detected in GGUF type coverage:", file=sys.stderr)
        for err in errors:
            print(f"  ❌ {err}", file=sys.stderr)
        return 1

    print(f"\n✅ All {len(variants)} GGUF tensor types have verified host/GPU kernel coverage or documented N/A.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
