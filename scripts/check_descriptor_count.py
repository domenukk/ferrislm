#!/usr/bin/env python3
"""Validate that no WGSL kernel binds more than 8 descriptors (docs/design/numerics_and_quant.md §6.5 & MoltenVK slot pressure)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

MAX_ALLOWED = 8
FUSED_KDA_KERNELS = {
    "crates/flm-ops/shaders/kda_decode_fused.tmpl.wgsl",
    "crates/flm-ops/shaders/kda_prologue_fused.tmpl.wgsl",
    "crates/flm-ops/shaders/kda_recurrent_rmsnorm_gated.tmpl.wgsl",
}


def _read_max_bindings_per_dispatch(root: Path) -> int:
    stream_path = root / "crates/gpu-compute/src/stream/mod.rs"
    if not stream_path.exists():
        stream_path = root / "crates/gpu-compute/src/stream.rs"
    stream_rs = stream_path.read_text(encoding="utf-8")
    m = re.search(r"pub const MAX_BINDINGS_PER_DISPATCH:\s*usize\s*=\s*([0-9]+);", stream_rs)
    return int(m.group(1)) if m else 16


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    max_fused = _read_max_bindings_per_dispatch(root)
    print(
        f"=== Checking WGSL shader descriptor counts (<= {MAX_ALLOWED} bindings, <= {max_fused} for fused KDA) ==="
    )

    wgsl_files = sorted((root / "crates").rglob("*.wgsl"))
    comment_re = re.compile(r"^\s*//")
    binding_re = re.compile(r"@binding\s*\(\s*([0-9]+)\s*\)")

    failed = False
    checked = 0

    for f in wgsl_files:
        rel = f.relative_to(root).as_posix()
        unique_bindings: set[str] = set()
        for line in f.read_text(encoding="utf-8").splitlines():
            if comment_re.match(line):
                continue
            for m in binding_re.finditer(line):
                unique_bindings.add(f"@binding({m.group(1)})")

        count = len(unique_bindings)
        checked += 1
        limit = max_fused if rel in FUSED_KDA_KERNELS else MAX_ALLOWED
        if count > limit:
            print(f"ERROR: {rel} binds {count} descriptors (maximum allowed is {limit})")
            failed = True

    if failed:
        print("=== Descriptor count check FAILED ===")
        return 1

    print(
        f"=== Descriptor count check PASSED ({checked} shaders verified <= {MAX_ALLOWED}/{max_fused} bindings) ==="
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
