#!/usr/bin/env python3
"""Dump per-layer MLX golden trace and greedy generation sequence.

Extracts layer-by-layer reference vectors matching docs/design/conformance_and_benchmarks.md §9.4 and L7.8a:
- post-input_layernorm
- attention output
- post-post_attention_layernorm
- router logits and selected expert indices
- MoE output
- residual output
- final logits
- 64-token greedy generation sequence

Outputs to tests/golden/trace_edge0_8b.json and models/edge0-8b/golden_trace.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import mlx.core as mx
import mlx.nn as nn

from flm import AutoEngine
from flm.backends import io
from flm.backends.mlx._impl.bailing_hybrid import BailingSparseMoE
from flm.config import GenerationConfig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models/edge0-8b",
        help="Path to edge0-8b model directory",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello",
        help="Prompt to run trace on",
    )
    parser.add_argument(
        "--use-lora",
        action="store_true",
        help="Enable LoRA adapter if present",
    )
    parser.add_argument(
        "--use-prerouter",
        action="store_true",
        help="Enable Prerouter if present",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
        help="Number of greedy tokens to generate",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="tests/golden/trace_edge0_8b.json",
        help="Output path for golden trace JSON",
    )
    return parser.parse_args()


def dump_trace(model_dir: str, prompt: str, max_tokens: int, out_path: str, use_lora: bool = False, use_prerouter: bool = False):
    print(f"[1/4] Loading tokenizer and engine from {model_dir} (use_lora={use_lora}, use_prerouter={use_prerouter})...")
    tok = io.load_tokenizer(model_dir)
    lora_arg = None if not use_lora else ...
    prerouter_arg = None if not use_prerouter else ...
    kwargs = {}
    if not use_lora:
        kwargs["lora"] = None
    if not use_prerouter:
        kwargs["prerouter"] = None
    eng = AutoEngine.from_pretrained(name="edge0-8b", model_dir=model_dir, **kwargs)

    tokens = list(tok(prompt)["input_ids"])
    print(f"[2/4] Prompt: {prompt!r} -> {len(tokens)} tokens: {tokens}")

    # Step 1: Run layer-by-layer trace on prompt
    print("[3/4] Tracing layers forward pass...")
    inputs = mx.array(tokens)[None, :]
    model = eng.model
    bailing_model = model.model
    num_layers = len(bailing_model.layers)

    cache = model.make_cache()
    h = bailing_model.word_embeddings(inputs)

    # First MLA mask if applicable
    first_mla_idx = bailing_model.first_mla_idx
    from flm.backends.mlx._impl.bailing_hybrid import create_attention_mask
    mla_mask = create_attention_mask(h, cache[first_mla_idx])

    _clip_v = float(os.environ.get("LING_HIDDEN_CLIP", "0"))
    layers_data = []

    for li, (layer, c) in enumerate(zip(bailing_model.layers, cache)):
        mask = mla_mask if layer.is_mla else None
        
        # Last position index is -1
        h_in_pos = h[:, -1:, :]
        input_vec = [float(v) for v in h_in_pos[0, 0].tolist()]

        # 1. Input Layernorm
        h_norm = layer.input_layernorm(h)
        input_norm_vec = [float(v) for v in h_norm[:, -1:, :][0, 0].tolist()]

        # 2. Attention
        h_attn = layer.attention(h_norm, mask, c)
        attn_out_vec = [float(v) for v in h_attn[:, -1:, :][0, 0].tolist()]

        # Residual 1
        h_mid = h + h_attn

        # 3. Post Attention Layernorm
        m_in = layer.post_attention_layernorm(h_mid)
        post_norm_vec = [float(v) for v in m_in[:, -1:, :][0, 0].tolist()]

        # 4. MLP / MoE
        expert_indices = None
        expert_weights = None
        router_logits = None

        if isinstance(layer.mlp, BailingSparseMoE):
            # Compute router selection and logits
            gate_logits = layer.mlp.gate.weight @ m_in[:, -1:, :][0, 0]
            if hasattr(layer.mlp.gate, "expert_bias") and layer.mlp.gate.expert_bias is not None:
                bias = layer.mlp.gate.expert_bias
            else:
                bias = None
            
            idx, w = layer.mlp.gate(m_in[:, -1:, :])
            expert_indices = [int(i) for i in idx[0, 0].tolist()]
            expert_weights = [float(v) for v in w[0, 0].tolist()]
            router_logits = [float(v) for v in gate_logits.tolist()]

            mlp_out = layer.mlp(m_in)
        else:
            mlp_out = layer.mlp(m_in)

        mlp_out_vec = [float(v) for v in mlp_out[:, -1:, :][0, 0].tolist()]

        # Residual 2
        h = h_mid + mlp_out
        if _clip_v > 0:
            h = mx.where(mx.isnan(h), mx.zeros_like(h), mx.clip(h, -_clip_v, _clip_v))

        residual_out_vec = [float(v) for v in h[:, -1:, :][0, 0].tolist()]

        layers_data.append({
            "layer": li,
            "input": input_vec,
            "input_norm": input_norm_vec,
            "attn_out": attn_out_vec,
            "post_norm": post_norm_vec,
            "mlp_out": mlp_out_vec,
            "residual_out": residual_out_vec,
            "expert_indices": expert_indices,
            "expert_weights": expert_weights,
            "router_logits": router_logits,
        })

    # Final norm and logits
    final_norm = bailing_model.norm(h[:, -1:, :])
    if model.tie_word_embeddings:
        logits = bailing_model.word_embeddings.as_linear(final_norm)
    else:
        logits = model.lm_head(final_norm)

    mx.eval(logits)
    final_logits = [float(v) for v in logits[0, 0].tolist()]
    argmax_tok = int(logits[0, 0].argmax().item())
    print(f"   Final logits dim: {len(final_logits)}, greedy argmax token: {argmax_tok}")

    # Step 2: Greedy generation
    print(f"[4/4] Generating {max_tokens} greedy tokens...")
    eng.reset()
    greedy_tokens = eng.generate(
        tokens,
        GenerationConfig(temperature=0.0, max_new_tokens=max_tokens),
        max_new_tokens=max_tokens,
    )
    print(f"   Generated {len(greedy_tokens)} tokens: {greedy_tokens}")

    trace = {
        "prompt": prompt,
        "tokens": tokens,
        "layers": layers_data,
        "logits": final_logits,
        "greedy_tokens": greedy_tokens,
    }

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)
    print(f"Wrote golden trace to {out_file} ({out_file.stat().st_size} bytes)")

    # Also write to models/edge0-8b/golden_trace.json for flm verify default
    model_golden = Path(model_dir) / "golden_trace.json"
    try:
        shutil.copyfile(out_file, model_golden)
        print(f"Copied golden trace to default verify path: {model_golden}")
    except Exception as e:
        print(f"Note: could not copy to {model_golden}: {e}")

    return trace


def main():
    args = parse_args()
    dump_trace(
        args.model_dir,
        args.prompt,
        args.max_tokens,
        args.out,
        use_lora=args.use_lora,
        use_prerouter=args.use_prerouter,
    )


if __name__ == "__main__":
    main()
