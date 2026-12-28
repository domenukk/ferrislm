#!/usr/bin/env python3
"""Generate the tiny `dory2.json` fixture with llama.cpp.

NVIDIA publishes no PyTorch modeling code for Dory 2.0, so the reference is the `dory2` graph of
llama.cpp (PR #32766). This script writes the seeded weights of `generate.py` as an f32 GGUF and lets
`llama_logits.cpp` evaluate it.

Usage: PYTHONPATH=<llama.cpp>/gguf-py generate_dory2.py <llama_logits binary>
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import gguf
import numpy as np
from generate import PROMPT, fill

LINEAR, FULL, MLP = "linear_attention", "full_attention", "mlp"
CONFIG = dict(
    architectures=["Dory2ForCausalLM"],
    model_type="dory2",
    vocab_size=32,
    hidden_size=64,
    max_position_embeddings=512,
    tie_word_embeddings=False,
    rms_norm_eps=1e-5,
    num_hidden_layers=9,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    intermediate_size=128,
    hidden_act="relu2",
    linear_num_value_heads=4,
    linear_value_head_dim=32,
    linear_num_key_heads=2,
    linear_key_head_dim=16,
    linear_conv_kernel_dim=4,
    linear_num_householder=3,
    n_input_layers=2,
    n_recurrent_layers=4,
    n_output_layers=3,
    n_recurrent_loops=3,
    loop_conditioning_hidden_size=32,
    loop_conditioning_max_loops=4,
    loop_adapter_rank=64,
    loop_input_mixing=True,
    # Like the released model, the loop ends between a mixer and its MLP.
    layer_types=[LINEAR, MLP, LINEAR, FULL, MLP, LINEAR, MLP, LINEAR, FULL],
)
LETTERS = {LINEAR: "M", FULL: "*", MLP: "-"}


def tensors() -> dict[str, tuple[str, list[int]]]:
    """Checkpoint name to GGUF name and shape."""
    c = CONFIG
    hidden, rank = c["hidden_size"], c["loop_adapter_rank"]
    cond, householder = c["loop_conditioning_hidden_size"], c["linear_num_householder"]
    value_heads = c["linear_num_value_heads"]
    values = value_heads * c["linear_value_head_dim"]
    keys = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    conv = householder * (values + keys) + keys
    queries = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]
    out = {
        "model.embed_tokens.weight": ("token_embd.weight", [c["vocab_size"], hidden]),
        "lm_head.weight": ("output.weight", [c["vocab_size"], hidden]),
        "model.norm_f.weight": ("output_norm.weight", [hidden]),
        "model.loop_seam.entry_norm.weight": ("loop_entry_norm.weight", [hidden]),
        "model.state_update.base_alpha_raw": ("state_alpha.weight", [hidden]),
    }

    def biased(name: str, target: str, rows: int, columns: int) -> None:
        out[f"{name}.weight"] = (f"{target}.weight", [rows, columns])
        out[f"{name}.bias"] = (f"{target}.bias", [rows])

    biased("model.loop_conditioner.mlp.0", "loop_cond_up", cond, 2 * cond)
    biased("model.loop_conditioner.mlp.2", "loop_cond_down", cond, cond)
    biased("model.state_update.proj", "state_update", hidden, hidden)
    for part in ("entry_gamma", "entry_beta", "exit_gate", "input_mix"):
        biased(f"model.loop_seam.{part}", f"loop_{part}", hidden, cond)
    for i, kind in enumerate(c["layer_types"]):
        block, target = f"model.layers.{i}", f"blk.{i}"
        out[f"{block}.norm.weight"] = (f"{target}.attn_norm.weight", [hidden])
        if i >= c["n_input_layers"]:
            loop = f"{block}.loop_conditioning"
            for part in ("gamma", "beta", "gate"):
                biased(f"{loop}.{part}_head", f"{target}.loop_{part}", hidden, cond)
            biased(f"{loop}.adapter_gate", f"{target}.loop_adapter_gate", rank, cond)
            out[f"{loop}.down_proj.weight"] = (f"{target}.loop_adapter_down.weight", [rank, hidden])
            out[f"{loop}.up_proj.weight"] = (f"{target}.loop_adapter_up.weight", [hidden, rank])
        width = c["intermediate_size"]
        projections = {
            MLP: {"up": ("ffn_up", width, hidden), "down": ("ffn_down", hidden, width)},
            FULL: {
                "q": ("attn_q", queries, hidden),
                "k": ("attn_k", kv, hidden),
                "v": ("attn_v", kv, hidden),
                "o": ("attn_output", hidden, queries),
            },
            LINEAR: {
                "q": ("attn_q", keys, hidden),
                "k": ("attn_k", householder * keys, hidden),
                "v": ("attn_v", householder * values, hidden),
                "z": ("attn_gate", values, hidden),
                "a": ("ssm_alpha", value_heads, hidden),
                "b": ("ssm_beta", householder * value_heads, hidden),
                "out": ("ssm_out", hidden, values),
            },
        }[kind]
        for name, (suffix, rows, columns) in projections.items():
            out[f"{block}.mixer.{name}_proj.weight"] = (f"{target}.{suffix}.weight", [rows, columns])
        if kind == LINEAR:
            out[f"{block}.mixer.conv1d.weight"] = (f"{target}.ssm_conv1d.weight", [conv, 1, 4])
            out[f"{block}.mixer.norm.weight"] = (f"{target}.ssm_norm.weight", [values])
            out[f"{block}.mixer.dt_bias"] = (f"{target}.ssm_dt.bias", [value_heads])
            out[f"{block}.mixer.A_log"] = (f"{target}.ssm_a", [value_heads])
    return out


def write_gguf(path: pathlib.Path) -> None:
    c = CONFIG
    w = gguf.GGUFWriter(path, "dory2")
    w.add_vocab_size(c["vocab_size"])
    w.add_block_count(c["num_hidden_layers"])
    w.add_context_length(c["max_position_embeddings"])
    w.add_embedding_length(c["hidden_size"])
    w.add_feed_forward_length(c["intermediate_size"])
    w.add_head_count(c["num_attention_heads"])
    w.add_head_count_kv(c["num_key_value_heads"])
    w.add_key_length(c["head_dim"])
    w.add_value_length(c["head_dim"])
    w.add_layer_norm_rms_eps(c["rms_norm_eps"])
    w.add_input_layer_count(c["n_input_layers"])
    w.add_recurrent_layer_count(c["n_recurrent_layers"])
    w.add_output_layer_count(c["n_output_layers"])
    w.add_num_loops(c["n_recurrent_loops"])
    w.add_layer_pattern("".join(LETTERS[t] for t in c["layer_types"]))
    w.add_recurrent_kv_cache_mode("per_loop")
    w.add_loop_conditioning_hidden_size(c["loop_conditioning_hidden_size"])
    w.add_loop_conditioning_max_loops(c["loop_conditioning_max_loops"])
    w.add_loop_adapter_rank(c["loop_adapter_rank"])
    w.add_loop_input_mixing(c["loop_input_mixing"])
    w.add_ssm_conv_kernel(c["linear_conv_kernel_dim"])
    w.add_ssm_inner_size(c["linear_num_value_heads"] * c["linear_value_head_dim"])
    w.add_ssm_state_size(c["linear_key_head_dim"])
    w.add_ssm_time_step_rank(c["linear_num_value_heads"])
    w.add_ssm_group_count(c["linear_num_key_heads"])
    w.add_ssm_householder_count(c["linear_num_householder"])
    w.add_tokenizer_model("no_vocab")
    for name, (target, shape) in tensors().items():
        data = fill(name, shape)
        if name.endswith(".A_log"):
            data = -np.exp(data)
        if name.endswith(".conv1d.weight"):
            data = data.squeeze(1)
        w.add_tensor(target, np.ascontiguousarray(data, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        model = pathlib.Path(directory) / "dory2.gguf"
        write_gguf(model)
        run = subprocess.run(
            [sys.argv[1], model, *map(str, PROMPT)], check=True, stdout=subprocess.PIPE, text=True
        )
    fixture = {
        "config": CONFIG,
        "prompt": PROMPT,
        "tensors": {name: shape for name, (_, shape) in tensors().items()},
        "logits": [[round(float(v), 6) for v in line.split()] for line in run.stdout.splitlines()],
    }
    out = pathlib.Path(__file__).with_name("dory2.json")
    out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(out, max(abs(v) for row in fixture["logits"] for v in row))


if __name__ == "__main__":
    main()
