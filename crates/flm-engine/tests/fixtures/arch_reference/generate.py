#!/usr/bin/env python3
"""Generate tiny reference fixtures from the original PyTorch implementations.

Every weight is a pure function of its tensor name and element index, so the Rust tests rebuild
the same checkpoint from `tensors` alone and compare their logits with `logits`, which come from the
reference `modeling_*.py`. Rerun with:

    python3 generate.py <arch> <directory holding the model's config/modeling *.py files>
    python3 generate.py <arch> transformers.models.<module>
"""

import importlib
import json
import pathlib
import sys

import numpy as np
import torch

MASK = (1 << 64) - 1
GROUP_SIZE = 64
FNV_OFFSET, FNV_PRIME = 0xCBF29CE484222325, 0x100000001B3
PROMPT = [1, 5, 11, 7, 19, 3, 23, 2, 29, 13, 17, 31]

COMMON = dict(vocab_size=32, hidden_size=64, max_position_embeddings=512, tie_word_embeddings=False)
NANBEIGE = dict(
    COMMON,
    architectures=["NanbeigeForCausalLM"],
    model_type="nanbeige",
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    kv_channels=32,
    hidden_act="silu",
    rms_norm_eps=1e-5,
    rope_theta=120000000.0,
    num_loops=3,
    skip_loop_final_norm=False,
    loop_loss_weights=[],
)
MUSE_GLIMMER = dict(
    architectures=["MuseGlimmerForConditionalGeneration"],
    model_type="muse_glimmer",
    text_config=dict(
        COMMON,
        model_type="muse_glimmer_text",
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hidden_activation="silu",
        attention_bias=False,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        qk_scale_factor=3.87,
        output_multiplier=0.5,
        final_logit_softcapping=2.0,
        sliding_window=4,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        layer_rope_theta=[500000.0] * 3 + [0],
        rope_parameters=dict(rope_theta=500000.0, rope_type="default"),
    ),
)
NEMOTRON_H = dict(
    COMMON,
    architectures=["NemotronHForCausalLM"],
    model_type="nemotron_h",
    intermediate_size=128,
    num_hidden_layers=7,
    layers_block_type=["mamba", "moe", "mamba", "attention", "moe", "mamba", "mlp"],
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    mamba_num_heads=4,
    mamba_head_dim=32,
    ssm_state_size=16,
    n_groups=2,
    conv_kernel=4,
    use_conv_bias=True,
    layer_norm_epsilon=1e-5,
    mlp_hidden_act="relu2",
    n_routed_experts=6,
    num_experts_per_tok=3,
    n_shared_experts=1,
    moe_intermediate_size=64,
    moe_shared_expert_intermediate_size=128,
    norm_topk_prob=True,
    routed_scaling_factor=2.5,
    n_group=1,
    topk_group=1,
)
ARCHS = {
    "nanbeige": ("nanbeige", "NanbeigeConfig", "NanbeigeForCausalLM", NANBEIGE),
    "nanbeige_skip_norm": (
        "nanbeige", "NanbeigeConfig", "NanbeigeForCausalLM", dict(NANBEIGE, skip_loop_final_norm=True),
    ),
    "nanbeige_single_pass": (
        "nanbeige", "NanbeigeConfig", "NanbeigeForCausalLM", dict(NANBEIGE, num_loops=1),
    ),
    "muse_glimmer": (
        "muse_glimmer", "MuseGlimmerConfig", "MuseGlimmerForConditionalGeneration", MUSE_GLIMMER,
    ),
}
ARCHS["nemotron_h"] = ("nemotron_h", "NemotronHConfig", "NemotronHForCausalLM", NEMOTRON_H)
# Vision towers are not part of the text path under test.
SKIPPED_TENSORS = ("model.vision_",)


def fill(name: str, shape: list[int]) -> np.ndarray:
    """Weights `n / 32 - 0.25` (norm scales one higher) with `n` in 0..=15 hashed from name and index.

    The loader quantizes float checkpoints to 4 bits per weight in groups of 64. Every group holds
    both extremes, so that quantization is exact and the comparison measures the architecture only.
    """
    seed = FNV_OFFSET
    for byte in name.encode():
        seed = ((seed ^ byte) * FNV_PRIME) & MASK
    n = int(np.prod(shape))
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
    level = (z >> np.uint64(60)).astype(np.float32)
    level[::GROUP_SIZE] = 0
    level[1::GROUP_SIZE] = 15
    offset = 1.0 if "norm" in name else 0.0
    return (level / 32 - 0.25 + offset).astype(np.float32).reshape(shape)


def checkpoint_tensors(name: str, tensor: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    """Names under which released checkpoints store `tensor`, with views into it.

    `Nemotron-H` checkpoints use the `backbone` prefix and one tensor per expert, while the
    `transformers` module stacks all experts.
    """
    if "experts." in name and tensor.dim() == 3:
        head, tail = name.split("experts.")
        tail = tail.removesuffix(".weight")
        return [
            pair
            for e in range(len(tensor))
            for pair in checkpoint_tensors(f"{head}experts.{e}.{tail}.weight", tensor[e])
        ]
    if ".mixer." in name or name in ("model.embeddings.weight", "model.norm_f.weight"):
        name = name.replace("model.", "backbone.", 1)
    elif name.startswith("model.layers.") and name.endswith(".norm.weight"):
        name = name.replace("model.", "backbone.", 1)
    return [(name, tensor)]


def main() -> None:
    key, package = sys.argv[1:3]
    module, config_cls, model_cls, config = ARCHS[key]
    if (source := pathlib.Path(package)).is_dir():
        sys.path.insert(0, str(source.resolve().parent))
        package = source.name
    cfg = getattr(importlib.import_module(f"{package}.configuration_{module}"), config_cls)(**config)
    cfg._attn_implementation = "eager"
    model = getattr(importlib.import_module(f"{package}.modeling_{module}"), model_cls)(cfg)
    model = model.float().eval()
    state = dict(
        pair for item in model.state_dict().items() for pair in checkpoint_tensors(*item)
    )
    with torch.no_grad():
        for name, tensor in state.items():
            tensor.copy_(torch.from_numpy(fill(name, list(tensor.shape))))
        logits = model(torch.tensor([PROMPT]), use_cache=False).logits[0]
    fixture = {
        "config": config,
        "prompt": PROMPT,
        "tensors": {
            n: list(t.shape) for n, t in state.items() if not n.startswith(SKIPPED_TENSORS)
        },
        "logits": [[round(v, 6) for v in row] for row in logits.tolist()],
    }
    out = pathlib.Path(__file__).with_name(f"{key}.json")
    out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(out, logits.abs().max().item())


if __name__ == "__main__":
    main()
