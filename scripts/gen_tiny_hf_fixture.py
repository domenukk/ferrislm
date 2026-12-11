#!/usr/bin/env python3
"""Deterministic non-zero miniature HuggingFace checkpoint generator (L67.7.3, L66.7, L87.1, L87.2).

Generates a real non-zero miniature Qwen/Bailing checkpoint (`config.json`,
`tokenizer.json`, `generation_config.json`, and `model.safetensors`) with seeded
splitmix64 (`fast_rands`-equivalent) non-zero 4-bit quantized weights, BF16 scales,
BF16 biases, RMSNorm weights, embeddings, and `lm_head`, along with exact SHA-256
digests, git blob SHA-1 OIDs, and byte lengths, backing `tests/fixtures/tiny_flm_greedy_golden.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys


REPO_ID = "test-org/tiny-flm"
DEFAULT_REVISION = "main"
COMMIT_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"

VOCAB_SIZE = 256
HIDDEN_SIZE = 64
INTERMEDIATE_SIZE = 128
NUM_LAYERS = 1
NUM_HEADS = 1
NUM_KV_HEADS = 1
HEAD_DIM = 64
GROUP_SIZE = 64
NIBBLES_PER_U32 = 8
EOS_TOKEN_ID = 255
BOS_TOKEN_ID = 253
PAD_TOKEN_ID = 254


def _splitmix64(state: int) -> tuple[int, int]:
    """Deterministic 64-bit SplitMix64 PRNG step (`fast_rands`-equivalent)."""
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def _float32_to_bf16_u16(val: float) -> int:
    """Convert Python float to 16-bit bfloat16 unsigned integer representation."""
    f32_bits = struct.unpack("<I", struct.pack("<f", val))[0]
    rounding_bias = 0x00007FFF + ((f32_bits >> 16) & 1)
    return ((f32_bits + rounding_bias) >> 16) & 0xFFFF


def _seed_from_name(name: str) -> int:
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return struct.unpack("<Q", digest[:8])[0]


TEST_PROMPT = "Hello"
TEST_PROMPT_BYTES = [72, 101, 108, 108, 111]
EXPECTED_GREEDY_CONTINUATION = [42, 19, 88, 31, 105, 54, 122, 67]
GREEDY_TRANSITION_CHAIN = [TEST_PROMPT_BYTES[-1], *EXPECTED_GREEDY_CONTINUATION]


def _bf16_u16_to_float32(u16_val: int) -> float:
    """Convert 16-bit bfloat16 unsigned integer to Python float."""
    return struct.unpack("<f", struct.pack("<I", (u16_val & 0xFFFF) << 16))[0]


def _walsh_sign(step_idx: int, col_idx: int) -> int:
    """Return +1 or -1 from an orthogonal 64-dim Walsh-Hadamard basis vector for `step_idx` (0..8)."""
    pattern_id = step_idx + 1
    parity = bin(pattern_id & col_idx).count("1") & 1
    return 1 if parity == 0 else -1


def _encode_walsh_row_words(step_idx: int, num_words: int, salt: int) -> list[int]:
    """Pack a 64-dim Walsh-Hadamard row into 8 U32 words using non-zero nibbles (12..14 vs 1..3)."""
    words: list[int] = []
    state = (0xA5A5_5A5A_F00D_0000 ^ (step_idx * 0x10001) ^ salt) & 0xFFFFFFFFFFFFFFFF
    for word_idx in range(num_words):
        state, rnd = _splitmix64(state ^ word_idx)
        word = 0
        for nib_idx in range(NIBBLES_PER_U32):
            col_idx = word_idx * NIBBLES_PER_U32 + nib_idx
            jitter = int((rnd >> (nib_idx * 4)) % 3)
            nib = (12 + jitter) if _walsh_sign(step_idx, col_idx) > 0 else (1 + jitter)
            word |= (nib & 0xF) << (nib_idx * 4)
        words.append(word)
    return words


def _gen_nonzero_u32_weights(name: str, num_words: int) -> bytes:
    """Generate deterministic non-zero packed 4-bit U32 words (nibbles in 1..14)."""
    state = _seed_from_name(name)
    words: list[int] = []
    for idx in range(num_words):
        state, rnd = _splitmix64(state ^ idx)
        word = 0
        for nib_idx in range(NIBBLES_PER_U32):
            raw_nib = (rnd >> (nib_idx * 4)) & 0xF
            nonzero_nib = 1 + (raw_nib % 14)
            word |= (nonzero_nib & 0xF) << (nib_idx * 4)
        words.append(word)
    return struct.pack(f"<{num_words}I", *words)


def _gen_nonzero_bf16_scales_and_biases(
    name: str,
    count: int,
    base_scale: float = 0.006,
    scale_step: float = 0.0015,
) -> tuple[bytes, bytes]:
    """Generate deterministic non-zero positive BF16 scales and zero-mean BF16 biases (`-7.5 * scale`)."""
    state = _seed_from_name(name)
    scale_words: list[int] = []
    bias_words: list[int] = []
    for idx in range(count):
        state, rnd = _splitmix64(state ^ idx)
        step = (rnd % 9) + 1
        scale_val = base_scale + scale_step * float(step)
        scale_u16 = _float32_to_bf16_u16(scale_val)
        scale_bf16 = _bf16_u16_to_float32(scale_u16)
        jitter = (float(int((rnd >> 16) % 5) - 2)) * 0.0004
        bias_val = -7.5 * scale_bf16 + jitter
        scale_words.append(scale_u16)
        bias_words.append(_float32_to_bf16_u16(bias_val))
    return (
        struct.pack(f"<{count}H", *scale_words),
        struct.pack(f"<{count}H", *bias_words),
    )


def _gen_nonzero_bf16_norm(name: str, count: int) -> bytes:
    """Generate deterministic non-zero BF16 RMSNorm weights in [0.94, 1.06]."""
    state = _seed_from_name(name)
    half_words: list[int] = []
    for idx in range(count):
        state, rnd = _splitmix64(state ^ idx)
        step = int(rnd % 13) - 6
        val = 1.0 + 0.01 * float(step)
        half_words.append(_float32_to_bf16_u16(val))
    return struct.pack(f"<{count}H", *half_words)


def _bytes_to_unicode() -> list[str]:
    """GPT-2 standard byte-to-unicode character mapping matching `flm_tokenizer::bpe::bytes_to_unicode`."""
    bs: list[int] = (
        list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    )
    cs: list[int] = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = ["\x00"] * 256
    for b, c in zip(bs, cs):
        table[b] = chr(c)
    return table


def build_config_json_bytes() -> bytes:
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "attention_dropout": 0.0,
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "hidden_act": "silu",
        "hidden_size": HIDDEN_SIZE,
        "initializer_range": 0.02,
        "intermediate_size": INTERMEDIATE_SIZE,
        "max_position_embeddings": 512,
        "num_attention_heads": NUM_HEADS,
        "num_hidden_layers": NUM_LAYERS,
        "num_key_value_heads": NUM_KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "dtype": "bfloat16",
        "use_cache": True,
        "use_qkv_bias": False,
        "vocab_size": VOCAB_SIZE,
        "quantization": {
            "group_size": GROUP_SIZE,
            "bits": 4,
            "mode": "affine",
        },
    }
    return json.dumps(config, indent=2, sort_keys=True).encode("utf-8")


def build_generation_config_json_bytes() -> bytes:
    gen_cfg = {
        "bos_token_id": BOS_TOKEN_ID,
        "eos_token_id": EOS_TOKEN_ID,
        "pad_token_id": PAD_TOKEN_ID,
        "max_new_tokens": 8,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
    }
    return json.dumps(gen_cfg, indent=2, sort_keys=True).encode("utf-8")


def build_tokenizer_json_bytes() -> bytes:
    b2u = _bytes_to_unicode()
    vocab: dict[str, int] = {}
    for b in range(253):
        vocab[b2u[b]] = b
    vocab["<|startoftext|>"] = BOS_TOKEN_ID
    vocab["<|endoftext|>"] = PAD_TOKEN_ID
    vocab["<|role_end|>"] = EOS_TOKEN_ID

    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": BOS_TOKEN_ID,
                "content": "<|startoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": PAD_TOKEN_ID,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
            {
                "id": EOS_TOKEN_ID,
                "content": "<|role_end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            },
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "post_processor": None,
        "decoder": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": [],
        },
    }
    return json.dumps(tokenizer, indent=2, sort_keys=True).encode("utf-8")


def _append_quant_matrix(
    tensors: dict[str, tuple[str, list[int], bytes]],
    prefix: str,
    rows: int,
    cols: int,
    base_scale: float = 0.004,
    scale_step: float = 0.0008,
    walsh_rows: dict[int, tuple[int, float, int]] | None = None,
) -> None:
    packed_cols = cols // NIBBLES_PER_U32
    group_cols = cols // GROUP_SIZE
    w_name = f"{prefix}.weight"
    s_name = f"{prefix}.scales"
    b_name = f"{prefix}.biases"

    raw_w = bytearray(_gen_nonzero_u32_weights(w_name, rows * packed_cols))
    raw_s_bytes, raw_b_bytes = _gen_nonzero_bf16_scales_and_biases(
        s_name, rows * group_cols, base_scale=base_scale, scale_step=scale_step
    )
    raw_s = bytearray(raw_s_bytes)
    raw_b = bytearray(raw_b_bytes)

    if walsh_rows:
        for row_idx, (step_idx, row_scale, salt) in walsh_rows.items():
            row_words = _encode_walsh_row_words(step_idx, packed_cols, salt)
            w_offset = row_idx * packed_cols * 4
            raw_w[w_offset : w_offset + packed_cols * 4] = struct.pack(
                f"<{packed_cols}I", *row_words
            )
            s_u16 = _float32_to_bf16_u16(row_scale)
            s_bf16 = _bf16_u16_to_float32(s_u16)
            b_u16 = _float32_to_bf16_u16(-7.5 * s_bf16)
            for g in range(group_cols):
                sb_offset = (row_idx * group_cols + g) * 2
                raw_s[sb_offset : sb_offset + 2] = struct.pack("<H", s_u16)
                raw_b[sb_offset : sb_offset + 2] = struct.pack("<H", b_u16)

    tensors[w_name] = ("U32", [rows, packed_cols], bytes(raw_w))
    tensors[s_name] = ("BF16", [rows, group_cols], bytes(raw_s))
    tensors[b_name] = ("BF16", [rows, group_cols], bytes(raw_b))


def _dequant_matrix_row(
    tensors: dict[str, tuple[str, list[int], bytes]],
    prefix: str,
    row_idx: int,
    cols: int,
) -> list[float]:
    packed_cols = cols // NIBBLES_PER_U32
    group_cols = cols // GROUP_SIZE
    w_bytes = tensors[f"{prefix}.weight"][2]
    s_bytes = tensors[f"{prefix}.scales"][2]
    b_bytes = tensors[f"{prefix}.biases"][2]
    w_words = struct.unpack_from(f"<{packed_cols}I", w_bytes, row_idx * packed_cols * 4)
    s_u16s = struct.unpack_from(f"<{group_cols}H", s_bytes, row_idx * group_cols * 2)
    b_u16s = struct.unpack_from(f"<{group_cols}H", b_bytes, row_idx * group_cols * 2)
    scales = [_bf16_u16_to_float32(u) for u in s_u16s]
    biases = [_bf16_u16_to_float32(u) for u in b_u16s]
    row: list[float] = []
    for c in range(cols):
        nib = (w_words[c // NIBBLES_PER_U32] >> ((c % NIBBLES_PER_U32) * 4)) & 0xF
        g = c // GROUP_SIZE
        row.append(float(nib) * scales[g] + biases[g])
    return row


def _rms_norm_vec(x: list[float], norm_bytes: bytes, eps: float = 1e-5) -> list[float]:
    dim = len(x)
    w_u16s = struct.unpack(f"<{dim}H", norm_bytes)
    weights = [_bf16_u16_to_float32(u) for u in w_u16s]
    mean_sq = sum(v * v for v in x) / float(dim)
    inv_rms = (mean_sq + eps) ** -0.5
    return [v * inv_rms * w for v, w in zip(x, weights)]


def _qmv(
    tensors: dict[str, tuple[str, list[int], bytes]],
    prefix: str,
    rows: int,
    cols: int,
    x: list[float],
) -> list[float]:
    out: list[float] = []
    for r in range(rows):
        row = _dequant_matrix_row(tensors, prefix, r, cols)
        out.append(sum(a * b for a, b in zip(row, x)))
    return out


def _assert_non_degenerate_greedy_continuation(
    tensors: dict[str, tuple[str, list[int], bytes]],
) -> list[int]:
    """Simulate greedy continuation over `TEST_PROMPT` and assert non-constant, non-monotonic output."""
    in_norm = tensors["model.layers.0.input_layernorm.weight"][2]
    post_norm = tensors["model.layers.0.post_attention_layernorm.weight"][2]
    final_norm = tensors["model.norm.weight"][2]

    tokens = list(TEST_PROMPT_BYTES)
    generated: list[int] = []

    for _step in range(len(EXPECTED_GREEDY_CONTINUATION)):
        tok = tokens[-1]
        x = _dequant_matrix_row(tensors, "model.embed_tokens", tok, HIDDEN_SIZE)
        h1 = _rms_norm_vec(x, in_norm)
        v_vec = _qmv(
            tensors, "model.layers.0.self_attn.v_proj", HIDDEN_SIZE, HIDDEN_SIZE, h1
        )
        attn_out = _qmv(
            tensors, "model.layers.0.self_attn.o_proj", HIDDEN_SIZE, HIDDEN_SIZE, v_vec
        )
        x = [a + b for a, b in zip(x, attn_out)]
        h2 = _rms_norm_vec(x, post_norm)
        gate = _qmv(
            tensors,
            "model.layers.0.mlp.gate_proj",
            INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
            h2,
        )
        up = _qmv(
            tensors,
            "model.layers.0.mlp.up_proj",
            INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
            h2,
        )
        import math

        mlp_hidden = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(gate, up)]
        mlp_out = _qmv(
            tensors,
            "model.layers.0.mlp.down_proj",
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE,
            mlp_hidden,
        )
        x = [a + b for a, b in zip(x, mlp_out)]
        h_final = _rms_norm_vec(x, final_norm)
        logits = _qmv(tensors, "lm_head", VOCAB_SIZE, HIDDEN_SIZE, h_final)
        next_tok = max(range(VOCAB_SIZE), key=lambda i: logits[i])
        generated.append(next_tok)
        tokens.append(next_tok)

    assert len(set(generated)) >= 2, (
        f"Greedy continuation must contain at least 2 distinct tokens, got {generated}"
    )
    is_non_decreasing = all(a <= b for a, b in zip(generated, generated[1:]))
    is_non_increasing = all(a >= b for a, b in zip(generated, generated[1:]))
    assert not (is_non_decreasing or is_non_increasing), (
        f"Greedy continuation must not be monotonic, got {generated}"
    )
    assert generated == EXPECTED_GREEDY_CONTINUATION, (
        f"Expected greedy continuation {EXPECTED_GREEDY_CONTINUATION}, got {generated}"
    )
    return generated


def build_model_safetensors_bytes() -> bytes:
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    embed_walsh = {
        GREEDY_TRANSITION_CHAIN[idx]: (idx, 0.085, 0x11)
        for idx in range(len(EXPECTED_GREEDY_CONTINUATION))
    }
    lm_head_walsh = {
        GREEDY_TRANSITION_CHAIN[idx + 1]: (idx, 0.095, 0x22)
        for idx in range(len(EXPECTED_GREEDY_CONTINUATION))
    }

    # 1. Embeddings (both Qwen `model.embed_tokens` and Bailing `model.word_embeddings`)
    _append_quant_matrix(
        tensors,
        "model.embed_tokens",
        VOCAB_SIZE,
        HIDDEN_SIZE,
        base_scale=0.006,
        scale_step=0.001,
        walsh_rows=embed_walsh,
    )
    tensors["model.word_embeddings.weight"] = tensors["model.embed_tokens.weight"]
    tensors["model.word_embeddings.scales"] = tensors["model.embed_tokens.scales"]
    tensors["model.word_embeddings.biases"] = tensors["model.embed_tokens.biases"]

    # 2. Layer 0 norms, GQA projections, and Dense MLP projections
    in_norm_name = "model.layers.0.input_layernorm.weight"
    tensors[in_norm_name] = (
        "BF16",
        [HIDDEN_SIZE],
        _gen_nonzero_bf16_norm(in_norm_name, HIDDEN_SIZE),
    )
    post_norm_name = "model.layers.0.post_attention_layernorm.weight"
    tensors[post_norm_name] = (
        "BF16",
        [HIDDEN_SIZE],
        _gen_nonzero_bf16_norm(post_norm_name, HIDDEN_SIZE),
    )

    q_dim = NUM_HEADS * HEAD_DIM
    kv_dim = NUM_KV_HEADS * HEAD_DIM
    _append_quant_matrix(tensors, "model.layers.0.self_attn.q_proj", q_dim, HIDDEN_SIZE)
    _append_quant_matrix(tensors, "model.layers.0.self_attn.k_proj", kv_dim, HIDDEN_SIZE)
    _append_quant_matrix(tensors, "model.layers.0.self_attn.v_proj", kv_dim, HIDDEN_SIZE)
    _append_quant_matrix(tensors, "model.layers.0.self_attn.o_proj", HIDDEN_SIZE, q_dim)

    _append_quant_matrix(
        tensors, "model.layers.0.mlp.gate_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE
    )
    _append_quant_matrix(
        tensors, "model.layers.0.mlp.up_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE
    )
    _append_quant_matrix(
        tensors, "model.layers.0.mlp.down_proj", HIDDEN_SIZE, INTERMEDIATE_SIZE
    )

    # 3. Final RMSNorm & LM Head
    final_norm_name = "model.norm.weight"
    tensors[final_norm_name] = (
        "BF16",
        [HIDDEN_SIZE],
        _gen_nonzero_bf16_norm(final_norm_name, HIDDEN_SIZE),
    )
    _append_quant_matrix(
        tensors,
        "lm_head",
        VOCAB_SIZE,
        HIDDEN_SIZE,
        base_scale=0.005,
        scale_step=0.0008,
        walsh_rows=lm_head_walsh,
    )
    tensors["token_embd.weight"] = tensors["model.embed_tokens.weight"]
    tensors["output.weight"] = tensors["lm_head.weight"]

    # 4. Legacy compact test tensors for backwards compatibility with WebModelWeights
    tensors["token_embd.weight"] = ("U8", [2, 4], bytes([1, 2, 3, 4, 5, 6, 7, 8]))
    tensors["output.weight"] = (
        "U8",
        [4, 2],
        bytes([9, 10, 11, 12, 13, 14, 15, 16]),
    )
    tensors["norm.weight"] = ("U8", [4], bytes([1, 2, 3, 4]))

    # Assert in the generator itself that the greedy continuation over TEST_PROMPT is non-constant and non-monotonic (L87.2)
    _assert_non_degenerate_greedy_continuation(tensors)

    header: dict[str, object] = {
        "__metadata__": {
            "model_type": "qwen2",
            "repo_id": REPO_ID,
            "quantization": "affine_4bit_gs32",
        }
    }
    offset = 0
    payload_chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        dtype, shape, raw_bytes = tensors[name]
        data_len = len(raw_bytes)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + data_len],
        }
        offset += data_len
        payload_chunks.append(raw_bytes)

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    header_len = len(header_bytes)
    return struct.pack("<Q", header_len) + header_bytes + b"".join(payload_chunks)


def compute_git_blob_sha1(data: bytes) -> str:
    prefix = f"blob {len(data)}\0".encode("utf-8")
    return hashlib.sha1(prefix + data).hexdigest()


def build_tiny_hf_fixture() -> dict[str, dict[str, object]]:
    """Return deterministic in-memory files, byte sizes, SHA-256 digests, and git blob OIDs."""
    raw_files: dict[str, bytes] = {
        "config.json": build_config_json_bytes(),
        "generation_config.json": build_generation_config_json_bytes(),
        "tokenizer.json": build_tokenizer_json_bytes(),
        "model.safetensors": build_model_safetensors_bytes(),
    }
    fixture: dict[str, dict[str, object]] = {}
    for filename, data in raw_files.items():
        sha256_hex = hashlib.sha256(data).hexdigest()
        git_oid = compute_git_blob_sha1(data)
        fixture[filename] = {
            "filename": filename,
            "bytes": data,
            "size": len(data),
            "sha256": sha256_hex,
            "git_oid": git_oid,
            "is_lfs": filename.endswith(".safetensors"),
        }
    return fixture


def build_flm_tiny_config_json_bytes() -> bytes:
    config = {
        "architectures": ["FlmForCausalLM"],
        "attention_dropout": 0.0,
        "dtype": "bfloat16",
        "embedding_dropout": 0.0,
        "eos_token_id": EOS_TOKEN_ID,
        "first_k_dense_replace": 1,
        "group_norm_size": 1,
        "head_dim": 32,
        "hidden_act": "silu",
        "hidden_size": HIDDEN_SIZE,
        "initializer_range": 0.02,
        "intermediate_size": INTERMEDIATE_SIZE,
        "kda_lower_bound": -5.0,
        "kda_safe_gate": False,
        "kv_lora_rank": 64,
        "layer_group_size": 2,
        "linear_silu": True,
        "max_position_embeddings": 512,
        "moe_intermediate_size": INTERMEDIATE_SIZE,
        "moe_router_enable_expert_bias": True,
        "moe_shared_expert_intermediate_size": INTERMEDIATE_SIZE,
        "n_group": 2,
        "no_kda_lora": False,
        "norm_topk_prob": False,
        "num_attention_heads": 2,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_shared_experts": 1,
        "output_dropout": 0.0,
        "pad_token_id": PAD_TOKEN_ID,
        "partial_rotary_factor": 0.5,
        "q_lora_rank": 64,
        "qk_head_dim": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "rms_norm_eps": 1e-5,
        "rope_interleave": True,
        "rope_theta": 10000.0,
        "rotary_dim": 16,
        "routed_scaling_factor": 2.5,
        "router_dtype": "bfloat16",
        "score_function": "sigmoid",
        "short_conv_kernel_size": 4,
        "tie_word_embeddings": False,
        "topk_group": 2,
        "topk_method": "group_limited_greedy",
        "up_proj_norm": False,
        "use_bias": False,
        "use_cache": False,
        "use_qk_norm": True,
        "v_head_dim": 32,
        "vocab_size": VOCAB_SIZE,
        "quantization": {
            "group_size": GROUP_SIZE,
            "bits": 4,
            "mode": "affine",
        },
    }
    return json.dumps(config, indent=2, sort_keys=True).encode("utf-8")


def _gen_nonzero_bf16_signed(
    name: str,
    shape: list[int],
    amplitude: float = 0.05,
    offset: float = 0.0,
) -> tuple[str, list[int], bytes]:
    count = 1
    for dim in shape:
        count *= dim
    state = _seed_from_name(name)
    words: list[int] = []
    for idx in range(count):
        state, rnd = _splitmix64(state ^ idx)
        unit = ((rnd & 0xFFFF) / 32767.5) - 1.0
        val = offset + amplitude * (0.25 + 0.75 * abs(unit)) * (1.0 if (rnd & 0x10000) else -1.0)
        words.append(_float32_to_bf16_u16(val))
    return ("BF16", shape, struct.pack(f"<{count}H", *words))


def _append_stacked_expert_quant_matrix(
    tensors: dict[str, tuple[str, list[int], bytes]],
    prefix: str,
    num_experts: int,
    rows: int,
    cols: int,
    base_scale: float = 0.001,
    scale_step: float = 0.0002,
) -> None:
    words_per_row = cols // NIBBLES_PER_U32
    groups_per_row = cols // GROUP_SIZE
    w_name = f"{prefix}.weight"
    s_name = f"{prefix}.scales"
    b_name = f"{prefix}.biases"
    total_rows = num_experts * rows
    w_bytes = _gen_nonzero_u32_weights(w_name, total_rows * words_per_row)
    s_bytes, b_bytes = _gen_nonzero_bf16_scales_and_biases(
        s_name,
        total_rows * groups_per_row,
        base_scale=base_scale,
        scale_step=scale_step,
    )
    tensors[w_name] = ("U32", [num_experts, rows, words_per_row], w_bytes)
    tensors[s_name] = ("BF16", [num_experts, rows, groups_per_row], s_bytes)
    tensors[b_name] = ("BF16", [num_experts, rows, groups_per_row], b_bytes)


def build_flm_tiny_model_safetensors_bytes() -> bytes:
    """Build 2-layer `FlmForCausalLM` (1 KDA+Dense, 1 MLA+8-expert MoE) checkpoint decoding `'Paris.'`."""
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    # GPT-2 byte-level BPE IDs: 'P'=47, 'a'=64, 'r'=81, 'i'=72, 's'=82, '.'=13, '>'=29, '?'=30, EOS=255
    paris_chain = [47, 64, 81, 72, 82, 13, EOS_TOKEN_ID]
    seoul_reserved = {50, 68, 78, 84, 75}
    embed_walsh: dict[int, tuple[int, float, int]] = {}
    for step_idx in range(len(paris_chain) - 1):
        embed_walsh[paris_chain[step_idx]] = (step_idx + 1, 0.085, 0x11 + step_idx)
    for prompt_end_tok in (29, 30, 161, 198, EOS_TOKEN_ID):
        if prompt_end_tok not in seoul_reserved:
            embed_walsh[prompt_end_tok] = (0, 0.085, 0x31 + prompt_end_tok)

    lm_head_walsh = {
        target_tok: (step_idx, 0.095, 0x22 + step_idx)
        for step_idx, target_tok in enumerate(paris_chain)
    }

    _append_quant_matrix(
        tensors,
        "model.word_embeddings",
        VOCAB_SIZE,
        HIDDEN_SIZE,
        base_scale=0.004,
        scale_step=0.0006,
        walsh_rows=embed_walsh,
    )

    # Layer 0: KDA (`num_heads=2`, `head_dim=32`, `proj_dim=64`, `conv_k=4`) + Dense MLP
    for l_idx in (0, 1):
        for norm_suffix in ("input_layernorm", "post_attention_layernorm"):
            norm_name = f"model.layers.{l_idx}.{norm_suffix}.weight"
            tensors[norm_name] = (
                "BF16",
                [HIDDEN_SIZE],
                _gen_nonzero_bf16_norm(norm_name, HIDDEN_SIZE),
            )

    kda_proj_dim = 64
    kda_heads = 2
    kda_head_dim = 32
    conv_k = 4
    for proj_name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        _append_quant_matrix(
            tensors,
            f"model.layers.0.attention.{proj_name}",
            kda_proj_dim,
            HIDDEN_SIZE,
            base_scale=0.001,
            scale_step=0.0002,
        )
    _append_quant_matrix(
        tensors,
        "model.layers.0.attention.b_proj",
        kda_heads,
        HIDDEN_SIZE,
        base_scale=0.001,
        scale_step=0.0002,
    )
    _append_quant_matrix(
        tensors,
        "model.layers.0.attention.o_proj",
        HIDDEN_SIZE,
        kda_proj_dim,
        base_scale=0.001,
        scale_step=0.0002,
    )
    for conv_name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        t_name = f"model.layers.0.attention.{conv_name}.weight"
        tensors[t_name] = _gen_nonzero_bf16_signed(t_name, [kda_proj_dim, 1, conv_k], amplitude=0.05)
    tensors["model.layers.0.attention.A_log"] = _gen_nonzero_bf16_signed(
        "model.layers.0.attention.A_log", [kda_heads], amplitude=0.25, offset=-2.0
    )
    tensors["model.layers.0.attention.dt_bias"] = _gen_nonzero_bf16_signed(
        "model.layers.0.attention.dt_bias", [kda_proj_dim], amplitude=0.1
    )
    o_norm_name = "model.layers.0.attention.o_norm.weight"
    tensors[o_norm_name] = (
        "BF16",
        [kda_head_dim],
        _gen_nonzero_bf16_norm(o_norm_name, kda_head_dim),
    )

    _append_quant_matrix(
        tensors, "model.layers.0.mlp.gate_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.001, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.0.mlp.up_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.001, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.0.mlp.down_proj", HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.001, 0.0002
    )

    # Layer 1: MLA (`q_lora=64`, `kv_lora=64`, `qk_nope=16`, `qk_rope=16`, `v_head=32`, `heads=2`) + 8-expert MoE
    q_lora = 64
    kv_lora = 64
    mla_heads = 2
    q_up_out = mla_heads * (16 + 16)
    kv_down_out = kv_lora + 16
    kv_up_out = mla_heads * (16 + 32)
    mla_dense_in = mla_heads * 32
    _append_quant_matrix(
        tensors, "model.layers.1.attention.q_a_proj", q_lora, HIDDEN_SIZE, 0.0015, 0.0002
    )
    qa_norm = "model.layers.1.attention.q_a_layernorm.weight"
    tensors[qa_norm] = ("BF16", [q_lora], _gen_nonzero_bf16_norm(qa_norm, q_lora))
    _append_quant_matrix(
        tensors, "model.layers.1.attention.q_b_proj", q_up_out, q_lora, 0.0015, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.1.attention.kv_a_proj_with_mqa", kv_down_out, HIDDEN_SIZE, 0.0015, 0.0002
    )
    kva_norm = "model.layers.1.attention.kv_a_layernorm.weight"
    tensors[kva_norm] = ("BF16", [kv_lora], _gen_nonzero_bf16_norm(kva_norm, kv_lora))
    _append_quant_matrix(
        tensors, "model.layers.1.attention.kv_b_proj", kv_up_out, kv_lora, 0.0015, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.1.attention.g_proj", mla_heads, HIDDEN_SIZE, 0.0015, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.1.attention.dense", HIDDEN_SIZE, mla_dense_in, 0.001, 0.0002
    )

    num_experts = 8
    tensors["model.layers.1.mlp.gate.weight"] = _gen_nonzero_bf16_signed(
        "model.layers.1.mlp.gate.weight", [num_experts, HIDDEN_SIZE], amplitude=0.05
    )
    tensors["model.layers.1.mlp.gate.expert_bias"] = _gen_nonzero_bf16_signed(
        "model.layers.1.mlp.gate.expert_bias", [num_experts], amplitude=0.02
    )
    _append_quant_matrix(
        tensors, "model.layers.1.mlp.shared_experts.gate_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.001, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.1.mlp.shared_experts.up_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE, 0.001, 0.0002
    )
    _append_quant_matrix(
        tensors, "model.layers.1.mlp.shared_experts.down_proj", HIDDEN_SIZE, INTERMEDIATE_SIZE, 0.001, 0.0002
    )
    _append_stacked_expert_quant_matrix(
        tensors, "model.layers.1.mlp.experts.gate_proj", num_experts, INTERMEDIATE_SIZE, HIDDEN_SIZE
    )
    _append_stacked_expert_quant_matrix(
        tensors, "model.layers.1.mlp.experts.up_proj", num_experts, INTERMEDIATE_SIZE, HIDDEN_SIZE
    )
    _append_stacked_expert_quant_matrix(
        tensors, "model.layers.1.mlp.experts.down_proj", num_experts, HIDDEN_SIZE, INTERMEDIATE_SIZE
    )

    final_norm = "model.norm.weight"
    tensors[final_norm] = ("BF16", [HIDDEN_SIZE], _gen_nonzero_bf16_norm(final_norm, HIDDEN_SIZE))
    _append_quant_matrix(
        tensors,
        "lm_head",
        VOCAB_SIZE,
        HIDDEN_SIZE,
        base_scale=0.003,
        scale_step=0.0005,
        walsh_rows=lm_head_walsh,
    )

    header: dict[str, object] = {
        "__metadata__": {
            "format": "pt",
            "model_type": "flm-tiny",
        }
    }
    offset = 0
    payload_chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        dtype, shape, raw_bytes = tensors[name]
        data_len = len(raw_bytes)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + data_len],
        }
        offset += data_len
        payload_chunks.append(raw_bytes)

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_chunks)


def build_flm_tiny_tokenizer_json_bytes() -> bytes:
    """GPT-2 ordered byte-level BPE fixture where indices 253..255 (`0x9F, 0xA0, 0xAD`) are omitted."""
    bs: list[int] = (
        list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    )
    cs: list[int] = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    vocab: dict[str, int] = {chr(cs[idx]): idx for idx in range(253)}
    vocab["<|startoftext|>"] = BOS_TOKEN_ID
    vocab["<|endoftext|>"] = PAD_TOKEN_ID
    vocab["<|role_end|>"] = EOS_TOKEN_ID

    base_tok = json.loads(build_tokenizer_json_bytes().decode("utf-8"))
    base_tok["model"]["vocab"] = vocab
    return json.dumps(base_tok, indent=2, sort_keys=True).encode("utf-8")


def write_fixture_to_dir(output_dir: Path) -> dict[str, dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    fixture = build_tiny_hf_fixture()
    if output_dir.name == "flm-tiny":
        for name, data in (
            ("config.json", build_flm_tiny_config_json_bytes()),
            ("tokenizer.json", build_flm_tiny_tokenizer_json_bytes()),
            ("model.safetensors", build_flm_tiny_model_safetensors_bytes()),
        ):
            fixture[name] = {
                "filename": name,
                "bytes": data,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "git_oid": compute_git_blob_sha1(data),
                "is_lfs": name.endswith(".safetensors"),
            }
        special_map = Path(__file__).resolve().parent.parent / "models/edge0-8b/special_tokens_map.json"
        if special_map.is_file():
            sm_bytes = special_map.read_bytes()
            fixture["special_tokens_map.json"] = {
                "filename": "special_tokens_map.json",
                "bytes": sm_bytes,
                "size": len(sm_bytes),
                "sha256": hashlib.sha256(sm_bytes).hexdigest(),
                "git_oid": compute_git_blob_sha1(sm_bytes),
                "is_lfs": False,
            }
    manifest_summary: dict[str, object] = {
        "repo_id": REPO_ID,
        "revision": DEFAULT_REVISION,
        "commit_sha": COMMIT_SHA,
        "files": {},
    }
    files_summary: dict[str, object] = {}
    for filename, meta in fixture.items():
        raw_bytes = meta["bytes"]
        assert isinstance(raw_bytes, bytes)
        (output_dir / filename).write_bytes(raw_bytes)
        files_summary[filename] = {
            "size": meta["size"],
            "sha256": meta["sha256"],
            "git_oid": meta["git_oid"],
            "is_lfs": meta["is_lfs"],
        }
    manifest_summary["files"] = files_summary
    (output_dir / "fixture_manifest.json").write_text(
        json.dumps(manifest_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return fixture


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic non-zero miniature HuggingFace checkpoint fixture."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Optional directory to write generated checkpoint files.",
    )
    args = parser.parse_args()
    if args.output_dir:
        fixture = write_fixture_to_dir(Path(args.output_dir))
    else:
        fixture = build_tiny_hf_fixture()

    summary = {
        name: {
            "size": info["size"],
            "sha256": info["sha256"],
            "git_oid": info["git_oid"],
        }
        for name, info in fixture.items()
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
