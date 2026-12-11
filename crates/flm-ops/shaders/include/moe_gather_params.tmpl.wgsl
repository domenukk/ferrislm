/*! ---
name: moe_gather_params
description: "Push-constant parameters and bucket buffer bindings for MoE token-bucket gather kernels."
--- */

struct GatherQmmSwigluParams {
    num_tokens: u32,
    top_k: u32,
    num_experts: u32,
    num_unique_experts: u32,
    out_features: u32,
    in_features: u32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> params: GatherQmmSwigluParams;

@group(0) @binding(1) var<storage, read_write> unique_experts: array<u32>;
@group(0) @binding(2) var<storage, read_write> bucket_offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> token_slot_indices: array<u32>;
