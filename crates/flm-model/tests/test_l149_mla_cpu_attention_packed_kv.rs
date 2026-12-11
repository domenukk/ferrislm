// verification-level: V5
//! `L149.A.3`: CPU MLA attention and the CPU context shift must read a host KV cache stored in
//! packed `Bf16`/`Fp8E4m3`.
//!
//! Every engine policy asks for `Bf16` host KV (`flm_common::policy` → `SessionState::for_model_with_policy`),
//! so the CPU attention paths (`MlaAttention::forward` / `forward_batch`, reached through
//! `flm-engine` layer-range execution and speculative verification) and the CPU context shift see
//! packed entries. Each packed scenario must match its `F32` run within the storage format's
//! rounding error: freshly appended entries, sealed pages read through a `CoW` fork, and rotary
//! keys re-rotated by a context shift.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::KvPrecision;
use flm_model::modules::{
    gqa::cache::KeyRope,
    linear::QuantLinear,
    mla::{MlaAttention, MlaKvCache, MlaProjections, PAGE_TOKENS},
    norm::RmsNorm,
};
use flm_ops::kernels::rope::{RopeLayout, compute_inv_freq_standard};
use flm_testkit::tolerance::rel_l2;

const HIDDEN: usize = 128;
const HEADS: usize = 4;
const Q_RANK: usize = 64;
const KV_RANK: usize = 64;
const QK_NOPE_DIM: usize = 16;
const QK_ROPE_DIM: usize = 16;
const V_HEAD_DIM: usize = 32;
const QUANT_GROUP: usize = 64;
const PACKED_U4_PER_WORD: usize = 8;
const WEIGHT_SCALE: f32 = 0.02;
const WEIGHT_BIAS: f32 = 0.01;
const ROPE_THETA: f64 = 10_000.0;
const SEED: u64 = 149_003;
/// Keep the top 16 bits of a `u64` draw.
const U64_TO_U16_SHIFT: u32 = 48;
/// Shift unit-interval inputs to `[-0.5, 0.5]`.
const INPUT_CENTER: f32 = 0.5;
/// Decode steps after the short prefill: the defect shows on the first attended token, the extra
/// steps check that the rounding error does not accumulate.
const DECODE_STEPS: usize = 12;
/// Prefill tokens pushed through `forward_batch` before decoding.
const PREFILL_TOKENS: usize = 5;
/// Prefill that seals one full `PAGE_TOKENS` page and leaves a partial tail.
const SEALED_PREFILL_TOKENS: usize = PAGE_TOKENS + PREFILL_TOKENS;
/// Decode steps on the `CoW` fork; each attends over the shared sealed page.
const FORK_DECODE_STEPS: usize = 2;
/// Tokens in the context-shift cache.
const SHIFT_TOKENS: usize = 12;
/// Tokens kept at the start of the window by the shift.
const SHIFT_KEEP: usize = 2;
/// Tokens discarded after the kept prefix; the rest are re-rotated by `-SHIFT_DISCARD`.
const SHIFT_DISCARD: usize = 3;
/// `bf16` keeps 8 mantissa bits (relative rounding `2^-9`); attention mixes many rounded values.
const TOL_BF16_KV: f64 = 2e-2;
/// `fp8_e4m3` keeps 3 mantissa bits (relative rounding `2^-4`).
const TOL_FP8_KV: f64 = 1.5e-1;
/// Packed host precisions under test with their tolerance against the `F32` run.
const PACKED_PRECISIONS: [(KvPrecision, f64); 2] = [
    (KvPrecision::Bf16, TOL_BF16_KV),
    (KvPrecision::Fp8E4m3, TOL_FP8_KV),
];

fn quant_linear(in_f: usize, out_f: usize, seed: u64) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_f * in_f.div_euclid(PACKED_U4_PER_WORD);
    let w_q = (0..words)
        .map(|_word| {
            let b = rng.next().to_le_bytes();
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
        .collect();
    let groups = out_f * in_f.div_euclid(QUANT_GROUP);
    QuantLinear::new(
        in_f,
        out_f,
        QUANT_GROUP,
        w_q,
        vec![half::bf16::from_f32(WEIGHT_SCALE); groups],
        vec![half::bf16::from_f32(WEIGHT_BIAS); groups],
    )
}

fn mla_module() -> MlaAttention {
    let q_dim = HEADS * (QK_NOPE_DIM + QK_ROPE_DIM);
    let projections = MlaProjections {
        q_a_proj: quant_linear(HIDDEN, Q_RANK, SEED + 1),
        q_a_layernorm: RmsNorm::unity(Q_RANK),
        q_b_proj: quant_linear(Q_RANK, q_dim, SEED + 2),
        kv_a_proj_with_mqa: quant_linear(HIDDEN, KV_RANK + QK_ROPE_DIM, SEED + 3),
        kv_a_layernorm: RmsNorm::unity(KV_RANK),
        kv_b_proj: quant_linear(KV_RANK, HEADS * (QK_NOPE_DIM + V_HEAD_DIM), SEED + 4),
        g_proj: None,
        dense: quant_linear(HEADS * V_HEAD_DIM, HIDDEN, SEED + 5),
    };
    MlaAttention::new(projections, ROPE_THETA).expect("valid MLA test module")
}

/// `count` deterministic values in `[-0.5, 0.5]`.
fn unit_values(count: usize, seed: u64) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    (0..count)
        .map(|_value| {
            let top_bits = u16::try_from(rng.next() >> U64_TO_U16_SHIFT).expect("16 bits");
            f32::from(top_bits) / f32::from(u16::MAX) - INPUT_CENTER
        })
        .collect()
}

fn packed_cache(mla: &MlaAttention, precision: KvPrecision) -> MlaKvCache {
    let mut cache = MlaKvCache::for_dims(mla.token_dims());
    cache.set_precision(precision);
    cache
}

/// Batched prefill of `tokens` hidden rows; returns one output row per token.
fn prefill(mla: &MlaAttention, cache: &mut MlaKvCache, tokens: usize, seed: u64) -> Vec<Vec<f32>> {
    let x = unit_values(tokens * HIDDEN, seed);
    let mut out = vec![0.0f32; tokens * HIDDEN];
    mla.forward_batch(&x, tokens, cache, &mut out);
    out.as_chunks::<HIDDEN>().0.iter().map(Vec::from).collect()
}

/// Single-token decode steps; returns one output row per step.
fn decode(mla: &MlaAttention, cache: &mut MlaKvCache, steps: usize, seed: u64) -> Vec<Vec<f32>> {
    unit_values(steps * HIDDEN, seed)
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .map(|x| {
            let mut out = vec![0.0f32; HIDDEN];
            let pos = cache.len();
            mla.forward(x, pos, cache, &mut out);
            out
        })
        .collect()
}

/// Short batched prefill plus decode steps on one cache.
fn run_append(precision: KvPrecision) -> Vec<Vec<f32>> {
    let mla = mla_module();
    let mut cache = packed_cache(&mla, precision);
    let mut rows = prefill(&mla, &mut cache, PREFILL_TOKENS, SEED + 10);
    rows.extend(decode(&mla, &mut cache, DECODE_STEPS, SEED + 11));
    assert_eq!(cache.len(), PREFILL_TOKENS + DECODE_STEPS);
    assert_eq!(cache.precision, precision);
    rows
}

/// Prefill that seals a page, then decode on a `CoW` fork whose sealed prefix exists only in the
/// shared page (its entries are placeholders), so attention reads the stored page stride.
fn run_fork(precision: KvPrecision) -> Vec<Vec<f32>> {
    let mla = mla_module();
    let mut parent = packed_cache(&mla, precision);
    let mut rows = prefill(&mla, &mut parent, SEALED_PREFILL_TOKENS, SEED + 20);
    let mut fork = parent.fork_cow();
    assert_eq!(
        fork.prefix_pages().len(),
        1,
        "{precision:?}: prefill seals one page"
    );
    assert_eq!(
        fork.host_sealed_entry_float_allocations(),
        0,
        "{precision:?}: the fork's sealed prefix lives only in the shared page"
    );
    rows.extend(decode(&mla, &mut fork, FORK_DECODE_STEPS, SEED + 21));
    assert_eq!(fork.len(), SEALED_PREFILL_TOKENS + FORK_DECODE_STEPS);
    rows
}

/// Context shift on a cache with one sealed page; returns the unpacked tokens afterwards.
fn run_shift(precision: KvPrecision) -> Vec<Vec<f32>> {
    let mla = mla_module();
    let dims = mla.token_dims();
    let mut cache = packed_cache(&mla, precision);
    let latents = unit_values(SHIFT_TOKENS * dims.latent, SEED + 30);
    let ropes = unit_values(SHIFT_TOKENS * dims.rope, SEED + 31);
    for (latent, k_pe) in latents
        .chunks_exact(dims.latent)
        .zip(ropes.chunks_exact(dims.rope))
    {
        cache.push(latent, k_pe);
    }
    let inv_freqs = compute_inv_freq_standard(dims.rope, ROPE_THETA);
    let rope = KeyRope {
        inv_freqs: &inv_freqs,
        layout: RopeLayout::Interleaved,
    };
    cache
        .shift_context_window(None, SHIFT_KEEP, SHIFT_DISCARD, dims, rope)
        .expect("CPU context shift over host KV");
    assert_eq!(cache.len(), SHIFT_TOKENS - SHIFT_DISCARD);
    let mut unpacked = Vec::new();
    cache
        .token_views(dims, &mut unpacked)
        .expect("host views after the shift")
        .iter()
        .map(|view| [view.latent, view.k_pe].concat())
        .collect()
}

fn assert_packed_matches_f32(scenario: fn(KvPrecision) -> Vec<Vec<f32>>) {
    let reference = scenario(KvPrecision::F32);
    for (precision, tolerance) in PACKED_PRECISIONS {
        let packed = scenario(precision);
        assert_eq!(packed.len(), reference.len(), "{precision:?}: row count");
        for (row, (actual, expected)) in packed.iter().zip(&reference).enumerate() {
            assert!(
                actual.iter().all(|v| v.is_finite()),
                "{precision:?} row {row}: non-finite value"
            );
            let error = rel_l2(actual, expected);
            assert!(
                error <= tolerance,
                "{precision:?} row {row}: relative L2 {error} exceeds {tolerance}"
            );
        }
    }
}

#[test]
fn cpu_mla_attention_reads_packed_host_kv() {
    assert_packed_matches_f32(run_append);
}

#[test]
fn cpu_mla_attention_reads_packed_sealed_pages_through_cow_fork() {
    assert_packed_matches_f32(run_fork);
}

#[test]
fn cpu_context_shift_rerotates_packed_rope_keys() {
    assert_packed_matches_f32(run_shift);
}
