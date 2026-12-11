// verification-level: V5
//! [`gqa_causal_batch_cpu`] must match the per-token reference [`gqa_decode_cpu`] for every
//! query token of a causal run: grouped heads, sliding window, softcap, a query stride wider
//! than the query heads (attention output gate), and a non-zero first position.
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_ops::kernels::{
    GqaCausalBatch, TransposedKeys,
    attention_gqa::{GqaParams, gqa_decode_cpu},
    gqa_causal_batch_cpu,
};

const SEED: u64 = 0x0617_CA05_A1BA_7C01;
/// Absolute tolerance; only the summation order inside the dots differs.
const ABS_TOL: f32 = 2.0e-5;

#[derive(Clone, Copy)]
struct Case {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    sliding_window: u32,
    softcap: f32,
    first_pos: usize,
    num_tokens: usize,
    gate: bool,
}

const CASES: [Case; 4] = [
    Case {
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 16,
        sliding_window: 0,
        softcap: 0.0,
        first_pos: 0,
        num_tokens: 9,
        gate: false,
    },
    Case {
        num_heads: 4,
        num_kv_heads: 4,
        head_dim: 24,
        sliding_window: 0,
        softcap: 0.0,
        first_pos: 5,
        num_tokens: 6,
        gate: true,
    },
    Case {
        num_heads: 6,
        num_kv_heads: 1,
        head_dim: 8,
        sliding_window: 4,
        softcap: 0.0,
        first_pos: 3,
        num_tokens: 7,
        gate: false,
    },
    Case {
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        sliding_window: 0,
        softcap: 30.0,
        first_pos: 2,
        num_tokens: 5,
        gate: true,
    },
];

fn random_vec(rng: &mut RomuDuoJrRand, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_idx| {
            let [lo, hi, ..] = rng.next().to_le_bytes();
            f32::from(i16::from_le_bytes([lo, hi])) / 8_192.0
        })
        .collect()
}

fn usize_of(v: u32) -> usize {
    usize::try_from(v).expect("u32 fits usize")
}

#[test]
fn batched_causal_attention_matches_per_token_reference() {
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    for (case_idx, case) in CASES.iter().enumerate() {
        let (heads, kv_heads, dim) = (
            usize_of(case.num_heads),
            usize_of(case.num_kv_heads),
            usize_of(case.head_dim),
        );
        let q_dim = heads * dim;
        let q_stride = if case.gate { 2 * q_dim } else { q_dim };
        let positions = case.first_pos + case.num_tokens;
        let q = random_vec(&mut rng, case.num_tokens * q_stride);
        let k = random_vec(&mut rng, positions * kv_heads * dim);
        let v = random_vec(&mut rng, positions * kv_heads * dim);
        let mut params = GqaParams {
            seq_len: 0,
            num_heads: case.num_heads,
            num_kv_heads: case.num_kv_heads,
            head_dim: case.head_dim,
            scale: 1.0 / f32::from(u16::try_from(dim).expect("small dim")).sqrt(),
            softcap: case.softcap,
            sliding_window: case.sliding_window,
        };
        let batch = GqaCausalBatch {
            params,
            first_pos: case.first_pos,
            q_stride,
        };
        let mut got = vec![0.0f32; case.num_tokens * q_dim];
        let keys = TransposedKeys::from_rows(&k, kv_heads, dim).expect("transpose keys");
        gqa_causal_batch_cpu(&q, &keys, &v, &batch, &mut got).expect("batched attention");

        let kv_dim = kv_heads * dim;
        let mut want = vec![0.0f32; q_dim];
        for (token, got_tok) in got.chunks_exact(q_dim).enumerate() {
            let seq_len = case.first_pos + token + 1;
            params.seq_len = u32::try_from(seq_len).expect("small seq");
            let q_tok = q
                .get(token * q_stride..token * q_stride + q_dim)
                .expect("query");
            let (k_prefix, v_prefix) = (
                k.get(..seq_len * kv_dim).expect("k"),
                v.get(..seq_len * kv_dim).expect("v"),
            );
            gqa_decode_cpu(q_tok, k_prefix, v_prefix, &params, &mut want).expect("reference");
            for (i, (g, w)) in got_tok.iter().zip(&want).enumerate() {
                assert!(
                    (g - w).abs() <= ABS_TOL,
                    "case {case_idx} token {token} elem {i}: {g} vs {w}"
                );
            }
        }
    }
}

#[test]
fn batched_causal_attention_rejects_short_history() {
    let params = GqaParams {
        seq_len: 0,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 4,
        scale: 0.5,
        softcap: 0.0,
        sliding_window: 0,
    };
    let batch = GqaCausalBatch {
        params,
        first_pos: 3,
        q_stride: 8,
    };
    let (q, kv) = (vec![0.0f32; 16], vec![0.0f32; 4 * 4]);
    let keys = TransposedKeys::from_rows(&kv, 1, 4).expect("transpose keys");
    let mut out = vec![0.0f32; 16];
    assert!(
        gqa_causal_batch_cpu(&q, &keys, &kv, &batch, &mut out).is_err(),
        "5 positions needed, 4 given"
    );
    let bad = GqaCausalBatch {
        params: GqaParams {
            num_kv_heads: 3,
            ..params
        },
        first_pos: 0,
        q_stride: 8,
    };
    assert!(
        gqa_causal_batch_cpu(&q, &keys, &kv, &bad, &mut out).is_err(),
        "heads not divisible by kv heads"
    );
    assert!(
        TransposedKeys::from_rows(&kv, 3, 2).is_err(),
        "16 floats are not whole positions of 3 x 2"
    );
}
