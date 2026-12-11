// verification-level: V5
//! [`gqa_decode_rows_cpu`] must match a scalar reference for `f32` rows and for packed `bf16` pair
//! rows (against the reference run on the `bf16`-rounded cache): grouped heads, sliding window,
//! softcap, SIMD tails, and a step large enough to take the parallel head path. Also pins the
//! raw-bit NaN scan [`bf16_pairs_have_nan`].
#![cfg(test)]

use fast_rands::{Rand, RomuDuoJrRand};
use flm_ops::kernels::{
    KvRows, attention_gqa::GqaParams, bf16_pairs_have_nan, gqa_decode_rows_cpu, pack_kv_bf16_words,
    quantize_kv_bf16_f32,
};

const SEED: u64 = 0x0617_DEC0_DE5B_F160;
/// Absolute tolerance; only the summation order (and FMA contraction) differs from the reference.
const ABS_TOL: f32 = 2.0e-5;
/// Maps a random `i16` onto roughly `[-4, 4)`.
const INPUT_SCALE: f32 = 1.0 / 8_192.0;
const NO_WINDOW: u32 = 0;
const NO_SOFTCAP: f32 = 0.0;
const F32_NAN_BITS: u32 = 0x7FC0_0000;
const BF16_NAN: u32 = 0x7FC1;
const BF16_INF: u32 = 0x7F80;
const BF16_NEG_INF: u32 = 0xFF80;
const BF16_ONE: u32 = 0x3F80;
const HIGH_HALF_SHIFT: u32 = 16;

#[derive(Clone, Copy, Debug)]
struct Case {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    sliding_window: u32,
    softcap: f32,
}

impl Case {
    fn params(self) -> GqaParams {
        GqaParams {
            seq_len: self.seq_len,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: 1.0 / f32::from(u16::try_from(self.head_dim).expect("head_dim fits u16")).sqrt(),
            softcap: self.softcap,
            sliding_window: self.sliding_window,
        }
    }

    fn dims(self) -> (usize, usize, usize, usize) {
        let to = |v: u32| usize::try_from(v).expect("u32 fits usize");
        (
            to(self.num_heads),
            to(self.num_kv_heads),
            to(self.head_dim),
            to(self.seq_len),
        )
    }
}

const CASES: [Case; 5] = [
    // GQA, SIMD-multiple head_dim, sequential path.
    Case {
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 16,
        seq_len: 9,
        sliding_window: NO_WINDOW,
        softcap: NO_SOFTCAP,
    },
    // head_dim 20: f32 tail of 4 and bf16 pair tail of 2.
    Case {
        num_heads: 4,
        num_kv_heads: 4,
        head_dim: 20,
        seq_len: 13,
        sliding_window: NO_WINDOW,
        softcap: NO_SOFTCAP,
    },
    // MQA with a sliding window and softcap.
    Case {
        num_heads: 6,
        num_kv_heads: 1,
        head_dim: 48,
        seq_len: 40,
        sliding_window: 17,
        softcap: 30.0,
    },
    // Large enough (8 x 64 x 160 MACs) to spread heads over the CPU pool.
    Case {
        num_heads: 8,
        num_kv_heads: 2,
        head_dim: 64,
        seq_len: 160,
        sliding_window: NO_WINDOW,
        softcap: NO_SOFTCAP,
    },
    // Parallel path with a window.
    Case {
        num_heads: 32,
        num_kv_heads: 4,
        head_dim: 64,
        seq_len: 96,
        sliding_window: 64,
        softcap: NO_SOFTCAP,
    },
];

fn random_vec(rng: &mut RomuDuoJrRand, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_idx| {
            let [lo, hi, ..] = rng.next().to_le_bytes();
            f32::from(i16::from_le_bytes([lo, hi])) * INPUT_SCALE
        })
        .collect()
}

/// Straightforward scalar GQA decode used as the oracle.
fn reference(q: &[f32], k: &[f32], v: &[f32], case: Case) -> Vec<f32> {
    let (num_heads, num_kv_heads, head_dim, seq_len) = case.dims();
    let params = case.params();
    let window = usize::try_from(case.sliding_window).expect("window fits usize");
    let first = if window > 0 && seq_len > window {
        seq_len - window
    } else {
        0
    };
    let group = num_heads.div_euclid(num_kv_heads);
    let mut out = vec![0.0f32; num_heads * head_dim];
    for (h, (q_head, out_head)) in q
        .chunks_exact(head_dim)
        .zip(out.chunks_exact_mut(head_dim))
        .enumerate()
    {
        let row = |t: usize| (t * num_kv_heads + h.div_euclid(group)) * head_dim;
        let scores: Vec<f32> = (first..seq_len)
            .map(|t| {
                let k_row = k.get(row(t)..row(t) + head_dim).expect("k row");
                let mut s =
                    q_head.iter().zip(k_row).map(|(a, b)| a * b).sum::<f32>() * params.scale;
                if case.softcap > 0.0 {
                    s = case.softcap * (s / case.softcap).tanh();
                }
                s
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = weights.iter().sum();
        for (t, w) in (first..seq_len).zip(&weights) {
            let v_row = v.get(row(t)..row(t) + head_dim).expect("v row");
            for (o, x) in out_head.iter_mut().zip(v_row) {
                *o += w / sum * x;
            }
        }
    }
    out
}

fn assert_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= ABS_TOL, "{label}: element {i}: {a} vs {e}");
    }
}

fn packed_words(values: &[f32]) -> Vec<f32> {
    pack_kv_bf16_words(values)
        .into_iter()
        .map(f32::from_bits)
        .collect()
}

#[test]
fn f32_and_bf16_rows_match_scalar_reference() {
    let mut rng = RomuDuoJrRand::with_seed(SEED);
    for case in CASES {
        let (num_heads, num_kv_heads, head_dim, seq_len) = case.dims();
        let q = random_vec(&mut rng, num_heads * head_dim);
        let k = random_vec(&mut rng, seq_len * num_kv_heads * head_dim);
        let v = random_vec(&mut rng, seq_len * num_kv_heads * head_dim);
        let params = case.params();

        let mut out = vec![0.0f32; num_heads * head_dim];
        gqa_decode_rows_cpu(&q, KvRows::F32(&k), KvRows::F32(&v), &params, &mut out)
            .expect("f32 rows decode");
        assert_close(&out, &reference(&q, &k, &v, case), &format!("f32 {case:?}"));

        let (k_words, v_words) = (packed_words(&k), packed_words(&v));
        let mut out_bf16 = vec![0.0f32; num_heads * head_dim];
        gqa_decode_rows_cpu(
            &q,
            KvRows::Bf16Pairs(&k_words),
            KvRows::Bf16Pairs(&v_words),
            &params,
            &mut out_bf16,
        )
        .expect("bf16 rows decode");
        let (k_rounded, v_rounded) = (quantize_kv_bf16_f32(&k), quantize_kv_bf16_f32(&v));
        assert_close(
            &out_bf16,
            &reference(&q, &k_rounded, &v_rounded, case),
            &format!("bf16 {case:?}"),
        );
    }
}

#[test]
fn invalid_row_formats_fail_loudly() {
    let odd = Case {
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 3,
        seq_len: 2,
        sliding_window: NO_WINDOW,
        softcap: NO_SOFTCAP,
    };
    let words = vec![0.0f32; 3];
    let mut out = vec![0.0f32; 6];
    let q = vec![0.0f32; 6];
    let odd_res = gqa_decode_rows_cpu(
        &q,
        KvRows::Bf16Pairs(&words),
        KvRows::Bf16Pairs(&words),
        &odd.params(),
        &mut out,
    );
    assert!(
        odd_res.is_err(),
        "odd head_dim must be rejected for bf16 pairs"
    );

    let even = Case { head_dim: 4, ..odd };
    let k = vec![0.0f32; 8];
    let v_words = vec![0.0f32; 4];
    let mut out = vec![0.0f32; 8];
    let q = vec![0.0f32; 8];
    let mixed_res = gqa_decode_rows_cpu(
        &q,
        KvRows::F32(&k),
        KvRows::Bf16Pairs(&v_words),
        &even.params(),
        &mut out,
    );
    assert!(mixed_res.is_err(), "mixed K/V row formats must be rejected");
    let short_res = gqa_decode_rows_cpu(
        &q,
        KvRows::F32(&k[..4]),
        KvRows::F32(&k),
        &even.params(),
        &mut out,
    );
    assert!(short_res.is_err(), "short K must be rejected");
}

#[test]
fn bf16_nan_scan_reads_both_halves() {
    let word = |low: u32, high: u32| f32::from_bits(low | (high << HIGH_HALF_SHIFT));
    assert!(!bf16_pairs_have_nan(&[
        word(BF16_ONE, BF16_INF),
        word(BF16_NEG_INF, BF16_ONE)
    ]));
    assert!(bf16_pairs_have_nan(&[
        word(BF16_ONE, BF16_ONE),
        word(BF16_NAN, BF16_ONE)
    ]));
    assert!(bf16_pairs_have_nan(&[word(BF16_ONE, BF16_NAN)]));
    assert!(bf16_pairs_have_nan(&packed_words(&[
        1.0,
        f32::from_bits(F32_NAN_BITS)
    ])));
    assert!(!bf16_pairs_have_nan(&[]));
}
