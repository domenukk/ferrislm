// verification-level: V0
//! `Track L197.A` mathematical and numerical verification suite for `WHT-KV4`, `WHT-2bit` page
//! sketches, `SparseKvPolicy`, attention-sink DC-mean folding, and `bf16` page centroids.

#![forbid(unsafe_code)]

use std::error::Error;

use flm_common::{
    policy::{
        DEFAULT_SPARSE_KV_ANCHOR_TOKENS, DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG,
        DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT, DEFAULT_SPARSE_KV_RECENT_WINDOW,
        DEFAULT_SPARSE_KV_TOP_K_PAGES_LONG, DEFAULT_SPARSE_KV_TOP_K_PAGES_SHORT,
        SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS, SparseCentroidMode, SparseKvMode, SparseKvPolicy,
        WHT_KV4_BYTES_PER_SUPERBLOCK, WHT_KV4_WORDS_PER_SUPERBLOCK,
        WHT_SKETCH_BYTES_PER_SUPERBLOCK, WHT_SKETCH_WORDS_PER_SUPERBLOCK,
        mla_wht_kv4_bytes_per_token, wht_kv4_bytes_for_elements, wht_kv4_words_for_elements,
        wht_sketch_2bit_bytes_for_elements, wht_sketch_2bit_words_for_elements,
    },
    sampling::f64_to_f32_lossy,
};
use flm_quant::{
    BF16_SIGN_SHIFT, bf16_bits_to_f32, f32_to_bf16_bits,
    wht_kv::{
        GAUSS_LLOYD_MAX_2BIT_POS, GAUSS_LLOYD_MAX_2BIT_THRESH, GAUSS_LLOYD_MAX_4BIT_POS,
        GAUSS_LLOYD_MAX_4BIT_THRESH, PageCentroid, WHT_BLOCK_SIZES_DESC, WHT_RADEMACHER_SEED,
        WHT_RADEMACHER_SIGN_WORDS, WhtKeyDcMean, axpy_centroid_v, axpy_wht_kv4_rotated,
        centroid_logit, compute_key_dc_mean, decode_gauss2, decode_gauss4, dot_wht_kv4_prerotated,
        fold_dc_mean_into_sink_logit, fold_dc_mean_query_bias, pack_wht_2bit_sketch_row,
        pack_wht_kv4_and_sketch_into_rotated, pack_wht_kv4_row, pack_wht_kv4_row_rms_only,
        pack_wht_kv4_row_with_sketch, quantize_gauss2_unit, quantize_gauss4_unit, rademacher_sign,
        score_far_page_max, select_topk_pages_ascending, select_wht_block_size, unpack_wht_kv4_row,
    },
};

type TestResult = Result<(), Box<dyn Error>>;

const QUADRATURE_STEPS: u32 = 20_000;
const QUADRATURE_TAIL_SIGMA: f64 = 12.0;
const LLOYD_MAX_TOL: f64 = 1.0e-5;
const ORTHOGONALITY_TOL: f32 = 1.0e-5;
const SINK_FOLD_TOL: f32 = 1.0e-5;
const CENTROID_EXACT_TOL: f32 = 1.0e-4;
const MIN_OUT_MSE_IMPROVEMENT_VS_Q4_0: f64 = 4.0;
const MIN_KL_IMPROVEMENT_VS_Q4_0: f64 = 5.0;
const MIN_KL_IMPROVEMENT_WITH_DC_MEAN: f64 = 1.5;
const Q4_0_SUBBLOCK: usize = 32;
const Q4_0_SUPERBLOCK: usize = 64;
const Q4_0_WORDS: usize = 9;
const LOW_U16_MASK: u32 = 0xFFFF;
const TWO_POW_32_F64: f64 = 4_294_967_296.0;
const INV_TWO_POW_53_F64: f64 = 1.0 / 9_007_199_254_740_992.0;
const NIBBLE_BITS: u32 = 4;

fn usize_to_u32(val: usize) -> Result<u32, Box<dyn Error>> {
    u32::try_from(val).map_err(|err| format!("usize {val} overflows u32: {err}").into())
}

fn usize_to_f64(val: usize) -> Result<f64, Box<dyn Error>> {
    Ok(f64::from(usize_to_u32(val)?))
}

fn inv_sqrt_dim(dim: usize) -> Result<f32, Box<dyn Error>> {
    let dim_u16 = u16::try_from(dim).map_err(|err| format!("dim {dim} overflows u16: {err}"))?;
    Ok(1.0f32 / f32::from(dim_u16).sqrt())
}

fn nearest_q4_nibble(scaled: f32) -> u32 {
    let mut best_code = 0u32;
    let mut best_dist = f32::INFINITY;
    for q in -8i8..=7i8 {
        let dist = (scaled - f32::from(q)).abs();
        if dist < best_dist {
            best_dist = dist;
            best_code = u32::from(q.wrapping_add(8).cast_unsigned());
        }
    }
    best_code
}

/// Deterministic `SplitMix64` PRNG for reproducible synthetic KV benchmarks.
struct DetRng {
    state: u64,
}

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_open_unit_f64(&mut self) -> f64 {
        let raw = self.next_u64() >> 11;
        let [b0, b1, b2, b3, b4, b5, b6, b7] = raw.to_le_bytes();
        let lo = u32::from_le_bytes([b0, b1, b2, b3]);
        let hi = u32::from_le_bytes([b4, b5, b6, b7]);
        let top53 = f64::from(hi) * TWO_POW_32_F64 + f64::from(lo);
        (top53 + 0.5) * INV_TWO_POW_53_F64
    }

    fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_open_unit_f64();
        let u2 = self.next_open_unit_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = core::f64::consts::TAU * u2;
        f64_to_f32_lossy(r * theta.cos(), 0.0)
    }
}

fn std_normal_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (core::f64::consts::TAU).sqrt()
}

/// Numerical quadrature of `E[X | a <= X < b]` for `X ~ N(0, 1)` via midpoint rule.
fn gaussian_conditional_mean_quadrature(a: f64, b: f64) -> f64 {
    let upper = b.min(QUADRATURE_TAIL_SIGMA);
    let h = (upper - a) / f64::from(QUADRATURE_STEPS);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..QUADRATURE_STEPS {
        let mid = a + (f64::from(i) + 0.5) * h;
        let p = std_normal_pdf(mid);
        num += mid * p;
        den += p;
    }
    num / den
}

fn pack_q4_0_subblock(sub: &[f32]) -> (u16, [u32; 4]) {
    let amax = sub.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let raw_d = if amax > 0.0 { amax / 7.0 } else { 0.0 };
    let bits = f32_to_bf16_bits(raw_d);
    let d = bf16_bits_to_f32(bits);
    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
    let mut packed_words = [0u32; 4];
    for (w_idx, slot) in packed_words.iter_mut().enumerate() {
        let mut packed = 0u32;
        let mut shift = 0u32;
        for lane in 0..8usize {
            let v = match sub.get(w_idx * 8 + lane) {
                Some(&val) => val,
                None => 0.0,
            };
            packed |= (nearest_q4_nibble(v * inv) & 0x0F) << shift;
            shift += NIBBLE_BITS;
        }
        *slot = packed;
    }
    (bits, packed_words)
}

/// Unrotated `Q4_0` pack/unpack round-trip at the exact same `36 B / 64 elems` (`9` words) footprint.
fn roundtrip_unrotated_q4_0(src: &[f32]) -> Vec<f32> {
    let num_sbs = src.len().div_ceil(Q4_0_SUPERBLOCK);
    let mut words = vec![0u32; num_sbs * Q4_0_WORDS];
    let (word_sbs, _) = words.as_chunks_mut::<Q4_0_WORDS>();
    for (sb_src, sb_dst) in src.chunks(Q4_0_SUPERBLOCK).zip(word_sbs.iter_mut()) {
        let split = sb_src.len().min(Q4_0_SUBBLOCK);
        let (sub0, sub1) = sb_src.split_at(split);
        let (s0, [w0, w1, w2, w3]) = pack_q4_0_subblock(sub0);
        let (s1, [w4, w5, w6, w7]) = pack_q4_0_subblock(sub1);
        *sb_dst = [
            u32::from(s0) | (u32::from(s1) << BF16_SIGN_SHIFT),
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
        ];
    }

    let mut out = vec![0.0f32; src.len()];
    let (src_sbs, _) = words.as_chunks::<Q4_0_WORDS>();
    for (&[sw, w0, w1, w2, w3, w4, w5, w6, w7], sb_out) in
        src_sbs.iter().zip(out.chunks_mut(Q4_0_SUPERBLOCK))
    {
        let d0 = bf16_bits_to_f32((sw & LOW_U16_MASK) as u16);
        let d1 = bf16_bits_to_f32((sw >> BF16_SIGN_SHIFT) as u16);
        let scaled_words = [
            (d0, w0),
            (d0, w1),
            (d0, w2),
            (d0, w3),
            (d1, w4),
            (d1, w5),
            (d1, w6),
            (d1, w7),
        ];
        for (&(d, packed), out8) in scaled_words.iter().zip(sb_out.chunks_mut(8)) {
            let mut shift = 0u32;
            for dst in out8 {
                let nib = ((packed >> shift) & 0x0F) as u8;
                let signed_q = nib.cast_signed().wrapping_sub(8);
                *dst = f32::from(signed_q) * d;
                shift += NIBBLE_BITS;
            }
        }
    }
    out
}

/// Low-bit uniform `K3` / `V2` round-trip representing aggressive unrotated double quantization.
fn roundtrip_uniform_sym(src: &[f32], max_int: i8) -> Vec<f32> {
    let max_f = f32::from(max_int);
    let mut out = vec![0.0f32; src.len()];
    for (in_chunk, out_chunk) in src.chunks(Q4_0_SUBBLOCK).zip(out.chunks_mut(Q4_0_SUBBLOCK)) {
        let amax = in_chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = bf16_bits_to_f32(f32_to_bf16_bits(if amax > 0.0 {
            amax / max_f
        } else {
            0.0
        }));
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (&v, dst) in in_chunk.iter().zip(out_chunk.iter_mut()) {
            let q = (v * inv).round().clamp(-max_f, max_f);
            *dst = q * d;
        }
    }
    out
}

fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    let max_l = f64::from(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let exps: Vec<f64> = logits
        .iter()
        .map(|&l| (f64::from(l) - max_l).exp())
        .collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 1.0e-15 {
            kl += pi * (pi / qi.max(1.0e-30)).ln();
        }
    }
    kl.max(0.0)
}

fn dense_attention_f32(
    q: &[f32],
    k_rows: &[f32],
    v_rows: &[f32],
    scale: f32,
) -> (Vec<f64>, Vec<f32>) {
    let dim = q.len();
    let k_chunks = k_rows.chunks_exact(dim);
    let mut logits = Vec::with_capacity(k_chunks.len());
    for kr in k_chunks {
        let dot: f32 = q.iter().zip(kr.iter()).map(|(&a, &b)| a * b).sum();
        logits.push(dot * scale);
    }
    let probs = softmax_f64(&logits);
    let mut out = vec![0.0f64; dim];
    for (&pt, vr) in probs.iter().zip(v_rows.chunks_exact(dim)) {
        for (o, &v) in out.iter_mut().zip(vr.iter()) {
            *o += pt * f64::from(v);
        }
    }
    (
        probs,
        out.into_iter().map(|v| f64_to_f32_lossy(v, 0.0)).collect(),
    )
}

#[test]
fn test_gauss_lloyd_max_4bit_and_2bit_fixed_point_optimality() {
    // 1. 4-bit (16-level) Lloyd-Max fixed-point optimality against N(0, 1) numerical quadrature.
    for k in 0..7usize {
        let expected_t = f64::midpoint(
            f64::from(GAUSS_LLOYD_MAX_4BIT_POS[k]),
            f64::from(GAUSS_LLOYD_MAX_4BIT_POS[k + 1]),
        );
        let err_t = (f64::from(GAUSS_LLOYD_MAX_4BIT_THRESH[k]) - expected_t).abs();
        assert!(
            err_t < LLOYD_MAX_TOL,
            "4-bit threshold t[{k}] error {err_t} >= {LLOYD_MAX_TOL}"
        );
    }
    for k in 0..8usize {
        let left = if k == 0 {
            0.0
        } else {
            f64::from(GAUSS_LLOYD_MAX_4BIT_THRESH[k - 1])
        };
        let right = if k == 7 {
            f64::INFINITY
        } else {
            f64::from(GAUSS_LLOYD_MAX_4BIT_THRESH[k])
        };
        let quad_centroid = gaussian_conditional_mean_quadrature(left, right);
        let err_m = (f64::from(GAUSS_LLOYD_MAX_4BIT_POS[k]) - quad_centroid).abs();
        assert!(
            err_m < LLOYD_MAX_TOL,
            "4-bit centroid m[{k}] = {} vs quadrature {quad_centroid} (err {err_m})",
            GAUSS_LLOYD_MAX_4BIT_POS[k]
        );
    }

    // 2. 2-bit (4-level) Lloyd-Max fixed-point optimality against N(0, 1) numerical quadrature.
    let expected_t2 = f64::midpoint(
        f64::from(GAUSS_LLOYD_MAX_2BIT_POS[0]),
        f64::from(GAUSS_LLOYD_MAX_2BIT_POS[1]),
    );
    assert!((f64::from(GAUSS_LLOYD_MAX_2BIT_THRESH) - expected_t2).abs() < LLOYD_MAX_TOL);
    let m2_0 = gaussian_conditional_mean_quadrature(0.0, f64::from(GAUSS_LLOYD_MAX_2BIT_THRESH));
    let m2_1 =
        gaussian_conditional_mean_quadrature(f64::from(GAUSS_LLOYD_MAX_2BIT_THRESH), f64::INFINITY);
    assert!((f64::from(GAUSS_LLOYD_MAX_2BIT_POS[0]) - m2_0).abs() < LLOYD_MAX_TOL);
    assert!((f64::from(GAUSS_LLOYD_MAX_2BIT_POS[1]) - m2_1).abs() < LLOYD_MAX_TOL);

    // 3. Branchless quantizer matches exact nearest-centroid assignment everywhere.
    assert_eq!(quantize_gauss4_unit(0.0), 8);
    assert_eq!(quantize_gauss4_unit(-0.0), 8);
    for step in -4000..=4000i16 {
        let x = f32::from(step) * 0.001;
        let c4 = quantize_gauss4_unit(x);
        let chosen_dist = (x - decode_gauss4(c4)).abs();
        for alt in 0..16u8 {
            let alt_dist = (x - decode_gauss4(alt)).abs();
            assert!(
                chosen_dist <= alt_dist + 1.0e-6,
                "4-bit non-optimal code at x={x}: c={c4} ({chosen_dist}) vs alt={alt} ({alt_dist})"
            );
        }
        let c2 = quantize_gauss2_unit(x);
        let d2 = (x - decode_gauss2(c2)).abs();
        for alt in 0..4u8 {
            assert!(d2 <= (x - decode_gauss2(alt)).abs() + 1.0e-6);
        }
    }
}

#[test]
fn test_fwht_orthogonality_inner_product_and_block_selection() -> TestResult {
    // Exact block-size selection table and loud failure on invalid dimensions.
    assert_eq!(select_wht_block_size(128), Some(128));
    assert_eq!(select_wht_block_size(256), Some(128));
    assert_eq!(select_wht_block_size(512), Some(128));
    assert_eq!(select_wht_block_size(64), Some(64));
    assert_eq!(select_wht_block_size(192), Some(64));
    assert_eq!(select_wht_block_size(32), Some(32));
    assert_eq!(select_wht_block_size(16), Some(16));
    assert_eq!(select_wht_block_size(0), None);
    assert_eq!(select_wht_block_size(8), None);
    assert_eq!(select_wht_block_size(24), None);
    assert_eq!(select_wht_block_size(100), None);

    // Invalid block sizes must fail loudly via QuantError, never silently falling back.
    let mut bad_out = [0u32; 9];
    assert!(pack_wht_kv4_row(&[0.0f32; 48], None, 48, &mut bad_out).is_err());
    assert!(pack_wht_kv4_row(&[0.0f32; 64], None, 128, &mut bad_out).is_err());
    assert!(flm_quant::wht_kv::wht_rotate_block_inplace(&mut [0.0f32; 24]).is_err());
    assert!(flm_quant::wht_kv::wht_unrotate_block_inplace(&mut [0.0f32; 24]).is_err());
    assert!(flm_quant::wht_kv::wht_rotate_row_inplace(&mut [0.0f32; 48], 32).is_err());
    assert!(flm_quant::wht_kv::wht_unrotate_row_inplace(&mut [0.0f32; 48], 32).is_err());

    // Rademacher sign balance & seed sanity.
    assert_eq!(WHT_RADEMACHER_SEED, 0x5748_544B_5634_5F30);
    let ones: u32 = WHT_RADEMACHER_SIGN_WORDS
        .iter()
        .map(|w| w.count_ones())
        .sum();
    assert!(
        (56..=72).contains(&ones),
        "unbalanced Rademacher signs: {ones}/128"
    );
    let sign_sum: f32 = (0..128).map(rademacher_sign).sum();
    assert!(sign_sum.abs() <= 16.0);

    // Orthogonality across B = 16, 32, 64, 128 and multi-block rows up to 512.
    let mut rng = DetRng::new(0x197A_0001);
    for &b in &WHT_BLOCK_SIZES_DESC {
        for trial in 0..32usize {
            let x: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 3.0)
                .take(b)
                .collect();
            let y: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 2.0)
                .take(b)
                .collect();
            let raw_dot: f32 = x.iter().zip(y.iter()).map(|(&a, &c)| a * c).sum();

            let mut rx = x.clone();
            let mut ry = y;
            flm_quant::wht_kv::wht_rotate_block_inplace(&mut rx)?;
            flm_quant::wht_kv::wht_rotate_block_inplace(&mut ry)?;
            let rot_dot: f32 = rx.iter().zip(ry.iter()).map(|(&a, &c)| a * c).sum();
            let dot_scale = raw_dot.abs().max(1.0);
            assert!(
                (rot_dot - raw_dot).abs() < ORTHOGONALITY_TOL * dot_scale,
                "B={b} trial={trial}: rot_dot={rot_dot} vs raw_dot={raw_dot}"
            );

            flm_quant::wht_kv::wht_unrotate_block_inplace(&mut rx)?;
            let max_err = rx
                .iter()
                .zip(x.iter())
                .fold(0.0f32, |m, (&a, &c)| m.max((a - c).abs()));
            assert!(
                max_err < ORTHOGONALITY_TOL,
                "B={b} trial={trial}: ||R^T R x - x||_inf = {max_err}"
            );
        }
    }

    // Explicit verify R^T R == I_128 matrix entries to < 1e-5.
    let n = 128usize;
    let mut cols = Vec::with_capacity(n);
    for j in 0..n {
        let mut e = vec![0.0f32; n];
        e[j] = 1.0;
        flm_quant::wht_kv::wht_rotate_block_inplace(&mut e)?;
        cols.push(e);
    }
    for i in 0..n {
        for j in 0..n {
            let ip: f32 = cols[i]
                .iter()
                .zip(cols[j].iter())
                .map(|(&a, &b)| a * b)
                .sum();
            let target = if i == j { 1.0 } else { 0.0 };
            assert!((ip - target).abs() < ORTHOGONALITY_TOL);
        }
    }
    Ok(())
}

#[test]
fn test_sparse_kv_policy_contract_and_sizing() -> TestResult {
    assert_eq!(WHT_KV4_WORDS_PER_SUPERBLOCK, 9);
    assert_eq!(WHT_KV4_BYTES_PER_SUPERBLOCK, 36);
    assert_eq!(WHT_SKETCH_WORDS_PER_SUPERBLOCK, 9);
    assert_eq!(WHT_SKETCH_BYTES_PER_SUPERBLOCK, 36);
    assert_eq!(wht_kv4_words_for_elements(512), 72);
    assert_eq!(wht_kv4_bytes_for_elements(512), 288);
    assert_eq!(wht_sketch_2bit_words_for_elements(64), 5);
    assert_eq!(wht_sketch_2bit_bytes_for_elements(128), 36);
    assert_eq!(mla_wht_kv4_bytes_per_token(512, 64), 416);

    let p = SparseKvPolicy {
        mode: SparseKvMode::WhtSketchTopK,
        centroids: SparseCentroidMode::Enabled,
        ..SparseKvPolicy::default()
    };
    p.validate()?;
    assert_eq!(p.recent_window, DEFAULT_SPARSE_KV_RECENT_WINDOW);
    assert_eq!(p.anchor_tokens, DEFAULT_SPARSE_KV_ANCHOR_TOKENS);
    assert_eq!(
        p.effective_page_tokens(SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS),
        DEFAULT_SPARSE_KV_PAGE_TOKENS_SHORT
    );
    assert_eq!(
        p.effective_top_k_pages(SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS),
        DEFAULT_SPARSE_KV_TOP_K_PAGES_SHORT
    );
    assert_eq!(
        p.effective_page_tokens(SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS + 1),
        DEFAULT_SPARSE_KV_PAGE_TOKENS_LONG
    );
    assert_eq!(
        p.effective_top_k_pages(SPARSE_KV_LONG_PAGE_THRESHOLD_TOKENS + 1),
        DEFAULT_SPARSE_KV_TOP_K_PAGES_LONG
    );
    assert!(!p.should_activate(4_096));
    assert!(p.should_activate(32_768));
    Ok(())
}

#[test]
fn test_heavy_tailed_dc_biased_kv_beats_q4_0_and_ablations() -> TestResult {
    let dim = 128usize;
    let block_size = select_wht_block_size(dim).ok_or("missing block size for 128")?;
    let seq_len = 256usize;
    let num_queries = 64usize;
    let scale = inv_sqrt_dim(dim)?;
    let words_per_row = wht_kv4_words_for_elements(dim);

    // Exact footprint equality check: 18 words = 72 B per 128-elem row (36 B / 64 elems).
    assert_eq!(words_per_row, 18);
    assert_eq!(wht_kv4_bytes_for_elements(dim), 72);

    let mut rng = DetRng::new(0x197A_BEEF);

    // Realistic LLM KV channel statistics (KIVI / QuaRot / SpinQuant regime):
    // - Persistent per-channel key DC bias with 12x..28x outlier channels (one per 32-elem sub-block)
    // - Moderate dynamic variance on outlier channels + sparse heavy-tailed element spikes (10x..20x)
    //   on both K and V, while semantic retrieval signal spans all 128 channels.
    let mut channel_dc = vec![0.0f32; dim];
    let mut k_channel_scale = vec![1.0f32; dim];
    let mut v_channel_scale = vec![1.0f32; dim];
    for slot in &mut channel_dc {
        *slot = rng.next_normal_f32() * 0.6;
    }
    let outlier_dims = [5usize, 37, 71, 109];
    let dc_biases = [18.0f32, -24.0, 28.0, -22.0];
    let outlier_dyn = [3.5f32, 4.0, 3.0, 4.5];
    for ((&od, &dc), &dyn_s) in outlier_dims
        .iter()
        .zip(dc_biases.iter())
        .zip(outlier_dyn.iter())
    {
        channel_dc[od] = dc;
        k_channel_scale[od] = dyn_s;
        v_channel_scale[(od + 11) % dim] = dyn_s;
    }

    let mut k_rows = vec![0.0f32; seq_len * dim];
    let mut v_rows = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        for d in 0..dim {
            let mut kv = channel_dc[d] + rng.next_normal_f32() * k_channel_scale[d];
            let mut vv = rng.next_normal_f32() * v_channel_scale[d];
            // Sparse heavy-tailed activation spikes (1 per 64 lanes, 12x..20x magnitude).
            if (t.wrapping_mul(131) ^ d.wrapping_mul(17)).trailing_zeros() >= 6 {
                kv += rng.next_normal_f32() * 12.0;
                vv += rng.next_normal_f32() * 14.0;
            }
            k_rows[t * dim + d] = kv;
            v_rows[t * dim + d] = vv;
        }
    }

    let dc_mean = compute_key_dc_mean(&k_rows, dim)?;
    let dc_struct = WhtKeyDcMean::from_keys(&k_rows, dim)?;
    assert_eq!(dc_struct.as_slice(), dc_mean.as_slice());

    // Pack all 4 variants at identical 36 B / 64 elems:
    let mut keys_q4_0 = vec![0.0f32; seq_len * dim];
    let mut vals_q4_0 = vec![0.0f32; seq_len * dim];
    let mut keys_wht_nodc = vec![0.0f32; seq_len * dim];
    let mut keys_wht_dc_rms = vec![0.0f32; seq_len * dim];
    let mut keys_wht_dc = vec![0.0f32; seq_len * dim];
    let mut vals_wht = vec![0.0f32; seq_len * dim];
    let mut k_packed_dc = vec![0u32; seq_len * words_per_row];
    let mut v_packed = vec![0u32; seq_len * words_per_row];

    let mut tmp_words = vec![0u32; words_per_row];
    let mut k_rec_sq_rms = 0.0f64;
    let mut k_rec_sq_lsq = 0.0f64;

    for t in 0..seq_len {
        let kr = &k_rows[t * dim..(t + 1) * dim];
        let vr = &v_rows[t * dim..(t + 1) * dim];
        keys_q4_0[t * dim..(t + 1) * dim].copy_from_slice(&roundtrip_unrotated_q4_0(kr));
        vals_q4_0[t * dim..(t + 1) * dim].copy_from_slice(&roundtrip_unrotated_q4_0(vr));

        pack_wht_kv4_row(kr, None, block_size, &mut tmp_words)?;
        unpack_wht_kv4_row(
            &tmp_words,
            None,
            dim,
            block_size,
            &mut keys_wht_nodc[t * dim..(t + 1) * dim],
        )?;

        pack_wht_kv4_row_rms_only(kr, Some(&dc_mean), block_size, &mut tmp_words)?;
        unpack_wht_kv4_row(
            &tmp_words,
            Some(&dc_mean),
            dim,
            block_size,
            &mut keys_wht_dc_rms[t * dim..(t + 1) * dim],
        )?;

        let kw_dst = &mut k_packed_dc[t * words_per_row..(t + 1) * words_per_row];
        pack_wht_kv4_row(kr, Some(&dc_mean), block_size, kw_dst)?;
        unpack_wht_kv4_row(
            kw_dst,
            Some(&dc_mean),
            dim,
            block_size,
            &mut keys_wht_dc[t * dim..(t + 1) * dim],
        )?;

        let vw_dst = &mut v_packed[t * words_per_row..(t + 1) * words_per_row];
        pack_wht_kv4_row(vr, None, block_size, vw_dst)?;
        unpack_wht_kv4_row(
            vw_dst,
            None,
            dim,
            block_size,
            &mut vals_wht[t * dim..(t + 1) * dim],
        )?;

        for d in 0..dim {
            let e_rms = f64::from(keys_wht_dc_rms[t * dim + d] - kr[d]);
            let e_lsq = f64::from(keys_wht_dc[t * dim + d] - kr[d]);
            k_rec_sq_rms += e_rms * e_rms;
            k_rec_sq_lsq += e_lsq * e_lsq;
        }
    }

    let mut kl_q4_0 = 0.0f64;
    let mut kl_wht_nodc = 0.0f64;
    let mut kl_wht_dc_rms = 0.0f64;
    let mut kl_wht_dc_lsq = 0.0f64;
    let mut mse_q4_0 = 0.0f64;
    let mut mse_wht_dc = 0.0f64;

    for _ in 0..num_queries {
        let q: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 0.4)
            .take(dim)
            .collect();
        let (p_ref, o_ref) = dense_attention_f32(&q, &k_rows, &v_rows, scale);
        let (p_q4, o_q4) = dense_attention_f32(&q, &keys_q4_0, &vals_q4_0, scale);
        let (p_nodc, _) = dense_attention_f32(&q, &keys_wht_nodc, &vals_wht, scale);
        let (p_rms, _) = dense_attention_f32(&q, &keys_wht_dc_rms, &vals_wht, scale);
        let (p_lsq, o_lsq) = dense_attention_f32(&q, &keys_wht_dc, &vals_wht, scale);

        // Verify rotated-space fast path matches full unpack_wht_kv4_row to < 1e-4.
        let mut q_rot = q.clone();
        flm_quant::wht_kv::wht_rotate_row_inplace(&mut q_rot, block_size)?;
        let q_dot_mu = fold_dc_mean_query_bias(&q, &dc_mean);
        let mut rot_logits = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let kw = &k_packed_dc[t * words_per_row..(t + 1) * words_per_row];
            rot_logits.push((dot_wht_kv4_prerotated(&q_rot, kw) + q_dot_mu) * scale);
        }
        let p_fast = softmax_f64(&rot_logits);
        let mut acc_rot = vec![0.0f32; dim];
        for (t, &pt) in p_fast.iter().enumerate() {
            let vw = &v_packed[t * words_per_row..(t + 1) * words_per_row];
            axpy_wht_kv4_rotated(f64_to_f32_lossy(pt, 0.0), vw, &mut acc_rot);
        }
        flm_quant::wht_kv::wht_unrotate_row_inplace(&mut acc_rot, block_size)?;
        for (&a, &b) in acc_rot.iter().zip(o_lsq.iter()) {
            assert!(
                (a - b).abs() < 1.0e-4,
                "rotated fast path mismatch: {a} vs {b}"
            );
        }

        kl_q4_0 += kl_divergence(&p_ref, &p_q4);
        kl_wht_nodc += kl_divergence(&p_ref, &p_nodc);
        kl_wht_dc_rms += kl_divergence(&p_ref, &p_rms);
        kl_wht_dc_lsq += kl_divergence(&p_ref, &p_lsq);

        for d in 0..dim {
            let e_q4 = f64::from(o_q4[d] - o_ref[d]);
            let e_wht = f64::from(o_lsq[d] - o_ref[d]);
            mse_q4_0 += e_q4 * e_q4;
            mse_wht_dc += e_wht * e_wht;
        }
    }

    let nq = usize_to_f64(num_queries)?;
    let dim_f64 = usize_to_f64(dim)?;
    let avg_kl_q4 = kl_q4_0 / nq;
    let avg_kl_nodc = kl_wht_nodc / nq;
    let avg_kl_rms = kl_wht_dc_rms / nq;
    let avg_kl_lsq = kl_wht_dc_lsq / nq;
    let avg_mse_q4 = mse_q4_0 / (nq * dim_f64);
    let avg_mse_wht = mse_wht_dc / (nq * dim_f64);

    let mse_ratio = avg_mse_q4 / avg_mse_wht;
    let kl_ratio_q4 = avg_kl_q4 / avg_kl_lsq;
    let kl_ratio_dc = avg_kl_nodc / avg_kl_lsq;
    let rec_mse_gain_lsq = k_rec_sq_rms / k_rec_sq_lsq;

    println!(
        "L197.A heavy-tailed benchmark (dim={dim}, seq={seq_len}, 36B/64elems): \
         KL[Q4_0]={avg_kl_q4:.6}, KL[WHT_noDC]={avg_kl_nodc:.6}, KL[WHT+DC_RMS]={avg_kl_rms:.6}, \
         KL[WHT+DC_LSQ]={avg_kl_lsq:.6} | KL_ratio(Q4_0/WHT+DC)={kl_ratio_q4:.2}x, \
         KL_ratio(noDC/DC)={kl_ratio_dc:.2}x | OutMSE[Q4_0]={avg_mse_q4:.6}, \
         OutMSE[WHT+DC]={avg_mse_wht:.6}, MSE_ratio={mse_ratio:.2}x | LSQ_rec_gain={rec_mse_gain_lsq:.4}x"
    );

    assert!(
        mse_ratio >= MIN_OUT_MSE_IMPROVEMENT_VS_Q4_0,
        "expected >= {MIN_OUT_MSE_IMPROVEMENT_VS_Q4_0}x lower attention MSE vs Q4_0, got {mse_ratio:.2}x"
    );
    assert!(
        kl_ratio_q4 >= MIN_KL_IMPROVEMENT_VS_Q4_0,
        "expected >= {MIN_KL_IMPROVEMENT_VS_Q4_0}x lower softmax KL vs Q4_0, got {kl_ratio_q4:.2}x"
    );
    assert!(
        kl_ratio_dc >= MIN_KL_IMPROVEMENT_WITH_DC_MEAN,
        "expected >= {MIN_KL_IMPROVEMENT_WITH_DC_MEAN}x lower KL with DC-mean vs without, got {kl_ratio_dc:.2}x"
    );
    assert!(
        k_rec_sq_lsq < k_rec_sq_rms && avg_kl_lsq < avg_kl_rms,
        "1-step LSQ refinement must strictly beat unrefined RMS scale (rec {k_rec_sq_lsq} vs {k_rec_sq_rms}, KL {avg_kl_lsq} vs {avg_kl_rms})"
    );
    Ok(())
}

#[test]
fn test_attention_sink_dc_mean_folding_exactness() -> TestResult {
    let dim = 128usize;
    let block_size = 128usize;
    let seq_len = 64usize;
    let scale = inv_sqrt_dim(dim)?;
    let mut rng = DetRng::new(0x197A_51A4);

    let mu: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 6.0)
        .take(dim)
        .collect();
    let q: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 0.7)
        .take(dim)
        .collect();
    let keys: Vec<f32> = (0..seq_len * dim)
        .map(|i| mu[i % dim] + rng.next_normal_f32() * 1.2)
        .collect();
    let sink_logit = 1.75f32;

    // Reference softmax over [q . k_t * scale, sink_logit].
    let mut ref_logits = Vec::with_capacity(seq_len + 1);
    for t in 0..seq_len {
        let kr = &keys[t * dim..(t + 1) * dim];
        let dot: f32 = q.iter().zip(kr.iter()).map(|(&a, &b)| a * b).sum();
        ref_logits.push(dot * scale);
    }
    ref_logits.push(sink_logit);
    let p_ref = softmax_f64(&ref_logits);

    // Folded softmax over [q_rot . R(k_t - mu) * scale, sink_logit - (q . mu) * scale].
    let mut q_rot = q.clone();
    flm_quant::wht_kv::wht_rotate_row_inplace(&mut q_rot, block_size)?;
    let q_dot_mu = fold_dc_mean_query_bias(&q, &mu);
    let folded_sink = fold_dc_mean_into_sink_logit(sink_logit, q_dot_mu, scale);

    let mut folded_logits = Vec::with_capacity(seq_len + 1);
    for t in 0..seq_len {
        let mut centered: Vec<f32> = (0..dim).map(|d| keys[t * dim + d] - mu[d]).collect();
        flm_quant::wht_kv::wht_rotate_row_inplace(&mut centered, block_size)?;
        let dot_rot: f32 = q_rot
            .iter()
            .zip(centered.iter())
            .map(|(&a, &b)| a * b)
            .sum();
        folded_logits.push(dot_rot * scale);
    }
    folded_logits.push(folded_sink);
    let p_folded = softmax_f64(&folded_logits);

    for (i, (&a, &b)) in p_ref.iter().zip(p_folded.iter()).enumerate() {
        let err = f64_to_f32_lossy((a - b).abs(), f32::INFINITY);
        assert!(
            err < SINK_FOLD_TOL,
            "sink-folded probability mismatch at idx {i}: {a} vs {b} (err {err})"
        );
    }
    Ok(())
}

#[test]
fn test_double_quantization_regression_and_joint_sketch_bit_identity() -> TestResult {
    let dim = 128usize;
    let block_size = 128usize;
    let seq_len = 128usize;
    let scale = inv_sqrt_dim(dim)?;
    let kv4_words = wht_kv4_words_for_elements(dim);
    let sk_words = wht_sketch_2bit_words_for_elements(dim);
    let mut rng = DetRng::new(0x197A_D0B1);

    let mut k_rows = vec![0.0f32; seq_len * dim];
    let mut v_rows = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        for d in 0..dim {
            let mult = if d % 31 == 0 { 15.0 } else { 1.0 };
            k_rows[t * dim + d] = rng.next_normal_f32() * mult;
            v_rows[t * dim + d] = rng.next_normal_f32() * mult * 0.5;
        }
    }
    let dc_mean = compute_key_dc_mean(&k_rows, dim)?;

    // Verify joint pack_wht_kv4_row_with_sketch and zero-alloc pack_wht_kv4_and_sketch_into_rotated
    // are 100% bit-identical to standalone pack_wht_kv4_row + pack_wht_2bit_sketch_row.
    let mut keys_native = vec![0.0f32; seq_len * dim];
    let mut vals_native = vec![0.0f32; seq_len * dim];
    let mut k_double_k3 = vec![0.0f32; seq_len * dim];
    let mut v_double_v2 = vec![0.0f32; seq_len * dim];

    let mut w_sep = vec![0u32; kv4_words];
    let mut s_sep = vec![0u32; sk_words];
    let mut w_joint = vec![0u32; kv4_words];
    let mut s_joint = vec![0u32; sk_words];
    let mut w_zalloc = vec![0u32; kv4_words];
    let mut s_zalloc = vec![0u32; sk_words];
    let mut rot_scratch = vec![0.0f32; dim];

    for t in 0..seq_len {
        let kr = &k_rows[t * dim..(t + 1) * dim];
        let vr = &v_rows[t * dim..(t + 1) * dim];

        pack_wht_kv4_row(kr, Some(&dc_mean), block_size, &mut w_sep)?;
        pack_wht_2bit_sketch_row(kr, Some(&dc_mean), block_size, &mut s_sep)?;
        pack_wht_kv4_row_with_sketch(kr, Some(&dc_mean), block_size, &mut w_joint, &mut s_joint)?;
        pack_wht_kv4_and_sketch_into_rotated(
            kr,
            Some(&dc_mean),
            block_size,
            &mut rot_scratch,
            &mut w_zalloc,
            Some(&mut s_zalloc),
        )?;
        assert_eq!(w_sep, w_joint);
        assert_eq!(s_sep, s_joint);
        assert_eq!(w_sep, w_zalloc);
        assert_eq!(s_sep, s_zalloc);

        unpack_wht_kv4_row(
            &w_joint,
            Some(&dc_mean),
            dim,
            block_size,
            &mut keys_native[t * dim..(t + 1) * dim],
        )?;
        pack_wht_kv4_row(vr, None, block_size, &mut w_joint)?;
        unpack_wht_kv4_row(
            &w_joint,
            None,
            dim,
            block_size,
            &mut vals_native[t * dim..(t + 1) * dim],
        )?;

        // Double-quantized path: WHT-KV4 -> unrotated K3/V2 re-quantization.
        k_double_k3[t * dim..(t + 1) * dim].copy_from_slice(&roundtrip_uniform_sym(
            &keys_native[t * dim..(t + 1) * dim],
            3,
        ));
        v_double_v2[t * dim..(t + 1) * dim].copy_from_slice(&roundtrip_uniform_sym(
            &vals_native[t * dim..(t + 1) * dim],
            1,
        ));
    }

    let mut kl_native = 0.0f64;
    let mut kl_double = 0.0f64;
    let mut mse_native = 0.0f64;
    let mut mse_double = 0.0f64;
    for _ in 0..32usize {
        let q: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 0.5)
            .take(dim)
            .collect();
        let (p_ref, o_ref) = dense_attention_f32(&q, &k_rows, &v_rows, scale);
        let (p_nat, o_nat) = dense_attention_f32(&q, &keys_native, &vals_native, scale);
        let (p_dbl, o_dbl) = dense_attention_f32(&q, &k_double_k3, &v_double_v2, scale);
        kl_native += kl_divergence(&p_ref, &p_nat);
        kl_double += kl_divergence(&p_ref, &p_dbl);
        for d in 0..dim {
            mse_native += f64::from(o_nat[d] - o_ref[d]).powi(2);
            mse_double += f64::from(o_dbl[d] - o_ref[d]).powi(2);
        }
    }
    let kl_blowup = kl_double / kl_native;
    let mse_blowup = mse_double / mse_native;
    let dim_f64 = usize_to_f64(dim)?;
    println!(
        "L197.A double-quant regression: KL_native={:.6}, KL_K3V2={:.6} ({kl_blowup:.2}x blowup) | \
         MSE_native={:.6}, MSE_K3V2={:.6} ({mse_blowup:.2}x blowup)",
        kl_native / 32.0,
        kl_double / 32.0,
        mse_native / (32.0 * dim_f64),
        mse_double / (32.0 * dim_f64),
    );
    assert!(
        kl_blowup > 6.0 && mse_blowup > 10.0,
        "native WHT-KV4 must avoid K3V2 double-quant blowup: KL ratio={kl_blowup}, MSE ratio={mse_blowup}"
    );
    Ok(())
}

#[test]
fn test_wht_2bit_page_sketch_needle_in_1024_pages_rank_one() -> TestResult {
    let num_pages = 1_024usize;
    let page_len = 64usize;
    let total_tokens = num_pages * page_len; // 65,536 far tokens
    let dim = 128usize;
    let block_size = 128usize;
    let sk_words = wht_sketch_2bit_words_for_elements(dim);
    assert_eq!(sk_words, 9);

    let target_page = 731usize;
    let target_offset = 43usize;
    let target_token = target_page * page_len + target_offset;

    let mut rng = DetRng::new(0x197A_6553);
    let dc_mean: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 4.0)
        .take(dim)
        .collect();
    let q: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32())
        .take(dim)
        .collect();

    let mut all_sketches = vec![0u32; total_tokens * sk_words];
    let mut row = vec![0.0f32; dim];
    for t in 0..total_tokens {
        if t == target_token {
            // Plant target needle aligned with query (+ small noise + heavy DC mean).
            for d in 0..dim {
                row[d] = dc_mean[d] + q[d] * 1.15 + rng.next_normal_f32() * 0.25;
            }
        } else {
            for d in 0..dim {
                let outlier = if d == 11 || d == 77 { 8.0 } else { 1.0 };
                row[d] = dc_mean[d] + rng.next_normal_f32() * outlier;
            }
        }
        pack_wht_2bit_sketch_row(
            &row,
            Some(&dc_mean),
            block_size,
            &mut all_sketches[t * sk_words..(t + 1) * sk_words],
        )?;
    }

    let mut q_rot = q;
    flm_quant::wht_kv::wht_rotate_row_inplace(&mut q_rot, block_size)?;
    let q_group = [q_rot.as_slice()];

    let mut scores = Vec::with_capacity(num_pages);
    for p in 0..num_pages {
        let start = p * page_len * sk_words;
        let end = start + page_len * sk_words;
        scores.push(score_far_page_max(
            &q_group,
            &all_sketches[start..end],
            sk_words,
            page_len,
        ));
    }

    let target_page_u32 = usize_to_u32(target_page)?;
    let top1 = select_topk_pages_ascending(&scores, 1)?;
    assert_eq!(
        top1,
        vec![target_page_u32],
        "expected needle page {target_page} ranked #1 / {num_pages}, got {top1:?}"
    );

    let top16 = select_topk_pages_ascending(&scores, 16)?;
    assert_eq!(top16.len(), 16);
    assert!(
        top16.windows(2).all(|w| w[0] < w[1]),
        "top-k must be strictly ascending"
    );
    assert!(top16.contains(&target_page_u32));

    // Deterministic tie-breaking & NaN safety.
    let tied = [1.0f32, 3.5, f32::NAN, 3.5, 2.0, 3.5, 1.0];
    assert_eq!(select_topk_pages_ascending(&tied, 2)?, vec![1, 3]);
    assert_eq!(select_topk_pages_ascending(&tied, 4)?, vec![1, 3, 4, 5]);
    Ok(())
}

#[test]
fn test_page_centroid_ln_page_len_exact_mass_preservation() -> TestResult {
    let dim = 128usize;
    let block_size = 128usize;
    let page_len = 64usize;
    let scale = inv_sqrt_dim(dim)?;
    let mut rng = DetRng::new(0x197A_CE07);

    let dc_mean: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 1.5)
        .take(dim)
        .collect();
    let q: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 0.6)
        .take(dim)
        .collect();
    let mut q_rot = q.clone();
    flm_quant::wht_kv::wht_rotate_row_inplace(&mut q_rot, block_size)?;
    let q_dot_mu = fold_dc_mean_query_bias(&q, &dc_mean);

    // Construct 8 pages (2 selected hot pages with diverse tokens, 6 unselected cold pages
    // where each cold page has identical tokens stored at bf16 precision) plus a partial page of len 37.
    let selected = [2usize, 5usize];
    let page_lengths = [
        page_len, page_len, page_len, page_len, page_len, page_len, page_len, 37,
    ];

    let mut dense_logits: Vec<f32> = Vec::new();
    let mut dense_v_rot: Vec<Vec<f32>> = Vec::new();
    let mut sparse_logits: Vec<f32> = Vec::new();
    let mut sparse_v_rot: Vec<Vec<f32>> = Vec::new();
    let mut nocentroid_logits: Vec<f32> = Vec::new();
    let mut nocentroid_v_rot: Vec<Vec<f32>> = Vec::new();

    for (p, &lp) in page_lengths.iter().enumerate() {
        if selected.contains(&p) {
            for _ in 0..lp {
                let k_rot: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 0.5)
                    .take(dim)
                    .collect();
                let v_rot: Vec<f32> = std::iter::repeat_with(|| rng.next_normal_f32() * 0.8)
                    .take(dim)
                    .collect();
                let dot: f32 = q_rot.iter().zip(k_rot.iter()).map(|(&a, &b)| a * b).sum();
                let logit = (q_dot_mu + dot) * scale;
                dense_logits.push(logit);
                dense_v_rot.push(v_rot.clone());
                sparse_logits.push(logit);
                sparse_v_rot.push(v_rot.clone());
                nocentroid_logits.push(logit);
                nocentroid_v_rot.push(v_rot);
            }
        } else {
            // Identical bf16-representable key and value across all lp tokens of this cold page.
            let k_const: Vec<f32> = std::iter::repeat_with(|| {
                bf16_bits_to_f32(f32_to_bf16_bits(rng.next_normal_f32() * 0.6))
            })
            .take(dim)
            .collect();
            let v_const: Vec<f32> = std::iter::repeat_with(|| {
                bf16_bits_to_f32(f32_to_bf16_bits(rng.next_normal_f32() * 1.1))
            })
            .take(dim)
            .collect();
            let k_page: Vec<f32> = k_const.repeat(lp);
            let v_page: Vec<f32> = v_const.repeat(lp);
            let centroid = PageCentroid::from_rotated_page(&k_page, &v_page, dim)?;
            assert_eq!(centroid.page_len, usize_to_u32(lp)?);

            for _ in 0..lp {
                let dot: f32 = q_rot.iter().zip(k_const.iter()).map(|(&a, &b)| a * b).sum();
                dense_logits.push((q_dot_mu + dot) * scale);
                dense_v_rot.push(v_const.clone());
            }

            let c_logit = centroid_logit(
                &q_rot,
                q_dot_mu,
                &centroid.k_mean_rot_bf16,
                scale,
                centroid.page_len,
            );
            sparse_logits.push(c_logit);
            let mut c_v = vec![0.0f32; dim];
            axpy_centroid_v(1.0, &centroid.v_mean_rot_bf16, &mut c_v);
            sparse_v_rot.push(c_v);
        }
    }

    let eval_out = |logits: &[f32], vs: &[Vec<f32>]| -> Result<Vec<f32>, Box<dyn Error>> {
        let probs = softmax_f64(logits);
        let mut acc = vec![0.0f32; dim];
        for (prob, vr) in probs.iter().zip(vs.iter()) {
            let w = f64_to_f32_lossy(*prob, 0.0);
            for (a, &v) in acc.iter_mut().zip(vr.iter()) {
                *a += w * v;
            }
        }
        flm_quant::wht_kv::wht_unrotate_row_inplace(&mut acc, block_size)?;
        Ok(acc)
    };

    let out_dense = eval_out(&dense_logits, &dense_v_rot)?;
    let out_centroid = eval_out(&sparse_logits, &sparse_v_rot)?;
    let out_nocentroid = eval_out(&nocentroid_logits, &nocentroid_v_rot)?;

    let max_err_centroid = out_dense
        .iter()
        .zip(out_centroid.iter())
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
    let max_err_nocentroid = out_dense
        .iter()
        .zip(out_nocentroid.iter())
        .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));

    assert!(
        max_err_centroid < CENTROID_EXACT_TOL,
        "centroid +ln(P) compensation drifted: max_err={max_err_centroid} >= {CENTROID_EXACT_TOL}"
    );
    assert!(
        max_err_nocentroid > 0.1,
        "expected uncompensated sparse output to differ materially from dense, got {max_err_nocentroid}"
    );
    Ok(())
}
