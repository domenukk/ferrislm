// verification-level: V5
//! Gate R tests for parallel SIMD `Affine8` (`qmv_affine8`, `qmv_affine8_f16`, `qmm_affine8`),
//! parallel SIMD `MXFP4` (`qmv_mxfp4`, `qmm_mxfp4`), and native GGUF `GGML_TYPE_MXFP4 = 39`.

#![forbid(unsafe_code)]

use std::io::Write;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Result};
use flm_quant::{
    E2M1_TABLE, Estimator, GGUF_MXFP4_AFFINE8_BIAS_UNITS, GGUF_MXFP4_BLOCK_BYTES,
    GGUF_MXFP4_KVALUES, GGUF_MXFP4_QS_BYTES, GGUF_MXFP4_TYPE_ID, GgufTensorType, MXFP4_GROUP_SIZE,
    QuantizedShape, dequant_affine8, dequant_affine8_row_f16, dequant_gguf_mxfp4,
    dequant_gguf_mxfp4_block, dequant_gguf_tensor, dequant_mxfp4, ggml_e8m0_to_fp32_half,
    gguf_blocks::vec_dot_gguf,
    gguf_mxfp4_nibble_to_affine8_code, gguf_mxfp4_to_quantized_mat,
    matmul::{peak_matmul_workers, reset_peak_matmul_workers},
    packed_affine8_row_words, qmm_affine8, qmm_mxfp4, qmv_affine8, qmv_affine8_f16, qmv_mxfp4,
    quantize_affine8, quantize_gguf_mxfp4_block, quantize_mxfp4,
    strata::{STRATA_TYPE_MXFP4, strata_type_row_bytes},
};

const PARITY_TOL: f32 = 1e-4;
const RAND_SCALE_U16_DIV: f32 = 32_768.0;
const TEST_SEED_AFFINE8: u64 = 0xA8F1_0001_5EED;
const TEST_SEED_MXFP4: u64 = 0x39F4_0002_5EED;
const TEST_E8M0_TWO: u8 = 128;
const GPT_OSS_HIDDEN: usize = 2880;

fn gen_seeded_f32(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let [lo, hi, ..] = rng.next().to_le_bytes();
        let bits = u16::from_le_bytes([lo, hi]);
        let centered = (f32::from(bits) / RAND_SCALE_U16_DIV) - 1.0_f32;
        out.push(centered * scale);
    }
    out
}

fn scalar_matmul_ref(
    weights_f32: &[f32],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    num_tokens: usize,
) -> Vec<f32> {
    let mut y = vec![0.0_f32; num_tokens * out_features];
    for (x_tok, y_tok) in x
        .chunks_exact(in_features)
        .zip(y.chunks_exact_mut(out_features))
    {
        for (w_row, dst) in weights_f32.chunks_exact(in_features).zip(y_tok.iter_mut()) {
            let mut acc = 0.0_f32;
            for (&w, &xv) in w_row.iter().zip(x_tok.iter()) {
                acc += w * xv;
            }
            *dst = acc;
        }
    }
    y
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f32;
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite(), "{label}: non-finite actual at {idx}: {a}");
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
        }
    }
    assert!(
        max_abs <= tol,
        "{label}: max_abs_diff {max_abs:.6e} exceeds tol {tol:.6e}"
    );
}

#[test]
fn test_affine8_parallel_and_qmm_parity() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(TEST_SEED_AFFINE8);

    // Covers: parallel multi-core large shape (512x512 >= MIN_PARALLEL_WORDS), group sizes 64/32/16,
    // exact-multiple-of-4 tail group (100 % 64 = 36), and non-multiple-of-4 partial tail (135 % 64 = 7).
    let cases: &[(usize, usize, usize, &[usize])] = &[
        (512, 512, 64, &[1, 4, 7]),
        (256, 512, 32, &[1, 5]),
        (128, 256, 16, &[1, 4]),
        (73, 100, 64, &[1, 3, 4, 5]),
        (96, 135, 64, &[1, 2, 4, 9]),
    ];

    reset_peak_matmul_workers();
    for &(out_f, in_f, gs, token_counts) in cases {
        let weights = gen_seeded_f32(&mut rng, out_f * in_f, 0.75);
        let qmat = quantize_affine8(&weights, out_f, in_f, gs, Estimator::RoundToNearest)?;
        let shape = QuantizedShape::new(out_f, in_f, gs);

        let mut deq_f32 = vec![0.0_f32; out_f * in_f];
        dequant_affine8(
            &qmat.w_q,
            &qmat.scales,
            &qmat.biases,
            out_f,
            in_f,
            gs,
            &mut deq_f32,
        )?;

        let wpr = packed_affine8_row_words(in_f);
        let gpr = shape.groups_per_row();
        let mut deq_f16 = vec![0.0_f32; out_f * in_f];
        for (((w_row, s_row), b_row), out_row) in qmat
            .w_q
            .chunks_exact(wpr)
            .zip(qmat.scales_f16.chunks_exact(gpr))
            .zip(qmat.biases_f16.chunks_exact(gpr))
            .zip(deq_f16.chunks_exact_mut(in_f))
        {
            dequant_affine8_row_f16(w_row, s_row, b_row, gs, out_row)?;
        }

        let x_one = gen_seeded_f32(&mut rng, in_f, 1.0);
        let ref_one_f32 = scalar_matmul_ref(&deq_f32, &x_one, out_f, in_f, 1);
        let ref_one_f16 = scalar_matmul_ref(&deq_f16, &x_one, out_f, in_f, 1);

        let mut y_f32 = vec![0.0_f32; out_f];
        qmv_affine8(
            &qmat.w_q,
            &qmat.scales,
            &qmat.biases,
            &x_one,
            shape,
            &mut y_f32,
        )?;
        assert_close(
            &y_f32,
            &ref_one_f32,
            PARITY_TOL,
            &format!("qmv_affine8 [{out_f}x{in_f} gs={gs}]"),
        );

        let mut y_f16 = vec![0.0_f32; out_f];
        qmv_affine8_f16(
            &qmat.w_q,
            &qmat.scales_f16,
            &qmat.biases_f16,
            &x_one,
            shape,
            &mut y_f16,
        )?;
        assert_close(
            &y_f16,
            &ref_one_f16,
            PARITY_TOL,
            &format!("qmv_affine8_f16 [{out_f}x{in_f} gs={gs}]"),
        );

        for &num_tokens in token_counts {
            let x_batch = gen_seeded_f32(&mut rng, num_tokens * in_f, 1.0);
            let ref_batch = scalar_matmul_ref(&deq_f32, &x_batch, out_f, in_f, num_tokens);
            // Also verify oversized output buffer support.
            let mut y_batch = vec![f32::NAN; num_tokens * out_f + 7];
            qmm_affine8(
                &qmat.w_q,
                &qmat.scales,
                &qmat.biases,
                &x_batch,
                shape,
                num_tokens,
                &mut y_batch,
            )?;
            let y_active = y_batch
                .get(..num_tokens * out_f)
                .ok_or_else(|| Error::Quant("y_batch slice out of bounds".to_owned()))?;
            assert_close(
                y_active,
                &ref_batch,
                PARITY_TOL,
                &format!("qmm_affine8 [{out_f}x{in_f} gs={gs} m={num_tokens}]"),
            );
        }
    }

    if flm_common::parallelism::CpuThreadPool::global_num_threads() > 1 {
        assert!(
            peak_matmul_workers() >= 1,
            "expected multi-core worker dispatch on 512x512 Affine8 matmul"
        );
    }

    // Parallel SIMD MXFP4 qmv + qmm parity check.
    let mxfp4_out = 512;
    let mxfp4_in = 512;
    let mxfp4_tokens = 7;
    let mxfp4_weights = gen_seeded_f32(&mut rng, mxfp4_out * mxfp4_in, 1.0);
    let mxfp4_mat = quantize_mxfp4(&mxfp4_weights, mxfp4_out, mxfp4_in)?;
    let mut mxfp4_deq = vec![0.0_f32; mxfp4_out * mxfp4_in];
    dequant_mxfp4(
        &mxfp4_mat.w_q,
        &mxfp4_mat.scales_e8m0,
        mxfp4_out,
        mxfp4_in,
        &mut mxfp4_deq,
    )?;

    let x_mxfp4 = gen_seeded_f32(&mut rng, mxfp4_tokens * mxfp4_in, 1.0);
    let x_first = x_mxfp4
        .get(..mxfp4_in)
        .ok_or_else(|| Error::Quant("x_mxfp4 first token slice error".to_owned()))?;
    let ref_mxfp4_1 = scalar_matmul_ref(&mxfp4_deq, x_first, mxfp4_out, mxfp4_in, 1);
    let mut y_mxfp4_1 = vec![0.0_f32; mxfp4_out];
    qmv_mxfp4(
        &mxfp4_mat.w_q,
        &mxfp4_mat.scales_e8m0,
        x_first,
        mxfp4_out,
        mxfp4_in,
        &mut y_mxfp4_1,
    )?;
    assert_close(&y_mxfp4_1, &ref_mxfp4_1, PARITY_TOL, "qmv_mxfp4 [512x512]");

    let ref_mxfp4_m = scalar_matmul_ref(&mxfp4_deq, &x_mxfp4, mxfp4_out, mxfp4_in, mxfp4_tokens);
    let mut y_mxfp4_m = vec![0.0_f32; mxfp4_tokens * mxfp4_out];
    qmm_mxfp4(
        &mxfp4_mat.w_q,
        &mxfp4_mat.scales_e8m0,
        &x_mxfp4,
        mxfp4_out,
        mxfp4_in,
        mxfp4_tokens,
        &mut y_mxfp4_m,
    )?;
    assert_close(
        &y_mxfp4_m,
        &ref_mxfp4_m,
        PARITY_TOL,
        "qmm_mxfp4 [512x512 m=7]",
    );
    Ok(())
}

#[test]
fn test_gguf_mxfp4_type39() -> Result<()> {
    assert_eq!(GGUF_MXFP4_TYPE_ID, 39);
    assert_eq!(STRATA_TYPE_MXFP4, 39);
    let parsed = GgufTensorType::from_u32(GGUF_MXFP4_TYPE_ID)?;
    assert_eq!(parsed, GgufTensorType::Mxfp4);
    assert_eq!(parsed.to_u32(), GGUF_MXFP4_TYPE_ID);
    assert_eq!(
        parsed.block_traits(),
        (MXFP4_GROUP_SIZE, 5, GGUF_MXFP4_BLOCK_BYTES)
    );
    let expected_row_bytes = GPT_OSS_HIDDEN.div_euclid(MXFP4_GROUP_SIZE) * GGUF_MXFP4_BLOCK_BYTES;
    assert_eq!(
        parsed.byte_len_for_numel(GPT_OSS_HIDDEN)?,
        expected_row_bytes
    );
    assert_eq!(
        strata_type_row_bytes(STRATA_TYPE_MXFP4, GPT_OSS_HIDDEN)?,
        expected_row_bytes
    );

    // Verify exact `ggml` E8M0 half-scale semantics across subnormal and normal exponents.
    assert_eq!(ggml_e8m0_to_fp32_half(0).to_bits(), 0x0020_0000);
    assert_eq!(ggml_e8m0_to_fp32_half(1).to_bits(), 0x0040_0000);
    assert_eq!(ggml_e8m0_to_fp32_half(2).to_bits(), 1_u32 << 23);
    assert_eq!(ggml_e8m0_to_fp32_half(127).to_bits(), 0.5_f32.to_bits());
    assert_eq!(
        ggml_e8m0_to_fp32_half(TEST_E8M0_TWO).to_bits(),
        1.0_f32.to_bits()
    );

    // Verify split-half nibble ordering (`qs[j] & 0x0F -> elem[j]`, `qs[j] >> 4 -> elem[j + 16]`).
    let mut block = [0_u8; GGUF_MXFP4_BLOCK_BYTES];
    let [e_slot, qs_slice @ ..] = &mut block;
    *e_slot = TEST_E8M0_TWO; // half_scale = 1.0, full scale = 2.0
    for (j, slot) in qs_slice.iter_mut().enumerate() {
        let lo = u8::try_from(j).map_err(|e| Error::Quant(e.to_string()))?;
        let hi = u8::try_from(15 - j).map_err(|e| Error::Quant(e.to_string()))?;
        *slot = lo | (hi << 4);
    }

    let mut decoded_block = [0.0_f32; MXFP4_GROUP_SIZE];
    dequant_gguf_mxfp4_block(&block, &mut decoded_block);
    let half_s = ggml_e8m0_to_fp32_half(TEST_E8M0_TWO);
    let bias = half_s * GGUF_MXFP4_AFFINE8_BIAS_UNITS;
    let [_, qs_ref @ ..] = block;
    let (dec_lo, dec_hi) = decoded_block.split_at(GGUF_MXFP4_QS_BYTES);
    for (j, ((&packed, &got_lo), &got_hi)) in qs_ref
        .iter()
        .zip(dec_lo.iter())
        .zip(dec_hi.iter())
        .enumerate()
    {
        let e2m1_lo = *E2M1_TABLE
            .get(j)
            .ok_or_else(|| Error::Quant("E2M1 lo index out of bounds".to_owned()))?;
        let e2m1_hi = *E2M1_TABLE
            .get(15 - j)
            .ok_or_else(|| Error::Quant("E2M1 hi index out of bounds".to_owned()))?;
        let kv_lo = *GGUF_MXFP4_KVALUES
            .get(j)
            .ok_or_else(|| Error::Quant("kvalues lo index out of bounds".to_owned()))?;
        let kv_hi = *GGUF_MXFP4_KVALUES
            .get(15 - j)
            .ok_or_else(|| Error::Quant("kvalues hi index out of bounds".to_owned()))?;
        assert!(
            (got_lo - 2.0_f32 * e2m1_lo).abs() <= f32::EPSILON,
            "split-half low nibble mismatch at j={j}: got {got_lo}"
        );
        assert!(
            (got_hi - 2.0_f32 * e2m1_hi).abs() <= f32::EPSILON,
            "split-half high nibble mismatch at j={j}: got {got_hi}"
        );
        // Verify bit-exact Affine8 code identity: half_scale * code + (-12 * half_scale) == decoded.
        let recon_lo = half_s * f32::from(gguf_mxfp4_nibble_to_affine8_code(packed)) + bias;
        let recon_hi = half_s * f32::from(gguf_mxfp4_nibble_to_affine8_code(packed >> 4)) + bias;
        assert_eq!(recon_lo.to_bits(), (f32::from(kv_lo) * half_s).to_bits());
        assert_eq!(recon_hi.to_bits(), (f32::from(kv_hi) * half_s).to_bits());
    }

    // Verify gguf_mxfp4_to_quantized_mat + dequant_gguf_tensor + vec_dot_gguf parity on a 2D matrix.
    let mut rng = RomuDuoJrRand::with_seed(TEST_SEED_MXFP4);
    let out_f = 64;
    let in_f = 128;
    let raw_f32 = gen_seeded_f32(&mut rng, out_f * in_f, 1.5);
    let mut raw_gguf =
        Vec::with_capacity((out_f * in_f).div_euclid(MXFP4_GROUP_SIZE) * GGUF_MXFP4_BLOCK_BYTES);
    for chunk in raw_f32.as_chunks::<MXFP4_GROUP_SIZE>().0 {
        raw_gguf.extend_from_slice(&quantize_gguf_mxfp4_block(chunk));
    }

    let mut deq_via_gguf = vec![0.0_f32; out_f * in_f];
    dequant_gguf_mxfp4(&raw_gguf, &mut deq_via_gguf)?;
    let mut deq_via_dispatch = vec![0.0_f32; out_f * in_f];
    dequant_gguf_tensor(GgufTensorType::Mxfp4, &raw_gguf, &mut deq_via_dispatch)?;
    assert_eq!(deq_via_gguf, deq_via_dispatch);

    let qmat = gguf_mxfp4_to_quantized_mat(&raw_gguf, out_f, in_f)?;
    let mut deq_via_mat = vec![0.0_f32; out_f * in_f];
    dequant_mxfp4(&qmat.w_q, &qmat.scales_e8m0, out_f, in_f, &mut deq_via_mat)?;
    assert_close(
        &deq_via_mat,
        &deq_via_gguf,
        0.0,
        "gguf_mxfp4_to_quantized_mat bit-exact",
    );

    let x = gen_seeded_f32(&mut rng, in_f, 1.0);
    let mut y_qmv = vec![0.0_f32; out_f];
    qmv_mxfp4(&qmat.w_q, &qmat.scales_e8m0, &x, out_f, in_f, &mut y_qmv)?;
    let row_bytes = in_f.div_euclid(MXFP4_GROUP_SIZE) * GGUF_MXFP4_BLOCK_BYTES;
    for (r, (raw_row, &got_y)) in raw_gguf
        .chunks_exact(row_bytes)
        .zip(y_qmv.iter())
        .enumerate()
    {
        let dot_ref = vec_dot_gguf(GgufTensorType::Mxfp4, raw_row, &x)?;
        assert!(
            (got_y - dot_ref).abs() <= PARITY_TOL,
            "row {r}: qmv_mxfp4 {got_y} != vec_dot_gguf {dot_ref}"
        );
    }
    Ok(())
}

fn scalar_single_thread_affine8_baseline(
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    x: &[f32],
    shape: QuantizedShape,
    y: &mut [f32],
) {
    let words_per_row = packed_affine8_row_words(shape.in_features);
    let groups_per_row = shape.groups_per_row();
    let words_per_group = shape.group_size.div_euclid(4);
    for (r, y_out) in y.iter_mut().enumerate() {
        if let (Some(w_row), Some(s_row), Some(b_row)) = (
            w_q.get(r * words_per_row..(r + 1) * words_per_row),
            scales.get(r * groups_per_row..(r + 1) * groups_per_row),
            biases.get(r * groups_per_row..(r + 1) * groups_per_row),
        ) {
            let mut row_acc = 0.0_f32;
            for (g, (&scale, &bias)) in s_row.iter().zip(b_row.iter()).enumerate() {
                let elem_start = g * shape.group_size;
                let elem_end = (elem_start + shape.group_size).min(shape.in_features);
                let gw = (elem_end - elem_start).div_ceil(4);
                let w_start = g * words_per_group;
                if let Some(group_words) = w_row.get(w_start..w_start + gw) {
                    let mut dot_qx = 0.0_f32;
                    let mut sum_x = 0.0_f32;
                    for (w, &word) in group_words.iter().enumerate() {
                        let codes = flm_quant::unpack_u32_bytes_f32(word);
                        for (j, &q_val) in codes.iter().enumerate() {
                            if let Some(&x_val) = x.get(elem_start + w * 4 + j) {
                                dot_qx += q_val * x_val;
                                sum_x += x_val;
                            }
                        }
                    }
                    row_acc += scale * dot_qx + bias * sum_x;
                }
            }
            *y_out = row_acc;
        }
    }
}

#[test]
fn test_affine8_and_mxfp4_speedup_report() -> Result<()> {
    let (out_f, in_f, num_tokens, iters): (usize, usize, usize, u32) = if cfg!(debug_assertions) {
        (256, 256, 4, 2)
    } else {
        (8192, 2048, 8, 5)
    };
    let gs = 64;
    let mut rng = RomuDuoJrRand::with_seed(0xB34C_4001);
    let weights = gen_seeded_f32(&mut rng, out_f * in_f, 0.5);
    let qmat = quantize_affine8(&weights, out_f, in_f, gs, Estimator::RoundToNearest)?;
    let shape = QuantizedShape::new(out_f, in_f, gs);
    let x_batch = gen_seeded_f32(&mut rng, num_tokens * in_f, 1.0);
    let x_one = x_batch
        .get(..in_f)
        .ok_or_else(|| Error::Quant("x_one slice error".to_owned()))?;
    let mut y_base = vec![0.0_f32; out_f];
    let mut y_fast = vec![0.0_f32; out_f];
    let mut y_f16 = vec![0.0_f32; out_f];
    let mut y_qmm = vec![0.0_f32; num_tokens * out_f];

    // Warmup
    scalar_single_thread_affine8_baseline(
        &qmat.w_q,
        &qmat.scales,
        &qmat.biases,
        x_one,
        shape,
        &mut y_base,
    );
    qmv_affine8(
        &qmat.w_q,
        &qmat.scales,
        &qmat.biases,
        x_one,
        shape,
        &mut y_fast,
    )?;
    assert_close(&y_fast, &y_base, PARITY_TOL, "speedup report qmv parity");

    let t0 = flm_common::Instant::now();
    for _ in 0..iters {
        scalar_single_thread_affine8_baseline(
            &qmat.w_q,
            &qmat.scales,
            &qmat.biases,
            x_one,
            shape,
            &mut y_base,
        );
    }
    let base_ms = (t0.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    let t1 = flm_common::Instant::now();
    for _ in 0..iters {
        qmv_affine8(
            &qmat.w_q,
            &qmat.scales,
            &qmat.biases,
            x_one,
            shape,
            &mut y_fast,
        )?;
    }
    let fast_ms = (t1.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    let t2 = flm_common::Instant::now();
    for _ in 0..iters {
        qmv_affine8_f16(
            &qmat.w_q,
            &qmat.scales_f16,
            &qmat.biases_f16,
            x_one,
            shape,
            &mut y_f16,
        )?;
    }
    let f16_ms = (t2.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    let t3 = flm_common::Instant::now();
    for _ in 0..iters {
        qmm_affine8(
            &qmat.w_q,
            &qmat.scales,
            &qmat.biases,
            &x_batch,
            shape,
            num_tokens,
            &mut y_qmm,
        )?;
    }
    let qmm_ms = (t3.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    let mxfp4_mat = quantize_mxfp4(&weights, out_f, in_f)?;
    let mut y_mxfp4_vec = vec![0.0_f32; out_f];
    let mut y_mxfp4_batch = vec![0.0_f32; num_tokens * out_f];
    qmv_mxfp4(
        &mxfp4_mat.w_q,
        &mxfp4_mat.scales_e8m0,
        x_one,
        out_f,
        in_f,
        &mut y_mxfp4_vec,
    )?;
    let t4 = flm_common::Instant::now();
    for _ in 0..iters {
        qmv_mxfp4(
            &mxfp4_mat.w_q,
            &mxfp4_mat.scales_e8m0,
            x_one,
            out_f,
            in_f,
            &mut y_mxfp4_vec,
        )?;
    }
    let mxfp4_vec_ms = (t4.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);
    let t5 = flm_common::Instant::now();
    for _ in 0..iters {
        qmm_mxfp4(
            &mxfp4_mat.w_q,
            &mxfp4_mat.scales_e8m0,
            &x_batch,
            out_f,
            in_f,
            num_tokens,
            &mut y_mxfp4_batch,
        )?;
    }
    let mxfp4_batch_ms = (t5.elapsed().as_secs_f64() * 1000.0) / f64::from(iters);

    let num_tokens_u32 = u32::try_from(num_tokens).map_err(|e| Error::Quant(e.to_string()))?;
    let mut stdout = std::io::stdout().lock();
    writeln!(
        stdout,
        "AFFINE8_PERF shape={out_f}x{in_f} m={num_tokens} scalar_1t_ms={base_ms:.3} qmv_ms={fast_ms:.3} ({:.1}x) qmv_f16_ms={f16_ms:.3} ({:.1}x) qmm_ms={qmm_ms:.3} ({:.1}x vs m*scalar) mxfp4_qmv_ms={mxfp4_vec_ms:.3} mxfp4_qmm_ms={mxfp4_batch_ms:.3}",
        base_ms / fast_ms.max(1e-6),
        base_ms / f16_ms.max(1e-6),
        (base_ms * f64::from(num_tokens_u32)) / qmm_ms.max(1e-6),
    )
    .map_err(|e| Error::Quant(e.to_string()))?;
    Ok(())
}
