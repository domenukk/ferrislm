//! Accuracy and parity tests for `flm_quant::strata` codecs and SIMD kernels (`L189.A`).

use super::*;
use crate::{
    convert::f32_to_bf16_bits,
    iq4_nl::{BLOCK_IQ4_NL_BYTES, BlockIQ4_NL, quantize_row_iq4_nl},
    k_quants::{
        BLOCK_Q3_K_BYTES, BlockQ3_K, BlockQ8_K, QK_K, quantize_row_q3_k, quantize_row_q8_k,
    },
    q8_act::quantize_vec_q8_1,
};

const TEST_Q8_ELEMS: usize = 32;
const REL_L2_EPS: f32 = 1e-30;
const REL_L2_LIMIT: f32 = 1e-5;

fn idx_f32(idx: usize) -> f32 {
    f32::from(u16::try_from(idx).expect("test index fits u16"))
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = g - w;
        num = d.mul_add(d, num);
        den = w.mul_add(w, den);
    }
    (num / (den + REL_L2_EPS)).sqrt()
}

fn dot_ref(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f32, |acc, (&x, &y)| x.mul_add(y, acc))
}

fn dequant_q8_1_vec(blocks: &[crate::q8_act::BlockQ8_1]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * TEST_Q8_ELEMS);
    for blk in blocks {
        for &q in &blk.qs {
            out.push(blk.d * f32::from(q));
        }
    }
    out
}

fn dequant_q8_k_vec(blocks: &[BlockQ8_K]) -> Vec<f32> {
    let mut out = Vec::with_capacity(blocks.len() * QK_K);
    for blk in blocks {
        for &q in &blk.qs {
            out.push(blk.d * f32::from(q));
        }
    }
    out
}

fn block_q3k_to_raw(blocks: &[BlockQ3_K]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(blocks.len() * BLOCK_Q3_K_BYTES);
    for b in blocks {
        raw.extend_from_slice(&b.hmask);
        raw.extend_from_slice(&b.qs);
        raw.extend_from_slice(&b.scales);
        raw.extend_from_slice(&b.d.to_le_bytes());
    }
    raw
}

fn block_iq4_nl_to_raw(blocks: &[BlockIQ4_NL]) -> Vec<u8> {
    let mut raw = Vec::with_capacity(blocks.len() * BLOCK_IQ4_NL_BYTES);
    for b in blocks {
        raw.extend_from_slice(&b.d.to_le_bytes());
        raw.extend_from_slice(&b.qs);
    }
    raw
}

#[test]
fn q3_k_raw_dequant_and_dot_match_exact_f32_reference() {
    let n = 512usize;
    let rows = 8usize;
    let x: Vec<f32> = (0..n).map(|i| (idx_f32(i) * 0.13).sin() * 0.8).collect();
    let mut x_q8k = vec![BlockQ8_K::zeroed(); n.div_euclid(QK_K)];
    quantize_row_q8_k(&x, &mut x_q8k);
    let x_deq = dequant_q8_k_vec(&x_q8k);

    let mut all_raw = Vec::new();
    let mut ref_out = Vec::with_capacity(rows);
    for r in 0..rows {
        let w: Vec<f32> = (0..n)
            .map(|c| (idx_f32(r * 31 + c) * 0.07).cos() * 0.45)
            .collect();
        let mut blks = vec![BlockQ3_K::zeroed(); n.div_euclid(QK_K)];
        quantize_row_q3_k(&w, &mut blks);
        let raw = block_q3k_to_raw(&blks);

        let mut deq_raw = vec![0.0f32; n];
        let mut deq_struct = vec![0.0f32; n];
        dequant_q3_k_row_raw(&raw, &mut deq_raw);
        crate::k_quants::dequantize_row_q3_k(&blks, &mut deq_struct);
        assert_eq!(deq_raw, deq_struct, "Q3_K raw dequant must be bit-equal");

        ref_out.push(dot_ref(&deq_raw, &x_deq));
        all_raw.extend_from_slice(&raw);
    }

    let mut got = vec![0.0f32; rows];
    gemv_q3_k_q8_k(&all_raw, n, rows, &x_q8k, &mut got);
    let err = rel_l2(&got, &ref_out);
    assert!(err < REL_L2_LIMIT, "Q3_K dot rel_l2={err} exceeds limit");
}

#[test]
fn nvfp4_dequant_and_fused_swiglu_match_exact_f32_reference() {
    let ell = 256usize;
    let ff = 16usize;
    let x: Vec<f32> = (0..ell)
        .map(|i| (idx_f32(i) * 0.11).sin() * 0.7 + 0.1)
        .collect();
    let x_q8 = quantize_vec_q8_1(&x);
    let x_deq = dequant_q8_1_vec(&x_q8);

    let s_gate = 0.625f32;
    let s_up = 0.875f32;
    let mut gate_raw = Vec::new();
    let mut up_raw = Vec::new();
    let mut ref_mid = vec![0.0f32; ff];
    let row_bytes = ell.div_euclid(BLOCK_NVFP4_ELEMS) * BLOCK_NVFP4_BYTES;

    for (r, slot) in ref_mid.iter_mut().enumerate() {
        let wg: Vec<f32> = (0..ell)
            .map(|c| (idx_f32(r * 17 + c) * 0.09).sin() * 2.5)
            .collect();
        let wu: Vec<f32> = (0..ell)
            .map(|c| (idx_f32(r * 23 + c) * 0.05).cos() * 2.0)
            .collect();
        let (gb, _) = quantize_nvfp4_row(&wg);
        let (ub, _) = quantize_nvfp4_row(&wu);
        let mut dg = vec![0.0f32; ell];
        let mut du = vec![0.0f32; ell];
        assert!(dequant_nvfp4_row(&gb, 1.0, &mut dg).is_ok());
        assert!(dequant_nvfp4_row(&ub, 1.0, &mut du).is_ok());

        let g = dot_ref(&dg, &x_deq) * s_gate;
        let u = dot_ref(&du, &x_deq) * s_up;
        *slot = (g / (1.0 + (-g).exp())) * u;
        gate_raw.extend_from_slice(&gb);
        up_raw.extend_from_slice(&ub);
    }

    let mut got_mid = vec![0.0f32; ff];
    nvfp4_gate_up_swiglu_rows_q8_1(
        &gate_raw,
        &up_raw,
        row_bytes,
        &x_q8,
        s_gate,
        s_up,
        &mut got_mid,
    );
    let err = rel_l2(&got_mid, &ref_mid);
    assert!(
        err < REL_L2_LIMIT,
        "NVFP4 SwiGLU rel_l2={err} exceeds limit"
    );

    assert_eq!(ue4m3_half_to_f32(0x00), 0.0);
    assert_eq!(ue4m3_half_to_f32(0x7F), 0.0);
    assert_eq!(ue4m3_half_to_f32(0x38), 0.5);
    assert_eq!(fp8_e4m3fn_to_f32(0x7F), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32(0xFF), 0.0);
    assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
    assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
}

#[test]
fn q8_0_q4_0_iq4_nl_and_bf16_gemv_match_exact_f32_reference() {
    let n = 128usize;
    let rows = 11usize;
    let x: Vec<f32> = (0..n).map(|i| (idx_f32(i) * 0.19).cos() * 0.9).collect();
    let x_q8 = quantize_vec_q8_1(&x);
    let x_deq = dequant_q8_1_vec(&x_q8);

    let mut q8_all = Vec::new();
    let mut q4_all = Vec::new();
    let mut iq_all = Vec::new();
    let mut bf_all = Vec::new();
    let (mut ref_q8, mut ref_q4, mut ref_iq, mut ref_bf) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for r in 0..rows {
        let w: Vec<f32> = (0..n)
            .map(|c| (idx_f32(r * 13 + c) * 0.07).sin() * 0.6)
            .collect();

        let r8 = quantize_q8_0_row_raw(&w);
        let mut d8 = vec![0.0f32; n];
        dequant_q8_0_row_raw(&r8, &mut d8);
        ref_q8.push(dot_ref(&d8, &x_deq));
        q8_all.extend_from_slice(&r8);

        let r4 = quantize_q4_0_row_raw(&w);
        let mut d4 = vec![0.0f32; n];
        dequant_q4_0_row_raw(&r4, &mut d4);
        ref_q4.push(dot_ref(&d4, &x_deq));
        q4_all.extend_from_slice(&r4);

        let mut iq_blks = vec![BlockIQ4_NL::zeroed(); n.div_euclid(TEST_Q8_ELEMS)];
        quantize_row_iq4_nl(&w, &mut iq_blks);
        let riq = block_iq4_nl_to_raw(&iq_blks);
        let mut diq = vec![0.0f32; n];
        dequant_iq4_nl_row_raw(&riq, &mut diq);
        ref_iq.push(dot_ref(&diq, &x_deq));
        iq_all.extend_from_slice(&riq);

        let mut rbf = Vec::with_capacity(n * 2);
        for &v in &w {
            rbf.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
        let mut dbf = vec![0.0f32; n];
        dequant_bf16_row_le(&rbf, &mut dbf);
        ref_bf.push(dot_ref(&dbf, &x));
        bf_all.extend_from_slice(&rbf);
    }

    let (mut g8, mut g4, mut giq, mut gbf) = (
        vec![0.0f32; rows],
        vec![0.0f32; rows],
        vec![0.0f32; rows],
        vec![0.0f32; rows],
    );
    gemv_q8_0_q8_1(&q8_all, n, rows, &x_q8, &mut g8);
    gemv_q4_0_q8_1(&q4_all, n, rows, &x_q8, &mut g4);
    gemv_iq4_nl_q8_1(&iq_all, n, rows, &x_q8, &mut giq);
    gemv_bf16_f32(&bf_all, n, rows, &x, &mut gbf);

    assert!(rel_l2(&g8, &ref_q8) < REL_L2_LIMIT);
    assert!(rel_l2(&g4, &ref_q4) < REL_L2_LIMIT);
    assert!(rel_l2(&giq, &ref_iq) < REL_L2_LIMIT);
    assert!(rel_l2(&gbf, &ref_bf) < REL_L2_LIMIT);
}

#[test]
fn tiled_gemm_and_multi_expert_kernels_match_single_token_gemv() {
    let cols = 512usize;
    let rows = 37usize; // Exercises 8-row tiles, 4-row tile, and 1-row tail.
    let tokens = 7usize; // Exercises 4-token Q4_0x8 tiles + 3-token tail.
    let bpr = cols.div_euclid(TEST_Q8_ELEMS);
    let super_bpr = cols.div_euclid(QK_K);

    let mut x_f32_all = Vec::with_capacity(tokens * cols);
    let mut q8_1_tokens = Vec::with_capacity(tokens * bpr);
    let mut superblock_q8_k_tokens = vec![BlockQ8_K::zeroed(); tokens * super_bpr];
    for t in 0..tokens {
        let xt: Vec<f32> = (0..cols)
            .map(|c| (idx_f32(t * 29 + c) * 0.11).sin() * 0.75 + 0.05)
            .collect();
        q8_1_tokens.extend_from_slice(&quantize_vec_q8_1(&xt));
        quantize_row_q8_k(
            &xt,
            &mut superblock_q8_k_tokens[t * super_bpr..(t + 1) * super_bpr],
        );
        x_f32_all.extend_from_slice(&xt);
    }

    let (mut q8_w, mut q4_w, mut iq_w, mut q3_g, mut q3_u, mut bf_w) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    for r in 0..rows {
        let w: Vec<f32> = (0..cols)
            .map(|c| (idx_f32(r * 17 + c) * 0.09).cos() * 0.55)
            .collect();
        let w2: Vec<f32> = (0..cols)
            .map(|c| (idx_f32(r * 23 + c) * 0.06).sin() * 0.50)
            .collect();
        q8_w.extend_from_slice(&quantize_q8_0_row_raw(&w));
        q4_w.extend_from_slice(&quantize_q4_0_row_raw(&w));
        let mut iq_blks = vec![BlockIQ4_NL::zeroed(); bpr];
        quantize_row_iq4_nl(&w, &mut iq_blks);
        iq_w.extend_from_slice(&block_iq4_nl_to_raw(&iq_blks));
        let mut g_blks = vec![BlockQ3_K::zeroed(); super_bpr];
        let mut u_blks = vec![BlockQ3_K::zeroed(); super_bpr];
        quantize_row_q3_k(&w, &mut g_blks);
        quantize_row_q3_k(&w2, &mut u_blks);
        q3_g.extend_from_slice(&block_q3k_to_raw(&g_blks));
        q3_u.extend_from_slice(&block_q3k_to_raw(&u_blks));
        for &v in &w {
            bf_w.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
        }
    }

    let (mut y_q8, mut y_q4, mut y_bf) = (
        vec![0.0f32; tokens * rows],
        vec![0.0f32; tokens * rows],
        vec![0.0f32; tokens * rows],
    );
    gemm_q8_0_q8_1(&q8_w, cols, rows, tokens, &q8_1_tokens, &mut y_q8);
    gemm_q4_0_q8_1(&q4_w, cols, rows, tokens, &q8_1_tokens, &mut y_q4);
    gemm_bf16_f32(&bf_w, cols, rows, tokens, &x_f32_all, &mut y_bf);

    for t in 0..tokens {
        let xq = &q8_1_tokens[t * bpr..(t + 1) * bpr];
        let xf = &x_f32_all[t * cols..(t + 1) * cols];
        let (mut r8, mut r4, mut rbf) = (vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]);
        gemv_q8_0_q8_1(&q8_w, cols, rows, xq, &mut r8);
        gemv_q4_0_q8_1(&q4_w, cols, rows, xq, &mut r4);
        gemv_bf16_f32(&bf_w, cols, rows, xf, &mut rbf);
        assert!(rel_l2(&y_q8[t * rows..(t + 1) * rows], &r8) < REL_L2_LIMIT);
        assert!(rel_l2(&y_q4[t * rows..(t + 1) * rows], &r4) < REL_L2_LIMIT);
        assert!(rel_l2(&y_bf[t * rows..(t + 1) * rows], &rbf) < REL_L2_LIMIT);
    }

    // Active-group D & U parity (both Q8_0 and Q4_0).
    let inv_scale: Vec<f32> = (0..rows).map(|r| 0.5 + idx_f32(r) * 0.02).collect();
    for is_q4 in [false, true] {
        let mat = if is_q4 { &q4_w } else { &q8_w };
        let slices = [mat.as_slice(), mat.as_slice()];
        let mut out_d = vec![0.0f32; 2 * rows];
        gemv_active_groups_d(
            &slices,
            cols,
            rows,
            is_q4,
            &q8_1_tokens[..bpr],
            Some(&inv_scale),
            &mut out_d,
        );
        let mut single_ref = vec![0.0f32; rows];
        if is_q4 {
            gemv_q4_0_q8_1(mat, cols, rows, &q8_1_tokens[..bpr], &mut single_ref);
        } else {
            gemv_q8_0_q8_1(mat, cols, rows, &q8_1_tokens[..bpr], &mut single_ref);
        }
        let scaled_ref: Vec<f32> = single_ref
            .iter()
            .zip(inv_scale.iter())
            .map(|(&v, &s)| v * s)
            .collect();
        assert!(rel_l2(&out_d[..rows], &scaled_ref) < REL_L2_LIMIT);
        assert!(rel_l2(&out_d[rows..], &scaled_ref) < REL_L2_LIMIT);

        let mut out_u = vec![0.0f32; rows];
        gemv_active_groups_u(
            &slices,
            cols,
            rows,
            is_q4,
            &q8_1_tokens[..2 * bpr],
            &mut out_u,
        );
        let mut second_ref = vec![0.0f32; rows];
        if is_q4 {
            gemv_q4_0_q8_1(mat, cols, rows, &q8_1_tokens[bpr..2 * bpr], &mut second_ref);
        } else {
            gemv_q8_0_q8_1(mat, cols, rows, &q8_1_tokens[bpr..2 * bpr], &mut second_ref);
        }
        let sum_ref: Vec<f32> = single_ref
            .iter()
            .zip(second_ref.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        assert!(rel_l2(&out_u, &sum_ref) < REL_L2_LIMIT);
    }

    // Multi-token Q3_K SwiGLU & IQ4_NL down parity against single-token tiled sweeps.
    let q3_row_bytes = super_bpr * BLOCK_Q3_K_BYTES;
    let iq_row_bytes = bpr * BLOCK_IQ4_NL_BYTES;
    let x_ptrs: Vec<&[BlockQ8_K]> = (0..tokens)
        .map(|t| &superblock_q8_k_tokens[t * super_bpr..(t + 1) * super_bpr])
        .collect();
    let mut mid_multi = vec![0.0f32; tokens * rows];
    q3_k_gate_up_swiglu_multi_q8_k(&q3_g, &q3_u, q3_row_bytes, &x_ptrs, rows, &mut mid_multi);
    let mut dn_multi = vec![0.0f32; tokens * rows];
    iq4_nl_down_multi_q8_1(
        &iq_w,
        iq_row_bytes,
        &q8_1_tokens,
        tokens,
        rows,
        &mut dn_multi,
    );
    for t in 0..tokens {
        let mut mid_one = vec![0.0f32; rows];
        q3_k_gate_up_swiglu_rows_q8_k(&q3_g, &q3_u, q3_row_bytes, x_ptrs[t], &mut mid_one);
        assert!(rel_l2(&mid_multi[t * rows..(t + 1) * rows], &mid_one) < REL_L2_LIMIT);

        let mut dn_one = vec![0.0f32; rows];
        iq4_nl_down_rows_q8_1(
            &iq_w,
            iq_row_bytes,
            &q8_1_tokens[t * bpr..(t + 1) * bpr],
            &mut dn_one,
        );
        assert!(rel_l2(&dn_multi[t * rows..(t + 1) * rows], &dn_one) < REL_L2_LIMIT);
    }
}

#[test]
fn fast_q8_k_quantizer_matches_reference_bit_for_bit() {
    let n = QK_K * 4;
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let phase = (idx_f32(i) * 0.17).sin();
            if i % 97 == 0 {
                0.0
            } else if i % 53 == 0 {
                -1.0
            } else {
                phase * 2.35
            }
        })
        .collect();
    let mut ref_out = vec![BlockQ8_K::zeroed(); 4];
    let mut fast_out = vec![BlockQ8_K::zeroed(); 4];
    quantize_row_q8_k(&x, &mut ref_out);
    quantize_row_q8_k_fast(&x, &mut fast_out);
    assert_eq!(
        fast_out, ref_out,
        "quantize_row_q8_k_fast must be bit-identical to BlockQ8_K::quantize_superblock"
    );
}

#[test]
fn q8_0_gemm_and_iq4_nl_multi_match_single_token_bit_exact_across_k_strips() {
    // 2,560 cols = 80 blocks > 64-block L1D K-strip; 13 rows = 8 + 4 + 1 tail; 9 tokens = 4 + 4 + 1.
    let cols = 2_560usize;
    let rows = 13usize;
    let tokens = 9usize;
    let bpr = cols.div_euclid(TEST_Q8_ELEMS);

    let mut q8_1_tokens = Vec::with_capacity(tokens * bpr);
    for t in 0..tokens {
        let xt: Vec<f32> = (0..cols)
            .map(|c| {
                if (t + c) % 41 == 0 {
                    0.0
                } else {
                    (idx_f32((t * 37 + c) % 1024) * 0.09).sin() * 0.85
                }
            })
            .collect();
        q8_1_tokens.extend_from_slice(&quantize_vec_q8_1(&xt));
    }

    let mut q8_w = Vec::with_capacity(rows * bpr * BLOCK_Q8_0_RAW_BYTES);
    let mut iq_w = Vec::with_capacity(rows * bpr * BLOCK_IQ4_NL_BYTES);
    for r in 0..rows {
        let w: Vec<f32> = (0..cols)
            .map(|c| {
                if r == 2 {
                    0.0
                } else {
                    let sign = if r.is_multiple_of(2) { 1.0 } else { -1.0 };
                    sign * (idx_f32((r * 19 + c) % 1024) * 0.07).cos() * 0.65
                }
            })
            .collect();
        q8_w.extend_from_slice(&quantize_q8_0_row_raw(&w));
        let mut iq_blks = vec![BlockIQ4_NL::zeroed(); bpr];
        quantize_row_iq4_nl(&w, &mut iq_blks);
        iq_w.extend_from_slice(&block_iq4_nl_to_raw(&iq_blks));
    }

    let iq_row_bytes = bpr * BLOCK_IQ4_NL_BYTES;
    for batch in [1usize, 2, 3, 4, 5, 7, 8, 9] {
        let mut y_q8 = vec![0.0f32; batch * rows];
        gemm_q8_0_q8_1(
            &q8_w,
            cols,
            rows,
            batch,
            &q8_1_tokens[..batch * bpr],
            &mut y_q8,
        );

        let mut y_iq = vec![0.0f32; batch * rows];
        iq4_nl_down_multi_q8_1(
            &iq_w,
            iq_row_bytes,
            &q8_1_tokens[..batch * bpr],
            batch,
            rows,
            &mut y_iq,
        );

        for t in 0..batch {
            let xq = &q8_1_tokens[t * bpr..(t + 1) * bpr];
            let mut ref_q8 = vec![0.0f32; rows];
            gemv_q8_0_q8_1(&q8_w, cols, rows, xq, &mut ref_q8);
            for r in 0..rows {
                assert_eq!(
                    y_q8[t * rows + r].to_bits(),
                    ref_q8[r].to_bits(),
                    "q8_0 gemm vs gemv bit mismatch batch={batch} tok={t} row={r}"
                );
            }

            let mut ref_iq = vec![0.0f32; rows];
            iq4_nl_down_rows_q8_1(&iq_w, iq_row_bytes, xq, &mut ref_iq);
            let mut ref_iq_par = vec![0.0f32; rows];
            gemv_iq4_nl_q8_1(&iq_w, cols, rows, xq, &mut ref_iq_par);
            for r in 0..rows {
                assert_eq!(
                    y_iq[t * rows + r].to_bits(),
                    ref_iq[r].to_bits(),
                    "iq4_nl multi vs single bit mismatch batch={batch} tok={t} row={r}"
                );
                assert_eq!(
                    ref_iq_par[r].to_bits(),
                    ref_iq[r].to_bits(),
                    "iq4_nl parallel gemv vs serial bit mismatch batch={batch} tok={t} row={r}"
                );
            }
        }
    }
}
