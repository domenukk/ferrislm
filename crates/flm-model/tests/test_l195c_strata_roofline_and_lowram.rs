// verification-level: V5
//! `L195.C` numerical parity, roofline SIMD kernel, async `shared_expert` GPU overlap, and mobile
//! `12 GB` `Pixel Fold` `LowRamStream` clean-`mmap` verification suite.

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    Error, Result,
    memory_budget::{
        GIB_BYTES, MIB_BYTES, ResolvedStrataResidency, StrataDuChoice, StrataResidencyMode,
    },
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_model::strata::{
    StrataExpertFormat, StrataGpuPolicy, SyntheticStrataOptions,
    session::{StrataEngine, StrataLoadOptions},
    write_synthetic_strata_pack,
};
use flm_quant::{
    convert::{bf16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits},
    k_quants::{BLOCK_Q3_K_BYTES, BlockQ8_K, QK_K},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        BLOCK_Q4_0_RAW_BYTES, GDN_FAST_STATE_DIM, GdnHeadStepParams, dequant_q3_k_row_raw,
        dot_bf16_row_f32, gdn_update_head_s128, gemm_bf16_f32, gemm_q4_0_q8_1,
        gemv_active_groups_d, gemv_active_groups_u, gemv_bf16_f32, gemv_q3_k_q8_k, gemv_q4_0_q8_1,
        hc_mix_streams, q3_k_gate_up_swiglu_multi_q8_k, q3_k_gate_up_swiglu_rows_q8_k,
        quantize_q4_0_row_raw, quantize_row_q8_k_fast, strata_gemm_worker_count,
        strata_worker_count, vec_dot_q3_k_raw_q8_k, vec_dot_q4_0_raw_q8_1,
    },
};

const PARITY_TOL: f64 = 1.0e-5;
const GPU_LOGIT_TOL: f64 = 2.0e-3;
const FORCE_ALL_GPU_LOGIT_TOL: f64 = 1.5e-2;
const SEED_BF16: u64 = 0x195C_BF16_0001;
const SEED_Q3K: u64 = 0x195C_030B_0002;
const SEED_GDN: u64 = 0x195C_48D0_0003;
const SEED_PACK: u64 = 0x195C_F01D_0004;
const HC_DOWN_FULL_IN_COLS: usize = 10_240;
const HC_DOWN_TEST_ROWS: usize = 32;
const HC_DOWN_TEST_BATCH: usize = 21;
const ODD_BF16_COLS: usize = 37;
const ODD_BF16_ROWS: usize = 19;
const ODD_BF16_BATCH: usize = 17;
const Q3K_TEST_COLS: usize = 1_280;
const Q3K_TEST_ROWS: usize = 67;
const Q4_TEST_COLS: usize = 256;
const Q4_TEST_ROWS: usize = 35;
const GDN_TEST_STEPS: usize = 6;
const Q8_ELEMS: usize = 32;
const U16_NORM: f32 = 1.0 / 65_536.0;
const PIXEL_FOLD_TOTAL_RAM_MIB: u64 = 11_328;
const PIXEL_FOLD_AVAIL_RAM_MIB: u64 = 2_662;
const DESKTOP_TOTAL_RAM_GIB: u64 = 192;
const DESKTOP_AVAIL_RAM_GIB: u64 = 140;
const DESKTOP_VRAM_MIB: u64 = 1_468;

fn next_unit_01(rng: &mut RomuDuoJrRand) -> f32 {
    let [.., b6, b7] = rng.next().to_le_bytes();
    let raw16 = u16::from_le_bytes([b6, b7]);
    f32::from(raw16) * U16_NORM
}

fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    next_unit_01(rng) * 2.0 - 1.0
}

fn random_vec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    std::iter::repeat_with(|| next_unit_f32(rng) * scale)
        .take(len)
        .collect()
}

fn sub_slice<T>(slice: &[T], offset: usize, len: usize) -> Result<&[T]> {
    slice
        .get(offset..offset + len)
        .ok_or_else(|| Error::InvalidShape("test slice out of bounds".to_owned()))
}

fn sub_slice_mut<T>(slice: &mut [T], offset: usize, len: usize) -> Result<&mut [T]> {
    slice
        .get_mut(offset..offset + len)
        .ok_or_else(|| Error::InvalidShape("test mut slice out of bounds".to_owned()))
}

fn rel_l2(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let d = f64::from(a) - f64::from(e);
        diff_sq += d * d;
        ref_sq += f64::from(e) * f64::from(e);
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

fn make_bf16_matrix(rng: &mut RomuDuoJrRand, rows: usize, cols: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        let bits = f32_to_bf16_bits(next_unit_f32(rng) * 0.5);
        raw.extend_from_slice(&bits.to_le_bytes());
    }
    raw
}

fn ref_gemm_bf16_scalar(weights: &[u8], cols: usize, rows: usize, m: usize, x: &[f32]) -> Vec<f32> {
    let row_bytes = cols * 2;
    let mut out = vec![0.0f32; m * rows];
    for (x_row, out_tok) in x.chunks_exact(cols).zip(out.chunks_exact_mut(rows)).take(m) {
        for (w_row, dst) in weights.chunks_exact(row_bytes).zip(out_tok.iter_mut()) {
            let (pairs, _) = w_row.as_chunks::<2>();
            let mut acc = 0.0f32;
            for (&pair, &xv) in pairs.iter().zip(x_row.iter()) {
                let wv = bf16_bits_to_f32(u16::from_le_bytes(pair));
                acc = wv.mul_add(xv, acc);
            }
            *dst = acc;
        }
    }
    out
}

#[test]
fn l195c_bf16_register_fused_gemv_gemm_and_hc_simd_parity() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(SEED_BF16);

    for (cols, rows, m) in [
        (ODD_BF16_COLS, ODD_BF16_ROWS, ODD_BF16_BATCH),
        (HC_DOWN_FULL_IN_COLS, HC_DOWN_TEST_ROWS, HC_DOWN_TEST_BATCH),
    ] {
        let weights = make_bf16_matrix(&mut rng, rows, cols);
        let x = random_vec(&mut rng, m * cols, 1.0);
        let expected = ref_gemm_bf16_scalar(&weights, cols, rows, m, &x);

        let mut y_gemm = vec![0.0f32; m * rows];
        gemm_bf16_f32(&weights, cols, rows, m, &x, &mut y_gemm);
        let err_gemm = rel_l2(&y_gemm, &expected);
        assert!(
            err_gemm < PARITY_TOL,
            "gemm_bf16_f32 ({rows}x{cols}, m={m}) rel_l2={err_gemm} >= {PARITY_TOL}"
        );

        let mut y_seq = vec![0.0f32; m * rows];
        for (x_tok, y_tok) in x
            .chunks_exact(cols)
            .zip(y_seq.chunks_exact_mut(rows))
            .take(m)
        {
            gemv_bf16_f32(&weights, cols, rows, x_tok, y_tok);
        }
        assert_eq!(
            y_gemm, y_seq,
            "L2-blocked gemm_bf16_f32 must be 0-ULP bit-identical to per-token gemv_bf16_f32"
        );

        let dot0 = dot_bf16_row_f32(sub_slice(&weights, 0, cols * 2)?, sub_slice(&x, 0, cols)?);
        let exp0 = expected
            .first()
            .copied()
            .ok_or_else(|| Error::InvalidShape("empty expected".to_owned()))?;
        assert!(
            (f64::from(dot0) - f64::from(exp0)).abs() < 1.0e-3,
            "dot_bf16_row_f32 mismatch: got {dot0}, expected {exp0}"
        );
    }

    let streams = 4usize;
    let width = 259usize;
    let inv_hc = 0.25f32;
    let xn = random_vec(&mut rng, streams * width, 1.0);
    let up = random_vec(&mut rng, streams * width, 3.0);
    let mut mixed_simd = vec![0.0f32; width];
    hc_mix_streams(&xn, &up, streams, width, inv_hc, &mut mixed_simd);

    let mut mixed_ref = vec![0.0f32; width];
    for (xn_c, up_c) in xn
        .chunks_exact(width)
        .zip(up.chunks_exact(width))
        .take(streams)
    {
        for ((dst, &xv), &uv) in mixed_ref.iter_mut().zip(xn_c.iter()).zip(up_c.iter()) {
            let sig = 1.0f32 / (1.0f32 + (-uv).exp());
            *dst = (xv * sig).mul_add(inv_hc, *dst);
        }
    }
    let err_hc = rel_l2(&mixed_simd, &mixed_ref);
    assert!(
        err_hc < PARITY_TOL,
        "hc_mix_streams rel_l2={err_hc} >= {PARITY_TOL}"
    );
    Ok(())
}

fn make_q3k_matrix_with_extremes(
    rng: &mut RomuDuoJrRand,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    let blocks_per_row = cols.div_euclid(QK_K);
    let mut out = vec![0u8; rows * blocks_per_row * BLOCK_Q3_K_BYTES];
    let (blocks, _) = out.as_chunks_mut::<BLOCK_Q3_K_BYTES>();
    for (bi, blk) in blocks.iter_mut().enumerate() {
        if bi == 0 {
            blk.fill(0);
            let d_bits = f32_to_f16_bits(0.125);
            sub_slice_mut(blk.as_mut_slice(), 108, 2)?.copy_from_slice(&d_bits.to_le_bytes());
        } else {
            for b in sub_slice_mut(blk.as_mut_slice(), 0, 108)? {
                let [low_b, ..] = rng.next().to_le_bytes();
                *b = low_b;
            }
            let d_bits = f32_to_f16_bits((next_unit_01(rng) * 0.2) + 0.02);
            sub_slice_mut(blk.as_mut_slice(), 108, 2)?.copy_from_slice(&d_bits.to_le_bytes());
        }
    }
    Ok(out)
}

#[test]
fn l195c_direct_q3k_simd_zero_copy_q4_0_and_swiglu_parity() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(SEED_Q3K);

    let gate_w = make_q3k_matrix_with_extremes(&mut rng, Q3K_TEST_ROWS, Q3K_TEST_COLS)?;
    let up_w = make_q3k_matrix_with_extremes(&mut rng, Q3K_TEST_ROWS, Q3K_TEST_COLS)?;
    let bpr_q3 = Q3K_TEST_COLS.div_euclid(QK_K);
    let row_bytes = bpr_q3 * BLOCK_Q3_K_BYTES;

    let x0 = random_vec(&mut rng, Q3K_TEST_COLS, 1.5);
    let x1 = random_vec(&mut rng, Q3K_TEST_COLS, 1.5);
    let mut q8k_0 = vec![BlockQ8_K::zeroed(); bpr_q3];
    let mut q8k_1 = vec![BlockQ8_K::zeroed(); bpr_q3];
    quantize_row_q8_k_fast(&x0, &mut q8k_0);
    quantize_row_q8_k_fast(&x1, &mut q8k_1);

    let mut x0_q8k_f32 = Vec::with_capacity(Q3K_TEST_COLS);
    for blk in &q8k_0 {
        for &qv in &blk.qs {
            x0_q8k_f32.push(blk.d * f32::from(qv));
        }
    }
    let mut ref_gate = vec![0.0f32; Q3K_TEST_ROWS];
    let mut w_deq = vec![0.0f32; Q3K_TEST_COLS];
    for (w_row, dst) in gate_w.chunks_exact(row_bytes).zip(ref_gate.iter_mut()) {
        dequant_q3_k_row_raw(w_row, &mut w_deq);
        let mut acc = 0.0f32;
        for (&wv, &xv) in w_deq.iter().zip(x0_q8k_f32.iter()) {
            acc = wv.mul_add(xv, acc);
        }
        *dst = acc;
    }

    let mut simd_gate = vec![0.0f32; Q3K_TEST_ROWS];
    gemv_q3_k_q8_k(
        &gate_w,
        Q3K_TEST_COLS,
        Q3K_TEST_ROWS,
        &q8k_0,
        &mut simd_gate,
    );
    let err_q3k = rel_l2(&simd_gate, &ref_gate);
    assert!(
        err_q3k < PARITY_TOL,
        "direct SIMD gemv_q3_k_q8_k (including extremal sc=-32,q=-4) rel_l2={err_q3k} >= {PARITY_TOL}"
    );
    let dot_r0 = vec_dot_q3_k_raw_q8_k(sub_slice(&gate_w, 0, row_bytes)?, &q8k_0);
    let first_simd = simd_gate
        .first()
        .copied()
        .ok_or_else(|| Error::InvalidShape("empty simd_gate".to_owned()))?;
    assert_eq!(dot_r0.to_bits(), first_simd.to_bits());

    let mut swiglu_0 = vec![0.0f32; Q3K_TEST_ROWS];
    let mut swiglu_1 = vec![0.0f32; Q3K_TEST_ROWS];
    q3_k_gate_up_swiglu_rows_q8_k(&gate_w, &up_w, row_bytes, &q8k_0, &mut swiglu_0);
    q3_k_gate_up_swiglu_rows_q8_k(&gate_w, &up_w, row_bytes, &q8k_1, &mut swiglu_1);
    let mut swiglu_multi = vec![0.0f32; 2 * Q3K_TEST_ROWS];
    q3_k_gate_up_swiglu_multi_q8_k(
        &gate_w,
        &up_w,
        row_bytes,
        &[q8k_0.as_slice(), q8k_1.as_slice()],
        Q3K_TEST_ROWS,
        &mut swiglu_multi,
    );
    assert_eq!(
        sub_slice(&swiglu_multi, 0, Q3K_TEST_ROWS)?,
        swiglu_0.as_slice()
    );
    assert_eq!(
        sub_slice(&swiglu_multi, Q3K_TEST_ROWS, Q3K_TEST_ROWS)?,
        swiglu_1.as_slice()
    );

    let bpr_q4 = Q4_TEST_COLS.div_euclid(Q8_ELEMS);
    let q4_row_bytes = bpr_q4 * BLOCK_Q4_0_RAW_BYTES;
    let mut q4_weights = Vec::with_capacity(Q4_TEST_ROWS * q4_row_bytes);
    for _ in 0..Q4_TEST_ROWS {
        let tmp_row = random_vec(&mut rng, Q4_TEST_COLS, 1.0);
        q4_weights.extend_from_slice(&quantize_q4_0_row_raw(&tmp_row));
    }
    let x_q4 = random_vec(&mut rng, 2 * Q4_TEST_COLS, 1.0);
    let mut x_q8_1 = vec![BlockQ8_1::zeroed(); 2 * bpr_q4];
    quantize_row_q8_1(
        sub_slice(&x_q4, 0, Q4_TEST_COLS)?,
        sub_slice_mut(&mut x_q8_1, 0, bpr_q4)?,
    );
    quantize_row_q8_1(
        sub_slice(&x_q4, Q4_TEST_COLS, Q4_TEST_COLS)?,
        sub_slice_mut(&mut x_q8_1, bpr_q4, bpr_q4)?,
    );

    let x_q8_first = sub_slice(&x_q8_1, 0, bpr_q4)?;
    let mut y_q4_single = vec![0.0f32; Q4_TEST_ROWS];
    gemv_q4_0_q8_1(
        &q4_weights,
        Q4_TEST_COLS,
        Q4_TEST_ROWS,
        x_q8_first,
        &mut y_q4_single,
    );
    let mut y_q4_ref = vec![0.0f32; Q4_TEST_ROWS];
    for (w_row, dst) in q4_weights
        .chunks_exact(q4_row_bytes)
        .zip(y_q4_ref.iter_mut())
    {
        *dst = vec_dot_q4_0_raw_q8_1(w_row, x_q8_first);
    }
    let err_q4 = rel_l2(&y_q4_single, &y_q4_ref);
    assert!(
        err_q4 < 1.0e-6,
        "zero-copy gemv_q4_0_q8_1 rel_l2={err_q4} >= 1e-6"
    );

    let mut y_q4_batched = vec![0.0f32; 2 * Q4_TEST_ROWS];
    gemm_q4_0_q8_1(
        &q4_weights,
        Q4_TEST_COLS,
        Q4_TEST_ROWS,
        2,
        &x_q8_1,
        &mut y_q4_batched,
    );
    assert_eq!(
        sub_slice(&y_q4_batched, 0, Q4_TEST_ROWS)?,
        y_q4_single.as_slice()
    );

    let mut y_act_d = vec![0.0f32; Q4_TEST_ROWS];
    gemv_active_groups_d(
        &[q4_weights.as_slice()],
        Q4_TEST_COLS,
        Q4_TEST_ROWS,
        true,
        x_q8_first,
        None,
        &mut y_act_d,
    );
    assert_eq!(y_act_d, y_q4_single);

    let mut y_act_u = vec![0.0f32; Q4_TEST_ROWS];
    gemv_active_groups_u(
        &[q4_weights.as_slice()],
        Q4_TEST_COLS,
        Q4_TEST_ROWS,
        true,
        x_q8_first,
        &mut y_act_u,
    );
    assert_eq!(y_act_u, y_q4_single);
    Ok(())
}

#[derive(Clone, Copy)]
struct RefGdnInputs<'a> {
    q_h: &'a [f32],
    k_h: &'a [f32],
    v_h: &'a [f32],
    z_h: &'a [f32],
    dec: f32,
    beta: f32,
    norm_w: &'a [f32],
    eps: f32,
}

fn ref_gdn_step_s128_scalar(state: &mut [f32], inp: RefGdnInputs<'_>) -> Vec<f32> {
    let s = GDN_FAST_STATE_DIM;
    let mut sk = vec![0.0f32; s];
    for (&ki, st_row) in inp.k_h.iter().zip(state.chunks_exact_mut(s)).take(s) {
        for (sv, cell) in sk.iter_mut().zip(st_row.iter_mut()) {
            let decayed = *cell * inp.dec;
            *cell = decayed;
            *sv = decayed.mul_add(ki, *sv);
        }
    }
    let mut delta = vec![0.0f32; s];
    for ((dv, &vj), &sv) in delta.iter_mut().zip(inp.v_h.iter()).zip(sk.iter()) {
        *dv = (vj - sv) * inp.beta;
    }
    let mut out = vec![0.0f32; s];
    for ((&ki, &qi), st_row) in inp
        .k_h
        .iter()
        .zip(inp.q_h.iter())
        .zip(state.chunks_exact_mut(s))
        .take(s)
    {
        for ((cell, &dv), ov) in st_row.iter_mut().zip(delta.iter()).zip(out.iter_mut()) {
            let updated = ki.mul_add(dv, *cell);
            *cell = updated;
            *ov = updated.mul_add(qi, *ov);
        }
    }
    let sum_sq: f32 = out.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0f32 / (sum_sq * (1.0f32 / 128.0f32) + inp.eps).sqrt();
    let mut y = vec![0.0f32; s];
    for (((yv, &ov), &nw), &zv) in y
        .iter_mut()
        .zip(out.iter())
        .zip(inp.norm_w.iter())
        .zip(inp.z_h.iter())
    {
        let sig = 1.0f32 / (1.0f32 + (-zv).exp());
        *yv = ov * inv_rms * nw * sig;
    }
    y
}

#[test]
fn l195c_zero_spill_gdn_s128_and_worker_scaling_parity() {
    let mut rng = RomuDuoJrRand::with_seed(SEED_GDN);
    let s = GDN_FAST_STATE_DIM;
    let mut state_simd = vec![0.0f32; s * s];
    let mut state_ref = vec![0.0f32; s * s];

    let norm_w: Vec<f32> = std::iter::repeat_with(|| 0.8 + 0.4 * next_unit_01(&mut rng))
        .take(s)
        .collect();
    let mut norm_bytes = Vec::with_capacity(s * 4);
    for &w in &norm_w {
        norm_bytes.extend_from_slice(&w.to_le_bytes());
    }

    for step_idx in 0..GDN_TEST_STEPS {
        let q_h = random_vec(&mut rng, s, 0.25);
        let k_h = random_vec(&mut rng, s, 0.25);
        let v_h = random_vec(&mut rng, s, 1.0);
        let z_h = random_vec(&mut rng, s, 2.0);
        let dec = 0.85 + 0.1 * next_unit_01(&mut rng);
        let beta = 0.2 + 0.6 * next_unit_01(&mut rng);
        let eps = 1.0e-6f32;

        let mut y_simd = vec![0.0f32; s];
        gdn_update_head_s128(
            &mut state_simd,
            GdnHeadStepParams {
                q_h: &q_h,
                k_h: &k_h,
                v_h: &v_h,
                z_h: &z_h,
                dec,
                beta,
                ssm_norm_bytes: &norm_bytes,
                eps,
            },
            &mut y_simd,
        );
        let y_ref = ref_gdn_step_s128_scalar(
            &mut state_ref,
            RefGdnInputs {
                q_h: &q_h,
                k_h: &k_h,
                v_h: &v_h,
                z_h: &z_h,
                dec,
                beta,
                norm_w: &norm_w,
                eps,
            },
        );
        let err_y = rel_l2(&y_simd, &y_ref);
        let err_st = rel_l2(&state_simd, &state_ref);
        assert!(
            err_y < PARITY_TOL && err_st < PARITY_TOL,
            "step {step_idx}: gdn_update_head_s128 rel_l2(y)={err_y}, rel_l2(state)={err_st}"
        );
    }

    let w1 = strata_worker_count();
    let wm = strata_gemm_worker_count(16);
    assert_eq!(strata_gemm_worker_count(1), w1);
    assert!(wm >= w1);
}

fn pixel_fold_12gb_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            architecture: MemoryArchitecture::Unified,
            total_ram_bytes: PIXEL_FOLD_TOTAL_RAM_MIB * MIB_BYTES,
            available_budget_bytes: PIXEL_FOLD_AVAIL_RAM_MIB * MIB_BYTES,
            device_local_budget_bytes: PIXEL_FOLD_AVAIL_RAM_MIB * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

fn desktop_discrete_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            architecture: MemoryArchitecture::Discrete,
            total_ram_bytes: DESKTOP_TOTAL_RAM_GIB * GIB_BYTES,
            available_budget_bytes: DESKTOP_AVAIL_RAM_GIB * GIB_BYTES,
            device_local_budget_bytes: DESKTOP_VRAM_MIB * MIB_BYTES,
            pressure: MemoryPressure::Normal,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

#[test]
fn l195c_pixel_fold_clean_lm_head_mmap_and_overlapped_lowram_io_parity() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_PACK,
            nvfp4_ple: false,
        },
    )?;

    let res_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(desktop_discrete_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
            ..StrataLoadOptions::default()
        },
    )?;

    let fold_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(pixel_fold_12gb_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
            ..StrataLoadOptions::default()
        },
    )?;

    assert_eq!(
        fold_engine.fit_plan().residency,
        ResolvedStrataResidency::LowRamStream
    );
    assert!(
        fold_engine.fit_plan().keep_lm_head_resident,
        "12 GB Pixel Fold LowRamStream must enable keep_lm_head_resident clean mmap"
    );
    assert!(
        fold_engine.model().has_resident_lm_head(),
        "StrataWeightBackend::LowRamStream must map output.weight cleanly when keep_lm_head_resident is true"
    );
    let probe_state = fold_engine.model().new_session_state()?;
    assert!(
        !probe_state.has_lm_head_staging(),
        "clean-mmap lm_head must allocate 0 B anonymous lm_head_chunk buffer"
    );

    let mut tight_prof = pixel_fold_12gb_profile();
    tight_prof.memory.available_budget_bytes = 256 * MIB_BYTES;
    let tight_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(tight_prof),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
            ..StrataLoadOptions::default()
        },
    )?;
    assert!(!tight_engine.fit_plan().pin_latent_dense_mmap);

    let prompt: [u32; 6] = [11, 22, 33, 44, 55, 66];
    let mut res_sess = res_engine.new_session()?;
    let mut fold_sess = fold_engine.new_session()?;
    let mut tight_sess = tight_engine.new_session()?;

    let res_pf = res_sess.prefill(&prompt)?.to_vec();
    let fold_pf = fold_sess.prefill(&prompt)?.to_vec();
    let tight_pf = tight_sess.prefill(&prompt)?.to_vec();
    assert_eq!(
        fold_pf, res_pf,
        "Pixel Fold clean-mmap prefill must match ResidentFast bit-for-bit"
    );
    assert_eq!(
        tight_pf, res_pf,
        "unpinned parallel-IO prefill must match ResidentFast bit-for-bit"
    );

    let tok1 = flm_model::strata::session::argmax_tie_lowest(&res_pf);
    let res_d1 = res_sess.decode_step(tok1)?.to_vec();
    let fold_d1 = fold_sess.decode_step(tok1)?.to_vec();
    let tight_d1 = tight_sess.decode_step(tok1)?.to_vec();
    assert_eq!(fold_d1, res_d1);
    assert_eq!(tight_d1, res_d1);

    let reclaimed = fold_engine.trim_memory();
    assert!(
        reclaimed > 0,
        "trim_memory on clean-mmap LowRamStream must reclaim mapped bytes"
    );
    let tok2 = flm_model::strata::session::argmax_tie_lowest(&res_d1);
    let res_d2 = res_sess.decode_step(tok2)?.to_vec();
    let fold_d2 = fold_sess.decode_step(tok2)?.to_vec();
    assert_eq!(
        fold_d2, res_d2,
        "post-trim_memory decode must remain bit-exact"
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
fn l195c_vulkan_async_shared_expert_overlap_skips_pcie_lm_head_and_routers() -> Result<()> {
    const DISCRETE_AUTO_MAX_CPU_WORKERS: usize = 8;

    let require_gpu = std::env::var_os("FLM_REQUIRE_GPU").is_some();
    if !gpu_compute::vulkan::context::device::is_loader_available() {
        assert!(
            !require_gpu,
            "FLM_REQUIRE_GPU set but Vulkan loader missing"
        );
        return Ok(());
    }
    let dev: Arc<dyn gpu_compute::device::ComputeDevice> =
        match gpu_compute::vulkan::Context::builder()
            .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
            .build()
        {
            Ok(ctx) => Arc::new(ctx),
            Err(err) => {
                assert!(
                    !require_gpu,
                    "FLM_REQUIRE_GPU set but Vulkan init failed: {err}"
                );
                return Ok(());
            }
        };

    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: SEED_PACK ^ 0x55AA,
            nvfp4_ple: false,
        },
    )?;

    let prompt: [u32; 6] = [9, 18, 27, 36, 45, 54];
    let cpu_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(desktop_discrete_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
            ..StrataLoadOptions::default()
        },
    )?;
    let mut cpu_sess = cpu_engine.new_session()?;
    let cpu_pf = cpu_sess.prefill(&prompt)?.to_vec();
    let next_tok = flm_model::strata::session::argmax_tie_lowest(&cpu_pf);
    let cpu_dc = cpu_sess.decode_step(next_tok)?.to_vec();
    let next_tok2 = flm_model::strata::session::argmax_tie_lowest(&cpu_dc);
    let cpu_dc2 = cpu_sess.decode_step(next_tok2)?.to_vec();

    let vk_res_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(desktop_discrete_profile()),
            gpu_device: Some(Arc::clone(&dev)),
            gpu_policy: StrataGpuPolicy::Auto,
            ..StrataLoadOptions::default()
        },
    )?;
    let n_layers = vk_res_engine.geometry().n_layers;
    let res_gpu = vk_res_engine
        .model()
        .gpu()
        .ok_or_else(|| Error::Compute("expected active GPU on vk_res_engine".to_owned()))?;
    assert!(
        !res_gpu.has_gpu_lm_head(),
        "ResidentFast Auto must keep lm_head on CPU DDR5 instead of PCIe GPU"
    );
    assert_eq!(res_gpu.uploaded_router_count(), 0);
    assert_eq!(res_gpu.uploaded_latent_du_count(), 0);
    let expected_discrete_shared = if strata_worker_count() > DISCRETE_AUTO_MAX_CPU_WORKERS {
        0
    } else {
        n_layers
    };
    assert_eq!(
        res_gpu.uploaded_shared_expert_count(),
        expected_discrete_shared
    );

    let mut vk_res_sess = vk_res_engine.new_session()?;
    let vk_pf = vk_res_sess.prefill(&prompt)?.to_vec();
    let vk_dc = vk_res_sess.decode_step(next_tok)?.to_vec();
    if expected_discrete_shared == 0 {
        assert_eq!(vk_res_engine.gpu_dispatch_count(), 0);
        assert_eq!(vk_pf, cpu_pf);
        assert_eq!(vk_dc, cpu_dc);
    } else {
        assert!(vk_res_engine.gpu_dispatch_count() > 0);
        assert!(rel_l2(&vk_pf, &cpu_pf) < GPU_LOGIT_TOL);
        assert!(rel_l2(&vk_dc, &cpu_dc) < GPU_LOGIT_TOL);
    }

    let vk_fold_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(pixel_fold_12gb_profile()),
            gpu_device: Some(Arc::clone(&dev)),
            gpu_policy: StrataGpuPolicy::Auto,
            ..StrataLoadOptions::default()
        },
    )?;
    let fold_gpu = vk_fold_engine
        .model()
        .gpu()
        .ok_or_else(|| Error::Compute("expected active GPU on vk_fold_engine".to_owned()))?;
    assert!(!fold_gpu.has_gpu_lm_head());
    assert_eq!(fold_gpu.uploaded_router_count(), 0);
    assert_eq!(fold_gpu.uploaded_shared_expert_count(), n_layers);

    let mut vk_fold_sess = vk_fold_engine.new_session()?;
    let fold_pf = vk_fold_sess.prefill(&prompt)?.to_vec();
    let pf_dispatches = vk_fold_engine.gpu_dispatch_count();
    assert!(pf_dispatches > 0);
    let fold_dc = vk_fold_sess.decode_step(next_tok)?.to_vec();
    let dc1_dispatches = vk_fold_engine.gpu_dispatch_count();
    assert!(dc1_dispatches > pf_dispatches);
    let fold_dc2 = vk_fold_sess.decode_step(next_tok2)?.to_vec();
    assert!(vk_fold_engine.gpu_dispatch_count() > dc1_dispatches);
    assert!(rel_l2(&fold_pf, &cpu_pf) < GPU_LOGIT_TOL);
    assert!(rel_l2(&fold_dc, &cpu_dc) < GPU_LOGIT_TOL);
    assert!(rel_l2(&fold_dc2, &cpu_dc2) < GPU_LOGIT_TOL);

    let vk_force_engine = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 128,
            device_profile: Some(desktop_discrete_profile()),
            gpu_device: Some(Arc::clone(&dev)),
            gpu_policy: StrataGpuPolicy::ForceAll,
            ..StrataLoadOptions::default()
        },
    )?;
    let force_gpu = vk_force_engine
        .model()
        .gpu()
        .ok_or_else(|| Error::Compute("expected active GPU on vk_force_engine".to_owned()))?;
    assert!(force_gpu.has_gpu_lm_head());
    assert_eq!(force_gpu.uploaded_shared_expert_count(), n_layers);
    let mut vk_force_sess = vk_force_engine.new_session()?;
    let force_pf = vk_force_sess.prefill(&prompt)?.to_vec();
    let force_pf_d = vk_force_engine.gpu_dispatch_count();
    assert!(force_pf_d > 0);
    let force_dc = vk_force_sess.decode_step(next_tok)?.to_vec();
    assert!(vk_force_engine.gpu_dispatch_count() > force_pf_d);
    assert!(rel_l2(&force_pf, &cpu_pf) < FORCE_ALL_GPU_LOGIT_TOL);
    assert!(rel_l2(&force_dc, &cpu_dc) < FORCE_ALL_GPU_LOGIT_TOL);
    Ok(())
}
