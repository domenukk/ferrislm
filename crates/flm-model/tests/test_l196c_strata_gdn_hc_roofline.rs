// verification-level: V5
//! `L196.C` numerical parity, all-tier SIMD kernel (`AVX-512 BF16` `VDPBF16PS` / `AVX-512` /
//! `AVX2` / `NEON` `BFDOT` / `Scalar`), single-barrier fused operator (`HC`, `GDN`, `QSA`,
//! `SharedExpert`), physical-core worker scaling, and roofline micro-benchmark suite.

#![cfg(not(target_arch = "wasm32"))]

use std::io::Write as _;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    Error, Instant, Result,
    memory_budget::{GIB_BYTES, MIB_BYTES, StrataDuChoice, StrataResidencyMode},
    parallelism::{CpuThreadPool, CpuTopology, MAX_POOL_THREADS},
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_model::strata::{
    StrataExpertFormat, StrataGeometry, StrataGpuPolicy, StrataPleConfig, SyntheticStrataOptions,
    layout::{GdnTensorGroup, HcTensorGroup, LayerBytes, QsaTensorGroup, TensorSpan},
    ops_gdn::{GdnLayerState, GdnScratch, GdnStepCtx, gdn_layer_step, gdn_layer_step_with_arena},
    ops_hc_ple::{HcScratch, grouped_rms_norm_le, hc_read, hc_write},
    ops_qsa::{QsaLayerCtx, QsaLayerState, QsaScratch, StrataRopeFreqs, qsa_layer_step},
    session::{
        StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataSamplingParams,
        argmax_tie_lowest,
    },
    write_synthetic_strata_pack,
};
use flm_quant::{
    convert::{bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits},
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        BLOCK_Q4_0_RAW_BYTES, BLOCK_Q8_0_RAW_BYTES, CpuKernelTable, CpuKernelTier,
        GDN_FAST_STATE_DIM, GdnHeadStepParams, MIN_BYTES_PER_GEMV_WORKER, STRATA_TYPE_BF16,
        STRATA_TYPE_F16, STRATA_TYPE_F32, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, StrataMatvecJob,
        StrataSharedInput, SwigluPairSpec, dequant_q4_0_row_raw, dequant_q8_0_row_raw,
        f32_to_bf16_rne, gdn_update_head_s128_scalar, gemm_bf16_act, gemm_bf16_f32, gemm_q8_0_q8_1,
        gemv_bf16_act, gemv_bf16_f32, gemv_q4_0_f32, gemv_q4_0_q8_1, gemv_q8_0_f32, gemv_q8_0_q8_1,
        gemv_swiglu_pair, hc_mix_streams, matvec_multi_parallel,
        matvec_multi_parallel_with_epilogue, quantize_q4_0_row_raw, quantize_q8_0_row_raw,
        quantize_row_bf16, strata_gemm_worker_count, strata_worker_count,
        strata_worker_count_for_bytes, supported_tiers,
    },
};
const U16_SCALE: f32 = 1.0 / 65_536.0;
const Q8_ELEMS: usize = 32;
const BF16_B: usize = 2;
const F32_B: usize = 4;
const SPAN_ALIGN: usize = 64;
const RMS_EPS: f32 = 1.0e-6;
const F32_TOL: f64 = 1.0e-5;
const BF16_ACT_TOL: f64 = 4.0e-3;
const SOFTPLUS_CUT: f32 = 20.0;
const BF16_QNAN: u16 = 0x7FC0;
const INV_HC4: f32 = 0.25;
const INV_SQRT_S128: f32 = 0.088_388_346;
const US_PER_SEC: f64 = 1.0e6;
const US_TO_GB_DIV: f64 = 1.0e3;
const EDGE0_H: usize = 2_560;
const EDGE0_HC: usize = 4;
const EDGE0_HCD: usize = EDGE0_H * EDGE0_HC;
const EDGE0_LR: usize = 320;
const EDGE0_S: usize = 128;
const EDGE0_KH: usize = 16;
const EDGE0_VH: usize = 48;
const EDGE0_V: usize = EDGE0_S * EDGE0_VH;
const EDGE0_C: usize = 2 * EDGE0_S * EDGE0_KH + EDGE0_V;
const EDGE0_DC: usize = 4;
fn u01(rng: &mut RomuDuoJrRand) -> f32 {
    let [.., b6, b7] = rng.next().to_le_bytes();
    f32::from(u16::from_le_bytes([b6, b7])) * U16_SCALE
}
fn rvec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    std::iter::repeat_with(|| (u01(rng) * 2.0 - 1.0) * scale)
        .take(len)
        .collect()
}
fn affine_vec(rng: &mut RomuDuoJrRand, len: usize, base: f32, span: f32) -> Vec<f32> {
    std::iter::repeat_with(|| base + span * u01(rng))
        .take(len)
        .collect()
}
fn bf16_mat(rng: &mut RomuDuoJrRand, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    rvec(rng, rows * cols, scale)
        .into_iter()
        .flat_map(|v| f32_to_bf16_rne(v).to_le_bytes())
        .collect()
}
fn q_mat(rng: &mut RomuDuoJrRand, rows: usize, cols: usize, scale: f32, is_q4: bool) -> Vec<u8> {
    let enc = if is_q4 {
        quantize_q4_0_row_raw
    } else {
        quantize_q8_0_row_raw
    };
    std::iter::repeat_with(|| enc(&rvec(rng, cols, scale)))
        .take(rows)
        .flatten()
        .collect()
}
fn sub<T>(slice: &[T], start: usize, len: usize) -> &[T] {
    slice.get(start..start + len).unwrap_or(&[])
}
fn sub_mut<T>(slice: &mut [T], start: usize, len: usize) -> &mut [T] {
    slice.get_mut(start..start + len).unwrap_or(&mut [])
}
fn read_f32(bytes: &[u8], idx: usize) -> f32 {
    bytes
        .as_chunks::<F32_B>()
        .0
        .get(idx)
        .map_or(0.0, |&q| f32::from_le_bytes(q))
}
fn silu(val: f32) -> f32 {
    val / (1.0f32 + (-val).exp())
}
fn rel_err(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (mut ds, mut rs) = (0.0f64, 0.0f64);
    for (&av, &ev) in actual.iter().zip(expected) {
        assert!(av.is_finite() && ev.is_finite(), "non-finite: {av} vs {ev}");
        ds += (f64::from(av) - f64::from(ev)).powi(2);
        rs += f64::from(ev).powi(2);
    }
    (ds / rs.max(1.0e-30)).sqrt()
}
fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn idx_f32(val: usize) -> f32 {
    f32::from(u16::try_from(val).unwrap_or(u16::MIN))
}
fn sigmoid(val: f32) -> f32 {
    1.0f32 / (1.0f32 + (-val).exp())
}
fn deq_q8_1(blocks: &[BlockQ8_1]) -> Vec<f32> {
    blocks
        .iter()
        .flat_map(|blk| blk.qs.iter().map(move |&qv| blk.d * f32::from(qv)))
        .collect()
}
fn ref_bf16_mm(weights: &[u8], cols: usize, rows: usize, batch: usize, inp: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * rows];
    for (xt, yt) in inp
        .chunks_exact(cols)
        .zip(out.chunks_exact_mut(rows))
        .take(batch)
    {
        for (wr, dst) in weights.chunks_exact(cols * BF16_B).zip(yt.iter_mut()) {
            let mut acc = 0.0f32;
            for (&pair, &xv) in wr.as_chunks::<BF16_B>().0.iter().zip(xt) {
                acc = bf16_bits_to_f32(u16::from_le_bytes(pair)).mul_add(xv, acc);
            }
            *dst = acc;
        }
    }
    out
}
fn ref_q_mv(weights: &[u8], cols: usize, rows: usize, is_q4: bool, inp: &[f32]) -> Vec<f32> {
    let blk_b = if is_q4 {
        BLOCK_Q4_0_RAW_BYTES
    } else {
        BLOCK_Q8_0_RAW_BYTES
    };
    let mut deq = vec![0.0f32; cols];
    weights
        .chunks_exact(cols.div_euclid(Q8_ELEMS) * blk_b)
        .take(rows)
        .map(|wr| {
            if is_q4 {
                dequant_q4_0_row_raw(wr, &mut deq);
            } else {
                dequant_q8_0_row_raw(wr, &mut deq);
            }
            deq.iter()
                .zip(inp)
                .fold(0.0f32, |acc, (&wv, &xv)| wv.mul_add(xv, acc))
        })
        .collect()
}
const fn mv_job<'a>(ggml_type: u32, weights: &'a [u8], out: &'a mut [f32]) -> StrataMatvecJob<'a> {
    let out_rows = out.len();
    StrataMatvecJob {
        ggml_type,
        weights,
        out_rows,
        out,
    }
}
fn rms_ref(row: &mut [f32], wb: &[u8], eps: f32) {
    let sum_sq: f32 = row.iter().map(|&val| val * val).sum();
    let inv = 1.0f32 / (sum_sq / idx_f32(row.len()) + eps).sqrt();
    for (val, quad) in row.iter_mut().zip(wb.as_chunks::<F32_B>().0) {
        *val *= inv * f32::from_le_bytes(*quad);
    }
}
struct Blob(Vec<u8>);
impl Blob {
    fn push(&mut self, ggml_type: u32, ne0: usize, ne1: usize, data: &[u8]) -> TensorSpan {
        self.0
            .resize(self.0.len().div_ceil(SPAN_ALIGN) * SPAN_ALIGN, 0);
        let off = self.0.len();
        self.0.extend_from_slice(data);
        TensorSpan {
            file_offset: off as u64,
            rel_offset: off,
            packed_offset: off,
            byte_len: data.len(),
            ggml_type,
            ne0,
            ne1,
        }
    }
    fn q8(&mut self, rng: &mut RomuDuoJrRand, ne0: usize, ne1: usize, scale: f32) -> TensorSpan {
        self.push(
            STRATA_TYPE_Q8_0,
            ne0,
            ne1,
            &q_mat(rng, ne1, ne0, scale, false),
        )
    }
    fn bf16(&mut self, rng: &mut RomuDuoJrRand, ne0: usize, ne1: usize, scale: f32) -> TensorSpan {
        self.push(STRATA_TYPE_BF16, ne0, ne1, &bf16_mat(rng, ne1, ne0, scale))
    }
    fn f32s(&mut self, vals: &[f32]) -> TensorSpan {
        self.push(STRATA_TYPE_F32, vals.len(), 1, &f32_bytes(vals))
    }
}
struct OwnedGdnBufs {
    xq: Vec<BlockQ8_1>,
    qkv: Vec<f32>,
    gate: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    yv: Vec<f32>,
    yq: Vec<BlockQ8_1>,
}
impl OwnedGdnBufs {
    fn new(gm: &StrataGeometry) -> Self {
        Self {
            xq: vec![BlockQ8_1::zeroed(); gm.n_embd.div_euclid(Q8_ELEMS)],
            qkv: vec![0.0; gm.ssm_conv_channels],
            gate: vec![0.0; gm.ssm_value_dim],
            alpha: vec![0.0; gm.ssm_v_heads],
            beta: vec![0.0; gm.ssm_v_heads],
            yv: vec![0.0; gm.ssm_value_dim],
            yq: vec![BlockQ8_1::zeroed(); gm.ssm_value_dim.div_euclid(Q8_ELEMS)],
        }
    }
    fn as_scratch(&mut self) -> GdnScratch<'_> {
        GdnScratch {
            x_q8_1: &mut self.xq,
            qkv: &mut self.qkv,
            z: &mut self.gate,
            alpha: &mut self.alpha,
            beta: &mut self.beta,
            y: &mut self.yv,
            y_q8_1: &mut self.yq,
        }
    }
}
fn test_geom(embd: usize, lr: usize, kh: usize, vh: usize, top_k: usize) -> StrataGeometry {
    let val_dim = GDN_FAST_STATE_DIM * vh;
    let ple = StrataPleConfig {
        layers: Vec::new(),
        ngram_size: 3,
        heads_per_ngram: 8,
        total_heads: 16,
        head_dim: embd.div_euclid(16),
        conv_kernel: 4,
        hist_rows: 9,
        eos_token_id: 254,
        image_token_id: 255,
        layer_multipliers: vec![1, 3, 5],
        head_vocab_sizes: vec![17; 16],
        head_offsets: vec![0; 16],
    };
    StrataGeometry {
        n_embd: embd,
        n_layers: 4,
        trained_context_len: 4096,
        n_vocab: 256,
        rms_eps: RMS_EPS,
        rope_freq_base: 10_000_000.0,
        n_rot: 64,
        mrope_sections: [11, 11, 10, 0],
        recurrent_layers: vec![true, true, true, false],
        qsa_interval: 4,
        ssm_state_size: GDN_FAST_STATE_DIM,
        ssm_k_heads: kh,
        ssm_v_heads: vh,
        ssm_d_conv: EDGE0_DC,
        ssm_value_dim: val_dim,
        ssm_conv_channels: 2 * GDN_FAST_STATE_DIM * kh + val_dim,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 128,
        idx_q_heads: 4,
        idx_key_dim: 128,
        idx_block: 4,
        idx_top_k: top_k,
        hc_count: EDGE0_HC,
        hc_low_rank: lr,
        n_expert: 32,
        n_expert_used: 4,
        n_ff: 128,
        n_ff_shared: 128,
        ple,
        default_temp: 1.0,
        default_top_p: 0.95,
        default_top_k: 20,
        eos_token_id: 254,
        pad_token_id: 253,
        add_bos_token: false,
    }
}

#[test]
fn l196c_bf16_dpbf16_and_all_tiers_gemv_gemm_parity() {
    let mut rng = RomuDuoJrRand::with_seed(0x196C_BF16_0101);
    let tiers = supported_tiers();
    let mut specials = rvec(&mut rng, 197, 3.5);
    let edge_bits = [
        0u32,
        0x8000_0000,
        0x3F80_8000,
        0x3F81_8000,
        0x123,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0001,
    ];
    specials.extend(edge_bits.map(f32::from_bits));
    let ref_rne: Vec<u16> = specials.iter().map(|&val| f32_to_bf16_rne(val)).collect();
    for &tier in &tiers {
        let mut got = vec![0u16; specials.len()];
        CpuKernelTable::for_tier(tier).quantize_f32_to_bf16(&specials, &mut got);
        for ((&src, &gv), &rv) in specials.iter().zip(&got).zip(&ref_rne) {
            if src.is_nan() {
                assert_eq!(gv & BF16_QNAN, BF16_QNAN);
            } else {
                assert_eq!(gv, rv, "tier {tier:?} src={src}");
            }
        }
    }
    let (ok, on, om) = (99usize, 13usize, 5usize);
    let ow = bf16_mat(&mut rng, on, ok, 0.5);
    let ox = rvec(&mut rng, om * ok, 1.2);
    let mut oxb = vec![0u16; om * ok];
    quantize_row_bf16(&ox, &mut oxb);
    let ox_deq: Vec<f32> = oxb.iter().map(|&bits| bf16_bits_to_f32(bits)).collect();
    let ref_f32 = ref_bf16_mm(&ow, ok, on, om, &ox);
    let ref_bf = ref_bf16_mm(&ow, ok, on, om, &ox_deq);
    let (s8, s4) = (
        std::array::from_fn(|i| sub(&ow, i * ok * BF16_B, ok * BF16_B)),
        std::array::from_fn(|i| sub(&ow, i * ok * BF16_B, ok * BF16_B)),
    );
    let (x0, xb0) = (sub(&ox, 0, ok), sub(&oxb, 0, ok));
    for &tier in &tiers {
        let tbl = CpuKernelTable::for_tier(tier);
        let (g8, g4) = (
            tbl.qmv_tile8_bf16_f32(s8, x0),
            tbl.qmv_tile_bf16_f32(s4, x0),
        );
        let mm = tbl.qmm_tile_bf16_f32::<4>(s4, std::array::from_fn(|i| sub(&ox, i * ok, ok)));
        assert!(
            rel_err(&g8, sub(&ref_f32, 0, 8)) < F32_TOL
                && sub(&g8, 0, 4) == g4
                && mm.first() == Some(&g4)
        );
        assert_eq!(tbl.dot_bf16_f32(s8[0], x0).to_bits(), g8[0].to_bits());
        let (b8, b4) = (
            tbl.qmv_tile8_bf16_bf16(s8, xb0),
            tbl.qmv_tile_bf16_bf16(s4, xb0),
        );
        let bmm = tbl.qmm_tile_bf16_bf16::<4>(s4, std::array::from_fn(|i| sub(&oxb, i * ok, ok)));
        assert!(
            rel_err(&b8, sub(&ref_bf, 0, 8)) < F32_TOL
                && rel_err(&b8, sub(&ref_f32, 0, 8)) < BF16_ACT_TOL
        );
        assert!(sub(&b8, 0, 4) == b4 && bmm.first() == Some(&b4));
        assert_eq!(tbl.dot_bf16_bf16(s8[0], xb0).to_bits(), b8[0].to_bits());
    }
    for (cols, rows, batch) in [(EDGE0_HCD, EDGE0_LR, 3usize), (EDGE0_LR, EDGE0_HCD, 3usize)] {
        let (wm, xv) = (
            bf16_mat(&mut rng, rows, cols, 0.25),
            rvec(&mut rng, batch * cols, 1.0),
        );
        let mut xb = vec![0u16; batch * cols];
        quantize_row_bf16(&xv, &mut xb);
        let exp = ref_bf16_mm(&wm, cols, rows, batch, &xv);
        let (mut f32_batch, mut f32_single) = (vec![0.0; batch * rows], vec![0.0; rows]);
        let (mut act_batch, mut act_single) = (vec![0.0; batch * rows], vec![0.0; rows]);
        gemm_bf16_f32(&wm, cols, rows, batch, &xv, &mut f32_batch);
        gemv_bf16_f32(&wm, cols, rows, sub(&xv, 0, cols), &mut f32_single);
        gemm_bf16_act(&wm, cols, rows, batch, &xb, &mut act_batch);
        gemv_bf16_act(&wm, cols, rows, sub(&xb, 0, cols), &mut act_single);
        assert!(
            rel_err(&f32_batch, &exp) < F32_TOL
                && f32_single.as_slice() == sub(&f32_batch, 0, rows)
        );
        assert!(
            rel_err(&act_batch, &exp) < BF16_ACT_TOL
                && act_single.as_slice() == sub(&act_batch, 0, rows)
        );
    }
}

#[test]
fn l196c_multirow_q8_0_q4_0_and_f32_gemv_parity() {
    let mut rng = RomuDuoJrRand::with_seed(0x196C_0801_0202);
    let tiers = supported_tiers();
    for (cols, rows) in [(EDGE0_H, 29usize), (EDGE0_V, 19usize)] {
        let w8 = q_mat(&mut rng, rows, cols, 0.8, false);
        let w4 = q_mat(&mut rng, rows, cols, 0.8, true);
        let xv = rvec(&mut rng, 2 * cols, 1.3);
        let bpr = cols.div_euclid(Q8_ELEMS);
        let mut xq = vec![BlockQ8_1::zeroed(); 2 * bpr];
        let (x_first, x_second) = xv.split_at(cols);
        quantize_row_q8_1(x_first, sub_mut(&mut xq, 0, bpr));
        quantize_row_q8_1(x_second, sub_mut(&mut xq, bpr, bpr));
        let xq0 = sub(&xq, 0, bpr);
        let xd = deq_q8_1(xq0);
        let r8q = ref_q_mv(&w8, cols, rows, false, &xd);
        let r4q = ref_q_mv(&w4, cols, rows, true, &xd);
        let (mut g8, mut g8m, mut g4) = (vec![0.0; rows], vec![0.0; 2 * rows], vec![0.0; rows]);
        let (mut g8f, mut g4f) = (vec![0.0; rows], vec![0.0; rows]);
        gemv_q8_0_q8_1(&w8, cols, rows, xq0, &mut g8);
        gemm_q8_0_q8_1(&w8, cols, rows, 2, &xq, &mut g8m);
        gemv_q4_0_q8_1(&w4, cols, rows, xq0, &mut g4);
        gemv_q8_0_f32(&w8, cols, rows, x_first, &mut g8f);
        gemv_q4_0_f32(&w4, cols, rows, x_first, &mut g4f);
        assert!(rel_err(&g8, &r8q) < F32_TOL && sub(&g8m, 0, rows) == g8.as_slice());
        assert!(rel_err(&g4, &r4q) < F32_TOL);
        assert!(rel_err(&g8f, &ref_q_mv(&w8, cols, rows, false, x_first)) < F32_TOL);
        assert!(rel_err(&g4f, &ref_q_mv(&w4, cols, rows, true, x_first)) < F32_TOL);
        let rb = bpr * BLOCK_Q8_0_RAW_BYTES;
        let s8: [&[u8]; 8] = std::array::from_fn(|idx| sub(&w8, idx * rb, rb));
        let s4: [&[u8]; 4] = std::array::from_fn(|idx| sub(&w8, idx * rb, rb));
        for &tier in &tiers {
            let tbl = CpuKernelTable::for_tier(tier);
            let o8 = tbl.qmv_rows8_q8_0_q8_1(s8, xq0);
            let o4 = tbl.qmv_rows4_q8_0_q8_1(s4, xq0);
            assert!(rel_err(&o8, sub(&r8q, 0, 8)) < F32_TOL && sub(&o8, 0, 4) == o4);
            assert_eq!(tbl.dot_row_q8_0_q8_1(s8[0], xq0).to_bits(), o8[0].to_bits());
        }
    }
}

#[test]
fn l196c_matvec_multi_parallel_and_worker_scaling_parity() -> Result<()> {
    let pool_w = CpuThreadPool::global_num_threads().max(1);
    assert!(strata_worker_count() == pool_w && strata_gemm_worker_count(1) == pool_w);
    let qkv_b = EDGE0_C * EDGE0_H.div_euclid(Q8_ELEMS) * BLOCK_Q8_0_RAW_BYTES;
    for (nb, exp_w) in [
        (MIN_BYTES_PER_GEMV_WORKER - 1, 1),
        (EDGE0_HC * EDGE0_HCD * BF16_B, 1),
        (EDGE0_VH * EDGE0_H * BF16_B, pool_w.min(3)),
        (EDGE0_LR * EDGE0_HCD * BF16_B, pool_w),
        (qkv_b, pool_w),
    ] {
        assert_eq!(strata_worker_count_for_bytes(nb), exp_w);
    }
    let mut rng = RomuDuoJrRand::with_seed(0x196C_AA11_0303);
    let (cols, n8, n4, nbf, nh, nf) = (512usize, 389usize, 131usize, 67usize, 5usize, 1usize);
    let xv = rvec(&mut rng, cols, 1.1);
    let mut xq = vec![BlockQ8_1::zeroed(); cols.div_euclid(Q8_ELEMS)];
    quantize_row_q8_1(&xv, &mut xq);
    let mut xb = vec![0u16; cols];
    quantize_row_bf16(&xv, &mut xb);
    let (w8, w4, wbf) = (
        q_mat(&mut rng, n8, cols, 0.7, false),
        q_mat(&mut rng, n4, cols, 0.7, true),
        bf16_mat(&mut rng, nbf, cols, 0.5),
    );
    let wh: Vec<u8> = rvec(&mut rng, nh * cols, 0.4)
        .iter()
        .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
        .collect();
    let float_src = rvec(&mut rng, nf * cols, 0.6);
    let wf = f32_bytes(&float_src);
    let (mut o8, mut o4, mut obf, mut oh, mut of) = (
        vec![0.0; n8],
        vec![0.0; n4],
        vec![0.0; nbf],
        vec![0.0; nh],
        vec![0.0; nf],
    );
    let inp = StrataSharedInput {
        in_cols: cols,
        x_f32: &xv,
        x_bf16: Some(&xb),
        x_q8_1: Some(&xq),
    };
    let mut jobs = [
        mv_job(STRATA_TYPE_Q8_0, &w8, &mut o8),
        mv_job(STRATA_TYPE_Q4_0, &w4, &mut o4),
        mv_job(STRATA_TYPE_BF16, &wbf, &mut obf),
        mv_job(STRATA_TYPE_F16, &wh, &mut oh),
        mv_job(STRATA_TYPE_F32, &wf, &mut of),
    ];
    matvec_multi_parallel(inp, &mut jobs)?;
    let (mut r8, mut r4, mut rbf) = (vec![0.0; n8], vec![0.0; n4], vec![0.0; nbf]);
    gemv_q8_0_q8_1(&w8, cols, n8, &xq, &mut r8);
    gemv_q4_0_q8_1(&w4, cols, n4, &xq, &mut r4);
    gemv_bf16_act(&wbf, cols, nbf, &xb, &mut rbf);
    assert!(o8 == r8 && o4 == r4 && obf == rbf);
    let rh: Vec<f32> = wh
        .chunks_exact(cols * BF16_B)
        .map(|row| {
            row.as_chunks::<BF16_B>()
                .0
                .iter()
                .zip(&xv)
                .fold(0.0f32, |a, (&p, &xe)| {
                    f16_bits_to_f32(u16::from_le_bytes(p)).mul_add(xe, a)
                })
        })
        .collect();
    let rf = float_src
        .iter()
        .zip(&xv)
        .fold(0.0f32, |a, (&wv, &xe)| wv.mul_add(xe, a));
    assert!(rel_err(&oh, &rh) < F32_TOL && rel_err(&of, &[rf]) < F32_TOL);
    let mut o_epi = vec![0.0f32; n8];
    matvec_multi_parallel_with_epilogue(
        inp,
        &mut [mv_job(STRATA_TYPE_Q8_0, &w8, &mut o_epi)],
        |_job, r0, tile| {
            for (li, dst) in tile.iter_mut().enumerate() {
                *dst += idx_f32(r0 + li + 1) * INV_HC4;
            }
        },
    )?;
    let want: Vec<f32> = r8
        .iter()
        .enumerate()
        .map(|(idx, &val)| val + idx_f32(idx + 1) * INV_HC4)
        .collect();
    assert_eq!(o_epi, want);
    Ok(())
}
fn bf16_round_vec(src: &[f32]) -> Vec<f32> {
    src.iter()
        .map(|&v| bf16_bits_to_f32(f32_to_bf16_rne(v)))
        .collect()
}
fn scalar_hc_ref(
    res: &mut [f32],
    hcg: &HcTensorGroup,
    lb: LayerBytes<'_>,
    bo: &[f32],
    gm: &StrataGeometry,
) -> (Vec<f32>, Vec<f32>) {
    let (wd, hc, lr, hcd) = (gm.n_embd, gm.hc_count, gm.hc_low_rank, gm.hc_dim());
    let mut xn = res.to_vec();
    for (x_s, nw_s) in xn
        .chunks_exact_mut(wd)
        .zip(hcg.norm.slice(lb).chunks_exact(wd * F32_B))
    {
        rms_ref(x_s, nw_s, gm.rms_eps);
    }
    let xn_bf = bf16_round_vec(&xn);
    let lo: Vec<f32> = ref_bf16_mm(hcg.down.slice(lb), hcd, lr, 1, &xn_bf)
        .into_iter()
        .map(|val| silu(val * INV_HC4))
        .collect();
    let up = ref_bf16_mm(hcg.up.slice(lb), lr, hcd, 1, &bf16_round_vec(&lo));
    let mut mixed = vec![0.0f32; wd];
    for (xn_s, up_s) in xn.chunks_exact(wd).zip(up.chunks_exact(wd)).take(hc) {
        for ((dst, &xv), &uv) in mixed.iter_mut().zip(xn_s).zip(up_s) {
            *dst = (xv * sigmoid(uv)).mul_add(INV_HC4, *dst);
        }
    }
    let inj = hcg.inject.map_or_else(Vec::new, |isp| {
        let iv = ref_bf16_mm(isp.slice(lb), hcd, hc, 1, &xn_bf);
        for (res_s, &ivs) in res.chunks_exact_mut(wd).zip(&iv) {
            let gc = 2.0f32 * sigmoid(ivs * INV_HC4);
            for (rv, &bv) in res_s.iter_mut().zip(bo) {
                *rv = bv.mul_add(gc, *rv);
            }
        }
        iv
    });
    (mixed, inj)
}

#[test]
fn l196c_fused_hc_read_and_write_parity() {
    let mut rng = RomuDuoJrRand::with_seed(0x196C_4C04_0404);
    let gm = test_geom(512, 96, 4, 8, 8);
    let (wd, hc, lr, hcd) = (gm.n_embd, gm.hc_count, gm.hc_low_rank, gm.hc_dim());
    let nw = affine_vec(&mut rng, hcd, 0.75, 0.5);
    let mut blob = Blob(Vec::new());
    let hcg = HcTensorGroup {
        norm: blob.f32s(&nw),
        down: blob.bf16(&mut rng, hcd, lr, 0.15),
        up: blob.bf16(&mut rng, lr, hcd, 0.25),
        inject: Some(blob.bf16(&mut rng, hcd, hc, 0.2)),
    };
    let lb = LayerBytes::resident(&blob.0);
    let mut r_got = rvec(&mut rng, hcd, 1.2);
    let mut r_ref = r_got.clone();
    let bo = rvec(&mut rng, wd, 0.8);
    let (mut xn, mut lo, mut up) = (vec![0.0; hcd], vec![0.0; lr], vec![0.0; hcd]);
    let (mut mix, mut inj) = (vec![0.0; wd], vec![0.0; hc]);
    let mut sc = HcScratch {
        xn: &mut xn,
        lo: &mut lo,
        up: &mut up,
    };
    hc_read(&r_got, &hcg, lb, &gm, &mut sc, &mut mix, Some(&mut inj));
    hc_write(&mut r_got, &bo, &inj, &gm);
    let (rm, ri) = scalar_hc_ref(&mut r_ref, &hcg, lb, &bo, &gm);
    for (act, exp) in [
        (mix.as_slice(), rm.as_slice()),
        (&inj, &ri),
        (&r_got, &r_ref),
    ] {
        assert!(rel_err(act, exp) < F32_TOL);
    }
    let mut omix = vec![0.0f32; wd];
    let out_hcg = HcTensorGroup {
        inject: None,
        ..hcg
    };
    hc_read(&r_got, &out_hcg, lb, &gm, &mut sc, &mut omix, None);
    let (rom, _) = scalar_hc_ref(&mut r_ref, &out_hcg, lb, &bo, &gm);
    assert!(rel_err(&omix, &rom) < F32_TOL);
}
fn build_gdn_blob(rng: &mut RomuDuoJrRand, gm: &StrataGeometry) -> (Blob, GdnTensorGroup) {
    let (wd, ch, vd) = (gm.n_embd, gm.ssm_conv_channels, gm.ssm_value_dim);
    let (sd, hv, dc) = (gm.ssm_state_size, gm.ssm_v_heads, gm.ssm_d_conv);
    let mut bl = Blob(Vec::new());
    let nb = affine_vec(rng, sd, 0.8, 0.4);
    let aw = affine_vec(rng, hv, -0.2, -0.8);
    let gg = GdnTensorGroup {
        attn_qkv: bl.q8(rng, wd, ch, 0.3),
        attn_gate: bl.q8(rng, wd, vd, 0.3),
        ssm_out: bl.q8(rng, vd, wd, 0.25),
        ssm_alpha: bl.bf16(rng, wd, hv, 0.2),
        ssm_beta: bl.bf16(rng, wd, hv, 0.2),
        ssm_conv1d: bl.push(
            STRATA_TYPE_F32,
            dc,
            ch,
            &f32_bytes(&rvec(rng, ch * dc, 0.3)),
        ),
        ssm_norm: bl.f32s(&nb),
        ssm_dt_bias: bl.f32s(&rvec(rng, hv, 0.4)),
        ssm_a: bl.f32s(&aw),
    };
    (bl, gg)
}
fn apply_conv_silu_ref(qkv: &mut [f32], conv_state: &mut [f32], cwb: &[u8], dc: usize) {
    let hist = dc - 1;
    for ((ch, qv), cs) in qkv
        .iter_mut()
        .enumerate()
        .zip(conv_state.chunks_exact_mut(hist))
    {
        let xc = *qv;
        let acc = cs
            .iter()
            .enumerate()
            .fold(xc * read_f32(cwb, ch * dc + hist), |a, (tap, &sv)| {
                sv.mul_add(read_f32(cwb, ch * dc + tap), a)
            });
        cs.rotate_left(1);
        if let Some(last) = cs.last_mut() {
            *last = xc;
        }
        *qv = silu(acc);
    }
}
fn step_gdn_head_scalar(
    hd: usize,
    ctx: GdnStepCtx<'_>,
    qza: (&[f32], &[f32], f32, f32),
    hs: &mut [f32],
    yh: &mut [f32],
) {
    let (gg, lb, gm) = (ctx.gdn, ctx.layer_buf, ctx.geom);
    let (sd, kh) = (gm.ssm_state_size, gm.ssm_k_heads);
    let (qkd, gk) = (kh * sd, hd.rem_euclid(kh));
    let uv = qza.2 + read_f32(gg.ssm_dt_bias.slice(lb), hd);
    let sp = if uv > SOFTPLUS_CUT {
        uv
    } else {
        uv.exp().ln_1p()
    };
    let prm = GdnHeadStepParams {
        q_h: sub(qza.0, gk * sd, sd),
        k_h: sub(qza.0, qkd + gk * sd, sd),
        v_h: sub(qza.0, 2 * qkd + hd * sd, sd),
        z_h: sub(qza.1, hd * sd, sd),
        dec: (sp * read_f32(gg.ssm_a.slice(lb), hd)).exp(),
        beta: sigmoid(qza.3),
        ssm_norm_bytes: gg.ssm_norm.slice(lb),
        eps: gm.rms_eps,
    };
    gdn_update_head_s128_scalar(hs, prm, yh);
}
fn prep_gdn_qkv(qkv: &mut [f32], st: &mut GdnLayerState, ctx: GdnStepCtx<'_>) {
    let gm = ctx.geom;
    let (sd, kh) = (gm.ssm_state_size, gm.ssm_k_heads);
    apply_conv_silu_ref(
        qkv,
        &mut st.conv_state,
        ctx.gdn.ssm_conv1d.slice(ctx.layer_buf),
        gm.ssm_d_conv,
    );
    let tbl = CpuKernelTable::for_tier(CpuKernelTier::Scalar);
    tbl.gdn_l2_norm_heads(sub_mut(qkv, 0, kh * sd), kh, sd, gm.rms_eps, INV_SQRT_S128);
    tbl.gdn_l2_norm_heads(sub_mut(qkv, kh * sd, kh * sd), kh, sd, gm.rms_eps, 1.0);
}
fn scalar_gdn_ref(inp: &[f32], ctx: GdnStepCtx<'_>, st: &mut GdnLayerState) -> Vec<f32> {
    let (gg, lb, gm) = (ctx.gdn, ctx.layer_buf, ctx.geom);
    let (wd, ch, vd) = (gm.n_embd, gm.ssm_conv_channels, gm.ssm_value_dim);
    let (sd, vh) = (gm.ssm_state_size, gm.ssm_v_heads);
    let mut xq = vec![BlockQ8_1::zeroed(); wd.div_euclid(Q8_ELEMS)];
    quantize_row_q8_1(inp, &mut xq);
    let xd = deq_q8_1(&xq);
    let mut qkv = ref_q_mv(gg.attn_qkv.slice(lb), wd, ch, false, &xd);
    let gate = ref_q_mv(gg.attn_gate.slice(lb), wd, vd, false, &xd);
    prep_gdn_qkv(&mut qkv, st, ctx);
    let inp_bf = bf16_round_vec(inp);
    let ar = ref_bf16_mm(gg.ssm_alpha.slice(lb), wd, vh, 1, &inp_bf);
    let br = ref_bf16_mm(gg.ssm_beta.slice(lb), wd, vh, 1, &inp_bf);
    let mut yv = vec![0.0f32; vd];
    for (((hd, hs), yh), (&av, &bv)) in st
        .state
        .chunks_exact_mut(sd * sd)
        .enumerate()
        .zip(yv.chunks_exact_mut(sd))
        .zip(ar.iter().zip(&br))
    {
        step_gdn_head_scalar(hd, ctx, (&qkv, &gate, av, bv), hs, yh);
    }
    let mut yq = vec![BlockQ8_1::zeroed(); vd.div_euclid(Q8_ELEMS)];
    quantize_row_q8_1(&yv, &mut yq);
    ref_q_mv(gg.ssm_out.slice(lb), vd, wd, false, &deq_q8_1(&yq))
}

#[test]
fn l196c_fused_gdn_autoregressive_and_all_tiers_s128_parity() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(0x196C_6D48_0505);
    let tiers = supported_tiers();
    let sd = GDN_FAST_STATE_DIM;
    let nb = f32_bytes(&affine_vec(&mut rng, sd, 0.8, 0.4));
    let mut t_states = vec![vec![0.0f32; sd * sd]; tiers.len()];
    let mut r_state = vec![0.0f32; sd * sd];
    for step in 0..8usize {
        let mut qv = rvec(&mut rng, 2 * sd, 0.5);
        let (kh, vh, zh) = (
            rvec(&mut rng, sd, 0.3),
            rvec(&mut rng, sd, 1.1),
            rvec(&mut rng, sd, 2.0),
        );
        let (dec, beta) = (0.82 + 0.14 * u01(&mut rng), 0.15 + 0.70 * u01(&mut rng));
        let mut q_exp = qv.clone();
        for row in q_exp.chunks_exact_mut(sd) {
            let ss: f32 = row.iter().map(|&val| val * val).sum();
            let scale = (1.0f32 / (ss + RMS_EPS).sqrt()) * INV_HC4;
            for val in row.iter_mut() {
                *val *= scale;
            }
        }
        for &tier in &tiers {
            let mut qt = qv.clone();
            CpuKernelTable::for_tier(tier).gdn_l2_norm_heads(&mut qt, 2, sd, RMS_EPS, INV_HC4);
            assert!(rel_err(&qt, &q_exp) < F32_TOL);
        }
        qv.copy_from_slice(&q_exp);
        let prm = GdnHeadStepParams {
            q_h: sub(&qv, 0, sd),
            k_h: &kh,
            v_h: &vh,
            z_h: &zh,
            dec,
            beta,
            ssm_norm_bytes: &nb,
            eps: RMS_EPS,
        };
        let mut yr = vec![0.0f32; sd];
        gdn_update_head_s128_scalar(&mut r_state, prm, &mut yr);
        for (&tier, st) in tiers.iter().zip(&mut t_states) {
            let mut yt = vec![0.0f32; sd];
            CpuKernelTable::for_tier(tier).gdn_update_head_s128(st, prm, &mut yt);
            assert!(
                rel_err(&yt, &yr) < F32_TOL && rel_err(st, &r_state) < F32_TOL,
                "tier {tier:?} step {step}"
            );
        }
    }
    let gm = test_geom(256, 64, 2, 6, 8);
    let (blob, gg) = build_gdn_blob(&mut rng, &gm);
    let ctx = GdnStepCtx {
        gdn: &gg,
        layer_buf: LayerBytes::resident(&blob.0),
        geom: &gm,
    };
    let mut sa = GdnLayerState::new(&gm);
    let mut sd_st = GdnLayerState::new(&gm);
    let mut sr = GdnLayerState::new(&gm);
    let mut arena = vec![0.0f32; gm.ssm_conv_channels + gm.ssm_value_dim + 2 * gm.ssm_v_heads];
    let mut bufs = OwnedGdnBufs::new(&gm);
    for step in 0..6usize {
        let xv = rvec(&mut rng, gm.n_embd, 0.9);
        let (mut oa, mut od) = (vec![0.0; gm.n_embd], vec![0.0; gm.n_embd]);
        let mut sc = bufs.as_scratch();
        gdn_layer_step_with_arena(&xv, ctx, &mut sa, (&mut sc, Some(&mut arena)), &mut oa)?;
        gdn_layer_step(&xv, &gg, ctx.layer_buf, &gm, &mut sd_st, &mut sc, &mut od)?;
        let or = scalar_gdn_ref(&xv, ctx, &mut sr);
        assert!(oa == od && sa.conv_state == sd_st.conv_state && sa.state == sd_st.state);
        assert!(rel_err(&oa, &or) < 1.0e-4, "step {step}");
    }
    Ok(())
}

#[test]
fn l196c_fused_qsa_and_cpu_shared_expert_swiglu_parity() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(0x196C_05A0_0606);
    let gm = test_geom(256, 64, 2, 4, 4);
    let (wd, nh, nkv, hd) = (gm.n_embd, gm.n_head, gm.n_head_kv, gm.head_dim);
    let (qd, kvd, id, iqh) = (nh * hd, nkv * hd, gm.idx_key_dim, gm.idx_q_heads);
    let rope = StrataRopeFreqs::new(gm.n_rot, gm.rope_freq_base);
    let mut gain = |len: usize| -> Vec<f32> {
        rvec(&mut rng, len, 0.3)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    };
    let mut blob = Blob(Vec::new());
    let q_norm = blob.f32s(&gain(hd));
    let k_norm = blob.f32s(&gain(hd));
    let query_idx_norm = blob.f32s(&gain(id));
    let key_idx_norm = blob.f32s(&gain(id));
    let qg = QsaTensorGroup {
        attn_q: blob.q8(&mut rng, wd, 2 * qd, 0.4),
        attn_k: blob.q8(&mut rng, wd, kvd, 0.4),
        attn_v: blob.q8(&mut rng, wd, kvd, 0.4),
        attn_output: blob.q8(&mut rng, qd, wd, 0.3),
        attn_q_norm: q_norm,
        attn_k_norm: k_norm,
        idx_q_proj: blob.bf16(&mut rng, wd, iqh * id, 0.35),
        idx_k_proj: blob.bf16(&mut rng, wd, id, 0.35),
        idx_q_norm: query_idx_norm,
        idx_k_norm: key_idx_norm,
    };
    let lb = LayerBytes::resident(&blob.0);
    let qctx = QsaLayerCtx {
        qsa: &qg,
        layer_buf: lb,
        geom: &gm,
        rope: &rope,
    };
    let mut st = QsaLayerState::new(&gm, 64);
    let mut xq = vec![BlockQ8_1::zeroed(); wd.div_euclid(Q8_ELEMS)];
    let mut aq = vec![BlockQ8_1::zeroed(); qd.div_euclid(Q8_ELEMS)];
    let (mut qf, mut qc, mut ao) = (vec![0.0; 2 * qd], vec![0.0; qd], vec![0.0; qd]);
    let (mut kc, mut vc) = (vec![0.0; kvd], vec![0.0; kvd]);
    let (mut ir, mut qi) = (vec![0.0; id], vec![0.0; iqh * id]);
    let half_rot = gm.n_rot.div_euclid(2);
    let (mut cs, mut sn) = (vec![0.0; half_rot], vec![0.0; half_rot]);
    let (mut sv, mut iv) = (Vec::new(), Vec::new());
    for pos_u32 in 0..10u32 {
        let pos = pos_u32 as usize;
        let xv = rvec(&mut rng, wd, 0.85);
        let mut out = vec![0.0f32; wd];
        let mut sc = QsaScratch {
            x_q8_1: &mut xq,
            q_full: &mut qf,
            qcur: &mut qc,
            kcur: &mut kc,
            vcur: &mut vc,
            idx_raw: &mut ir,
            q_idx: &mut qi,
            cos: &mut cs,
            sin: &mut sn,
            scored_cells: &mut sv,
            selected_ids: &mut iv,
            attn_out: &mut ao,
            attn_q8_1: &mut aq,
        };
        qsa_layer_step(&xv, pos, qctx, &mut st, &mut sc, &mut out)?;
        for (w, h, r) in [(&qg.attn_v, kvd, &vc[..]), (&qg.attn_q, 2 * qd, &qf[..])] {
            assert!(rel_err(r, &ref_q_mv(w.slice(lb), wd, h, false, &deq_q8_1(&xq))) < F32_TOL);
        }
        assert!(
            rel_err(
                &ir,
                &ref_bf16_mm(qg.idx_k_proj.slice(lb), wd, id, 1, &bf16_round_vec(&xv))
            ) < F32_TOL
        );
        assert!(
            rel_err(
                &out,
                &ref_q_mv(qg.attn_output.slice(lb), qd, wd, false, &deq_q8_1(&aq))
            ) < F32_TOL
        );
        assert!(out.iter().any(|&val| val.abs() > RMS_EPS));
        if pos >= gm.idx_top_k + gm.idx_block - 1 {
            assert_eq!(iv.len(), gm.idx_top_k + gm.idx_block - 1);
            assert!(iv.windows(2).all(|p| p.first() < p.last()));
            assert!((pos + 1).is_multiple_of(gm.idx_block) || iv.contains(&pos_u32));
        }
    }
    let (sh_in, sh_ff, sh_dn_k) = (512usize, 325usize, 320usize);
    let xs = rvec(&mut rng, sh_in, 1.1);
    let mut xsq = vec![BlockQ8_1::zeroed(); sh_in.div_euclid(Q8_ELEMS)];
    quantize_row_q8_1(&xs, &mut xsq);
    let xsd = deq_q8_1(&xsq);
    let sinp = StrataSharedInput {
        in_cols: sh_in,
        x_f32: &xs,
        x_bf16: None,
        x_q8_1: Some(&xsq),
    };
    for (is_q4, gt) in [(false, STRATA_TYPE_Q8_0), (true, STRATA_TYPE_Q4_0)] {
        let gw = q_mat(&mut rng, sh_ff, sh_in, 0.6, is_q4);
        let uw = q_mat(&mut rng, sh_ff, sh_in, 0.6, is_q4);
        let dw = q_mat(&mut rng, sh_in, sh_dn_k, 0.5, is_q4);
        let mut inter = vec![0.0f32; sh_ff];
        let spec = SwigluPairSpec {
            gate_type: gt,
            gate_weights: &gw,
            up_type: gt,
            up_weights: &uw,
            out_rows: sh_ff,
        };
        gemv_swiglu_pair(sinp, spec, &mut inter)?;
        let want: Vec<f32> = ref_q_mv(&gw, sh_in, sh_ff, is_q4, &xsd)
            .into_iter()
            .zip(ref_q_mv(&uw, sh_in, sh_ff, is_q4, &xsd))
            .map(|(gv, uv)| silu(gv) * uv)
            .collect();
        let mut dn = vec![0.0f32; sh_in];
        (if is_q4 { gemv_q4_0_f32 } else { gemv_q8_0_f32 })(
            &dw,
            sh_dn_k,
            sh_in,
            sub(&inter, 0, sh_dn_k),
            &mut dn,
        );
        let want_dn = ref_q_mv(&dw, sh_dn_k, sh_in, is_q4, sub(&want, 0, sh_dn_k));
        assert!(rel_err(&inter, &want) < F32_TOL && rel_err(&dn, &want_dn) < F32_TOL);
    }
    Ok(())
}
fn load_test_engine(dir: &std::path::Path, low_ram: bool) -> Result<StrataEngine> {
    let (mode, arch, tot, av, bud) = if low_ram {
        (
            StrataResidencyMode::LowRamStream,
            MemoryArchitecture::Unified,
            12,
            4,
            Some(512 * MIB_BYTES),
        )
    } else {
        (
            StrataResidencyMode::ResidentFast,
            MemoryArchitecture::Discrete,
            64,
            48,
            None,
        )
    };
    let memory = MemoryProfile {
        architecture: arch,
        total_ram_bytes: tot * GIB_BYTES,
        available_budget_bytes: av * GIB_BYTES,
        device_local_budget_bytes: 4 * GIB_BYTES,
        pressure: MemoryPressure::Normal,
        reclaimable_breakdown: None,
    };
    StrataEngine::load(
        dir,
        StrataLoadOptions {
            residency_mode: mode,
            du_choice: StrataDuChoice::Q8,
            max_context_len: 256,
            memory_budget_bytes: bud,
            device_profile: Some(DeviceProfile {
                memory,
                ..DeviceProfile::default()
            }),
            gpu_policy: StrataGpuPolicy::Disabled,
            ..StrataLoadOptions::default()
        },
    )
}

#[test]
fn l196c_full_strata_pack_parity_and_hc_gdn_roofline_microbench() -> Result<()> {
    let tmp = tempfile::tempdir().map_err(Error::Io)?;
    let synth = SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 0x196C_E0B0_0707,
        nvfp4_ple: false,
    };
    write_synthetic_strata_pack(tmp.path(), synth)?;
    let (eng_res, eng_low) = (
        load_test_engine(tmp.path(), false)?,
        load_test_engine(tmp.path(), true)?,
    );
    let prompt: Vec<u32> = (0u32..14).map(|idx| idx * 5 + 17).collect();
    let mut s_pf = eng_res.new_session()?;
    let mut s_step = eng_res.new_session()?;
    let mut s_low = eng_low.new_session()?;
    let (pf_l, low_l) = (
        s_pf.prefill(&prompt)?.to_vec(),
        s_low.prefill(&prompt)?.to_vec(),
    );
    let mut step_l = Vec::new();
    for &tok in &prompt {
        step_l = s_step.decode_step(tok)?.to_vec();
    }
    assert!(pf_l == step_l && pf_l == low_l);
    let mut cur = argmax_tie_lowest(&pf_l);
    for _ in 0..5usize {
        let a = s_pf.decode_step(cur)?.to_vec();
        assert!(a == s_step.decode_step(cur)? && a == s_low.decode_step(cur)?);
        cur = argmax_tie_lowest(&a);
    }
    s_pf.reset();
    let req = StrataGenerateRequest {
        max_new_tokens: 4,
        sampling: StrataSamplingParams::greedy(),
        starts_in_thinking: false,
        collect_stage_profile: true,
    };
    assert_eq!(
        s_pf.generate_tokens(&prompt, &req, |_, _| true)?
            .token_ids
            .len(),
        4
    );
    run_edge0_120b_microbench()
}
fn median_us(iters: usize, mut body: impl FnMut()) -> f64 {
    let mut samples: Vec<f64> = std::iter::repeat_with(|| {
        let st = Instant::now();
        body();
        st.elapsed().as_secs_f64() * US_PER_SEC
    })
    .take(iters)
    .collect();
    samples.sort_by(f64::total_cmp);
    samples
        .get(iters.div_euclid(2))
        .copied()
        .unwrap_or(f64::NAN)
}

fn run_edge0_120b_microbench() -> Result<()> {
    if cfg!(debug_assertions) {
        return Ok(());
    }
    let iters = 25usize;
    if std::env::var_os("FLM_CPU_THREADS").is_none() {
        let phys = CpuTopology::detect()
            .physical_cores
            .get()
            .min(MAX_POOL_THREADS);
        assert!(flm_common::reconfigure_global_cpu_thread_pool(phys).num_threads() >= 1);
    }
    let mut rng = RomuDuoJrRand::with_seed(0x196C_BE4C_0808);
    let gm = test_geom(EDGE0_H, EDGE0_LR, EDGE0_KH, EDGE0_VH, 2048);
    let mut hb = Blob(Vec::new());
    let hcg = HcTensorGroup {
        norm: hb.f32s(&vec![1.0; EDGE0_HCD]),
        down: hb.bf16(&mut rng, EDGE0_HCD, EDGE0_LR, 0.1),
        up: hb.bf16(&mut rng, EDGE0_LR, EDGE0_HCD, 0.1),
        inject: Some(hb.bf16(&mut rng, EDGE0_HCD, EDGE0_HC, 0.1)),
    };
    let hc_bytes = f64::from(u32::try_from(hb.0.len()).unwrap_or(u32::MIN));
    let hlb = LayerBytes::resident(&hb.0);
    let res = rvec(&mut rng, EDGE0_HCD, 0.8);
    let (mut xn, mut lo, mut up) = (
        vec![0.0; EDGE0_HCD],
        vec![0.0; EDGE0_LR],
        vec![0.0; EDGE0_HCD],
    );
    let (mut mix, mut inj) = (vec![0.0; EDGE0_H], vec![0.0; EDGE0_HC]);
    let mut hsc = HcScratch {
        xn: &mut xn,
        lo: &mut lo,
        up: &mut up,
    };
    for _ in 0..4u32 {
        hc_read(&res, &hcg, hlb, &gm, &mut hsc, &mut mix, Some(&mut inj));
    }
    let hc_us = median_us(iters, || {
        hc_read(&res, &hcg, hlb, &gm, &mut hsc, &mut mix, Some(&mut inj));
        std::hint::black_box((&mix, &inj));
    });
    let inj_s = hcg.inject.map_or(&[][..], |sp| sp.slice(hlb));
    let hc_unf_us = median_us(iters, || {
        grouped_rms_norm_le(
            &res,
            hcg.norm.slice(hlb),
            EDGE0_HC,
            EDGE0_H,
            RMS_EPS,
            &mut xn,
        );
        gemv_bf16_f32(hcg.down.slice(hlb), EDGE0_HCD, EDGE0_LR, &xn, &mut lo);
        for lv in &mut lo {
            *lv = silu(*lv * INV_HC4);
        }
        gemv_bf16_f32(hcg.up.slice(hlb), EDGE0_LR, EDGE0_HCD, &lo, &mut up);
        hc_mix_streams(&xn, &up, EDGE0_HC, EDGE0_H, INV_HC4, &mut mix);
        gemv_bf16_f32(inj_s, EDGE0_HCD, EDGE0_HC, &xn, &mut inj);
        std::hint::black_box((&mix, &inj));
    });
    drop(hb);
    let (gb, gg) = build_gdn_blob(&mut rng, &gm);
    let gdn_b_u = gb.0.len() + 2 * EDGE0_VH * EDGE0_S * EDGE0_S * F32_B;
    let gdn_bytes = f64::from(u32::try_from(gdn_b_u).unwrap_or(u32::MIN));
    let ctx = GdnStepCtx {
        gdn: &gg,
        layer_buf: LayerBytes::resident(&gb.0),
        geom: &gm,
    };
    let mut gst = GdnLayerState::new(&gm);
    let mut arena = vec![0.0f32; EDGE0_C + EDGE0_V + 2 * EDGE0_VH];
    let mut bufs = OwnedGdnBufs::new(&gm);
    let mut bout = vec![0.0f32; EDGE0_H];
    let mut warm_sc = bufs.as_scratch();
    gdn_layer_step_with_arena(
        &mix,
        ctx,
        &mut gst,
        (&mut warm_sc, Some(&mut arena)),
        &mut bout,
    )?;
    let mut gdn_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let st = Instant::now();
        let mut sc = bufs.as_scratch();
        gdn_layer_step_with_arena(&mix, ctx, &mut gst, (&mut sc, Some(&mut arena)), &mut bout)?;
        std::hint::black_box(&bout);
        gdn_samples.push(st.elapsed().as_secs_f64() * US_PER_SEC);
    }
    gdn_samples.sort_by(f64::total_cmp);
    let gdn_us = gdn_samples
        .get(iters.div_euclid(2))
        .copied()
        .unwrap_or(f64::NAN);
    let top_tier = supported_tiers()
        .last()
        .copied()
        .unwrap_or(CpuKernelTier::Scalar);
    let tbl = CpuKernelTable::for_tier(top_tier);
    let s128_prm = GdnHeadStepParams {
        q_h: sub(&bufs.qkv, 0, EDGE0_S),
        k_h: sub(&bufs.qkv, EDGE0_KH * EDGE0_S, EDGE0_S),
        v_h: sub(&bufs.qkv, 2 * EDGE0_KH * EDGE0_S, EDGE0_S),
        z_h: sub(&bufs.gate, 0, EDGE0_S),
        dec: 0.9,
        beta: 0.5,
        ssm_norm_bytes: gg.ssm_norm.slice(ctx.layer_buf),
        eps: RMS_EPS,
    };
    let mut time_s128 = |use_simd: bool| {
        median_us(iters, || {
            let st_heads = gst
                .state
                .as_chunks_mut::<{ EDGE0_S * EDGE0_S }>()
                .0
                .iter_mut();
            for (hs, yh) in st_heads.zip(bufs.yv.as_chunks_mut::<EDGE0_S>().0.iter_mut()) {
                if use_simd {
                    tbl.gdn_update_head_s128(hs, s128_prm, yh);
                } else {
                    gdn_update_head_s128_scalar(hs, s128_prm, yh);
                }
            }
        })
    };
    let (s_simd, s_scal) = (time_s128(true), time_s128(false));
    let (hc_gb, gdn_gb) = (
        hc_bytes / (hc_us * US_TO_GB_DIV),
        gdn_bytes / (gdn_us * US_TO_GB_DIV),
    );
    writeln!(
        std::io::stderr(),
        "[L196.C bench] workers={} tier={top_tier} hw_bf16={} | HC 2-bar={hc_us:.1} us ({:.2} ms/97, {hc_gb:.1} GB/s) vs 4-bar={hc_unf_us:.1} us ({:.2} ms/97, {:.2}x) | GDN 1-bar={gdn_us:.1} us ({:.2} ms/36, {gdn_gb:.1} GB/s) | S128x48 simd={s_simd:.1} us vs scalar={s_scal:.1} us ({:.2}x)",
        strata_worker_count(),
        tbl.has_hw_bf16_dot(),
        hc_us * 0.097,
        hc_unf_us * 0.097,
        hc_unf_us / hc_us.max(1.0e-9),
        gdn_us * 0.036,
        s_scal / s_simd.max(1.0e-9),
    )
    .map_err(Error::Io)
}
