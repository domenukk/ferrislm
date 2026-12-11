#![forbid(unsafe_code)]
//! Harness 1 — `fuzz_l110_quant_simd_and_flash_attn` (`LibAFL` + `#[derive(Autarkie)]` +
//! `HitcountsMapObserver<StdMapObserver>` + `MaxMapFeedback`, `L110.O.2`, `L182.A`).

use flm_model::modules::gqa::{GqaKvCache, cache::GqaKvPrecision};
use flm_ops::kernels::attention_gqa::{GqaParams, gqa_decode_cpu};
use flm_quant::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_1, BlockQ8_K, Estimator, QuantizedMatrix, QuantizedShape,
    group_dot_iq4_nl_q8_1_isa, group_dot_q4_k_q8_k_isa, qmv_q8_1, quantize_affine4,
    quantize_row_iq4_nl, quantize_row_q4_k, quantize_row_q8_1, quantize_row_q8_k,
    repack_q4_tile_4x8,
};
use flm_simd::Int8DotIsa;
use libafl::{executors::ExitKind, inputs::BytesInput};

use crate::{
    autarkie::{Autarkie, AutarkieCursor, SanitizerCoverage},
    coverage::{
        CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
        run_coverage_guided_bytes_campaign,
    },
};

/// Quantization format selector for `QuantSimdFuzzCase`.
#[derive(Autarkie, Debug, Clone, PartialEq, Eq)]
pub enum FuzzQuantFormat {
    /// 4-bit affine with group size 32.
    Affine4Group32,
    /// 4-bit affine with group size 64.
    Affine4Group64,
    /// 256-element `Q4_K` super-block (`4.50 bpw`).
    Q4KSuper256,
    /// Non-linear 4-bit `IQ4_NL` Gaussian codebook.
    IQ4NL,
    /// 8-bit symmetric block quantization (`Q8_0` / `Q8_1`).
    Q8_0,
}

/// KV cache precision selector for `QuantSimdFuzzCase`.
#[derive(Autarkie, Debug, Clone, PartialEq, Eq)]
pub enum FuzzKvPrecision {
    /// 16-bit brain floating point (`2.0 B/elem`).
    Bf16,
    /// 8-bit E4M3 floating point (`1.0 B/elem`).
    Fp8E4m3,
    /// 8-bit block quantization (`1.125 B/elem`).
    Q8_0,
    /// 4-bit block quantization (`0.5625 B/elem`).
    Q4_0,
    /// Orthogonal Walsh-Hadamard rotated 4-bit Gaussian Lloyd-Max (`0.5625 B/elem`, `Track L197`).
    WhtKv4,
}

/// Structure-aware fuzz case generated and mutated via `#[derive(Autarkie)]` (`L110.O.2`).
#[derive(Autarkie, Debug, Clone)]
pub struct QuantSimdFuzzCase {
    /// Selected weight quantization format.
    pub quant_format: FuzzQuantFormat,
    /// Number of output rows selector.
    pub m_rows: u8,
    /// Number of K blocks selector.
    pub k_blocks: u8,
    /// Raw weight perturbation bytes.
    pub weights_raw: Vec<u8>,
    /// Input activation slice (`f32`).
    pub activations: Vec<f32>,
    /// Selected GQA KV cache storage precision.
    pub kv_precision: FuzzKvPrecision,
    /// Grouped-Query Attention ratio (`num_q_heads / num_kv_heads`).
    pub gqa_ratio: u8,
}

fn build_quant_simd_inputs(case: &QuantSimdFuzzCase, m: usize, k: usize) -> (Vec<f32>, Vec<f32>) {
    let mut x = vec![0.0_f32; k];
    for (i, dst) in x.iter_mut().enumerate() {
        let base = match case.activations.get(i % case.activations.len().max(1)) {
            Some(&v) => v,
            None => 0.25,
        };
        let raw_b = match case.weights_raw.get(i % case.weights_raw.len().max(1)) {
            Some(&b) => f32::from(b),
            None => 17.0,
        };
        let val = (base + (raw_b - 128.0) * 0.01).clamp(-4.0, 4.0);
        *dst = if val.is_finite() && val.abs() >= 1e-6 {
            val
        } else {
            0.0
        };
    }

    let mut w_f32 = vec![0.0_f32; m * k];
    for (i, dst) in w_f32.iter_mut().enumerate() {
        let b = match case.weights_raw.get(i % case.weights_raw.len().max(1)) {
            Some(&val) => val,
            None => 42,
        };
        *dst = (f32::from(b) - 128.0) * 0.015;
    }
    (x, w_f32)
}

fn verify_affine4_repacked_case(
    w_f32: &[f32],
    x: &[f32],
    shape: QuantizedShape,
    hw_isa: Int8DotIsa,
    portable_isa: Int8DotIsa,
) {
    let m = shape.out_features;
    let k = shape.in_features;
    let gs = shape.group_size;
    let qa4_res = quantize_affine4(w_f32, m, k, gs, Estimator::RoundToNearest);
    assert!(qa4_res.is_ok(), "quantize_affine4 must succeed");
    let Ok(qa4) = qa4_res else {
        return;
    };
    let matrix = QuantizedMatrix::new(&qa4.w_q, &qa4.scales, &qa4.biases, shape);
    let repacked_res = repack_q4_tile_4x8(&matrix);
    assert!(repacked_res.is_ok(), "repack_q4_tile_4x8 must succeed");
    let Ok(repacked) = repacked_res else {
        return;
    };
    let mut x_q8 = vec![BlockQ8_1::default(); k >> 5];
    quantize_row_q8_1(x, &mut x_q8);
    let mut y_hw = vec![0.0_f32; m];
    let mut y_port = vec![0.0_f32; m];
    assert!(
        flm_quant::compute_qmv_repacked_4x8_with_q8_1(&repacked, &x_q8, &mut y_hw, hw_isa).is_ok(),
        "qmv_repacked_4x8 hw_isa"
    );
    let res_port =
        flm_quant::compute_qmv_repacked_4x8_with_q8_1(&repacked, &x_q8, &mut y_port, portable_isa);
    assert!(res_port.is_ok(), "qmv_repacked_4x8 portable_isa");
    for (h, p) in y_hw.iter().zip(y_port.iter()) {
        assert_eq!(
            h.to_bits(),
            p.to_bits(),
            "0 bit difference required between HW ISA and portable SIMD"
        );
    }
    let mut y_unpacked = vec![0.0_f32; m];
    assert!(qmv_q8_1(&matrix, x, &mut y_unpacked).is_ok(), "qmv_q8_1");
    for (u, r) in y_unpacked.iter().zip(y_hw.iter()) {
        if gs == 32 {
            assert_eq!(
                u.to_bits(),
                r.to_bits(),
                "0 ULPs difference required between repack_q4_tile_4x8 and un-repacked Affine4 (gs=32)"
            );
        } else {
            assert!((u - r).abs() <= 1e-5);
        }
    }
}

fn verify_quant_simd_with_recorder(
    case: &QuantSimdFuzzCase,
    cov: &mut SanitizerCoverage,
    rec: Option<&CoverageRecorder>,
) {
    let m = 4 * ((usize::from(case.m_rows) % 2) + 1);
    let k = 256usize;
    if let Some(r) = rec {
        r.record_branch(1, m);
    }
    let (x, w_f32) = build_quant_simd_inputs(case, m, k);

    let hw_isa = Int8DotIsa::detect();
    let portable_isa = Int8DotIsa::PortableWideSimd;

    match case.quant_format {
        FuzzQuantFormat::Affine4Group32
        | FuzzQuantFormat::Affine4Group64
        | FuzzQuantFormat::Q8_0 => {
            cov.record_edge(1);
            let fmt_arm = match case.quant_format {
                FuzzQuantFormat::Affine4Group32 => 0,
                FuzzQuantFormat::Affine4Group64 => 1,
                _ => 2,
            };
            if let Some(r) = rec {
                r.record_branch(2, fmt_arm);
            }
            let gs = if matches!(case.quant_format, FuzzQuantFormat::Affine4Group64) {
                64
            } else {
                32
            };
            let shape = QuantizedShape {
                out_features: m,
                in_features: k,
                group_size: gs,
            };
            verify_affine4_repacked_case(&w_f32, &x, shape, hw_isa, portable_isa);
        }
        FuzzQuantFormat::Q4KSuper256 => {
            cov.record_edge(2);
            if let Some(r) = rec {
                r.record_branch(2, 3);
            }
            let mut q4k = [BlockQ4_K::default(); 1];
            let mut q8k = [BlockQ8_K::default(); 1];
            if let (Some(w_slice), Some(x_slice)) = (w_f32.get(..256), x.get(..256)) {
                quantize_row_q4_k(w_slice, &mut q4k);
                quantize_row_q8_k(x_slice, &mut q8k);
            }
            let dot_hw = group_dot_q4_k_q8_k_isa(&q4k, &q8k, hw_isa);
            let dot_port = group_dot_q4_k_q8_k_isa(&q4k, &q8k, portable_isa);
            if let Some(r) = rec {
                r.record_branch(5, usize::from(dot_hw >= 0.0));
            }
            assert_eq!(
                dot_hw.to_bits(),
                dot_port.to_bits(),
                "0 bit difference required between HW ISA and portable SIMD on Q4_K"
            );
        }
        FuzzQuantFormat::IQ4NL => {
            cov.record_edge(3);
            if let Some(r) = rec {
                r.record_branch(2, 4);
            }
            let mut iq4 = [BlockIQ4_NL::default(); 8];
            let mut q8_1 = [BlockQ8_1::default(); 8];
            if let (Some(w_slice), Some(x_slice)) = (w_f32.get(..256), x.get(..256)) {
                quantize_row_iq4_nl(w_slice, &mut iq4);
                quantize_row_q8_1(x_slice, &mut q8_1);
            }
            let dot_hw = group_dot_iq4_nl_q8_1_isa(&iq4, &q8_1, hw_isa);
            let dot_port = group_dot_iq4_nl_q8_1_isa(&iq4, &q8_1, portable_isa);
            if let Some(r) = rec {
                r.record_branch(6, usize::from(dot_hw >= 0.0));
            }
            assert_eq!(
                dot_hw.to_bits(),
                dot_port.to_bits(),
                "0 bit difference required between HW ISA and portable SIMD on IQ4_NL"
            );
        }
    }

    verify_quant_gqa_flash_attn(case, &x, cov, rec);
}

/// Execute a single differential verification check on `QuantSimdFuzzCase`.
///
/// # Panics
/// Panics if hardware SIMD vs portable SIMD or packed `GqaKvCache` vs `f32` attention invariants fail.
pub fn verify_quant_simd_fuzz_case(case: &QuantSimdFuzzCase, cov: &mut SanitizerCoverage) {
    verify_quant_simd_with_recorder(case, cov, None);
}

fn verify_quant_gqa_flash_attn(
    case: &QuantSimdFuzzCase,
    x: &[f32],
    cov: &mut SanitizerCoverage,
    rec: Option<&CoverageRecorder>,
) {
    let kv_heads = 2usize;
    let ratio = match case.gqa_ratio % 3 {
        0 => 1,
        1 => 2,
        _ => 4,
    };
    let q_heads = kv_heads * ratio;
    let head_dim = 32usize;
    let (gqa_prec, prec_arm) = match case.kv_precision {
        FuzzKvPrecision::Bf16 => (GqaKvPrecision::Bf16, 0),
        FuzzKvPrecision::Fp8E4m3 => (GqaKvPrecision::Fp8E4m3, 1),
        FuzzKvPrecision::Q8_0 => (GqaKvPrecision::Q8_0, 2),
        FuzzKvPrecision::Q4_0 => (GqaKvPrecision::Q4_0, 3),
        FuzzKvPrecision::WhtKv4 => (GqaKvPrecision::WhtKv4, 4),
    };
    cov.record_edge(10 + ratio);
    if let Some(r) = rec {
        r.record_branch(3, ratio);
        r.record_branch(4, prec_arm);
    }

    let mut cache_packed = GqaKvCache::with_precision(kv_heads, head_dim, gqa_prec);
    let mut cache_f32 = GqaKvCache::new(kv_heads, head_dim);
    let kv_stride = kv_heads * head_dim;
    for t in 0..4usize {
        let kv_slice: Vec<f32> = match x.get(t * kv_stride..(t + 1) * kv_stride) {
            Some(slice) => slice.iter().map(|&v| v * 0.15).collect(),
            None => Vec::new(),
        };
        cache_packed.push(&kv_slice, &kv_slice);
        cache_f32.push(&kv_slice, &kv_slice);
    }

    let q_vec: Vec<f32> = x
        .iter()
        .take(q_heads * head_dim)
        .map(|&v| v * 0.15)
        .collect();
    let k_unpacked = cache_packed.unpack_k_f32();
    let v_unpacked = cache_packed.unpack_v_f32();
    let mut out_packed = vec![0.0_f32; q_heads * head_dim];
    let mut out_f32 = vec![0.0_f32; q_heads * head_dim];
    let head_dim_f32 = f32::from(match u16::try_from(head_dim).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 32,
    });
    let params = GqaParams {
        num_heads: match u32::try_from(q_heads).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        num_kv_heads: match u32::try_from(kv_heads).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        head_dim: match u32::try_from(head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        seq_len: 4,
        scale: 1.0 / head_dim_f32.sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    };
    assert!(
        gqa_decode_cpu(&q_vec, &k_unpacked, &v_unpacked, &params, &mut out_packed).is_ok(),
        "packed GQA decode"
    );
    let mut out_mmq = vec![0.0_f32; q_heads * head_dim];
    let res_mmq = flm_ops::kernels::attention_gqa::gqa_flash_attn_mmq(
        &q_vec,
        &k_unpacked,
        &v_unpacked,
        &params,
        &mut out_mmq,
    );
    assert!(res_mmq.is_ok(), "gqa_flash_attn_mmq dot4I8Packed");
    assert!(
        gqa_decode_cpu(&q_vec, &cache_f32.k, &cache_f32.v, &params, &mut out_f32).is_ok(),
        "f32 GQA decode"
    );

    for ((a, mmq), b) in out_packed.iter().zip(out_mmq.iter()).zip(out_f32.iter()) {
        assert!(
            (a - b).abs() < 0.25 && (mmq - b).abs() < 0.25,
            "Packed GqaKvCache / gqa_flash_attn_mmq diverged from f32 reference: {a} / {mmq} vs {b}"
        );
    }
}

/// Run a coverage-guided `LibAFL` + `#[derive(Autarkie)]` quant SIMD & `FlashAttention` campaign
/// and return [`CorpusGrowthReport`] (`L110.O.2`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize.
///
/// # Panics
/// Panics if fewer than 4 `SanitizerCoverage` edges are covered or if any kernel check fails.
pub fn run_fuzz_l110_quant_simd_and_flash_attn_with_growth(
    seed: u64,
    iterations: usize,
) -> Result<CorpusGrowthReport, Box<dyn std::error::Error>> {
    let mut cov = SanitizerCoverage::new();
    let growth = run_coverage_guided_bytes_campaign(
        seed,
        vec![BytesInput::new(vec![0_u8; 32])],
        iterations.max(16),
        |input: &BytesInput, rec: &CoverageRecorder| {
            let mut cursor = AutarkieCursor::new(input.as_ref());
            let mut case = QuantSimdFuzzCase::autarkie_generate(&mut cursor);
            if cursor.next_bool() {
                case.autarkie_mutate(&mut cursor);
            }
            verify_quant_simd_with_recorder(&case, &mut cov, Some(rec));
            ExitKind::Ok
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(cov.covered_edges() >= 4);
        assert!(growth.nonzero_map_edges > 0);
        if iterations >= 32 {
            assert!(
                growth.corpus_grew(),
                "quant_simd_and_flash_attn must grow corpus under MaxMapFeedback: {growth:?}"
            );
        }
    }
    Ok(growth)
}

/// Run a deterministic coverage-guided `LibAFL` + `#[derive(Autarkie)]` campaign (`L110.O.2`, `L182.A`).
///
/// # Errors
/// Returns an error if the `LibAFL` executor fails to initialize.
///
/// # Panics
/// Panics if fewer than 4 `SanitizerCoverage` edges are covered, corpus fails to grow, or any kernel check fails.
pub fn run_fuzz_l110_quant_simd_and_flash_attn(
    seed: u64,
    iterations: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    let growth = run_fuzz_l110_quant_simd_and_flash_attn_with_growth(seed, iterations)?;
    Ok(growth.executions)
}
