// verification-level: V5
//! GPU ↔ host-codec parity for the K-quant / I-quant super-block family kernels (`L148.A.1`):
//! `qmv_kquant.tmpl.wgsl` (`MatmulPlan::Mmv`, `M == 1`) and `mmq_kquant.tmpl.wgsl`
//! (`MatmulPlan::IntegerMmq`, `M > 8`) for `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_XS`.
//!
//! Expected values come from the committed `flm_quant` block codecs (`Block*::dequantize_into`)
//! through [`kquant_matmul_cpu`]; tolerances are derived from the data — `f32` accumulation over
//! `K` terms for MMV, plus the `BlockQ8_1` activation rounding step (`amax / 127 / 2`) weighted
//! by the dequantized block magnitudes for MMQ — never a fixed epsilon.
//!
//! Gate R: routing `WeightScheme::Q6K` through the `Q4_K` layout
//! (`KquantLayout::for_scheme(Q6K) => Q4_K`) makes the first `Q6_K` MMV row exceed its tolerance.
#![cfg(test)]

use std::sync::Arc;

use flm_common::{DType, Result, Shape, WeightScheme};
use flm_ops::{
    GpuTensor,
    kernels::{
        KQUANT_SCHEMES, KquantBlocks, KquantLayout, KquantMatmulTensors, Q8_1_BLOCK_ELEMS,
        compile_mmq_kquant_kernel, compile_qmv_kquant_kernel, compile_quantize_q8_1_kernel,
        kquant_bytes_to_words, kquant_kernel_ids, kquant_matmul_cpu, kquant_row_bytes,
        mmq_kquant_gpu, qmv_kquant_gpu,
    },
    registry::{MatmulPlan, SMALL_M_MAX},
};
use flm_quant::{BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, QK_K};
use gpu_compute::{
    ComputeDevice, DeviceCaps, DeviceKindHint, MailboxSupport, SubgroupSupport, UploadStrategy,
    vulkan::Context,
};

/// Output rows: not a multiple of the MMQ tile (`32`) so the partial-tile guard is exercised.
const OUT_FEATURES: usize = 40;
/// Reduction width: three super-blocks per row, so `Q6_K` (`630 B`) and `Q3_K` (`330 B`) rows
/// start on 2-byte (not 4-byte) boundaries and the half-word stitching path is exercised.
const IN_FEATURES: usize = 3 * QK_K;
/// MMQ token count: above `SMALL_M_MAX`, below one `TILE_M`.
const MMQ_TOKENS: usize = 24;
/// Bound on `f32` accumulation drift relative to `Σ|w·x|` for `K ≤ 768` terms
/// (`768 · 2^-24 ≈ 4.6e-5`; the GPU and host sum in different orders).
const MMV_SUM_ABS_REL_TOL: f32 = 1e-4;
/// Half the `BlockQ8_1` quantization step as a fraction of the block's `amax` (`d = amax / 127`).
const Q8_1_HALF_STEP_OVER_AMAX: f32 = 0.5 / 127.0;
/// `Q8_1` maximum code magnitude.
const Q8_1_MAX_CODE: f32 = 127.0;
const PROJ_BIAS_SEED: usize = 9_001;

fn pseudo_random(len: usize, seed: usize, amplitude: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let phase_u16 = match u16::try_from(i + seed).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u16::MAX,
            };
            let phase = f32::from(phase_u16);
            amplitude * (0.61 * (phase * 0.173).sin() - 0.39 * (phase * 0.067).cos())
        })
        .collect()
}

/// Quantizes `dense` (`rows × IN_FEATURES`) into `scheme` super-blocks via the host codec.
fn quantize_rows(scheme: WeightScheme, dense: &[f32]) -> KquantBlocks {
    let supers: Vec<[f32; QK_K]> = dense
        .as_chunks::<QK_K>()
        .0
        .iter()
        .map(|c| {
            let mut arr = [0.0_f32; QK_K];
            arr.copy_from_slice(c);
            arr
        })
        .collect();
    match scheme {
        WeightScheme::Q6K => {
            KquantBlocks::Q6K(supers.iter().map(BlockQ6_K::quantize_superblock).collect())
        }
        WeightScheme::Q5K => {
            KquantBlocks::Q5K(supers.iter().map(BlockQ5_K::quantize_superblock).collect())
        }
        WeightScheme::Q4K => {
            KquantBlocks::Q4K(supers.iter().map(BlockQ4_K::quantize_superblock).collect())
        }
        WeightScheme::Q3K => {
            KquantBlocks::Q3K(supers.iter().map(BlockQ3_K::quantize_superblock).collect())
        }
        WeightScheme::Q2K => {
            KquantBlocks::Q2K(supers.iter().map(BlockQ2_K::quantize_superblock).collect())
        }
        WeightScheme::Iq4Xs => KquantBlocks::Iq4Xs(
            supers
                .iter()
                .map(BlockIQ4_XS::quantize_superblock)
                .collect(),
        ),
        other => panic!("{other:?} is not part of the K-quant family under test"),
    }
}

/// `Σ_k |w[n,k] · x[k]|` per output row — the magnitude the `f32` accumulation tolerance scales with.
fn sum_abs_terms(dense_w: &[f32], x: &[f32], out_features: usize) -> Vec<f32> {
    dense_w
        .as_chunks::<IN_FEATURES>()
        .0
        .iter()
        .take(out_features)
        .map(|row| row.iter().zip(x).map(|(w, xv)| (w * xv).abs()).sum())
        .collect()
}

/// Worst-case `BlockQ8_1` activation rounding contribution for token `x` against weight row `w`:
/// `Σ_blocks (amax_b / 127 / 2) · Σ_{k∈b} |w_k|`.
fn q8_1_rounding_bound(w_row: &[f32], x_row: &[f32]) -> f32 {
    w_row
        .as_chunks::<Q8_1_BLOCK_ELEMS>()
        .0
        .iter()
        .zip(x_row.as_chunks::<Q8_1_BLOCK_ELEMS>().0.iter())
        .map(|(w_b, x_b)| {
            let amax = x_b.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let w_l1: f32 = w_b.iter().map(|w| w.abs()).sum();
            amax * Q8_1_HALF_STEP_OVER_AMAX * w_l1
        })
        .sum()
}

struct SchemeFixture {
    scheme: WeightScheme,
    bytes: Vec<u8>,
    dense_w: Vec<f32>,
}

fn build_fixture(scheme: WeightScheme, seed: usize) -> Result<SchemeFixture> {
    let source = pseudo_random(OUT_FEATURES * IN_FEATURES, seed, 1.0);
    let blocks = quantize_rows(scheme, &source);
    let bytes = blocks.encode();
    assert_eq!(
        bytes.len(),
        OUT_FEATURES * kquant_row_bytes(scheme, IN_FEATURES)?,
        "{scheme:?} encoded payload size"
    );
    // Codec gate: the byte layout round-trips exactly and matches the independent GGUF
    // dequantizer (`flm_quant::dequant_gguf_tensor`, `L144.A.2`).
    assert_eq!(
        KquantBlocks::decode(scheme, &bytes)?,
        blocks,
        "{scheme:?} decode(encode(blocks)) round trip"
    );
    let dense_w = blocks.dequantize_all()?;
    let mut independent = vec![0.0_f32; dense_w.len()];
    flm_quant::dequant_gguf_tensor(gguf_type(scheme), &bytes, &mut independent)?;
    assert_eq!(
        dense_w, independent,
        "{scheme:?} host codec vs GGUF reference dequantizer"
    );
    Ok(SchemeFixture {
        scheme,
        bytes,
        dense_w,
    })
}

const fn gguf_type(scheme: WeightScheme) -> flm_quant::GgufTensorType {
    match scheme {
        WeightScheme::Q6K => flm_quant::GgufTensorType::Q6K,
        WeightScheme::Q5K => flm_quant::GgufTensorType::Q5K,
        WeightScheme::Q4K => flm_quant::GgufTensorType::Q4K,
        WeightScheme::Q3K => flm_quant::GgufTensorType::Q3K,
        WeightScheme::Q2K => flm_quant::GgufTensorType::Q2K,
        _ => flm_quant::GgufTensorType::Iq4Xs,
    }
}

fn open_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(c) => Some(Arc::new(c)),
        Err(err) => {
            tracing::warn!("Skipping GPU parity test (no Vulkan device): {err}");
            None
        }
    }
}

fn check_mmv(device: &Arc<dyn ComputeDevice>, fx: &SchemeFixture) -> Result<()> {
    let x = pseudo_random(IN_FEATURES, 313, 1.0);
    let proj_bias = pseudo_random(OUT_FEATURES, PROJ_BIAS_SEED, 0.25);
    let mut expected = vec![0.0_f32; OUT_FEATURES];
    kquant_matmul_cpu(
        fx.scheme,
        &fx.bytes,
        &x,
        &mut expected,
        (1, OUT_FEATURES, IN_FEATURES),
    )?;
    let sum_abs = sum_abs_terms(&fx.dense_w, &x, OUT_FEATURES);

    let words = kquant_bytes_to_words(&fx.bytes);
    let gpu_x = GpuTensor::from_f32(Arc::clone(device), Shape::from([IN_FEATURES]), &x)?;
    let gpu_w = GpuTensor::from_u32(Arc::clone(device), Shape::from([words.len()]), &words)?;
    let gpu_out = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([OUT_FEATURES]))?;
    let gpu_bias =
        GpuTensor::from_f32(Arc::clone(device), Shape::from([OUT_FEATURES]), &proj_bias)?;

    for with_bias in [false, true] {
        let kernel = compile_qmv_kquant_kernel(device.as_ref(), fx.scheme, DType::F32, with_bias)?;
        assert_eq!(kernel.id(), kquant_kernel_ids(fx.scheme)?.0);
        let tensors = KquantMatmulTensors {
            x: &gpu_x,
            w_q: &gpu_w,
            out: &gpu_out,
            proj_bias: with_bias.then_some(&gpu_bias),
        };
        qmv_kquant_gpu(
            kernel.as_ref(),
            &tensors,
            fx.scheme,
            (OUT_FEATURES, IN_FEATURES),
        )?;
        let got = gpu_out.read_f32()?;
        for (n, ((g, e), s)) in got.iter().zip(&expected).zip(&sum_abs).enumerate() {
            let want = if with_bias { e + proj_bias[n] } else { *e };
            let tol = MMV_SUM_ABS_REL_TOL * s;
            let diff = (g - want).abs();
            assert!(
                diff <= tol,
                "{:?} MMV (with_bias={with_bias}) row {n}: gpu={g} host={want} |diff|={diff} > tol={tol} (first Q-block of the row is super-block {})",
                fx.scheme,
                (n * IN_FEATURES).div_euclid(QK_K)
            );
        }
    }
    Ok(())
}

fn check_mmq(device: &Arc<dyn ComputeDevice>, fx: &SchemeFixture) -> Result<()> {
    let x = pseudo_random(MMQ_TOKENS * IN_FEATURES, 777, 1.0);
    let proj_bias = pseudo_random(OUT_FEATURES, PROJ_BIAS_SEED, 0.25);
    let mut expected = vec![0.0_f32; MMQ_TOKENS * OUT_FEATURES];
    kquant_matmul_cpu(
        fx.scheme,
        &fx.bytes,
        &x,
        &mut expected,
        (MMQ_TOKENS, OUT_FEATURES, IN_FEATURES),
    )?;

    let words = kquant_bytes_to_words(&fx.bytes);
    let gpu_x = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([MMQ_TOKENS, IN_FEATURES]),
        &x,
    )?;
    let gpu_w = GpuTensor::from_u32(Arc::clone(device), Shape::from([words.len()]), &words)?;
    let gpu_out =
        GpuTensor::alloc_f32(Arc::clone(device), Shape::from([MMQ_TOKENS, OUT_FEATURES]))?;
    let gpu_bias =
        GpuTensor::from_f32(Arc::clone(device), Shape::from([OUT_FEATURES]), &proj_bias)?;
    let quantize = compile_quantize_q8_1_kernel(device.as_ref())?;

    for with_bias in [false, true] {
        let kernel = compile_mmq_kquant_kernel(device.as_ref(), fx.scheme, DType::F32, with_bias)?;
        assert_eq!(kernel.id(), kquant_kernel_ids(fx.scheme)?.1);
        let tensors = KquantMatmulTensors {
            x: &gpu_x,
            w_q: &gpu_w,
            out: &gpu_out,
            proj_bias: with_bias.then_some(&gpu_bias),
        };
        mmq_kquant_gpu(
            kernel.as_ref(),
            quantize.as_ref(),
            &tensors,
            fx.scheme,
            (MMQ_TOKENS, OUT_FEATURES, IN_FEATURES),
        )?;
        let got = gpu_out.read_f32()?;
        for m in 0..MMQ_TOKENS {
            let x_row = &x[m * IN_FEATURES..(m + 1) * IN_FEATURES];
            let sum_abs = sum_abs_terms(&fx.dense_w, x_row, OUT_FEATURES);
            for n in 0..OUT_FEATURES {
                let w_row = &fx.dense_w[n * IN_FEATURES..(n + 1) * IN_FEATURES];
                let idx = m * OUT_FEATURES + n;
                let want = if with_bias {
                    expected[idx] + proj_bias[n]
                } else {
                    expected[idx]
                };
                let tol = q8_1_rounding_bound(w_row, x_row)
                    + MMV_SUM_ABS_REL_TOL * sum_abs[n]
                    + MMV_SUM_ABS_REL_TOL * sum_abs[n] / Q8_1_MAX_CODE;
                let diff = (got[idx] - want).abs();
                assert!(
                    diff <= tol,
                    "{:?} MMQ (with_bias={with_bias}) token {m} row {n}: gpu={} host={want} |diff|={diff} > tol={tol}",
                    fx.scheme,
                    got[idx]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_l148_kquant_family_gpu_parity() -> Result<()> {
    let Some(device) = open_device() else {
        return Ok(());
    };
    for (i, scheme) in KQUANT_SCHEMES.into_iter().enumerate() {
        let fx = build_fixture(scheme, 1_000 + i * 97)?;
        check_mmv(&device, &fx)?;
        check_mmq(&device, &fx)?;
    }
    Ok(())
}

const fn plan_caps(integer_dot: bool, coopmat: bool) -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size: 32,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 128 * 1024 * 1024,
        max_buffer_size: 128 * 1024 * 1024,
        min_storage_buffer_offset_alignment: 64,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16: true,
        supports_timestamps: false,
        supports_cooperative_matrix: coopmat,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: integer_dot,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::DiscreteGpu,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

/// Every K-quant scheme resolves `Mmv` at `M == 1` and `IntegerMmq` / `CoopMat16` above the
/// small-M window, exactly like `Q4_K` / `IQ4_NL`.
#[test]
fn test_l148_kquant_schemes_resolve_matmul_plans() {
    const LARGE_M: usize = 64;
    let int_dot = plan_caps(true, false);
    let coopmat = plan_caps(true, true);
    let neither = plan_caps(false, false);
    for scheme in KQUANT_SCHEMES {
        assert_eq!(
            MatmulPlan::resolve(1, scheme, &int_dot),
            MatmulPlan::Mmv,
            "{scheme:?}"
        );
        assert_eq!(
            MatmulPlan::resolve(SMALL_M_MAX, scheme, &int_dot),
            MatmulPlan::SmallMMmq,
            "{scheme:?}"
        );
        assert_eq!(
            MatmulPlan::resolve(LARGE_M, scheme, &int_dot),
            MatmulPlan::IntegerMmq,
            "{scheme:?}"
        );
        assert_eq!(
            MatmulPlan::resolve(LARGE_M, scheme, &coopmat),
            MatmulPlan::CoopMat16,
            "{scheme:?}"
        );
        assert_eq!(
            MatmulPlan::resolve(LARGE_M, scheme, &neither),
            MatmulPlan::HandTiledWgsl,
            "{scheme:?}"
        );
        assert_eq!(
            MatmulPlan::resolve(1, scheme, &int_dot),
            MatmulPlan::resolve(1, WeightScheme::Q4K, &int_dot)
        );
    }
    // Layout tuples are distinct per scheme: no two formats share a decoder instantiation.
    let layouts: Vec<KquantLayout> = KQUANT_SCHEMES
        .iter()
        .map(|s| KquantLayout::for_scheme(*s).unwrap_or_else(|e| panic!("{e}")))
        .collect();
    for (i, a) in layouts.iter().enumerate() {
        for b in layouts.iter().skip(i + 1) {
            assert_ne!(a, b);
        }
    }
    assert!(KquantLayout::for_scheme(WeightScheme::Iq4Nl).is_err());
}
