//! Gate R GPU parity tests for `record_gemm_4bit_accum` routing `PackedBf16x2` weights onto
//! `mmq_4bit_packed` (`MatmulPlan::IntegerMmq`) for both `accumulate = false` and `accumulate = true`.

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Result, WeightScheme};
use flm_model::{
    ModelConfig,
    model::graph_weights::{DeviceQuantWeights, QuantScaleBiasBuffers},
    modules::QuantLinear,
};
use flm_ops::{
    KernelRegistry,
    kernels::{
        gemm::{GemmCpuInputs, gemm_cpu},
        qgemm::{QUANT_GROUP_SIZE, unpack_packed_bf16x2_sb},
    },
    registry::{
        GpuMatmulTraceEvent, MatmulPlan, clear_gpu_matmul_trace, disable_gpu_matmul_trace,
        gpu_matmul_trace,
    },
};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

use super::{GemmWeights, record_gemm_4bit_accum};
use crate::{
    device::{DevicePreference, select_compute_device},
    state_machine::drivers::build_seeded_random_model,
};

const SEED_PACKED_MMQ_ACCUM: u64 = 0x1E22_4B17_AA55;
const TEST_M: usize = 64;
const TEST_N: usize = 96;
const TEST_K: usize = 128;
const NIBBLES_PER_WORD: usize = 8;
const KERNEL_ID_QMM_4BIT: &str = "qmm_4bit";
const MAX_ABS_TOL_VS_F32: f32 = 1.5e-1;
const MAX_REL_TOL_VS_F32: f32 = 5.0e-2;

fn next_centered_f32(rng: &mut RomuDuoJrRand, scale: f32) -> f32 {
    let [b0, b1, ..] = rng.next().to_le_bytes();
    let raw = u16::from_le_bytes([b0, b1]);
    ((f32::from(raw) / f32::from(u16::MAX)) * 2.0 - 1.0) * scale
}

fn next_u32(rng: &mut RomuDuoJrRand) -> u32 {
    let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

#[test]
fn test_record_affine4_packed_gemm_uses_integer_mmq_for_overwrite_and_accumulate() -> Result<()> {
    let _guard = serial_guard();
    let dev: Arc<dyn ComputeDevice> = match select_compute_device(DevicePreference::Vulkan) {
        Ok(ctx) => ctx,
        Err(err) => {
            if require_gpu_env() {
                return Err(flm_common::Error::Compute(format!(
                    "Vulkan context required: {err}"
                )));
            }
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            return Ok(());
        }
    };
    if !dev.caps().has_integer_dot_product || dev.caps().supports_metal_objects {
        return Ok(());
    }

    let mut kernels = KernelRegistry::new(Arc::clone(&dev))?;
    // Simulate a Mali-G710 / discrete non-CoopMat16 GPU by disabling CoopMat16 (`qmm_4bit`).
    kernels.disable_kernel(KERNEL_ID_QMM_4BIT);
    assert_eq!(
        kernels.matmul_plan(
            TEST_M,
            WeightScheme::Affine4 {
                group: QUANT_GROUP_SIZE,
            },
        ),
        MatmulPlan::IntegerMmq
    );

    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let model = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_PACKED_MMQ_ACCUM);

    let mut rng = RomuDuoJrRand::with_seed(SEED_PACKED_MMQ_ACCUM);
    let a: Vec<f32> = std::iter::repeat_with(|| next_centered_f32(&mut rng, 1.25))
        .take(TEST_M * TEST_K)
        .collect();
    let words_per_row = TEST_K.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = TEST_K.div_euclid(QUANT_GROUP_SIZE);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(&mut rng))
        .take(TEST_N * words_per_row)
        .collect();
    let mut scales_bf16 = Vec::with_capacity(TEST_N * groups_per_row);
    let mut biases_bf16 = Vec::with_capacity(TEST_N * groups_per_row);
    let mut scales_f32 = Vec::with_capacity(TEST_N * groups_per_row);
    let mut biases_f32 = Vec::with_capacity(TEST_N * groups_per_row);
    for _ in 0..(TEST_N * groups_per_row) {
        let s = 0.02 + next_centered_f32(&mut rng, 0.015).abs();
        let b = -7.5 * s + next_centered_f32(&mut rng, 0.02);
        let sb_s = half::bf16::from_f32(s);
        let sb_b = half::bf16::from_f32(b);
        scales_bf16.push(sb_s);
        biases_bf16.push(sb_b);
        let packed = u32::from(sb_s.to_bits()) | (u32::from(sb_b.to_bits()) << 16);
        let (us, ub) = unpack_packed_bf16x2_sb(packed);
        scales_f32.push(us);
        biases_f32.push(ub);
    }

    let linear = QuantLinear::new(
        TEST_K,
        TEST_N,
        QUANT_GROUP_SIZE,
        w_q.clone(),
        scales_bf16,
        biases_bf16,
    );
    let dev_weights = DeviceQuantWeights::upload(
        dev.as_ref(),
        &linear,
        flm_model::model::graph_weights::WeightRef::model(
            flm_model::model::graph_weights::TensorRole::LmHead,
        ),
    )?;
    assert!(
        matches!(
            dev_weights.scale_bias,
            QuantScaleBiasBuffers::PackedBf16x2(_)
        ),
        "Vulkan Affine4 upload must produce PackedBf16x2 scale/bias"
    );

    let mut f32_ref = vec![0.0_f32; TEST_M * TEST_N];
    let mut gemm_in = GemmCpuInputs {
        a: &a,
        w_q: &w_q,
        scales: &scales_f32,
        biases: &biases_f32,
        proj_bias: None,
        m: TEST_M,
        n: TEST_N,
        k: TEST_K,
        out_c: &mut f32_ref,
    };
    gemm_cpu(&mut gemm_in)?;

    let residual_init: Vec<f32> = std::iter::repeat_with(|| next_centered_f32(&mut rng, 2.0))
        .take(TEST_M * TEST_N)
        .collect();
    let in_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &a)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    for accumulate in [false, true] {
        let initial = if accumulate {
            residual_init.clone()
        } else {
            vec![-99.0_f32; TEST_M * TEST_N]
        };
        let out_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &initial)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        clear_gpu_matmul_trace();
        let mut cmd = CommandStream::recording(Arc::clone(&dev))
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        record_gemm_4bit_accum(
            &mut cmd,
            &model,
            &kernels,
            (&in_buf, GemmWeights::from(&dev_weights), &out_buf),
            (TEST_M, TEST_N, TEST_K),
            accumulate,
        )?;
        cmd.submit_and_wait()
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        let trace = gpu_matmul_trace();
        disable_gpu_matmul_trace();

        assert!(
            trace.iter().any(|ev| matches!(
                ev,
                GpuMatmulTraceEvent::MatmulPlanSelected {
                    m_tokens,
                    plan: MatmulPlan::IntegerMmq,
                    ..
                } if *m_tokens == TEST_M
            )),
            "accumulate={accumulate}: expected PackedBf16x2 GEMM to dispatch MatmulPlan::IntegerMmq, got trace={trace:?}"
        );

        let mut got = vec![0.0_f32; TEST_M * TEST_N];
        out_buf
            .read_into(&mut got)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

        let mut max_diff = 0.0_f32;
        let mut max_ref = 0.0_f32;
        for (idx, (&actual, &gemm_val)) in got.iter().zip(&f32_ref).enumerate() {
            assert!(
                actual.is_finite(),
                "non-finite output at idx={idx} (accumulate={accumulate})"
            );
            let expected = if accumulate {
                residual_init[idx] + gemm_val
            } else {
                gemm_val
            };
            max_diff = max_diff.max((actual - expected).abs());
            max_ref = max_ref.max(expected.abs());
        }
        let rel = max_diff / max_ref.max(1.0);
        assert!(
            max_diff < MAX_ABS_TOL_VS_F32 && rel < MAX_REL_TOL_VS_F32,
            "accumulate={accumulate}: PackedBf16x2 IntegerMmq diverged from f32 reference: max_diff={max_diff:.6e}, rel={rel:.6e}"
        );
    }

    Ok(())
}

#[derive(Clone, Copy)]
struct Affine8RefShape {
    rows: usize,
    cols: usize,
    inner_dim: usize,
    group_size: usize,
}

fn eval_affine8_cpu_ref(
    activations: &[f32],
    w_q: &[u32],
    scales: &[f32],
    biases: &[f32],
    shape: Affine8RefShape,
) -> Result<Vec<f32>> {
    let words_per_row = shape.inner_dim.div_euclid(4);
    let groups_per_row = shape.inner_dim.div_euclid(shape.group_size);
    let mut out = Vec::with_capacity(shape.rows * shape.cols);
    for row in 0..shape.rows {
        let act_row = activations
            .get(row * shape.inner_dim..(row + 1) * shape.inner_dim)
            .ok_or_else(|| {
                flm_common::Error::InvalidShape("affine8 activation row OOB".to_owned())
            })?;
        for col in 0..shape.cols {
            let weight_row = w_q
                .get(col * words_per_row..(col + 1) * words_per_row)
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape("affine8 weight row OOB".to_owned())
                })?;
            let row_scales = scales
                .get(col * groups_per_row..(col + 1) * groups_per_row)
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape("affine8 scale row OOB".to_owned())
                })?;
            let row_biases = biases
                .get(col * groups_per_row..(col + 1) * groups_per_row)
                .ok_or_else(|| {
                    flm_common::Error::InvalidShape("affine8 bias row OOB".to_owned())
                })?;
            let mut acc = 0.0_f32;
            for (kk, &act_val) in act_row.iter().enumerate() {
                let word = *weight_row.get(kk.div_euclid(4)).ok_or_else(|| {
                    flm_common::Error::InvalidShape("affine8 weight word OOB".to_owned())
                })?;
                let [code_byte, ..] = (word >> ((kk & 3) * 8)).to_le_bytes();
                let grp = kk.div_euclid(shape.group_size);
                let group_scale = *row_scales.get(grp).ok_or_else(|| {
                    flm_common::Error::InvalidShape("affine8 scale OOB".to_owned())
                })?;
                let group_bias = *row_biases.get(grp).ok_or_else(|| {
                    flm_common::Error::InvalidShape("affine8 bias OOB".to_owned())
                })?;
                let weight = group_scale * f32::from(code_byte) + group_bias;
                acc += act_val * weight;
            }
            out.push(acc);
        }
    }
    Ok(out)
}

#[test]
fn test_record_affine8_tiled_gemm_zero_scratch_parity_m15_m16_m64() -> Result<()> {
    let _guard = serial_guard();
    let dev: Arc<dyn ComputeDevice> = match select_compute_device(DevicePreference::Vulkan) {
        Ok(ctx) => ctx,
        Err(err) => {
            if require_gpu_env() {
                return Err(flm_common::Error::Compute(format!(
                    "Vulkan context required: {err}"
                )));
            }
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            return Ok(());
        }
    };
    let kernels = KernelRegistry::new(Arc::clone(&dev))?;
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let model = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_PACKED_MMQ_ACCUM);
    let mut rng = RomuDuoJrRand::with_seed(SEED_PACKED_MMQ_ACCUM ^ 0xA8_711E_D001);

    let (n, k) = (96usize, 128usize);
    let words_per_row = k.div_euclid(4);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(&mut rng))
        .take(n * words_per_row)
        .collect();

    for group_size in [32usize, 64usize] {
        let groups_per_row = k.div_euclid(group_size);
        let scales: Vec<f32> =
            std::iter::repeat_with(|| 0.01 + next_centered_f32(&mut rng, 0.01).abs())
                .take(n * groups_per_row)
                .collect();
        let biases: Vec<f32> = std::iter::repeat_with(|| next_centered_f32(&mut rng, 0.5))
            .take(n * groups_per_row)
            .collect();
        let mat = flm_quant::Affine8QuantizedMat {
            in_features: k,
            out_features: n,
            group_size,
            w_q: w_q.clone(),
            scales: scales.clone(),
            biases: biases.clone(),
            scales_f16: Vec::new(),
            biases_f16: Vec::new(),
        };
        let linear =
            QuantLinear::from_repacked_tiles(flm_model::modules::RepackedTiles::Affine8(mat));
        let dev_weights = DeviceQuantWeights::upload(
            dev.as_ref(),
            &linear,
            flm_model::model::graph_weights::WeightRef::model(
                flm_model::model::graph_weights::TensorRole::LmHead,
            ),
        )?;
        assert!(dev_weights.is_affine8());

        for m in [15usize, 16usize, 64usize] {
            let a: Vec<f32> = std::iter::repeat_with(|| next_centered_f32(&mut rng, 1.0))
                .take(m * k)
                .collect();
            let cpu_ref = eval_affine8_cpu_ref(
                &a,
                &w_q,
                &scales,
                &biases,
                Affine8RefShape {
                    rows: m,
                    cols: n,
                    inner_dim: k,
                    group_size,
                },
            )?;
            let residual_init: Vec<f32> =
                std::iter::repeat_with(|| next_centered_f32(&mut rng, 1.5))
                    .take(m * n)
                    .collect();
            let in_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &a)
                .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

            for accumulate in [false, true] {
                let initial = if accumulate {
                    residual_init.clone()
                } else {
                    vec![-77.0_f32; m * n]
                };
                let out_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &initial)
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                let mut cmd = CommandStream::recording(Arc::clone(&dev))
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                record_gemm_4bit_accum(
                    &mut cmd,
                    &model,
                    &kernels,
                    (&in_buf, GemmWeights::from(&dev_weights), &out_buf),
                    (m, n, k),
                    accumulate,
                )?;
                assert_eq!(
                    cmd.retained_transient_buffer_count(),
                    0,
                    "gemm_affine8_tiled (gs={group_size}, m={m}, accum={accumulate}) must allocate zero transient scratch"
                );
                cmd.submit_and_wait()
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                let mut got = vec![0.0_f32; m * n];
                out_buf
                    .read_into(&mut got)
                    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                let mut max_diff = 0.0_f32;
                for (idx, (&actual, &base)) in got.iter().zip(&cpu_ref).enumerate() {
                    let expected = if accumulate {
                        residual_init[idx] + base
                    } else {
                        base
                    };
                    max_diff = max_diff.max((actual - expected).abs());
                }
                assert!(
                    max_diff < 1.0e-3,
                    "gemm_affine8_tiled (gs={group_size}, m={m}, accum={accumulate}) diverged: max_diff={max_diff:.6e}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_can_use_affine4_integer_mmq_stays_enabled_above_small_m_on_sg16() {
    let mut sg16_caps = flm_ops::CpuDevice::new().caps().clone();
    sg16_caps.has_integer_dot_product = true;
    sg16_caps.supports_aliased_storage_bindings = true;
    sg16_caps.subgroup.subgroup_size = 16;

    assert!(!super::can_use_affine4_integer_mmq(
        &sg16_caps,
        MatmulPlan::IntegerMmq,
        8,
        128,
        false,
    ));
    // Measured on Pixel Fold Mali-G710 (SG16): dot4I8Packed mmq_4bit beats fp32
    // gemm_4bit_tiled_m16 by 18-26% at M=15 across gemma-4-e2b and qwen3.5-{0.8b,2b}.
    assert!(super::can_use_affine4_integer_mmq(
        &sg16_caps,
        MatmulPlan::IntegerMmq,
        15,
        128,
        false,
    ));
    assert!(super::can_use_affine4_integer_mmq(
        &sg16_caps,
        MatmulPlan::IntegerMmq,
        17,
        128,
        false,
    ));
}
