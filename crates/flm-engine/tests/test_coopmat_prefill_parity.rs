// verification-level: V5
//! End-to-end acceptance tests for hardware-accelerated prefill GEMM routing (`L137.A.1`,
//! `docs/design/llama_cpp_parity.md` §2.1–§2.3, §2.6):
//! 1. `test_matmul_plan_selection_table`: Exhaustive `MatmulPlan` selection table verification across
//!    `supports_cooperative_matrix`, `supports_metal_objects`, `has_integer_dot_product`, and baseline
//!    fallback for `M in {1, 4, 8, 16, 64}`.
//! 2. `test_mmq_vs_gemm_f32`: Tiled integer `BlockQ8_1` `mmq.tmpl.wgsl` (`Q4_0`, `Q4_K`, `IQ4_NL`)
//!    numerical parity against `gemm_f32` over dequantized weights (`(M=32, N=128, K=256)`).
//! 3. `test_coopmat_prefill_parity`: `ChunkedPrefill::run_gpu_batched` at `M = 32` and `M = 128`
//!    versus CPU `ChunkedPrefill::run` reference logits (top-1 token match and max logit diff `< 5e-2`).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Shape, WeightScheme};
use flm_engine::{
    SessionState,
    prefill::{
        PrefillChunkSize,
        chunked::ChunkedPrefill,
        gpu_batched::{GpuPrefillTraceEvent, last_gpu_prefill_trace},
    },
};
use flm_model::{
    MlpModule, ModelConfig, QuantLinear, RmsNorm, constants::NIBBLES_PER_U32, model::Model,
};
use flm_ops::{
    GpuTensor,
    kernels::{
        gemm::{GemmCpuInputs, GemmTensors},
        gemm_f32::{GemmF32Spec, GemmLayout, gemm_f32_cpu, gemm_f32_gpu},
        qgemm::{MmqBlockFormat, mmq_cpu, mmq_gpu},
    },
    registry::{KernelRegistry, MatmulPlan},
};
use flm_testkit::{
    TinyModelSpec,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::{
    ComputeDevice, DeviceCaps, DeviceKindHint, MailboxSupport, SubgroupSupport, UploadStrategy,
    vulkan::Context,
};

const RNG_SEED: u64 = 0x137A_0001_CAFE_BEEF;
const MAX_ABS_TOL: f32 = 5e-2;
const MIN_COSINE: f64 = 0.999;
const SCALE_AMPLITUDE: f32 = 0.03;
const BIAS_AMPLITUDE: f32 = 0.01;
const NORM_AMPLITUDE: f32 = 0.25;
const NORM_CENTRE: f32 = 1.0;
const ROUTER_AMPLITUDE: f32 = 0.5;
const ROUTER_BIAS_AMPLITUDE: f32 = 0.1;

const fn make_caps(coop_matrix: bool, metal_objects: bool, integer_dot: bool) -> DeviceCaps {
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
        supports_cooperative_matrix: coop_matrix,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: metal_objects,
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

fn randomize_linear(rng: &mut RomuDuoJrRand, linear: &mut QuantLinear) {
    let elems = linear.out_features.saturating_mul(linear.in_features);
    if elems == 0 || linear.group_size == 0 {
        return;
    }
    let words = elems.div_euclid(NIBBLES_PER_U32);
    let groups = elems.div_euclid(linear.group_size);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(rng))
        .take(words)
        .collect();
    let scales: Vec<_> = std::iter::repeat_with(|| {
        bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
            rng,
            SCALE_AMPLITUDE,
        )))
    })
    .take(groups)
    .collect();
    let biases: Vec<_> = std::iter::repeat_with(|| {
        bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
            rng,
            BIAS_AMPLITUDE,
        )))
    })
    .take(groups)
    .collect();
    *linear = QuantLinear::new(
        linear.in_features,
        linear.out_features,
        linear.group_size,
        w_q,
        scales,
        biases,
    );
}

fn randomize_norm(rng: &mut RomuDuoJrRand, norm: &mut RmsNorm) {
    for w in &mut norm.weight {
        *w = NORM_CENTRE + bf16_exact_signed(rng, NORM_AMPLITUDE);
    }
}

fn randomize_vec(rng: &mut RomuDuoJrRand, values: &mut [f32], amplitude: f32) {
    for v in values {
        *v = bf16_exact_signed(rng, amplitude);
    }
}

fn build_seeded_model_on_device(device: Arc<dyn ComputeDevice>) -> flm_common::Result<Model> {
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = config.max_position_embeddings.max(256);
    let mut model = Model::zeros(device, &config);
    let mut rng = RomuDuoJrRand::with_seed(RNG_SEED);
    randomize_linear(&mut rng, &mut model.word_embeddings);
    randomize_linear(&mut rng, &mut model.lm_head);
    randomize_norm(&mut rng, &mut model.norm);
    for layer in &mut model.layers {
        randomize_norm(&mut rng, &mut layer.input_layernorm);
        randomize_norm(&mut rng, &mut layer.post_attention_layernorm);
        match &mut layer.mlp {
            MlpModule::Dense(dense) => {
                randomize_linear(&mut rng, &mut dense.gate_proj);
                randomize_linear(&mut rng, &mut dense.up_proj);
                randomize_linear(&mut rng, &mut dense.down_proj);
            }
            MlpModule::Moe(moe) => {
                randomize_vec(&mut rng, &mut moe.gate_weight, ROUTER_AMPLITUDE);
                randomize_vec(&mut rng, &mut moe.expert_bias, ROUTER_BIAS_AMPLITUDE);
                randomize_linear(&mut rng, &mut moe.shared_up_proj);
                randomize_linear(&mut rng, &mut moe.shared_gate_proj);
                randomize_linear(&mut rng, &mut moe.shared_down_proj);
                for expert in &mut moe.experts {
                    randomize_linear(&mut rng, &mut expert.up_proj);
                    randomize_linear(&mut rng, &mut expert.gate_proj);
                    randomize_linear(&mut rng, &mut expert.down_proj);
                }
            }
        }
    }
    let model = Model::new(
        Arc::clone(&model.context),
        model.config.clone(),
        model.plans.clone(),
        model.word_embeddings,
        model.layers,
        model.norm,
        model.lm_head,
    );
    Ok(model)
}

fn argmax_token(logits: &[f32]) -> usize {
    logits
        .iter()
        .copied()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

#[test]
fn test_matmul_plan_selection_table() {
    let m_values = [1usize, 4, 8, 16, 64];

    // 1. Baseline fallback (`supports_cooperative_matrix = false`, `supports_metal_objects = false`, `has_integer_dot_product = false`)
    let caps_base = make_caps(false, false, false);
    for &m in &m_values {
        let expected = match m {
            1 => MatmulPlan::Mmv,
            4 | 8 => MatmulPlan::SmallMMmq,
            _ => MatmulPlan::HandTiledWgsl,
        };
        assert_eq!(
            MatmulPlan::resolve(m, WeightScheme::Affine4 { group: 64 }, &caps_base),
            expected
        );
    }

    // 2. Integer dot-product (`has_integer_dot_product = true`)
    let caps_int_dot = make_caps(false, false, true);
    for &m in &m_values {
        let expected = match m {
            1 => MatmulPlan::Mmv,
            4 | 8 => MatmulPlan::SmallMMmq,
            _ => MatmulPlan::IntegerMmq,
        };
        assert_eq!(
            MatmulPlan::resolve(m, WeightScheme::Affine4 { group: 64 }, &caps_int_dot),
            expected
        );
    }

    // 3. Metal `simdgroup_matrix` (`supports_metal_objects = true`)
    let caps_metal = make_caps(false, true, false);
    for &m in &m_values {
        let expected = match m {
            1 => MatmulPlan::Mmv,
            4 | 8 => MatmulPlan::SmallMMmq,
            _ => MatmulPlan::SimdgroupMatrix8,
        };
        assert_eq!(
            MatmulPlan::resolve(m, WeightScheme::Affine4 { group: 64 }, &caps_metal),
            expected
        );
    }

    // 4. Vulkan cooperative matrix (`supports_cooperative_matrix = true`)
    for int_dot in [false, true] {
        let caps_coop = make_caps(true, false, int_dot);
        for &m in &m_values {
            let expected = match m {
                1 => MatmulPlan::Mmv,
                4 | 8 => MatmulPlan::SmallMMmq,
                _ => MatmulPlan::CoopMat16,
            };
            assert_eq!(
                MatmulPlan::resolve(m, WeightScheme::Affine4 { group: 64 }, &caps_coop),
                expected
            );
        }
    }

    // 5. Verify KernelRegistry::new_for_device auto-registers both hardware providers
    let cpu_dev = Arc::new(flm_ops::CpuDevice::new());
    let mut reg = KernelRegistry::new_for_device(cpu_dev).expect("compile CpuDevice registry");
    assert_eq!(reg.providers().len(), 2);
    for &m in &m_values {
        let expected = match m {
            1 => MatmulPlan::Mmv,
            4 | 8 => MatmulPlan::SmallMMmq,
            _ => MatmulPlan::HandTiledWgsl,
        };
        assert_eq!(
            reg.matmul_plan(m, WeightScheme::Affine4 { group: 64 }),
            expected
        );
    }
    reg.disable_kernel("qmm_small_m");
    assert_eq!(
        reg.matmul_plan(4, WeightScheme::Affine4 { group: 64 }),
        MatmulPlan::HandTiledWgsl
    );
}

#[test]
fn test_mmq_vs_gemm_f32() {
    const M: usize = 32;
    const N: usize = 128;
    const K: usize = 256;
    const GROUP_SIZE: usize = 64;
    const IQ4_NL_LUT: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
        69.0, 89.0, 113.0,
    ];

    let mut rng = RomuDuoJrRand::with_seed(RNG_SEED ^ 0x4444_8888);
    let mut a = Vec::with_capacity(M * K);
    for _ in 0..(M * K) {
        let u = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
        a.push(-0.25 + 0.50 * u);
    }

    let words_per_row = K.div_euclid(NIBBLES_PER_U32);
    let groups_per_row = K.div_euclid(GROUP_SIZE);
    let mut w_q = Vec::with_capacity(N * words_per_row);
    for _ in 0..(N * words_per_row) {
        w_q.push(u32::try_from(rng.next() & 0xFFFF_FFFF).unwrap_or(1));
    }

    let gpu_ctx = match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::warn!(error = %err, "no Vulkan GPU available for mmq_gpu test");
            None
        }
    };
    let gpu_reg = gpu_ctx
        .as_ref()
        .map(|ctx| KernelRegistry::new_for_device(ctx.clone()).expect("compile GPU registry"));

    for format in [
        MmqBlockFormat::Affine4,
        MmqBlockFormat::Q4K,
        MmqBlockFormat::Iq4Nl,
    ] {
        let mut scales = Vec::with_capacity(N * groups_per_row);
        let mut biases = Vec::with_capacity(N * groups_per_row);
        for _ in 0..(N * groups_per_row) {
            let us = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            let ub = f32::from(u16::try_from(rng.next() % 65535).unwrap_or(1)) / 65535.0;
            if format == MmqBlockFormat::Iq4Nl {
                scales.push(0.0002 + 0.0006 * us);
                biases.push(0.0);
            } else {
                scales.push(0.002 + 0.006 * us);
                biases.push(-0.02 + 0.04 * ub);
            }
        }

        let mut w_deq = vec![0.0_f32; N * K];
        for row in 0..N {
            for col in 0..K {
                let g = col.div_euclid(GROUP_SIZE);
                let s = scales[row * groups_per_row + g];
                let b = biases[row * groups_per_row + g];
                let word = w_q[row * words_per_row + col.div_euclid(NIBBLES_PER_U32)];
                let nib = ((word >> ((col % NIBBLES_PER_U32) * 4)) & 0xF) as usize;
                let nib_f = u16::try_from(nib).map_or(0.0, f32::from);
                w_deq[row * K + col] = if format == MmqBlockFormat::Iq4Nl {
                    IQ4_NL_LUT[nib] * s
                } else {
                    nib_f * s + b
                };
            }
        }

        let spec = GemmF32Spec::new(M, N, K, GemmLayout::NT);
        let mut ref_out = vec![0.0_f32; M * N];
        gemm_f32_cpu(&a, &w_deq, &mut ref_out, spec).expect("gemm_f32_cpu");

        let mut cpu_mmq_out = vec![0.0_f32; M * N];
        let mut cpu_in = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: None,
            m: M,
            n: N,
            k: K,
            out_c: &mut cpu_mmq_out,
        };
        mmq_cpu(&mut cpu_in, format).expect("mmq_cpu");

        let assert_metrics = |cand: &[f32], label: &str| {
            let mut max_err = 0.0_f32;
            let mut dot = 0.0_f64;
            let mut norm_a = 0.0_f64;
            let mut norm_b = 0.0_f64;
            for (&x, &y) in cand.iter().zip(ref_out.iter()) {
                max_err = max_err.max((x - y).abs());
                let xf = f64::from(x);
                let yf = f64::from(y);
                dot += xf * yf;
                norm_a += xf * xf;
                norm_b += yf * yf;
            }
            let cosine = dot / (norm_a.sqrt() * norm_b.sqrt());
            assert!(
                max_err < MAX_ABS_TOL,
                "{label} ({format:?}) max_abs_err {max_err} >= {MAX_ABS_TOL}"
            );
            assert!(
                cosine > MIN_COSINE,
                "{label} ({format:?}) cosine {cosine} <= {MIN_COSINE}"
            );
        };

        assert_metrics(&cpu_mmq_out, "mmq_cpu");

        // Gate R mutation sensitivity check: corrupting scales must break parity
        let mut bad_scales = scales.clone();
        for s in &mut bad_scales {
            *s *= -5.0;
        }
        let mut bad_out = vec![0.0_f32; M * N];
        let mut bad_in = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &bad_scales,
            biases: &biases,
            proj_bias: None,
            m: M,
            n: N,
            k: K,
            out_c: &mut bad_out,
        };
        mmq_cpu(&mut bad_in, format).expect("mmq_cpu mutated");
        let mutated_err = bad_out
            .iter()
            .zip(ref_out.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            mutated_err > MAX_ABS_TOL,
            "mutating scales must break parity ({mutated_err})"
        );

        if let (Some(ctx), Some(reg)) = (&gpu_ctx, &gpu_reg) {
            let a_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([M, K]), &a).expect("a_gpu");
            let w_gpu =
                GpuTensor::from_u32(ctx.clone(), Shape::from([N, words_per_row]), &w_q).expect("w");
            let s_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([N, groups_per_row]), &scales)
                .expect("s");
            let b_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([N, groups_per_row]), &biases)
                .expect("b");
            let out_mmq_gpu =
                GpuTensor::alloc_f32(ctx.clone(), Shape::from([M, N])).expect("out_mmq");
            let w_deq_gpu =
                GpuTensor::from_f32(ctx.clone(), Shape::from([N, K]), &w_deq).expect("w_deq");
            let out_f32_gpu =
                GpuTensor::alloc_f32(ctx.clone(), Shape::from([M, N])).expect("out_f32");

            gemm_f32_gpu(
                reg.gemm_f32.as_ref(),
                &a_gpu,
                &w_deq_gpu,
                &out_f32_gpu,
                spec,
            )
            .expect("gemm_f32_gpu");
            let tensors = GemmTensors {
                a: &a_gpu,
                w_q: &w_gpu,
                scales: &s_gpu,
                biases: &b_gpu,
                out_c: &out_mmq_gpu,
                proj_bias: None,
            };
            mmq_gpu(
                reg.mmq_4bit.as_ref(),
                reg.quantize_q8_1.as_ref(),
                &tensors,
                M,
                N,
                K,
                format,
            )
            .expect("mmq_gpu");

            let mmq_vals = out_mmq_gpu.read_f32().expect("read mmq_gpu");
            let f32_vals = out_f32_gpu.read_f32().expect("read gemm_f32_gpu");
            assert_metrics(&mmq_vals, "mmq_gpu vs gemm_f32_cpu");
            let gpu_diff = mmq_vals
                .iter()
                .zip(f32_vals.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                gpu_diff < MAX_ABS_TOL,
                "mmq_gpu vs gemm_f32_gpu ({format:?}) max_abs_err {gpu_diff} >= {MAX_ABS_TOL}"
            );
        }
    }
}

#[test]
fn test_coopmat_prefill_parity() -> flm_common::Result<()> {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let cpu_model = build_seeded_model_on_device(Arc::clone(&cpu_dev))?;
    let vocab_size = cpu_model.config.vocab_size;

    let gpu_device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "no Vulkan GPU available; testing CPU fallback path");
            Arc::clone(&cpu_dev)
        }
    };
    let is_real_gpu = gpu_device
        .as_any()
        .downcast_ref::<flm_ops::CpuDevice>()
        .is_none();
    let gpu_model = build_seeded_model_on_device(Arc::clone(&gpu_device))?;

    for &m_tokens in &[32usize, 128usize] {
        let prompt: Vec<u32> = (0..m_tokens)
            .map(|i| u32::try_from((i * 7 + 3) % vocab_size).unwrap_or(1))
            .collect();
        let driver = ChunkedPrefill::new(PrefillChunkSize::new(m_tokens)?);

        let mut cpu_state = SessionState::for_model(&cpu_model);
        let mut cpu_logits = vec![0.0_f32; vocab_size];
        driver.run(&cpu_model, &prompt, &mut cpu_state, &mut cpu_logits)?;

        let mut gpu_state = SessionState::for_model(&gpu_model);
        let mut gpu_logits = vec![0.0_f32; vocab_size];
        driver.run_gpu_batched(&gpu_model, &prompt, &mut gpu_state, &mut gpu_logits)?;

        let cpu_top1 = argmax_token(&cpu_logits);
        let gpu_top1 = argmax_token(&gpu_logits);
        let max_diff = cpu_logits
            .iter()
            .zip(gpu_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        assert_eq!(
            cpu_top1, gpu_top1,
            "top-1 token mismatch at M={m_tokens}: cpu={cpu_top1} gpu={gpu_top1} (max_diff={max_diff})"
        );
        assert!(
            max_diff < MAX_ABS_TOL,
            "logit diff at M={m_tokens} exceeded {MAX_ABS_TOL}: max_diff={max_diff}"
        );

        if is_real_gpu {
            let trace = last_gpu_prefill_trace();
            // `L148.E.1`: `KernelRegistry::matmul_plan` serves the KHR tier until a provider
            // registers `KERNEL_ID_QMM_COOPMAT2_DIRECT`, even when the ICD advertises
            // `VK_NV_cooperative_matrix2` (Mesa 26 llvmpipe does); mirror that gate here.
            let expected_plan = match MatmulPlan::resolve(
                m_tokens,
                WeightScheme::Affine4 { group: 64 },
                gpu_device.caps(),
            ) {
                MatmulPlan::CoopMat2Direct => MatmulPlan::CoopMat16,
                plan @ (MatmulPlan::Mmv
                | MatmulPlan::SmallMMmq
                | MatmulPlan::IntegerMmq
                | MatmulPlan::CoopMat16
                | MatmulPlan::SimdgroupMatrix8
                | MatmulPlan::HandTiledWgsl) => plan,
            };
            assert!(
                trace.iter().any(|ev| matches!(
                    ev,
                    GpuPrefillTraceEvent::MatmulPlanSelected { chunk_len, plan }
                        if *chunk_len == m_tokens && *plan == expected_plan
                )),
                "expected MatmulPlanSelected({m_tokens}, {expected_plan:?}) in GPU prefill trace: {trace:?}"
            );
        }
    }

    // Also verify QuantLinear::forward_gpu parity at M = 16
    let reg = KernelRegistry::new_for_device(Arc::clone(&gpu_device))?;
    let in_dim = gpu_model.lm_head.in_features;
    let out_dim = gpu_model.lm_head.out_features;
    let x_batch: Vec<f32> = (0..(16 * in_dim))
        .map(|i| {
            let i_f = u16::try_from(i % 31).map_or(0.0, f32::from);
            (i_f - 15.0) * 0.02
        })
        .collect();
    let mut ref_batch = vec![0.0_f32; 16 * out_dim];
    let mut gpu_batch = vec![0.0_f32; 16 * out_dim];
    gpu_model
        .lm_head
        .forward_batch(&x_batch, 16, &mut ref_batch);
    let plan = gpu_model
        .lm_head
        .forward_gpu(&reg, &x_batch, 16, &mut gpu_batch)?;
    assert_eq!(
        plan,
        reg.matmul_plan(16, WeightScheme::Affine4 { group: 64 })
    );
    let batch_diff = ref_batch
        .iter()
        .zip(gpu_batch.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        batch_diff < MAX_ABS_TOL,
        "QuantLinear::forward_gpu M=16 diff {batch_diff} >= {MAX_ABS_TOL}"
    );

    Ok(())
}
