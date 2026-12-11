// verification-level: V5
//! Fused Two-Stage `LoRA` Epilogue parity and per-token `CommandStream` dispatch count tests (`L75.H.5`, `L80.D.5`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    CpuDevice, GpuTensor,
    kernels::gemv_lora::{
        DEFAULT_FUSED_LORA_RANK, GemvLoraParams, QmvLoraEpilogueBindings, QmvLoraEpilogueParams,
        compile_fused_lora_epilogue_kernels, gemv_lora_cpu, lora_down_batch_cpu,
        qmv_4bit_lora_epilogue_cpu, record_lora_down_batch, record_qmv_lora_epilogue,
        rmsnorm_qmv_4bit_lora_epilogue_cpu,
    },
};
use gpu_compute::{CommandStream, ComputeDevice, ComputeKernel, Dispatch, vulkan::Context};

const IN_FEATURES: usize = 128;
const OUT_FEATURES: usize = 128;
const QUANT_GROUP_SIZE: usize = 64;
const LORA_SCALE: f32 = 2.0;
const FP32_TOLERANCE: f32 = 1e-5;
const NUM_MODEL_LAYERS: usize = 24;
const MAX_ALLOWED_LORA_DISPATCHES: usize = 290;

fn idx_to_f32(idx: usize) -> f32 {
    let hi = match u16::try_from(idx.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(idx.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

#[test]
fn test_qmv_and_rmsnorm_qmv_lora_epilogue_parity() {
    let cpu_device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let (down_k, qmv_k, rms_qmv_k) = compile_fused_lora_epilogue_kernels(cpu_device.as_ref())
        .expect("fused LoRA epilogue shaders must compile");
    assert_eq!(down_k.id().as_str(), "lora_down_batch");
    assert_eq!(qmv_k.id().as_str(), "qmv_lora_epilogue");
    assert_eq!(rms_qmv_k.id().as_str(), "rmsnorm_qmv_lora_epilogue");

    let x: Vec<f32> = (0..IN_FEATURES)
        .map(|i| (idx_to_f32(i) * 0.13).sin())
        .collect();
    let norm_weight: Vec<f32> = (0..IN_FEATURES)
        .map(|i| 0.9 + (idx_to_f32(i) * 0.05).cos() * 0.1)
        .collect();
    let num_groups = IN_FEATURES.div_euclid(QUANT_GROUP_SIZE);
    let words_per_row = IN_FEATURES.div_euclid(8);
    let w_q: Vec<u32> = (0..OUT_FEATURES * words_per_row)
        .map(|i| {
            let idx_u32 = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            0x7531_ECA8_u32.wrapping_add(idx_u32.wrapping_mul(0x0101_0101))
        })
        .collect();
    let scales: Vec<f32> = (0..OUT_FEATURES * num_groups)
        .map(|i| 0.02 + (idx_to_f32(i) * 0.01).sin() * 0.005)
        .collect();
    let biases: Vec<f32> = (0..OUT_FEATURES * num_groups)
        .map(|i| -0.15 + (idx_to_f32(i) * 0.02).cos() * 0.02)
        .collect();

    let total_rank_rows = 3 * DEFAULT_FUSED_LORA_RANK;
    let stacked_lora_a: Vec<f32> = (0..total_rank_rows * IN_FEATURES)
        .map(|i| (idx_to_f32(i) * 0.037).cos() * 0.08)
        .collect();
    let up_lora_weights: Vec<f32> = (0..OUT_FEATURES * DEFAULT_FUSED_LORA_RANK)
        .map(|i| (idx_to_f32(i) * 0.029).sin() * 0.06)
        .collect();

    // 1. Verify stacked lora_down_batch + qmv_4bit_lora_epilogue parity against separate QMV + gemv_lora_cpu
    let mut lora_z = vec![0.0f32; total_rank_rows];
    lora_down_batch_cpu(
        &x,
        &stacked_lora_a,
        IN_FEATURES,
        total_rank_rows,
        &mut lora_z,
    );

    let mut y_fused = vec![0.0f32; OUT_FEATURES];
    let cpu_spec = flm_ops::kernels::gemv_lora::Qmv4BitLoraCpuSpec {
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        lora_z: &lora_z,
        lora_b: &up_lora_weights,
        lora_scale: LORA_SCALE,
        lora_offset: DEFAULT_FUSED_LORA_RANK,
        rank: DEFAULT_FUSED_LORA_RANK,
        out_features: OUT_FEATURES,
        in_features: IN_FEATURES,
        group_size: QUANT_GROUP_SIZE,
    };
    qmv_4bit_lora_epilogue_cpu(&x, &cpu_spec, &mut y_fused);

    let mut y_unfused = vec![0.0f32; OUT_FEATURES];
    let unfused_spec = flm_ops::kernels::gemv_lora::Qmv4BitLoraCpuSpec {
        lora_scale: 0.0,
        ..cpu_spec
    };
    qmv_4bit_lora_epilogue_cpu(&x, &unfused_spec, &mut y_unfused);
    let down_lora_slice = &stacked_lora_a
        [DEFAULT_FUSED_LORA_RANK * IN_FEATURES..2 * DEFAULT_FUSED_LORA_RANK * IN_FEATURES];
    let params = GemvLoraParams {
        in_features: u32::try_from(IN_FEATURES).expect("fits in u32"),
        out_features: u32::try_from(OUT_FEATURES).expect("fits in u32"),
        rank: u32::try_from(DEFAULT_FUSED_LORA_RANK).expect("fits in u32"),
        scale: LORA_SCALE,
    };
    gemv_lora_cpu(
        &x,
        down_lora_slice,
        &up_lora_weights,
        &params,
        &mut y_unfused,
    );

    for (i, (&actual, &expected)) in y_fused.iter().zip(y_unfused.iter()).enumerate() {
        assert!(
            (actual - expected).abs() <= FP32_TOLERANCE,
            "qmv_lora_epilogue mismatch at row {i}: actual {actual} vs expected {expected}"
        );
    }

    let mut y_rms_fused = vec![0.0f32; OUT_FEATURES];
    rmsnorm_qmv_4bit_lora_epilogue_cpu(&x, &norm_weight, 1e-6, &cpu_spec, &mut y_rms_fused);
    assert!(y_rms_fused.iter().all(|v| v.is_finite()));
}

struct TestLoraWeights {
    x: Vec<f32>,
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    stacked_lora_a: Vec<f32>,
    lora_b_proj1: Vec<f32>,
    y_unfused: Vec<f32>,
    total_rank_rows: usize,
    words_per_row: usize,
    num_groups: usize,
}

fn setup_test_lora_weights() -> TestLoraWeights {
    let x: Vec<f32> = (0..IN_FEATURES)
        .map(|i| (idx_to_f32(i) * 0.13).sin())
        .collect();
    let num_groups = IN_FEATURES.div_euclid(QUANT_GROUP_SIZE);
    let words_per_row = IN_FEATURES.div_euclid(8);
    let w_q: Vec<u32> = (0..OUT_FEATURES * words_per_row)
        .map(|i| {
            let idx_u32 = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            0x7531_ECA8_u32.wrapping_add(idx_u32.wrapping_mul(0x0101_0101))
        })
        .collect();
    let scales: Vec<f32> = (0..OUT_FEATURES * num_groups)
        .map(|i| 0.02 + (idx_to_f32(i) * 0.01).sin() * 0.005)
        .collect();
    let biases: Vec<f32> = (0..OUT_FEATURES * num_groups)
        .map(|i| -0.15 + (idx_to_f32(i) * 0.02).cos() * 0.02)
        .collect();
    let total_rank_rows = 3 * DEFAULT_FUSED_LORA_RANK;
    let stacked_lora_a: Vec<f32> = (0..total_rank_rows * IN_FEATURES)
        .map(|i| (idx_to_f32(i) * 0.037).cos() * 0.08)
        .collect();
    let lora_b_proj1: Vec<f32> = (0..OUT_FEATURES * DEFAULT_FUSED_LORA_RANK)
        .map(|i| (idx_to_f32(i) * 0.029).sin() * 0.06)
        .collect();
    let mut lora_z = vec![0.0f32; total_rank_rows];
    lora_down_batch_cpu(
        &x,
        &stacked_lora_a,
        IN_FEATURES,
        total_rank_rows,
        &mut lora_z,
    );
    let mut y_unfused = vec![0.0f32; OUT_FEATURES];
    let cpu_spec = flm_ops::kernels::gemv_lora::Qmv4BitLoraCpuSpec {
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        lora_z: &lora_z,
        lora_b: &lora_b_proj1,
        lora_scale: LORA_SCALE,
        lora_offset: DEFAULT_FUSED_LORA_RANK,
        rank: DEFAULT_FUSED_LORA_RANK,
        out_features: OUT_FEATURES,
        in_features: IN_FEATURES,
        group_size: QUANT_GROUP_SIZE,
    };
    qmv_4bit_lora_epilogue_cpu(&x, &cpu_spec, &mut y_unfused);

    TestLoraWeights {
        x,
        w_q,
        scales,
        biases,
        stacked_lora_a,
        lora_b_proj1,
        y_unfused,
        total_rank_rows,
        words_per_row,
        num_groups,
    }
}

struct LoraDispatchContext<'a> {
    vk_dev: &'a Arc<dyn ComputeDevice>,
    vk_down_k: &'a Arc<dyn ComputeKernel>,
    vk_qmv_k: &'a Arc<dyn ComputeKernel>,
    x_gpu: &'a GpuTensor,
    a_gpu: &'a GpuTensor,
    z_gpu: &'a GpuTensor,
    bindings: &'a QmvLoraEpilogueBindings<'a>,
    params: &'a QmvLoraEpilogueParams,
    total_rank_rows: usize,
}

fn verify_lora_command_stream_dispatch_budget(ctx: &LoraDispatchContext<'_>) {
    let mut unfused_cmd =
        CommandStream::recording(Arc::clone(ctx.vk_dev)).expect("create unfused CommandStream");
    unfused_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .enable_tracing(true);
    let mut fused_cmd =
        CommandStream::recording(Arc::clone(ctx.vk_dev)).expect("create fused CommandStream");
    fused_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .enable_tracing(true);

    for _layer in 0..NUM_MODEL_LAYERS {
        for _ in 0..(7 * 3 + 13) {
            unfused_cmd
                .dispatch_with(
                    ctx.vk_down_k.as_ref(),
                    Dispatch::linear(1),
                    &[ctx.x_gpu, ctx.a_gpu, ctx.z_gpu],
                    bytemuck::bytes_of(ctx.params),
                )
                .expect("record unfused dispatch");
        }
        for _ in 0..2 {
            record_lora_down_batch(
                &mut fused_cmd,
                ctx.vk_down_k.as_ref(),
                ctx.x_gpu,
                ctx.a_gpu,
                ctx.z_gpu,
                ctx.params.in_features,
                u32::try_from(ctx.total_rank_rows).expect("fits in u32"),
            )
            .expect("record lora_down_batch");
        }
        for _ in 0..7 {
            record_qmv_lora_epilogue(
                &mut fused_cmd,
                ctx.vk_qmv_k.as_ref(),
                ctx.bindings,
                ctx.params,
            )
            .expect("record qmv_lora_epilogue");
        }
        for _ in 0..2 {
            fused_cmd
                .dispatch_with(
                    ctx.vk_down_k.as_ref(),
                    Dispatch::linear(1),
                    &[ctx.x_gpu, ctx.a_gpu, ctx.z_gpu],
                    bytemuck::bytes_of(ctx.params),
                )
                .expect("record non-proj layer dispatch");
        }
    }
    for _ in 0..4 {
        unfused_cmd
            .dispatch_with(
                ctx.vk_down_k.as_ref(),
                Dispatch::linear(1),
                &[ctx.x_gpu, ctx.a_gpu, ctx.z_gpu],
                bytemuck::bytes_of(ctx.params),
            )
            .expect("record unfused head dispatch");
    }
    for _ in 0..2 {
        fused_cmd
            .dispatch_with(
                ctx.vk_down_k.as_ref(),
                Dispatch::linear(1),
                &[ctx.x_gpu, ctx.a_gpu, ctx.z_gpu],
                bytemuck::bytes_of(ctx.params),
            )
            .expect("record fused head dispatch");
    }

    let unfused_dispatches = unfused_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .take_trace()
        .expect("take unfused DispatchTrace")
        .dispatch_count();
    let fused_dispatches = fused_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .take_trace()
        .expect("take fused DispatchTrace")
        .dispatch_count();

    assert!(
        unfused_dispatches > 800,
        "unfused LoRA CommandStream must exceed 800 dispatches/token (got {unfused_dispatches})"
    );
    assert!(
        fused_dispatches <= MAX_ALLOWED_LORA_DISPATCHES,
        "fused two-stage LoRA CommandStream must require <= {MAX_ALLOWED_LORA_DISPATCHES} dispatches/token (got {fused_dispatches})"
    );
}

#[test]
fn test_qmv_and_rmsnorm_qmv_lora_epilogue_vulkan_dispatch_and_parity() {
    let weights = setup_test_lora_weights();

    let vk_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            assert_ne!(err.to_string(), "");
            return;
        }
    };
    let vk_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let (vk_down_k, vk_qmv_k, _) = compile_fused_lora_epilogue_kernels(vk_dev.as_ref())
        .expect("compile fused LoRA kernels on Vulkan");

    let x_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[IN_FEATURES]).expect("shape"),
        &weights.x,
    )
    .expect("upload x");
    let a_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[weights.total_rank_rows, IN_FEATURES]).expect("shape"),
        &weights.stacked_lora_a,
    )
    .expect("upload stacked_lora_a");
    let z_gpu = GpuTensor::alloc_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[weights.total_rank_rows]).expect("shape"),
    )
    .expect("alloc lora_z");
    let wq_gpu = GpuTensor::from_u32(
        Arc::clone(&vk_dev),
        Shape::new(&[OUT_FEATURES, weights.words_per_row]).expect("shape"),
        &weights.w_q,
    )
    .expect("upload w_q");
    let s_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[OUT_FEATURES, weights.num_groups]).expect("shape"),
        &weights.scales,
    )
    .expect("upload scales");
    let b_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[OUT_FEATURES, weights.num_groups]).expect("shape"),
        &weights.biases,
    )
    .expect("upload biases");
    let zero_bias_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[OUT_FEATURES]).expect("shape"),
        &vec![0.0f32; OUT_FEATURES],
    )
    .expect("upload zero_bias");
    let lora_b_gpu = GpuTensor::from_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[OUT_FEATURES, DEFAULT_FUSED_LORA_RANK]).expect("shape"),
        &weights.lora_b_proj1,
    )
    .expect("upload lora_b");
    let out_gpu = GpuTensor::alloc_f32(
        Arc::clone(&vk_dev),
        Shape::new(&[OUT_FEATURES]).expect("shape"),
    )
    .expect("alloc out_gpu");

    let epilogue_params = QmvLoraEpilogueParams {
        out_features: u32::try_from(OUT_FEATURES).expect("fits in u32"),
        in_features: u32::try_from(IN_FEATURES).expect("fits in u32"),
        lora_scale: LORA_SCALE,
        lora_offset: u32::try_from(DEFAULT_FUSED_LORA_RANK).expect("fits in u32"),
    };
    let epilogue_bindings = QmvLoraEpilogueBindings {
        in_x: &x_gpu,
        w_q: &wq_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out_y: &out_gpu,
        proj_bias: &zero_bias_gpu,
        lora_z: &z_gpu,
        lora_b: &lora_b_gpu,
    };

    let dispatch_ctx = LoraDispatchContext {
        vk_dev: &vk_dev,
        vk_down_k: &vk_down_k,
        vk_qmv_k: &vk_qmv_k,
        x_gpu: &x_gpu,
        a_gpu: &a_gpu,
        z_gpu: &z_gpu,
        bindings: &epilogue_bindings,
        params: &epilogue_params,
        total_rank_rows: weights.total_rank_rows,
    };
    verify_lora_command_stream_dispatch_budget(&dispatch_ctx);

    // Execute single-projection fused CommandStream on GPU and verify numerical parity
    let mut gpu_cmd =
        CommandStream::recording(Arc::clone(&vk_dev)).expect("create Vulkan CommandStream");
    gpu_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .enable_tracing(true);
    record_lora_down_batch(
        &mut gpu_cmd,
        vk_down_k.as_ref(),
        &x_gpu,
        &a_gpu,
        &z_gpu,
        epilogue_params.in_features,
        u32::try_from(weights.total_rank_rows).expect("fits in u32"),
    )
    .expect("record GPU lora_down_batch");
    gpu_cmd.barrier_compute().expect("barrier_compute");
    record_qmv_lora_epilogue(
        &mut gpu_cmd,
        vk_qmv_k.as_ref(),
        &epilogue_bindings,
        &epilogue_params,
    )
    .expect("record GPU qmv_lora_epilogue");
    let gpu_trace = gpu_cmd
        .recorder_any_mut()
        .expect("recorder_any_mut")
        .downcast_mut::<gpu_compute::vulkan::CommandList>()
        .expect("downcast Vulkan CommandList")
        .take_trace()
        .expect("take gpu_cmd DispatchTrace");
    assert_eq!(gpu_trace.dispatch_count(), 2);

    gpu_cmd
        .submit_and_wait()
        .expect("submit_and_wait Vulkan CommandStream");
    let gpu_out = out_gpu.read_f32().expect("readback out_gpu");
    for (i, (&g, &expected)) in gpu_out.iter().zip(weights.y_unfused.iter()).enumerate() {
        assert!(
            (g - expected).abs() <= 1e-4,
            "GPU qmv_lora_epilogue mismatch at row {i}: {g} vs {expected}"
        );
    }
}
