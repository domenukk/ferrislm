//! 4-bit quantized GEMM, dequantization, and embedding lookup parity tests.

#[cfg(feature = "f16")]
use std::sync::Arc;

use flm_common::Shape;
#[cfg(feature = "f16")]
use flm_ops::{
    kernels::{elementwise::silu_gpu, moe::moe_combine_gpu},
    registry::KernelRegistry,
};
use flm_ops::{
    kernels::{
        embed_gather::{EmbedGatherCpuInputs, embed_gather_4bit_cpu, embed_gather_4bit_gpu},
        gemm::{GemmCpuInputs, GemmTensors, gemm_cpu, gemm_gpu},
        qgemm::{
            GatherQmvCpuInputs, GatherQmvTensors, QUANT_GROUP_SIZE, QmvBiasCpuInputs, QmvTensors,
            dequant_4bit_cpu, dequant_4bit_gpu, embed_lookup_4bit_cpu, embed_lookup_4bit_gpu,
            gather_qmv_cpu, gather_qmv_gpu, qmv_bias_cpu, qmv_bias_gpu, qmv_cpu, qmv_gpu,
        },
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, TOL_QMV_CPU_GPU_F32, rel_l2};
#[cfg(feature = "f16")]
use gpu_compute::vulkan::Context;

use super::{FastRng, setup_env, shape1};

#[test]
fn test_qmv_4bit_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let out_features: usize = 256;
    let in_features: usize = 512;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);

    let mut rng = FastRng::new(54321);
    let mut x = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        x.push(rng.next_f32_range(-1.0, 1.0));
    }

    let total_words = out_features * words_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }

    let total_groups = out_features * num_groups;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.05));
        biases.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_out = vec![0.0f32; out_features];
    qmv_cpu(
        &x,
        &w_q,
        &scales,
        &biases,
        out_features,
        in_features,
        &mut cpu_out,
    )
    .unwrap();

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &x).unwrap();
    let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(out_features)).unwrap();

    let qmv_tensors = QmvTensors {
        x: &x_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    qmv_gpu(&reg.qmv_4bit, &qmv_tensors, out_features, in_features).unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_QMV_CPU_GPU_F32,
        "qmv_4bit rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
    );
}

#[test]
fn test_qmv_4bit_bias_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let out_features: usize = 256;
    let in_features: usize = 512;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);

    let mut rng = FastRng::new(54322);
    let mut x = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        x.push(rng.next_f32_range(-1.0, 1.0));
    }

    let total_words = out_features * words_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }

    let total_groups = out_features * num_groups;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.05));
        biases.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut proj_bias = Vec::with_capacity(out_features);
    for _ in 0..out_features {
        proj_bias.push(rng.next_f32_range(-0.25, 0.25));
    }

    let mut cpu_out = vec![0.0f32; out_features];
    let mut inputs = QmvBiasCpuInputs {
        x: &x,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: &proj_bias,
        out_features,
        in_features,
        out: &mut cpu_out,
    };
    qmv_bias_cpu(&mut inputs).unwrap();

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &x).unwrap();
    let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let bias_gpu = GpuTensor::from_f32(ctx.clone(), shape1(out_features), &proj_bias).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(out_features)).unwrap();

    let qmv_tensors = QmvTensors {
        x: &x_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    qmv_bias_gpu(
        &reg.qmv_4bit_bias,
        &qmv_tensors,
        &bias_gpu,
        out_features,
        in_features,
    )
    .unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_QMV_CPU_GPU_F32,
        "qmv_4bit_bias rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
    );
}

#[test]
fn test_gather_qmv_4bit_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let num_experts: usize = 16;
    let out_features: usize = 128;
    let in_features: usize = 256;
    let top_k: usize = 4;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);

    let expert_indices = vec![3u32, 7, 1, 14];

    let mut rng = FastRng::new(98765);
    let mut x = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        x.push(rng.next_f32_range(-1.0, 1.0));
    }

    let total_words = num_experts * out_features * words_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }

    let total_groups = num_experts * out_features * num_groups;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.05));
        biases.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_out = vec![0.0f32; top_k * out_features];
    let mut gather_inputs = GatherQmvCpuInputs {
        x: &x,
        expert_indices: &expert_indices,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features,
        in_features,
        out: &mut cpu_out,
    };
    gather_qmv_cpu(&mut gather_inputs).unwrap();

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &x).unwrap();
    let idx_gpu = GpuTensor::from_u32(ctx.clone(), shape1(top_k), &expert_indices).unwrap();
    let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(top_k * out_features)).unwrap();

    let gather_tensors = GatherQmvTensors {
        x: &x_gpu,
        expert_indices: &idx_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    gather_qmv_gpu(
        &reg.gather_qmv_4bit,
        &gather_tensors,
        out_features,
        in_features,
        top_k,
        num_experts,
    )
    .unwrap();
    let gpu_res = out_gpu.read_f32().unwrap();

    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_QMV_CPU_GPU_F32,
        "gather_qmv_4bit rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
    );
}

#[test]
fn test_dequant_4bit_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let rows: usize = 4;
    let in_features: usize = 128; // 2 groups of 64
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let u32_per_row = in_features.div_ceil(8);

    let mut rng = FastRng::new(10101);
    let mut w_q = Vec::with_capacity(rows * u32_per_row);
    for _ in 0..(rows * u32_per_row) {
        w_q.push(rng.next_u32());
    }

    let mut scales = Vec::with_capacity(rows * num_groups);
    let mut biases = Vec::with_capacity(rows * num_groups);
    for _ in 0..(rows * num_groups) {
        scales.push(rng.next_f32_range(0.01, 0.5));
        biases.push(rng.next_f32_range(-1.0, 1.0));
    }

    // CPU dequant
    let mut cpu_out = vec![0.0f32; rows * in_features];
    dequant_4bit_cpu(&w_q, &scales, &biases, rows, in_features, &mut cpu_out).unwrap();

    // GPU dequant
    let w_q_gpu = GpuTensor::from_u32(ctx.clone(), shape1(w_q.len()), &w_q).unwrap();
    let scales_gpu = GpuTensor::from_f32(ctx.clone(), shape1(scales.len()), &scales).unwrap();
    let biases_gpu = GpuTensor::from_f32(ctx.clone(), shape1(biases.len()), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, Shape::new(&[rows, in_features]).unwrap()).unwrap();

    dequant_4bit_gpu(
        &reg.dequant_4bit,
        &w_q_gpu,
        &scales_gpu,
        &biases_gpu,
        &out_gpu,
        rows,
        in_features,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "dequant_4bit rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_embed_lookup_4bit_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let vocab_size: usize = 16;
    let hidden_dim: usize = 1536; // Model embedding dimension
    let num_groups = hidden_dim.div_ceil(QUANT_GROUP_SIZE);
    let u32_per_row = hidden_dim.div_ceil(8);

    let mut rng = FastRng::new(20202);
    let mut w_q = Vec::with_capacity(vocab_size * u32_per_row);
    for _ in 0..(vocab_size * u32_per_row) {
        w_q.push(rng.next_u32());
    }

    let mut scales = Vec::with_capacity(vocab_size * num_groups);
    let mut biases = Vec::with_capacity(vocab_size * num_groups);
    for _ in 0..(vocab_size * num_groups) {
        scales.push(rng.next_f32_range(0.01, 0.5));
        biases.push(rng.next_f32_range(-1.0, 1.0));
    }

    let token_id = 7;

    // CPU embed lookup
    let mut cpu_out = vec![0.0f32; hidden_dim];
    embed_lookup_4bit_cpu(&w_q, &scales, &biases, token_id, hidden_dim, &mut cpu_out).unwrap();

    // GPU embed lookup
    let w_q_gpu = GpuTensor::from_u32(ctx.clone(), shape1(w_q.len()), &w_q).unwrap();
    let scales_gpu = GpuTensor::from_f32(ctx.clone(), shape1(scales.len()), &scales).unwrap();
    let biases_gpu = GpuTensor::from_f32(ctx.clone(), shape1(biases.len()), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(hidden_dim)).unwrap();

    embed_lookup_4bit_gpu(
        &reg.embed_lookup_4bit,
        &w_q_gpu,
        &scales_gpu,
        &biases_gpu,
        &out_gpu,
        token_id,
        hidden_dim,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "embed_lookup_4bit rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_embed_gather_4bit_bit_identical_to_per_row_gpu() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let vocab_size: usize = 32;
    let hidden_dim: usize = 1536;
    let num_groups = hidden_dim.div_ceil(QUANT_GROUP_SIZE);
    let u32_per_row = hidden_dim.div_ceil(8);

    let mut rng = FastRng::new(42424);
    let mut w_q = Vec::with_capacity(vocab_size * u32_per_row);
    for _ in 0..(vocab_size * u32_per_row) {
        w_q.push(rng.next_u32());
    }

    let mut scales = Vec::with_capacity(vocab_size * num_groups);
    let mut biases = Vec::with_capacity(vocab_size * num_groups);
    for _ in 0..(vocab_size * num_groups) {
        scales.push(rng.next_f32_range(0.01, 0.5));
        biases.push(rng.next_f32_range(-1.0, 1.0));
    }

    let tokens: Vec<u32> = vec![3, 15, 0, 7, 28, 12, 1, 9, 31, 14, 5, 22];
    let num_tokens = tokens.len();

    // 1. Path A: Per-row GPU lookup path
    let w_q_gpu = GpuTensor::from_u32(ctx.clone(), shape1(w_q.len()), &w_q).unwrap();
    let scales_gpu = GpuTensor::from_f32(ctx.clone(), shape1(scales.len()), &scales).unwrap();
    let biases_gpu = GpuTensor::from_f32(ctx.clone(), shape1(biases.len()), &biases).unwrap();

    let mut per_row_residual = Vec::with_capacity(num_tokens * hidden_dim);
    let single_row_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(hidden_dim)).unwrap();

    for &tok in &tokens {
        embed_lookup_4bit_gpu(
            &reg.embed_lookup_4bit,
            &w_q_gpu,
            &scales_gpu,
            &biases_gpu,
            &single_row_gpu,
            tok as usize,
            hidden_dim,
        )
        .unwrap();
        let row = single_row_gpu.read_f32().unwrap();
        per_row_residual.extend_from_slice(&row);
    }

    // 2. Path B: Batched embed_gather GPU path
    let tokens_gpu = GpuTensor::from_u32(ctx.clone(), shape1(num_tokens), &tokens).unwrap();
    let out_gather_gpu = GpuTensor::alloc_f32(ctx, shape1(num_tokens * hidden_dim)).unwrap();

    embed_gather_4bit_gpu(
        &reg.embed_gather_4bit,
        &tokens_gpu,
        None,
        (&w_q_gpu, &scales_gpu, &biases_gpu),
        &out_gather_gpu,
        (num_tokens, hidden_dim, vocab_size),
    )
    .unwrap();

    let gather_residual = out_gather_gpu.read_f32().unwrap();

    // 3. Acceptance criterion: BIT-IDENTICAL residual buffer vs per-row path on Lavapipe
    assert_eq!(
        gather_residual.len(),
        per_row_residual.len(),
        "residual buffer length mismatch"
    );
    for k in 0..gather_residual.len() {
        assert_eq!(
            gather_residual[k].to_bits(),
            per_row_residual[k].to_bits(),
            "bit mismatch at index {k}: gather={:?} ({:#x}) vs per_row={:?} ({:#x})",
            gather_residual[k],
            gather_residual[k].to_bits(),
            per_row_residual[k],
            per_row_residual[k].to_bits(),
        );
    }

    // Also verify bit-identity against CPU embed_gather reference
    let mut cpu_residual = vec![0.0f32; num_tokens * hidden_dim];
    let mut cpu_inputs = EmbedGatherCpuInputs {
        tokens: &tokens,
        positions: None,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        hidden_dim,
        vocab_size,
        out: &mut cpu_residual,
    };
    embed_gather_4bit_cpu(&mut cpu_inputs).unwrap();

    let cpu_diff = rel_l2(&gather_residual, &cpu_residual);
    assert!(
        cpu_diff < TOL_CPU_GPU_F32,
        "embed_gather_4bit rel_l2 {cpu_diff} >= {TOL_CPU_GPU_F32}"
    );
    for k in 0..gather_residual.len() {
        let abs_diff = (gather_residual[k] - cpu_residual[k]).abs();
        assert!(
            abs_diff <= 8.0 * f32::EPSILON,
            "CPU vs GPU gather diff at {k}: {abs_diff} > 8*f32::EPSILON (gpu={} vs cpu={})",
            gather_residual[k],
            cpu_residual[k]
        );
    }
}

#[test]
fn test_embed_gather_4bit_with_positions() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let vocab_size: usize = 16;
    let hidden_dim: usize = 512;
    let num_groups = hidden_dim.div_ceil(QUANT_GROUP_SIZE);
    let u32_per_row = hidden_dim.div_ceil(8);

    let mut rng = FastRng::new(55555);
    let mut w_q = Vec::with_capacity(vocab_size * u32_per_row);
    for _ in 0..(vocab_size * u32_per_row) {
        w_q.push(rng.next_u32());
    }

    let mut scales = Vec::with_capacity(vocab_size * num_groups);
    let mut biases = Vec::with_capacity(vocab_size * num_groups);
    for _ in 0..(vocab_size * num_groups) {
        scales.push(rng.next_f32_range(0.01, 0.5));
        biases.push(rng.next_f32_range(-1.0, 1.0));
    }

    let tokens: Vec<u32> = vec![2, 5, 8];
    let positions: Vec<u32> = vec![0, 3, 7]; // Scattered target positions in a 10-row buffer
    let total_rows = 10usize;

    let w_q_gpu = GpuTensor::from_u32(ctx.clone(), shape1(w_q.len()), &w_q).unwrap();
    let scales_gpu = GpuTensor::from_f32(ctx.clone(), shape1(scales.len()), &scales).unwrap();
    let biases_gpu = GpuTensor::from_f32(ctx.clone(), shape1(biases.len()), &biases).unwrap();

    let tokens_gpu = GpuTensor::from_u32(ctx.clone(), shape1(tokens.len()), &tokens).unwrap();
    let positions_gpu =
        GpuTensor::from_u32(ctx.clone(), shape1(positions.len()), &positions).unwrap();
    let out_gather_gpu = GpuTensor::alloc_f32(ctx, shape1(total_rows * hidden_dim)).unwrap();

    embed_gather_4bit_gpu(
        &reg.embed_gather_4bit,
        &tokens_gpu,
        Some(&positions_gpu),
        (&w_q_gpu, &scales_gpu, &biases_gpu),
        &out_gather_gpu,
        (tokens.len(), hidden_dim, vocab_size),
    )
    .unwrap();

    let gather_res = out_gather_gpu.read_f32().unwrap();

    // Verify rows 0, 3, 7 match the respective token dequantizations within 1 ULP (8 * f32::EPSILON for values up to 8.5)
    for (tok, &pos) in tokens.iter().zip(positions.iter()) {
        let mut expected = vec![0.0f32; hidden_dim];
        embed_lookup_4bit_cpu(
            &w_q,
            &scales,
            &biases,
            *tok as usize,
            hidden_dim,
            &mut expected,
        )
        .unwrap();

        let row_start = (pos as usize) * hidden_dim;
        let row_slice = &gather_res[row_start..row_start + hidden_dim];
        let diff = rel_l2(row_slice, &expected);
        assert!(
            diff < TOL_CPU_GPU_F32,
            "position {pos} rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
        );
        for k in 0..hidden_dim {
            let abs_diff = (row_slice[k] - expected[k]).abs();
            assert!(
                abs_diff <= 8.0 * f32::EPSILON,
                "position {pos} col {k} abs diff {abs_diff} > 8*f32::EPSILON: gpu={} vs cpu={}",
                row_slice[k],
                expected[k],
            );
        }
    }
}

#[test]
fn test_fuzz_qmv_dimensions() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let mut rng = FastRng::new(998_877);

    // QMV 4-bit GEMM dimension fuzzing: test varied (out_features, in_features)
    // where in_features is a multiple of QUANT_GROUP_SIZE (64)
    let qmv_shapes: [(usize, usize); 7] = [
        (16, 64),
        (32, 128),
        (64, 192),
        (128, 256),
        (256, 320),
        (384, 512),
        (512, 1536),
    ];

    for &(out_features, in_features) in &qmv_shapes {
        let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
        let words_per_row = in_features.div_ceil(8);

        let mut x = Vec::with_capacity(in_features);
        for _ in 0..in_features {
            x.push(rng.next_f32_range(-1.5, 1.5));
        }

        let total_words = out_features * words_per_row;
        let mut w_q = Vec::with_capacity(total_words);
        for _ in 0..total_words {
            w_q.push(rng.next_u32());
        }

        let total_groups = out_features * num_groups;
        let mut scales = Vec::with_capacity(total_groups);
        let mut biases = Vec::with_capacity(total_groups);
        for _ in 0..total_groups {
            scales.push(rng.next_f32_range(0.01, 0.1));
            biases.push(rng.next_f32_range(-0.5, 0.5));
        }

        let mut cpu_out = vec![0.0f32; out_features];
        qmv_cpu(
            &x,
            &w_q,
            &scales,
            &biases,
            out_features,
            in_features,
            &mut cpu_out,
        )
        .unwrap();

        let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &x).unwrap();
        let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
        let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
        let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(out_features)).unwrap();

        let qmv_tensors = QmvTensors {
            x: &x_gpu,
            w_q: &w_gpu,
            scales: &s_gpu,
            biases: &b_gpu,
            out: &out_gpu,
        };
        qmv_gpu(&reg.qmv_4bit, &qmv_tensors, out_features, in_features).unwrap();

        let gpu_res = out_gpu.read_f32().unwrap();
        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_QMV_CPU_GPU_F32,
            "qmv_4bit fuzzing failed at shape ({out_features}, {in_features}): rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
        );
    }
}

#[test]
fn test_fuzz_gather_qmv_dimensions() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let mut rng = FastRng::new(998_877);

    // Gather QMV dimension fuzzing: test varying top_k and dimensions
    let gather_configs: [(usize, usize, usize, usize); 3] = [
        (4, 32, 128, 2),   // experts=4, out=32, in=128, top_k=2
        (8, 64, 256, 4),   // experts=8, out=64, in=256, top_k=4
        (16, 128, 512, 8), // experts=16, out=128, in=512, top_k=8
    ];

    for &(num_experts, out_features, in_features, top_k) in &gather_configs {
        let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
        let words_per_row = in_features.div_ceil(8);

        let mut expert_indices = Vec::with_capacity(top_k);
        for _ in 0..top_k {
            expert_indices.push(rng.next_u32() % u32::try_from(num_experts).unwrap());
        }

        let mut x = Vec::with_capacity(in_features);
        for _ in 0..in_features {
            x.push(rng.next_f32_range(-1.0, 1.0));
        }

        let total_words = num_experts * out_features * words_per_row;
        let mut w_q = Vec::with_capacity(total_words);
        for _ in 0..total_words {
            w_q.push(rng.next_u32());
        }

        let total_groups = num_experts * out_features * num_groups;
        let mut scales = Vec::with_capacity(total_groups);
        let mut biases = Vec::with_capacity(total_groups);
        for _ in 0..total_groups {
            scales.push(rng.next_f32_range(0.01, 0.05));
            biases.push(rng.next_f32_range(-0.5, 0.5));
        }

        let mut cpu_out = vec![0.0f32; top_k * out_features];
        let mut gather_inputs = GatherQmvCpuInputs {
            x: &x,
            expert_indices: &expert_indices,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            out_features,
            in_features,
            out: &mut cpu_out,
        };
        gather_qmv_cpu(&mut gather_inputs).unwrap();

        let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &x).unwrap();
        let idx_gpu = GpuTensor::from_u32(ctx.clone(), shape1(top_k), &expert_indices).unwrap();
        let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
        let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
        let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(top_k * out_features)).unwrap();

        let gather_tensors = GatherQmvTensors {
            x: &x_gpu,
            expert_indices: &idx_gpu,
            w_q: &w_gpu,
            scales: &s_gpu,
            biases: &b_gpu,
            out: &out_gpu,
        };
        gather_qmv_gpu(
            &reg.gather_qmv_4bit,
            &gather_tensors,
            out_features,
            in_features,
            top_k,
            num_experts,
        )
        .unwrap();

        let gpu_res = out_gpu.read_f32().unwrap();
        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_QMV_CPU_GPU_F32,
            "gather_qmv fuzzing failed at top_k={top_k}, shape ({out_features}, {in_features}): rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
        );
    }
}

#[cfg(feature = "f16")]
#[test]
fn test_f16_parity() {
    use flm_ops::kernels::moe::moe_combine_cpu_f16;
    use flm_testkit::tolerance::{TOL_CPU_GPU_F16, assert_rel_l2_f16};

    let ctx = match Context::builder()
        .require(gpu_compute::vulkan::Feature::F16)
        .build()
    {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("Skipping f16 GPU test: {e}");
            return;
        }
    };
    let reg = KernelRegistry::new_f16(ctx.clone()).unwrap();

    // 1. MoE combine parity in f16
    {
        let total_tokens = 4;
        let top_k = 8;
        let hidden_dim = 256;

        let mut rng = FastRng::new(0x0F16_C0DE);
        let exp_out_len = total_tokens * top_k * hidden_dim;
        let exp_out: Vec<half::f16> =
            std::iter::repeat_with(|| half::f16::from_f32(rng.next_f32_range(-1.0, 1.0)))
                .take(exp_out_len)
                .collect();
        let weights_len = total_tokens * top_k;
        let weights: Vec<half::f16> =
            std::iter::repeat_with(|| half::f16::from_f32(rng.next_f32_range(0.0, 1.0)))
                .take(weights_len)
                .collect();

        let mut cpu_out = vec![half::f16::ZERO; total_tokens * hidden_dim];
        moe_combine_cpu_f16(
            &exp_out,
            &weights,
            total_tokens,
            top_k,
            hidden_dim,
            &mut cpu_out,
        );

        let gpu_exp = GpuTensor::from_f16(
            ctx.clone(),
            Shape::from([total_tokens, top_k, hidden_dim]),
            &exp_out,
        )
        .unwrap();
        let gpu_weights =
            GpuTensor::from_f16(ctx.clone(), Shape::from([total_tokens, top_k]), &weights).unwrap();
        let gpu_out =
            GpuTensor::alloc_f16(ctx.clone(), Shape::from([total_tokens, hidden_dim])).unwrap();

        moe_combine_gpu(
            &reg.moe_combine,
            &gpu_exp,
            &gpu_weights,
            &gpu_out,
            total_tokens,
            top_k,
            hidden_dim,
        )
        .unwrap();

        let gpu_res = gpu_out.read_f16().unwrap();
        assert_rel_l2_f16(&gpu_res, &cpu_out, TOL_CPU_GPU_F16);
    }

    // 2. Elementwise SiLU parity in f16
    {
        let n = 256;
        let mut rng = FastRng::new(0xF16_5110);
        let host_in: Vec<half::f16> =
            std::iter::repeat_with(|| half::f16::from_f32(rng.next_f32_range(-4.0, 4.0)))
                .take(n)
                .collect();

        let mut cpu_out = vec![half::f16::ZERO; n];
        for (dst, &src) in cpu_out.iter_mut().zip(host_in.iter()) {
            let x = src.to_f32();
            *dst = half::f16::from_f32(x / (1.0 + (-x).exp()));
        }

        let in_tensor = GpuTensor::from_f16(ctx.clone(), shape1(n), &host_in).unwrap();
        let out_tensor = GpuTensor::alloc_f16(ctx, shape1(n)).unwrap();

        silu_gpu(&reg.silu, &in_tensor, &out_tensor).unwrap();

        let gpu_res = out_tensor.read_f16().unwrap();
        assert_rel_l2_f16(&gpu_res, &cpu_out, TOL_CPU_GPU_F16);
    }
}

#[test]
fn test_gemm_4bit_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let test_cases = [
        (16, 64, 128, 42001),
        (32, 128, 256, 42002),
        (32, 256, 512, 42003),
        (17, 65, 128, 42004),
    ];

    for (m, n, k, seed) in test_cases {
        let mut rng = FastRng::new(seed);
        let a_len = m * k;
        let mut a = Vec::with_capacity(a_len);
        for _ in 0..a_len {
            a.push(rng.next_f32_range(-1.0, 1.0));
        }

        let words_per_row = k.div_euclid(8);
        let total_words = n * words_per_row;
        let mut w_q = Vec::with_capacity(total_words);
        for _ in 0..total_words {
            w_q.push(rng.next_u32());
        }

        let groups_per_row = k.div_euclid(QUANT_GROUP_SIZE);
        let total_groups = n * groups_per_row;
        let mut scales = Vec::with_capacity(total_groups);
        let mut biases = Vec::with_capacity(total_groups);
        for _ in 0..total_groups {
            scales.push(rng.next_f32_range(0.01, 0.05));
            biases.push(rng.next_f32_range(-0.5, 0.5));
        }

        let out_len = m * n;
        let mut cpu_out = vec![0.0f32; out_len];
        let mut cpu_inputs = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: None,
            m,
            n,
            k,
            out_c: &mut cpu_out,
        };
        gemm_cpu(&mut cpu_inputs).unwrap();

        let a_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([m, k]), &a).unwrap();
        let w_gpu =
            GpuTensor::from_u32(ctx.clone(), Shape::from([n, words_per_row]), &w_q).unwrap();
        let s_gpu =
            GpuTensor::from_f32(ctx.clone(), Shape::from([n, groups_per_row]), &scales).unwrap();
        let b_gpu =
            GpuTensor::from_f32(ctx.clone(), Shape::from([n, groups_per_row]), &biases).unwrap();
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), Shape::from([m, n])).unwrap();

        let gemm_tensors = GemmTensors {
            a: &a_gpu,
            w_q: &w_gpu,
            scales: &s_gpu,
            biases: &b_gpu,
            out_c: &out_gpu,
            proj_bias: None,
        };

        gemm_gpu(&reg.gemm_4bit, &gemm_tensors, m, n, k).unwrap();
        let gpu_res = out_gpu.read_f32().unwrap();

        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_QMV_CPU_GPU_F32,
            "gemm_4bit m={m} n={n} k={k} rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
        );
    }
}

#[test]
fn test_gemm_4bit_bias_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let test_cases = [
        (16, 64, 128, 43001),
        (32, 128, 256, 43002),
        (17, 65, 128, 43003),
    ];

    for (m, n, k, seed) in test_cases {
        let mut rng = FastRng::new(seed);
        let a_len = m * k;
        let mut a = Vec::with_capacity(a_len);
        for _ in 0..a_len {
            a.push(rng.next_f32_range(-1.0, 1.0));
        }

        let words_per_row = k.div_euclid(8);
        let total_words = n * words_per_row;
        let mut w_q = Vec::with_capacity(total_words);
        for _ in 0..total_words {
            w_q.push(rng.next_u32());
        }

        let groups_per_row = k.div_euclid(QUANT_GROUP_SIZE);
        let total_groups = n * groups_per_row;
        let mut scales = Vec::with_capacity(total_groups);
        let mut biases = Vec::with_capacity(total_groups);
        for _ in 0..total_groups {
            scales.push(rng.next_f32_range(0.01, 0.05));
            biases.push(rng.next_f32_range(-0.5, 0.5));
        }

        let mut proj_bias = Vec::with_capacity(n);
        for _ in 0..n {
            proj_bias.push(rng.next_f32_range(-2.0, 2.0));
        }

        let out_len = m * n;
        let mut cpu_out = vec![0.0f32; out_len];
        let mut cpu_inputs = GemmCpuInputs {
            a: &a,
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            proj_bias: Some(&proj_bias),
            m,
            n,
            k,
            out_c: &mut cpu_out,
        };
        gemm_cpu(&mut cpu_inputs).unwrap();

        let a_gpu = GpuTensor::from_f32(ctx.clone(), Shape::from([m, k]), &a).unwrap();
        let w_gpu =
            GpuTensor::from_u32(ctx.clone(), Shape::from([n, words_per_row]), &w_q).unwrap();
        let s_gpu =
            GpuTensor::from_f32(ctx.clone(), Shape::from([n, groups_per_row]), &scales).unwrap();
        let b_gpu =
            GpuTensor::from_f32(ctx.clone(), Shape::from([n, groups_per_row]), &biases).unwrap();
        let pbias_gpu = GpuTensor::from_f32(ctx.clone(), shape1(n), &proj_bias).unwrap();
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), Shape::from([m, n])).unwrap();

        let gemm_tensors = GemmTensors {
            a: &a_gpu,
            w_q: &w_gpu,
            scales: &s_gpu,
            biases: &b_gpu,
            out_c: &out_gpu,
            proj_bias: Some(&pbias_gpu),
        };

        gemm_gpu(&reg.gemm_4bit_bias, &gemm_tensors, m, n, k).unwrap();
        let gpu_res = out_gpu.read_f32().unwrap();

        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_QMV_CPU_GPU_F32,
            "gemm_4bit_bias m={m} n={n} k={k} rel_l2 {diff} >= {TOL_QMV_CPU_GPU_F32}"
        );
    }
}
