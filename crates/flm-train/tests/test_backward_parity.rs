// verification-level: V5
//! Vulkan GPU vs CPU reference parity tests for all Wave 1 (`L74.C.3`) and Wave 2 (`L74.C.4`)
//! backward kernels (`docs/design/training_and_quant.md` §4.3).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Result;
use flm_ops::kernels::{
    FusedKdaGateBackwardInputs, GqaBackwardSpec, GqaQGateBackwardInputs, KdaChunkBackwardSpec,
    LoraBackwardSpec, MlaBackwardSpec, RouterTopkBackwardSpec, RouterTopkMode,
    ShortConv1dBackwardSpec, TransposedQmm4BitSpec, adamw_step_cpu, adamw_step_gpu,
    attention_gqa_backward_cpu, attention_gqa_backward_gpu, attention_mla_backward_cpu,
    attention_mla_backward_gpu, chunked_cross_entropy_backward_cpu,
    chunked_cross_entropy_backward_gpu, fused_kda_gate_backward_cpu, fused_kda_gate_backward_gpu,
    gelu_backward_cpu, gelu_backward_gpu, global_norm_cpu, global_norm_gpu,
    gqa_q_gate_backward_cpu, gqa_q_gate_backward_gpu, kda_chunk_backward_cpu,
    kda_chunk_backward_gpu, l2norm_backward_cpu, l2norm_backward_gpu, lora_backward_cpu,
    lora_backward_gpu, mrope_backward_cpu, mrope_backward_gpu, qmm_transposed_4bit_cpu,
    qmm_transposed_4bit_gpu, qmv_transposed_4bit_cpu, qmv_transposed_4bit_gpu,
    rmsnorm_backward_cpu, rmsnorm_backward_gpu, rmsnorm_gated_backward_cpu,
    rmsnorm_gated_backward_gpu, rope::RopeLayout, rope_backward_cpu, rope_backward_gpu,
    router_topk_backward_cpu, router_topk_backward_gpu, short_conv1d_backward_cpu,
    short_conv1d_backward_gpu, silu_backward_cpu, silu_backward_gpu, swiglu_backward_cpu,
    swiglu_backward_gpu,
};
use flm_quant::{Estimator, GROUP_SIZE, quantize_affine4_default};
use gpu_compute::ComputeDevice;

fn try_open_vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    {
        match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => Some(Arc::new(ctx)),
            Err(err) => {
                assert_ne!(err.to_string(), "");
                None
            }
        }
    }
    #[cfg(not(all(feature = "vulkan", not(target_arch = "wasm32"))))]
    {
        None
    }
}

/// Named maximum absolute parity tolerance between WGSL GPU backward kernels and CPU reference (`5.0e-4`).
const GPU_CPU_BACKWARD_PARITY_TOLERANCE: f32 = 5.0e-4;
const TEST_RMS_EPS: f32 = 1.0e-5;
const TEST_ROPE_THETA_F32: f32 = 10_000.0;

/// Deterministic xorshift fixture values in `[-scale, scale)`; the low 16 state bits are mapped
/// losslessly through `u16 -> f32` (exact for every integer) so no narrowing cast is needed.
fn make_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9);
    (0_u32..)
        .take(len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state = state.wrapping_add(i);
            let [lo, hi, _, _] = state.to_le_bytes();
            let bucket = f32::from(u16::from_le_bytes([lo, hi]));
            (bucket / 32_768.0_f32 - 1.0_f32) * scale
        })
        .collect()
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter()
        .zip(rhs.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn check_wave1_lora(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
    // 1. LoRA backward (`dx`, `dA`, `dB`) at ragged shape (batch=5, in=19, out=23, rank=4)
    let lora_spec = LoraBackwardSpec {
        batch: 5,
        in_features: 19,
        out_features: 23,
        rank: 4,
        scale: 0.75,
    };
    let x = make_vec(lora_spec.batch * lora_spec.in_features, 1, 0.5);
    let lora_a = make_vec(lora_spec.rank * lora_spec.in_features, 2, 0.5);
    let lora_b = make_vec(lora_spec.out_features * lora_spec.rank, 3, 0.5);
    let dy = make_vec(lora_spec.batch * lora_spec.out_features, 4, 0.5);

    let reference_lora = lora_backward_cpu(&x, &lora_a, &lora_b, &dy, lora_spec)?;
    let device_lora = lora_backward_gpu(ctx, &x, &lora_a, &lora_b, &dy, lora_spec)?;
    assert!(max_abs_diff(&reference_lora.dx, &device_lora.dx) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&reference_lora.d_lora_a, &device_lora.d_lora_a)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&reference_lora.d_lora_b, &device_lora.d_lora_b)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    Ok(())
}

fn check_wave1_transposed_qmv_qmm(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
    // 2. Transposed 4-bit QMV & QMM with ragged out_features=19 (non-multiple of TRANSPOSED_QMV_TILE_SIZE=16)
    let out_features = 19;
    let in_features = 2 * GROUP_SIZE;
    let batch = 5;
    let w_dense = make_vec(out_features * in_features, 5, 0.6);
    let q_mat = quantize_affine4_default(
        &w_dense,
        out_features,
        in_features,
        Estimator::RoundToNearest,
    )
    .expect("quantize_affine4_default");

    let vector_upstream = make_vec(out_features, 6, 0.5);
    let qmv_single_vector_reference = qmv_transposed_4bit_cpu(
        &vector_upstream,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        out_features,
        in_features,
    )?;
    let qmv_single_vector_device = qmv_transposed_4bit_gpu(
        ctx,
        &vector_upstream,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        out_features,
        in_features,
    )?;
    assert!(
        max_abs_diff(&qmv_single_vector_reference, &qmv_single_vector_device)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    let matrix_upstream = make_vec(batch * out_features, 7, 0.5);
    let qmm_spec = TransposedQmm4BitSpec::new(batch, out_features, in_features);
    let qmm_batched_matrix_reference = qmm_transposed_4bit_cpu(
        &matrix_upstream,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        qmm_spec,
    )?;
    let qmm_batched_matrix_device = qmm_transposed_4bit_gpu(
        ctx,
        &matrix_upstream,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        qmm_spec,
    )?;
    assert!(
        max_abs_diff(&qmm_batched_matrix_reference, &qmm_batched_matrix_device)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    Ok(())
}

fn check_wave1_norms_and_activations(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
    // 3. RMSNorm, Gated RMSNorm (sigmoid & SiLU), and L2Norm backward
    let num_tokens = 4;
    let hidden_dim = 32;
    let norm_x = make_vec(num_tokens * hidden_dim, 8, 0.8);
    let norm_w = make_vec(hidden_dim, 9, 0.9);
    let norm_dy = make_vec(num_tokens * hidden_dim, 10, 0.7);
    let norm_gate = make_vec(num_tokens * hidden_dim, 11, 0.6);

    let (host_grad_act, host_grad_weight) = rmsnorm_backward_cpu(
        &norm_x,
        &norm_w,
        &norm_dy,
        num_tokens,
        hidden_dim,
        TEST_RMS_EPS,
    )?;
    let (device_grad_act, device_grad_weight) = rmsnorm_backward_gpu(
        ctx,
        &norm_x,
        &norm_w,
        &norm_dy,
        num_tokens,
        hidden_dim,
        TEST_RMS_EPS,
    )?;
    assert!(max_abs_diff(&host_grad_act, &device_grad_act) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&host_grad_weight, &device_grad_weight) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    for use_silu in [false, true] {
        let rms_inputs = flm_train::RmsNormGatedBackwardInputs {
            x: &norm_x,
            gate_raw: &norm_gate,
            weight: &norm_w,
            dy: &norm_dy,
            num_tokens,
            hidden_dim,
            eps: TEST_RMS_EPS,
            use_silu,
        };
        let host_gated_norm = rmsnorm_gated_backward_cpu(rms_inputs)?;
        let device_gated_norm = rmsnorm_gated_backward_gpu(ctx, rms_inputs)?;
        assert!(
            max_abs_diff(&host_gated_norm.dx, &device_gated_norm.dx)
                < GPU_CPU_BACKWARD_PARITY_TOLERANCE
        );
        assert!(
            max_abs_diff(&host_gated_norm.dw, &device_gated_norm.dw)
                < GPU_CPU_BACKWARD_PARITY_TOLERANCE
        );
        assert!(
            max_abs_diff(&host_gated_norm.dgate, &device_gated_norm.dgate)
                < GPU_CPU_BACKWARD_PARITY_TOLERANCE
        );
    }

    let host_l2_norm_grad =
        l2norm_backward_cpu(&norm_x, &norm_dy, num_tokens, hidden_dim, TEST_RMS_EPS)?;
    let device_l2_norm_grad =
        l2norm_backward_gpu(ctx, &norm_x, &norm_dy, num_tokens, hidden_dim, TEST_RMS_EPS)?;
    assert!(
        max_abs_diff(&host_l2_norm_grad, &device_l2_norm_grad) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    // 4. RoPE & M-RoPE backward (including partial rotary_dim=32 inside head_dim=48 and NeoX M-RoPE)
    let rope_tokens = 3;
    let rope_heads = 4;
    let rope_dim = 48;
    let rope_dy = make_vec(rope_tokens * rope_heads * rope_dim, 12, 0.5);
    let pos_3d = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
    let section = [4u32, 6, 6];

    for layout in [RopeLayout::Interleaved, RopeLayout::NeoX] {
        let rope_spec = flm_train::RopeBackwardSpec {
            total_tokens: rope_tokens,
            num_heads: rope_heads,
            head_dim: rope_dim,
            rotary_dim: 32,
            theta: TEST_ROPE_THETA_F32,
            layout,
        };
        let standard_rotary_host = rope_backward_cpu(&rope_dy, 5, rope_spec)?;
        let standard_rotary_device = rope_backward_gpu(ctx, &rope_dy, 5, rope_spec)?;
        assert!(
            max_abs_diff(&standard_rotary_host, &standard_rotary_device)
                < GPU_CPU_BACKWARD_PARITY_TOLERANCE
        );

        let multimodal_rope_host = mrope_backward_cpu(&rope_dy, &pos_3d, section, rope_spec)?;
        let multimodal_rope_device =
            mrope_backward_gpu(ctx, &rope_dy, &pos_3d, section, rope_spec)?;
        assert!(
            max_abs_diff(&multimodal_rope_host, &multimodal_rope_device)
                < GPU_CPU_BACKWARD_PARITY_TOLERANCE
        );
    }

    // 5. SwiGLU, SiLU, GELU, and GqaQGate backwards
    let act_x = make_vec(73, 13, 0.8);
    let act_up = make_vec(73, 14, 0.8);
    let act_dy = make_vec(73, 15, 0.7);

    let (host_swiglu_gate_grad, host_swiglu_up_derivative) =
        swiglu_backward_cpu(&act_x, &act_up, &act_dy)?;
    let (device_swiglu_gate_grad, device_swiglu_up_derivative) =
        swiglu_backward_gpu(ctx, &act_x, &act_up, &act_dy)?;
    assert!(
        max_abs_diff(&host_swiglu_gate_grad, &device_swiglu_gate_grad)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&host_swiglu_up_derivative, &device_swiglu_up_derivative)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    let host_silu_out = silu_backward_cpu(&act_x, &act_dy)?;
    let device_silu_out = silu_backward_gpu(ctx, &act_x, &act_dy)?;
    assert!(max_abs_diff(&host_silu_out, &device_silu_out) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let host_gelu_out = gelu_backward_cpu(&act_x, &act_dy)?;
    let device_gelu_out = gelu_backward_gpu(ctx, &act_x, &act_dy)?;
    assert!(max_abs_diff(&host_gelu_out, &device_gelu_out) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let q_dim = 16;
    let qg_in = GqaQGateBackwardInputs {
        qg: &make_vec(3 * 2 * q_dim, 16, 0.6),
        attn_out: &make_vec(3 * q_dim, 17, 0.7),
        dy: &make_vec(3 * q_dim, 18, 0.6),
        dq_post: &make_vec(3 * q_dim, 19, 0.5),
        num_tokens: 3,
        q_dim,
    };
    let host_qgate_out = gqa_q_gate_backward_cpu(qg_in)?;
    let device_qgate_out = gqa_q_gate_backward_gpu(ctx, qg_in)?;
    assert!(
        max_abs_diff(&host_qgate_out.d_attn_out, &device_qgate_out.d_attn_out)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&host_qgate_out.d_qg, &device_qgate_out.d_qg)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    Ok(())
}

fn check_wave1_fused_and_optim(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
    // 6. Fused KDA Gate backward, Chunked Cross-Entropy backward, AdamW step, Global Norm
    let kda_gate_in = FusedKdaGateBackwardInputs {
        f_a: &make_vec(3 * 4, 20, 0.5),
        f_b: &make_vec(16 * 4, 21, 0.5),
        a_log: &make_vec(4, 22, 0.3),
        dt_bias: &make_vec(16, 23, 0.4),
        b_proj: &make_vec(3 * 4, 24, 0.6),
        d_alpha: &make_vec(3 * 16, 25, 0.5),
        d_beta: &make_vec(3 * 4, 26, 0.5),
        seq_len: 3,
        num_heads: 4,
        head_dim: 4,
        rank: 4,
        lower_bound: -16.0,
        use_softplus: true,
    };
    let host_fused_gate = fused_kda_gate_backward_cpu(&kda_gate_in)?;
    let device_fused_gate = fused_kda_gate_backward_gpu(ctx, &kda_gate_in)?;
    assert!(
        max_abs_diff(&host_fused_gate.d_a_log, &device_fused_gate.d_a_log)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&host_fused_gate.d_dt_bias, &device_fused_gate.d_dt_bias)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&host_fused_gate.d_f_a, &device_fused_gate.d_f_a)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&host_fused_gate.d_f_b, &device_fused_gate.d_f_b)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&host_fused_gate.d_b_proj, &device_fused_gate.d_b_proj)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    let ce_h = make_vec(5 * 12, 27, 0.5);
    let ce_w = make_vec(17 * 12, 28, 0.5);
    let ce_t = [2u32, 8, 14, 1, 9];
    let ce_spec = flm_train::ChunkedCrossEntropySpec {
        seq_len: 5,
        hidden_dim: 12,
        vocab_size: 17,
        chunk_tokens: 2,
    };
    let (loss_reference, hidden_grad_reference, weight_grad_reference) =
        chunked_cross_entropy_backward_cpu(&ce_h, &ce_w, &ce_t, ce_spec)?;
    let (loss_device, hidden_grad_device, weight_grad_device) =
        chunked_cross_entropy_backward_gpu(ctx, &ce_h, &ce_w, &ce_t, ce_spec)?;
    assert!((loss_reference - loss_device).abs() < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&hidden_grad_reference, &hidden_grad_device)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&weight_grad_reference, &weight_grad_device)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    let mut param_reference = make_vec(64, 29, 0.5);
    let mut first_moment_reference = make_vec(64, 30, 0.1);
    let mut second_variance_reference: Vec<f32> =
        make_vec(64, 31, 0.1).into_iter().map(f32::abs).collect();
    let mut param_device = param_reference.clone();
    let mut first_moment_device = first_moment_reference.clone();
    let mut second_variance_device = second_variance_reference.clone();
    let grads = make_vec(64, 32, 0.3);
    let adamw_hyper = flm_train::AdamWStepHyperParams {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        step: 3,
        grad_scale: 1.0,
    };
    adamw_step_cpu(
        &mut param_reference,
        &mut first_moment_reference,
        &mut second_variance_reference,
        &grads,
        adamw_hyper,
    )?;
    adamw_step_gpu(
        ctx,
        &mut param_device,
        &mut first_moment_device,
        &mut second_variance_device,
        &grads,
        adamw_hyper,
    )?;
    assert!(max_abs_diff(&param_reference, &param_device) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&first_moment_reference, &first_moment_device)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&second_variance_reference, &second_variance_device)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    let norm_reference = global_norm_cpu(&grads);
    let norm_device = global_norm_gpu(ctx, &grads)?;
    assert!((norm_reference - norm_device).abs() < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    Ok(())
}

#[test]
fn test_wave1_backward_kernels_gpu_cpu_parity() -> Result<()> {
    let Some(ctx) = try_open_vulkan_device() else {
        return Ok(());
    };
    check_wave1_lora(&ctx)?;
    check_wave1_transposed_qmv_qmm(&ctx)?;
    check_wave1_norms_and_activations(&ctx)?;
    check_wave1_fused_and_optim(&ctx)?;
    Ok(())
}

#[test]
fn test_wave2_backward_kernels_gpu_cpu_parity_and_mla_latent_budget() -> Result<()> {
    let Some(ctx) = try_open_vulkan_device() else {
        return Ok(());
    };

    // 1. Hybrid KDA+GQA (`9B`/`35B`) GQA Backward Parity
    let gqa_spec = GqaBackwardSpec {
        seq_len: 5,
        num_q_heads: 8,
        num_kv_heads: 2,
        head_dim: 16,
        scale: 0.25,
        softcap: 30.0,
        sliding_window: 0,
    };
    let q = make_vec(
        gqa_spec.seq_len * gqa_spec.num_q_heads * gqa_spec.head_dim,
        40,
        0.5,
    );
    let k = make_vec(
        gqa_spec.seq_len * gqa_spec.num_kv_heads * gqa_spec.head_dim,
        41,
        0.5,
    );
    let v = make_vec(
        gqa_spec.seq_len * gqa_spec.num_kv_heads * gqa_spec.head_dim,
        42,
        0.5,
    );
    let d_out = make_vec(
        gqa_spec.seq_len * gqa_spec.num_q_heads * gqa_spec.head_dim,
        43,
        0.5,
    );

    let gqa_reference = attention_gqa_backward_cpu(&q, &k, &v, &d_out, gqa_spec)?;
    let gqa_device = attention_gqa_backward_gpu(&ctx, &q, &k, &v, &d_out, gqa_spec)?;
    assert!(max_abs_diff(&gqa_reference.dq, &gqa_device.dq) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&gqa_reference.dk, &gqa_device.dk) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&gqa_reference.dv, &gqa_device.dv) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    // 2. MLA (`8B`) Latent-Space Backward Parity + Zero Expanded Key Buffer Assertion
    let mla_spec = MlaBackwardSpec {
        seq_len: 6,
        num_heads: 16,
        kv_lora_rank: 32,
        rope_dim: 16,
        uncompressed_head_dim: 192,
        scale: (192.0_f32).powf(-0.5),
    };
    let q_latent = make_vec(
        mla_spec.seq_len * mla_spec.num_heads * mla_spec.kv_lora_rank,
        50,
        0.5,
    );
    let q_pe = make_vec(
        mla_spec.seq_len * mla_spec.num_heads * mla_spec.rope_dim,
        51,
        0.5,
    );
    let c_kv = make_vec(mla_spec.seq_len * mla_spec.kv_lora_rank, 52, 0.5);
    let k_pe = make_vec(mla_spec.seq_len * mla_spec.rope_dim, 53, 0.5);
    let do_latent = make_vec(
        mla_spec.seq_len * mla_spec.num_heads * mla_spec.kv_lora_rank,
        54,
        0.5,
    );

    let mla_reference =
        attention_mla_backward_cpu(&q_latent, &q_pe, &c_kv, &k_pe, &do_latent, mla_spec)?;
    let mla_device =
        attention_mla_backward_gpu(&ctx, &q_latent, &q_pe, &c_kv, &k_pe, &do_latent, mla_spec)?;
    assert_eq!(
        mla_device.memory_report.expanded_key_buffer_bytes, 0,
        "MLA GPU backward must never allocate [num_heads, seq_len, head_dim] expanded key buffer"
    );
    assert!(
        mla_device.memory_report.score_workspace_bytes
            < mla_device.memory_report.forbidden_expanded_key_bytes
    );
    assert!(
        max_abs_diff(&mla_reference.dq_latent, &mla_device.dq_latent)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&mla_reference.dq_pe, &mla_device.dq_pe) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&mla_reference.dc_kv, &mla_device.dc_kv) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&mla_reference.dk_pe, &mla_device.dk_pe) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    // 3. Hybrid KDA (`9B`/`35B`) Recurrent Chunk Backward Parity
    let kda_spec = KdaChunkBackwardSpec {
        seq_len: 4,
        num_heads: 4,
        head_dim: 8,
    };
    let lhd = kda_spec.seq_len * kda_spec.num_heads * kda_spec.head_dim;
    let hdd = kda_spec.num_heads * kda_spec.head_dim * kda_spec.head_dim;
    let kda_q = make_vec(lhd, 60, 0.5);
    let kda_k = make_vec(lhd, 61, 0.5);
    let kda_v = make_vec(lhd, 62, 0.5);
    let kda_alpha: Vec<f32> = make_vec(lhd, 63, 0.2)
        .into_iter()
        .map(|x| 0.7 + 0.2 * x)
        .collect();
    let kda_beta: Vec<f32> = make_vec(kda_spec.seq_len * kda_spec.num_heads, 64, 0.2)
        .into_iter()
        .map(|x| 0.4 + 0.2 * x)
        .collect();
    let kda_init = make_vec(hdd, 65, 0.3);
    let kda_dout = make_vec(lhd, 66, 0.5);

    let kda_inputs = flm_train::KdaChunkBackwardInputs {
        q: &kda_q,
        k: &kda_k,
        v: &kda_v,
        alpha: &kda_alpha,
        beta: &kda_beta,
        init_state: &kda_init,
        d_out: &kda_dout,
    };
    let kda_reference = kda_chunk_backward_cpu(kda_inputs, kda_spec)?;
    let kda_device = kda_chunk_backward_gpu(&ctx, kda_inputs, kda_spec)?;
    assert!(max_abs_diff(&kda_reference.dq, &kda_device.dq) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&kda_reference.dk, &kda_device.dk) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&kda_reference.dv, &kda_device.dv) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&kda_reference.d_alpha, &kda_device.d_alpha)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&kda_reference.d_beta, &kda_device.d_beta) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&kda_reference.d_init_state, &kda_device.d_init_state)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    // 4. ShortConv1d Backward Parity
    let conv_spec = ShortConv1dBackwardSpec {
        seq_len: 6,
        channels: 12,
    };
    let conv_x = make_vec(conv_spec.seq_len * conv_spec.channels, 70, 0.5);
    let conv_s = make_vec(conv_spec.channels * 3, 71, 0.4);
    let conv_w = make_vec(conv_spec.channels * 4, 72, 0.5);
    let conv_b = make_vec(conv_spec.channels, 73, 0.3);
    let conv_dy = make_vec(conv_spec.seq_len * conv_spec.channels, 74, 0.6);

    let conv_reference =
        short_conv1d_backward_cpu(&conv_x, &conv_s, &conv_w, &conv_b, &conv_dy, conv_spec)?;
    let conv_device = short_conv1d_backward_gpu(
        &ctx, &conv_x, &conv_s, &conv_w, &conv_b, &conv_dy, conv_spec,
    )?;
    assert!(max_abs_diff(&conv_reference.dx, &conv_device.dx) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&conv_reference.dw, &conv_device.dw) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&conv_reference.db, &conv_device.db) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&conv_reference.d_init_state, &conv_device.d_init_state)
            < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

    // 5. Router Top-K Backward Parity (NormalizedSoftmax & ScaledSigmoid)
    for mode in [
        RouterTopkMode::NormalizedSoftmax,
        RouterTopkMode::ScaledSigmoid,
    ] {
        let r_spec = RouterTopkBackwardSpec {
            seq_len: 4,
            num_experts: 8,
            top_k: 2,
            hidden_dim: 10,
            routed_scaling: 2.5,
            mode,
        };
        let r_logits = make_vec(r_spec.seq_len * r_spec.num_experts, 80, 0.6);
        let r_sel = [0u32, 3, 2, 7, 1, 5, 4, 6];
        let r_exp_out = make_vec(r_spec.seq_len * r_spec.top_k * r_spec.hidden_dim, 81, 0.7);
        let r_dy = make_vec(r_spec.seq_len * r_spec.hidden_dim, 82, 0.6);

        let dz_reference = router_topk_backward_cpu(&r_logits, &r_sel, &r_exp_out, &r_dy, r_spec)?;
        let dz_device =
            router_topk_backward_gpu(&ctx, &r_logits, &r_sel, &r_exp_out, &r_dy, r_spec)?;
        assert!(max_abs_diff(&dz_reference, &dz_device) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    }

    Ok(())
}
