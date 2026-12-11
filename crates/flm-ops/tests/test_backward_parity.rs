// verification-level: V5
//! Vulkan GPU vs CPU reference parity tests for all Wave 1 (`L74.C.3`) and Wave 2 (`L74.C.4`)
//! backward kernels (`docs/design/training_and_quant.md` §4.3).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Result;
use flm_ops::kernels::{
    AdamWStepHyperParams, ChunkedCrossEntropySpec, FusedKdaGateBackwardInputs, GqaBackwardSpec,
    GqaQGateBackwardInputs, KdaChunkBackwardInputs, KdaChunkBackwardSpec, LoraBackwardSpec,
    MlaBackwardSpec, RmsNormGatedBackwardInputs, RopeBackwardSpec, RouterTopkBackwardSpec,
    RouterTopkMode, ShortConv1dBackwardSpec, TransposedQmm4BitSpec, adamw_step_cpu, adamw_step_gpu,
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
use gpu_compute::{ComputeDevice, vulkan::Context};

/// Named maximum absolute parity tolerance between WGSL GPU backward kernels and CPU reference (`5.0e-4`).
const GPU_CPU_BACKWARD_PARITY_TOLERANCE: f32 = 5.0e-4;
const TEST_RMS_EPS: f32 = 1.0e-5;
const TEST_ROPE_THETA_F32: f32 = 10_000.0;

fn make_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9);
    (0..len)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state = state.wrapping_add(match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            let rem = match u16::try_from(state % 10_000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let unit = (f32::from(rem) / 5_000.0_f32) - 1.0_f32;
            unit * scale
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

fn exercise_wave1_lora_and_qmv(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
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

    let lora_ref = lora_backward_cpu(&x, &lora_a, &lora_b, &dy, lora_spec)?;
    let lora_dev = lora_backward_gpu(ctx, &x, &lora_a, &lora_b, &dy, lora_spec)?;
    assert!(max_abs_diff(&lora_ref.dx, &lora_dev.dx) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&lora_ref.d_lora_a, &lora_dev.d_lora_a) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(
        max_abs_diff(&lora_ref.d_lora_b, &lora_dev.d_lora_b) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );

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

    let vec_dy = make_vec(out_features, 6, 0.5);
    let qmv_dx_ref = qmv_transposed_4bit_cpu(
        &vec_dy,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        out_features,
        in_features,
    )?;
    let qmv_dx_dev = qmv_transposed_4bit_gpu(
        ctx,
        &vec_dy,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        out_features,
        in_features,
    )?;
    assert!(max_abs_diff(&qmv_dx_ref, &qmv_dx_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let batch_dy = make_vec(batch * out_features, 7, 0.5);
    let qmm_spec = TransposedQmm4BitSpec::new(batch, out_features, in_features);
    let batch_qmm_dx_ref = qmm_transposed_4bit_cpu(
        &batch_dy,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        qmm_spec,
    )?;
    let batch_qmm_dx_dev = qmm_transposed_4bit_gpu(
        ctx,
        &batch_dy,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        qmm_spec,
    )?;
    assert!(max_abs_diff(&batch_qmm_dx_ref, &batch_qmm_dx_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    Ok(())
}

fn exercise_wave1_norms_and_activations(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
    // 3. RMSNorm, Gated RMSNorm (sigmoid & SiLU), and L2Norm backward
    let num_tokens = 4;
    let hidden_dim = 32;
    let norm_x = make_vec(num_tokens * hidden_dim, 8, 0.8);
    let norm_w = make_vec(hidden_dim, 9, 0.9);
    let norm_dy = make_vec(num_tokens * hidden_dim, 10, 0.7);
    let norm_gate = make_vec(num_tokens * hidden_dim, 11, 0.6);

    let (rms_dx_ref, rms_dweight_ref) = rmsnorm_backward_cpu(
        &norm_x,
        &norm_w,
        &norm_dy,
        num_tokens,
        hidden_dim,
        TEST_RMS_EPS,
    )?;
    let (rms_dx_dev, rms_dweight_dev) = rmsnorm_backward_gpu(
        ctx,
        &norm_x,
        &norm_w,
        &norm_dy,
        num_tokens,
        hidden_dim,
        TEST_RMS_EPS,
    )?;
    assert!(max_abs_diff(&rms_dx_ref, &rms_dx_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&rms_dweight_ref, &rms_dweight_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    for use_silu in [false, true] {
        let inputs = RmsNormGatedBackwardInputs {
            x: &norm_x,
            gate_raw: &norm_gate,
            weight: &norm_w,
            dy: &norm_dy,
            num_tokens,
            hidden_dim,
            eps: TEST_RMS_EPS,
            use_silu,
        };
        let g_ref = rmsnorm_gated_backward_cpu(inputs)?;
        let g_dev = rmsnorm_gated_backward_gpu(ctx, inputs)?;
        assert!(max_abs_diff(&g_ref.dx, &g_dev.dx) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
        assert!(max_abs_diff(&g_ref.dw, &g_dev.dw) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
        assert!(max_abs_diff(&g_ref.dgate, &g_dev.dgate) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    }

    let l2_dx_ref = l2norm_backward_cpu(&norm_x, &norm_dy, num_tokens, hidden_dim, TEST_RMS_EPS)?;
    let l2_dx_dev =
        l2norm_backward_gpu(ctx, &norm_x, &norm_dy, num_tokens, hidden_dim, TEST_RMS_EPS)?;
    assert!(max_abs_diff(&l2_dx_ref, &l2_dx_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    // 4. RoPE & M-RoPE backward (including partial rotary_dim=32 inside head_dim=48 and NeoX M-RoPE)
    let rope_tokens = 3;
    let rope_heads = 4;
    let rope_dim = 48;
    let rope_dy = make_vec(rope_tokens * rope_heads * rope_dim, 12, 0.5);
    let pos_3d = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
    let section = [4u32, 6, 6];

    for layout in [RopeLayout::Interleaved, RopeLayout::NeoX] {
        let r_spec = RopeBackwardSpec {
            total_tokens: rope_tokens,
            num_heads: rope_heads,
            head_dim: rope_dim,
            rotary_dim: 32,
            theta: TEST_ROPE_THETA_F32,
            layout,
        };
        let r_ref = rope_backward_cpu(&rope_dy, 5, r_spec)?;
        let r_dev = rope_backward_gpu(ctx, &rope_dy, 5, r_spec)?;
        assert!(max_abs_diff(&r_ref, &r_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

        let mr_ref = mrope_backward_cpu(&rope_dy, &pos_3d, section, r_spec)?;
        let mr_dev = mrope_backward_gpu(ctx, &rope_dy, &pos_3d, section, r_spec)?;
        assert!(max_abs_diff(&mr_ref, &mr_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    }

    // 5. SwiGLU, SiLU, GELU, and GqaQGate backwards
    let act_x = make_vec(73, 13, 0.8);
    let act_up = make_vec(73, 14, 0.8);
    let act_dy = make_vec(73, 15, 0.7);

    let (sw_d_gate_ref, sw_d_up_ref) = swiglu_backward_cpu(&act_x, &act_up, &act_dy)?;
    let (sw_d_gate_dev, sw_d_up_dev) = swiglu_backward_gpu(ctx, &act_x, &act_up, &act_dy)?;
    assert!(max_abs_diff(&sw_d_gate_ref, &sw_d_gate_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&sw_d_up_ref, &sw_d_up_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let silu_ref = silu_backward_cpu(&act_x, &act_dy)?;
    let silu_dev = silu_backward_gpu(ctx, &act_x, &act_dy)?;
    assert!(max_abs_diff(&silu_ref, &silu_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let gelu_ref = gelu_backward_cpu(&act_x, &act_dy)?;
    let gelu_dev = gelu_backward_gpu(ctx, &act_x, &act_dy)?;
    assert!(max_abs_diff(&gelu_ref, &gelu_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let q_dim = 16;
    let qg_in = GqaQGateBackwardInputs {
        qg: &make_vec(3 * 2 * q_dim, 16, 0.6),
        attn_out: &make_vec(3 * q_dim, 17, 0.7),
        dy: &make_vec(3 * q_dim, 18, 0.6),
        dq_post: &make_vec(3 * q_dim, 19, 0.5),
        num_tokens: 3,
        q_dim,
    };
    let qg_ref = gqa_q_gate_backward_cpu(qg_in)?;
    let qg_dev = gqa_q_gate_backward_gpu(ctx, qg_in)?;
    assert!(
        max_abs_diff(&qg_ref.d_attn_out, &qg_dev.d_attn_out) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(max_abs_diff(&qg_ref.d_qg, &qg_dev.d_qg) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    Ok(())
}

fn exercise_wave1_kda_cross_entropy_and_adamw(ctx: &Arc<dyn ComputeDevice>) -> Result<()> {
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
    let fg_ref = fused_kda_gate_backward_cpu(&kda_gate_in)?;
    let fg_dev = fused_kda_gate_backward_gpu(ctx, &kda_gate_in)?;
    assert!(max_abs_diff(&fg_ref.d_a_log, &fg_dev.d_a_log) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&fg_ref.d_dt_bias, &fg_dev.d_dt_bias) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&fg_ref.d_f_a, &fg_dev.d_f_a) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&fg_ref.d_f_b, &fg_dev.d_f_b) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&fg_ref.d_b_proj, &fg_dev.d_b_proj) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let ce_h = make_vec(5 * 12, 27, 0.5);
    let ce_w = make_vec(17 * 12, 28, 0.5);
    let ce_t = [2u32, 8, 14, 1, 9];
    let ce_spec = ChunkedCrossEntropySpec {
        seq_len: 5,
        hidden_dim: 12,
        vocab_size: 17,
        chunk_tokens: 2,
    };
    let (loss_ref, d_hidden_ref, d_weight_ref) =
        chunked_cross_entropy_backward_cpu(&ce_h, &ce_w, &ce_t, ce_spec)?;
    let (loss_dev, d_hidden_dev, d_weight_dev) =
        chunked_cross_entropy_backward_gpu(ctx, &ce_h, &ce_w, &ce_t, ce_spec)?;
    assert!((loss_ref - loss_dev).abs() < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&d_hidden_ref, &d_hidden_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&d_weight_ref, &d_weight_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let mut param_ref = make_vec(64, 29, 0.5);
    let mut moment_ref = make_vec(64, 30, 0.1);
    let mut variance_ref: Vec<f32> = make_vec(64, 31, 0.1).into_iter().map(f32::abs).collect();
    let mut param_dev = param_ref.clone();
    let mut moment_dev = moment_ref.clone();
    let mut variance_dev = variance_ref.clone();
    let grads = make_vec(64, 32, 0.3);
    let adamw_params = AdamWStepHyperParams {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        step: 3,
        grad_scale: 1.0,
    };
    adamw_step_cpu(
        &mut param_ref,
        &mut moment_ref,
        &mut variance_ref,
        &grads,
        adamw_params,
    )?;
    adamw_step_gpu(
        ctx,
        &mut param_dev,
        &mut moment_dev,
        &mut variance_dev,
        &grads,
        adamw_params,
    )?;
    assert!(max_abs_diff(&param_ref, &param_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&moment_ref, &moment_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&variance_ref, &variance_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    let gn_ref = global_norm_cpu(&grads);
    let gn_dev = global_norm_gpu(ctx, &grads)?;
    assert!((gn_ref - gn_dev).abs() < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

    Ok(())
}

#[test]
fn test_wave1_backward_kernels_gpu_cpu_parity() -> Result<()> {
    let ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            assert_ne!(err.to_string(), "");
            return Ok(());
        }
    };

    exercise_wave1_lora_and_qmv(&ctx)?;
    exercise_wave1_norms_and_activations(&ctx)?;
    exercise_wave1_kda_cross_entropy_and_adamw(&ctx)?;

    Ok(())
}

#[test]
fn test_wave2_backward_kernels_gpu_cpu_parity_and_mla_latent_budget() -> Result<()> {
    let ctx: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            assert_ne!(err.to_string(), "");
            return Ok(());
        }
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

    let gqa_ref = attention_gqa_backward_cpu(&q, &k, &v, &d_out, gqa_spec)?;
    let gqa_dev = attention_gqa_backward_gpu(&ctx, &q, &k, &v, &d_out, gqa_spec)?;
    assert!(max_abs_diff(&gqa_ref.dq, &gqa_dev.dq) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&gqa_ref.dk, &gqa_dev.dk) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&gqa_ref.dv, &gqa_dev.dv) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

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

    let mla_ref = attention_mla_backward_cpu(&q_latent, &q_pe, &c_kv, &k_pe, &do_latent, mla_spec)?;
    let mla_dev =
        attention_mla_backward_gpu(&ctx, &q_latent, &q_pe, &c_kv, &k_pe, &do_latent, mla_spec)?;
    assert_eq!(
        mla_dev.memory_report.expanded_key_buffer_bytes, 0,
        "MLA GPU backward must never allocate [num_heads, seq_len, head_dim] expanded key buffer"
    );
    assert!(
        mla_dev.memory_report.score_workspace_bytes
            < mla_dev.memory_report.forbidden_expanded_key_bytes
    );
    assert!(
        max_abs_diff(&mla_ref.dq_latent, &mla_dev.dq_latent) < GPU_CPU_BACKWARD_PARITY_TOLERANCE
    );
    assert!(max_abs_diff(&mla_ref.dq_pe, &mla_dev.dq_pe) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&mla_ref.dc_kv, &mla_dev.dc_kv) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&mla_ref.dk_pe, &mla_dev.dk_pe) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);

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

    let kda_inputs = KdaChunkBackwardInputs {
        q: &kda_q,
        k: &kda_k,
        v: &kda_v,
        alpha: &kda_alpha,
        beta: &kda_beta,
        init_state: &kda_init,
        d_out: &kda_dout,
    };
    let kda_ref = kda_chunk_backward_cpu(kda_inputs, kda_spec)?;
    let kda_dev = kda_chunk_backward_gpu(&ctx, kda_inputs, kda_spec)?;
    assert!(max_abs_diff(&kda_ref.dq, &kda_dev.dq) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&kda_ref.dk, &kda_dev.dk) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&kda_ref.dv, &kda_dev.dv) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&kda_ref.d_alpha, &kda_dev.d_alpha) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&kda_ref.d_beta, &kda_dev.d_beta) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&kda_ref.d_init_state, &kda_dev.d_init_state)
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

    let conv_ref =
        short_conv1d_backward_cpu(&conv_x, &conv_s, &conv_w, &conv_b, &conv_dy, conv_spec)?;
    let conv_dev = short_conv1d_backward_gpu(
        &ctx, &conv_x, &conv_s, &conv_w, &conv_b, &conv_dy, conv_spec,
    )?;
    assert!(max_abs_diff(&conv_ref.dx, &conv_dev.dx) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&conv_ref.dw, &conv_dev.dw) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(max_abs_diff(&conv_ref.db, &conv_dev.db) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    assert!(
        max_abs_diff(&conv_ref.d_init_state, &conv_dev.d_init_state)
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

        let dz_ref = router_topk_backward_cpu(&r_logits, &r_sel, &r_exp_out, &r_dy, r_spec)?;
        let dz_dev = router_topk_backward_gpu(&ctx, &r_logits, &r_sel, &r_exp_out, &r_dy, r_spec)?;
        assert!(max_abs_diff(&dz_ref, &dz_dev) < GPU_CPU_BACKWARD_PARITY_TOLERANCE);
    }

    Ok(())
}
