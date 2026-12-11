// verification-level: V5
//! Central finite-difference gradient checks for all Wave 1 (`L74.C.3`) and Wave 2 (`L74.C.4`)
//! backward kernels on the CPU reference without requiring a GPU (`docs/design/training_and_quant.md` §4.3).
#![cfg(test)]

use std::num::TryFromIntError;

use flm_ops::kernels::{
    elementwise::{silu_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
    rope::{RopeLayout, rope_interleaved_cpu, rope_neox_cpu},
};
use flm_quant::{
    Estimator, GROUP_SIZE, QuantizedMatrix, QuantizedShape, qmv_generic, quantize_affine4_default,
};
use flm_train::{
    DEFAULT_GRAD_CHECK_EPS, FusedKdaGateBackwardInputs, GRAD_CHECK_MAX_ABS_TOLERANCE,
    GqaBackwardSpec, GqaQGateBackwardInputs, KdaChunkBackwardSpec, LoraBackwardSpec,
    MlaBackwardSpec, RouterTopkBackwardSpec, RouterTopkMode, ShortConv1dBackwardSpec,
    TransposedQmm4BitSpec, adamw_step_cpu, adamw_step_unfused_reference,
    attention_gqa_backward_cpu, attention_gqa_forward_causal_cpu, attention_mla_backward_cpu,
    attention_mla_latent_forward_cpu, central_finite_difference_grad,
    chunked_cross_entropy_backward_cpu, fused_kda_gate_backward_cpu, fused_kda_gate_forward_cpu,
    gelu_backward_cpu, gelu_tanh_forward_cpu, global_norm_cpu, gqa_q_gate_backward_cpu,
    gqa_q_gate_forward_cpu, kda_chunk_backward_cpu, l2norm_backward_cpu, l2norm_forward_cpu,
    lora_backward_cpu, lora_forward_cpu, max_abs_diff, mrope_backward_cpu, qmm_transposed_4bit_cpu,
    qmv_transposed_4bit_cpu, rmsnorm_backward_cpu, rmsnorm_gated_backward_cpu, rope_backward_cpu,
    router_topk_backward_cpu, router_topk_forward_cpu, short_conv1d_backward_cpu,
    short_conv1d_with_bias_forward_cpu, silu_backward_cpu, swiglu_backward_cpu,
};

const TEST_RMS_EPS: f32 = 1.0e-5;
const TEST_ROPE_THETA: f32 = 10_000.0;

fn dot_loss(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn rmsnorm_gated_forward_helper(
    x: &[f32],
    gate_raw: &[f32],
    weight: &[f32],
    num_tokens: usize,
    hidden_dim: usize,
    eps: f32,
    use_silu: bool,
) -> Result<Vec<f32>, TryFromIntError> {
    let hidden_dim_f32 = f32::from(u16::try_from(hidden_dim)?);
    let mut out = vec![0.0_f32; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        let base = t * hidden_dim;
        let x_row = &x[base..base + hidden_dim];
        let g_row = &gate_raw[base..base + hidden_dim];
        let mean_sq = x_row.iter().map(|&v| v * v).sum::<f32>() / hidden_dim_f32;
        let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
        for d in 0..hidden_dim {
            let sig = 1.0_f32 / (1.0_f32 + (-g_row[d]).exp());
            let gate_act = if use_silu { g_row[d] * sig } else { sig };
            out[base + d] = x_row[d] * inv_rms * weight[d] * gate_act;
        }
    }
    Ok(out)
}

struct MropeTestParams {
    total_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    section: [u32; 3],
    theta: f32,
    layout: RopeLayout,
}

fn mrope_forward_helper(
    x: &[f32],
    positions_3d: &[u32],
    params: &MropeTestParams,
) -> Result<Vec<f32>, TryFromIntError> {
    let mut out = x.to_vec();
    let half_rot = params.rotary_dim.div_euclid(2);
    let (sec0, sec1) = (
        usize::try_from(params.section[0])?,
        usize::try_from(params.section[1])?,
    );
    let rotary_dim_f32 = f32::from(u16::try_from(params.rotary_dim)?);
    for t in 0..params.total_tokens {
        for h in 0..params.num_heads {
            let head_base = (t * params.num_heads + h) * params.head_dim;
            for p in 0..half_rot {
                let plane = usize::from(p >= sec0) + usize::from(p >= sec0 + sec1);
                let pos = f32::from(u16::try_from(
                    positions_3d[plane * params.total_tokens + t],
                )?);
                let pair_index = f32::from(u16::try_from(2 * p)?);
                let angle = pos * params.theta.powf(-(pair_index / rotary_dim_f32));
                let (s, c) = angle.sin_cos();
                let (i0, i1) = match params.layout {
                    RopeLayout::NeoX => (head_base + p, head_base + p + half_rot),
                    RopeLayout::Interleaved => {
                        let i0 = head_base + (params.head_dim - params.rotary_dim) + 2 * p;
                        (i0, i0 + 1)
                    }
                };
                let (x0, x1) = (out[i0], out[i1]);
                out[i0] = x0 * c - x1 * s;
                out[i1] = x0 * s + x1 * c;
            }
        }
    }
    Ok(out)
}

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

#[test]
fn test_wave1_lora_and_transposed_4bit_gradient_checks() {
    // 1. LoRA backward central finite-difference check (dx, dA, dB)
    let spec = LoraBackwardSpec {
        batch: 3,
        in_features: 8,
        out_features: 6,
        rank: 4,
        scale: 0.5,
    };
    let x = make_vec(spec.batch * spec.in_features, 11, 0.6);
    let lora_a = make_vec(spec.rank * spec.in_features, 22, 0.5);
    let lora_b = make_vec(spec.out_features * spec.rank, 33, 0.5);
    let dy = make_vec(spec.batch * spec.out_features, 44, 0.7);

    let grads = lora_backward_cpu(&x, &lora_a, &lora_b, &dy, spec).expect("lora_backward_cpu");
    let numeric_grad_x = central_finite_difference_grad(&x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
        let y = lora_forward_cpu(x_p, &lora_a, &lora_b, spec).expect("lora_forward_cpu");
        dot_loss(&y, &dy)
    });
    let numeric_grad_lora_a =
        central_finite_difference_grad(&lora_a, DEFAULT_GRAD_CHECK_EPS, |a_p| {
            let y = lora_forward_cpu(&x, a_p, &lora_b, spec).expect("lora_forward_cpu");
            dot_loss(&y, &dy)
        });
    let numeric_grad_lora_b =
        central_finite_difference_grad(&lora_b, DEFAULT_GRAD_CHECK_EPS, |b_p| {
            let y = lora_forward_cpu(&x, &lora_a, b_p, spec).expect("lora_forward_cpu");
            dot_loss(&y, &dy)
        });
    assert!(max_abs_diff(&grads.dx, &numeric_grad_x) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&grads.d_lora_a, &numeric_grad_lora_a) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&grads.d_lora_b, &numeric_grad_lora_b) < GRAD_CHECK_MAX_ABS_TOLERANCE);

    // 2. Transposed 4-bit QMV & QMM central finite-difference check with ragged out_features=19
    let out_features = 19;
    let in_features = GROUP_SIZE;
    let batch = 3;
    let w_dense = make_vec(out_features * in_features, 55, 0.5);
    let q_mat = quantize_affine4_default(
        &w_dense,
        out_features,
        in_features,
        Estimator::RoundToNearest,
    )
    .expect("quantize_affine4_default");

    let qmv_input_vector = make_vec(in_features, 66, 0.4);
    let qmv_cotangent = make_vec(out_features, 77, 0.5);
    let single_vector_quantized_grad = qmv_transposed_4bit_cpu(
        &qmv_cotangent,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        out_features,
        in_features,
    )
    .expect("qmv_transposed_4bit_cpu");
    let single_vector_numeric_grad =
        central_finite_difference_grad(&qmv_input_vector, DEFAULT_GRAD_CHECK_EPS, |x_p| {
            let mut y = vec![0.0_f32; out_features];
            let mat = QuantizedMatrix {
                w_q: &q_mat.w_q,
                scales: &q_mat.scales,
                biases: &q_mat.biases,
                shape: QuantizedShape {
                    out_features,
                    in_features,
                    group_size: GROUP_SIZE,
                },
            };
            qmv_generic(x_p, &mat, None, &mut y).expect("qmv_generic");
            dot_loss(&y, &qmv_cotangent)
        });
    assert!(
        max_abs_diff(&single_vector_quantized_grad, &single_vector_numeric_grad)
            < GRAD_CHECK_MAX_ABS_TOLERANCE
    );

    let qmm_batch_inputs = make_vec(batch * in_features, 88, 0.4);
    let qmm_batch_cotangent = make_vec(batch * out_features, 99, 0.5);
    let batched_matrix_quantized_grad = qmm_transposed_4bit_cpu(
        &qmm_batch_cotangent,
        &q_mat.w_q,
        &q_mat.scales,
        &q_mat.biases,
        TransposedQmm4BitSpec::new(batch, out_features, in_features),
    )
    .expect("qmm_transposed_4bit_cpu");
    let batched_matrix_numeric_grad =
        central_finite_difference_grad(&qmm_batch_inputs, DEFAULT_GRAD_CHECK_EPS, |x_p| {
            let mut y = vec![0.0_f32; batch * out_features];
            let mat = QuantizedMatrix {
                w_q: &q_mat.w_q,
                scales: &q_mat.scales,
                biases: &q_mat.biases,
                shape: QuantizedShape {
                    out_features,
                    in_features,
                    group_size: GROUP_SIZE,
                },
            };
            for b in 0..batch {
                qmv_generic(
                    &x_p[b * in_features..(b + 1) * in_features],
                    &mat,
                    None,
                    &mut y[b * out_features..(b + 1) * out_features],
                )
                .expect("qmv_generic");
            }
            dot_loss(&y, &qmm_batch_cotangent)
        });
    assert!(
        max_abs_diff(&batched_matrix_quantized_grad, &batched_matrix_numeric_grad)
            < GRAD_CHECK_MAX_ABS_TOLERANCE
    );
}

#[test]
fn test_wave1_norms_and_rope_gradient_checks() {
    // 1. RMSNorm backward
    let num_tokens = 2;
    let hidden_dim = 8;
    let x = make_vec(num_tokens * hidden_dim, 101, 0.8);
    let weight = make_vec(hidden_dim, 102, 0.9);
    let dy = make_vec(num_tokens * hidden_dim, 103, 0.6);

    let (analytical_act_grad, analytical_weight_derivative) =
        rmsnorm_backward_cpu(&x, &weight, &dy, num_tokens, hidden_dim, TEST_RMS_EPS)
            .expect("rmsnorm_backward_cpu");
    let numeric_rms_input_grad =
        central_finite_difference_grad(&x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
            let mut out = vec![0.0_f32; num_tokens * hidden_dim];
            for t in 0..num_tokens {
                rmsnorm_cpu(
                    &x_p[t * hidden_dim..(t + 1) * hidden_dim],
                    &weight,
                    TEST_RMS_EPS,
                    &mut out[t * hidden_dim..(t + 1) * hidden_dim],
                );
            }
            dot_loss(&out, &dy)
        });
    let numeric_rms_weight_grad =
        central_finite_difference_grad(&weight, DEFAULT_GRAD_CHECK_EPS, |w_p| {
            let mut out = vec![0.0_f32; num_tokens * hidden_dim];
            for t in 0..num_tokens {
                rmsnorm_cpu(
                    &x[t * hidden_dim..(t + 1) * hidden_dim],
                    w_p,
                    TEST_RMS_EPS,
                    &mut out[t * hidden_dim..(t + 1) * hidden_dim],
                );
            }
            dot_loss(&out, &dy)
        });
    assert!(
        max_abs_diff(&analytical_act_grad, &numeric_rms_input_grad) < GRAD_CHECK_MAX_ABS_TOLERANCE
    );
    assert!(
        max_abs_diff(&analytical_weight_derivative, &numeric_rms_weight_grad)
            < GRAD_CHECK_MAX_ABS_TOLERANCE
    );

    // 2. Gated RMSNorm backward (both sigmoid and SiLU modes)
    let gate_raw = make_vec(num_tokens * hidden_dim, 104, 0.7);
    for use_silu in [false, true] {
        let g_grads = rmsnorm_gated_backward_cpu(flm_train::RmsNormGatedBackwardInputs {
            x: &x,
            gate_raw: &gate_raw,
            weight: &weight,
            dy: &dy,
            num_tokens,
            hidden_dim,
            eps: TEST_RMS_EPS,
            use_silu,
        })
        .expect("rmsnorm_gated_backward_cpu");
        let num_dx = central_finite_difference_grad(&x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
            let out = rmsnorm_gated_forward_helper(
                x_p,
                &gate_raw,
                &weight,
                num_tokens,
                hidden_dim,
                TEST_RMS_EPS,
                use_silu,
            )
            .expect("rmsnorm_gated_forward_helper");
            dot_loss(&out, &dy)
        });
        let num_dgate = central_finite_difference_grad(&gate_raw, DEFAULT_GRAD_CHECK_EPS, |g_p| {
            let out = rmsnorm_gated_forward_helper(
                &x,
                g_p,
                &weight,
                num_tokens,
                hidden_dim,
                TEST_RMS_EPS,
                use_silu,
            )
            .expect("rmsnorm_gated_forward_helper");
            dot_loss(&out, &dy)
        });
        assert!(max_abs_diff(&g_grads.dx, &num_dx) < GRAD_CHECK_MAX_ABS_TOLERANCE);
        assert!(max_abs_diff(&g_grads.dgate, &num_dgate) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    }

    // 3. L2Norm backward
    let dx_l2 = l2norm_backward_cpu(&x, &dy, num_tokens, hidden_dim, TEST_RMS_EPS)
        .expect("l2norm_backward_cpu");
    let num_dx_l2 = central_finite_difference_grad(&x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
        let out = l2norm_forward_cpu(x_p, num_tokens, hidden_dim, TEST_RMS_EPS);
        dot_loss(&out, &dy)
    });
    assert!(max_abs_diff(&dx_l2, &num_dx_l2) < GRAD_CHECK_MAX_ABS_TOLERANCE);

    // 4. RoPE & M-RoPE backward (including partial rotary_dim=64 inside head_dim=96 and NeoX M-RoPE)
    let rope_tokens = 2;
    let rope_heads = 2;
    let rope_head_dim = 96;
    let rope_x = make_vec(rope_tokens * rope_heads * rope_head_dim, 105, 0.5);
    let rope_dy = make_vec(rope_tokens * rope_heads * rope_head_dim, 106, 0.5);
    for layout in [RopeLayout::Interleaved, RopeLayout::NeoX] {
        let dx_rope = rope_backward_cpu(
            &rope_dy,
            3,
            flm_train::RopeBackwardSpec {
                total_tokens: rope_tokens,
                num_heads: rope_heads,
                head_dim: rope_head_dim,
                rotary_dim: 64,
                theta: 6_000_000.0,
                layout,
            },
        )
        .expect("rope_backward_cpu");
        let num_dx_rope = central_finite_difference_grad(&rope_x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
            let mut buf = x_p.to_vec();
            match layout {
                RopeLayout::Interleaved => {
                    rope_interleaved_cpu(&mut buf, rope_tokens, rope_heads, rope_head_dim, 3);
                }
                RopeLayout::NeoX => {
                    rope_neox_cpu(&mut buf, rope_tokens, rope_heads, rope_head_dim, 3);
                }
            }
            dot_loss(&buf, &rope_dy)
        });
        assert!(max_abs_diff(&dx_rope, &num_dx_rope) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    }

    // M-RoPE backward with 3D positions (rotary_dim=128 inside head_dim=160)
    let mrope_head_dim = 160;
    let mrope_x = make_vec(rope_tokens * rope_heads * mrope_head_dim, 107, 0.5);
    let mrope_dy = make_vec(rope_tokens * rope_heads * mrope_head_dim, 108, 0.5);
    let pos_3d = [1u32, 4, 2, 5, 3, 6];
    let section = [16u32, 24, 24];
    for layout in [RopeLayout::Interleaved, RopeLayout::NeoX] {
        let dx_mrope = mrope_backward_cpu(
            &mrope_dy,
            &pos_3d,
            section,
            flm_train::RopeBackwardSpec {
                total_tokens: rope_tokens,
                num_heads: rope_heads,
                head_dim: mrope_head_dim,
                rotary_dim: 128,
                theta: TEST_ROPE_THETA,
                layout,
            },
        )
        .expect("mrope_backward_cpu");
        let mrope_params = MropeTestParams {
            total_tokens: rope_tokens,
            num_heads: rope_heads,
            head_dim: mrope_head_dim,
            rotary_dim: 128,
            section,
            theta: TEST_ROPE_THETA,
            layout,
        };
        let num_dx_mrope =
            central_finite_difference_grad(&mrope_x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
                let buf = mrope_forward_helper(x_p, &pos_3d, &mrope_params)
                    .expect("mrope_forward_helper");
                dot_loss(&buf, &mrope_dy)
            });
        assert!(max_abs_diff(&dx_mrope, &num_dx_mrope) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    }
}

#[test]
fn test_wave1_activations_and_qgate_gradient_checks() {
    // 5. SwiGLU, SiLU, GELU, and GqaQGate backwards
    let act_x = make_vec(16, 109, 0.8);
    let act_up = make_vec(16, 110, 0.8);
    let act_dy = make_vec(16, 111, 0.7);

    let (dgate, dup) = swiglu_backward_cpu(&act_x, &act_up, &act_dy).expect("swiglu_backward_cpu");
    let num_dgate = central_finite_difference_grad(&act_x, DEFAULT_GRAD_CHECK_EPS, |g_p| {
        let mut out = vec![0.0_f32; 16];
        swiglu_cpu(g_p, &act_up, &mut out);
        dot_loss(&out, &act_dy)
    });
    let num_dup = central_finite_difference_grad(&act_up, DEFAULT_GRAD_CHECK_EPS, |u_p| {
        let mut out = vec![0.0_f32; 16];
        swiglu_cpu(&act_x, u_p, &mut out);
        dot_loss(&out, &act_dy)
    });
    assert!(max_abs_diff(&dgate, &num_dgate) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&dup, &num_dup) < GRAD_CHECK_MAX_ABS_TOLERANCE);

    let dx_silu = silu_backward_cpu(&act_x, &act_dy).expect("silu_backward_cpu");
    let num_dx_silu = central_finite_difference_grad(&act_x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
        let out: Vec<f32> = x_p.iter().map(|&v| silu_cpu(v)).collect();
        dot_loss(&out, &act_dy)
    });
    assert!(max_abs_diff(&dx_silu, &num_dx_silu) < GRAD_CHECK_MAX_ABS_TOLERANCE);

    let dx_gelu = gelu_backward_cpu(&act_x, &act_dy).expect("gelu_backward_cpu");
    let num_dx_gelu = central_finite_difference_grad(&act_x, DEFAULT_GRAD_CHECK_EPS, |x_p| {
        let out = gelu_tanh_forward_cpu(x_p);
        dot_loss(&out, &act_dy)
    });
    assert!(max_abs_diff(&dx_gelu, &num_dx_gelu) < GRAD_CHECK_MAX_ABS_TOLERANCE);

    // GqaQGate (`q_proj_and_gate` `[hidden, 2 * q_dim]` sigmoid gate for `edge0-9b` / `edge0-35b`)
    let q_dim = 8;
    let qg = make_vec(2 * 2 * q_dim, 112, 0.7);
    let attn_out = make_vec(2 * q_dim, 113, 0.8);
    let dy_gate = make_vec(2 * q_dim, 114, 0.6);
    let dq_post = make_vec(2 * q_dim, 115, 0.5);
    let qgate_grads = gqa_q_gate_backward_cpu(GqaQGateBackwardInputs {
        qg: &qg,
        attn_out: &attn_out,
        dy: &dy_gate,
        dq_post: &dq_post,
        num_tokens: 2,
        q_dim,
    })
    .expect("gqa_q_gate_backward_cpu");
    let num_dqg = central_finite_difference_grad(&qg, DEFAULT_GRAD_CHECK_EPS, |qg_p| {
        let (q, y) = gqa_q_gate_forward_cpu(qg_p, &attn_out, 2, q_dim);
        dot_loss(&q, &dq_post) + dot_loss(&y, &dy_gate)
    });
    assert!(max_abs_diff(&qgate_grads.d_qg, &num_dqg) < GRAD_CHECK_MAX_ABS_TOLERANCE);
}

#[test]
fn test_wave1_fused_kda_gate_ce_adamw_and_norm_gradient_checks() {
    let seq_len = 2;
    let num_heads = 2;
    let head_dim = 4;
    let rank = 3;
    let hd = num_heads * head_dim;

    let f_a = make_vec(seq_len * rank, 120, 0.5);
    let f_b = make_vec(hd * rank, 121, 0.5);
    let a_log = make_vec(num_heads, 122, 0.3);
    let dt_bias = make_vec(hd, 123, 0.4);
    let b_proj = make_vec(seq_len * num_heads, 124, 0.6);
    let d_alpha = make_vec(seq_len * hd, 125, 0.5);
    let d_beta = make_vec(seq_len * num_heads, 126, 0.5);

    for use_softplus in [true, false] {
        let inputs = FusedKdaGateBackwardInputs {
            f_a: &f_a,
            f_b: &f_b,
            a_log: &a_log,
            dt_bias: &dt_bias,
            b_proj: &b_proj,
            d_alpha: &d_alpha,
            d_beta: &d_beta,
            seq_len,
            num_heads,
            head_dim,
            rank,
            lower_bound: -8.0,
            use_softplus,
        };
        let grads = fused_kda_gate_backward_cpu(&inputs).expect("fused_kda_gate_backward_cpu");

        let num_da_log = central_finite_difference_grad(&a_log, DEFAULT_GRAD_CHECK_EPS, |a_p| {
            let mut inp = inputs;
            inp.a_log = a_p;
            let (alpha, beta) = fused_kda_gate_forward_cpu(&inp).expect("forward");
            dot_loss(&alpha, &d_alpha) + dot_loss(&beta, &d_beta)
        });
        let num_ddt = central_finite_difference_grad(&dt_bias, DEFAULT_GRAD_CHECK_EPS, |dt_p| {
            let mut inp = inputs;
            inp.dt_bias = dt_p;
            let (alpha, beta) = fused_kda_gate_forward_cpu(&inp).expect("forward");
            dot_loss(&alpha, &d_alpha) + dot_loss(&beta, &d_beta)
        });
        let numeric_grad_fa =
            central_finite_difference_grad(&f_a, DEFAULT_GRAD_CHECK_EPS, |fa_p| {
                let mut inp = inputs;
                inp.f_a = fa_p;
                let (alpha, beta) = fused_kda_gate_forward_cpu(&inp).expect("forward");
                dot_loss(&alpha, &d_alpha) + dot_loss(&beta, &d_beta)
            });
        let numeric_grad_fb_projection =
            central_finite_difference_grad(&f_b, DEFAULT_GRAD_CHECK_EPS, |fb_p| {
                let mut inp = inputs;
                inp.f_b = fb_p;
                let (alpha, beta) = fused_kda_gate_forward_cpu(&inp).expect("forward");
                dot_loss(&alpha, &d_alpha) + dot_loss(&beta, &d_beta)
            });
        let numeric_grad_b_proj =
            central_finite_difference_grad(&b_proj, DEFAULT_GRAD_CHECK_EPS, |b_p| {
                let mut inp = inputs;
                inp.b_proj = b_p;
                let (alpha, beta) = fused_kda_gate_forward_cpu(&inp).expect("forward");
                dot_loss(&alpha, &d_alpha) + dot_loss(&beta, &d_beta)
            });

        assert!(max_abs_diff(&grads.d_a_log, &num_da_log) < GRAD_CHECK_MAX_ABS_TOLERANCE);
        assert!(max_abs_diff(&grads.d_dt_bias, &num_ddt) < GRAD_CHECK_MAX_ABS_TOLERANCE);
        assert!(max_abs_diff(&grads.d_f_a, &numeric_grad_fa) < GRAD_CHECK_MAX_ABS_TOLERANCE);
        assert!(
            max_abs_diff(&grads.d_f_b, &numeric_grad_fb_projection) < GRAD_CHECK_MAX_ABS_TOLERANCE
        );
        assert!(max_abs_diff(&grads.d_b_proj, &numeric_grad_b_proj) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    }

    // Chunked cross-entropy gradient check
    let ce_seq = 4;
    let ce_hidden = 6;
    let ce_vocab = 9;
    let hidden = make_vec(ce_seq * ce_hidden, 130, 0.5);
    let lm_head = make_vec(ce_vocab * ce_hidden, 131, 0.5);
    let targets = [1u32, 4, 0, 7];
    let ce_spec = flm_train::ChunkedCrossEntropySpec {
        seq_len: ce_seq,
        hidden_dim: ce_hidden,
        vocab_size: ce_vocab,
        chunk_tokens: 2,
    };
    let (_loss, analytical_hidden_grad, analytical_lm_head_grad) =
        chunked_cross_entropy_backward_cpu(&hidden, &lm_head, &targets, ce_spec)
            .expect("chunked_cross_entropy_backward_cpu");
    let numeric_loss_grad_hidden =
        central_finite_difference_grad(&hidden, DEFAULT_GRAD_CHECK_EPS, |h_p| {
            chunked_cross_entropy_backward_cpu(h_p, &lm_head, &targets, ce_spec)
                .expect("ce")
                .0
        });
    let numeric_loss_grad_lm_head =
        central_finite_difference_grad(&lm_head, DEFAULT_GRAD_CHECK_EPS, |w_p| {
            chunked_cross_entropy_backward_cpu(&hidden, w_p, &targets, ce_spec)
                .expect("ce")
                .0
        });
    assert!(
        max_abs_diff(&analytical_hidden_grad, &numeric_loss_grad_hidden)
            < GRAD_CHECK_MAX_ABS_TOLERANCE
    );
    assert!(
        max_abs_diff(&analytical_lm_head_grad, &numeric_loss_grad_lm_head)
            < GRAD_CHECK_MAX_ABS_TOLERANCE
    );

    // AdamW & global_norm check
    let mut p0 = make_vec(16, 140, 0.5);
    let mut m0 = vec![0.0_f32; 16];
    let mut v0 = vec![0.0_f32; 16];
    let mut p1 = p0.clone();
    let mut m1 = m0.clone();
    let mut v1 = v0.clone();
    let g = make_vec(16, 141, 0.25);
    adamw_step_cpu(
        &mut p0,
        &mut m0,
        &mut v0,
        &g,
        flm_train::AdamWStepHyperParams {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1,
            grad_scale: 1.0,
        },
    )
    .expect("adamw_step_cpu");
    let cfg = flm_train::AdamWConfig {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    adamw_step_unfused_reference(&mut p1, &g, &mut m1, &mut v1, 1e-3, cfg, 1)
        .expect("adamw_step_unfused_reference");
    assert!(max_abs_diff(&p0, &p1) < 1.0e-7);
    assert!(global_norm_cpu(&g) > 0.0);
}

#[test]
fn check_gqa_backward() {
    let gqa_spec = GqaBackwardSpec {
        seq_len: 3,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 6,
        scale: (6.0_f32).powf(-0.5),
        softcap: 20.0,
        sliding_window: 0,
    };
    let q = make_vec(
        gqa_spec.seq_len * gqa_spec.num_q_heads * gqa_spec.head_dim,
        201,
        0.5,
    );
    let k = make_vec(
        gqa_spec.seq_len * gqa_spec.num_kv_heads * gqa_spec.head_dim,
        202,
        0.5,
    );
    let v = make_vec(
        gqa_spec.seq_len * gqa_spec.num_kv_heads * gqa_spec.head_dim,
        203,
        0.5,
    );
    let d_out = make_vec(
        gqa_spec.seq_len * gqa_spec.num_q_heads * gqa_spec.head_dim,
        204,
        0.5,
    );

    let gqa_grads = attention_gqa_backward_cpu(&q, &k, &v, &d_out, gqa_spec).expect("gqa_bwd");
    let query_grad_num = central_finite_difference_grad(&q, DEFAULT_GRAD_CHECK_EPS, |q_p| {
        let out = attention_gqa_forward_causal_cpu(q_p, &k, &v, gqa_spec);
        dot_loss(&out, &d_out)
    });
    let key_delta_numeric = central_finite_difference_grad(&k, DEFAULT_GRAD_CHECK_EPS, |k_p| {
        let out = attention_gqa_forward_causal_cpu(&q, k_p, &v, gqa_spec);
        dot_loss(&out, &d_out)
    });
    let val_grad_finite_diff = central_finite_difference_grad(&v, DEFAULT_GRAD_CHECK_EPS, |v_p| {
        let out = attention_gqa_forward_causal_cpu(&q, &k, v_p, gqa_spec);
        dot_loss(&out, &d_out)
    });
    assert!(max_abs_diff(&gqa_grads.dq, &query_grad_num) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&gqa_grads.dk, &key_delta_numeric) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&gqa_grads.dv, &val_grad_finite_diff) < GRAD_CHECK_MAX_ABS_TOLERANCE);
}

fn check_mla_backward() {
    let mla_spec = MlaBackwardSpec {
        seq_len: 3,
        num_heads: 4,
        kv_lora_rank: 8,
        rope_dim: 4,
        uncompressed_head_dim: 192,
        scale: (192.0_f32).powf(-0.5),
    };
    let q_latent = make_vec(
        mla_spec.seq_len * mla_spec.num_heads * mla_spec.kv_lora_rank,
        210,
        0.5,
    );
    let q_pe = make_vec(
        mla_spec.seq_len * mla_spec.num_heads * mla_spec.rope_dim,
        211,
        0.5,
    );
    let c_kv = make_vec(mla_spec.seq_len * mla_spec.kv_lora_rank, 212, 0.5);
    let k_pe = make_vec(mla_spec.seq_len * mla_spec.rope_dim, 213, 0.5);
    let do_latent = make_vec(
        mla_spec.seq_len * mla_spec.num_heads * mla_spec.kv_lora_rank,
        214,
        0.5,
    );

    let mla_grads =
        attention_mla_backward_cpu(&q_latent, &q_pe, &c_kv, &k_pe, &do_latent, mla_spec)
            .expect("mla_bwd");
    assert_eq!(
        mla_grads.memory_report.expanded_key_buffer_bytes, 0,
        "MLA backward must NEVER allocate an expanded [heads, L, head_dim] key buffer"
    );
    assert!(
        mla_grads.memory_report.score_workspace_bytes
            < mla_grads.memory_report.forbidden_expanded_key_bytes
    );

    let query_latent_diff =
        central_finite_difference_grad(&q_latent, DEFAULT_GRAD_CHECK_EPS, |ql_p| {
            let out = attention_mla_latent_forward_cpu(ql_p, &q_pe, &c_kv, &k_pe, mla_spec);
            dot_loss(&out, &do_latent)
        });
    let rope_q_derivative =
        central_finite_difference_grad(&q_pe, DEFAULT_GRAD_CHECK_EPS, |qpe_p| {
            let out = attention_mla_latent_forward_cpu(&q_latent, qpe_p, &c_kv, &k_pe, mla_spec);
            dot_loss(&out, &do_latent)
        });
    let kv_comp_numeric = central_finite_difference_grad(&c_kv, DEFAULT_GRAD_CHECK_EPS, |ckv_p| {
        let out = attention_mla_latent_forward_cpu(&q_latent, &q_pe, ckv_p, &k_pe, mla_spec);
        dot_loss(&out, &do_latent)
    });
    let rope_k_delta = central_finite_difference_grad(&k_pe, DEFAULT_GRAD_CHECK_EPS, |kpe_p| {
        let out = attention_mla_latent_forward_cpu(&q_latent, &q_pe, &c_kv, kpe_p, mla_spec);
        dot_loss(&out, &do_latent)
    });
    assert!(max_abs_diff(&mla_grads.dq_latent, &query_latent_diff) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&mla_grads.dq_pe, &rope_q_derivative) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&mla_grads.dc_kv, &kv_comp_numeric) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&mla_grads.dk_pe, &rope_k_delta) < GRAD_CHECK_MAX_ABS_TOLERANCE);
}

fn check_kda_chunk_backward() {
    let kda_spec = KdaChunkBackwardSpec {
        seq_len: 3,
        num_heads: 2,
        head_dim: 4,
    };
    let lhd = kda_spec.seq_len * kda_spec.num_heads * kda_spec.head_dim;
    let hdd = kda_spec.num_heads * kda_spec.head_dim * kda_spec.head_dim;
    let kda_q = make_vec(lhd, 220, 0.5);
    let kda_k = make_vec(lhd, 221, 0.5);
    let kda_v = make_vec(lhd, 222, 0.5);
    let kda_alpha: Vec<f32> = make_vec(lhd, 223, 0.2)
        .into_iter()
        .map(|x| 0.7 + 0.2 * x)
        .collect();
    let kda_beta: Vec<f32> = make_vec(kda_spec.seq_len * kda_spec.num_heads, 224, 0.2)
        .into_iter()
        .map(|x| 0.4 + 0.2 * x)
        .collect();
    let kda_init = make_vec(hdd, 225, 0.3);
    let kda_dout = make_vec(lhd, 226, 0.5);

    let kda_grads = kda_chunk_backward_cpu(
        flm_train::KdaChunkBackwardInputs {
            q: &kda_q,
            k: &kda_k,
            v: &kda_v,
            alpha: &kda_alpha,
            beta: &kda_beta,
            init_state: &kda_init,
            d_out: &kda_dout,
        },
        kda_spec,
    )
    .expect("kda_chunk_backward_cpu");

    let eval_kda_loss =
        |q_s: &[f32], k_s: &[f32], v_s: &[f32], a_s: &[f32], b_s: &[f32], st_s: &[f32]| -> f32 {
            let mut st = st_s.to_vec();
            let mut out = vec![0.0_f32; lhd];
            let d = kda_spec.head_dim;
            for t in 0..kda_spec.seq_len {
                for h in 0..kda_spec.num_heads {
                    let hd_base = (t * kda_spec.num_heads + h) * d;
                    let b_val = b_s[t * kda_spec.num_heads + h];
                    for i in 0..d {
                        let row_base = (h * d + i) * d;
                        let mut kv_mem = 0.0_f32;
                        for j in 0..d {
                            st[row_base + j] *= a_s[hd_base + j];
                            kv_mem += st[row_base + j] * k_s[hd_base + j];
                        }
                        let delta = b_val * (v_s[hd_base + i] - kv_mem);
                        let mut acc = 0.0_f32;
                        for j in 0..d {
                            st[row_base + j] += delta * k_s[hd_base + j];
                            acc += st[row_base + j] * q_s[hd_base + j];
                        }
                        out[hd_base + i] = acc;
                    }
                }
            }
            dot_loss(&out, &kda_dout)
        };

    let q_derivative_num = central_finite_difference_grad(&kda_q, DEFAULT_GRAD_CHECK_EPS, |p| {
        eval_kda_loss(p, &kda_k, &kda_v, &kda_alpha, &kda_beta, &kda_init)
    });
    let k_delta_numeric = central_finite_difference_grad(&kda_k, DEFAULT_GRAD_CHECK_EPS, |p| {
        eval_kda_loss(&kda_q, p, &kda_v, &kda_alpha, &kda_beta, &kda_init)
    });
    let v_grad_finite_diff = central_finite_difference_grad(&kda_v, DEFAULT_GRAD_CHECK_EPS, |p| {
        eval_kda_loss(&kda_q, &kda_k, p, &kda_alpha, &kda_beta, &kda_init)
    });
    let alpha_rate_check =
        central_finite_difference_grad(&kda_alpha, DEFAULT_GRAD_CHECK_EPS, |p| {
            eval_kda_loss(&kda_q, &kda_k, &kda_v, p, &kda_beta, &kda_init)
        });
    let beta_scaling_check =
        central_finite_difference_grad(&kda_beta, DEFAULT_GRAD_CHECK_EPS, |p| {
            eval_kda_loss(&kda_q, &kda_k, &kda_v, &kda_alpha, p, &kda_init)
        });
    let initial_state_finite_diff =
        central_finite_difference_grad(&kda_init, DEFAULT_GRAD_CHECK_EPS, |p| {
            eval_kda_loss(&kda_q, &kda_k, &kda_v, &kda_alpha, &kda_beta, p)
        });

    assert!(max_abs_diff(&kda_grads.dq, &q_derivative_num) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&kda_grads.dk, &k_delta_numeric) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&kda_grads.dv, &v_grad_finite_diff) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&kda_grads.d_alpha, &alpha_rate_check) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&kda_grads.d_beta, &beta_scaling_check) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(
        max_abs_diff(&kda_grads.d_init_state, &initial_state_finite_diff)
            < GRAD_CHECK_MAX_ABS_TOLERANCE
    );
}

fn check_short_conv1d_backward() {
    let conv_spec = ShortConv1dBackwardSpec {
        seq_len: 5,
        channels: 4,
    };
    let conv_x = make_vec(conv_spec.seq_len * conv_spec.channels, 230, 0.5);
    let conv_state = make_vec(conv_spec.channels * 3, 231, 0.4);
    let conv_w = make_vec(conv_spec.channels * 4, 232, 0.5);
    let conv_b = make_vec(conv_spec.channels, 233, 0.3);
    let conv_dy = make_vec(conv_spec.seq_len * conv_spec.channels, 234, 0.6);

    let conv_grads =
        short_conv1d_backward_cpu(&conv_x, &conv_state, &conv_w, &conv_b, &conv_dy, conv_spec)
            .expect("short_conv1d_backward_cpu");
    let conv_input_grad_num =
        central_finite_difference_grad(&conv_x, DEFAULT_GRAD_CHECK_EPS, |p| {
            let out =
                short_conv1d_with_bias_forward_cpu(p, &conv_state, &conv_w, &conv_b, conv_spec);
            dot_loss(&out, &conv_dy)
        });
    let conv_weight_grad_num =
        central_finite_difference_grad(&conv_w, DEFAULT_GRAD_CHECK_EPS, |p| {
            let out =
                short_conv1d_with_bias_forward_cpu(&conv_x, &conv_state, p, &conv_b, conv_spec);
            dot_loss(&out, &conv_dy)
        });
    let conv_bias_grad_num = central_finite_difference_grad(&conv_b, DEFAULT_GRAD_CHECK_EPS, |p| {
        let out = short_conv1d_with_bias_forward_cpu(&conv_x, &conv_state, &conv_w, p, conv_spec);
        dot_loss(&out, &conv_dy)
    });
    assert!(max_abs_diff(&conv_grads.dx, &conv_input_grad_num) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&conv_grads.dw, &conv_weight_grad_num) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    assert!(max_abs_diff(&conv_grads.db, &conv_bias_grad_num) < GRAD_CHECK_MAX_ABS_TOLERANCE);
}

fn check_router_topk_backward() {
    for mode in [
        RouterTopkMode::NormalizedSoftmax,
        RouterTopkMode::ScaledSigmoid,
    ] {
        let r_spec = RouterTopkBackwardSpec {
            seq_len: 3,
            num_experts: 6,
            top_k: 2,
            hidden_dim: 5,
            routed_scaling: 2.5,
            mode,
        };
        let r_logits = make_vec(r_spec.seq_len * r_spec.num_experts, 240, 0.6);
        let r_sel = [1u32, 4, 0, 5, 2, 3];
        let r_exp_out = make_vec(r_spec.seq_len * r_spec.top_k * r_spec.hidden_dim, 241, 0.7);
        let r_dy = make_vec(r_spec.seq_len * r_spec.hidden_dim, 242, 0.6);

        let dz = router_topk_backward_cpu(&r_logits, &r_sel, &r_exp_out, &r_dy, r_spec)
            .expect("router_topk_backward_cpu");
        let router_logits_grad_num =
            central_finite_difference_grad(&r_logits, DEFAULT_GRAD_CHECK_EPS, |z_p| {
                let out = router_topk_forward_cpu(z_p, &r_sel, &r_exp_out, r_spec);
                dot_loss(&out, &r_dy)
            });
        assert!(max_abs_diff(&dz, &router_logits_grad_num) < GRAD_CHECK_MAX_ABS_TOLERANCE);
    }
}

#[test]
fn test_wave2_gqa_mla_kda_conv_and_router_gradient_checks() {
    check_gqa_backward();
    check_mla_backward();
    check_kda_chunk_backward();
    check_short_conv1d_backward();
    check_router_topk_backward();
}
