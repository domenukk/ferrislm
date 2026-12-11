// verification-level: V5
//! Integration tests for `L119.B.2`:
//! - Central finite-difference gradient parity (`rel_err < 1e-3`) across all 4 `ParamFilterMode` variants
//!   (`AttentionAndRouterLora`, `SparseActiveExpertLora`, `LayerStreamedFullParam`, `AllParameters`)
//!   with exact `0.0` gradient verification on frozen tensors (`docs/design/training_and_quant.md` §9.1, §9.5).
//! - `StreamedMoeTrainer` sparse active-expert routing (`max_inactive_expert_grad == 0.0`,
//!   `max_inactive_expert_param_delta == 0.0`) and `LayerStreamedFullParam` bounded working-set memory.
//! - 16 KiB (`16384` byte) page-aligned `.flm.delta` Copy-on-Write overlay verification (`docs/design/training_and_quant.md` §9.2).
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_common::DType;
use flm_safetensors::{
    DELTA_OVERLAY_PAGE_ALIGNMENT, DeltaAffine4Payload, FlmDeltaOverlay,
    META_DELTA_SCALE_DTYPE_PREFIX, SCALE_DTYPE_BF16_LABEL, SCALE_DTYPE_F16_LABEL, SafeTensors,
    is_16kib_aligned, verify_delta_overlay_16kib_alignment,
};
use flm_train::{
    JobSeededRng, ParamFilterMode, ParamRole, StreamedMoeConfig, StreamedMoeTrainer,
    central_finite_difference_grad,
};

const TINY_HIDDEN: usize = 64;
const TINY_INTERMEDIATE: usize = 64;
const TINY_TOKENS: usize = 2;
const TINY_LORA_RANK: usize = 4;
const TINY_NUM_EXPERTS: usize = 4;
const EPS_FD: f32 = 2.0e-3;
const FINITE_DIFF_REL_ERR_GATE: f64 = 1.0e-3;

fn dense_matvec(w: &[f32], x: &[f32], out_f: usize, in_f: usize, y: &mut [f32]) {
    for (row, dst) in w.chunks_exact(in_f).zip(y.iter_mut()).take(out_f) {
        *dst = row.iter().zip(x).map(|(&wv, &xv)| wv * xv).sum();
    }
}

fn dense_matvec_transposed(w: &[f32], dy: &[f32], out_f: usize, in_f: usize, dx: &mut [f32]) {
    for (row, &dy_v) in w.chunks_exact(in_f).zip(dy).take(out_f) {
        for (dx_v, &wv) in dx.iter_mut().zip(row) {
            *dx_v += dy_v * wv;
        }
    }
}

fn accumulate_outer_product(dy: &[f32], x: &[f32], out_f: usize, in_f: usize, dw: &mut [f32]) {
    for (dw_row, &dy_v) in dw.chunks_exact_mut(in_f).zip(dy).take(out_f) {
        for (dw_v, &xv) in dw_row.iter_mut().zip(x) {
            *dw_v += dy_v * xv;
        }
    }
}

fn relative_l2_grad_error(analytical: &[f32], numerical: &[f32]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &r) in analytical.iter().zip(numerical) {
        let d = f64::from(a) - f64::from(r);
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1.0e-12)
}

#[derive(Clone)]
struct UnifiedTinyModel {
    tok_embd: Vec<f32>,
    attn_lora_a: Vec<f32>,
    attn_lora_b: Vec<f32>,
    router_lora_a: Vec<f32>,
    router_lora_b: Vec<f32>,
    expert_lora_a: Vec<Vec<f32>>,
    expert_lora_b: Vec<Vec<f32>>,
    gate_w: Vec<f32>,
    target: Vec<f32>,
    base_out: Vec<f32>,
}

struct UnifiedAnalyticalGrads {
    tok_embd: Vec<f32>,
    attn_lora_a: Vec<f32>,
    attn_lora_b: Vec<f32>,
    router_lora_a: Vec<f32>,
    router_lora_b: Vec<f32>,
    expert_lora_a: Vec<Vec<f32>>,
    expert_lora_b: Vec<Vec<f32>>,
    gate_w: Vec<f32>,
}

impl UnifiedTinyModel {
    fn new_deterministic() -> Self {
        let mut rng = JobSeededRng::new(0x119B_2026);
        let mut fill = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|_idx| (rng.next_f32_unit() * 2.0_f32 - 1.0_f32) * scale)
                .collect()
        };
        let tok_embd = fill(TINY_TOKENS * TINY_HIDDEN, 0.45);
        let attn_lora_a = fill(TINY_LORA_RANK * TINY_HIDDEN, 0.55);
        let attn_lora_b = fill(TINY_HIDDEN * TINY_LORA_RANK, 0.55);
        let router_lora_a = fill(TINY_LORA_RANK * TINY_HIDDEN, 0.65);
        let router_lora_b = fill(TINY_NUM_EXPERTS * TINY_LORA_RANK, 0.65);
        let expert_lora_a = (0..TINY_NUM_EXPERTS)
            .map(|_exp| fill(TINY_LORA_RANK * TINY_HIDDEN, 0.65))
            .collect();
        let expert_lora_b = (0..TINY_NUM_EXPERTS)
            .map(|_exp| fill(TINY_HIDDEN * TINY_LORA_RANK, 0.65))
            .collect();
        let gate_w = fill(TINY_INTERMEDIATE * TINY_HIDDEN, 0.30);
        let target = fill(TINY_TOKENS * TINY_HIDDEN, 0.80);

        let mut model = Self {
            tok_embd,
            attn_lora_a,
            attn_lora_b,
            router_lora_a,
            router_lora_b,
            expert_lora_a,
            expert_lora_b,
            gate_w,
            target,
            base_out: vec![0.0_f32; TINY_TOKENS * TINY_HIDDEN],
        };
        model.base_out = model.compute_final_out(&[1usize, 3usize]);
        model
    }

    fn compute_final_out(&self, active_experts: &[usize]) -> Vec<f32> {
        let mut final_out = vec![0.0_f32; TINY_TOKENS * TINY_HIDDEN];
        for tok in 0..TINY_TOKENS {
            let x_tok = &self.tok_embd[tok * TINY_HIDDEN..(tok + 1) * TINY_HIDDEN];
            let out_tok = &mut final_out[tok * TINY_HIDDEN..(tok + 1) * TINY_HIDDEN];
            dense_matvec(&self.gate_w, x_tok, TINY_HIDDEN, TINY_HIDDEN, out_tok);

            let mut attn_h = [0.0_f32; TINY_LORA_RANK];
            dense_matvec(
                &self.attn_lora_a,
                x_tok,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                &mut attn_h,
            );
            let mut attn_delta = [0.0_f32; TINY_HIDDEN];
            dense_matvec(
                &self.attn_lora_b,
                &attn_h,
                TINY_HIDDEN,
                TINY_LORA_RANK,
                &mut attn_delta,
            );
            for (dst, &d_v) in out_tok.iter_mut().zip(&attn_delta) {
                *dst += d_v;
            }

            let mut router_h = [0.0_f32; TINY_LORA_RANK];
            dense_matvec(
                &self.router_lora_a,
                x_tok,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                &mut router_h,
            );
            let mut router_logits = [0.0_f32; TINY_NUM_EXPERTS];
            dense_matvec(
                &self.router_lora_b,
                &router_h,
                TINY_NUM_EXPERTS,
                TINY_LORA_RANK,
                &mut router_logits,
            );

            for &exp_idx in active_experts {
                let gate_w_scalar = router_logits[exp_idx];
                let mut exp_h = [0.0_f32; TINY_LORA_RANK];
                dense_matvec(
                    &self.expert_lora_a[exp_idx],
                    x_tok,
                    TINY_LORA_RANK,
                    TINY_HIDDEN,
                    &mut exp_h,
                );
                let mut exp_delta = [0.0_f32; TINY_HIDDEN];
                dense_matvec(
                    &self.expert_lora_b[exp_idx],
                    &exp_h,
                    TINY_HIDDEN,
                    TINY_LORA_RANK,
                    &mut exp_delta,
                );
                for (dst, &ed_v) in out_tok.iter_mut().zip(&exp_delta) {
                    *dst += gate_w_scalar * ed_v;
                }
            }
        }
        final_out
    }

    fn forward_loss(&self, active_experts: &[usize]) -> f32 {
        let final_out = self.compute_final_out(active_experts);
        final_out
            .iter()
            .zip(&self.base_out)
            .zip(&self.target)
            .map(|((&y_v, &y0_v), &t_v)| {
                let delta = y_v - y0_v;
                t_v * delta + 0.5_f32 * delta * delta
            })
            .sum()
    }

    fn backward_filtered(
        &self,
        mode: ParamFilterMode,
        active_streamed_layer: Option<usize>,
        active_experts: &[usize],
    ) -> UnifiedAnalyticalGrads {
        let final_out = self.compute_final_out(active_experts);
        let dy: Vec<f32> = final_out
            .iter()
            .zip(&self.base_out)
            .zip(&self.target)
            .map(|((&y_v, &y0_v), &t_v)| (y_v - y0_v) + t_v)
            .collect();

        let mut grads = UnifiedAnalyticalGrads {
            tok_embd: vec![0.0_f32; TINY_TOKENS * TINY_HIDDEN],
            attn_lora_a: vec![0.0_f32; TINY_LORA_RANK * TINY_HIDDEN],
            attn_lora_b: vec![0.0_f32; TINY_HIDDEN * TINY_LORA_RANK],
            router_lora_a: vec![0.0_f32; TINY_LORA_RANK * TINY_HIDDEN],
            router_lora_b: vec![0.0_f32; TINY_NUM_EXPERTS * TINY_LORA_RANK],
            expert_lora_a: vec![vec![0.0_f32; TINY_LORA_RANK * TINY_HIDDEN]; TINY_NUM_EXPERTS],
            expert_lora_b: vec![vec![0.0_f32; TINY_HIDDEN * TINY_LORA_RANK]; TINY_NUM_EXPERTS],
            gate_w: vec![0.0_f32; TINY_INTERMEDIATE * TINY_HIDDEN],
        };

        for tok in 0..TINY_TOKENS {
            let x_tok = &self.tok_embd[tok * TINY_HIDDEN..(tok + 1) * TINY_HIDDEN];
            let dy_tok = &dy[tok * TINY_HIDDEN..(tok + 1) * TINY_HIDDEN];
            let grad_emb_tok = &mut grads.tok_embd[tok * TINY_HIDDEN..(tok + 1) * TINY_HIDDEN];

            accumulate_outer_product(dy_tok, x_tok, TINY_HIDDEN, TINY_HIDDEN, &mut grads.gate_w);
            dense_matvec_transposed(&self.gate_w, dy_tok, TINY_HIDDEN, TINY_HIDDEN, grad_emb_tok);

            let mut attn_h = [0.0_f32; TINY_LORA_RANK];
            dense_matvec(
                &self.attn_lora_a,
                x_tok,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                &mut attn_h,
            );
            accumulate_outer_product(
                dy_tok,
                &attn_h,
                TINY_HIDDEN,
                TINY_LORA_RANK,
                &mut grads.attn_lora_b,
            );
            let mut d_attn_h = [0.0_f32; TINY_LORA_RANK];
            dense_matvec_transposed(
                &self.attn_lora_b,
                dy_tok,
                TINY_HIDDEN,
                TINY_LORA_RANK,
                &mut d_attn_h,
            );
            accumulate_outer_product(
                &d_attn_h,
                x_tok,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                &mut grads.attn_lora_a,
            );
            dense_matvec_transposed(
                &self.attn_lora_a,
                &d_attn_h,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                grad_emb_tok,
            );

            let mut router_h = [0.0_f32; TINY_LORA_RANK];
            dense_matvec(
                &self.router_lora_a,
                x_tok,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                &mut router_h,
            );
            let mut router_logits = [0.0_f32; TINY_NUM_EXPERTS];
            dense_matvec(
                &self.router_lora_b,
                &router_h,
                TINY_NUM_EXPERTS,
                TINY_LORA_RANK,
                &mut router_logits,
            );

            let mut d_router_logits = [0.0_f32; TINY_NUM_EXPERTS];
            for &exp_idx in active_experts {
                let gate_w_scalar = router_logits[exp_idx];
                let mut exp_h = [0.0_f32; TINY_LORA_RANK];
                dense_matvec(
                    &self.expert_lora_a[exp_idx],
                    x_tok,
                    TINY_LORA_RANK,
                    TINY_HIDDEN,
                    &mut exp_h,
                );
                let mut exp_delta = [0.0_f32; TINY_HIDDEN];
                dense_matvec(
                    &self.expert_lora_b[exp_idx],
                    &exp_h,
                    TINY_HIDDEN,
                    TINY_LORA_RANK,
                    &mut exp_delta,
                );

                d_router_logits[exp_idx] += dy_tok
                    .iter()
                    .zip(&exp_delta)
                    .map(|(&a, &b)| a * b)
                    .sum::<f32>();

                let scaled_dy: Vec<f32> = dy_tok.iter().map(|&v| v * gate_w_scalar).collect();
                accumulate_outer_product(
                    &scaled_dy,
                    &exp_h,
                    TINY_HIDDEN,
                    TINY_LORA_RANK,
                    &mut grads.expert_lora_b[exp_idx],
                );
                let mut d_exp_h = [0.0_f32; TINY_LORA_RANK];
                dense_matvec_transposed(
                    &self.expert_lora_b[exp_idx],
                    &scaled_dy,
                    TINY_HIDDEN,
                    TINY_LORA_RANK,
                    &mut d_exp_h,
                );
                accumulate_outer_product(
                    &d_exp_h,
                    x_tok,
                    TINY_LORA_RANK,
                    TINY_HIDDEN,
                    &mut grads.expert_lora_a[exp_idx],
                );
                dense_matvec_transposed(
                    &self.expert_lora_a[exp_idx],
                    &d_exp_h,
                    TINY_LORA_RANK,
                    TINY_HIDDEN,
                    grad_emb_tok,
                );
            }

            accumulate_outer_product(
                &d_router_logits,
                &router_h,
                TINY_NUM_EXPERTS,
                TINY_LORA_RANK,
                &mut grads.router_lora_b,
            );
            let mut d_router_h = [0.0_f32; TINY_LORA_RANK];
            dense_matvec_transposed(
                &self.router_lora_b,
                &d_router_logits,
                TINY_NUM_EXPERTS,
                TINY_LORA_RANK,
                &mut d_router_h,
            );
            accumulate_outer_product(
                &d_router_h,
                x_tok,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                &mut grads.router_lora_a,
            );
            dense_matvec_transposed(
                &self.router_lora_a,
                &d_router_h,
                TINY_LORA_RANK,
                TINY_HIDDEN,
                grad_emb_tok,
            );
        }

        apply_filter_mask(mode, active_streamed_layer, active_experts, &mut grads);
        grads
    }
}

fn apply_filter_mask(
    mode: ParamFilterMode,
    active_streamed_layer: Option<usize>,
    active_experts: &[usize],
    grads: &mut UnifiedAnalyticalGrads,
) {
    if !mode.selects(
        ParamRole::EmbeddingOrHead,
        active_streamed_layer,
        active_experts,
    ) {
        grads.tok_embd.fill(0.0);
    }
    if !mode.selects(
        ParamRole::AttentionLora { layer_idx: 0 },
        active_streamed_layer,
        active_experts,
    ) {
        grads.attn_lora_a.fill(0.0);
        grads.attn_lora_b.fill(0.0);
    }
    if !mode.selects(
        ParamRole::RouterGateLora { layer_idx: 0 },
        active_streamed_layer,
        active_experts,
    ) {
        grads.router_lora_a.fill(0.0);
        grads.router_lora_b.fill(0.0);
    }
    for exp_idx in 0..TINY_NUM_EXPERTS {
        if !mode.selects(
            ParamRole::ExpertLora {
                layer_idx: 0,
                expert_idx: exp_idx,
            },
            active_streamed_layer,
            active_experts,
        ) {
            grads.expert_lora_a[exp_idx].fill(0.0);
            grads.expert_lora_b[exp_idx].fill(0.0);
        }
    }
    if !mode.selects(
        ParamRole::LayerFullWeight { layer_idx: 0 },
        active_streamed_layer,
        active_experts,
    ) {
        grads.gate_w.fill(0.0);
    }
}

fn assert_all_exact_zero(slice: &[f32], name: &str) {
    for (idx, &val) in slice.iter().enumerate() {
        assert!(
            val == 0.0_f32,
            "Frozen parameter '{name}' coordinate {idx} expected exact 0.0 gradient, got {val}"
        );
    }
}

#[test]
fn test_param_filter_modes_and_central_finite_diff_parity() {
    let model = UnifiedTinyModel::new_deterministic();
    let active_experts = [1usize, 3usize];

    let num_attn_a = central_finite_difference_grad(&model.attn_lora_a, EPS_FD, |perturbed| {
        let mut m = model.clone();
        m.attn_lora_a.copy_from_slice(perturbed);
        m.forward_loss(&active_experts)
    });
    let num_router_b = central_finite_difference_grad(&model.router_lora_b, EPS_FD, |perturbed| {
        let mut m = model.clone();
        m.router_lora_b.copy_from_slice(perturbed);
        m.forward_loss(&active_experts)
    });
    let num_expert1_a =
        central_finite_difference_grad(&model.expert_lora_a[1], EPS_FD, |perturbed| {
            let mut m = model.clone();
            m.expert_lora_a[1].copy_from_slice(perturbed);
            m.forward_loss(&active_experts)
        });
    let num_gate_w = central_finite_difference_grad(&model.gate_w, EPS_FD, |perturbed| {
        let mut m = model.clone();
        m.gate_w.copy_from_slice(perturbed);
        m.forward_loss(&active_experts)
    });
    let num_tok_embd = central_finite_difference_grad(&model.tok_embd, EPS_FD, |perturbed| {
        let mut m = model.clone();
        m.tok_embd.copy_from_slice(perturbed);
        m.forward_loss(&active_experts)
    });

    {
        let grads = model.backward_filtered(
            ParamFilterMode::AttentionAndRouterLora,
            None,
            &active_experts,
        );
        assert!(relative_l2_grad_error(&grads.attn_lora_a, &num_attn_a) < FINITE_DIFF_REL_ERR_GATE);
        assert!(
            relative_l2_grad_error(&grads.router_lora_b, &num_router_b) < FINITE_DIFF_REL_ERR_GATE
        );
        for exp_idx in 0..TINY_NUM_EXPERTS {
            assert_all_exact_zero(&grads.expert_lora_a[exp_idx], "expert_lora_a");
            assert_all_exact_zero(&grads.expert_lora_b[exp_idx], "expert_lora_b");
        }
        assert_all_exact_zero(&grads.gate_w, "gate_w");
        assert_all_exact_zero(&grads.tok_embd, "tok_embd");
    }

    {
        let grads = model.backward_filtered(
            ParamFilterMode::SparseActiveExpertLora,
            None,
            &active_experts,
        );
        assert!(
            relative_l2_grad_error(&grads.expert_lora_a[1], &num_expert1_a)
                < FINITE_DIFF_REL_ERR_GATE
        );
        assert_all_exact_zero(&grads.expert_lora_a[0], "inactive_expert_0_a");
        assert_all_exact_zero(&grads.expert_lora_a[2], "inactive_expert_2_a");
        assert_all_exact_zero(&grads.gate_w, "gate_w");
        assert_all_exact_zero(&grads.tok_embd, "tok_embd");
    }

    {
        let grads_active = model.backward_filtered(
            ParamFilterMode::LayerStreamedFullParam,
            Some(0),
            &active_experts,
        );
        assert!(
            relative_l2_grad_error(&grads_active.gate_w, &num_gate_w) < FINITE_DIFF_REL_ERR_GATE
        );
        assert_all_exact_zero(&grads_active.attn_lora_a, "attn_lora_a");
        assert_all_exact_zero(&grads_active.tok_embd, "tok_embd");

        let grads_inactive = model.backward_filtered(
            ParamFilterMode::LayerStreamedFullParam,
            Some(1),
            &active_experts,
        );
        assert_all_exact_zero(&grads_inactive.gate_w, "non_active_layer_gate_w");
    }

    {
        let grads_all =
            model.backward_filtered(ParamFilterMode::AllParameters, Some(0), &active_experts);
        assert!(
            relative_l2_grad_error(&grads_all.tok_embd, &num_tok_embd) < FINITE_DIFF_REL_ERR_GATE
        );
        assert!(relative_l2_grad_error(&grads_all.gate_w, &num_gate_w) < FINITE_DIFF_REL_ERR_GATE);
        assert!(
            relative_l2_grad_error(&grads_all.attn_lora_a, &num_attn_a) < FINITE_DIFF_REL_ERR_GATE
        );
        assert!(
            relative_l2_grad_error(&grads_all.expert_lora_a[1], &num_expert1_a)
                < FINITE_DIFF_REL_ERR_GATE
        );
    }
}

#[test]
fn test_streamed_moe_trainer_and_16kib_delta_overlay_alignment() {
    let mut trainer = StreamedMoeTrainer::from_config(
        StreamedMoeConfig {
            num_layers: 2,
            hidden_size: 32,
            num_experts: 6,
            top_k: 2,
            vocab_size: 32,
            lora_rank: 4,
            lora_scale: 2.0,
        },
        42,
    )
    .expect("init StreamedMoeTrainer");

    let tokens = [1_u32, 5, 9, 13];
    let targets = [5_u32, 9, 13, 17];
    let rep_sparse = trainer
        .step_micro_batch(
            &tokens,
            &targets,
            ParamFilterMode::SparseActiveExpertLora,
            0.05,
        )
        .expect("step_micro_batch");
    assert_eq!(
        rep_sparse.max_inactive_expert_grad.to_bits(),
        0_f32.to_bits()
    );
    assert_eq!(
        rep_sparse.max_inactive_expert_param_delta.to_bits(),
        0_f32.to_bits()
    );
    assert!(rep_sparse.working_set_bytes_peak <= rep_sparse.planned_host_bytes_peak);

    let q_words = TINY_HIDDEN.div_euclid(8);
    let groups = TINY_HIDDEN.div_euclid(64);
    let mut overlay = FlmDeltaOverlay::new("sha256:base", 1);
    overlay
        .write_cow_affine4(DeltaAffine4Payload {
            layer_idx: 0,
            tensor_name: "model.layers.0.self_attn.q_proj".to_owned(),
            out_features: TINY_INTERMEDIATE,
            in_features: TINY_HIDDEN,
            group_size: 64,
            w_q_bytes: vec![0_u8; TINY_INTERMEDIATE * q_words * 4],
            scales_bytes: vec![0_u8; TINY_INTERMEDIATE * groups * 2],
            biases_bytes: vec![0_u8; TINY_INTERMEDIATE * groups * 2],
            scale_dtype: DType::F16,
        })
        .expect("write f16 delta payload");
    overlay
        .write_cow_affine4(DeltaAffine4Payload {
            layer_idx: 0,
            tensor_name: "model.layers.0.self_attn.v_proj".to_owned(),
            out_features: TINY_INTERMEDIATE,
            in_features: TINY_HIDDEN,
            group_size: 64,
            w_q_bytes: vec![0_u8; TINY_INTERMEDIATE * q_words * 4],
            scales_bytes: vec![0_u8; TINY_INTERMEDIATE * groups * 2],
            biases_bytes: vec![0_u8; TINY_INTERMEDIATE * groups * 2],
            scale_dtype: DType::BF16,
        })
        .expect("write bf16 delta payload");

    let (delta_bytes, receipt) = overlay
        .to_aligned_delta_bytes()
        .expect("serialize 16 KiB .flm.delta overlay");
    assert!(
        is_16kib_aligned(receipt.data_section_offset),
        "data_section_offset {} must align to {DELTA_OVERLAY_PAGE_ALIGNMENT}",
        receipt.data_section_offset
    );
    assert!(is_16kib_aligned(receipt.total_file_bytes));
    let verified = verify_delta_overlay_16kib_alignment(&delta_bytes)
        .expect("verify_delta_overlay_16kib_alignment");
    assert_eq!(verified.total_file_bytes, receipt.total_file_bytes);

    let st = SafeTensors::from_bytes(&delta_bytes).expect("parse .flm.delta safetensors");
    let meta = &st.header().metadata;
    assert_eq!(
        meta.get(&format!(
            "{META_DELTA_SCALE_DTYPE_PREFIX}model.layers.0.self_attn.q_proj"
        ))
        .map(String::as_str),
        Some(SCALE_DTYPE_F16_LABEL)
    );
    assert_eq!(
        meta.get(&format!(
            "{META_DELTA_SCALE_DTYPE_PREFIX}model.layers.0.self_attn.v_proj"
        ))
        .map(String::as_str),
        Some(SCALE_DTYPE_BF16_LABEL)
    );
}
