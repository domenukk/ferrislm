//! Sequence-level causal multi-head attention + `RoPE` + `RMSNorm` + `SwiGLU` / `MoE` forward
//! and [`Tape`]-driven backward execution for `pretrain` (`L179.D`).

use flm_common::LayerIdx;
use flm_model::ArenaPolicy;
use flm_ops::kernels::{
    backward::{
        GqaBackwardSpec, RopeBackwardSpec, RouterTopkBackwardSpec, RouterTopkMode,
        attention_gqa_backward_cpu, attention_gqa_forward_causal_cpu, rmsnorm_backward_cpu,
        rope_backward_cpu, router_topk_backward_cpu, router_topk_forward_cpu, swiglu_backward_cpu,
    },
    elementwise::{add_cpu, swiglu_cpu},
    norm::rmsnorm_cpu,
    rope::{ROTARY_DIM, RopeLayout, compute_inv_freq_standard, rope_cpu_with_freqs},
};

use super::model::{PretrainLayer, PretrainModelState};
use crate::{
    distil::{TrainableLinear, embedding_backward},
    finetune::JobError,
    ops::Op,
    saved::SavedTensors,
    tape::{BackwardExecutionReport, Tape},
    trainer::usize_to_f32_bounded,
};

pub(crate) const PRETRAIN_RMS_EPS: f32 = 1.0e-5;
const PRETRAIN_ROPE_THETA: f32 = 10_000.0;
const PRETRAIN_PROB_FLOOR: f32 = 1.0e-12;
const MOE_SHARED_AND_ROUTED_SCALE: f32 = 0.5;
const SOFTMAX_DENOM_EPS: f32 = 1.0e-20;
const SOFTMAX_MAX_SEED: f32 = -1.0e30;
const MIN_RETAINED_ARENA_BYTES: u64 = 65_536;
const BYTES_PER_F32: u64 = 4;
const ARENA_HEADROOM_FACTOR: u64 = 4;

fn add_assign(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn rmsnorm_rows(x: &[f32], w: &[f32], h: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    for (xt, nt) in x.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
        rmsnorm_cpu(xt, w, PRETRAIN_RMS_EPS, nt);
    }
    out
}

pub(crate) fn forward_linear_rows(lin: &TrainableLinear, x: &[f32], seq_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len * lin.out_features];
    for (xr, yr) in x
        .chunks_exact(lin.in_features)
        .zip(out.chunks_exact_mut(lin.out_features))
    {
        lin.forward(xr, yr);
    }
    out
}

fn backward_linear_rows(
    lin: &mut TrainableLinear,
    x: &[f32],
    dy: &[f32],
    seq_len: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0_f32; seq_len * lin.in_features];
    let mut dx_row = vec![0.0_f32; lin.in_features];
    for ((xr, dyr), dxr) in x
        .chunks_exact(lin.in_features)
        .zip(dy.chunks_exact(lin.out_features))
        .zip(dx.chunks_exact_mut(lin.in_features))
    {
        lin.backward(xr, dyr, &mut dx_row);
        dxr.copy_from_slice(&dx_row);
    }
    dx
}

fn apply_causal_rope(buf: &mut [f32], seq_len: usize, num_heads: usize, head_dim: usize) {
    let rdim = ROTARY_DIM.min(head_dim) & !1;
    if rdim == 0 {
        return;
    }
    let freqs = compute_inv_freq_standard(rdim, f64::from(PRETRAIN_ROPE_THETA));
    let row_len = num_heads * head_dim;
    for (pos, row) in buf.chunks_exact_mut(row_len).enumerate().take(seq_len) {
        rope_cpu_with_freqs(
            row,
            1,
            num_heads,
            head_dim,
            pos,
            RopeLayout::Interleaved,
            Some(&freqs),
        );
    }
}

fn validate_token_slice(tokens: &[u32], vocab_size: usize, context: &str) -> Result<(), JobError> {
    for (pos, &tok) in tokens.iter().enumerate() {
        let idx = tok as usize;
        if idx >= vocab_size {
            return Err(JobError::Dataset(format!(
                "{context}: token_id {tok} at position {pos} out of bounds for vocab_size {vocab_size}"
            )));
        }
    }
    Ok(())
}

struct MoeTokenExpertActs {
    eg: Vec<f32>,
    eu: Vec<f32>,
    esw: Vec<f32>,
}

struct LayerStepActs {
    qr: Vec<f32>,
    kr: Vec<f32>,
    v_val: Vec<f32>,
    ao: Vec<f32>,
    hm: Vec<f32>,
    xn1: Vec<f32>,
    xn2: Vec<f32>,
    dense_g: Vec<f32>,
    dense_u: Vec<f32>,
    dense_sw: Vec<f32>,
    router_logits: Vec<f32>,
    selected_indices: Vec<u32>,
    expert_outputs: Vec<f32>,
    expert_acts: Vec<MoeTokenExpertActs>,
    x_out: Vec<f32>,
}

fn select_topk_u32(logits_row: &[f32], top_k: usize) -> Vec<u32> {
    let mut ranked: Vec<(usize, f32)> = logits_row.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(top_k)
        .filter_map(|(idx, _)| match u32::try_from(idx) {
            Ok(v) => Some(v),
            Err(err) => {
                tracing::trace!(%err, "expert index overflow");
                None
            }
        })
        .collect()
}

fn router_softmax_weights(logits_row: &[f32], sel: &[u32], scale: f32) -> Vec<f32> {
    let sel_l: Vec<f32> = sel
        .iter()
        .map(|&i| logits_row.get(i as usize).copied().unwrap_or(0.0))
        .collect();
    let max_l = sel_l.iter().copied().fold(SOFTMAX_MAX_SEED, f32::max);
    let mut probs: Vec<f32> = sel_l.iter().map(|&l| (l - max_l).exp()).collect();
    let sum_e: f32 = probs.iter().sum();
    let inv = scale / (sum_e + SOFTMAX_DENOM_EPS);
    for p in &mut probs {
        *p *= inv;
    }
    probs
}

fn forward_pretrain_layer_seq(
    layer: &PretrainLayer,
    x_in: &[f32],
    (seq_len, h, num_heads, is_moe, num_experts, top_k): (usize, usize, usize, bool, usize, usize),
    mut expert_counts: Option<&mut [usize]>,
) -> LayerStepActs {
    let head_dim = h.div_euclid(num_heads);
    let xn1 = rmsnorm_rows(x_in, &layer.input_layernorm, h);
    let mut qr = forward_linear_rows(&layer.q_proj, &xn1, seq_len);
    let mut kr = forward_linear_rows(&layer.k_proj, &xn1, seq_len);
    let v_val = forward_linear_rows(&layer.v_proj, &xn1, seq_len);
    apply_causal_rope(&mut qr, seq_len, num_heads, head_dim);
    apply_causal_rope(&mut kr, seq_len, num_heads, head_dim);
    let gqa_spec = GqaBackwardSpec {
        seq_len,
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        scale: 1.0_f32 / usize_to_f32_bounded(head_dim).max(1.0).sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    };
    let ao = attention_gqa_forward_causal_cpu(&qr, &kr, &v_val, gqa_spec);
    let o_out = forward_linear_rows(&layer.o_proj, &ao, seq_len);
    let mut hm = vec![0.0_f32; seq_len * h];
    add_cpu(x_in, &o_out, &mut hm);

    let xn2 = rmsnorm_rows(&hm, &layer.post_attention_layernorm, h);
    let dense_g = forward_linear_rows(&layer.gate_proj, &xn2, seq_len);
    let dense_u = forward_linear_rows(&layer.up_proj, &xn2, seq_len);
    let mut dense_sw = vec![0.0_f32; seq_len * h];
    swiglu_cpu(&dense_g, &dense_u, &mut dense_sw);
    let dense_out = forward_linear_rows(&layer.down_proj, &dense_sw, seq_len);

    let (mut ffn_out, mut router_logits, mut selected_indices, mut expert_outputs, mut expert_acts) = (
        vec![0.0_f32; seq_len * h],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    if is_moe && num_experts > 0 && top_k > 0 {
        router_logits = forward_linear_rows(&layer.router_gate, &xn2, seq_len);
        selected_indices = Vec::with_capacity(seq_len * top_k);
        expert_outputs = Vec::with_capacity(seq_len * top_k * h);
        expert_acts = Vec::with_capacity(seq_len * top_k);
        for (x_tok, lrow) in xn2
            .chunks_exact(h)
            .zip(router_logits.chunks_exact(num_experts))
        {
            let sel = select_topk_u32(lrow, top_k);
            for &exp_u32 in &sel {
                let e_idx = exp_u32 as usize;
                if let Some(ref mut cnts) = expert_counts
                    && let Some(c) = cnts.get_mut(e_idx)
                {
                    *c += 1;
                }
                if let Some(exp) = layer.experts.get(e_idx) {
                    let eg = forward_linear_rows(&exp.gate, x_tok, 1);
                    let eu = forward_linear_rows(&exp.up, x_tok, 1);
                    let mut esw = vec![0.0_f32; h];
                    swiglu_cpu(&eg, &eu, &mut esw);
                    let e_out = forward_linear_rows(&exp.down, &esw, 1);
                    expert_outputs.extend_from_slice(&e_out);
                    expert_acts.push(MoeTokenExpertActs { eg, eu, esw });
                }
            }
            selected_indices.extend_from_slice(&sel);
        }
        let r_spec = RouterTopkBackwardSpec {
            seq_len,
            num_experts,
            top_k,
            hidden_dim: h,
            routed_scaling: MOE_SHARED_AND_ROUTED_SCALE,
            mode: RouterTopkMode::NormalizedSoftmax,
        };
        let routed_out =
            router_topk_forward_cpu(&router_logits, &selected_indices, &expert_outputs, r_spec);
        for ((dst, &dv), &rv) in ffn_out.iter_mut().zip(&dense_out).zip(&routed_out) {
            *dst = MOE_SHARED_AND_ROUTED_SCALE * dv + rv;
        }
    } else {
        ffn_out.copy_from_slice(&dense_out);
    }
    let mut x_out = vec![0.0_f32; seq_len * h];
    add_cpu(&hm, &ffn_out, &mut x_out);
    LayerStepActs {
        qr,
        kr,
        v_val,
        ao,
        hm,
        xn1,
        xn2,
        dense_g,
        dense_u,
        dense_sw,
        router_logits,
        selected_indices,
        expert_outputs,
        expert_acts,
        x_out,
    }
}

fn backward_pretrain_layer_seq(
    layer: &mut PretrainLayer,
    x_in: &[f32],
    dh_out: &[f32],
    (seq_len, h, num_heads, is_moe, num_experts, top_k): (usize, usize, usize, bool, usize, usize),
) -> Result<Vec<f32>, JobError> {
    let head_dim = h.div_euclid(num_heads);
    let rdim = ROTARY_DIM.min(head_dim) & !1;
    let acts = forward_pretrain_layer_seq(
        layer,
        x_in,
        (seq_len, h, num_heads, is_moe, num_experts, top_k),
        None,
    );

    let dense_dy: Vec<f32> = if is_moe && num_experts > 0 && top_k > 0 {
        dh_out
            .iter()
            .map(|&d| MOE_SHARED_AND_ROUTED_SCALE * d)
            .collect()
    } else {
        dh_out.to_vec()
    };
    let d_sw = backward_linear_rows(&mut layer.down_proj, &acts.dense_sw, &dense_dy, seq_len);
    let (dg, du) = swiglu_backward_cpu(&acts.dense_g, &acts.dense_u, &d_sw)
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    let mut dx2 = backward_linear_rows(&mut layer.gate_proj, &acts.xn2, &dg, seq_len);
    add_assign(
        &mut dx2,
        &backward_linear_rows(&mut layer.up_proj, &acts.xn2, &du, seq_len),
    );

    if is_moe && num_experts > 0 && top_k > 0 {
        let r_spec = RouterTopkBackwardSpec {
            seq_len,
            num_experts,
            top_k,
            hidden_dim: h,
            routed_scaling: MOE_SHARED_AND_ROUTED_SCALE,
            mode: RouterTopkMode::NormalizedSoftmax,
        };
        let d_rlogits = router_topk_backward_cpu(
            &acts.router_logits,
            &acts.selected_indices,
            &acts.expert_outputs,
            dh_out,
            r_spec,
        )
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        add_assign(
            &mut dx2,
            &backward_linear_rows(&mut layer.router_gate, &acts.xn2, &d_rlogits, seq_len),
        );
        for (tok_idx, (((x_tok, dy_tok), lrow), sel_tok)) in acts
            .xn2
            .chunks_exact(h)
            .zip(dh_out.chunks_exact(h))
            .zip(acts.router_logits.chunks_exact(num_experts))
            .zip(acts.selected_indices.chunks_exact(top_k))
            .enumerate()
        {
            let weights = router_softmax_weights(lrow, sel_tok, MOE_SHARED_AND_ROUTED_SCALE);
            let Some(dx2_tok) = dx2.get_mut(tok_idx * h..(tok_idx + 1) * h) else {
                continue;
            };
            for (slot_m, (&exp_u32, &w_m)) in sel_tok.iter().zip(&weights).enumerate() {
                let (Some(exp), Some(ea)) = (
                    layer.experts.get_mut(exp_u32 as usize),
                    acts.expert_acts.get(tok_idx * top_k + slot_m),
                ) else {
                    continue;
                };
                let dy_exp: Vec<f32> = dy_tok.iter().map(|&d| w_m * d).collect();
                let grad_exp_hidden = backward_linear_rows(&mut exp.down, &ea.esw, &dy_exp, 1);
                let (deg, deu) = swiglu_backward_cpu(&ea.eg, &ea.eu, &grad_exp_hidden)
                    .map_err(|e| JobError::Checkpoint(e.to_string()))?;
                add_assign(
                    dx2_tok,
                    &backward_linear_rows(&mut exp.gate, x_tok, &deg, 1),
                );
                add_assign(dx2_tok, &backward_linear_rows(&mut exp.up, x_tok, &deu, 1));
            }
        }
    }

    let (grad_post_norm_in, grad_post_norm_w) = rmsnorm_backward_cpu(
        &acts.hm,
        &layer.post_attention_layernorm,
        &dx2,
        seq_len,
        h,
        PRETRAIN_RMS_EPS,
    )
    .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    add_assign(&mut layer.grad_post_attention_layernorm, &grad_post_norm_w);
    let mut d_hm = dh_out.to_vec();
    add_assign(&mut d_hm, &grad_post_norm_in);

    let d_ao = backward_linear_rows(&mut layer.o_proj, &acts.ao, &d_hm, seq_len);
    let gqa_spec = GqaBackwardSpec {
        seq_len,
        num_q_heads: num_heads,
        num_kv_heads: num_heads,
        head_dim,
        scale: 1.0_f32 / usize_to_f32_bounded(head_dim).max(1.0).sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    };
    let gqa = attention_gqa_backward_cpu(&acts.qr, &acts.kr, &acts.v_val, &d_ao, gqa_spec)
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    let rope_spec = RopeBackwardSpec {
        total_tokens: seq_len,
        num_heads,
        head_dim,
        rotary_dim: rdim,
        theta: PRETRAIN_ROPE_THETA,
        layout: RopeLayout::Interleaved,
    };
    let dq = if rdim > 0 {
        rope_backward_cpu(&gqa.dq, 0, rope_spec).map_err(|e| JobError::Checkpoint(e.to_string()))?
    } else {
        gqa.dq
    };
    let dk = if rdim > 0 {
        rope_backward_cpu(&gqa.dk, 0, rope_spec).map_err(|e| JobError::Checkpoint(e.to_string()))?
    } else {
        gqa.dk
    };
    let mut dx1 = backward_linear_rows(&mut layer.q_proj, &acts.xn1, &dq, seq_len);
    add_assign(
        &mut dx1,
        &backward_linear_rows(&mut layer.k_proj, &acts.xn1, &dk, seq_len),
    );
    add_assign(
        &mut dx1,
        &backward_linear_rows(&mut layer.v_proj, &acts.xn1, &gqa.dv, seq_len),
    );
    let (mut dx_in, grad_in_norm_w) = rmsnorm_backward_cpu(
        x_in,
        &layer.input_layernorm,
        &dx1,
        seq_len,
        h,
        PRETRAIN_RMS_EPS,
    )
    .map_err(|e| JobError::Checkpoint(e.to_string()))?;
    add_assign(&mut layer.grad_input_layernorm, &grad_in_norm_w);
    add_assign(&mut dx_in, &d_hm);
    Ok(dx_in)
}

fn make_window_tape(num_layers: usize, seq_len: usize, h: usize) -> Result<Tape, JobError> {
    let retained_bytes_cap = ((num_layers + 2) as u64)
        .saturating_mul(seq_len as u64)
        .saturating_mul(h as u64)
        .saturating_mul(BYTES_PER_F32)
        .saturating_mul(ARENA_HEADROOM_FACTOR)
        .max(MIN_RETAINED_ARENA_BYTES);
    let saved = SavedTensors::from_policy(ArenaPolicy::TrainingRetained {
        num_layers: num_layers.max(1),
        seq_len: seq_len.max(1),
        micro_batch_size: 1,
        hidden_size: h,
        retained_bytes_cap,
    })
    .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
    Ok(Tape::new(saved, LayerIdx::new(0)))
}

impl PretrainModelState {
    /// Evaluate sequence-level causal logits (`[tokens.len(), vocab_size]`) across `tokens`,
    /// rejecting any out-of-vocabulary token ID loudly.
    ///
    /// # Errors
    /// Returns [`JobError`] if `tokens` is empty or contains any token ID `>= vocab_size`.
    pub fn forward_window_logits(&self, tokens: &[u32]) -> Result<Vec<f32>, JobError> {
        if tokens.is_empty() {
            return Err(JobError::Dataset(
                "pretrain forward_window_logits requires at least 1 token".to_owned(),
            ));
        }
        validate_token_slice(tokens, self.vocab_size, "pretrain forward")?;
        let (seq_len, h) = (tokens.len(), self.hidden_size);
        let mut cur_h = vec![0.0_f32; seq_len * h];
        for (dst, &tok) in cur_h.chunks_exact_mut(h).zip(tokens) {
            let idx = tok as usize;
            if let Some(emb) = self.embed_tokens.get(idx * h..(idx + 1) * h) {
                dst.copy_from_slice(emb);
            }
        }
        let geom = (
            seq_len,
            h,
            self.num_heads,
            self.arch.is_moe(),
            self.arch.num_experts(),
            self.arch.top_k_experts(),
        );
        for layer in &self.layers {
            cur_h = forward_pretrain_layer_seq(layer, &cur_h, geom, None).x_out;
        }
        let h_norm = rmsnorm_rows(&cur_h, &self.final_norm, h);
        Ok(forward_linear_rows(&self.lm_head, &h_norm, seq_len))
    }

    /// Execute genuine causal forward + [`Tape`] segment-recomputing backward over `window`
    /// (`inputs = &window[..S]`, `targets = &window[1..]`), scaling gradients by `loss_scale`.
    ///
    /// Returns `(sum_nll, backward_report)` where `sum_nll` is the unscaled negative log-likelihood sum
    /// over all `S = window.len() - 1` positions.
    ///
    /// # Errors
    /// Returns [`JobError`] if `window.len() < 2` or any token ID `>= vocab_size`.
    pub fn forward_and_backward_window(
        &mut self,
        window: &[u32],
        loss_scale: f32,
        mut expert_counts: Option<&mut [usize]>,
    ) -> Result<(f32, BackwardExecutionReport), JobError> {
        if window.len() < 2 {
            return Err(JobError::Dataset(
                "pretrain causal window requires at least 2 tokens".to_owned(),
            ));
        }
        validate_token_slice(window, self.vocab_size, "pretrain window")?;
        let seq_len = window.len() - 1;
        let (Some(inputs), Some(targets)) = (window.get(..seq_len), window.get(1..)) else {
            return Err(JobError::Dataset(
                "invalid pretrain window slice".to_owned(),
            ));
        };
        let (h, v, num_layers) = (self.hidden_size, self.vocab_size, self.layers.len());
        let head_dim = h.div_euclid(self.num_heads);
        let rotary_dim = ROTARY_DIM.min(head_dim) & !1;
        let mut tape = make_window_tape(num_layers, seq_len, h)?;

        let mut cur_h = vec![0.0_f32; seq_len * h];
        for (dst, &tok) in cur_h.chunks_exact_mut(h).zip(inputs) {
            let idx = tok as usize;
            if let Some(emb) = self.embed_tokens.get(idx * h..(idx + 1) * h) {
                dst.copy_from_slice(emb);
            }
        }
        tape.record_op(
            Op::Embedding {
                vocab_size: v,
                hidden_size: h,
            },
            Vec::new(),
        );
        let geom = (
            seq_len,
            h,
            self.num_heads,
            self.arch.is_moe(),
            self.arch.num_experts(),
            self.arch.top_k_experts(),
        );
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let layer_idx = LayerIdx::new(l_idx);
            tape.begin_layer_segment(layer_idx, &cur_h)
                .map_err(|e| JobError::Checkpoint(e.to_owned()))?;
            tape.record_op(
                Op::RmsNorm {
                    layer_idx,
                    eps: PRETRAIN_RMS_EPS,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::Rope {
                    rotary_dim,
                    theta: PRETRAIN_ROPE_THETA,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::AttentionGqa {
                    layer_idx,
                    num_q_heads: self.num_heads,
                    num_kv_heads: self.num_heads,
                    head_dim,
                },
                Vec::new(),
            );
            tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
            tape.record_op(
                Op::RmsNorm {
                    layer_idx,
                    eps: PRETRAIN_RMS_EPS,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::SwiGlu {
                    intermediate_size: h,
                },
                Vec::new(),
            );
            if self.arch.is_moe() {
                tape.record_op(
                    Op::RouterTopK {
                        layer_idx,
                        num_experts: self.arch.num_experts(),
                        top_k: self.arch.top_k_experts(),
                    },
                    Vec::new(),
                );
                tape.record_op(
                    Op::MoeGatherCombine {
                        layer_idx,
                        top_k: self.arch.top_k_experts(),
                    },
                    Vec::new(),
                );
            }
            tape.record_op(Op::ResidualAdd { layer_idx }, Vec::new());
            cur_h =
                forward_pretrain_layer_seq(layer, &cur_h, geom, expert_counts.as_deref_mut()).x_out;
            tape.end_layer_segment();
        }
        let fin_id = tape.saved_mut().save_auxiliary(cur_h.clone());
        tape.record_op(
            Op::RmsNorm {
                layer_idx: LayerIdx::new(num_layers),
                eps: PRETRAIN_RMS_EPS,
            },
            vec![fin_id],
        );
        tape.record_op(
            Op::ChunkedCrossEntropy {
                vocab_size: v,
                ignore_index: None,
            },
            Vec::new(),
        );

        let h_norm = rmsnorm_rows(&cur_h, &self.final_norm, h);
        let mut d_logits = forward_linear_rows(&self.lm_head, &h_norm, seq_len);
        let mut sum_nll = 0.0_f32;
        for (lrow, &tgt_u32) in d_logits.chunks_exact_mut(v).zip(targets) {
            let tgt = tgt_u32 as usize;
            let max_l = lrow.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_e = 0.0_f32;
            for lv in lrow.iter_mut() {
                *lv = (*lv - max_l).exp();
                sum_e += *lv;
            }
            let p_tgt = lrow.get(tgt).copied().unwrap_or(0.0) / sum_e;
            sum_nll += -p_tgt.max(PRETRAIN_PROB_FLOOR).ln();
            for (j, lv) in lrow.iter_mut().enumerate() {
                *lv = (*lv / sum_e - if j == tgt { 1.0_f32 } else { 0.0_f32 }) * loss_scale;
            }
        }

        let d_h_norm = backward_linear_rows(&mut self.lm_head, &h_norm, &d_logits, seq_len);
        let (mut dh, dw_final) = rmsnorm_backward_cpu(
            &cur_h,
            &self.final_norm,
            &d_h_norm,
            seq_len,
            h,
            PRETRAIN_RMS_EPS,
        )
        .map_err(|e| JobError::Checkpoint(e.to_string()))?;
        add_assign(&mut self.grad_final_norm, &dw_final);

        let report = tape.plan_backward_traversal();
        for &lidx in &report.recomputed_layers {
            let xb = tape
                .saved()
                .layer_boundary(lidx)
                .map_err(|e| JobError::Checkpoint(e.to_owned()))?
                .to_vec();
            tape.saved_mut()
                .recompute_scratch_mut()
                .copy_from_slice(&xb);
            let Some(layer) = self.layers.get_mut(lidx.get()) else {
                continue;
            };
            dh = backward_pretrain_layer_seq(layer, &xb, &dh, geom)?;
        }
        let d_emb_win = embedding_backward(inputs, &dh, v, h);
        add_assign(&mut self.grad_embed_tokens, &d_emb_win);
        Ok((sum_nll, report))
    }

    /// Evaluate mean per-token causal negative log-likelihood across `windows`, rejecting out-of-vocab tokens loudly.
    pub(crate) fn eval_causal_mean_nll(
        &self,
        windows: &[Vec<u32>],
        context_label: &str,
    ) -> Result<f32, JobError> {
        let mut total_nll = 0.0_f32;
        let mut total_tokens = 0_usize;
        for win in windows {
            if win.len() < 2 {
                continue;
            }
            validate_token_slice(win, self.vocab_size, context_label)?;
            let seq_len = win.len() - 1;
            let (Some(inputs), Some(targets)) = (win.get(..seq_len), win.get(1..)) else {
                continue;
            };
            let logits = self.forward_window_logits(inputs)?;
            for (lrow, &tgt_u32) in logits.chunks_exact(self.vocab_size).zip(targets) {
                let tgt = tgt_u32 as usize;
                let max_l = lrow.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_e: f32 = lrow.iter().map(|&l| (l - max_l).exp()).sum();
                let tgt_l = lrow.get(tgt).copied().unwrap_or(max_l);
                let p_tgt =
                    ((tgt_l - max_l).exp() / sum_e.max(SOFTMAX_DENOM_EPS)).max(PRETRAIN_PROB_FLOOR);
                total_nll += -p_tgt.ln();
                total_tokens += 1;
            }
        }
        if total_tokens == 0 {
            return Ok(0.0);
        }
        Ok(total_nll / usize_to_f32_bounded(total_tokens))
    }

    /// Evaluate held-out causal perplexity across `val_windows`, rejecting out-of-vocab tokens loudly.
    pub(crate) fn eval_causal_val_ppl(&self, val_windows: &[Vec<u32>]) -> Result<f32, JobError> {
        Ok(self
            .eval_causal_mean_nll(val_windows, "pretrain validation")?
            .exp())
    }
}
