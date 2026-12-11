//! Causal [`Tape`] forward, `lm_head` backward, and reverse-layer disk-streamed `LOMO` / `LoRA`
//! parameter update mechanics for [`super::StreamedMoeTrainer`] (`L179.D`).

use std::collections::BTreeSet;

use flm_common::LayerIdx;
use flm_model::modules::lora::{PagedExpertLoraBank, SparseMoeLoraGrads};
use flm_ops::kernels::backward::{
    GqaBackwardSpec, attention_gqa_backward_cpu, attention_gqa_forward_causal_cpu,
};

use super::{BYTES_PER_F32_PARAM, ParamFilterMode, StreamedLayerWeights, StreamedMoeTrainer};
use crate::{ops::Op, tape::Tape, trainer::usize_to_f32_bounded};

const CE_PROB_FLOOR: f32 = 1.0e-12;

fn causal_gqa_spec(seq_len: usize, hidden_size: usize) -> GqaBackwardSpec {
    GqaBackwardSpec {
        seq_len,
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: hidden_size,
        scale: 1.0_f32 / usize_to_f32_bounded(hidden_size).max(1.0).sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    }
}

pub(super) struct ForwardMicroBatchActivations {
    pub layer_active_sets: Vec<BTreeSet<usize>>,
    pub final_h: Vec<f32>,
    pub global_active_set: BTreeSet<usize>,
    pub peak_streamed_layer_bytes: u64,
}

struct LayerBackwardGrads {
    moe_grads: SparseMoeLoraGrads,
    d_attn_a: Vec<f32>,
    d_attn_b: Vec<f32>,
    d_base_attn: Vec<f32>,
    d_base_gate: Vec<f32>,
    d_base_experts: Vec<Vec<f32>>,
}

#[derive(Default)]
pub(super) struct LayerStepStats {
    pub peak_working_bytes: u64,
    pub router_gate_grad_sq_sum: f32,
    pub active_expert_grad_sq_sum: f32,
    pub max_inactive_expert_grad: f32,
    pub max_inactive_expert_param_delta: f32,
}

impl StreamedMoeTrainer {
    pub(super) fn forward_micro_batch_with_tape(
        &self,
        tape: &mut Tape,
        tokens: &[u32],
        use_attn_or_router_lora: bool,
        use_expert_lora: bool,
    ) -> Result<ForwardMicroBatchActivations, String> {
        tape.reset_step();
        let (seq_len, d) = (tokens.len(), self.hidden_size);
        let mut cur_h = vec![0.0_f32; seq_len * d];
        for (dst, &raw_tok) in cur_h.chunks_exact_mut(d).zip(tokens) {
            let tok = raw_tok as usize;
            let emb = self
                .tok_embd
                .get(tok * d..(tok + 1) * d)
                .ok_or_else(|| format!("token {tok} out of tok_embd bounds"))?;
            dst.copy_from_slice(emb);
        }
        tape.record_op(
            Op::Embedding {
                vocab_size: self.vocab_size,
                hidden_size: d,
            },
            Vec::new(),
        );

        let mut layer_active_sets = vec![BTreeSet::<usize>::new(); self.num_layers];
        let mut global_active_set = BTreeSet::new();
        let mut peak_streamed_layer_bytes = 0_u64;
        let gqa_spec = causal_gqa_spec(seq_len, d);

        for layer_idx in 0..self.num_layers {
            let lidx = LayerIdx::new(layer_idx);
            tape.begin_layer_segment(lidx, &cur_h)
                .map_err(str::to_owned)?;
            tape.record_op(
                Op::RouterTopK {
                    layer_idx: lidx,
                    num_experts: self.num_experts,
                    top_k: self.top_k,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::MoeGatherCombine {
                    layer_idx: lidx,
                    top_k: self.top_k,
                },
                Vec::new(),
            );
            tape.record_op(
                Op::AttentionGqa {
                    layer_idx: lidx,
                    num_q_heads: 1,
                    num_kv_heads: 1,
                    head_dim: d,
                },
                Vec::new(),
            );
            tape.record_op(Op::ResidualAdd { layer_idx: lidx }, Vec::new());

            let lw = self.stream_layer_from_disk(layer_idx)?;
            peak_streamed_layer_bytes = peak_streamed_layer_bytes.max(lw.byte_footprint());
            let (Some(moe_bank), Some(attn_lora), Some(active_set)) = (
                self.moe_banks.get(layer_idx),
                self.attn_loras.get(layer_idx),
                layer_active_sets.get_mut(layer_idx),
            ) else {
                return Err(format!("missing MoE/LoRA bank at layer {layer_idx}"));
            };

            let mut moe_out_flat = vec![0.0_f32; seq_len * d];
            let mut v_proj_flat = vec![0.0_f32; seq_len * d];
            for ((h_tok, moe_dst), v_dst) in cur_h
                .chunks_exact(d)
                .zip(moe_out_flat.chunks_exact_mut(d))
                .zip(v_proj_flat.chunks_exact_mut(d))
            {
                let (moe_tok, selected, _) = moe_bank.forward_moe_token(
                    &lw.gate_w,
                    &lw.expert_w,
                    h_tok,
                    use_attn_or_router_lora,
                    use_expert_lora,
                );
                for &exp_id in &selected {
                    active_set.insert(exp_id);
                    global_active_set.insert(exp_id);
                }
                for (vo, row) in v_dst.iter_mut().zip(lw.attn_w.chunks_exact(d)) {
                    *vo = row.iter().zip(&moe_tok).map(|(&r, &m)| r * m).sum();
                }
                if use_attn_or_router_lora {
                    attn_lora.apply(&moe_tok, v_dst);
                }
                moe_dst.copy_from_slice(&moe_tok);
            }
            drop(lw);

            let attn_ctx = attention_gqa_forward_causal_cpu(
                &moe_out_flat,
                &moe_out_flat,
                &v_proj_flat,
                gqa_spec,
            );
            for ((dst, &m), &a) in cur_h.iter_mut().zip(&moe_out_flat).zip(&attn_ctx) {
                *dst = m + a;
            }
            tape.end_layer_segment();
        }
        tape.record_op(
            Op::ChunkedCrossEntropy {
                vocab_size: self.vocab_size,
                ignore_index: None,
            },
            Vec::new(),
        );

        Ok(ForwardMicroBatchActivations {
            layer_active_sets,
            final_h: cur_h,
            global_active_set,
            peak_streamed_layer_bytes,
        })
    }

    pub(super) fn backward_lm_head(
        &mut self,
        targets: &[u32],
        final_h: &[f32],
        mode: ParamFilterMode,
        learning_rate: f32,
        inv_seq: f32,
    ) -> Result<(f32, Vec<f32>), String> {
        let d = self.hidden_size;
        let seq_len = targets.len();
        let mut grad_h_flat = vec![0.0_f32; seq_len * d];
        let mut d_lm_head = if mode == ParamFilterMode::AllParameters {
            vec![0.0_f32; self.vocab_size * d]
        } else {
            Vec::new()
        };
        let mut total_loss = 0.0_f32;

        for ((&raw_target, h), grad_h) in targets
            .iter()
            .zip(final_h.chunks_exact(d))
            .zip(grad_h_flat.chunks_exact_mut(d))
        {
            let target = usize::try_from(raw_target)
                .map_err(|err| format!("target token {raw_target} does not fit usize: {err}"))?;
            if target >= self.vocab_size {
                return Err(format!(
                    "target token {target} outside vocab_size {}",
                    self.vocab_size
                ));
            }
            let mut logits = vec![0.0_f32; self.vocab_size];
            let mut max_logit = f32::NEG_INFINITY;
            for (logit_out, row) in logits.iter_mut().zip(self.lm_head.chunks_exact(d)) {
                let sum: f32 = row.iter().zip(h).map(|(&r, &x)| r * x).sum();
                *logit_out = sum;
                if sum > max_logit {
                    max_logit = sum;
                }
            }
            let mut probs = vec![0.0_f32; self.vocab_size];
            let mut denom = 0.0_f32;
            for (prob_out, &logit_val) in probs.iter_mut().zip(&logits) {
                let p = (logit_val - max_logit).exp();
                *prob_out = p;
                denom += p;
            }
            for p in &mut probs {
                *p /= denom;
            }
            let Some(&target_prob) = probs.get(target) else {
                return Err(format!(
                    "target token {target} outside vocab_size {}",
                    self.vocab_size
                ));
            };
            total_loss -= target_prob.max(CE_PROB_FLOOR).ln();

            for (v, (&prob_v, row)) in probs
                .iter()
                .zip(self.lm_head.chunks_exact(d))
                .enumerate()
                .take(self.vocab_size)
            {
                let d_logit = (prob_v - if v == target { 1.0 } else { 0.0 }) * inv_seq;
                for (gh, &r_val) in grad_h.iter_mut().zip(row) {
                    *gh += d_logit * r_val;
                }
                if mode == ParamFilterMode::AllParameters
                    && let Some(g_row) = d_lm_head.get_mut(v * d..(v + 1) * d)
                {
                    for (gr, &h_val) in g_row.iter_mut().zip(h) {
                        *gr += d_logit * h_val;
                    }
                }
            }
        }

        if mode == ParamFilterMode::AllParameters {
            for (w, &g) in self.lm_head.iter_mut().zip(&d_lm_head) {
                *w -= learning_rate * g;
            }
        }
        Ok((total_loss, grad_h_flat))
    }

    pub(super) fn backward_and_update_layer(
        &mut self,
        layer_idx: usize,
        layer_h_in: &[f32],
        activations: &ForwardMicroBatchActivations,
        (mode, learning_rate): (ParamFilterMode, f32),
        grad_h_flat: &mut [f32],
        stats: &mut LayerStepStats,
    ) -> Result<(), String> {
        let d = self.hidden_size;
        let seq_len = grad_h_flat.len().div_euclid(d);
        let use_expert_lora = mode.uses_expert_lora();
        let use_attn_or_router_lora = mode.uses_attn_or_router_lora();
        let is_full_param_layer = mode.is_full_param_layer();

        let mut lw = self.stream_layer_from_disk(layer_idx)?;
        let (Some(moe_bank), Some(attn_lora)) = (
            self.moe_banks.get(layer_idx),
            self.attn_loras.get(layer_idx),
        ) else {
            return Err(format!("missing MoE/LoRA bank at layer {layer_idx}"));
        };

        let mut grads = LayerBackwardGrads {
            moe_grads: SparseMoeLoraGrads::zeros_for_bank(moe_bank),
            d_attn_a: if use_attn_or_router_lora {
                vec![0.0_f32; attn_lora.lora_a.len()]
            } else {
                Vec::new()
            },
            d_attn_b: if use_attn_or_router_lora {
                vec![0.0_f32; attn_lora.lora_b.len()]
            } else {
                Vec::new()
            },
            d_base_attn: if is_full_param_layer {
                vec![0.0_f32; d * d]
            } else {
                Vec::new()
            },
            d_base_gate: if is_full_param_layer {
                vec![0.0_f32; self.num_experts * d]
            } else {
                Vec::new()
            },
            d_base_experts: if is_full_param_layer {
                vec![vec![0.0_f32; d * d]; self.num_experts]
            } else {
                Vec::new()
            },
        };

        let router_lora_elems = if use_attn_or_router_lora {
            grads.moe_grads.d_router_lora_a.len() + grads.moe_grads.d_router_lora_b.len()
        } else {
            0
        };
        let layer_grad_bytes = ((grads.d_attn_a.len()
            + grads.d_attn_b.len()
            + router_lora_elems
            + grads.d_base_attn.len()
            + grads.d_base_gate.len()
            + grads.d_base_experts.iter().map(Vec::len).sum::<usize>())
            as u64)
            * BYTES_PER_F32_PARAM;
        let combined_layer_working = lw.byte_footprint().saturating_add(layer_grad_bytes);
        stats.peak_working_bytes = stats.peak_working_bytes.max(combined_layer_working);

        let mut moe_out_flat = vec![0.0_f32; seq_len * d];
        let mut v_proj_flat = vec![0.0_f32; seq_len * d];
        for ((h_tok, moe_dst), v_dst) in layer_h_in
            .chunks_exact(d)
            .zip(moe_out_flat.chunks_exact_mut(d))
            .zip(v_proj_flat.chunks_exact_mut(d))
        {
            let (moe_tok, _, _) = moe_bank.forward_moe_token(
                &lw.gate_w,
                &lw.expert_w,
                h_tok,
                use_attn_or_router_lora,
                use_expert_lora,
            );
            for (vo, row) in v_dst.iter_mut().zip(lw.attn_w.chunks_exact(d)) {
                *vo = row.iter().zip(&moe_tok).map(|(&r, &m)| r * m).sum();
            }
            if use_attn_or_router_lora {
                attn_lora.apply(&moe_tok, v_dst);
            }
            moe_dst.copy_from_slice(&moe_tok);
        }

        let gqa_grads = attention_gqa_backward_cpu(
            &moe_out_flat,
            &moe_out_flat,
            &v_proj_flat,
            grad_h_flat,
            causal_gqa_spec(seq_len, d),
        )
        .map_err(|e| e.to_string())?;

        for (((((grad_h_slot, moe_out), h_in), dq_tok), dk_tok), dv_tok) in grad_h_flat
            .chunks_exact_mut(d)
            .zip(moe_out_flat.chunks_exact(d))
            .zip(layer_h_in.chunks_exact(d))
            .zip(gqa_grads.dq.chunks_exact(d))
            .zip(gqa_grads.dk.chunks_exact(d))
            .zip(gqa_grads.dv.chunks_exact(d))
        {
            let mut d_moe_out: Vec<f32> = grad_h_slot
                .iter()
                .zip(dq_tok)
                .zip(dk_tok)
                .map(|((&dy_i, &dq_i), &dk_i)| dy_i + dq_i + dk_i)
                .collect();

            for (o, (&dv_o, row)) in dv_tok.iter().zip(lw.attn_w.chunks_exact(d)).enumerate() {
                if is_full_param_layer
                    && let Some(d_attn_row) = grads.d_base_attn.get_mut(o * d..(o + 1) * d)
                {
                    for (((dm_i, &r_i), &m_i), db_i) in d_moe_out
                        .iter_mut()
                        .zip(row)
                        .zip(moe_out)
                        .zip(d_attn_row.iter_mut())
                    {
                        *dm_i += dv_o * r_i;
                        *db_i += dv_o * m_i;
                    }
                } else {
                    for (dm_i, &r_i) in d_moe_out.iter_mut().zip(row) {
                        *dm_i += dv_o * r_i;
                    }
                }
            }

            if use_attn_or_router_lora {
                attn_lora.backward_accumulate(
                    moe_out,
                    dv_tok,
                    &mut grads.d_attn_a,
                    &mut grads.d_attn_b,
                    &mut d_moe_out,
                );
            }

            let (dx, _) = moe_bank.backward_moe_token(
                &lw.gate_w,
                &lw.expert_w,
                h_in,
                &d_moe_out,
                (use_attn_or_router_lora, use_expert_lora),
                &mut grads.moe_grads,
            );
            if is_full_param_layer {
                accumulate_full_param_moe_token(
                    moe_bank,
                    &lw.gate_w,
                    &lw.expert_w,
                    h_in,
                    &d_moe_out,
                    use_attn_or_router_lora,
                    &mut grads,
                );
            }
            grad_h_slot.copy_from_slice(&dx);
        }

        let empty_set = BTreeSet::new();
        let layer_active_set = activations
            .layer_active_sets
            .get(layer_idx)
            .unwrap_or(&empty_set);
        self.apply_layer_parameter_updates(
            layer_idx,
            layer_active_set,
            (mode, learning_rate),
            &grads,
            &mut lw,
            stats,
        )?;
        Ok(())
    }

    fn apply_layer_parameter_updates(
        &mut self,
        layer_idx: usize,
        layer_active_set: &BTreeSet<usize>,
        (mode, learning_rate): (ParamFilterMode, f32),
        grads: &LayerBackwardGrads,
        lw: &mut StreamedLayerWeights,
        stats: &mut LayerStepStats,
    ) -> Result<(), String> {
        let use_expert_lora = mode.uses_expert_lora();
        let use_attn_or_router_lora = mode.uses_attn_or_router_lora();
        let is_full_param_layer = mode.is_full_param_layer();
        let layer_active_vec: Vec<usize> = layer_active_set.iter().copied().collect();

        for &g in grads
            .moe_grads
            .d_router_lora_a
            .iter()
            .chain(&grads.moe_grads.d_router_lora_b)
        {
            stats.router_gate_grad_sq_sum += g * g;
        }

        if let Some(attn_lora) = self.attn_loras.get_mut(layer_idx)
            && mode.requires_grad(&attn_lora.target, Some(layer_idx), &layer_active_vec)
            && use_attn_or_router_lora
        {
            for (w, &g) in attn_lora.lora_a.iter_mut().zip(&grads.d_attn_a) {
                *w -= learning_rate * g;
            }
            for (w, &g) in attn_lora.lora_b.iter_mut().zip(&grads.d_attn_b) {
                *w -= learning_rate * g;
            }
        }

        if let Some(moe_bank) = self.moe_banks.get_mut(layer_idx) {
            let before_experts: Vec<(Vec<f32>, Vec<f32>)> = moe_bank
                .expert_adapters
                .iter()
                .map(|a| (a.lora_a.clone(), a.lora_b.clone()))
                .collect();

            let router_target = format!("{}.lora_A.weight", moe_bank.router_gate_lora.target);
            if mode.requires_grad(&router_target, Some(layer_idx), &layer_active_vec)
                && use_attn_or_router_lora
            {
                for (w, &g) in moe_bank
                    .router_gate_lora
                    .lora_a
                    .iter_mut()
                    .zip(&grads.moe_grads.d_router_lora_a)
                {
                    *w -= learning_rate * g;
                }
                for (w, &g) in moe_bank
                    .router_gate_lora
                    .lora_b
                    .iter_mut()
                    .zip(&grads.moe_grads.d_router_lora_b)
                {
                    *w -= learning_rate * g;
                }
            }

            for (exp_id, (((adapter, d_exp_a), d_exp_b), (before_a, before_b))) in moe_bank
                .expert_adapters
                .iter_mut()
                .zip(&grads.moe_grads.d_expert_lora_a)
                .zip(&grads.moe_grads.d_expert_lora_b)
                .zip(&before_experts)
                .enumerate()
                .take(self.num_experts)
            {
                let is_active = layer_active_set.contains(&exp_id);
                if is_active {
                    for &g in d_exp_a.iter().chain(d_exp_b) {
                        stats.active_expert_grad_sq_sum += g * g;
                    }
                } else {
                    for &g in d_exp_a.iter().chain(d_exp_b) {
                        stats.max_inactive_expert_grad =
                            stats.max_inactive_expert_grad.max(g.abs());
                    }
                }

                let exp_target = format!("{}.lora_A.weight", adapter.target);
                if use_expert_lora
                    && mode.requires_grad(&exp_target, Some(layer_idx), &layer_active_vec)
                {
                    for (w, &g) in adapter.lora_a.iter_mut().zip(d_exp_a) {
                        *w -= learning_rate * g;
                    }
                    for (w, &g) in adapter.lora_b.iter_mut().zip(d_exp_b) {
                        *w -= learning_rate * g;
                    }
                }

                if !is_active {
                    for (&before, &after) in before_a
                        .iter()
                        .zip(&adapter.lora_a)
                        .chain(before_b.iter().zip(&adapter.lora_b))
                    {
                        stats.max_inactive_expert_param_delta = stats
                            .max_inactive_expert_param_delta
                            .max((after - before).abs());
                    }
                }
            }
        }

        let base_layer_name = format!("model.layers.{layer_idx}.self_attn.q_proj.weight");
        if is_full_param_layer
            && mode.requires_grad(&base_layer_name, Some(layer_idx), &layer_active_vec)
        {
            for (w, &g) in lw.attn_w.iter_mut().zip(&grads.d_base_attn) {
                *w -= learning_rate * g;
            }
            for (w, &g) in lw.gate_w.iter_mut().zip(&grads.d_base_gate) {
                *w -= learning_rate * g;
            }
            for (exp_id, (exp_w, d_exp_w)) in lw
                .expert_w
                .iter_mut()
                .zip(&grads.d_base_experts)
                .enumerate()
                .take(self.num_experts)
            {
                if layer_active_set.contains(&exp_id) || mode == ParamFilterMode::AllParameters {
                    for (w, &g) in exp_w.iter_mut().zip(d_exp_w) {
                        *w -= learning_rate * g;
                    }
                }
            }
            self.checkpoint_store.persist_layer(
                layer_idx,
                self.hidden_size,
                self.num_experts,
                lw,
            )?;
        }
        Ok(())
    }
}

fn accumulate_full_param_moe_token(
    moe_bank: &PagedExpertLoraBank,
    base_gate_w: &[f32],
    base_expert_w: &[Vec<f32>],
    h_in: &[f32],
    d_moe_out: &[f32],
    use_attn_or_router_lora: bool,
    grads: &mut LayerBackwardGrads,
) {
    let d = h_in.len();
    let (selected, weights, _) = moe_bank.route_top_k(base_gate_w, h_in, use_attn_or_router_lora);
    let mut alphas = vec![0.0_f32; moe_bank.top_k];
    for ((&exp_id, &prob), alpha_slot) in selected.iter().zip(&weights).zip(&mut alphas) {
        let Some(w_e) = base_expert_w.get(exp_id) else {
            continue;
        };
        let mut exp_vec = vec![0.0_f32; d];
        for (o, ((exp_v, row), &d_moe_o)) in exp_vec
            .iter_mut()
            .zip(w_e.chunks_exact(d))
            .zip(d_moe_out)
            .enumerate()
        {
            let mut sum = 0.0_f32;
            let d_exp_row = grads
                .d_base_experts
                .get_mut(exp_id)
                .and_then(|exp_g| exp_g.get_mut(o * d..(o + 1) * d));
            if let Some(d_exp_row) = d_exp_row {
                for ((&r_val, &h_val), d_exp_val) in row.iter().zip(h_in).zip(d_exp_row) {
                    sum += r_val * h_val;
                    *d_exp_val += prob * d_moe_o * h_val;
                }
            } else {
                for (&r_val, &h_val) in row.iter().zip(h_in) {
                    sum += r_val * h_val;
                }
            }
            *exp_v = sum;
        }
        *alpha_slot = d_moe_out
            .iter()
            .zip(&exp_vec)
            .map(|(&dm, &ev)| dm * ev)
            .sum();
    }
    let mean_alpha: f32 = weights.iter().zip(&alphas).map(|(&p, &a)| p * a).sum();
    for ((&exp_id, &w_slot), &alpha_slot) in selected
        .iter()
        .zip(&weights)
        .zip(&alphas)
        .take(moe_bank.top_k)
    {
        let dz = w_slot * (alpha_slot - mean_alpha);
        if let Some(gate_row) = grads.d_base_gate.get_mut(exp_id * d..(exp_id + 1) * d) {
            for (g_val, &h_val) in gate_row.iter_mut().zip(h_in) {
                *g_val += dz * h_val;
            }
        }
    }
}
