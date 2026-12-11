//! Bound-model and synthetic MoE subagent wave execution for [`super::BatchCoalescingWindow`] (`L103.H.3`, `L172.C.2`).

use flm_common::{ExpertId, LayerIdx};
use flm_model::{MlpModule, model::Model};
use flm_stream::{Priority, ResidencyManager, predict_lookahead_gate_top_k};

use super::{
    BatchCoalescingWindow, CoalescedWaveComparisonReport, CoalescedWaveExecutionReport,
    GATHER_QMM_SMALL_M_SHADER_NAME, KERNEL_CPU_MOE_REFERENCE, KERNEL_UNBOUND_SYNTHETIC,
    usize_to_f32_bounded, usize_to_f64_bounded,
};
use crate::error::RuntimeError;

const TRUNK_EMBED_MIX: f32 = 0.85;
const SUBAGENT_EMBED_MIX: f32 = 0.15;
const SYNTH_TRUNK_STRIDE: usize = 13;
const SYNTH_TRUNK_OFFSET: usize = 7;
const SYNTH_TRUNK_MOD: usize = 23;
const SYNTH_TRUNK_CENTER: f32 = 11.0;
const SYNTH_TRUNK_SCALE: f32 = 0.15;
const SYNTH_SUBAGENT_LANE_MOD: usize = 8;
const SYNTH_SUBAGENT_SCALE: f32 = 0.018;
const SYNTH_GATE_LAYER_STRIDE: usize = 19;
const SYNTH_GATE_EXPERT_STRIDE: usize = 17;
const SYNTH_GATE_DIM_STRIDE: usize = 11;
const SYNTH_GATE_MOD: usize = 37;
const SYNTH_GATE_CENTER: f32 = 18.0;
const SYNTH_GATE_SCALE: f32 = 0.08;
const SYNTH_BUNDLE_LAYER_STRIDE: usize = 7;
const SYNTH_BUNDLE_EXPERT_STRIDE: usize = 13;
const SYNTH_BUNDLE_DIM_STRIDE: usize = 5;
const SYNTH_BUNDLE_MOD: usize = 29;
const SYNTH_BUNDLE_CENTER: f32 = 14.0;
const SYNTH_BUNDLE_SCALE: f32 = 0.012;
const SYNTH_LM_VOCAB_STRIDE: usize = 23;
const SYNTH_LM_DIM_STRIDE: usize = 7;
const SYNTH_LM_MOD: usize = 31;
const SYNTH_LM_CENTER: f32 = 15.0;
const SYNTH_LM_SCALE: f32 = 0.05;

fn route_moe_experts(moe: &flm_model::MoeBlock, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let mut router_logits = vec![0.0_f32; moe.num_experts];
    moe.compute_router_logits(x, &mut router_logits);
    let top_k = moe.top_k.min(moe.num_experts);
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0_f32; top_k];
    let n_group = if moe.n_group > 0 {
        moe.n_group
    } else {
        flm_model::ROUTING_NUM_GROUPS
    };
    let mut scratch =
        flm_model::modules::moe::RouterScratch::for_dims(moe.num_experts, n_group.max(1), top_k);
    if moe.is_softmax_routing {
        flm_model::MoeBlock::select_experts_softmax_with_norm_topk_scratch(
            &router_logits,
            top_k,
            moe.norm_topk,
            moe.routed_scaling,
            &mut indices,
            &mut weights,
            &mut scratch,
        );
    } else {
        let topk_group = if moe.topk_group > 0 {
            moe.topk_group
        } else {
            flm_model::ROUTING_TOPK_GROUPS
        };
        let bias = (!moe.expert_bias.is_empty()).then_some(moe.expert_bias.as_slice());
        flm_model::MoeBlock::select_experts_with_norm_topk_scratch(
            &router_logits,
            bias,
            flm_model::modules::moe::RouterParams {
                top_k,
                n_group,
                topk_group,
                routed_scaling: moe.routed_scaling,
            },
            moe.norm_topk,
            &mut indices,
            &mut weights,
            &mut scratch,
        );
    }
    (indices, weights)
}

impl BatchCoalescingWindow {
    /// Construct deterministic per-subagent initial hidden states for an $M$-subagent wave sharing a common system/orchestrator prefix.
    #[must_use]
    pub fn build_subagent_wave_hidden_states(&self, batch_m: usize) -> Vec<Vec<f32>> {
        let clamped_m = batch_m.clamp(self.min_batch_m, self.max_batch_m);
        if let Some(ref model) = self.model
            && model.word_embeddings.out_features > 0
            && model.config.hidden_size > 0
        {
            let hidden = model.config.hidden_size;
            let vocab = model.word_embeddings.out_features;
            let mut trunk = vec![0.0_f32; hidden];
            model.word_embeddings.dequant_row(1 % vocab, &mut trunk);
            let mut states = Vec::with_capacity(clamped_m);
            for m in 0..clamped_m {
                let mut delta = vec![0.0_f32; hidden];
                model
                    .word_embeddings
                    .dequant_row((m + 2) % vocab, &mut delta);
                let row: Vec<f32> = trunk
                    .iter()
                    .zip(delta.iter())
                    .map(|(&t, &d)| t * TRUNK_EMBED_MIX + d * SUBAGENT_EMBED_MIX)
                    .collect();
                states.push(row);
            }
            return states;
        }
        let mut states = Vec::with_capacity(clamped_m);
        for m in 0..clamped_m {
            let mut row = vec![0.0_f32; self.hidden_dim];
            for (d, val) in row.iter_mut().enumerate() {
                let shared_trunk = (usize_to_f32_bounded(
                    (d * SYNTH_TRUNK_STRIDE + SYNTH_TRUNK_OFFSET) % SYNTH_TRUNK_MOD,
                ) - SYNTH_TRUNK_CENTER)
                    * SYNTH_TRUNK_SCALE;
                let subagent_delta = if d % SYNTH_SUBAGENT_LANE_MOD == m % SYNTH_SUBAGENT_LANE_MOD {
                    usize_to_f32_bounded(m + 1) * SYNTH_SUBAGENT_SCALE
                } else {
                    0.0_f32
                };
                *val = shared_trunk + subagent_delta;
            }
            states.push(row);
        }
        states
    }

    fn build_layer_gate_matrix(&self, layer_idx: usize) -> Vec<f32> {
        let mut gate = vec![0.0_f32; self.num_experts * self.hidden_dim];
        for e in 0..self.num_experts {
            for d in 0..self.hidden_dim {
                let raw = (layer_idx * SYNTH_GATE_LAYER_STRIDE
                    + e * SYNTH_GATE_EXPERT_STRIDE
                    + d * SYNTH_GATE_DIM_STRIDE)
                    % SYNTH_GATE_MOD;
                if let Some(slot) = gate.get_mut(e * self.hidden_dim + d) {
                    *slot = (usize_to_f32_bounded(raw) - SYNTH_GATE_CENTER) * SYNTH_GATE_SCALE;
                }
            }
        }
        gate
    }

    fn evaluate_expert_bundle_row(
        layer_idx: usize,
        expert_id: ExpertId,
        input_row: &[f32],
        out_accum: &mut [f32],
        gate_weight: f32,
    ) {
        let e_idx = expert_id.get();
        for (d, out_val) in out_accum.iter_mut().enumerate() {
            let x_d = match input_row.get(d) {
                Some(&v) => v,
                None => 0.0_f32,
            };
            let w_val = (usize_to_f32_bounded(
                (layer_idx * SYNTH_BUNDLE_LAYER_STRIDE
                    + e_idx * SYNTH_BUNDLE_EXPERT_STRIDE
                    + d * SYNTH_BUNDLE_DIM_STRIDE)
                    % SYNTH_BUNDLE_MOD,
            ) - SYNTH_BUNDLE_CENTER)
                * SYNTH_BUNDLE_SCALE;
            *out_val += gate_weight * x_d * w_val;
        }
    }

    fn project_lm_head(&self, hidden: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0_f32; self.vocab_size];
        for (v, out_logit) in logits.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for (d, &h_val) in hidden.iter().enumerate() {
                let w = (usize_to_f32_bounded(
                    (v * SYNTH_LM_VOCAB_STRIDE + d * SYNTH_LM_DIM_STRIDE) % SYNTH_LM_MOD,
                ) - SYNTH_LM_CENTER)
                    * SYNTH_LM_SCALE;
                sum += h_val * w;
            }
            *out_logit = sum;
        }
        logits
    }

    fn execute_bound_model_coalesced_wave(
        model: &Model,
        model_id: &str,
        session_hidden_states: &[Vec<f32>],
    ) -> Result<CoalescedWaveExecutionReport, RuntimeError> {
        let batch_m = session_hidden_states.len();
        let hidden = model.config.hidden_size;
        for (m, row) in session_hidden_states.iter().enumerate() {
            if row.len() != hidden {
                return Err(RuntimeError::InvalidRequest(format!(
                    "BatchCoalescingWindow session {m} hidden_dim {} != model hidden_size {hidden}",
                    row.len()
                )));
            }
        }
        let mut hidden_rows = session_hidden_states.to_vec();
        let mut unique_cold_reads_per_layer = Vec::new();
        let mut gpu_moe_layers = 0_usize;
        let mut cpu_moe_layers = 0_usize;

        for (layer_idx, layer) in model.layers.iter().enumerate() {
            if !layer.is_active() {
                continue;
            }
            match &layer.mlp {
                MlpModule::Dense(_) => {
                    let backend =
                        flm_engine::decode::lockstep_wave::evaluate_coalesced_layer_mlp_on_model(
                            model,
                            layer_idx,
                            &mut hidden_rows,
                            None,
                        )
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                    debug_assert_eq!(
                        backend,
                        flm_engine::decode::lockstep_wave::CoalescedWaveBackend::CpuMoeReference
                    );
                }
                MlpModule::Moe(moe) => {
                    let layer_id = LayerIdx::new(layer_idx);
                    let mut per_session_routed = Vec::with_capacity(batch_m);
                    let mut routed_with_weights = Vec::with_capacity(batch_m);
                    let mut m_in_row = vec![0.0_f32; hidden];

                    for row in &hidden_rows {
                        layer.post_attention_layernorm.forward(row, &mut m_in_row);
                        let (indices, weights) = route_moe_experts(moe, &m_in_row);
                        let pairs: Vec<(LayerIdx, ExpertId)> = indices
                            .iter()
                            .map(|&eid| (layer_id, ExpertId::new(eid)))
                            .collect();
                        let weighted: Vec<(usize, f32)> =
                            indices.into_iter().zip(weights).collect();
                        per_session_routed.push(pairs);
                        routed_with_weights.push(weighted);
                    }

                    let mut layer_residency = ResidencyManager::new(moe.num_experts.max(1));
                    let tickets = layer_residency
                        .request_coalesced_multi_session_experts(
                            &per_session_routed,
                            Priority::High,
                        )
                        .map_err(|e| RuntimeError::Internal(e.to_string()))?;
                    let unique_loads = tickets.len();
                    for ticket in tickets {
                        layer_residency.complete_ticket(ticket);
                    }
                    for session_pairs in &per_session_routed {
                        for &(lid, eid) in session_pairs {
                            debug_assert!(layer_residency.get_resident_slot(lid, eid).is_some());
                        }
                    }
                    unique_cold_reads_per_layer.push(unique_loads);

                    let backend =
                        flm_engine::decode::lockstep_wave::evaluate_coalesced_layer_mlp_on_model(
                            model,
                            layer_idx,
                            &mut hidden_rows,
                            Some(&routed_with_weights),
                        )
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                    match backend {
                        flm_engine::decode::lockstep_wave::CoalescedWaveBackend::GpuGatherQmmSmallM => {
                            gpu_moe_layers = gpu_moe_layers.saturating_add(1);
                        }
                        flm_engine::decode::lockstep_wave::CoalescedWaveBackend::CpuMoeReference => {
                            cpu_moe_layers = cpu_moe_layers.saturating_add(1);
                        }
                    }
                }
            }
        }

        let eval_layers = unique_cold_reads_per_layer.len().max(1);
        let total_reads: usize = unique_cold_reads_per_layer.iter().sum();
        let mean_cold_reads_per_layer =
            usize_to_f64_bounded(total_reads) / usize_to_f64_bounded(eval_layers);
        let logits_per_session =
            flm_engine::decode::lockstep_wave::project_coalesced_wave_lm_head(model, &hidden_rows)
                .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        let shader_kernel = if gpu_moe_layers > 0 && cpu_moe_layers == 0 {
            GATHER_QMM_SMALL_M_SHADER_NAME
        } else {
            KERNEL_CPU_MOE_REFERENCE
        };

        Ok(CoalescedWaveExecutionReport {
            model_id: model_id.to_owned(),
            batch_m,
            num_layers: unique_cold_reads_per_layer.len(),
            shader_kernel,
            unique_cold_reads_per_layer,
            mean_cold_reads_per_layer,
            logits_per_session,
        })
    }

    fn execute_bound_model_serial_round_robin(
        model: &Model,
        session_hidden_states: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, usize, usize), RuntimeError> {
        let hidden = model.config.hidden_size;
        let vocab = model.config.vocab_size;
        let mut serial_logits = Vec::with_capacity(session_hidden_states.len());
        let mut serial_cold_reads_total = 0usize;
        let mut moe_layer_count = 0usize;

        for (idx, initial_row) in session_hidden_states.iter().enumerate() {
            if initial_row.len() != hidden {
                return Err(RuntimeError::InvalidRequest(format!(
                    "BatchCoalescingWindow serial session {idx} hidden_dim {} != model hidden_size {hidden}",
                    initial_row.len()
                )));
            }
            let mut row = initial_row.clone();
            let mut m_in = vec![0.0_f32; hidden];
            let mut delta = vec![0.0_f32; hidden];
            let mut session_moe_layers = 0usize;

            for (layer_idx, layer) in model.layers.iter().enumerate() {
                if !layer.is_active() {
                    continue;
                }
                layer.post_attention_layernorm.forward(&row, &mut m_in);
                match &layer.mlp {
                    MlpModule::Dense(dense) => {
                        dense.forward(&m_in, &mut delta);
                    }
                    MlpModule::Moe(moe) => {
                        session_moe_layers = session_moe_layers.saturating_add(1);
                        let layer_id = LayerIdx::new(layer_idx);
                        let (indices, _weights) = route_moe_experts(moe, &m_in);
                        let pairs: Vec<(LayerIdx, ExpertId)> = indices
                            .into_iter()
                            .map(|eid| (layer_id, ExpertId::new(eid)))
                            .collect();
                        let mut serial_residency = ResidencyManager::new(moe.num_experts.max(1));
                        let tickets = serial_residency
                            .request_coalesced_multi_session_experts(&[pairs], Priority::High)
                            .map_err(|e| RuntimeError::Internal(e.to_string()))?;
                        serial_cold_reads_total =
                            serial_cold_reads_total.saturating_add(tickets.len());
                        for ticket in tickets {
                            serial_residency.complete_ticket(ticket);
                        }
                        moe.forward(&m_in, &mut delta);
                    }
                }
                if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
                    post_ffn.forward_inplace(&mut delta);
                }
                let res_mult = model.residual_multiplier();
                for (v, &d) in row.iter_mut().zip(delta.iter()) {
                    *v += match res_mult {
                        Some(mult) => d * mult,
                        None => d,
                    };
                    if let Some(clip) = model.hidden_clip {
                        *v = if v.is_nan() {
                            0.0
                        } else {
                            v.clamp(-clip, clip)
                        };
                    }
                }
            }
            moe_layer_count = session_moe_layers;

            let mut normed = vec![0.0_f32; hidden];
            model.norm.forward(&row, &mut normed);
            let mut logits = vec![0.0_f32; vocab];
            model.project_final_head(&normed, &mut logits);
            serial_logits.push(logits);
        }
        Ok((
            serial_logits,
            serial_cold_reads_total,
            moe_layer_count.max(1),
        ))
    }

    /// Execute an $M$-row coalesced MoE decode wave (`M in 2..=8`) sharing `model_id` (`L103.H.3`).
    ///
    /// At each MoE layer, computes $\bigcup_{m=1}^M `Top8(x_m)`$, issues a single deduplicated
    /// batch of flash DMA requests via [`ResidencyManager::request_coalesced_multi_session_experts`],
    /// and evaluates `gather_qmm_small_m.tmpl.wgsl` across all $M$ rows.
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidRequest`] if `session_hidden_states.len()` is outside `2..=8` or `model_id` is empty.
    pub fn execute_coalesced_subagent_wave(
        &self,
        model_id: &str,
        session_hidden_states: &[Vec<f32>],
    ) -> Result<CoalescedWaveExecutionReport, RuntimeError> {
        let batch_m = session_hidden_states.len();
        if model_id.trim().is_empty() {
            return Err(RuntimeError::InvalidRequest(
                "BatchCoalescingWindow requires a non-empty ModelId".to_owned(),
            ));
        }
        if !(self.min_batch_m..=self.max_batch_m).contains(&batch_m) {
            return Err(RuntimeError::InvalidRequest(format!(
                "BatchCoalescingWindow requires M in {}..={}, got {batch_m}",
                self.min_batch_m, self.max_batch_m
            )));
        }
        if let Some(ref model) = self.model {
            return Self::execute_bound_model_coalesced_wave(
                model,
                model_id,
                session_hidden_states,
            );
        }

        let mut hidden_rows = session_hidden_states.to_vec();
        let mut unique_cold_reads_per_layer = Vec::with_capacity(self.num_layers);

        for layer_idx in 0..self.num_layers {
            let layer_id = LayerIdx::new(layer_idx);
            let gate_w = self.build_layer_gate_matrix(layer_idx);
            let mut per_session_routed: Vec<Vec<(LayerIdx, ExpertId)>> =
                Vec::with_capacity(batch_m);
            let mut per_session_top8: Vec<Vec<ExpertId>> = Vec::with_capacity(batch_m);

            for row in &hidden_rows {
                let top_experts =
                    predict_lookahead_gate_top_k(row, &gate_w, self.num_experts, self.top_k)
                        .map_err(|e| RuntimeError::Internal(e.to_string()))?;
                let pairs = top_experts.iter().map(|&eid| (layer_id, eid)).collect();
                per_session_routed.push(pairs);
                per_session_top8.push(top_experts);
            }

            // Cold-cache residency manager per layer to measure exact unique cold bundle reads in this layer wave:
            let mut layer_residency = ResidencyManager::new(self.num_experts);
            let tickets = layer_residency
                .request_coalesced_multi_session_experts(&per_session_routed, Priority::High)
                .map_err(|e| RuntimeError::Internal(e.to_string()))?;
            let unique_loads = tickets.len();
            for ticket in tickets {
                layer_residency.complete_ticket(ticket);
            }
            unique_cold_reads_per_layer.push(unique_loads);

            // Evaluate gather_qmm_small_m.tmpl.wgsl across the M rows using the resident union of experts:
            let weight_scale = 1.0_f32 / usize_to_f32_bounded(self.top_k.max(1));
            for (m, row) in hidden_rows.iter_mut().enumerate() {
                let input_copy = row.clone();
                let mut mlp_delta = vec![0.0_f32; self.hidden_dim];
                if let Some(top_experts) = per_session_top8.get(m) {
                    for &expert_id in top_experts {
                        debug_assert!(
                            layer_residency
                                .get_resident_slot(layer_id, expert_id)
                                .is_some(),
                            "Coalesced union must make every routed expert resident in 1 load"
                        );
                        Self::evaluate_expert_bundle_row(
                            layer_idx,
                            expert_id,
                            &input_copy,
                            &mut mlp_delta,
                            weight_scale,
                        );
                    }
                }
                for (val, &delta) in row.iter_mut().zip(mlp_delta.iter()) {
                    *val += delta;
                }
            }
        }

        let total_reads: usize = unique_cold_reads_per_layer.iter().sum();
        let mean_cold_reads_per_layer =
            usize_to_f64_bounded(total_reads) / usize_to_f64_bounded(self.num_layers.max(1));
        let logits_per_session = hidden_rows
            .iter()
            .map(|row| self.project_lm_head(row))
            .collect();

        Ok(CoalescedWaveExecutionReport {
            model_id: model_id.to_owned(),
            batch_m,
            num_layers: self.num_layers,
            shader_kernel: KERNEL_UNBOUND_SYNTHETIC,
            unique_cold_reads_per_layer,
            mean_cold_reads_per_layer,
            logits_per_session,
        })
    }

    /// Compare $M$ coalesced subagent decode streams against $M$ serial `round_robin_queue` turns (`L103.H.3`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if wave validation or expert routing fails.
    pub fn compare_coalesced_vs_serial_round_robin(
        &self,
        model_id: &str,
        session_hidden_states: &[Vec<f32>],
    ) -> Result<CoalescedWaveComparisonReport, RuntimeError> {
        let coalesced = self.execute_coalesced_subagent_wave(model_id, session_hidden_states)?;
        let batch_m = session_hidden_states.len();

        let (serial_logits, serial_cold_reads_total, eval_layers) = if let Some(ref model) =
            self.model
        {
            Self::execute_bound_model_serial_round_robin(model, session_hidden_states)?
        } else {
            // Execute M serial round_robin_queue turns independently:
            let mut s_logits = Vec::with_capacity(batch_m);
            let mut cold_total = 0usize;

            for initial_row in session_hidden_states {
                let mut row = initial_row.clone();
                for layer_idx in 0..self.num_layers {
                    let layer_id = LayerIdx::new(layer_idx);
                    let gate_w = self.build_layer_gate_matrix(layer_idx);
                    let top_experts =
                        predict_lookahead_gate_top_k(&row, &gate_w, self.num_experts, self.top_k)
                            .map_err(|e| RuntimeError::Internal(e.to_string()))?;
                    let pairs: Vec<(LayerIdx, ExpertId)> =
                        top_experts.iter().map(|&eid| (layer_id, eid)).collect();

                    let mut serial_residency = ResidencyManager::new(self.num_experts);
                    let tickets = serial_residency
                        .request_coalesced_multi_session_experts(&[pairs], Priority::High)
                        .map_err(|e| RuntimeError::Internal(e.to_string()))?;
                    cold_total = cold_total.saturating_add(tickets.len());
                    for ticket in tickets {
                        serial_residency.complete_ticket(ticket);
                    }

                    let weight_scale = 1.0_f32 / usize_to_f32_bounded(self.top_k.max(1));
                    let input_copy = row.clone();
                    let mut mlp_delta = vec![0.0_f32; self.hidden_dim];
                    for &expert_id in &top_experts {
                        Self::evaluate_expert_bundle_row(
                            layer_idx,
                            expert_id,
                            &input_copy,
                            &mut mlp_delta,
                            weight_scale,
                        );
                    }
                    for (val, &delta) in row.iter_mut().zip(mlp_delta.iter()) {
                        *val += delta;
                    }
                }
                s_logits.push(self.project_lm_head(&row));
            }
            (s_logits, cold_total, self.num_layers.max(1))
        };

        let serial_cold_bundle_reads_per_layer =
            usize_to_f64_bounded(serial_cold_reads_total) / usize_to_f64_bounded(eval_layers);
        let coalesced_cold_bundle_reads_per_layer = coalesced.mean_cold_reads_per_layer;
        let cold_read_reduction_factor = if coalesced_cold_bundle_reads_per_layer > 0.0 {
            serial_cold_bundle_reads_per_layer / coalesced_cold_bundle_reads_per_layer
        } else {
            1.0
        };

        let mut max_logit_abs_diff = 0.0_f32;
        for (c_row, s_row) in coalesced.logits_per_session.iter().zip(&serial_logits) {
            for (&c_val, &s_val) in c_row.iter().zip(s_row) {
                let diff = (c_val - s_val).abs();
                if diff > max_logit_abs_diff {
                    max_logit_abs_diff = diff;
                }
            }
        }

        Ok(CoalescedWaveComparisonReport {
            model_id: model_id.to_owned(),
            batch_m,
            serial_cold_bundle_reads_per_layer,
            coalesced_cold_bundle_reads_per_layer,
            cold_read_reduction_factor,
            max_logit_abs_diff,
            shader_kernel: coalesced.shader_kernel,
            coalesced_logits: coalesced.logits_per_session,
            serial_logits,
        })
    }
}
