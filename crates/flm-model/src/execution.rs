//! Execution session coordinating [`Model`], [`ExecutionPlan`], [`SlotPool`], and [`ResidencyManager`] (`DESIGN.md` §1.6).
//!
//! Implements the **one code path, two operating points** invariant for Class S (`StreamedMoe`) and
//! Class R (`ResidentMoe`), as well as Class D (`Dense` with routing disabled).

use std::sync::Arc;

use flm_common::{Error, ExecutionClass, ExecutionPlan, ExpertId, LayerIdx, Result, SlotId};
use flm_stream::{ResidencyManager, SlotPool, StreamingMetrics, VulkanSlotPool};

use crate::{
    model::{AttentionModule, LayerState, MlpModule, Model, ModelState},
    modules::ComputeResultExt,
};

/// Active execution session for a [`Model`] bound to a derived [`ExecutionPlan`] (`DESIGN.md` §1.6).
#[derive(Debug)]
pub struct ModelExecutionSession {
    /// Derived execution plan fixing class, host tier, slot pool size, and KV budget.
    pub plan: ExecutionPlan,
    /// Per-layer KV / recurrent execution state.
    pub state: ModelState,
    /// Fixed slot pool holding expert bundles (`None` for Class D).
    pub slot_pool: Option<Arc<dyn SlotPool>>,
    /// LRU residency and eviction manager (`None` for Class D).
    pub residency: Option<ResidencyManager>,
    /// Total expert bytes streamed into the slot pool *after* initial load completes (`L41.5`).
    pub streamed_io_bytes_after_load: u64,
}

impl ModelExecutionSession {
    /// Initialize an execution session for `model` governed by `plan` (`DESIGN.md` §1.6.1, §1.6.4).
    ///
    /// - For **Class D (`Dense`)**: verifies `slot_pool_size == 0` and disables routing.
    /// - For **Class R (`ResidentMoe`)** and **Class S (`StreamedMoe`)**: allocates a `SlotPool` of
    ///   `plan.slot_pool_size` slots and pre-populates up to `plan.slot_pool_size` experts using the
    ///   same code path. Under Class R (`slot_pool_size == total_routed_experts`), 100% of routed
    ///   experts are pinned in the slot pool upfront so subsequent forward passes incur zero LRU
    ///   evictions and zero streaming I/O.
    ///
    /// # Errors
    /// Returns [`Error`] if plan invariants are violated or slot pool allocation fails.
    pub fn new(model: &Model, plan: ExecutionPlan) -> Result<Self> {
        let state = model.create_state();

        match plan.class {
            ExecutionClass::Dense | ExecutionClass::TrainLora => {
                if plan.class == ExecutionClass::Dense && !model.spec().is_dense() {
                    return Err(Error::Config(
                        "ExecutionClass::Dense selected for a model with routed experts".to_owned(),
                    ));
                }
                Ok(Self {
                    plan,
                    state,
                    slot_pool: None,
                    residency: None,
                    streamed_io_bytes_after_load: 0,
                })
            }
            ExecutionClass::ResidentMoe | ExecutionClass::StreamedMoe => {
                let num_slots = plan.slot_pool_size;
                let slot_bytes = model.expert_bundle_bytes().max(256);

                let pool: Arc<dyn SlotPool> =
                    match VulkanSlotPool::new_with_slot_size_and_upload_strategy(
                        model.context.as_ref(),
                        num_slots,
                        slot_bytes,
                        model.context.caps().upload_strategy,
                    ) {
                        Ok(gpu_pool) => Arc::new(gpu_pool),
                        Err(gpu_err) => {
                            tracing::warn!(
                                error = %gpu_err,
                                "GPU slot pool allocation failed; falling back to host pool"
                            );
                            Arc::new(VulkanSlotPool::new_host(num_slots, slot_bytes).compute()?)
                        }
                    };

                let mut residency = ResidencyManager::new(num_slots);
                let mut current_slot = 0usize;
                for (layer_idx, layer) in model.layers.iter().enumerate() {
                    if let MlpModule::Moe(moe) = &layer.mlp {
                        let l_idx = LayerIdx::new(layer_idx);
                        for expert in &moe.experts {
                            if current_slot < num_slots {
                                residency.mark_resident(
                                    l_idx,
                                    ExpertId::new(expert.expert_id),
                                    SlotId::new(current_slot),
                                );
                                current_slot += 1;
                            }
                        }
                    }
                }

                // Reset counters after initial load so post-load streaming I/O and evictions start at 0
                residency.reset_metrics();

                Ok(Self {
                    plan,
                    state,
                    slot_pool: Some(pool),
                    residency: Some(residency),
                    streamed_io_bytes_after_load: 0,
                })
            }
        }
    }

    /// Return the current streaming and LRU residency metrics, if active (`L41.5`).
    #[must_use]
    pub const fn residency_metrics(&self) -> Option<&StreamingMetrics> {
        match &self.residency {
            Some(r) => Some(r.metrics()),
            None => None,
        }
    }

    /// Return the number of LRU slot evictions recorded during inference (`L41.5`).
    #[must_use]
    pub const fn eviction_count(&self) -> u64 {
        match &self.residency {
            Some(r) => r.metrics().evictions,
            None => 0,
        }
    }

    /// Return the total expert bytes streamed after initial load (`L41.5`).
    #[must_use]
    pub const fn streamed_io_bytes_after_load(&self) -> u64 {
        self.streamed_io_bytes_after_load
    }

    /// Execute a forward pass over `tokens`, tracking residency lookups and streaming I/O
    /// through the unified Class S / Class R slot pool path, or directly via Class D (`L41.5`, `L41.6`, `L41.7`).
    ///
    /// # Errors
    /// Returns [`Error`] if `tokens` is empty, `out_logits` length mismatches `vocab_size`,
    /// or residency slot management fails.
    pub fn forward(&mut self, model: &Model, tokens: &[u32], out_logits: &mut [f32]) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Config("forward called with no tokens".to_owned()));
        }
        if out_logits.len() != model.config.vocab_size {
            return Err(Error::InvalidShape(format!(
                "logit buffer holds {} elements but vocab_size is {}",
                out_logits.len(),
                model.config.vocab_size
            )));
        }

        if model.has_recurrent_ssm_layers()
            && self.residency.is_none()
            && !crate::modules::vision_transformer::gpu::is_cpu_device(&model.context)
        {
            let kernels = model.ensure_kernels()?;
            return model.forward_recurrent_gpu(&kernels, tokens, &mut self.state, out_logits);
        }

        let hidden_dim = model.config.hidden_size;
        self.state.ensure_scratch_capacity(hidden_dim);

        let ModelState {
            ref mut layers,
            ref mut h,
            ref mut h_norm,
            ref mut h_attn,
            ref mut m_in,
            ref mut h_mlp,
            ref mut last_hidden,
            ref mut final_normed,
            ..
        } = self.state;

        let h = scratch_slice(h, hidden_dim, "h")?;
        let mut layer_scratch = crate::model::LayerTokenScratch {
            h_norm: scratch_slice(h_norm, hidden_dim, "h_norm")?,
            h_attn: scratch_slice(h_attn, hidden_dim, "h_attn")?,
            m_in: scratch_slice(m_in, hidden_dim, "m_in")?,
            h_mlp: scratch_slice(h_mlp, hidden_dim, "h_mlp")?,
        };
        let last_hidden = scratch_slice(last_hidden, hidden_dim, "last_hidden")?;
        let final_normed = scratch_slice(final_normed, hidden_dim, "final_normed")?;

        let bundle_bytes = model.expert_bundle_bytes() as u64;
        let residual_mult = model.residual_multiplier();
        let res_scale = residual_mult.unwrap_or(1.0);

        for (pos, &tok) in tokens.iter().enumerate() {
            let tok_idx = tok as usize;
            if tok_idx >= model.word_embeddings.out_features {
                return Err(Error::Tensor(format!(
                    "token id {tok_idx} at position {pos} is outside embedding table"
                )));
            }
            model.word_embeddings.dequant_row(tok_idx, h);
            if let Some(embed_mult) = model.embedding_multiplier() {
                for val in h.iter_mut() {
                    *val *= embed_mult;
                }
            }

            for (layer_idx, (layer, layer_state)) in
                model.layers.iter().zip(layers.iter_mut()).enumerate()
            {
                if self.residency.is_none() || matches!(layer.mlp, MlpModule::Dense(_)) {
                    layer.forward_token(h, layer_state, residual_mult, &mut layer_scratch)?;
                    Model::apply_t1_guard_bound(h, &model.clip_guard_counter, model.hidden_clip);
                    continue;
                }

                layer.input_layernorm.forward(h, layer_scratch.h_norm);

                match (&layer.attention, layer_state) {
                    (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
                        let token_pos = cache.len();
                        gqa.forward(layer_scratch.h_norm, token_pos, cache, layer_scratch.h_attn);
                    }
                    (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                        let token_pos = cache.len();
                        mla.forward(layer_scratch.h_norm, token_pos, cache, layer_scratch.h_attn);
                    }
                    (
                        AttentionModule::Kda(kda),
                        LayerState::Kda {
                            conv_q,
                            conv_k,
                            conv_v,
                            ssm,
                        },
                    ) => {
                        kda.forward(
                            layer_scratch.h_norm,
                            conv_q,
                            conv_k,
                            conv_v,
                            ssm,
                            layer_scratch.h_attn,
                        );
                    }
                    (AttentionModule::Mamba2(weights), LayerState::Mamba2(mamba)) => {
                        mamba.ensure_layer_weights(weights);
                        crate::modules::RecurrentLayerState::step_token(
                            mamba.as_mut(),
                            layer_scratch.h_norm,
                            layer_scratch.h_attn,
                        )?;
                    }
                    (AttentionModule::Rwkv7(weights), LayerState::Rwkv7(rwkv)) => {
                        rwkv.ensure_layer_weights(weights);
                        crate::modules::RecurrentLayerState::step_token(
                            rwkv.as_mut(),
                            layer_scratch.h_norm,
                            layer_scratch.h_attn,
                        )?;
                    }
                    _ => {
                        return Err(Error::Config(format!(
                            "layer {layer_idx}: attention module and state mismatch"
                        )));
                    }
                }

                layer.apply_post_self_attn_norm_batch_inplace(layer_scratch.h_attn, 1);
                for (h_val, &attn_val) in h.iter_mut().zip(layer_scratch.h_attn.iter()) {
                    *h_val += attn_val * res_scale;
                }

                layer
                    .post_attention_layernorm
                    .forward(h, layer_scratch.m_in);

                match &layer.mlp {
                    MlpModule::Dense(dense) => {
                        dense.forward(layer_scratch.m_in, layer_scratch.h_mlp);
                    }
                    MlpModule::Moe(moe) => {
                        // Class S & Class R unified slot-pool residency path
                        if let Some(ref mut residency) = self.residency {
                            let routed_ids = moe.route_expert_ids(layer_scratch.m_in);
                            let l_idx = LayerIdx::new(layer_idx);
                            let mut keys = Vec::with_capacity(routed_ids.len());
                            for id in routed_ids {
                                match residency.lookup(l_idx, id) {
                                    flm_stream::Residency::Resident(_)
                                    | flm_stream::Residency::Loading(_) => {}
                                    flm_stream::Residency::Absent => {
                                        keys.push((l_idx, id));
                                    }
                                }
                            }
                            let tickets = residency
                                .request(&keys, flm_stream::Priority::High)
                                .compute()?;
                            for ticket in tickets {
                                residency.complete_ticket(ticket);
                                self.streamed_io_bytes_after_load = self
                                    .streamed_io_bytes_after_load
                                    .saturating_add(bundle_bytes);
                                let new_loaded = residency
                                    .metrics()
                                    .bytes_loaded
                                    .saturating_add(bundle_bytes);
                                residency.metrics_mut().bytes_loaded = new_loaded;
                            }
                        }
                        moe.forward(layer_scratch.m_in, layer_scratch.h_mlp);
                    }
                }

                layer.apply_post_feedforward_norm_batch_inplace(layer_scratch.h_mlp, 1);
                for (h_val, &mlp_val) in h.iter_mut().zip(layer_scratch.h_mlp.iter()) {
                    *h_val += mlp_val * res_scale;
                }

                Model::apply_t1_guard_bound(h, &model.clip_guard_counter, model.hidden_clip);
            }

            if pos == tokens.len() - 1 {
                last_hidden.copy_from_slice(h);
            }
        }

        model.norm.forward(last_hidden, final_normed);
        model.project_final_head(final_normed, out_logits);
        Ok(())
    }
}

fn scratch_slice<'a>(
    buffer: &'a mut [f32],
    hidden_dim: usize,
    name: &str,
) -> Result<&'a mut [f32]> {
    let len = buffer.len();
    buffer.get_mut(..hidden_dim).ok_or_else(|| {
        Error::InvalidShape(format!(
            "scratch buffer {name} holds {len} elements, hidden_size is {hidden_dim}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        ModelConfig, loader::make_dummy_model, model::ModelState, modules::lora::LoraDelta,
    };

    #[test]
    fn execution_session_forward_matches_model_forward_with_lm_head_lora() {
        let cfg =
            ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
                .expect("tiny config");
        let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let mut model = make_dummy_model(dev, &cfg);
        let d = model.config.hidden_size;
        let v = model.config.vocab_size;
        let down_a = vec![0.25_f32; 4 * d];
        let mut up_b = vec![0.0_f32; v * 4];
        up_b[7 * 4] = 32.0;
        model.lm_head_lora = Some(
            LoraDelta::new_with_scale("lm_head", d, v, 2.0, down_a, up_b).expect("lm_head_lora"),
        );

        let tokens = [3_u32, 9, 15];
        let plan = model
            .derive_execution_plan(&flm_common::SessionShape {
                max_context_tokens: 32,
                batch_size: 1,
                active_sessions: 1,
                expected_query_count: 1,
            })
            .expect("derive execution plan");
        let mut session = model
            .create_execution_session(plan)
            .expect("execution session");
        let mut session_logits = vec![0.0_f32; v];
        session
            .forward(&model, &tokens, &mut session_logits)
            .expect("session forward");

        let mut ref_state = ModelState::for_model(&model);
        let mut ref_logits = vec![0.0_f32; v];
        model
            .forward(&tokens, &mut ref_state, &mut ref_logits)
            .expect("model forward");

        let max_diff = session_logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "ModelExecutionSession::forward must evaluate lm_head_lora identically to Model::forward (max_diff={max_diff})"
        );
        assert!(
            session_logits[7] > session_logits[6] + 100.0,
            "lm_head_lora spike on token 7 must be reflected in session_logits"
        );
    }
}
