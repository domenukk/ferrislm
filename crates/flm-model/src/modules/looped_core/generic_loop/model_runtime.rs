//! End-to-end [`GenericLoopedSchedule`] runtime wired directly into [`crate::Model`] (`Track L208.C`).
//!
//! Supports `SenseNova-Loop`, `Ouro`, `Huginn`, and generic `varloop` checkpoints with per-pass
//! isolated KV/recurrent slots, optional loop-step embeddings, `MhcSinkhorn` mixing, and learned
//! `VarloopExitGateWeights` early exit.

use flm_common::{Error, ModelSpec, Result, spec::LoopedModelSpec};
use flm_safetensors::SafeTensors;

use super::{
    DEFAULT_VARLOOP_RMS_EPS, GenericLoopedSchedule, LoopGateKind, LoopSegment, SenseNovaMhcMixer,
    VarloopExitConfig, VarloopExitGateWeights, VarloopHaltTracker,
};
use crate::{
    arch::inkling::MhcConfig,
    loader::tensors::load_tensor_as_f32,
    model::{
        LayerState, LayerTokenScratch, Model, ModelState, SCRATCH_H, SCRATCH_H_ATTN, SCRATCH_H_MLP,
        SCRATCH_H_NORM, SCRATCH_LAST_HIDDEN, SCRATCH_M_IN, forward::SCRATCH_FINAL_NORMED,
        record_cpu_layer_moe_routing, scratch_slice,
    },
    modules::looped_core::gate_recurrence::stable_sigmoid,
};

const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;

const STEP_EMBED_CANDIDATES: &[&str] = &[
    "model.loop_step_embeddings.weight",
    "model.step_embeddings.weight",
    "loop_step_embeddings.weight",
    "step_embeddings.weight",
];
const EXIT_GATE_WEIGHT_CANDIDATES: &[&str] = &[
    "model.early_exit_gate.weight",
    "model.exit_gate.weight",
    "early_exit_gate.weight",
    "exit_gate.weight",
    "early_exit_head.weight",
];
const EXIT_GATE_BIAS_CANDIDATES: &[&str] = &[
    "model.early_exit_gate.bias",
    "model.exit_gate.bias",
    "early_exit_gate.bias",
    "exit_gate.bias",
    "early_exit_head.bias",
];
const SCALAR_LOOP_GATE_CANDIDATES: &[&str] = &[
    "model.language_model.loop_gate.logits",
    "model.loop_gate.logits",
    "loop_gate.logits",
];

/// Model-attached looped transformer execution runtime backed by [`GenericLoopedSchedule`].
#[derive(Debug, Clone)]
pub struct ModelLoopedRuntime {
    /// Validated multi-pass / variable-depth schedule.
    pub schedule: GenericLoopedSchedule,
    /// Canonical specification produced by the architecture adapter.
    pub spec: LoopedModelSpec,
    /// Optional per-pass additive step embeddings (`step_embeddings[pass]` has len `hidden_size`).
    pub step_embeddings: Vec<Vec<f32>>,
    /// Optional per-pass scalar gate logits (`SenseNova-Loop` `loop_gate.logits`).
    pub scalar_logits: Option<Vec<f32>>,
    /// Optional learned early-exit gate projection (`Ouro` / `Huginn` / `varloop`).
    pub exit_gate: Option<VarloopExitGateWeights>,
    /// Optional `MhcSinkhorn` multi-stream mixer for `SenseNova-Loop` mHC loops.
    pub mhc_mixer: Option<SenseNovaMhcMixer>,
}

fn build_schedule_from_looped_spec(
    spec: LoopedModelSpec,
    rms_norm_eps: f64,
    has_scalar_logits: bool,
) -> Result<(GenericLoopedSchedule, Option<MhcConfig>)> {
    if spec.num_physical_layers == 0
        || spec.core_start >= spec.core_end
        || spec.core_end > spec.num_physical_layers
    {
        return Err(Error::Config(format!(
            "LoopedModelSpec invalid core bounds {}..{} for num_physical_layers={}",
            spec.core_start, spec.core_end, spec.num_physical_layers
        )));
    }
    let mhc_cfg = match (spec.mhc_streams, spec.mhc_sinkhorn_iters) {
        (Some(streams), Some(iterations)) if streams >= 2 && iterations >= 1 => Some(MhcConfig {
            start: spec.core_start,
            end: spec.core_end,
            streams,
            iterations,
            pre_scale: spec.mhc_pre_scale.unwrap_or(ONE_F32),
            fixed_identity: false,
        }),
        _ => None,
    };
    let schedule = if spec.is_varloop {
        let min_p = spec.min_loop_steps.max(1);
        let max_p = spec.max_loop_steps.max(min_p);
        let exit_cfg = VarloopExitConfig {
            min_passes: min_p,
            max_passes: max_p,
            halt_epsilon: spec.halt_epsilon,
            rms_norm_eps: if rms_norm_eps.is_finite() && rms_norm_eps > 0.0 {
                rms_norm_eps
            } else {
                DEFAULT_VARLOOP_RMS_EPS
            },
            accumulate_weighted_hidden: spec.accumulate_weighted_hidden,
        };
        GenericLoopedSchedule::from_varloop(
            spec.num_physical_layers,
            spec.core_start,
            spec.core_end,
            exit_cfg,
        )?
    } else {
        let gate_kind = if let Some(cfg) = mhc_cfg {
            LoopGateKind::MhcSinkhorn { config: cfg }
        } else if has_scalar_logits {
            LoopGateKind::ScalarLogitGate
        } else {
            LoopGateKind::None
        };
        let core = LoopSegment::flat(
            spec.core_start,
            spec.core_end,
            spec.num_loop_steps.max(1),
            gate_kind,
        );
        GenericLoopedSchedule::from_asymmetric_segments(spec.num_physical_layers, vec![core])?
    };
    Ok((schedule, mhc_cfg))
}

const MHC_PREFIX_CANDIDATES: &[&str] = &["model.language_model.mhc", "model.mhc", "mhc"];
const MHC_LAYER_PREFIXES: &[&str] = &["model.language_model.layers.", "model.layers."];

fn load_mhc_mixer_from_safetensors(st: &SafeTensors, cfg: MhcConfig) -> Result<SenseNovaMhcMixer> {
    let mut triples: Vec<(String, String, String)> = MHC_PREFIX_CANDIDATES
        .iter()
        .map(|pfx| {
            (
                format!("{pfx}.pre_logits"),
                format!("{pfx}.post_logits"),
                format!("{pfx}.res_logits"),
            )
        })
        .collect();
    for lp in MHC_LAYER_PREFIXES {
        let base = format!("{lp}{}.attn_mhc", cfg.start);
        triples.push((
            format!("{base}.b_pre"),
            format!("{base}.b_post"),
            format!("{base}.b_res"),
        ));
    }
    for (pre_k, post_k, res_k) in &triples {
        if st.desc(pre_k).is_some() && st.desc(post_k).is_some() && st.desc(res_k).is_some() {
            let pre = load_tensor_as_f32(st, pre_k)?;
            let post = load_tensor_as_f32(st, post_k)?;
            let res = load_tensor_as_f32(st, res_k)?;
            return SenseNovaMhcMixer::from_logits(cfg, pre, post, &res);
        }
    }
    Err(Error::Tensor(format!(
        "Looped mHC Sinkhorn enabled (streams={}, start={}) but required mHC tensors (pre_logits/post_logits/res_logits or attn_mhc.b_{{pre,post,res}}) are missing from checkpoint",
        cfg.streams, cfg.start
    )))
}

fn sync_halted_pass_slot(
    phys_layer: &crate::model::DecoderLayer,
    h_halted: &[f32],
    layer_state: &mut LayerState,
    layer_scratch: &mut LayerTokenScratch<'_>,
) -> Result<()> {
    if !phys_layer.is_active() {
        return Ok(());
    }
    match (&phys_layer.attention, layer_state) {
        (crate::model::AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
            phys_layer
                .input_layernorm
                .forward(h_halted, layer_scratch.h_norm);
            let pos = cache.len();
            gqa.append_kv_only(layer_scratch.h_norm, pos, cache)
        }
        (crate::model::AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
            phys_layer
                .input_layernorm
                .forward(h_halted, layer_scratch.h_norm);
            let pos = cache.len();
            mla.forward(layer_scratch.h_norm, pos, cache, layer_scratch.h_attn);
            Ok(())
        }
        _ => Ok(()),
    }
}

impl ModelLoopedRuntime {
    /// Construct a [`ModelLoopedRuntime`] directly from a [`LoopedModelSpec`] with an optional
    /// pre-loaded [`SenseNovaMhcMixer`].
    ///
    /// # Errors
    /// Returns [`Error`] if `spec` layer bounds or pass counts are invalid, or if `mHC` Sinkhorn
    /// is enabled without providing `mhc_mixer`.
    pub fn from_spec_with_mhc(
        spec: LoopedModelSpec,
        rms_norm_eps: f64,
        mhc_mixer: Option<SenseNovaMhcMixer>,
    ) -> Result<Self> {
        let (schedule, mhc_cfg) = build_schedule_from_looped_spec(spec, rms_norm_eps, false)?;
        if mhc_cfg.is_some() && mhc_mixer.is_none() {
            return Err(Error::Config(
                "LoopedModelSpec enables mHC Sinkhorn mixing; real mHC weights must be provided via SenseNovaMhcMixer or SafeTensors".to_owned(),
            ));
        }
        Ok(Self {
            schedule,
            spec,
            step_embeddings: Vec::new(),
            scalar_logits: None,
            exit_gate: None,
            mhc_mixer,
        })
    }

    /// Construct a non-`mHC` [`ModelLoopedRuntime`] directly from a [`LoopedModelSpec`].
    ///
    /// # Errors
    /// Returns [`Error`] if `spec` layer bounds/pass counts are invalid or if `mHC` Sinkhorn is enabled.
    pub fn from_spec(spec: LoopedModelSpec, rms_norm_eps: f64) -> Result<Self> {
        Self::from_spec_with_mhc(spec, rms_norm_eps, None)
    }

    /// Load looped-runtime weights (`step_embeddings`, `early_exit_gate`, `loop_gate.logits`, and
    /// required `mHC` Sinkhorn logits when configured) from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if configured `mHC` tensors are missing or any loop tensor has an invalid
    /// shape or non-finite values.
    pub fn load_from_safetensors(st: &SafeTensors, model_spec: &ModelSpec) -> Result<Option<Self>> {
        let Some(&spec) = model_spec.quirks.looped_model() else {
            return Ok(None);
        };
        let hidden = model_spec.dims.hidden_size;
        let step_embeddings = if let Some(&name) = STEP_EMBED_CANDIDATES
            .iter()
            .find(|&&k| st.desc(k).is_some())
        {
            let flat = load_tensor_as_f32(st, name)?;
            if hidden == 0 || !flat.len().is_multiple_of(hidden) {
                return Err(Error::InvalidShape(format!(
                    "Looped step_embeddings '{name}' len {} not divisible by hidden_size {hidden}",
                    flat.len()
                )));
            }
            flat.chunks_exact(hidden).map(<[f32]>::to_vec).collect()
        } else {
            Vec::new()
        };

        let scalar_logits = if let Some(&name) = SCALAR_LOOP_GATE_CANDIDATES
            .iter()
            .find(|&&k| st.desc(k).is_some())
        {
            Some(load_tensor_as_f32(st, name)?)
        } else {
            None
        };

        let exit_gate = if let Some(&w_name) = EXIT_GATE_WEIGHT_CANDIDATES
            .iter()
            .find(|&&k| st.desc(k).is_some())
        {
            let w_exit = load_tensor_as_f32(st, w_name)?;
            let bias = if let Some(&b_name) = EXIT_GATE_BIAS_CANDIDATES
                .iter()
                .find(|&&k| st.desc(k).is_some())
            {
                let b_vec = load_tensor_as_f32(st, b_name)?;
                *b_vec.first().unwrap_or(&ZERO_F32)
            } else {
                ZERO_F32
            };
            Some(VarloopExitGateWeights::new(w_exit, bias, None)?)
        } else {
            None
        };

        let mut effective_spec = spec;
        if exit_gate.is_some() {
            effective_spec.is_varloop = true;
        }
        let (schedule, mhc_cfg) = build_schedule_from_looped_spec(
            effective_spec,
            model_spec.norm.eps,
            scalar_logits.is_some(),
        )?;
        let mhc_mixer = match mhc_cfg {
            Some(cfg) => Some(load_mhc_mixer_from_safetensors(st, cfg)?),
            None => None,
        };

        Ok(Some(Self {
            schedule,
            spec: effective_spec,
            step_embeddings,
            scalar_logits,
            exit_gate,
            mhc_mixer,
        }))
    }

    /// Return a cloned runtime with a different fixed/max loop step count `T >= 1`
    /// (rebuilding the unrolled [`GenericLoopedSchedule`]).
    ///
    /// # Errors
    /// Returns [`Error`] if `num_steps == 0` or exceeds [`super::MAX_SEGMENT_PASSES`].
    pub fn with_num_loop_steps(&self, num_steps: usize, rms_norm_eps: f64) -> Result<Self> {
        let mut updated = self.spec;
        updated.num_loop_steps = num_steps;
        updated.max_loop_steps = num_steps;
        updated.min_loop_steps = updated.min_loop_steps.min(num_steps).max(1);
        let (schedule, _) =
            build_schedule_from_looped_spec(updated, rms_norm_eps, self.scalar_logits.is_some())?;
        Ok(Self {
            schedule,
            spec: updated,
            step_embeddings: self.step_embeddings.clone(),
            scalar_logits: self.scalar_logits.clone(),
            exit_gate: self.exit_gate.clone(),
            mhc_mixer: self.mhc_mixer.clone(),
        })
    }

    /// Ensure `state.layers` holds one isolated [`LayerState`] per unrolled logical slot of
    /// [`Self::schedule`], so pass `p` never collides with pass `p - 1`'s KV/recurrent cache.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any schedule step references an out-of-range physical layer.
    pub fn ensure_logical_layer_states(&self, model: &Model, state: &mut ModelState) -> Result<()> {
        let needed = self.schedule.max_logical_layer_count();
        if state.layers.len() == needed {
            return Ok(());
        }
        let mut expanded = Vec::with_capacity(needed);
        for step in self.schedule.unrolled_steps() {
            let phys = model.layers.get(step.physical_layer).ok_or_else(|| {
                Error::Config(format!(
                    "ModelLoopedRuntime physical layer {} out of bounds (len={})",
                    step.physical_layer,
                    model.layers.len()
                ))
            })?;
            expanded.push(LayerState::for_layer(phys));
        }
        state.layers = expanded;
        state.prev_topk.resize(needed, None);
        state.prev_prev_topk.resize(needed, None);
        state.layer_m_in.resize(needed, Vec::new());
        Ok(())
    }

    fn apply_inter_pass_mix(
        &self,
        pass: usize,
        h_init_core: &[f32],
        h_cur: &mut [f32],
    ) -> Result<()> {
        if pass == 0 {
            return Ok(());
        }
        let hidden_dim = h_cur.len();
        if let Some(ref logits) = self.scalar_logits
            && let Some(&logit) = logits.get(pass - 1)
        {
            let g = stable_sigmoid(logit);
            let one_minus_g = ONE_F32 - g;
            for (dst, &h0) in h_cur.iter_mut().zip(h_init_core.iter()) {
                *dst = g.mul_add(*dst, one_minus_g * h0);
            }
        } else if let Some(ref mixer) = self.mhc_mixer {
            let streams = mixer.config().streams;
            let mut expanded = Vec::with_capacity(streams * hidden_dim);
            for s_idx in 0..streams {
                let src = if s_idx == 0 { &*h_cur } else { h_init_core };
                expanded.extend_from_slice(src);
            }
            let mut branch = vec![ZERO_F32; hidden_dim];
            mixer.pre_read(&expanded, hidden_dim, &mut branch)?;
            let mut mixed_streams = vec![ZERO_F32; expanded.len()];
            mixer.res_post_write(&expanded, &branch, hidden_dim, &mut mixed_streams)?;
            let inv_s = ONE_F32 / crate::modules::dim_to_f32_checked(streams);
            h_cur.fill(ZERO_F32);
            for chunk in mixed_streams.chunks_exact(hidden_dim) {
                for (dst, &sv) in h_cur.iter_mut().zip(chunk.iter()) {
                    *dst = sv.mul_add(inv_s, *dst);
                }
            }
        }
        Ok(())
    }

    /// Execute embedding lookup, multi-pass looped decoder layers with per-pass isolated KV/recurrent
    /// slots, optional step embeddings / `mHC` / early-exit gating, and final `RMSNorm` across `tokens`.
    ///
    /// # Errors
    /// Returns [`Error`] on empty `tokens`, out-of-bounds physical layers, or invalid shapes.
    pub fn forward_model_tokens(
        &self,
        model: &Model,
        tokens: &[u32],
        state: &mut ModelState,
    ) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Config("forward called with no tokens".to_owned()));
        }
        self.ensure_logical_layer_states(model, state)?;
        let hidden_dim = model.config.hidden_size;
        let total_elems = tokens.len().saturating_mul(hidden_dim);
        state.ensure_scratch_capacity(total_elems);

        let embed_mult = model.embedding_multiplier();
        let res_mult = model.residual_multiplier();
        let ModelState {
            ref mut layers,
            ref mut prev_topk,
            ref mut prev_prev_topk,
            ref mut topk_recycle_pool,
            ref mut layer_m_in,
            ref mut h,
            ref mut h_norm,
            ref mut h_attn,
            ref mut m_in,
            ref mut h_mlp,
            ref mut last_hidden,
            ref mut final_normed,
            ..
        } = *state;

        let h_cur = scratch_slice(h, hidden_dim, SCRATCH_H)?;
        let h_norm_batch = scratch_slice(h_norm, total_elems, SCRATCH_H_NORM)?;
        let last_hidden_slice = scratch_slice(last_hidden, hidden_dim, SCRATCH_LAST_HIDDEN)?;
        let mut layer_scratch = LayerTokenScratch {
            h_norm: scratch_slice(final_normed, hidden_dim, SCRATCH_FINAL_NORMED)?,
            h_attn: scratch_slice(h_attn, hidden_dim, SCRATCH_H_ATTN)?,
            m_in: scratch_slice(m_in, hidden_dim, SCRATCH_M_IN)?,
            h_mlp: scratch_slice(h_mlp, hidden_dim, SCRATCH_H_MLP)?,
        };

        let mut h_init_core = vec![ZERO_F32; hidden_dim];
        let mut weighted_acc = vec![ZERO_F32; hidden_dim];

        for (&tok, out_norm_row) in tokens.iter().zip(h_norm_batch.chunks_exact_mut(hidden_dim)) {
            model
                .word_embeddings
                .embed_gather(core::slice::from_ref(&tok), None, h_cur)?;
            if let Some(mult) = embed_mult {
                for v in h_cur.iter_mut() {
                    *v *= mult;
                }
            }

            let mut slot_cursor = 0usize;
            for seg in self.schedule.segments() {
                let seg_layers = seg.end.saturating_sub(seg.start);
                h_init_core.copy_from_slice(h_cur);
                let mut tracker = match seg.gate_kind {
                    LoopGateKind::VarloopExit(cfg) => Some(VarloopHaltTracker::new(cfg)?),
                    _ => None,
                };
                let accumulate_act = matches!(
                    seg.gate_kind,
                    LoopGateKind::VarloopExit(cfg) if cfg.accumulate_weighted_hidden
                );
                if accumulate_act {
                    weighted_acc.fill(ZERO_F32);
                }

                let mut executed_passes = 0usize;
                for pass in 0..seg.passes {
                    self.apply_inter_pass_mix(pass, &h_init_core, h_cur)?;

                    if seg.passes > 1
                        && let Some(step_emb) = self.step_embeddings.get(pass)
                    {
                        for (dst, &ev) in h_cur.iter_mut().zip(step_emb.iter()) {
                            *dst += ev;
                        }
                    }

                    for phys_idx in seg.start..seg.end {
                        let logical_slot = slot_cursor
                            .saturating_add(pass.saturating_mul(seg_layers))
                            .saturating_add(phys_idx.saturating_sub(seg.start));
                        let phys_layer = model.layers.get(phys_idx).ok_or_else(|| {
                            Error::Config(format!("looped physical layer {phys_idx} out of bounds"))
                        })?;
                        if !phys_layer.is_active() {
                            continue;
                        }
                        let layer_state = layers.get_mut(logical_slot).ok_or_else(|| {
                            Error::Config(format!(
                                "looped logical slot {logical_slot} missing execution state"
                            ))
                        })?;
                        phys_layer.forward_token(
                            h_cur,
                            layer_state,
                            res_mult,
                            &mut layer_scratch,
                        )?;
                        record_cpu_layer_moe_routing(
                            &phys_layer.mlp,
                            logical_slot,
                            layer_scratch.m_in,
                            (1, hidden_dim),
                            (layer_m_in, topk_recycle_pool),
                            prev_topk,
                            prev_prev_topk,
                        );
                        Model::apply_t1_guard_bound(
                            h_cur,
                            &model.clip_guard_counter,
                            model.hidden_clip,
                        );
                    }
                    executed_passes += 1;

                    if let (Some(trk), LoopGateKind::VarloopExit(cfg)) =
                        (tracker.as_mut(), &seg.gate_kind)
                    {
                        let p_exit = match &self.exit_gate {
                            Some(gate) => gate.exit_probability(h_cur, cfg.rms_norm_eps)?,
                            None => {
                                if executed_passes >= cfg.max_passes {
                                    ONE_F32
                                } else {
                                    ZERO_F32
                                }
                            }
                        };
                        let decision = trk.observe_pass(p_exit);
                        if accumulate_act {
                            for (acc, &hv) in weighted_acc.iter_mut().zip(h_cur.iter()) {
                                *acc = decision.step_weight.mul_add(hv, *acc);
                            }
                        }
                        if decision.halted {
                            if accumulate_act {
                                h_cur.copy_from_slice(&weighted_acc);
                            }
                            for rem_pass in (pass + 1)..seg.passes {
                                for phys_idx in seg.start..seg.end {
                                    let logical_slot = slot_cursor
                                        .saturating_add(rem_pass.saturating_mul(seg_layers))
                                        .saturating_add(phys_idx.saturating_sub(seg.start));
                                    let phys_layer =
                                        model.layers.get(phys_idx).ok_or_else(|| {
                                            Error::Config(format!(
                                                "looped physical layer {phys_idx} out of bounds"
                                            ))
                                        })?;
                                    let layer_state =
                                        layers.get_mut(logical_slot).ok_or_else(|| {
                                            Error::Config(format!(
                                                "looped logical slot {logical_slot} missing execution state"
                                            ))
                                        })?;
                                    sync_halted_pass_slot(
                                        phys_layer,
                                        h_cur,
                                        layer_state,
                                        &mut layer_scratch,
                                    )?;
                                }
                            }
                            break;
                        }
                    }
                }
                slot_cursor = slot_cursor.saturating_add(seg.passes.saturating_mul(seg_layers));
            }
            model.norm.forward(h_cur, out_norm_row);
        }
        last_hidden_slice.copy_from_slice(h_cur);
        Ok(())
    }
}
