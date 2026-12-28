//! Unrolling of weight-shared looped layer stacks (`Nanbeige4.3`) into logical decoder layers.
//!
//! Every pass gets its own logical layer, plan and execution state (hence its own KV cache).
//! Weights stay shared: host tensors are reference-counted and the device weight cache uploads
//! each physical layer once.

use std::sync::Arc;

use flm_common::{Error, LayerIdx, Result, sampling::f64_to_f32_lossy, spec::StackLoopSpec};

use super::{MlpModule, Model};
use crate::{
    constants::RMS_NORM_EPS_DEFAULT,
    loader::ActiveLayerMask,
    modules::{mixer_stack::MixerStackRuntime, norm::RmsNorm},
};

const UNIT_WEIGHT: f32 = 1.0;

impl Model {
    /// Expand a model loaded with one entry per physical layer into one entry per executed layer.
    ///
    /// Models without a pending looped stack are returned unchanged.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the looped stack is inconsistent with the loaded layers, if it
    /// contains `MoE` layers or per-layer runtime extensions, or if only part of it was loaded.
    pub fn with_unrolled_stack_loop(mut self, mask: ActiveLayerMask) -> Result<Self> {
        let Some(stack) = self.spec.pending_stack_loop().copied() else {
            return Ok(self);
        };
        if !matches!(mask, ActiveLayerMask::All) {
            return Err(Error::Config(
                "a looped layer stack cannot be split across devices by layer range".to_owned(),
            ));
        }
        if self.arch_ext.is_some()
            || self.layers.len() != stack.num_physical_layers
            || self
                .layers
                .iter()
                .any(|l| matches!(l.mlp, MlpModule::Moe(_)) || l.prerouter.is_some())
        {
            return Err(Error::Config(format!(
                "looped layer stack {stack:?} requires {} loaded dense layers without per-layer extensions, got {}",
                stack.num_physical_layers,
                self.layers.len()
            )));
        }
        let spec = self.spec.clone().into_unrolled()?;
        self.layers = spec
            .layers
            .iter()
            .enumerate()
            .map(|(logical, plan)| {
                let source = stack.physical_layer(logical);
                let mut layer = self.layers.get(source).cloned().ok_or_else(|| {
                    Error::Config(format!("looped layer stack references layer {source}"))
                })?;
                layer.layer_idx = LayerIdx::new(logical);
                layer.plan = *plan;
                Ok(layer)
            })
            .collect::<Result<Vec<_>>>()?;
        self.plans.clone_from(&spec.layers);
        self.config.num_hidden_layers = spec.layers.len();
        self.config.cached_spec = Some(spec.clone());
        self.spec = spec;
        Ok(self)
    }

    /// Attach the runtime of a single-mixer block stack; `None` leaves the model unchanged.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the stack does not fit the model's layer plan or if only part
    /// of the model was loaded.
    pub fn with_mixer_stack(
        mut self,
        stack: Option<Arc<MixerStackRuntime>>,
        mask: ActiveLayerMask,
    ) -> Result<Self> {
        if let Some(ref runtime) = stack
            && (runtime.num_stateful_blocks() != self.layers.len()
                || !matches!(mask, ActiveLayerMask::All))
        {
            return Err(Error::Config(format!(
                "a mixer stack with {} stateful blocks cannot run {} planned layers under {mask:?}",
                runtime.num_stateful_blocks(),
                self.layers.len()
            )));
        }
        self.mixer_stack = stack;
        Ok(self)
    }

    /// The looped layer stack once [`Self::with_unrolled_stack_loop`] has expanded it.
    #[must_use]
    pub fn unrolled_stack_loop(&self) -> Option<&StackLoopSpec> {
        self.spec
            .quirks
            .stack_loop()
            .filter(|s| self.layers.len() == s.num_logical_layers())
    }

    /// Checkpoint layer whose weights the executed layer `layer_idx` uses.
    #[must_use]
    pub fn weight_layer(&self, layer_idx: usize) -> usize {
        match self.unrolled_stack_loop() {
            Some(stack) => stack.physical_layer(layer_idx),
            None => layer_idx,
        }
    }

    /// Sum of resident weight bytes across all active decoder layers (`L162.C.1`).
    #[must_use]
    pub fn active_layer_weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .enumerate()
            .filter(|(idx, layer)| layer.is_active() && self.weight_layer(*idx) == *idx)
            .map(|(_, layer)| layer.resident_weight_bytes())
            .sum::<usize>()
            .saturating_add(
                self.mixer_stack
                    .as_ref()
                    .map_or(0, |stack| stack.resident_weight_bytes()),
            )
    }

    /// Whether the final norm runs on the residual stream between passes of a looped stack.
    #[must_use]
    pub fn normalizes_between_loops(&self) -> bool {
        (0..self.layers.len()).any(|l| self.normalizes_after(LayerIdx::new(l)))
    }

    /// Whether the final norm runs on the residual stream after executed layer `layer_idx`.
    #[must_use]
    pub fn normalizes_after(&self, layer_idx: LayerIdx) -> bool {
        self.unrolled_stack_loop()
            .is_some_and(|s| s.normalizes_after(layer_idx.get()))
    }

    /// Derive the embedding norm and final logit cap of `Muse-Glimmer` from the installed spec.
    pub(super) fn sync_muse_glimmer_spec(&mut self) {
        if let Some(glimmer) = self.spec.quirks.muse_glimmer() {
            let hidden = self.spec.dims.hidden_size;
            let eps = f64_to_f32_lossy(glimmer.embedding_norm_eps, RMS_NORM_EPS_DEFAULT);
            self.embedding_norm = Some(RmsNorm::new(hidden, eps, vec![UNIT_WEIGHT; hidden]));
            self.final_logit_softcapping = Some(glimmer.final_logit_softcapping);
        }
    }

    /// Turn raw embedding rows into the input of the first layer: the architecture's embedding
    /// multiplier, then the weightless embedding norm of `Muse-Glimmer`.
    pub fn finish_embedding(&self, h: &mut [f32]) {
        if let Some(mult) = self.embedding_multiplier() {
            for v in h.iter_mut() {
                *v *= mult;
            }
        }
        if let Some(norm) = self.embedding_norm() {
            norm.forward_batch_inplace(h, h.len().div_euclid(norm.dim.max(1)));
        }
    }

    /// The weightless `RMSNorm` applied to token embeddings, expressed with unit weights.
    #[must_use]
    pub const fn embedding_norm(&self) -> Option<&RmsNorm> {
        self.embedding_norm.as_ref()
    }

    /// Finish one executed decoder layer on the host: Trap T1 guard on every token row of `h`,
    /// then the final norm when `layer_idx` ends a non-final pass of a looped stack.
    pub fn finish_layer_residual(&self, layer_idx: LayerIdx, h: &mut [f32]) {
        let hidden = self.config.hidden_size.max(1);
        let normalize = self.normalizes_after(layer_idx);
        for row in h.chunks_exact_mut(hidden) {
            Self::apply_t1_guard_bound(row, &self.clip_guard_counter, self.hidden_clip);
            if normalize {
                self.norm.forward_inplace(row);
            }
        }
    }
}
