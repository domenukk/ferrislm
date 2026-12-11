//! ABA-safe cached `Model` `LoRA` turn binding, zero-allocation `aLoRA` decode step resolution,
//! prefill boundary splitting, and unified CPU/GPU `lm_head` execution (`L179.A`).

use std::{
    cmp::Ordering,
    collections::HashMap,
    sync::{Arc, Mutex},
};

use flm_common::{Error, Result};
use flm_engine::SessionState;
use flm_model::Model;
use sha2::{Digest, Sha256};

use super::{
    AdapterInfo,
    layer_attach::{build_model_with_bound_lora, validate_resolved_for_model},
    low_rank::{LoraEvalScratch, LoraProjectionKind},
};
use crate::prefix_cache::{AdapterIdentity, AdapterSetDigest};

const MAX_CACHED_BOUND_MODELS: usize = 16;
const SET_DIGEST_DOMAIN_TAG: &[u8] = b"flm.lora.active_set.v2:";
const SOFTCAP_MIN_POSITIVE: f32 = 0.0;

/// Projection subset selector when computing canonical [`AdapterIdentity`] digests (`L179.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdapterSubsetScope {
    /// Include all active adapters (`layer` and `lm_head` projections).
    AllActive,
    /// Include only active adapters contributing enabled decoder layer projections.
    LayerProjectionsOnly,
}

impl AdapterSubsetScope {
    #[must_use]
    fn includes(self, adapter: &AdapterInfo) -> bool {
        match self {
            Self::AllActive => adapter.has_layer_projections() || adapter.has_lm_head_projections(),
            Self::LayerProjectionsOnly => adapter.has_layer_projections(),
        }
    }
}

fn normalize_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

fn cmp_canonical_entry(lhs: &(AdapterInfo, f32), rhs: &(AdapterInfo, f32)) -> Ordering {
    lhs.0
        .name
        .as_str()
        .cmp(rhs.0.name.as_str())
        .then_with(|| {
            lhs.0
                .content_digest_sha256
                .cmp(&rhs.0.content_digest_sha256)
        })
        .then_with(|| normalize_f32_bits(lhs.1).cmp(&normalize_f32_bits(rhs.1)))
}

/// Zero-allocation streaming SHA-256 identity computation over a canonically pre-sorted
/// `(AdapterInfo, scale)` slice (`L179.A`).
fn hash_presorted_subset(
    presorted: &[(AdapterInfo, f32)],
    scope: AdapterSubsetScope,
    is_active_for_span: impl Fn(&AdapterInfo) -> bool,
) -> AdapterIdentity {
    let mut hasher = Sha256::new();
    let mut any = false;
    for (adapter, scale) in presorted {
        if !adapter.is_active || !scale.is_finite() || *scale == 0.0 {
            continue;
        }
        if !scope.includes(adapter) || !is_active_for_span(adapter) {
            continue;
        }
        if !any {
            hasher.update(SET_DIGEST_DOMAIN_TAG);
            any = true;
        }
        let name_bytes = adapter.name.as_bytes();
        hasher.update((name_bytes.len() as u64).to_le_bytes());
        hasher.update(name_bytes);
        hasher.update(adapter.content_digest_sha256);
        hasher.update(normalize_f32_bits(*scale).to_le_bytes());
    }
    if !any {
        return AdapterIdentity::none();
    }
    AdapterIdentity::from_digest(AdapterSetDigest::from_raw(hasher.finalize().into()))
}

/// Compute the canonical [`AdapterIdentity`] for `resolved` restricted to `scope`.
#[must_use]
pub fn compute_subset_identity(
    resolved: &[(AdapterInfo, f32)],
    context_tokens: Option<&[u32]>,
    scope: AdapterSubsetScope,
) -> AdapterIdentity {
    let mut entries: Vec<(&str, [u8; 32], u32)> = Vec::new();
    for (adapter, scale) in resolved {
        if !adapter.is_active || !scale.is_finite() || *scale == 0.0 {
            continue;
        }
        if !scope.includes(adapter) {
            continue;
        }
        if let Some(tokens) = context_tokens
            && adapter.activation.activation_start_pos(tokens).is_none()
        {
            continue;
        }
        entries.push((
            adapter.name.as_str(),
            adapter.content_digest_sha256,
            normalize_f32_bits(*scale),
        ));
    }
    if entries.is_empty() {
        return AdapterIdentity::none();
    }
    entries.sort_by(|a, b| {
        a.0.cmp(b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut hasher = Sha256::new();
    hasher.update(SET_DIGEST_DOMAIN_TAG);
    for (name, content_sha, scale_bits) in entries {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(content_sha);
        hasher.update(scale_bits.to_le_bytes());
    }
    AdapterIdentity::from_digest(AdapterSetDigest::from_raw(hasher.finalize().into()))
}

/// Compute the canonical [`AdapterIdentity`] for a resolved `(AdapterInfo, scale)` slice.
///
/// Incorporates every active adapter's name, 32-byte content/configuration SHA-256 digest, and
/// exact IEEE-754 scale bits so hot-reloading an adapter under the same name or changing its
/// scale always yields a distinct [`AdapterSetDigest`].
#[must_use]
pub fn adapter_identity_for_resolved(
    resolved: &[(AdapterInfo, f32)],
    context_tokens: Option<&[u32]>,
) -> AdapterIdentity {
    compute_subset_identity(resolved, context_tokens, AdapterSubsetScope::AllActive)
}

fn bound_model_matches_base(bound: &Model, base: &Model) -> bool {
    let weights_match = bound.lora_base_graph_weights.as_ref().is_none_or(|weak| {
        std::ptr::eq(weak.as_ptr(), Arc::as_ptr(&base.cached_graph_weights))
            && weak.strong_count() > 0
    });
    let scale_match =
        bound.logit_scale().map(normalize_f32_bits) == base.logit_scale().map(normalize_f32_bits);
    let gemma4_match = match (&bound.gemma4_ext, &base.gemma4_ext) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    weights_match && scale_match && gemma4_match
}

/// Collision-free cache key pairing the live `cached_graph_weights` pointer + monotonic
/// [`Model::instance_id`] + head transform state with the active [`AdapterSetDigest`] (`L179.A`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CachedBoundModelKey {
    base_weights_ptr: usize,
    base_instance_id: u64,
    logit_scale_bits: Option<u32>,
    gemma4_ext_ptr: usize,
    adapter_digest: AdapterSetDigest,
}

#[derive(Debug)]
struct CachedBoundModelEntry {
    base_weights_guard: std::sync::Weak<std::sync::OnceLock<Arc<flm_model::model::GraphWeights>>>,
    model: Arc<Model>,
    last_used_tick: u64,
}

impl CachedBoundModelEntry {
    fn matches_live_base(&self, base: &Model) -> bool {
        std::ptr::eq(
            self.base_weights_guard.as_ptr(),
            Arc::as_ptr(&base.cached_graph_weights),
        ) && self.base_weights_guard.strong_count() > 0
            && bound_model_matches_base(&self.model, base)
    }
}

#[derive(Debug, Default)]
struct ModelLoraCacheInner {
    map: HashMap<CachedBoundModelKey, CachedBoundModelEntry>,
    next_tick: u64,
}

impl ModelLoraCacheInner {
    const fn advance_tick(&mut self) -> u64 {
        self.next_tick = self.next_tick.wrapping_add(1);
        self.next_tick
    }
}

#[derive(Debug, Default)]
pub(super) struct ModelLoraCache {
    entries: Mutex<ModelLoraCacheInner>,
}

impl ModelLoraCache {
    pub(super) fn clear(&self) {
        match self.entries.lock() {
            Ok(mut guard) => guard.map.clear(),
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "ModelLoraCache lock poisoned on clear; recovering");
                poisoned.into_inner().map.clear();
            }
        }
    }

    pub(super) fn live_entry_count(&self) -> usize {
        match self.entries.lock() {
            Ok(mut guard) => {
                guard
                    .map
                    .retain(|_, entry| entry.base_weights_guard.strong_count() > 0);
                guard.map.len()
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "ModelLoraCache lock poisoned on live_entry_count; recovering");
                let mut guard = poisoned.into_inner();
                guard
                    .map
                    .retain(|_, entry| entry.base_weights_guard.strong_count() > 0);
                guard.map.len()
            }
        }
    }

    fn get_or_build_filtered(
        &self,
        base: &Model,
        digest: AdapterSetDigest,
        presorted: &[(AdapterInfo, f32)],
        is_active_for_span: impl Fn(&AdapterInfo) -> bool,
    ) -> Result<Arc<Model>> {
        let key = CachedBoundModelKey {
            base_weights_ptr: Arc::as_ptr(&base.cached_graph_weights) as usize,
            base_instance_id: base.instance_id(),
            logit_scale_bits: base.logit_scale().map(normalize_f32_bits),
            gemma4_ext_ptr: base
                .gemma4_ext
                .as_ref()
                .map_or(0, |ext| Arc::as_ptr(ext) as usize),
            adapter_digest: digest,
        };
        {
            let mut guard = self.entries.lock().map_err(|err| {
                Error::Compute(format!("ModelLoraCache lock poisoned on read: {err}"))
            })?;
            let hit_tick = guard.advance_tick();
            if let Some(existing) = guard.map.get_mut(&key)
                && existing.matches_live_base(base)
            {
                existing.last_used_tick = hit_tick;
                return Ok(Arc::clone(&existing.model));
            }
            guard
                .map
                .retain(|_, entry| entry.base_weights_guard.strong_count() > 0);
        }
        let active_refs: Vec<(&AdapterInfo, f32)> = presorted
            .iter()
            .filter(|(a, _)| AdapterSubsetScope::AllActive.includes(a) && is_active_for_span(a))
            .map(|(a, s)| (a, *s))
            .collect();
        let built = Arc::new(build_model_with_bound_lora(base, &active_refs, digest)?);
        let mut guard = self.entries.lock().map_err(|err| {
            Error::Compute(format!("ModelLoraCache lock poisoned on insert: {err}"))
        })?;
        guard
            .map
            .retain(|_, entry| entry.base_weights_guard.strong_count() > 0);
        let insert_tick = guard.advance_tick();
        if let Some(raced) = guard.map.get_mut(&key)
            && raced.matches_live_base(base)
        {
            raced.last_used_tick = insert_tick;
            return Ok(Arc::clone(&raced.model));
        }
        if guard.map.len() >= MAX_CACHED_BOUND_MODELS
            && let Some(evict_key) = guard
                .map
                .iter()
                .min_by_key(|(_, entry)| entry.last_used_tick)
                .map(|(k, _)| *k)
        {
            guard.map.remove(&evict_key);
        }
        guard.map.insert(
            key,
            CachedBoundModelEntry {
                base_weights_guard: Arc::downgrade(&base.cached_graph_weights),
                model: Arc::clone(&built),
                last_used_tick: insert_tick,
            },
        );
        drop(guard);
        Ok(built)
    }
}

/// Borrowed base model or cached adapter-bound model returned for a token span.
#[derive(Debug)]
pub enum ActiveLoraModel<'a> {
    /// Base model (no `LoRA` projections active for this span).
    Base(&'a Model),
    /// Shallow-cloned cached model with active layer and `lm_head` `LoraDelta`s + zero-copy GPU
    /// [`flm_model::model::GraphWeights`] overlay attached.
    Bound(Arc<Model>),
}

impl std::ops::Deref for ActiveLoraModel<'_> {
    type Target = Model;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Base(base) => base,
            Self::Bound(bound) => bound,
        }
    }
}

/// Input parameters for a single `LoRA`-aware prefill sub-chunk.
#[derive(Debug)]
pub struct LoraPrefillChunk<'a> {
    /// Full prompt token sequence of the current turn (`0..prompt_len`).
    pub full_prompt_tokens: &'a [u32],
    /// Absolute starting token offset of `chunk` within `full_prompt_tokens`.
    pub chunk_start_pos: usize,
    /// Contiguous token slice to evaluate in this sub-chunk.
    pub chunk: &'a [u32],
    /// Prefill chunking block size.
    pub chunk_size: flm_engine::PrefillChunkSize,
    /// Optional destination logits buffer populated when this is a final chunk.
    pub out_logits: Option<&'a mut [f32]>,
}

/// Validated per-turn `LoRA` / `aLoRA` execution binding for prefill and decode.
#[derive(Debug, Clone)]
pub struct LoraTurnBinding {
    /// Canonically sorted non-zero active `(AdapterInfo, scale)` entries.
    resolved: Vec<(AdapterInfo, f32)>,
    cache: Arc<ModelLoraCache>,
    unconditional_model: Option<Arc<Model>>,
    has_layer_pairs: bool,
    has_lm_head_pairs: bool,
    has_conditional_activation: bool,
    max_lm_head_rank: usize,
}

impl LoraTurnBinding {
    /// Empty no-op binding executing pure base model weights.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            resolved: Vec::new(),
            cache: Arc::new(ModelLoraCache::default()),
            unconditional_model: None,
            has_layer_pairs: false,
            has_lm_head_pairs: false,
            has_conditional_activation: false,
            max_lm_head_rank: 0,
        }
    }

    pub(super) fn build(
        base: &Model,
        resolved: Vec<(AdapterInfo, f32)>,
        cache: Arc<ModelLoraCache>,
    ) -> Result<Self> {
        validate_resolved_for_model(base, &resolved)?;
        let mut active: Vec<(AdapterInfo, f32)> = resolved
            .into_iter()
            .filter(|(a, s)| a.is_active && s.is_finite() && *s != 0.0)
            .collect();
        active.sort_by(cmp_canonical_entry);

        let has_layer_pairs = active.iter().any(|(a, _)| a.has_layer_projections());
        let has_lm_head_pairs = active.iter().any(|(a, _)| a.has_lm_head_projections());
        let has_conditional_activation = active
            .iter()
            .any(|(a, _)| a.activation.is_after_invocation());
        let max_lm_head_rank = active
            .iter()
            .flat_map(|(a, _)| a.pairs().iter())
            .filter(|p| matches!(p.kind, LoraProjectionKind::LmHead))
            .map(|p| p.rank)
            .fold(0_usize, usize::max);

        let unconditional_model = if (has_layer_pairs || has_lm_head_pairs)
            && !has_conditional_activation
        {
            let full_id =
                hash_presorted_subset(&active, AdapterSubsetScope::AllActive, |adapter| {
                    adapter.is_active
                });
            if full_id.is_active() {
                Some(
                    cache.get_or_build_filtered(base, full_id.digest(), &active, |adapter| {
                        adapter.is_active
                    })?,
                )
            } else {
                None
            }
        } else {
            None
        };

        Ok(Self {
            resolved: active,
            cache,
            unconditional_model,
            has_layer_pairs,
            has_lm_head_pairs,
            has_conditional_activation,
            max_lm_head_rank,
        })
    }

    /// Returns `true` when no non-zero adapter is active for this request.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.resolved.is_empty()
    }

    /// Returns `true` when at least one active adapter binds transformer layer projections.
    #[must_use]
    pub const fn has_layer_adapters(&self) -> bool {
        self.has_layer_pairs
    }

    /// Returns `true` when at least one active adapter binds an `lm_head` projection.
    #[must_use]
    pub const fn has_lm_head_adapters(&self) -> bool {
        self.has_lm_head_pairs
    }

    /// Preallocate `scratch` once ahead of steady-state decode for `hidden_size`.
    pub fn prepare_scratch(&self, hidden_size: usize, scratch: &mut LoraEvalScratch) {
        if self.has_lm_head_pairs {
            scratch.prepare(hidden_size, self.max_lm_head_rank);
        }
    }

    /// Compute the canonical [`AdapterIdentity`] active over `context_tokens` (zero heap alloc).
    #[must_use]
    pub fn adapter_identity(&self, context_tokens: Option<&[u32]>) -> AdapterIdentity {
        self.subset_identity(context_tokens, AdapterSubsetScope::AllActive)
    }

    /// Compute the canonical [`AdapterIdentity`] for `scope` over `context_tokens` (zero heap alloc).
    #[must_use]
    pub fn subset_identity(
        &self,
        context_tokens: Option<&[u32]>,
        scope: AdapterSubsetScope,
    ) -> AdapterIdentity {
        hash_presorted_subset(&self.resolved, scope, |adapter| match context_tokens {
            Some(tokens) => adapter.activation.activation_start_pos(tokens).is_some(),
            None => true,
        })
    }

    /// Earliest token offset in `prompt_tokens` where any adapter in this binding activates.
    #[must_use]
    pub fn earliest_activation_pos(&self, prompt_tokens: &[u32]) -> Option<usize> {
        let mut earliest: Option<usize> = None;
        for (adapter, _scale) in &self.resolved {
            if let Some(pos) = adapter.activation.activation_start_pos(prompt_tokens) {
                earliest = Some(earliest.map_or(pos, |prev| prev.min(pos)));
            }
        }
        earliest
    }

    /// Resolve the [`Model`] (carrying both active layer and `lm_head` deltas plus zero-copy GPU
    /// `GraphWeights` overlay) to execute for `context_tokens`.
    ///
    /// # Errors
    /// Returns [`Error`] if building a conditional `aLoRA` model view fails.
    pub fn model_for_context<'a>(
        &self,
        base: &'a Model,
        context_tokens: &[u32],
    ) -> Result<ActiveLoraModel<'a>> {
        if !self.has_layer_pairs && !self.has_lm_head_pairs {
            return Ok(ActiveLoraModel::Base(base));
        }
        if let Some(ref model) = self.unconditional_model
            && bound_model_matches_base(model, base)
        {
            return Ok(ActiveLoraModel::Bound(Arc::clone(model)));
        }
        let active_id =
            hash_presorted_subset(&self.resolved, AdapterSubsetScope::AllActive, |adapter| {
                adapter
                    .activation
                    .activation_start_pos(context_tokens)
                    .is_some()
            });
        if !active_id.is_active() {
            return Ok(ActiveLoraModel::Base(base));
        }
        let bound = self.cache.get_or_build_filtered(
            base,
            active_id.digest(),
            &self.resolved,
            |adapter| {
                adapter
                    .activation
                    .activation_start_pos(context_tokens)
                    .is_some()
            },
        )?;
        Ok(ActiveLoraModel::Bound(bound))
    }

    /// Resolve the [`Model`] for a decode step appending `next_token` to `prior_history` with zero
    /// per-token heap allocations in steady state (including conditional `aLoRA` boundary scans).
    ///
    /// # Errors
    /// Returns [`Error`] if building a newly-triggered conditional `aLoRA` model view fails.
    pub fn model_for_decode_step<'a>(
        &self,
        base: &'a Model,
        prior_history: &[u32],
        next_token: u32,
    ) -> Result<ActiveLoraModel<'a>> {
        if !self.has_layer_pairs && !self.has_lm_head_pairs {
            return Ok(ActiveLoraModel::Base(base));
        }
        if let Some(ref model) = self.unconditional_model
            && bound_model_matches_base(model, base)
        {
            return Ok(ActiveLoraModel::Bound(Arc::clone(model)));
        }
        if !self.has_conditional_activation {
            return self.model_for_context(base, prior_history);
        }
        let is_active = |adapter: &AdapterInfo| {
            adapter
                .activation
                .is_active_after_appending(prior_history, next_token)
        };
        let active_id =
            hash_presorted_subset(&self.resolved, AdapterSubsetScope::AllActive, is_active);
        if !active_id.is_active() {
            return Ok(ActiveLoraModel::Base(base));
        }
        let bound = self.cache.get_or_build_filtered(
            base,
            active_id.digest(),
            &self.resolved,
            is_active,
        )?;
        Ok(ActiveLoraModel::Bound(bound))
    }

    /// Apply any active `lm_head` low-rank `LoRA` deltas onto precomputed base `logits` when `model`
    /// does not already carry a fused [`Model::lm_head_lora`] (no-op when `model.lm_head_lora` is
    /// `Some`, as `Model::forward` and `Model::record_head` already applied the exact delta on
    /// CPU/GPU before softcap, repetition penalty, and inline argmax).
    ///
    /// # Errors
    /// Returns [`Error`] if hidden state cannot be read or dimensions mismatch.
    pub fn apply_lm_head_for_context(
        &self,
        model: &Model,
        session: &mut SessionState,
        logits: &mut [f32],
        context_tokens: &[u32],
        scratch: &mut LoraEvalScratch,
    ) -> Result<()> {
        if !self.has_lm_head_pairs || model.lm_head_lora.is_some() {
            return Ok(());
        }
        let any_active_now = self.resolved.iter().any(|(a, _)| {
            a.has_lm_head_projections()
                && a.activation.activation_start_pos(context_tokens).is_some()
        });
        if !any_active_now {
            return Ok(());
        }
        let hidden_size = model.config.hidden_size;
        let vocab_size = model.config.vocab_size;
        let logits_len = logits.len();
        let logits_slice = logits.get_mut(..vocab_size).ok_or_else(|| {
            Error::InvalidShape(format!(
                "Logits buffer length {logits_len} is smaller than model vocab_size {vocab_size}"
            ))
        })?;

        if let Some(ref gpu) = session.gpu_state {
            session.model_state.last_hidden.resize(hidden_size, 0.0_f32);
            let dst = session
                .model_state
                .last_hidden
                .get_mut(..hidden_size)
                .ok_or_else(|| {
                    Error::InvalidShape(format!(
                        "Failed sizing last_hidden scratch to hidden_size {hidden_size}"
                    ))
                })?;
            gpu.h_buf.read_into(dst).map_err(|err| {
                Error::Compute(format!(
                    "Failed reading live GPU h_buf for lm_head LoRA projection: {err}"
                ))
            })?;
        }
        let last_hidden = session
            .model_state
            .current_hidden_slice(hidden_size)
            .ok_or_else(|| {
                Error::InvalidShape(format!(
                    "Session hidden state missing or smaller than hidden_size {hidden_size}"
                ))
            })?;

        scratch.prepare(hidden_size, self.max_lm_head_rank);
        model.norm.forward(last_hidden, &mut scratch.normed_hidden);

        let has_logit_scale = model.logit_scale().is_some();
        let has_softcap = model
            .final_logit_softcapping
            .filter(|&cap| cap.is_finite() && cap > SOFTCAP_MIN_POSITIVE)
            .or_else(|| {
                model
                    .gemma4_ext
                    .as_deref()
                    .and_then(|ext| ext.final_logit_softcap)
                    .filter(|&cap| cap.is_finite() && cap > SOFTCAP_MIN_POSITIVE)
            })
            .is_some();
        let has_final_head_transform = has_logit_scale || has_softcap;
        if has_final_head_transform || session.gpu_state.is_some() {
            model.lm_head.forward(&scratch.normed_hidden, logits_slice);
        }

        for (adapter, scale) in &self.resolved {
            if !adapter.has_lm_head_projections()
                || adapter
                    .activation
                    .activation_start_pos(context_tokens)
                    .is_none()
            {
                continue;
            }
            for pair in adapter.pairs() {
                if matches!(pair.kind, LoraProjectionKind::LmHead) {
                    pair.apply_scaled_with_scratch(
                        &scratch.normed_hidden,
                        logits_slice,
                        *scale,
                        &mut scratch.rank_buf,
                    )?;
                }
            }
        }

        if has_final_head_transform {
            // Matches `Model::project_final_head`: multiplies `(W_head h + LoRA h)` by
            // `model.logit_scale()` (Granite / Cohere-2 / MiniCPM) before `final_logit_softcap`.
            model.apply_final_logit_softcap(logits_slice);
        }
        flm_engine::sampling::invalidate_fast_gpu_argmax_for_ptr(logits_slice.as_ptr() as usize);
        Ok(())
    }

    /// Execute a prefill chunk described by `req`, splitting at any `aLoRA` invocation boundary
    /// and running active layer and `lm_head` low-rank deltas directly on the active CPU/GPU device.
    ///
    /// # Errors
    /// Returns [`Error`] if model binding, prefill, or `lm_head` low-rank projection fails.
    pub fn prefill_chunk_with_lora(
        &self,
        base: &Model,
        req: LoraPrefillChunk<'_>,
        session: &mut SessionState,
    ) -> Result<()> {
        let LoraPrefillChunk {
            full_prompt_tokens,
            chunk_start_pos,
            chunk,
            chunk_size,
            out_logits,
        } = req;
        if chunk.is_empty() {
            return Ok(());
        }
        if self.is_empty() {
            return match out_logits {
                Some(logits) => flm_engine::prefill(base, chunk, session, Some(chunk_size), logits),
                None => {
                    flm_engine::prefill_intermediate_chunk(base, chunk, session, Some(chunk_size))
                }
            };
        }
        let chunk_end_pos = chunk_start_pos
            .saturating_add(chunk.len())
            .min(full_prompt_tokens.len());
        let context_through_chunk = match full_prompt_tokens.get(..chunk_end_pos) {
            Some(prefix) => prefix,
            None => full_prompt_tokens,
        };

        if self.has_conditional_activation {
            let split_pos = self
                .resolved
                .iter()
                .filter_map(|(adapter, _)| {
                    adapter
                        .activation
                        .activation_start_pos(context_through_chunk)
                })
                .filter(|&pos| pos > chunk_start_pos && pos < chunk_end_pos)
                .min();
            if let Some(boundary) = split_pos {
                let rel = boundary.saturating_sub(chunk_start_pos);
                let (pre, post) = chunk.split_at(rel);
                self.prefill_chunk_with_lora(
                    base,
                    LoraPrefillChunk {
                        full_prompt_tokens,
                        chunk_start_pos,
                        chunk: pre,
                        chunk_size,
                        out_logits: None,
                    },
                    session,
                )?;
                return self.prefill_chunk_with_lora(
                    base,
                    LoraPrefillChunk {
                        full_prompt_tokens,
                        chunk_start_pos: boundary,
                        chunk: post,
                        chunk_size,
                        out_logits,
                    },
                    session,
                );
            }
        }

        let step_model = self.model_for_context(base, context_through_chunk)?;
        match out_logits {
            Some(logits) => {
                flm_engine::prefill(&step_model, chunk, session, Some(chunk_size), logits)
            }
            None => flm_engine::prefill_intermediate_chunk(
                &step_model,
                chunk,
                session,
                Some(chunk_size),
            ),
        }
    }

    /// Execute one decode step for `token` using the active adapter-bound model (evaluating both
    /// layer and `lm_head` `LoRA` deltas natively before GPU repetition penalty and inline argmax)
    /// with zero steady-state heap allocation.
    ///
    /// # Errors
    /// Returns [`Error`] if model resolution or decode fails.
    pub fn decode_step_with_lora(
        &self,
        base: &Model,
        token: u32,
        session: &mut SessionState,
        logits: &mut [f32],
    ) -> Result<()> {
        if self.is_empty() {
            return flm_engine::decode_step(base, token, session, logits);
        }
        let step_model = self.model_for_decode_step(base, &session.token_history, token)?;
        flm_engine::decode_step(&step_model, token, session, logits)
    }
}
