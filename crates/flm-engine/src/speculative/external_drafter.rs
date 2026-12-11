//! External smaller draft model (`--draft <model>` / `[speculative] draft_model`, `L137.D.1`).

use std::sync::Arc;

use flm_model::model::Model;

use super::drafters::argmax_token;
use crate::{
    decode::decode_step,
    prefill::prefill,
    speculative::{
        Drafter,
        generate::{KdaStateAnchorController, SpeculativeKvCache, rewind_session_tokens},
    },
    state::SessionState,
};

/// Default lookahead depth (`draft_k = 6`) for [`ExternalModelDrafter`] (`L137.D.1`).
pub const DEFAULT_EXTERNAL_DRAFT_K: usize = 6;
/// Default minimum draft tokens (`draft_min = 1`) proposed before checking `draft_p_min` (`L137.D.1`).
pub const DEFAULT_EXTERNAL_DRAFT_MIN: usize = 1;
/// Default minimum greedy token probability threshold (`draft_p_min = 0.0`) for [`ExternalModelDrafter`] (`L137.D.1`).
pub const DEFAULT_EXTERNAL_DRAFT_P_MIN: f32 = 0.0;
const TOKENIZER_DIGEST_FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const TOKENIZER_DIGEST_FNV_PRIME: u64 = 0x0100_0000_01B3;

#[inline]
fn fnv1a_mix_u64(mut hash: u64, word: u64) -> u64 {
    for b in word.to_le_bytes() {
        hash = (hash ^ u64::from(b)).wrapping_mul(TOKENIZER_DIGEST_FNV_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(TOKENIZER_DIGEST_FNV_PRIME);
    }
    hash
}

/// Compute a deterministic 64-bit compatibility digest over a [`flm_tokenizer::Tokenizer`] (`L137.D.1`).
#[must_use]
pub fn tokenizer_digest(tokenizer: &dyn flm_tokenizer::Tokenizer) -> u64 {
    let vocab_size = tokenizer.vocab_size();
    let mut hash = fnv1a_mix_u64(TOKENIZER_DIGEST_FNV_OFFSET, vocab_size as u64);
    let bos_word = match tokenizer.bos_token_id() {
        Some(id) => u64::from(id),
        None => u64::MAX,
    };
    let eos_word = match tokenizer.eos_token_id() {
        Some(id) => u64::from(id),
        None => u64::MAX,
    };
    hash = fnv1a_mix_u64(hash, bos_word);
    hash = fnv1a_mix_u64(hash, eos_word);
    for &eos_id in tokenizer.eos_token_ids() {
        hash = fnv1a_mix_u64(hash, u64::from(eos_id));
    }
    let head_limit = vocab_size.min(512);
    for id_usize in 0..head_limit {
        let Ok(id) = u32::try_from(id_usize) else {
            break;
        };
        match tokenizer.decode_bytes(&[id], false) {
            Ok(piece) => {
                hash = fnv1a_mix_bytes(fnv1a_mix_u64(hash, u64::from(id)), &piece);
            }
            Err(err) => tracing::debug!(token_id = id, error = %err, "skipped token in digest"),
        }
    }
    if vocab_size > head_limit {
        let stride = (vocab_size - head_limit).div_euclid(256).max(1);
        let mut idx = head_limit;
        while idx < vocab_size {
            let Ok(id) = u32::try_from(idx) else {
                break;
            };
            match tokenizer.decode_bytes(&[id], false) {
                Ok(piece) => {
                    hash = fnv1a_mix_bytes(fnv1a_mix_u64(hash, u64::from(id)), &piece);
                }
                Err(err) => tracing::debug!(token_id = id, error = %err, "skipped strided token"),
            }
            idx = idx.saturating_add(stride);
        }
    }
    hash
}

/// Alias for [`tokenizer_digest`] (`L137.D.1`).
#[must_use]
pub fn compute_tokenizer_digest(tokenizer: &dyn flm_tokenizer::Tokenizer) -> u64 {
    tokenizer_digest(tokenizer)
}

/// Verify that target and draft tokenizers share an identical compatibility digest (`L137.D.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] containing both digests when `target_digest != draft_digest`.
pub fn verify_tokenizer_digest(target_digest: u64, draft_digest: u64) -> flm_common::Result<()> {
    if target_digest != draft_digest {
        return Err(flm_common::Error::Config(format!(
            "ExternalModelDrafter tokenizer compatibility digest mismatch: target={target_digest:#018x}, draft={draft_digest:#018x}"
        )));
    }
    Ok(())
}

/// Configuration for [`ExternalModelDrafter`] (`--draft <model>` / `[speculative] draft_model`, `L137.D.1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExternalDraftConfig {
    /// Maximum draft tokens proposed per round (`draft_k`).
    pub draft_k: usize,
    /// Minimum draft tokens proposed before enforcing `draft_p_min` (`draft_min`).
    pub draft_min: usize,
    /// Minimum greedy softmax probability required to continue drafting beyond `draft_min` (`draft_p_min`).
    pub draft_p_min: f32,
}

impl Default for ExternalDraftConfig {
    fn default() -> Self {
        Self {
            draft_k: DEFAULT_EXTERNAL_DRAFT_K,
            draft_min: DEFAULT_EXTERNAL_DRAFT_MIN,
            draft_p_min: DEFAULT_EXTERNAL_DRAFT_P_MIN,
        }
    }
}

pub(crate) fn greedy_token_and_prob(logits: &[f32]) -> (u32, f32) {
    if logits.is_empty() {
        return (0, 0.0);
    }
    let best_tok = argmax_token(logits);
    let max_val = logits.get(best_tok as usize).copied().unwrap_or(0.0);
    let mut sum_exp = 0.0_f32;
    for &val in logits {
        if val.is_finite() {
            sum_exp += (val - max_val).exp();
        }
    }
    let prob = if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 };
    (best_tok, prob)
}

/// External smaller draft model (`--draft <model>` / `[speculative] draft_model`, `L137.D.1`).
///
/// Owns its [`Model`] + [`SessionState`], tokenizer digest check, greedy + `draft_p_min` proposal, and KV truncation.
#[derive(Debug, Clone)]
pub struct ExternalModelDrafter {
    draft_model: Arc<Model>,
    session: SessionState,
    kv_cache: SpeculativeKvCache,
    kda_state: KdaStateAnchorController,
    logits: Vec<f32>,
    tokenizer_digest: u64,
    /// Maximum draft tokens proposed per round (`draft_k`).
    pub draft_k: usize,
    /// Minimum draft tokens proposed before applying `draft_p_min` (`draft_min`).
    pub draft_min: usize,
    /// Minimum greedy softmax probability required to continue drafting past `draft_min` (`draft_p_min`).
    pub draft_p_min: f32,
    pos_0: usize,
    last_drafted_tokens: Vec<u32>,
    last_drafted_probs: Vec<f32>,
}

impl ExternalModelDrafter {
    /// Construct an [`ExternalModelDrafter`] after verifying `target_tokenizer` and `draft_tokenizer` digests match (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the tokenizer digests differ.
    pub fn new(
        draft_model: Arc<Model>,
        target_tokenizer: &dyn flm_tokenizer::Tokenizer,
        draft_tokenizer: &dyn flm_tokenizer::Tokenizer,
    ) -> flm_common::Result<Self> {
        Self::with_digest(
            draft_model,
            tokenizer_digest(target_tokenizer),
            tokenizer_digest(draft_tokenizer),
            DEFAULT_EXTERNAL_DRAFT_K,
            DEFAULT_EXTERNAL_DRAFT_MIN,
            DEFAULT_EXTERNAL_DRAFT_P_MIN,
        )
    }

    /// Construct an [`ExternalModelDrafter`] from target and draft [`crate::Engine`] instances (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if the target and draft tokenizer digests mismatch.
    pub fn from_engines(
        target_engine: &crate::Engine,
        draft_engine: &crate::Engine,
        draft_k: usize,
        draft_min: usize,
        draft_p_min: f32,
    ) -> flm_common::Result<Self> {
        let target_digest = compute_tokenizer_digest(target_engine.tokenizer.as_ref());
        let draft_digest = compute_tokenizer_digest(draft_engine.tokenizer.as_ref());
        verify_tokenizer_digest(target_digest, draft_digest)?;
        if target_engine.model.config.vocab_size != draft_engine.model.config.vocab_size {
            return Err(flm_common::Error::Config(format!(
                "ExternalModelDrafter vocab_size mismatch: target={}, draft={}",
                target_engine.model.config.vocab_size, draft_engine.model.config.vocab_size
            )));
        }
        Ok(Self::new(
            Arc::clone(&draft_engine.model),
            target_engine.tokenizer.as_ref(),
            draft_engine.tokenizer.as_ref(),
        )?
        .with_draft_params(draft_k, draft_min, draft_p_min))
    }

    /// Construct an [`ExternalModelDrafter`] with explicit precomputed tokenizer digests and draft parameters (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `target_digest != draft_digest`.
    pub fn with_digest(
        draft_model: Arc<Model>,
        target_digest: u64,
        draft_digest: u64,
        draft_k: usize,
        draft_min: usize,
        draft_p_min: f32,
    ) -> flm_common::Result<Self> {
        verify_tokenizer_digest(target_digest, draft_digest)?;
        let session = SessionState::for_model(&draft_model);
        let kv_cache = SpeculativeKvCache::from_session(&session);
        let vocab_size = draft_model.config.vocab_size.max(1);
        Ok(Self {
            draft_model,
            session,
            kv_cache,
            kda_state: KdaStateAnchorController::new(),
            logits: vec![0.0_f32; vocab_size],
            tokenizer_digest: draft_digest,
            draft_k: draft_k.max(1),
            draft_min: draft_min.max(1).min(draft_k.max(1)),
            draft_p_min: draft_p_min.clamp(0.0, 1.0),
            pos_0: 0,
            last_drafted_tokens: Vec::new(),
            last_drafted_probs: Vec::new(),
        })
    }

    /// Configure `draft_k`, `draft_min`, and `draft_p_min` on this drafter (`L137.D.1`).
    #[must_use]
    pub fn with_draft_params(mut self, draft_k: usize, draft_min: usize, draft_p_min: f32) -> Self {
        let k = draft_k.max(1);
        self.draft_k = k;
        self.draft_min = draft_min.max(1).min(k);
        self.draft_p_min = draft_p_min.clamp(0.0, 1.0);
        self
    }

    /// Return the 64-bit tokenizer compatibility digest recorded on this drafter.
    #[must_use]
    pub const fn tokenizer_digest(&self) -> u64 {
        self.tokenizer_digest
    }

    /// Verify that this drafter's tokenizer digest matches `expected_target_digest` (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `expected_target_digest != self.tokenizer_digest`.
    pub fn verify_tokenizer_digest(&self, expected_target_digest: u64) -> flm_common::Result<()> {
        verify_tokenizer_digest(expected_target_digest, self.tokenizer_digest)
    }

    /// Return the base KV cache sequence length `pos_0` at the beginning of the current draft round.
    #[must_use]
    pub const fn pos_0(&self) -> usize {
        self.pos_0
    }

    /// Return the current KV cache sequence length of the draft model session.
    #[must_use]
    pub fn kv_seq_len(&self) -> usize {
        SpeculativeKvCache::inspect_session_seq_len(&self.session)
    }

    /// Borrow the underlying draft [`SessionState`].
    #[must_use]
    pub const fn session(&self) -> &SessionState {
        &self.session
    }

    /// Mutably borrow the underlying draft [`SessionState`].
    pub const fn session_mut(&mut self) -> &mut SessionState {
        &mut self.session
    }

    /// Borrow the per-step greedy probabilities from the most recent draft proposal.
    #[must_use]
    pub fn last_drafted_probs(&self) -> &[f32] {
        &self.last_drafted_probs
    }

    /// Prefill `prompt_tokens` into the draft model's session, setting `pos_0 = prompt_tokens.len()`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if draft model prefill fails.
    pub fn prefill_prompt(&mut self, prompt_tokens: &[u32]) -> flm_common::Result<usize> {
        self.reset();
        if prompt_tokens.is_empty() {
            return Ok(0);
        }
        prefill(
            &self.draft_model,
            prompt_tokens,
            &mut self.session,
            None,
            &mut self.logits,
        )?;
        self.kv_cache.refresh(&self.session);
        self.pos_0 = self.kv_cache.seq_len();
        self.kda_state.begin_round(&self.session, self.pos_0);
        Ok(self.pos_0)
    }

    fn sync_history_prefix(&mut self, history: &[u32]) -> flm_common::Result<()> {
        let cur_len = self.session.token_history.len();
        if cur_len == 0 && !history.is_empty() {
            let prefilled = self.prefill_prompt(history)?;
            tracing::debug!(
                target: "flm::speculative::external",
                prefilled_pos = prefilled,
                "Prefilled history prefix for external drafter"
            );
            return Ok(());
        }
        if history.len() > cur_len
            && let Some(delta) = history.get(cur_len..)
        {
            for &tok in delta {
                decode_step(&self.draft_model, tok, &mut self.session, &mut self.logits)?;
            }
            self.kv_cache.refresh(&self.session);
        }
        Ok(())
    }

    /// Propose up to `max_k.min(self.draft_k)` draft continuation tokens greedily (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if draft model evaluation fails.
    pub fn propose(&mut self, history: &[u32], max_k: usize) -> flm_common::Result<Vec<u32>> {
        self.last_drafted_tokens.clear();
        self.last_drafted_probs.clear();
        let k_limit = max_k.min(self.draft_k);
        if history.is_empty() || k_limit == 0 {
            self.pos_0 = self.kv_seq_len();
            return Ok(Vec::new());
        }
        self.sync_history_prefix(history)?;
        self.pos_0 = self.kv_seq_len();
        let has_kda = self
            .session
            .model_state
            .layers
            .iter()
            .any(|l| matches!(l, flm_model::LayerState::Kda { .. }));
        if has_kda && !self.session.force_cpu && self.session.gpu_state.is_some() && self.pos_0 > 0
        {
            self.session.model_state.sync_from_device(self.pos_0)?;
        }
        self.kda_state.begin_round(&self.session, self.pos_0);
        let mut drafts = Vec::with_capacity(k_limit);
        let mut probs = Vec::with_capacity(k_limit);
        for step_idx in 0..k_limit {
            let (cand_tok, cand_prob) = greedy_token_and_prob(&self.logits);
            if step_idx >= self.draft_min && cand_prob < self.draft_p_min {
                break;
            }
            decode_step(
                &self.draft_model,
                cand_tok,
                &mut self.session,
                &mut self.logits,
            )?;
            let step_seq_len = self.pos_0.saturating_add(step_idx).saturating_add(1);
            if has_kda && !self.session.force_cpu && self.session.gpu_state.is_some() {
                self.session.model_state.sync_from_device(step_seq_len)?;
            }
            self.kda_state.capture_anchor(&self.session, step_seq_len);
            drafts.push(cand_tok);
            probs.push(cand_prob);
        }
        self.kv_cache.refresh(&self.session);
        self.last_drafted_tokens.clone_from(&drafts);
        self.last_drafted_probs = probs;
        Ok(drafts)
    }

    fn truncate_to_accepted(&mut self, accepted_count: usize) -> flm_common::Result<()> {
        let proposed = self.last_drafted_tokens.len();
        let clamped = accepted_count.min(proposed);
        let unaccepted = proposed.saturating_sub(clamped);
        let accepted_seq_len = self.pos_0.saturating_add(clamped);
        if unaccepted > 0 {
            self.kv_cache.truncate(&mut self.session, accepted_seq_len);
            rewind_session_tokens(&mut self.session, unaccepted)?;
            if let Err(err) = self
                .kda_state
                .restore_anchor(&mut self.session, accepted_seq_len)
            {
                tracing::debug!(error = %err, accepted_seq_len, "ExternalModelDrafter KDA restore skipped");
            }
        }
        self.last_drafted_tokens.clear();
        Ok(())
    }

    /// Truncate the draft model's KV cache to `pos_0 + accepted_count` and commit `bonus_token` (`L137.D.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if state rewind or `bonus_token` decode evaluation fails.
    pub fn commit(&mut self, accepted_count: usize, bonus_token: u32) -> flm_common::Result<usize> {
        self.truncate_to_accepted(accepted_count)?;
        decode_step(
            &self.draft_model,
            bonus_token,
            &mut self.session,
            &mut self.logits,
        )?;
        self.kv_cache.refresh(&self.session);
        Ok(self.kv_cache.seq_len())
    }
}

impl Drafter for ExternalModelDrafter {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        match self.propose(history, max_k) {
            Ok(tokens) => tokens,
            Err(err) => {
                tracing::warn!(error = %err, "ExternalModelDrafter::propose failed; returning empty draft");
                Vec::new()
            }
        }
    }

    fn draft_prob(&self, step_idx: usize) -> Option<f32> {
        self.last_drafted_probs.get(step_idx).copied()
    }

    fn on_verification_round(&mut self, accepted_drafts: usize, _proposed_drafts: usize) {
        if !self.last_drafted_tokens.is_empty()
            && let Err(err) = self.truncate_to_accepted(accepted_drafts)
        {
            tracing::warn!(error = %err, accepted_drafts, "ExternalModelDrafter truncate_to_accepted failed");
        }
    }

    fn reset(&mut self) {
        self.session = SessionState::for_model(&self.draft_model);
        self.kv_cache = SpeculativeKvCache::from_session(&self.session);
        self.kda_state = KdaStateAnchorController::new();
        self.logits.fill(0.0);
        self.pos_0 = 0;
        self.last_drafted_tokens.clear();
        self.last_drafted_probs.clear();
    }
}
