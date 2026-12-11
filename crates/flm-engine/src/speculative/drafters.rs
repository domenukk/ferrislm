//! Checkpoint-native Multi-Token Prediction (`MtpDrafter`) and `Prerouter` verification rewind
//! on partial draft acceptance (`Track L106.E.2`).

use std::collections::HashMap;

use flm_model::{model::Model, modules::linear::Linear};

use crate::{speculative::Drafter, state::SessionState};

/// Maximum deferred `(token[S + 1], hidden[S])` pairs buffered before a coalesced MTP draft KV flush during prefill (`256`).
pub const MTP_PENDING_FLUSH_TOKENS: usize = 256;

/// Encode a prefix-cache / draft KV lookahead key for position `i` (`L106.E.2`).
///
/// When `draft_lookahead == 1`, packs `(u64::from(token_i) << 32) | u64::from(token_i_plus_1)`
/// so `MtpDrafter` draft KV caches restore in lockstep with target KV caches.
#[must_use]
pub const fn encode_mtp_lookahead_key(
    token_i: u32,
    token_i_plus_1: u32,
    draft_lookahead: usize,
) -> u64 {
    if draft_lookahead == 1 {
        ((token_i as u64) << 32) | (token_i_plus_1 as u64)
    } else {
        token_i as u64
    }
}

/// Paired `(token[S + 1], hidden[S])` lookahead entry for `MtpDrafter` (`L106.E.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpLookaheadPair {
    /// Target sequence position `S` (`hidden[S]` paired with `token[S + 1]`).
    pub pos: usize,
    /// Token `token[S]` at position `S`.
    pub current_token: u32,
    /// Lookahead token `token[S + 1]` at position `S + 1`.
    pub next_token: u32,
    /// Target pre-LM-head hidden state `hidden[S]` at position `S`.
    pub hidden: Vec<f32>,
}

/// Checkpoint-native Multi-Token Prediction (`MtpDrafter`) (`L106.E.2`, `L120.B.1`).
///
/// Pairs `token[S + 1]` with `hidden[S]`, coalesces deferred draft KV writes up to
/// [`MTP_PENDING_FLUSH_TOKENS`] (`256`) during prefill, and executes neural [`flm_model::modules::mtp::MtpModule`]
/// chained over $D \in \{1, 2\}$ steps (`h_t -> MTP_1 -> y_1 -> MTP_2 -> y_2`) sharing target `embed_tokens` and `lm_head`.
#[derive(Debug, Clone)]
pub struct MtpDrafter {
    vocab_size: usize,
    hidden_size: usize,
    draft_lookahead: usize,
    pending_flush_cap: usize,
    pending_pairs: Vec<MtpLookaheadPair>,
    committed_pairs: Vec<MtpLookaheadPair>,
    held_hidden: Vec<f32>,
    scratch_logits: Vec<f32>,
    draft_kv_len: usize,
    staged_draft_len: usize,
    flush_count: usize,
    module: Option<flm_model::modules::mtp::MtpModule>,
    state: flm_model::modules::mtp::MtpState,
    last_drafted_probs: Vec<f32>,
}

pub(crate) fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    match u32::try_from(best_idx).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }
}

impl MtpDrafter {
    /// Create a new [`MtpDrafter`] with `draft_lookahead = 1` and `pending_flush_cap = MTP_PENDING_FLUSH_TOKENS` (`256`).
    #[must_use]
    pub fn new(vocab_size: usize, hidden_size: usize) -> Self {
        Self::with_lookahead(vocab_size, hidden_size, 1)
    }

    /// Create a new [`MtpDrafter`] backed by an explicit [`flm_model::modules::mtp::MtpModule`].
    #[must_use]
    pub fn from_module(module: flm_model::modules::mtp::MtpModule) -> Self {
        let vocab_size = module.config.vocab_size;
        let hidden_size = module.config.d_model;
        Self {
            vocab_size,
            hidden_size,
            draft_lookahead: 1,
            pending_flush_cap: MTP_PENDING_FLUSH_TOKENS,
            pending_pairs: Vec::with_capacity(MTP_PENDING_FLUSH_TOKENS),
            committed_pairs: Vec::new(),
            held_hidden: vec![0.0; hidden_size],
            scratch_logits: vec![0.0_f32; vocab_size.max(1)],
            draft_kv_len: 0,
            staged_draft_len: 0,
            flush_count: 0,
            module: Some(module),
            state: flm_model::modules::mtp::MtpState::new(),
            last_drafted_probs: Vec::new(),
        }
    }

    /// Construct an [`MtpDrafter`] from validated checkpoint tensors without PRNG seeding (`L166.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any required MTP tensor is missing or mis-sized.
    pub fn from_checkpoint_tensors<S: std::hash::BuildHasher>(
        config: flm_model::modules::mtp::MtpConfig,
        names: &flm_model::modules::mtp::MtpTensorNames,
        tensors: &HashMap<String, Vec<f32>, S>,
    ) -> flm_common::Result<Self> {
        let module = flm_model::modules::mtp::MtpModule::try_from_checkpoint_tensors(
            config, names, tensors,
        )?;
        Ok(Self::from_module(module))
    }

    /// Construct an [`MtpDrafter`] from a `.safetensors` byte archive (`L166.B.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any required MTP tensor is missing or mis-sized.
    pub fn from_safetensors(
        bytes: &[u8],
        config: flm_model::modules::mtp::MtpConfig,
        names: &flm_model::modules::mtp::MtpTensorNames,
    ) -> flm_common::Result<Self> {
        let module = flm_model::modules::mtp::MtpModule::from_safetensors(bytes, config, names)?;
        Ok(Self::from_module(module))
    }

    /// Attach a checkpoint-native [`flm_model::modules::mtp::MtpModule`] sharing the target model's `embed_tokens` and `lm_head` (`L120.B.1`).
    #[must_use]
    pub fn with_mtp_module(
        mut self,
        mut mtp: flm_model::modules::mtp::MtpModule,
        shared_embed: Vec<f32>,
        shared_lm_head: Vec<f32>,
    ) -> Self {
        let d = mtp.config.d_model.max(1);
        let v = mtp.config.vocab_size.max(1);
        if shared_embed.len() == v * d {
            mtp.embed_tokens = shared_embed;
        }
        if shared_lm_head.len() == v * d {
            mtp.lm_head = Linear::new(d, v, shared_lm_head, None);
        }
        self.vocab_size = v;
        self.hidden_size = d;
        if self.held_hidden.len() != d {
            self.held_hidden = vec![0.0; d];
        }
        if self.scratch_logits.len() != v {
            self.scratch_logits.resize(v, 0.0);
        }
        self.module = Some(mtp);
        self
    }

    /// Returns `true` when real checkpoint [`flm_model::modules::mtp::MtpModule`] weights are attached.
    #[must_use]
    pub const fn has_attached_mtp(&self) -> bool {
        self.module.is_some()
    }

    /// Execute chained neural Multi-Token Prediction (`h_t -> MTP_1 -> y_1 -> MTP_2 -> y_2`) over `max_depth` (`D in {1, 2}`) (`L120.B.1`).
    pub fn draft_chained_mtp(
        &mut self,
        hidden_t: &[f32],
        anchor_token: u32,
        max_depth: usize,
    ) -> Vec<u32> {
        let depth = max_depth.clamp(0, 2);
        if depth == 0 || self.module.is_none() {
            self.staged_draft_len = 0;
            return Vec::new();
        }
        self.flush_pending();
        if hidden_t.len() == self.hidden_size {
            self.held_hidden.copy_from_slice(hidden_t);
        } else {
            for (idx, slot) in self.held_hidden.iter_mut().enumerate() {
                *slot = hidden_t.get(idx).copied().unwrap_or(0.0);
            }
        }
        let mut drafts = Vec::with_capacity(depth);
        self.last_drafted_probs.clear();
        let mut cur_tok = anchor_token;
        if self.scratch_logits.len() != self.vocab_size {
            self.scratch_logits.resize(self.vocab_size, 0.0);
        }
        let Some(ref module) = self.module else {
            return Vec::new();
        };
        for _step in 0..depth {
            let next_h = module.forward_step(
                cur_tok,
                &self.held_hidden,
                &mut self.state,
                &mut self.scratch_logits,
            );
            self.held_hidden = next_h;
            let (next_tok, prob) = external_drafter::greedy_token_and_prob(&self.scratch_logits);
            drafts.push(next_tok);
            self.last_drafted_probs.push(prob);
            cur_tok = next_tok;
        }
        self.draft_kv_len = self.draft_kv_len.saturating_add(drafts.len());
        self.staged_draft_len = drafts.len();
        drafts
    }

    /// Create a new [`MtpDrafter`] with explicit `draft_lookahead` (`0` or `1`) and zero unattached random weights.
    #[must_use]
    pub fn with_lookahead(vocab_size: usize, hidden_size: usize, draft_lookahead: usize) -> Self {
        let v = vocab_size.max(1);
        let d = hidden_size.max(1);
        Self {
            vocab_size: v,
            hidden_size: d,
            draft_lookahead,
            pending_flush_cap: MTP_PENDING_FLUSH_TOKENS,
            pending_pairs: Vec::with_capacity(MTP_PENDING_FLUSH_TOKENS),
            committed_pairs: Vec::new(),
            held_hidden: vec![0.0; d],
            scratch_logits: Vec::new(),
            draft_kv_len: 0,
            staged_draft_len: 0,
            flush_count: 0,
            module: None,
            state: flm_model::modules::mtp::MtpState::new(),
            last_drafted_probs: Vec::new(),
        }
    }

    /// Access the underlying [`flm_model::modules::mtp::MtpModule`], if attached.
    #[must_use]
    pub const fn module(&self) -> Option<&flm_model::modules::mtp::MtpModule> {
        self.module.as_ref()
    }

    /// Access the current [`flm_model::modules::mtp::MtpState`].
    #[must_use]
    pub const fn state(&self) -> &flm_model::modules::mtp::MtpState {
        &self.state
    }

    /// Update the trunk final hidden state `h_t` conditioning the next MTP draft step.
    pub fn set_held_hidden(&mut self, hidden_t: &[f32]) {
        self.held_hidden.clear();
        let copy_len = self.hidden_size.min(hidden_t.len());
        if let Some(src) = hidden_t.get(..copy_len) {
            self.held_hidden.extend_from_slice(src);
        }
        self.held_hidden.resize(self.hidden_size, 0.0);
    }

    /// Execute one neural MTP step for `(token_id, hidden_t)` and return the vocabulary logits (`[vocab_size]`) (`L110.J.1`).
    pub fn draft_logits(&mut self, token_id: u32, hidden_t: &[f32]) -> Vec<f32> {
        self.set_held_hidden(hidden_t);
        let mut logits = vec![0.0_f32; self.vocab_size];
        if let Some(ref module) = self.module {
            let next_h =
                module.forward_step(token_id, &self.held_hidden, &mut self.state, &mut logits);
            self.held_hidden = next_h;
            self.draft_kv_len = self.state.len();
            self.staged_draft_len = self.staged_draft_len.saturating_add(1);
        }
        logits
    }

    /// Rewind the neural MTP state and KV cache by `rejected_tokens` positions (`L110.J.1`).
    pub fn rollback(&mut self, rejected_tokens: usize) {
        self.state.rollback(rejected_tokens);
        self.draft_kv_len = self.draft_kv_len.saturating_sub(rejected_tokens);
        self.staged_draft_len = self.staged_draft_len.saturating_sub(rejected_tokens);
        if let Some(last_h) = self.state.hidden_history.last() {
            self.held_hidden.clone_from(last_h);
        }
    }

    /// Configured `draft_lookahead` (`1` for `(token[i] << 32) | token[i + 1]` key packing).
    #[must_use]
    pub const fn draft_lookahead(&self) -> usize {
        self.draft_lookahead
    }

    /// Configured coalesced flush threshold (`MTP_PENDING_FLUSH_TOKENS = 256`).
    #[must_use]
    pub const fn pending_flush_cap(&self) -> usize {
        self.pending_flush_cap
    }

    /// Number of pending `(token[S + 1], hidden[S])` pairs currently awaiting coalesced flush.
    #[must_use]
    pub const fn pending_len(&self) -> usize {
        self.pending_pairs.len()
    }

    /// Total committed `(token[S + 1], hidden[S])` pairs flushed into the MTP draft KV cache.
    #[must_use]
    pub fn committed_pairs(&self) -> &[MtpLookaheadPair] {
        &self.committed_pairs
    }

    /// Current valid length of the MTP draft KV cache.
    #[must_use]
    pub const fn draft_kv_len(&self) -> usize {
        self.draft_kv_len
    }

    /// Total number of coalesced draft KV flushes executed.
    #[must_use]
    pub const fn flush_count(&self) -> usize {
        self.flush_count
    }

    /// Pair `token[S + 1]` with `hidden[S]` during prefill and coalesce writes up to `MTP_PENDING_FLUSH_TOKENS` (`256`).
    pub fn enqueue_prefill_pair(
        &mut self,
        pos: usize,
        current_token: u32,
        next_token: u32,
        hidden_s: &[f32],
    ) {
        self.pending_pairs.push(MtpLookaheadPair {
            pos,
            current_token,
            next_token,
            hidden: hidden_s.to_vec(),
        });
        if self.pending_pairs.len() >= self.pending_flush_cap {
            self.flush_pending();
        }
    }

    /// Ingest a full prefill sequence `tokens` (`len = L`) and per-token hidden rows `hidden_rows` (`L * hidden_size`),
    /// pairing `token[S + 1]` with `hidden[S]` for `S in 0..(L - 1)`, coalescing flushes every `MTP_PENDING_FLUSH_TOKENS = 256`,
    /// and holding `hidden[L - 1]` as the frontier `held_hidden`.
    pub fn ingest_prefill_sequence(&mut self, tokens: &[u32], hidden_rows: &[f32]) {
        if tokens.is_empty() {
            return;
        }
        let h_dim = self.hidden_size;
        let pair_count = tokens.len().saturating_sub(1);
        for s in 0..pair_count {
            let cur_tok = match tokens.get(s) {
                Some(&val) => val,
                None => 0,
            };
            let next_tok = match tokens.get(s + 1) {
                Some(&val) => val,
                None => 0,
            };
            let h_start = s.saturating_mul(h_dim);
            let h_end = h_start.saturating_add(h_dim);
            let h_slice = hidden_rows.get(h_start..h_end).map_or(&[][..], |sl| sl);
            self.enqueue_prefill_pair(s, cur_tok, next_tok, h_slice);
        }
        self.flush_pending();
        let last_idx = tokens.len() - 1;
        let last_start = last_idx.saturating_mul(h_dim);
        let last_end = last_start.saturating_add(h_dim);
        if let Some(last_h) = hidden_rows.get(last_start..last_end) {
            self.held_hidden.clear();
            self.held_hidden.extend_from_slice(last_h);
        }
    }

    /// Flush all buffered `(token[S + 1], hidden[S])` lookahead pairs into the MTP draft KV cache.
    pub fn flush_pending(&mut self) -> usize {
        if self.pending_pairs.is_empty() {
            return 0;
        }
        let flushed = self.pending_pairs.len();
        if let Some(ref module) = self.module {
            if self.scratch_logits.len() != self.vocab_size {
                self.scratch_logits.resize(self.vocab_size, 0.0);
            }
            for pair in &self.pending_pairs {
                self.held_hidden = module.forward_step(
                    pair.current_token,
                    &pair.hidden,
                    &mut self.state,
                    &mut self.scratch_logits,
                );
            }
        } else if let Some(last) = self.pending_pairs.last()
            && last.hidden.len() == self.hidden_size
        {
            self.held_hidden.copy_from_slice(&last.hidden);
        }
        self.draft_kv_len = self.draft_kv_len.saturating_add(flushed);
        self.committed_pairs.append(&mut self.pending_pairs);
        self.flush_count = self.flush_count.saturating_add(1);
        flushed
    }

    /// Encode lookahead keys `(token[i] << 32) | token[i + 1]` for `i in 0..(tokens.len() - 1)` when `draft_lookahead == 1`.
    #[must_use]
    pub fn encode_sequence_lookahead_keys(&self, tokens: &[u32]) -> Vec<u64> {
        if tokens.len() < 2 {
            return Vec::new();
        }
        let mut keys = Vec::with_capacity(tokens.len() - 1);
        for window in tokens.windows(2) {
            if let [t_i, t_next] = *window {
                keys.push(encode_mtp_lookahead_key(t_i, t_next, self.draft_lookahead));
            }
        }
        keys
    }

    /// Rewind the MTP draft KV cache after partial draft acceptance `accepted_drafts < proposed_drafts`.
    pub fn commit_verification(&mut self, accepted_drafts: usize) {
        self.flush_pending();
        let unaccepted = self.staged_draft_len.saturating_sub(accepted_drafts);
        self.state.rollback(unaccepted);
        self.draft_kv_len = self
            .draft_kv_len
            .saturating_sub(unaccepted)
            .saturating_add(1);
        self.staged_draft_len = 0;
        if self.committed_pairs.len() > self.draft_kv_len {
            self.committed_pairs.truncate(self.draft_kv_len);
        }
    }
}

impl Drafter for MtpDrafter {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        self.last_drafted_probs.clear();
        if history.is_empty() || max_k == 0 {
            self.staged_draft_len = 0;
            return Vec::new();
        }
        self.flush_pending();

        let last_tok = match history.last() {
            Some(&val) => val,
            None => 0,
        };
        let mut drafts = Vec::with_capacity(max_k);
        let mut cur = last_tok;
        if self.module.is_some() && self.scratch_logits.len() != self.vocab_size {
            self.scratch_logits.resize(self.vocab_size, 0.0);
        }

        for _step in 0..max_k {
            let matched = self
                .committed_pairs
                .iter()
                .rev()
                .find(|p| p.current_token == cur)
                .map(|p| p.next_token)
                .or_else(|| {
                    history.windows(2).rev().find_map(|w| match *w {
                        [w0, w1] if w0 == cur => Some(w1),
                        _ => None,
                    })
                });
            let (candidate, prob) = if let Some(ref module) = self.module {
                let next_hidden = module.forward_step(
                    cur,
                    &self.held_hidden,
                    &mut self.state,
                    &mut self.scratch_logits,
                );
                self.held_hidden = next_hidden;
                match matched {
                    Some(m) => (m, 1.0_f32),
                    None => external_drafter::greedy_token_and_prob(&self.scratch_logits),
                }
            } else {
                let Some(m) = matched else {
                    break;
                };
                (m, 1.0_f32)
            };
            drafts.push(candidate);
            self.last_drafted_probs.push(prob);
            cur = candidate;
        }

        self.draft_kv_len = self.draft_kv_len.saturating_add(drafts.len());
        self.staged_draft_len = drafts.len();
        drafts
    }

    fn draft_prob(&self, step_idx: usize) -> Option<f32> {
        self.last_drafted_probs.get(step_idx).copied()
    }

    fn on_verification_round(&mut self, accepted_drafts: usize, _proposed_drafts: usize) {
        self.commit_verification(accepted_drafts);
    }

    fn reset(&mut self) {
        self.pending_pairs.clear();
        self.committed_pairs.clear();
        self.held_hidden.fill(0.0);
        self.state.reset();
        self.draft_kv_len = 0;
        self.staged_draft_len = 0;
        self.flush_count = 0;
        self.last_drafted_probs.clear();
    }
}

/// Per-position staged `Prerouter` route buffer across a speculative verification batch `[0..=N]` (`L106.E.2`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StagedSpeculativePrerouterRoutes {
    /// Per-position (`0..=N`) map from consumer layer index to predicted top-k expert IDs $\hat{R}_j$.
    pub routes_by_pos: Vec<HashMap<usize, Vec<usize>>>,
    /// Per-position (`0..=N`) map from consumer layer index to raw prerouter logits.
    pub logits_by_pos: Vec<HashMap<usize, Vec<f32>>>,
}

impl StagedSpeculativePrerouterRoutes {
    /// Create a new per-position route buffer with capacity for `1 + max_k` positions.
    #[must_use]
    pub fn with_capacity(max_k: usize) -> Self {
        Self {
            routes_by_pos: Vec::with_capacity(max_k.saturating_add(1)),
            logits_by_pos: Vec::with_capacity(max_k.saturating_add(1)),
        }
    }

    /// Record the staged `Prerouter` predictions after evaluating draft/target position `pos`.
    pub fn record_position(&mut self, state: &SessionState) {
        self.routes_by_pos.push(state.predicted_experts.clone());
        self.logits_by_pos.push(state.predicted_logits.clone());
    }

    /// Rewind staged predictions to position `accepted_pos` (`a`), discarding rejected tail predictions $\hat{R}_{a+1..N}$,
    /// and synchronize `state` (recomputing for the committed bonus/correction token $\tilde{y}_a$ when `model` is provided).
    pub fn rewind_to_accepted(
        &mut self,
        accepted_pos: usize,
        state: &mut SessionState,
        model: Option<&Model>,
    ) {
        let keep_len = accepted_pos.saturating_add(1);
        if self.routes_by_pos.len() > keep_len {
            self.routes_by_pos.truncate(keep_len);
        }
        if self.logits_by_pos.len() > keep_len {
            self.logits_by_pos.truncate(keep_len);
        }
        if let Some(m) = model {
            // Recompute staged Prerouter routes for the committed bonus/correction token y_tilde_a at state.step.
            state.stage_prerouter(m);
            if let Some(last_r) = self.routes_by_pos.last_mut() {
                last_r.clone_from(&state.predicted_experts);
            }
            if let Some(last_l) = self.logits_by_pos.last_mut() {
                last_l.clone_from(&state.predicted_logits);
            }
        } else if let Some(routes) = self.routes_by_pos.get(accepted_pos) {
            state.predicted_experts.clone_from(routes);
            if let Some(logits) = self.logits_by_pos.get(accepted_pos) {
                state.predicted_logits.clone_from(logits);
            }
        }
    }
}

pub use super::{
    external_drafter,
    external_drafter::{
        DEFAULT_EXTERNAL_DRAFT_K, DEFAULT_EXTERNAL_DRAFT_MIN, DEFAULT_EXTERNAL_DRAFT_P_MIN,
        ExternalDraftConfig, ExternalModelDrafter, compute_tokenizer_digest, tokenizer_digest,
        verify_tokenizer_digest,
    },
};
