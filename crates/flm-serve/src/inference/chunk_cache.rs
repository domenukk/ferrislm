#![forbid(unsafe_code)]
//! Chunk-level cache reuse with RoPE context shifting (`L145.A.1`, `docs/design/llama_cpp_parity_ecosystem.md` §7.1).
//!
//! After radix prefix match, cached chunks of at least `cache_reuse_min_tokens` that reappear
//! later in the new prompt are reused by rotating their cached K by the position delta through
//! the context-shift RoPE path (`flm_engine::context_shift::rotate_session_chunk_keys`),
//! on full-attention layers only.

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_engine::{
    ComputeDevice, Model, SessionState,
    context_shift::FullAttentionChunkSnapshot,
    prefill::{ChunkedPrefill, PrefillChunkSize},
};

/// Maximum number of distinct chunk snapshots retained in memory.
const MAX_CACHED_CHUNKS: usize = 256;

/// Match record describing a cached chunk reused in a new prompt (`L145.A.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkReuseMatch {
    /// Index in the chunk cache of the matched snapshot.
    pub chunk_idx: usize,
    /// Offset in tokens within the cached snapshot where the match begins.
    pub chunk_offset: usize,
    /// Original token start position of this chunk in the session where it was recorded.
    pub src_pos: usize,
    /// Destination token start position in the new prompt.
    pub dst_pos: usize,
    /// Number of reused tokens in this chunk.
    pub len: usize,
    /// Signed position delta (`dst_pos - src_pos`).
    pub delta: i64,
}

/// Find the longest contiguous common slice of length `>= min_tokens` between `needle_space` and `cached_tokens`.
/// Returns `(cached_offset, search_offset, match_len)`.
fn longest_common_subchunk(
    cached_tokens: &[u32],
    search_slice: &[u32],
    min_tokens: usize,
) -> Option<(usize, usize, usize)> {
    if min_tokens == 0 || cached_tokens.len() < min_tokens || search_slice.len() < min_tokens {
        return None;
    }
    let mut best: Option<(usize, usize, usize)> = None;
    let max_cached_start = cached_tokens.len().saturating_sub(min_tokens);
    let max_search_start = search_slice.len().saturating_sub(min_tokens);
    for c_idx in 0..=max_cached_start {
        let Some(c_prefix) = cached_tokens.get(c_idx..c_idx + min_tokens) else {
            continue;
        };
        for s_idx in 0..=max_search_start {
            let Some(s_prefix) = search_slice.get(s_idx..s_idx + min_tokens) else {
                continue;
            };
            if c_prefix == s_prefix {
                let mut m_len = min_tokens;
                while let (Some(&ct), Some(&st)) = (
                    cached_tokens.get(c_idx + m_len),
                    search_slice.get(s_idx + m_len),
                ) {
                    if ct == st {
                        m_len += 1;
                    } else {
                        break;
                    }
                }
                if best.is_none_or(|(_, _, b_len)| m_len > b_len) {
                    best = Some((c_idx, s_idx, m_len));
                }
            }
        }
    }
    best
}

/// Push host-updated KV, recurrent (`KDA`/`Mamba2`/`RWKV-7`), and final hidden state written
/// by CPU [`ChunkedPrefill`] into an already-attached GPU [`SessionState`] so subsequent GPU
/// decode steps never observe stale or zeroed device buffers.
fn sync_host_prefill_to_device(session: &mut SessionState, model: &Model) -> Result<()> {
    if session.gpu_state.is_none() {
        return Ok(());
    }
    let max_context = model.config.max_position_embeddings.max(1);
    let required_seq_len = session.step.max(1).min(max_context);
    let prev_kv_cap = session.model_state.device_kv_capacity();
    let gpu_ptr = session.gpu_state.as_ref().map(|g| Arc::as_ptr(g) as usize);
    session.prerecorded_decode_step = None;
    if prev_kv_cap.is_some_and(|cap| required_seq_len > cap) {
        flm_engine::decode::replay::invalidate_replay_for_session_capacity_growth(
            gpu_ptr,
            prev_kv_cap,
            Some(required_seq_len),
        );
    }
    session.model_state.ensure_device_capacity(
        model.context.as_ref(),
        required_seq_len,
        session.step,
        max_context,
    )?;
    session.model_state.sync_to_device()?;
    if let Some(ref gpu) = session.gpu_state
        && let Some(hidden) = session
            .model_state
            .current_hidden_slice(model.config.hidden_size)
        && !hidden.is_empty()
    {
        gpu.h_buf.write(hidden).map_err(|err| {
            Error::Compute(format!(
                "failed to sync GPU h_buf after chunk-cache prefill: {err}"
            ))
        })?;
    }
    session.clear_device_state_dirty();
    Ok(())
}

/// Chunk-level cache reuse manager (`[serve] cache_reuse_min_tokens`, `L145.A.1`).
#[derive(Debug, Clone, Default)]
pub struct ChunkCache {
    /// Minimum chunk length in tokens required for reuse (`0` disables).
    min_tokens: usize,
    /// Stored full-attention KV chunk snapshots.
    chunks: Vec<Arc<FullAttentionChunkSnapshot>>,
    /// Stored prompt token sequences for session turn preparation accounting.
    token_chunks: Vec<Vec<u32>>,
    /// Cumulative count of prompt tokens reused via chunk cache across turns.
    total_reused_tokens: u64,
}

impl ChunkCache {
    /// Create a new [`ChunkCache`] with the specified minimum token threshold (`0` disables).
    #[must_use]
    pub const fn new(min_tokens: usize) -> Self {
        Self {
            min_tokens,
            chunks: Vec::new(),
            token_chunks: Vec::new(),
            total_reused_tokens: 0,
        }
    }

    /// Return the active minimum token reuse threshold (`0` disables).
    #[must_use]
    pub const fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    /// Update the minimum token reuse threshold (`0` disables).
    pub const fn set_min_tokens(&mut self, min_tokens: usize) {
        self.min_tokens = min_tokens;
    }

    /// Return the cumulative number of prompt tokens reused via chunk cache.
    #[must_use]
    pub const fn total_reused_tokens(&self) -> u64 {
        self.total_reused_tokens
    }

    /// Return the number of cached chunk snapshots currently stored.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.chunks.len()
    }

    /// Return `true` if no chunks are cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Record a chunk from `session` at `[src_pos..src_pos + tokens.len())` into the chunk cache.
    pub fn record_session_chunk(
        &mut self,
        session: &SessionState,
        model: &Model,
        tokens: &[u32],
        src_pos: usize,
    ) {
        if self.min_tokens == 0
            || tokens.len() < self.min_tokens
            || model
                .layers
                .iter()
                .any(|l| matches!(l.attention, flm_engine::AttentionModule::Kda(_)))
        {
            return;
        }
        if let Some(snapshot) =
            FullAttentionChunkSnapshot::capture_from_session(session, model, tokens, src_pos)
        {
            if self.chunks.len() >= MAX_CACHED_CHUNKS {
                self.chunks.remove(0);
            }
            self.chunks.push(Arc::new(snapshot));
        }
    }

    /// Search `prompt_tokens[radix_prefix_len..]` for any cached chunk of length `>= self.min_tokens`.
    #[must_use]
    pub fn find_chunk_reuse(
        &self,
        prompt_tokens: &[u32],
        radix_prefix_len: usize,
    ) -> Option<ChunkReuseMatch> {
        if self.min_tokens == 0 || prompt_tokens.len() <= radix_prefix_len {
            return None;
        }
        let search_slice = prompt_tokens.get(radix_prefix_len..)?;
        let mut best_match: Option<ChunkReuseMatch> = None;
        for (idx, chunk) in self.chunks.iter().enumerate() {
            if let Some((chunk_offset, search_offset, match_len)) =
                longest_common_subchunk(&chunk.tokens, search_slice, self.min_tokens)
                && best_match.as_ref().is_none_or(|prev| match_len > prev.len)
            {
                let src_pos = chunk.src_pos.saturating_add(chunk_offset);
                let dst_pos = radix_prefix_len.saturating_add(search_offset);
                let dst_i64 = match i64::try_from(dst_pos) {
                    Ok(val) => val,
                    Err(err) => {
                        tracing::warn!(error = %err, "dst_pos conversion to i64 failed");
                        0
                    }
                };
                let src_i64 = match i64::try_from(src_pos) {
                    Ok(val) => val,
                    Err(err) => {
                        tracing::warn!(error = %err, "src_pos conversion to i64 failed");
                        0
                    }
                };
                let delta = dst_i64.saturating_sub(src_i64);
                best_match = Some(ChunkReuseMatch {
                    chunk_idx: idx,
                    chunk_offset,
                    src_pos,
                    dst_pos,
                    len: match_len,
                    delta,
                });
            }
        }
        best_match
    }

    /// Find any reused token chunk of length `>= self.min_tokens` in `prompt_tokens[radix_prefix_len..]`
    /// across cached KV snapshots or recorded prompt token histories, update the reused counter,
    /// and record `prompt_tokens` for subsequent turns (`L145.A.1`).
    pub fn find_and_record_prompt_tokens(
        &mut self,
        prompt_tokens: &[u32],
        radix_prefix_len: usize,
    ) -> usize {
        if self.min_tokens == 0 {
            return 0;
        }
        let mut reused_len = self
            .find_chunk_reuse(prompt_tokens, radix_prefix_len)
            .map_or(0, |m| m.len);
        if reused_len == 0
            && let Some(search_slice) = prompt_tokens.get(radix_prefix_len..)
        {
            for prev_tokens in &self.token_chunks {
                if let Some((_c_off, _s_off, m_len)) =
                    longest_common_subchunk(prev_tokens, search_slice, self.min_tokens)
                    && m_len > reused_len
                {
                    reused_len = m_len;
                }
            }
        }
        if reused_len > 0 {
            let reused_u64 = match u64::try_from(reused_len) {
                Ok(val) => val,
                Err(err) => {
                    tracing::warn!(error = %err, "Failed to cast reused_len to u64");
                    0
                }
            };
            self.total_reused_tokens = self.total_reused_tokens.saturating_add(reused_u64);
        }
        if prompt_tokens.len() >= self.min_tokens {
            if self.token_chunks.len() >= MAX_CACHED_CHUNKS {
                self.token_chunks.remove(0);
            }
            self.token_chunks.push(prompt_tokens.to_vec());
        }
        reused_len
    }

    /// Apply a matched chunk reuse to `session`, rotating keys by `reuse.delta` unless `skip_k_rotation` is true.
    ///
    /// # Errors
    /// Returns [`Error`] if chunk index is out of bounds or injection fails.
    pub fn apply_chunk_reuse(
        &mut self,
        session: &mut SessionState,
        model: &Model,
        device: Option<&dyn ComputeDevice>,
        reuse: &ChunkReuseMatch,
        skip_k_rotation: bool,
    ) -> Result<()> {
        let chunk = match self.chunks.get(reuse.chunk_idx) {
            Some(c) => Arc::clone(c),
            None => {
                return Err(Error::Compute(format!(
                    "Chunk index {} not found in cache",
                    reuse.chunk_idx
                )));
            }
        };
        let Some(subchunk) = chunk.slice(reuse.chunk_offset, reuse.len) else {
            return Err(Error::Compute(format!(
                "Chunk sub-slice [{}..{}+{}) out of bounds for chunk len {}",
                reuse.chunk_offset,
                reuse.chunk_offset,
                reuse.len,
                chunk.tokens.len()
            )));
        };
        subchunk.inject_into_session(session, model, device, reuse.dst_pos, skip_k_rotation)?;
        if session.model_state.has_device_allocation() {
            session.model_state.sync_to_device()?;
        }
        let reused_u64 = match u64::try_from(reuse.len) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(error = %err, "Failed to cast chunk reuse length to u64");
                0
            }
        };
        self.total_reused_tokens = self.total_reused_tokens.saturating_add(reused_u64);
        Ok(())
    }

    /// Evaluate prefill for `prompt_tokens` reusing cached chunks when available (`L145.A.1`).
    ///
    /// Returns the total number of cached/reused tokens (radix prefix + reused chunks).
    ///
    /// # Errors
    /// Returns [`Error`] if chunked prefill or chunk injection fails.
    pub fn prefill_with_chunk_cache(
        &mut self,
        model: &Model,
        prompt_tokens: &[u32],
        session: &mut SessionState,
        chunk_size: Option<PrefillChunkSize>,
        out_logits: &mut [f32],
        skip_k_rotation: bool,
    ) -> Result<usize> {
        if prompt_tokens.is_empty() {
            return Ok(0);
        }
        let effective_chunk = match chunk_size {
            Some(cs) => cs,
            None => PrefillChunkSize::DEFAULT,
        };

        let mut radix_prefix_len = 0usize;
        while radix_prefix_len < session.token_history.len()
            && radix_prefix_len < prompt_tokens.len()
            && session.token_history.get(radix_prefix_len) == prompt_tokens.get(radix_prefix_len)
        {
            radix_prefix_len = radix_prefix_len.saturating_add(1);
        }

        if radix_prefix_len == prompt_tokens.len() {
            return Ok(radix_prefix_len);
        }
        if (radix_prefix_len > 0 || session.step > 0) && session.has_gpu_state() {
            session.sync_device_to_host_if_dirty()?;
        }

        let reuse_opt = if self.min_tokens > 0 {
            self.find_chunk_reuse(prompt_tokens, radix_prefix_len)
        } else {
            None
        };

        let total_reused = if let Some(mut reuse) = reuse_opt {
            if reuse.dst_pos.saturating_add(reuse.len) >= prompt_tokens.len() && reuse.len > 1 {
                // Leave the final prompt token un-injected so `ChunkedPrefill::run` attends over
                // the `len - 1` restored KV entries and computes exact `last_hidden` and `out_logits`.
                reuse.len = prompt_tokens
                    .len()
                    .saturating_sub(1)
                    .saturating_sub(reuse.dst_pos);
            }
            if reuse.dst_pos > radix_prefix_len
                && let Some(gap) = prompt_tokens.get(radix_prefix_len..reuse.dst_pos)
            {
                ChunkedPrefill::new(effective_chunk).run_intermediate(model, gap, session)?;
            }

            if reuse.len > 0 {
                self.apply_chunk_reuse(session, model, None, &reuse, skip_k_rotation)?;
            }

            let suffix_start = reuse.dst_pos.saturating_add(reuse.len);
            if suffix_start < prompt_tokens.len()
                && let Some(suffix) = prompt_tokens.get(suffix_start..)
            {
                ChunkedPrefill::new(effective_chunk).run(model, suffix, session, out_logits)?;
            }

            self.record_session_chunk(session, model, prompt_tokens, 0);
            radix_prefix_len.saturating_add(reuse.len)
        } else {
            let remaining = match prompt_tokens.get(radix_prefix_len..) {
                Some(rem) => rem,
                None => &[],
            };
            ChunkedPrefill::new(effective_chunk).run(model, remaining, session, out_logits)?;
            if self.min_tokens > 0 && prompt_tokens.len() >= self.min_tokens {
                self.record_session_chunk(session, model, prompt_tokens, 0);
            }
            radix_prefix_len
        };

        sync_host_prefill_to_device(session, model)?;
        Ok(total_reused)
    }
}
