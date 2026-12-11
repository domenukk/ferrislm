//! Host-side chunked prefill: the GEMM-batched arm of [`mod@crate::prefill`].
//!
//! Batches embedding gather, dense MLP projections, and MoE routed/shared expert evaluation
//! across chunks while keeping order-dependent MLA/KDA attention sequential and polling
//! cancellation at `<= 256` token chunk boundaries (`L75.I.1`, `L76.F.3`).

use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_model::{
    AttentionModule, MlpModule,
    model::{LayerState, Model},
};

use crate::{
    prefill::{PrefillChunkPlanner, PrefillChunkSize},
    state::SessionState,
};

/// Threshold separating small-batch (`qmm_small_m` / `gather_qmm_small_m`, `M in 2..=8`) from large-chunk CSR GEMM (`L75.I.1`, `L80.E.1`).
pub const SMALL_M_MAX_BATCH: usize = 8;

/// Maximum number of prompt tokens processed per chunk before polling the atomic cancellation flag (`L76.F.3`).
pub const MAX_CANCELLATION_CHUNK_TOKENS: usize = 256;

/// Error message returned when chunked prefill is cancelled via an active thread-local cancellation guard (`L76.F.3`).
const ERR_PREFILL_CANCELLED_AT_CHUNK_BOUNDARY: &str =
    "chunked prefill cancelled at chunk boundary (<= 256 tokens)";

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_PREFILL_CANCEL_TOKEN: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// RAII guard binding an atomic cancellation flag to the current worker thread for [`ChunkedPrefill`] (`L76.F.3`).
#[derive(Debug)]
pub struct ActivePrefillCancelGuard {
    previous: Option<Arc<AtomicBool>>,
}

impl ActivePrefillCancelGuard {
    /// Bind `cancel_token` as the active prefill cancellation token on the current thread.
    #[must_use]
    pub fn enter(cancel_token: Arc<AtomicBool>) -> Self {
        Self {
            previous: ACTIVE_PREFILL_CANCEL_TOKEN.with(|s| s.borrow_mut().replace(cancel_token)),
        }
    }

    /// Returns true if the active cancellation token has been signalled (`L153.C.4`).
    #[must_use]
    pub fn is_cancelled() -> bool {
        ACTIVE_PREFILL_CANCEL_TOKEN.with(|s| {
            s.borrow()
                .as_ref()
                .is_some_and(|t| t.load(Ordering::Acquire))
        })
    }
}

impl Drop for ActivePrefillCancelGuard {
    fn drop(&mut self) {
        let prev = self.previous.take();
        ACTIVE_PREFILL_CANCEL_TOKEN.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Outcome of a cancellable chunked prefill execution (`L76.F.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillCancelOutcome {
    /// All prompt tokens were prefilled to completion.
    Completed {
        /// Total prompt tokens prefilled in this invocation.
        tokens_prefilled: usize,
        /// Number of chunks (`<= 256` tokens each) executed.
        chunks_executed: usize,
    },
    /// Prefill was aborted at a chunk boundary (`<= 256` tokens), state was rolled back, and slot pins were released.
    Cancelled {
        /// Number of tokens processed before cancellation was observed and rolled back.
        tokens_before_rollback: usize,
        /// Number of chunks executed before cancellation was observed and rolled back.
        chunks_before_rollback: usize,
    },
}

impl PrefillCancelOutcome {
    /// Returns `true` if prefill completed without cancellation.
    #[must_use]
    pub const fn is_completed(self) -> bool {
        matches!(self, Self::Completed { .. })
    }

    /// Returns `true` if prefill was aborted and rolled back.
    #[must_use]
    pub const fn is_cancelled(self) -> bool {
        matches!(self, Self::Cancelled { .. })
    }
}

/// Release transient expert slot pins, residency pins, and pending GPU unpin stacks without
/// synchronizing or truncating device KV/recurrent state (`L76.F.3`, `L100.D.1`).
pub fn release_transient_slot_pins(state: &mut SessionState) {
    if let Some(coord) = &mut state.coordinator {
        coord.clear_transient_pins();
        state.residency = Some(coord.residency().clone());
    }
    if let Some(residency) = &mut state.residency {
        residency.clear_pins();
    }
    if let Some(gpu) = &state.gpu_state
        && let Ok(mut unpin) = gpu.pending_unpin_stack.lock()
    {
        *unpin = None;
    }
}

/// Deterministically release all pinned expert slots, residency pins, and transient GPU unpin stacks held by `state` (`L76.F.3`).
pub fn release_session_slot_pins(state: &mut SessionState) {
    if let Some(coord) = &mut state.coordinator {
        coord.end_token();
        coord.settle_in_flight_tickets();
        state.residency = Some(coord.residency().clone());
    }
    release_transient_slot_pins(state);
}

/// Execution regime selected by [`ChunkedPrefill`] for a token batch of length `M` (`L75.I.1`, `L80.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillRegime {
    /// Single-token GEMV (`M == 1`).
    SingleToken,
    /// Regime A (`2 <= M <= 8`): `qmm_small_m` / `gather_qmm_small_m` sharing weight tiles across `M` activations.
    SmallBatch {
        /// Batch token count (`2..=8`).
        m: usize,
    },
    /// Regime B (`M > 8`): CSR expert-bucketed batch prefill (`qmm` / `gather_qmm`).
    LargeChunk {
        /// Chunk token count (`> 8`).
        m: usize,
    },
}

impl PrefillRegime {
    /// Construct the small-M (`M in 2..=8`) execution regime.
    #[must_use]
    pub const fn small_m(m: usize) -> Self {
        Self::SmallBatch { m }
    }

    /// Construct the CSR expert-bucketed (`M > 8`) execution regime.
    #[must_use]
    pub const fn csr_bucketed(m: usize) -> Self {
        Self::LargeChunk { m }
    }
}

/// Compressed Sparse Row (CSR) expert token-slot buckets for Regime B (`M > 8`) MoE prefill (`L75.I.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrExpertBuckets {
    /// Per-expert CSR row offsets of length `num_experts + 1`.
    pub offsets: Vec<u32>,
    /// Flattened token indices `0..M` grouped by target expert.
    pub token_indices: Vec<u32>,
    /// Flattened routing slot indices `0..top_k` corresponding to `token_indices`.
    pub slot_indices: Vec<u32>,
}

impl CsrExpertBuckets {
    /// Return the slice of `(token_idx, slot_idx)` indices assigned to `expert_id`.
    #[must_use]
    pub fn expert_range(&self, expert_id: usize) -> Option<std::ops::Range<usize>> {
        let start = *self.offsets.get(expert_id)? as usize;
        let end = *self.offsets.get(expert_id + 1)? as usize;
        (start <= end && end <= self.token_indices.len()).then_some(start..end)
    }

    /// Number of active experts with at least one routed token (`M_e > 0`).
    #[must_use]
    pub fn active_expert_count(&self) -> usize {
        self.offsets
            .windows(2)
            .filter(|w| matches!((w.first(), w.get(1)), (Some(&a), Some(&b)) if b > a))
            .count()
    }
}

/// Drives prompt tokens through the forward pass in [`PrefillChunkSize`]-sized batches (`L75.I.1`).
///
/// Every chunk but the last runs [`Model::forward_layers_only`] (no `lm_head`); the last runs
/// [`Model::forward`] so `out_logits` holds the distribution for the final prompt token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkedPrefill {
    /// Number of prompt tokens fused into one batched forward pass.
    chunk_size: PrefillChunkSize,
}

impl ChunkedPrefill {
    /// Create a driver that batches `chunk_size` tokens per forward pass.
    #[must_use]
    pub const fn new(chunk_size: PrefillChunkSize) -> Self {
        Self { chunk_size }
    }

    /// The batch width this driver applies.
    #[must_use]
    pub const fn chunk_size(self) -> PrefillChunkSize {
        self.chunk_size
    }

    /// Classify the execution regime for a batch of `num_tokens` tokens (`L75.I.1`, `L80.E.1`).
    #[must_use]
    pub const fn classify_regime(num_tokens: usize) -> PrefillRegime {
        if num_tokens <= 1 {
            PrefillRegime::SingleToken
        } else if num_tokens <= SMALL_M_MAX_BATCH {
            PrefillRegime::small_m(num_tokens)
        } else {
            PrefillRegime::csr_bucketed(num_tokens)
        }
    }

    /// Group routed `(token, slot)` pairs of shape `[num_tokens, top_k]` into CSR buckets by `expert_id` (`L75.I.1`).
    #[must_use]
    pub fn build_csr_expert_buckets(
        top_k_indices: &[u32],
        num_tokens: usize,
        top_k: usize,
        num_experts: usize,
    ) -> CsrExpertBuckets {
        let total_assignments = num_tokens.saturating_mul(top_k).min(top_k_indices.len());
        let mut counts = vec![0u32; num_experts];
        for &exp in top_k_indices.iter().take(total_assignments) {
            if let Some(c) = counts.get_mut(exp as usize) {
                *c = c.saturating_add(1);
            }
        }
        let mut offsets = vec![0u32; num_experts.saturating_add(1)];
        let mut running = 0u32;
        for (i, &c) in counts.iter().enumerate() {
            if let Some(slot) = offsets.get_mut(i) {
                *slot = running;
            }
            running = running.saturating_add(c);
        }
        if let Some(last) = offsets.last_mut() {
            *last = running;
        }

        let total_valid = running as usize;
        let mut write_heads = offsets.clone();
        let mut token_indices = vec![0u32; total_valid];
        let mut slot_indices = vec![0u32; total_valid];
        for tok in 0..num_tokens {
            for slot in 0..top_k {
                let Some(&exp) = top_k_indices.get(tok * top_k + slot) else {
                    continue;
                };
                let Some(head) = write_heads.get_mut(exp as usize) else {
                    continue;
                };
                let dst = *head as usize;
                if let (Some(t_slot), Some(s_slot), Ok(tok_u32), Ok(slot_u32)) = (
                    token_indices.get_mut(dst),
                    slot_indices.get_mut(dst),
                    u32::try_from(tok),
                    u32::try_from(slot),
                ) {
                    *t_slot = tok_u32;
                    *s_slot = slot_u32;
                    *head = head.saturating_add(1);
                }
            }
        }
        CsrExpertBuckets {
            offsets,
            token_indices,
            slot_indices,
        }
    }

    /// Estimate the total quantized weight + activation bytes read across `num_tokens` tokens (`L75.I.1`).
    #[must_use]
    pub fn estimate_weight_bytes_read(model: &Model, num_tokens: usize, batched: bool) -> u64 {
        if num_tokens == 0 {
            return 0;
        }
        let (hidden, inter, moe_inter, top_k, num_experts, num_layers) = (
            model.config.hidden_size as u64,
            model.config.intermediate_size as u64,
            model.config.moe_intermediate_size.max(1) as u64,
            model.config.num_experts_per_tok.max(1) as u64,
            model.config.num_experts.max(1) as u64,
            model.layers.len() as u64,
        );
        let dense_layer_bytes =
            (3 * hidden * inter * 9).div_euclid(16) + (4 * hidden * hidden * 9).div_euclid(16);
        let single_expert_bytes = (3 * hidden * moe_inter * 9).div_euclid(16);
        let activation_bytes_per_tok = num_layers * hidden * 4 * 6;
        let m = num_tokens as u64;
        if !batched || m == 1 {
            return m
                * (num_layers * (dense_layer_bytes + top_k * single_expert_bytes)
                    + activation_bytes_per_tok);
        }
        let coalesced_experts = ((m * top_k).div_ceil(2)).min(num_experts).max(top_k);
        num_layers * (dense_layer_bytes + coalesced_experts * single_expert_bytes)
            + m * activation_bytes_per_tok
    }

    /// Effective sub-chunk width bounded by [`MAX_CANCELLATION_CHUNK_TOKENS`] (`<= 256` tokens) (`L76.F.3`).
    #[must_use]
    pub fn cancellation_chunk_size(self) -> usize {
        self.chunk_size.get().min(MAX_CANCELLATION_CHUNK_TOKENS)
    }

    /// Process `tokens` in chunks bounded by [`MAX_CANCELLATION_CHUNK_TOKENS`] (`<= 256` tokens),
    /// polling `cancel_token` at every chunk boundary (`L76.F.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a layer forward evaluation fails.
    pub fn run_cancellable(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
        cancel_token: &AtomicBool,
    ) -> flm_common::Result<PrefillCancelOutcome> {
        self.run_cancellable_with_hook(
            model,
            tokens,
            state,
            out_logits,
            cancel_token,
            noop_chunk_boundary_hook,
        )
    }

    /// Process `tokens` in chunks bounded by [`MAX_CANCELLATION_CHUNK_TOKENS`] (`<= 256` tokens),
    /// invoking `on_chunk_boundary(chunk_idx, tokens_processed)` and polling `cancel_token` before
    /// and after every chunk (`L76.F.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a layer forward evaluation fails.
    pub fn run_cancellable_with_hook<F>(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
        cancel_token: &AtomicBool,
        mut on_chunk_boundary: F,
    ) -> flm_common::Result<PrefillCancelOutcome>
    where
        F: FnMut(usize, usize),
    {
        if cancel_token.load(Ordering::Acquire) {
            release_session_slot_pins(state);
            return Ok(PrefillCancelOutcome::Cancelled {
                tokens_before_rollback: 0,
                chunks_before_rollback: 0,
            });
        }
        if tokens.is_empty() {
            return Ok(PrefillCancelOutcome::Completed {
                tokens_prefilled: 0,
                chunks_executed: 0,
            });
        }

        let initial_snapshot = state.try_fork_cow()?;
        let initial_logits = out_logits.to_vec();
        let mut planner = PrefillChunkPlanner::new(tokens, self.cancellation_chunk_size());
        let num_chunks = planner.total_chunks();
        let mut tokens_processed = 0usize;
        let rollback = |state: &mut SessionState,
                        out_logits: &mut [f32],
                        tok_cnt: usize,
                        chk_cnt: usize|
         -> flm_common::Result<PrefillCancelOutcome> {
            state.try_restore(&initial_snapshot)?;
            out_logits.copy_from_slice(&initial_logits);
            release_session_slot_pins(state);
            Ok(PrefillCancelOutcome::Cancelled {
                tokens_before_rollback: tok_cnt,
                chunks_before_rollback: chk_cnt,
            })
        };

        while let Some(slice) = planner.next_chunk() {
            let idx = planner.chunks_yielded() - 1;
            let chunk = slice.tokens();
            on_chunk_boundary(idx, tokens_processed);
            if cancel_token.load(Ordering::Acquire) {
                return rollback(state, out_logits, tokens_processed, idx);
            }
            let final_logits = (idx + 1 == num_chunks).then_some(&mut *out_logits);
            forward_prefill_chunk(model, chunk, state, final_logits)?;
            tokens_processed += chunk.len();
            if cancel_token.load(Ordering::Acquire) {
                return rollback(state, out_logits, tokens_processed, idx + 1);
            }
        }

        Ok(PrefillCancelOutcome::Completed {
            tokens_prefilled: tokens_processed,
            chunks_executed: num_chunks,
        })
    }

    /// Process `tokens` in batches, advancing `state` and writing the final token's logits.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a layer forward evaluation fails.
    pub fn run(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        self.run_with_layer_hook(model, tokens, state, out_logits, noop_prefill_layer_hook)
    }

    /// Process `tokens` in batches while invoking `on_layer_stage(stage, state)` before and after
    /// each layer's MLP/MoE execution pass (`docs/design/memory_budget_and_hot_path.md` §3.8 item 2).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a layer forward evaluation fails.
    pub fn run_with_layer_hook<F>(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
        mut on_layer_stage: F,
    ) -> flm_common::Result<()>
    where
        F: FnMut(PrefillLayerStage, &SessionState),
    {
        if let Some(cancel_token) = ACTIVE_PREFILL_CANCEL_TOKEN.with(|slot| slot.borrow().clone()) {
            return match self.run_cancellable(model, tokens, state, out_logits, &cancel_token)? {
                PrefillCancelOutcome::Completed { .. } => Ok(()),
                PrefillCancelOutcome::Cancelled { .. } => Err(flm_common::Error::Compute(
                    ERR_PREFILL_CANCELLED_AT_CHUNK_BOUNDARY.to_owned(),
                )),
            };
        }
        let mut planner = PrefillChunkPlanner::new(tokens, self.chunk_size.get());
        let num_chunks = planner.total_chunks();
        while let Some(slice) = planner.next_chunk() {
            let final_logits = (planner.chunks_yielded() == num_chunks).then_some(&mut *out_logits);
            forward_prefill_chunk_with_hook(
                model,
                slice.tokens(),
                state,
                final_logits,
                &mut on_layer_stage,
            )?;
        }
        Ok(())
    }

    /// Process `tokens` on the GPU across all `0..model.layers.len` layers in chunks bounded
    /// by `self.chunk_size` (`L83.A.1`), classifying each chunk into [`PrefillRegime`] (`SingleToken`,
    /// `SmallBatch` `2..=8`, or `LargeChunk` `> 8`) and executing on `ComputeDevice` with `0`
    /// `sync_from_device` host fallbacks.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU command recording, submission, or state initialization fails.
    pub fn run_gpu_batched(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
    ) -> flm_common::Result<()> {
        crate::prefill::gpu_batched::run_gpu_batched_impl(self, model, tokens, state, out_logits)
    }

    /// Process an intermediate chunk of `tokens` on the GPU across all layers (`L83.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU command recording, submission, or state initialization fails.
    pub fn run_gpu_batched_intermediate(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
    ) -> flm_common::Result<()> {
        crate::prefill::gpu_batched::run_gpu_batched_intermediate_impl(self, model, tokens, state)
    }

    /// Process an intermediate chunk of `tokens` on the host without `lm_head`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a layer forward evaluation fails.
    pub fn run_intermediate(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
    ) -> flm_common::Result<()> {
        let mut planner = PrefillChunkPlanner::new(tokens, self.chunk_size.get());
        while let Some(slice) = planner.next_chunk() {
            forward_prefill_chunk(model, slice.tokens(), state, None)?;
        }
        Ok(())
    }

    /// Process `tokens` on the GPU while invoking `on_layer_stage(stage, state)` (`L100.D.1`, `L100.D.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if GPU command recording, submission, or state initialization fails.
    pub fn run_gpu_batched_with_hook<F>(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
        on_layer_stage: F,
    ) -> flm_common::Result<()>
    where
        F: FnMut(PrefillLayerStage, &SessionState),
    {
        crate::prefill::gpu_batched::run_gpu_batched_with_hook_impl(
            self,
            model,
            tokens,
            state,
            out_logits,
            on_layer_stage,
        )
    }

    /// Resumes prefill starting after `committed_seq_len` tokens, evaluating only remaining suffix tokens (`L103.I.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if chunked prefill evaluation fails on the remaining prompt suffix tokens.
    pub fn resume_from_prefill_checkpoint(
        self,
        model: &Model,
        tokens: &[u32],
        state: &mut SessionState,
        out_logits: &mut [f32],
        committed_seq_len: usize,
    ) -> flm_common::Result<usize> {
        if committed_seq_len >= tokens.len() {
            return Ok(0);
        }
        let remaining_tokens = match tokens.get(committed_seq_len..) {
            Some(s) => s,
            None => &[],
        };
        if state.token_history.len() < committed_seq_len
            && let Some(prefix) = tokens.get(..committed_seq_len)
        {
            state.token_history.clear();
            state.token_history.extend_from_slice(prefix);
            state.bump_history_epoch();
        }
        self.run(model, remaining_tokens, state, out_logits)?;
        Ok(remaining_tokens.len())
    }
}

pub use flm_model::modules::mla::split_cache::snap_model_state_to_compressed_anchor;

/// Extracts model-shaped compressed FP8 recurrent/MLA KV state up to `chunk_end` tokens (`L103.I.1`, `L149.A.2`).
#[must_use]
pub fn extract_compressed_prefill_state(
    state: &SessionState,
    chunk_end: usize,
) -> (
    flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache,
    flm_model::modules::kda::KdaFp8AnchorCheckpoint,
) {
    flm_model::modules::mla::split_cache::extract_split_mla_and_kda_from_model_state(
        &state.model_state,
        chunk_end,
    )
}

/// Validates and extracts model-shaped compressed FP8 recurrent/MLA KV state up to `chunk_end` tokens (`L149.A.2`).
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if `state` has no layers or fewer evaluated tokens than `chunk_end`.
pub fn try_extract_compressed_prefill_state(
    state: &SessionState,
    chunk_end: usize,
) -> flm_common::Result<(
    flm_model::modules::mla::cache::MlaSplitKvMultiLayerCache,
    flm_model::modules::kda::KdaFp8AnchorCheckpoint,
)> {
    if state.model_state.layers.is_empty() || chunk_end == 0 || state.step < chunk_end {
        return Err(flm_common::Error::InvalidShape(format!(
            "cannot extract compressed prefill state at chunk_end={chunk_end} from session with step={} and {} layers",
            state.step,
            state.model_state.layers.len()
        )));
    }
    Ok(extract_compressed_prefill_state(state, chunk_end))
}

/// Stage observed during per-layer prefill execution (`docs/design/memory_budget_and_hot_path.md` §3.8 item 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillLayerStage {
    /// Immediately after Layer `layer_idx` completes self-attention + residual add and
    /// `schedule_prefill_cross_layer_lookahead(layer_idx -> layer_idx + 1)` has submitted
    /// lookahead prefetch tickets, BEFORE Layer `layer_idx`'s MLP/MoE execution begins.
    BeforeMlp {
        /// Current owner layer index `l`.
        layer_idx: usize,
        /// Number of lookahead prefetch tickets scheduled for `layer_idx + 1`.
        lookahead_scheduled: usize,
    },
    /// Immediately after Layer `layer_idx`'s MLP/MoE execution completes.
    AfterMlp {
        /// Current owner layer index `l`.
        layer_idx: usize,
    },
}

fn noop_chunk_boundary_hook(chunk_idx: usize, tokens_processed: usize) {
    tracing::trace!(chunk_idx, tokens_processed, "prefill chunk boundary");
}

pub(crate) fn noop_prefill_layer_hook(stage: PrefillLayerStage, session_state: &SessionState) {
    tracing::trace!(?stage, step = session_state.step, "prefill layer stage");
}

fn forward_prefill_chunk(
    model: &Model,
    chunk: &[u32],
    state: &mut SessionState,
    final_logits: Option<&mut [f32]>,
) -> flm_common::Result<()> {
    forward_prefill_chunk_with_hook(model, chunk, state, final_logits, noop_prefill_layer_hook)
}

/// Maximum tokens submitted in a single `model.forward_batch` command buffer for models using
/// runtime extensions (e.g. Gemma-4 PLE) so large agent tool-schema prompts avoid TDR /
/// `VK_ERROR_DEVICE_LOST` timeouts and excessive activation scratch on 4 GiB discrete GPUs.
const RUNTIME_EXT_PREFILL_SUBCHUNK_TOKENS: usize = 256;

fn forward_runtime_ext_prefill_chunked(
    model: &Model,
    chunk: &[u32],
    state: &mut SessionState,
    mut final_logits: Option<&mut [f32]>,
) -> flm_common::Result<()> {
    if chunk.len() <= RUNTIME_EXT_PREFILL_SUBCHUNK_TOKENS {
        return model.forward_batch(chunk, &mut state.model_state, final_logits);
    }
    let total_subchunks = chunk.len().div_ceil(RUNTIME_EXT_PREFILL_SUBCHUNK_TOKENS);
    for (idx, subchunk) in chunk
        .chunks(RUNTIME_EXT_PREFILL_SUBCHUNK_TOKENS)
        .enumerate()
    {
        let logits_arg = if idx + 1 == total_subchunks {
            final_logits.take()
        } else {
            None
        };
        model.forward_batch(subchunk, &mut state.model_state, logits_arg)?;
    }
    Ok(())
}

fn forward_prefill_chunk_with_hook<F>(
    model: &Model,
    chunk: &[u32],
    state: &mut SessionState,
    final_logits: Option<&mut [f32]>,
    on_layer_stage: F,
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let is_final_chunk = final_logits.is_some();
    if model.gemma4_ext.is_some() || model.has_runtime_extensions() {
        forward_runtime_ext_prefill_chunked(model, chunk, state, final_logits)?;
    } else {
        match ChunkedPrefill::classify_regime(chunk.len()) {
            PrefillRegime::SingleToken if state.coordinator.is_none() => {
                if let Some(ref cv) = crate::control_vector::active_control_vectors(model, state) {
                    crate::control_vector::forward_with_control_vectors(
                        model,
                        chunk,
                        &mut state.model_state,
                        final_logits,
                        Some(cv),
                    )?;
                } else {
                    model.forward_batch(chunk, &mut state.model_state, final_logits)?;
                }
            }
            PrefillRegime::SingleToken
            | PrefillRegime::SmallBatch { m: _ }
            | PrefillRegime::LargeChunk { m: _ } => {
                forward_chunk_batched(model, chunk, state, final_logits, on_layer_stage)?;
            }
        }
    }
    state.step += chunk.len();
    state.token_history.extend_from_slice(chunk);
    if is_final_chunk {
        if let Some(coord) = &mut state.coordinator {
            coord.end_token();
        }
        state.finalize_prefill_decode_step0_predictions(model, None)?;
    }
    Ok(())
}

fn forward_gqa_batch(
    gqa: &flm_model::modules::gqa::GqaAttention,
    norm_batch: &[f32],
    num_tokens: usize,
    cache: &mut flm_model::modules::gqa::GqaKvCache,
    attn_batch: &mut [f32],
) -> flm_common::Result<()> {
    gqa.forward_batch(norm_batch, num_tokens, cache, attn_batch)
}

fn forward_mlp_batch_parallel(
    mlp: &MlpModule,
    m_in_batch: &[f32],
    num_tokens: usize,
    h_mlp_batch: &mut [f32],
) {
    match mlp {
        MlpModule::Moe(moe) => moe.forward_batch(m_in_batch, num_tokens, h_mlp_batch),
        MlpModule::Dense(dense) => dense.forward_batch(m_in_batch, num_tokens, h_mlp_batch),
    }
}

fn embed_gather_batch_parallel(
    model: &Model,
    tokens: &[u32],
    hidden_dim: usize,
    h_batch: &mut [f32],
) -> flm_common::Result<()> {
    const EMBED_TOKENS_PER_CHUNK: usize = 8;
    let vocab = model.config.vocab_size;
    if tokens.len() >= EMBED_TOKENS_PER_CHUNK
        && hidden_dim > 0
        && tokens
            .iter()
            .all(|&tok| usize::try_from(tok).is_ok_and(|idx| idx < vocab))
    {
        flm_common::parallel_scoped::scoped_chunks_mut(
            h_batch,
            EMBED_TOKENS_PER_CHUNK * hidden_dim,
            |chunk_idx, h_sub| {
                let first_tok = chunk_idx * EMBED_TOKENS_PER_CHUNK;
                let n_tok = h_sub.len().div_euclid(hidden_dim);
                if let Some(tok_sub) = tokens.get(first_tok..first_tok + n_tok)
                    && let Err(err) = model.word_embeddings.embed_gather(tok_sub, None, h_sub)
                {
                    tracing::warn!(error = %err, "parallel embed_gather chunk failed");
                }
            },
        );
        return Ok(());
    }
    model.word_embeddings.embed_gather(tokens, None, h_batch)
}

#[inline]
fn scale_chunk_slice_if_some(buf: &mut [f32], scale: Option<f32>) {
    if let Some(s) = scale {
        for val in buf.iter_mut() {
            *val *= s;
        }
    }
}

#[inline]
fn add_residual_and_rmsnorm_batch(
    h_batch: &mut [f32],
    delta_batch: &[f32],
    norm: &flm_model::modules::norm::RmsNorm,
    num_tokens: usize,
    out_batch: &mut [f32],
) {
    if norm.has_lowrank_gate() {
        for (dst, &src) in h_batch.iter_mut().zip(delta_batch.iter()) {
            *dst += src;
        }
        norm.forward_batch(h_batch, num_tokens, out_batch);
    } else {
        flm_ops::kernels::attention_gqa_decode::parallel_add_rmsnorm_cpu(
            h_batch,
            delta_batch,
            None,
            &norm.weight,
            norm.eps,
            out_batch,
        );
    }
}

fn finalize_chunk_batched_tail(
    model: &Model,
    ms: &mut flm_model::model::ModelState,
    num_tokens: usize,
    hidden_dim: usize,
    out_logits: Option<&mut [f32]>,
) -> flm_common::Result<()> {
    let last_range = (num_tokens - 1) * hidden_dim..num_tokens * hidden_dim;
    if let Some(last_tok_h) = ms.h.get(last_range.clone())
        && let Some(last_hidden) = ms.last_hidden.get_mut(..hidden_dim)
    {
        last_hidden.copy_from_slice(last_tok_h);
        if num_tokens > 1 {
            ms.h.copy_within(last_range, 0);
        }
    }
    if let Some(logits) = out_logits {
        let last_h = ms
            .last_hidden
            .get(..hidden_dim)
            .ok_or_else(|| flm_common::Error::InvalidShape("last_hidden too small".to_owned()))?;
        let norm_h = ms
            .final_normed
            .get_mut(..hidden_dim)
            .ok_or_else(|| flm_common::Error::InvalidShape("final_normed too small".to_owned()))?;
        model.norm.forward(last_h, norm_h);
        model.project_final_head(norm_h, logits);
    }
    Ok(())
}

fn forward_chunk_batched<F>(
    model: &Model,
    tokens: &[u32],
    state: &mut SessionState,
    out_logits: Option<&mut [f32]>,
    mut on_layer_stage: F,
) -> flm_common::Result<()>
where
    F: FnMut(PrefillLayerStage, &SessionState),
{
    let hidden_dim = model.config.hidden_size;
    let num_tokens = tokens.len();
    let total_elems = num_tokens * hidden_dim;
    state.model_state.ensure_scratch_capacity(total_elems);

    let invalid_scratch = |msg: &str| flm_common::Error::InvalidShape(msg.to_owned());
    {
        let h_batch = state
            .model_state
            .h
            .get_mut(..total_elems)
            .ok_or_else(|| invalid_scratch("scratch h too small"))?;
        embed_gather_batch_parallel(model, tokens, hidden_dim, h_batch)?;
        scale_chunk_slice_if_some(h_batch, model.embedding_multiplier());
    }
    let residual_mult = model.residual_multiplier();
    let has_cv = crate::control_vector::active_control_vectors(model, state).is_some();

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        {
            let ms = &mut state.model_state;
            let h_batch =
                ms.h.get_mut(..total_elems)
                    .ok_or_else(|| invalid_scratch("scratch h too small"))?;
            let h_norm_batch = ms
                .h_norm
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch h_norm too small"))?;
            let h_attn_batch = ms
                .h_attn
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch h_attn too small"))?;
            let m_in_batch = ms
                .m_in
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch m_in too small"))?;
            let layer_state = ms.layers.get_mut(layer_idx).ok_or_else(|| {
                flm_common::Error::Config(format!("layer {layer_idx}: missing execution state"))
            })?;

            if layer_idx == 0 {
                if layer.input_layernorm.has_lowrank_gate() {
                    layer
                        .input_layernorm
                        .forward_batch(h_batch, num_tokens, h_norm_batch);
                } else {
                    flm_ops::kernels::attention_gqa_decode::parallel_rmsnorm_batch_cpu(
                        h_batch,
                        &layer.input_layernorm.weight,
                        layer.input_layernorm.eps,
                        h_norm_batch,
                    );
                }
            }

            match (&layer.attention, layer_state) {
                (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
                    forward_gqa_batch(gqa, h_norm_batch, num_tokens, cache, h_attn_batch)?;
                }
                (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                    mla.forward_batch(h_norm_batch, num_tokens, cache, h_attn_batch);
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
                    kda.forward_batch(
                        h_norm_batch,
                        num_tokens,
                        (conv_q, conv_k, conv_v),
                        ssm,
                        h_attn_batch,
                    );
                }
                (AttentionModule::Mamba2(weights), LayerState::Mamba2(mamba)) => {
                    mamba.ensure_layer_weights(weights);
                    flm_model::modules::RecurrentLayerState::step_chunk(
                        mamba.as_mut(),
                        h_norm_batch,
                        num_tokens,
                        h_attn_batch,
                    )?;
                }
                (AttentionModule::Rwkv7(weights), LayerState::Rwkv7(rwkv)) => {
                    rwkv.ensure_layer_weights(weights);
                    flm_model::modules::RecurrentLayerState::step_chunk(
                        rwkv.as_mut(),
                        h_norm_batch,
                        num_tokens,
                        h_attn_batch,
                    )?;
                }
                _ => {
                    return Err(flm_common::Error::Config(format!(
                        "layer {layer_idx}: attention module and state disagree"
                    )));
                }
            }
            layer.apply_post_self_attn_norm_batch_inplace(h_attn_batch, num_tokens);
            if let Some(res_mult) = residual_mult {
                for val in h_attn_batch.iter_mut() {
                    *val *= res_mult;
                }
            }

            add_residual_and_rmsnorm_batch(
                h_batch,
                h_attn_batch,
                &layer.post_attention_layernorm,
                num_tokens,
                m_in_batch,
            );
        }

        let h_mid_vec = std::mem::take(&mut state.model_state.h);
        let lookahead_res = if let Some(x_mid_slice) = h_mid_vec.get(..total_elems) {
            state.schedule_prefill_cross_layer_lookahead(model, layer_idx, x_mid_slice)
        } else {
            Ok(0)
        };
        state.model_state.h = h_mid_vec;
        let lookahead_scheduled = lookahead_res?;
        on_layer_stage(
            PrefillLayerStage::BeforeMlp {
                layer_idx,
                lookahead_scheduled,
            },
            state,
        );

        {
            let ms = &mut state.model_state;
            let m_in_batch = ms
                .m_in
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch m_in too small"))?;
            let h_mlp_batch = ms
                .h_mlp
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch h_mlp too small"))?;
            forward_mlp_batch_parallel(&layer.mlp, m_in_batch, num_tokens, h_mlp_batch);
            layer.apply_post_feedforward_norm_batch_inplace(h_mlp_batch, num_tokens);
            if let Some(res_mult) = residual_mult {
                for val in h_mlp_batch.iter_mut() {
                    *val *= res_mult;
                }
            }
        }
        if !has_cv && model.hidden_clip.is_none() {
            let next_norm = model
                .layers
                .get(layer_idx + 1)
                .map_or(&model.norm, |l| &l.input_layernorm);
            let ms = &mut state.model_state;
            let h_batch =
                ms.h.get_mut(..total_elems)
                    .ok_or_else(|| invalid_scratch("scratch h too small"))?;
            let h_norm_batch = ms
                .h_norm
                .get_mut(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch h_norm too small"))?;
            let h_mlp_batch = ms
                .h_mlp
                .get(..total_elems)
                .ok_or_else(|| invalid_scratch("scratch h_mlp too small"))?;
            add_residual_and_rmsnorm_batch(
                h_batch,
                h_mlp_batch,
                next_norm,
                num_tokens,
                h_norm_batch,
            );
        } else {
            crate::control_vector::apply_chunk_post_mlp_epilogue(
                model,
                layer_idx,
                num_tokens,
                state,
                total_elems,
            )?;
        }
        on_layer_stage(PrefillLayerStage::AfterMlp { layer_idx }, state);
    }

    finalize_chunk_batched_tail(
        model,
        &mut state.model_state,
        num_tokens,
        hidden_dim,
        out_logits,
    )
}

#[cfg(test)]
mod tests;
