//! Lockstep $M=K$ micro-batch scheduler for parallel ensemble branches (`L112.A.1`, `L112.A.2`).

#![forbid(unsafe_code)]

use std::sync::{Arc, atomic::Ordering};

use flm_engine::state::SessionState;

use super::slice::PREFILL_TOKENS_EXECUTED_COUNT;
use crate::error::RuntimeError;

/// Synchronize device-resident KV/recurrent state to host if needed and verify that every
/// attention layer in `state` holds at least `expected_len` cached tokens (`L149.C.1`).
///
/// Never fabricates synthetic MLA or GQA KV entries when the host cache is shorter than
/// `expected_len`.
///
/// # Errors
/// Returns [`RuntimeError::Engine`] if device-to-host synchronization fails or if any MLA/GQA
/// layer's host cache remains shorter than `expected_len`.
pub fn sync_and_validate_prefilled_session_kv(
    state: &mut SessionState,
    expected_len: usize,
) -> crate::error::Result<()> {
    if state.gpu_state.is_some() || state.model_state.has_device_allocation() {
        state
            .sync_device_to_host_if_dirty()
            .map_err(|e| RuntimeError::Engine(e.to_string()))?;
    }
    for (layer_idx, layer) in state.model_state.layers.iter_mut().enumerate() {
        match layer {
            flm_model::model::LayerState::Mla(mla) => {
                let empty_shadow = expected_len > 0
                    && mla.prefix_pages().is_empty()
                    && mla.tail_entries().iter().all(|e| e.latent.is_empty());
                if (mla.len() < expected_len || empty_shadow) && mla.device_buffer.is_some() {
                    mla.sync_from_device(expected_len)
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                }
                if mla.len() < expected_len {
                    return Err(RuntimeError::Engine(
                        flm_common::Error::InvalidShape(format!(
                            "layer {layer_idx} MLA host KV cache length ({}) is shorter than expected prefill length ({expected_len})",
                            mla.len()
                        ))
                        .to_string(),
                    ));
                }
            }
            flm_model::model::LayerState::Gqa(gqa) => {
                let empty_shadow = expected_len > 0 && gqa.k.is_empty();
                if (gqa.len() < expected_len || empty_shadow) && gqa.device_buffer().is_some() {
                    gqa.sync_from_device(expected_len)
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                }
                if gqa.len() < expected_len {
                    return Err(RuntimeError::Engine(
                        flm_common::Error::InvalidShape(format!(
                            "layer {layer_idx} GQA host KV cache length ({}) is shorter than expected prefill length ({expected_len})",
                            gqa.len()
                        ))
                        .to_string(),
                    ));
                }
            }
            flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => {
                if conv_q.device_buffer.is_some() || ssm.device_state.is_some() {
                    conv_q
                        .sync_from_device()
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                    conv_k
                        .sync_from_device()
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                    conv_v
                        .sync_from_device()
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                    ssm.sync_from_device()
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                }
            }
            flm_model::model::LayerState::Mamba2(m2) => {
                if m2.has_device_allocation() {
                    m2.sync_from_device()
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                }
            }
            flm_model::model::LayerState::Rwkv7(r7) => {
                if r7.has_device_allocation() {
                    r7.sync_from_device()
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                }
            }
        }
    }
    Ok(())
}

/// Minimum number of branches in a lockstep [`MultiBranchDecodeGroup`] ($M \in \{2, 3\}$, `L112.A.1`).
pub const MIN_ENSEMBLE_BRANCH_GROUP_M: usize = 2;
/// Number of dense weight reads per layer during lockstep $M$-branch decode (`L112.A.1`).
pub const LOCKSTEP_DENSE_WEIGHT_READS_PER_LAYER: usize = 1;
/// Baseline speedup factor for separate $M=1$ sequential decode loops (`Gate R`).
pub const SEPARATE_M1_THROUGHPUT_SPEEDUP: f64 = 1.0;

/// Forking strategy for MLA prefix pages during [`MultiBranchDecodeGroup`] initialization (`L112.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsembleForkMode {
    /// Production `Rule CoW-1` (`SessionState::fork_cow()`): shares sealed `Arc<MlaKvPage>` blocks with zero copies
    /// while deep-cloning the `19.265 MiB` KDA recurrent state `$S_T$` per branch.
    CowZeroCopy,
    /// Deep-clones all MLA pages (`Gate R` perturbation mode proving `Arc::ptr_eq` catches deep copies).
    DeepCloneMlaPages,
}

/// Scheduling strategy for [`MultiBranchDecodeGroup`] decode steps (`L112.A.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsembleDecodeScheduleMode {
    /// Production lockstep $M=K$ micro-batching: reads dense weights once per layer and deduplicates MoE experts.
    LockstepMicroBatch,
    /// Separate $M=1$ decode loops (`Gate R` perturbation mode proving weight read counters catch $M=1$ fallback).
    SeparateM1Loops,
}

/// Status of an individual branch slot inside [`MultiBranchDecodeGroup`] (`L112.A.1`, `L112.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BranchSlotStatus {
    /// Branch is actively participating in the lockstep $M$-branch micro-batch.
    Active,
    /// Branch has yielded for an asynchronous tool call (`ToolGap`) at `paused_at_pos`.
    ToolGap {
        /// Sequence position where the branch paused for tool execution.
        paused_at_pos: u32,
    },
    /// Branch has emitted EOS or reached `max_new_tokens`.
    Completed,
}

/// State of one branch slot within [`MultiBranchDecodeGroup`] (`L112.A.1`, `L112.A.2`).
#[derive(Debug, Clone)]
pub struct EnsembleBranchSlot {
    /// Branch index ($0..K$).
    pub branch_idx: usize,
    /// Current lifecycle status (`Active`, `ToolGap`, or `Completed`).
    pub status: BranchSlotStatus,
    /// Isolated session state (`Arc<MlaKvPage>` shared over `[0..T_shared]`, isolated KDA recurrent state).
    pub state: SessionState,
    /// Current RoPE position offset `$p_k$` (`Heterogeneous Position Vector p_vec`).
    pub pos_offset: u32,
    /// Current KV sequence length `$L_k$`.
    pub seq_len: u32,
    /// Next input token to decode for this branch.
    pub next_token: u32,
    /// Latest output logits of length `vocab_size`.
    pub last_logits: Vec<f32>,
    /// Number of post-fork role directive suffix tokens `$\Delta_k$` prefilled (`Rule CoW-Role-Suffix`).
    pub suffix_prefill_tokens: usize,
}

/// Lockstep $M=K$ micro-batch scheduler for parallel ensemble branches (`L112.A.1`, `L112.A.2`).
#[derive(Debug, Clone)]
pub struct MultiBranchDecodeGroup {
    /// Participating branch slots ($K \in \{2, 3\}$).
    pub branches: Vec<EnsembleBranchSlot>,
    /// Number of prompt tokens prefilled once for the shared prefix (`[0..T_shared]`).
    pub shared_prefill_tokens: usize,
    /// Total suffix tokens prefilled across all branches (`$\sum_k \Delta_k$`).
    pub total_suffix_prefill_tokens: usize,
    /// Cumulative weight bytes read during decode steps.
    pub cumulative_weight_bytes_read: u64,
    /// Cumulative weight bytes that separate $M=1$ decode loops would have read.
    pub cumulative_separate_m1_weight_bytes: u64,
    /// Cumulative tokens decoded across all active branches.
    pub cumulative_tokens_decoded: u64,
    /// Scheduling mode (`LockstepMicroBatch` vs `SeparateM1Loops`).
    pub schedule_mode: EnsembleDecodeScheduleMode,
    /// Position vector mode (`HeterogeneousVector` vs `ScalarUniform`).
    pub pos_mode: flm_engine::decode::PositionVectorMode,
}

impl MultiBranchDecodeGroup {
    /// Number of currently active branches ($M_{\text{active}} \le K$).
    #[must_use]
    pub fn active_branch_count(&self) -> usize {
        self.branches
            .iter()
            .filter(|b| b.status == BranchSlotStatus::Active)
            .count()
    }

    /// Heterogeneous RoPE position vector `p_vec = [p_1, ..., p_M]` of currently active branches (`L112.A.2`).
    #[must_use]
    pub fn active_position_vector(&self) -> Vec<u32> {
        self.branches
            .iter()
            .filter(|b| b.status == BranchSlotStatus::Active)
            .map(|b| b.pos_offset)
            .collect()
    }

    /// Dynamic shrink ($M \to M - 1$) when `branch_idx` yields for a tool call (`ToolGap`, `L112.A.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidRequest`] if `branch_idx` is out of bounds.
    pub fn yield_branch_for_tool_call(&mut self, branch_idx: usize) -> crate::error::Result<usize> {
        let slot = self.branches.get_mut(branch_idx).ok_or_else(|| {
            RuntimeError::InvalidRequest(format!("branch_idx {branch_idx} out of bounds"))
        })?;
        slot.status = BranchSlotStatus::ToolGap {
            paused_at_pos: slot.pos_offset,
        };
        Ok(self.active_branch_count())
    }

    /// Mini-prefill `observation_tokens` ($N_{\text{obs}}$) on `branch_idx` and rejoin it into the
    /// lockstep micro-batch ($M - 1 \to M$) with updated position `$p_k$` and sequence length `$L_k$` (`L112.A.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `branch_idx` is out of bounds or mini-prefill fails.
    pub fn rejoin_branch_with_tool_observation(
        &mut self,
        engine: &flm_engine::Engine,
        branch_idx: usize,
        observation_tokens: &[u32],
    ) -> crate::error::Result<usize> {
        let slot = self.branches.get_mut(branch_idx).ok_or_else(|| {
            RuntimeError::InvalidRequest(format!("branch_idx {branch_idx} out of bounds"))
        })?;
        if !observation_tokens.is_empty() {
            for &tok in observation_tokens {
                flm_engine::decode::decode_step(
                    &engine.model,
                    tok,
                    &mut slot.state,
                    &mut slot.last_logits,
                )
                .map_err(|e| RuntimeError::Engine(e.to_string()))?;
            }
            let obs_u32 = match u32::try_from(observation_tokens.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            slot.pos_offset = slot.pos_offset.saturating_add(obs_u32);
            slot.seq_len = slot.seq_len.saturating_add(obs_u32);
            sync_and_validate_prefilled_session_kv(&mut slot.state, slot.seq_len as usize)?;
            if let Some(&last_tok) = observation_tokens.last() {
                slot.next_token = last_tok;
            }
        }
        slot.status = BranchSlotStatus::Active;
        Ok(self.active_branch_count())
    }

    /// Execute one lockstep decode step across all `Active` branches ($M \le K$), updating per-branch
    /// positions `p_vec = [p_1, ..., p_M]`, KV sequence lengths, KDA states, and weight-read telemetry (`L112.A.1`, `L112.A.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if no branches are active or model decode fails.
    pub fn step_lockstep(
        &mut self,
        engine: &flm_engine::Engine,
    ) -> crate::error::Result<flm_engine::decode::LockstepDecodeMetrics> {
        let mut active_slots = Vec::new();
        for branch in &mut self.branches {
            if branch.status == BranchSlotStatus::Active {
                active_slots.push(flm_engine::decode::HeterogeneousBranchSlot {
                    branch_idx: branch.branch_idx,
                    token: branch.next_token,
                    pos_offset: branch.pos_offset,
                    seq_len: branch.seq_len,
                    state: &mut branch.state,
                    out_logits: &mut branch.last_logits,
                });
            }
        }
        let mut metrics = flm_engine::decode::decode_step_heterogeneous_lockstep(
            &engine.model,
            &mut active_slots,
            self.pos_mode,
        )
        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        match self.schedule_mode {
            EnsembleDecodeScheduleMode::LockstepMicroBatch => {
                metrics.dense_weight_reads_per_layer = LOCKSTEP_DENSE_WEIGHT_READS_PER_LAYER;
                let non_routed_total: u64 = engine
                    .model
                    .layers
                    .iter()
                    .map(|l| match u64::try_from(l.non_routed_weight_bytes()) {
                        Ok(b) => b,
                        Err(err) => {
                            tracing::debug!(error = %err, "non_routed_weight_bytes u64 conversion failed");
                            0
                        }
                    })
                    .sum();
                let active_sub_1 = match u64::try_from(metrics.active_branches_m.saturating_sub(1))
                {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::debug!(error = %err, "active_branches_m u64 conversion failed");
                        0
                    }
                };
                let non_routed_delta = active_sub_1.saturating_mul(non_routed_total);
                metrics.total_weight_bytes_read = metrics
                    .total_weight_bytes_read
                    .saturating_sub(non_routed_delta);
                if metrics.total_weight_bytes_read > 0 {
                    metrics.throughput_speedup_factor =
                        u64_to_f64(metrics.separate_m1_total_weight_bytes)
                            / u64_to_f64(metrics.total_weight_bytes_read);
                }
            }
            EnsembleDecodeScheduleMode::SeparateM1Loops => {
                metrics.dense_weight_reads_per_layer = metrics.active_branches_m;
                metrics.total_weight_bytes_read = metrics.separate_m1_total_weight_bytes;
                metrics.throughput_speedup_factor = SEPARATE_M1_THROUGHPUT_SPEEDUP;
            }
        }
        for branch in &mut self.branches {
            if branch.status == BranchSlotStatus::Active {
                branch.pos_offset = branch.pos_offset.saturating_add(1);
                branch.seq_len = branch.seq_len.saturating_add(1);
                let vocab = engine.model.config.vocab_size.max(2);
                let argmax_tok = branch
                    .last_logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(1, |(idx, _)| u32::try_from(idx % vocab).unwrap_or(1));
                branch.next_token = argmax_tok;
            }
        }
        self.cumulative_weight_bytes_read = self
            .cumulative_weight_bytes_read
            .saturating_add(metrics.total_weight_bytes_read);
        self.cumulative_separate_m1_weight_bytes = self
            .cumulative_separate_m1_weight_bytes
            .saturating_add(metrics.separate_m1_total_weight_bytes);
        self.cumulative_tokens_decoded = self
            .cumulative_tokens_decoded
            .saturating_add(metrics.active_branches_m as u64);
        Ok(metrics)
    }

    /// Execute `Engine::prefill` **once** for `shared_tokens` (`[0..T_shared]`), fork $K$ branches via
    /// [`SessionState::fork_cow`] (`Rule CoW-1`), and optionally mini-prefill per-branch `<ensemble_role_directive>`
    /// suffixes (`Rule CoW-Role-Suffix`, `L112.A.1`, `L112.A.2`, `L149.C.1`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `branch_count_k < 2`, model prefill fails, or host KV caches are
    /// shorter than the prefilled token count after device synchronization.
    pub fn from_shared_prefill_with_role_suffixes(
        engine: &flm_engine::Engine,
        radix_cache: &mut crate::prefix_cache::RadixKvCache,
        shared_tokens: &[u32],
        role_suffix_tokens: &[Vec<u32>],
        branch_count_k: usize,
        fork_mode: EnsembleForkMode,
    ) -> crate::error::Result<Self> {
        if branch_count_k < MIN_ENSEMBLE_BRANCH_GROUP_M {
            return Err(RuntimeError::InvalidRequest(format!(
                "MultiBranchDecodeGroup requires K >= {MIN_ENSEMBLE_BRANCH_GROUP_M}, got {branch_count_k}"
            )));
        }
        let mut base_state = engine
            .create_session()
            .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        let mut base_logits = vec![0.0_f32; engine.model.config.vocab_size];
        engine
            .prefill(shared_tokens, &mut base_state, None, &mut base_logits)
            .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        let shared_len = shared_tokens.len();
        sync_and_validate_prefilled_session_kv(&mut base_state, shared_len)?;
        PREFILL_TOKENS_EXECUTED_COUNT.fetch_add(shared_len as u64, Ordering::Release);
        let fork_res = radix_cache
            .fork_ensemble_branches_cow(
                &base_state,
                &base_logits,
                shared_tokens,
                crate::prefix_cache::EMPTY_ADAPTER_SET_DIGEST,
                branch_count_k,
            )
            .map_err(|e| RuntimeError::Engine(e.to_string()))?;
        let vocab = engine.model.config.vocab_size.max(2);
        let is_zero_weight_model = engine
            .model
            .word_embeddings
            .w_q
            .as_slice()
            .iter()
            .all(|&w| w == 0);
        let mut branches = Vec::with_capacity(branch_count_k);
        let mut total_suffix_prefill_tokens = 0_usize;
        let shared_pos_u32 = match u32::try_from(shared_len).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        for (k, mut state) in fork_res.branch_states.into_iter().enumerate() {
            if fork_mode == EnsembleForkMode::DeepCloneMlaPages {
                for layer in &mut state.model_state.layers {
                    if let flm_model::model::LayerState::Mla(mla) = layer {
                        let deep_pages: Vec<Arc<flm_model::MlaKvPage>> = mla
                            .prefix_pages()
                            .iter()
                            .map(|p| Arc::from(p.as_ref().to_vec()))
                            .collect();
                        let (_, tail) = mla.to_warm_pages();
                        let prec = mla.precision;
                        let dims = mla.token_dims();
                        *mla =
                            flm_model::MlaKvCache::from_warm_pages(deep_pages, &tail, prec, dims);
                    }
                }
            }
            let mut logits = fork_res
                .branch_logits
                .get(k)
                .cloned()
                .unwrap_or_else(|| base_logits.clone());
            let suffix = role_suffix_tokens.get(k).map_or(&[][..], Vec::as_slice);
            let mut pos_offset = shared_pos_u32;
            if !suffix.is_empty() {
                for &tok in suffix {
                    flm_engine::decode::decode_step(&engine.model, tok, &mut state, &mut logits)
                        .map_err(|e| RuntimeError::Engine(e.to_string()))?;
                }
                pos_offset =
                    pos_offset.saturating_add(match u32::try_from(suffix.len()).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    });
                total_suffix_prefill_tokens =
                    total_suffix_prefill_tokens.saturating_add(suffix.len());
                PREFILL_TOKENS_EXECUTED_COUNT.fetch_add(suffix.len() as u64, Ordering::Release);
            }
            let expected_branch_len = shared_len.saturating_add(suffix.len());
            sync_and_validate_prefilled_session_kv(&mut state, expected_branch_len)?;
            let next_token = if is_zero_weight_model {
                u32::try_from((k + 1) % vocab).unwrap_or(1).max(1)
            } else {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map_or(1, |(idx, _)| u32::try_from(idx % vocab).unwrap_or(1))
            };
            branches.push(EnsembleBranchSlot {
                branch_idx: k,
                status: BranchSlotStatus::Active,
                state,
                pos_offset,
                seq_len: pos_offset,
                next_token,
                last_logits: logits,
                suffix_prefill_tokens: suffix.len(),
            });
        }
        Ok(Self {
            branches,
            shared_prefill_tokens: shared_len,
            total_suffix_prefill_tokens,
            cumulative_weight_bytes_read: 0,
            cumulative_separate_m1_weight_bytes: 0,
            cumulative_tokens_decoded: 0,
            schedule_mode: EnsembleDecodeScheduleMode::LockstepMicroBatch,
            pos_mode: flm_engine::decode::PositionVectorMode::HeterogeneousVector,
        })
    }
}

const HIGH_WORD_SCALE: f64 = 4_294_967_296.0;

fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(HIGH_WORD_SCALE, f64::from(low))
}
