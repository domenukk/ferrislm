//! Session checkpointing, radix KV cache metrics, and prefill admission gate helpers for [`RuntimeBackend`] (`L139.B.2`, `L149.A.2`).

#![forbid(unsafe_code)]

use std::{sync::Arc, time::Duration};

use flm_runtime::{
    LocalBackend, PrefillAdmissionStats, RadixKvCache, RunPriority, Runtime, RuntimeOptions,
    SessionId, TenantId, TenantRegistry, TenantScope,
};

use super::{
    backend::{
        DEFAULT_PUBLIC_TENANT_LABEL, PRIORITY_HEADER_BULK, PRIORITY_HEADER_INTERACTIVE,
        RuntimeBackend,
    },
    lora_cache::{
        AdapterCacheKey, ScopedSessionState, current_effective_adapter_digest,
        resolve_effective_adapter_identity,
    },
};

/// Incremental prefix-reuse telemetry for a single [`RuntimeBackend::write_session_rolling_checkpoint_with_report`] call (`L180.F`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollingCheckpointWriteReport {
    /// Output `.flmprefix.slot{0,1}` path written atomically.
    pub path: std::path::PathBuf,
    /// Total committed token length captured in the checkpoint.
    pub committed_seq_len: usize,
    /// Prefix tokens reused from cached `SessionState` without re-prefilling.
    pub reused_tokens: usize,
    /// Newly appended delta tokens prefilled on this turn (`0` when fully cached).
    pub prefilled_tokens: usize,
}

impl RuntimeBackend {
    /// Cumulative prefix tokens reused without re-prefilling across [`Self::write_session_rolling_checkpoint`] calls (`L180.F`).
    #[must_use]
    pub fn rolling_checkpoint_reused_tokens(&self) -> u64 {
        self.rolling_ckpt_reused_tokens
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Cumulative delta tokens actually prefilled across [`Self::write_session_rolling_checkpoint`] calls (`L180.F`).
    #[must_use]
    pub fn rolling_checkpoint_prefilled_tokens(&self) -> u64 {
        self.rolling_ckpt_prefilled_tokens
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    /// Return the active [`flm_runtime::QuantumPolicy`] governing time-sliced multi-session scheduling (`L139.B.2`).
    #[must_use]
    pub const fn quantum_policy(&self) -> flm_runtime::QuantumPolicy {
        self.quantum_policy
    }

    /// Return the active [`flm_runtime::BatchCoalescingWindow`] for multi-session decode wave coalescing (`L139.B.2`).
    #[must_use]
    pub const fn batch_coalescing_window(&self) -> &flm_runtime::BatchCoalescingWindow {
        &self.coalescing_window
    }

    /// Set the maximum decode batch size for multi-session coalescing (`L140.B.2`).
    #[must_use]
    pub fn with_max_batch_size(mut self, max_batch_size: usize) -> Self {
        self.coalescing_window.max_batch_m = max_batch_size;
        flm_runtime::worker::set_max_batch_size(max_batch_size);
        self
    }

    /// Return the active maximum decode batch size (`L140.B.2`).
    #[must_use]
    pub const fn max_batch_size(&self) -> usize {
        self.coalescing_window.max_batch_m
    }

    /// Return a snapshot of the observed decode batch size histogram (`L140.B.2`).
    #[must_use]
    pub fn decode_batch_size_histogram(&self) -> flm_runtime::worker::DecodeBatchSizeSnapshot {
        flm_runtime::worker::decode_batch_size_snapshot()
    }

    /// Execute a multi-session decode batch directly across `slots` (`L140.B.2`).
    ///
    /// # Errors
    /// Returns [`flm_runtime::RuntimeError`] if no runtime is attached or execution fails.
    pub fn step_multi_session_decode_batch(
        &self,
        slots: &mut [flm_runtime::MultiSessionDecodeSlot<'_>],
    ) -> Result<flm_runtime::MultiSessionDecodeBatchReport, flm_runtime::RuntimeError> {
        let rt = self.runtime.as_ref().ok_or_else(|| {
            flm_runtime::RuntimeError::Internal(
                "No runtime attached to RuntimeBackend for step_multi_session_decode_batch"
                    .to_owned(),
            )
        })?;
        let engine = rt.engine();
        flm_runtime::worker::step_multi_session_decode_batch(&engine, slots)
    }

    /// Return the configured directory for rolling `.flmprefix` checkpoints, if any (`L139.B.2`).
    #[must_use]
    pub fn prefix_ring_dir(&self) -> Option<&std::path::Path> {
        self.prefix_ring_dir
            .as_deref()
            .or(self.options.state_tiering.spill_dir.as_deref())
    }

    pub(crate) fn prefix_ring_dir_for_session(
        &self,
        session_id: &str,
    ) -> Option<std::path::PathBuf> {
        let base = self.prefix_ring_dir()?;
        let tenant_label = self.tenant_label_for_session(&SessionId::new(session_id));
        match tenant_label.as_deref() {
            Some(label) if !label.is_empty() && label != DEFAULT_PUBLIC_TENANT_LABEL => {
                let (tid, _) = Self::resolve_tenant_id(Some(label));
                Some(base.join(format!("tenant_{tid}")))
            }
            _ => Some(base.to_path_buf()),
        }
    }

    pub(crate) fn purge_session_artifacts(&self, sid: &SessionId) {
        let sid_str = sid.as_str();
        self.session_histories
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid);
        self.session_states
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid_str);
        self.session_turn_chunks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid_str);
        self.session_checkpoint_stats
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid_str);
        if let Some(ckpt_path) = self
            .session_rolling_checkpoints
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid_str)
            && ckpt_path.is_file()
            && let Err(err) = std::fs::remove_file(&ckpt_path)
        {
            tracing::debug!(path = %ckpt_path.display(), error = %err, "Failed unlinking evicted rolling checkpoint");
        }
        self.last_cached_tokens_by_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid_str);
        self.session_last_touched
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(sid);
    }

    /// Build the [`flm_common::cache::PrefixCompatibilityKey`] for `adapter_digest` (`L139.B.2`, `L179.A`).
    #[must_use]
    pub fn prefix_compatibility_key_for_digest(
        &self,
        adapter_digest: flm_runtime::AdapterSetDigest,
    ) -> flm_common::cache::PrefixCompatibilityKey {
        flm_common::cache::PrefixCompatibilityKey::new(
            self.model_name.clone(),
            *adapter_digest.raw(),
        )
    }

    /// Build the [`flm_common::cache::PrefixCompatibilityKey`] for this backend and its active `LoRA` set (`L139.B.2`, `L179.A`).
    #[must_use]
    pub fn prefix_compatibility_key(&self) -> flm_common::cache::PrefixCompatibilityKey {
        let adapter_digest = current_effective_adapter_digest(self.runtime.as_deref())
            .unwrap_or(flm_runtime::AdapterSetDigest::EMPTY);
        self.prefix_compatibility_key_for_digest(adapter_digest)
    }

    /// Return a cloned snapshot of the live [`flm_engine::SessionState`] for `session_id` matching
    /// `adapter_digest`, refusing cross-`LoRA` and post-hot-reload state reuse (`L179.A`).
    #[must_use]
    pub fn session_state_for_digest(
        &self,
        session_id: &str,
        adapter_digest: flm_runtime::AdapterSetDigest,
    ) -> Option<flm_engine::SessionState> {
        let guard = self.session_states.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.get(session_id).and_then(|scoped| {
            (scoped.adapter_digest == adapter_digest).then(|| scoped.state.fork_cow())
        })
    }

    /// Return a cloned snapshot of the live [`flm_engine::SessionState`] for `session_id` when its
    /// recorded [`flm_runtime::AdapterSetDigest`] matches the currently active `LoRA` context (`L149.A.2`, `L179.A`).
    #[must_use]
    pub fn session_state(&self, session_id: &str) -> Option<flm_engine::SessionState> {
        let active_digest = current_effective_adapter_digest(self.runtime.as_deref())?;
        self.session_state_for_digest(session_id, active_digest)
    }

    fn init_or_reuse_checkpoint_state(
        engine: &flm_engine::Engine,
        cached_prefix_state: Option<(flm_engine::SessionState, Vec<f32>)>,
    ) -> (flm_engine::SessionState, Vec<f32>) {
        if let Some((mut reused, logits)) = cached_prefix_state {
            reused.force_cpu = engine.force_cpu;
            (reused, logits)
        } else {
            let mut fresh = flm_engine::SessionState::for_model(&engine.model);
            fresh.force_cpu = engine.force_cpu;
            if let Some(ref pool) = engine.slot_pool {
                fresh = fresh.with_slot_pool(Arc::clone(pool));
            }
            if let Some(ref tmpl) = engine.residency_template {
                fresh.residency = Some(tmpl.clone());
            }
            (fresh, Vec::new())
        }
    }

    /// Write a 16 KiB-aligned rolling `.flmprefix.slot{0,1}` checkpoint for `session_id` via
    /// [`flm_runtime::prefix_cache::RollingPrefixRing::write_checkpoint`] using the session's real
    /// model-shaped MLA/KDA state (`L139.B.2`, `L149.A.2`).
    ///
    /// # Errors
    /// Returns [`flm_runtime::RuntimeError`] if no prefix ring directory is configured, no runtime
    /// model is attached, no session state/tokens exist, or writing fails.
    pub fn write_session_rolling_checkpoint(
        &self,
        session_id: &str,
        chunk_idx: usize,
        committed_seq_len: usize,
    ) -> Result<std::path::PathBuf, flm_runtime::RuntimeError> {
        self.write_session_rolling_checkpoint_with_report(session_id, chunk_idx, committed_seq_len)
            .map(|report| report.path)
    }

    /// Write a 16 KiB-aligned rolling `.flmprefix.slot{0,1}` checkpoint for `session_id` and return
    /// exact incremental `(reused_tokens, prefilled_tokens)` counters (`L180.F`).
    ///
    /// # Errors
    /// Returns [`flm_runtime::RuntimeError`] if no prefix ring directory or runtime is configured,
    /// no compatible session history/state exists, or writing fails.
    pub fn write_session_rolling_checkpoint_with_report(
        &self,
        session_id: &str,
        chunk_idx: usize,
        committed_seq_len: usize,
    ) -> Result<RollingCheckpointWriteReport, flm_runtime::RuntimeError> {
        let Some(store_dir) = self.prefix_ring_dir_for_session(session_id) else {
            return Err(flm_runtime::RuntimeError::Internal(
                "No prefix_ring_dir or state_tiering.spill_dir configured on RuntimeBackend"
                    .to_owned(),
            ));
        };
        if let Err(err) = std::fs::create_dir_all(&store_dir) {
            return Err(flm_runtime::RuntimeError::Internal(format!(
                "Failed creating tenant prefix ring directory '{}': {err}",
                store_dir.display()
            )));
        }
        let Some(ref rt) = self.runtime else {
            return Err(flm_runtime::RuntimeError::Internal(
                "No Runtime attached to RuntimeBackend; refusing to write placeholder rolling checkpoint"
                    .to_owned(),
            ));
        };
        let engine = rt.engine();
        let history_entry = {
            let guard = self.session_histories.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "session_histories mutex poisoned; recovering");
                poisoned.into_inner()
            });
            guard
                .get(&SessionId::new(session_id))
                .map(|entry| (entry.adapter_digest, entry.tokens.clone()))
        };
        let active_digest = match history_entry {
            Some((digest, _)) => digest,
            None => resolve_effective_adapter_identity(Some(rt.as_ref()), None)
                .map_err(flm_runtime::RuntimeError::InvalidRequest)?
                .digest(),
        };

        let (state, actual_seq_len, reused_prefix_tokens, prefilled_delta_tokens) =
            match history_entry {
                Some((_, tokens)) if !tokens.is_empty() => {
                    let target_len = committed_seq_len.min(tokens.len()).max(1);
                    let target_slice = tokens.get(..target_len).ok_or_else(|| {
                        flm_runtime::RuntimeError::InvalidRequest(format!(
                            "Session '{session_id}' token slice ..{target_len} out of bounds"
                        ))
                    })?;
                    let cached_prefix_state = {
                        let guard = self.session_states.lock().unwrap_or_else(|poisoned| {
                        tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                        poisoned.into_inner()
                    });
                        guard.get(session_id).and_then(|cached| {
                            if cached.adapter_digest == active_digest
                                && cached.state.step > 0
                                && cached.state.step <= target_len
                                && cached.state.token_history.len() == cached.state.step
                                && target_slice.starts_with(&cached.state.token_history)
                            {
                                Some((cached.state.fork_cow(), cached.last_logits.clone()))
                            } else {
                                None
                            }
                        })
                    };
                    let lora_binding =
                        if let Some(ctx) = crate::inference::sampler_exec::active_lora_context() {
                            ctx.manager
                                .bind_for_request(&engine.model, ctx.request_lora.as_deref())
                                .map_err(|err| {
                                    flm_runtime::RuntimeError::InvalidRequest(err.to_string())
                                })?
                        } else {
                            rt.lora_manager()
                                .bind_for_request(&engine.model, None)
                                .map_err(|err| {
                                    flm_runtime::RuntimeError::InvalidRequest(err.to_string())
                                })?
                        };
                    let (mut state, mut last_logits) =
                        Self::init_or_reuse_checkpoint_state(&engine, cached_prefix_state);
                    let reuse_offset = state.step;
                    let delta_slice = target_slice.get(reuse_offset..).ok_or_else(|| {
                        flm_runtime::RuntimeError::InvalidRequest(format!(
                            "Session '{session_id}' cached step {reuse_offset} exceeded target {target_len}"
                        ))
                    })?;
                    let delta_len = delta_slice.len();
                    if !delta_slice.is_empty() {
                        last_logits.resize(engine.model.config.vocab_size, 0.0_f32);
                        if lora_binding.is_empty() {
                            engine
                                .prefill(
                                    delta_slice,
                                    &mut state,
                                    Some(engine.prefill_chunk_size),
                                    &mut last_logits,
                                )
                                .map_err(|err| {
                                    flm_runtime::RuntimeError::Engine(err.to_string())
                                })?;
                        } else {
                            lora_binding
                                .prefill_chunk_with_lora(
                                    &engine.model,
                                    flm_runtime::LoraPrefillChunk {
                                        full_prompt_tokens: target_slice,
                                        chunk_start_pos: reuse_offset,
                                        chunk: delta_slice,
                                        chunk_size: engine.prefill_chunk_size,
                                        out_logits: Some(&mut last_logits),
                                    },
                                    &mut state,
                                )
                                .map_err(|err| {
                                    flm_runtime::RuntimeError::Engine(err.to_string())
                                })?;
                        }
                    }
                    state.token_history.clear();
                    state.token_history.extend_from_slice(target_slice);
                    let mut synced_state = if state.has_gpu_state() {
                        state.try_fork_cow().map_err(|err| {
                            flm_runtime::RuntimeError::Engine(format!(
                                "Failed reading back GPU session state for rolling checkpoint: {err}"
                            ))
                        })?
                    } else {
                        state
                    };
                    Self::snap_session_state_idempotent(&mut synced_state);
                    let step = synced_state.step;
                    self.store_scoped_session_state(
                        session_id,
                        active_digest,
                        synced_state.fork_cow(),
                        last_logits,
                    );
                    self.rolling_ckpt_reused_tokens
                        .fetch_add(reuse_offset as u64, std::sync::atomic::Ordering::Relaxed);
                    self.rolling_ckpt_prefilled_tokens
                        .fetch_add(delta_len as u64, std::sync::atomic::Ordering::Relaxed);
                    (synced_state, step, reuse_offset, delta_len)
                }
                _ => {
                    let cloned = self
                        .session_states
                        .lock()
                        .unwrap_or_else(|poisoned| {
                            tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                            poisoned.into_inner()
                        })
                        .get(session_id)
                        .filter(|scoped| scoped.adapter_digest == active_digest)
                        .ok_or_else(|| {
                            flm_runtime::RuntimeError::InvalidRequest(format!(
                                "No adapter-compatible live SessionState or prompt history for session '{session_id}'"
                            ))
                        })?
                        .state
                        .fork_cow();
                    let seq_len = committed_seq_len.min(cloned.step);
                    if seq_len == 0 {
                        return Err(flm_runtime::RuntimeError::InvalidRequest(format!(
                            "Session '{session_id}' has uninitialized SessionState (step == 0)"
                        )));
                    }
                    self.rolling_ckpt_reused_tokens
                        .fetch_add(seq_len as u64, std::sync::atomic::Ordering::Relaxed);
                    (cloned, seq_len, seq_len, 0)
                }
            };

        let (mla_cache, kda_checkpoint) =
            flm_engine::prefill::chunked::try_extract_compressed_prefill_state(
                &state,
                actual_seq_len,
            )
            .map_err(|err| flm_runtime::RuntimeError::InvalidRequest(err.to_string()))?;

        let ring = flm_runtime::prefix_cache::RollingPrefixRing::new(
            &store_dir,
            session_id,
            self.prefix_compatibility_key_for_digest(active_digest),
        )
        .with_model_spec(engine.model.spec());
        let path = ring.write_checkpoint(chunk_idx, actual_seq_len, &mla_cache, &kda_checkpoint)?;
        self.record_rolling_checkpoint_write(
            session_id,
            crate::inference::lora_cache::RollingCheckpointWriteStats {
                chunk_idx,
                reused_prefix_tokens,
                prefilled_delta_tokens,
                committed_seq_len: actual_seq_len,
                path: path.clone(),
            },
        );
        Ok(RollingCheckpointWriteReport {
            path,
            committed_seq_len: actual_seq_len,
            reused_tokens: reused_prefix_tokens,
            prefilled_tokens: prefilled_delta_tokens,
        })
    }

    fn snap_session_state_idempotent(state: &mut flm_engine::SessionState) {
        flm_engine::prefill::chunked::snap_model_state_to_compressed_anchor(
            &mut state.model_state,
            state.step,
        );
        flm_engine::prefill::chunked::snap_model_state_to_compressed_anchor(
            &mut state.model_state,
            state.step,
        );
    }

    fn store_scoped_session_state(
        &self,
        session_id: &str,
        active_digest: flm_runtime::AdapterSetDigest,
        state: flm_engine::SessionState,
        last_logits: Vec<f32>,
    ) {
        self.session_states
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .insert(
                session_id.to_owned(),
                ScopedSessionState::new(active_digest, state, last_logits),
            );
    }

    fn record_rolling_checkpoint_write(
        &self,
        session_id: &str,
        stats: crate::inference::lora_cache::RollingCheckpointWriteStats,
    ) {
        let path = stats.path.clone();
        self.session_rolling_checkpoints
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(
                    error = %poisoned,
                    "session_rolling_checkpoints mutex poisoned; recovering"
                );
                poisoned.into_inner()
            })
            .insert(session_id.to_owned(), path);
        self.session_checkpoint_stats
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(
                    error = %poisoned,
                    "session_checkpoint_stats mutex poisoned; recovering"
                );
                poisoned.into_inner()
            })
            .insert(session_id.to_owned(), stats);
    }

    /// Open and validate the latest `.flmprefix.slot{0,1}` checkpoint for `session_id` against the
    /// loaded model's [`flm_runtime::prefix_cache::io::PrefixCheckpointLayout`] (`L139.B.2`, `L149.A.2`).
    ///
    /// # Errors
    /// Returns [`flm_runtime::prefix_cache::io::PrefixCheckpointLayoutError`] if the checkpoint header
    /// layout differs from the loaded model or if checkpoint validation fails.
    pub fn open_session_rolling_checkpoint_validated(
        &self,
        session_id: &str,
    ) -> Result<
        Option<flm_runtime::prefix_cache::RollingPrefixCheckpoint>,
        flm_runtime::prefix_cache::io::PrefixCheckpointLayoutError,
    > {
        let Some(store_dir) = self.prefix_ring_dir_for_session(session_id) else {
            return Ok(None);
        };
        let mut ring = flm_runtime::prefix_cache::RollingPrefixRing::new(
            &store_dir,
            session_id,
            self.prefix_compatibility_key(),
        );
        if let Some(ref rt) = self.runtime {
            let engine = rt.engine();
            ring = ring.with_model_spec(engine.model.spec());
            return ring.open_latest_valid_for_model(engine.model.spec());
        }
        ring.open_latest_valid_for_layout(None)
    }

    /// Open and validate the latest `.flmprefix.slot{0,1}` checkpoint for `session_id` (`L139.B.2`, `L149.A.2`).
    ///
    /// # Errors
    /// Returns [`flm_runtime::RuntimeError`] if checkpoint validation, layout verification, or parsing fails.
    pub fn open_session_rolling_checkpoint(
        &self,
        session_id: &str,
    ) -> Result<Option<flm_runtime::prefix_cache::RollingPrefixCheckpoint>, flm_runtime::RuntimeError>
    {
        self.open_session_rolling_checkpoint_validated(session_id)
            .map_err(|err| match err {
                flm_runtime::prefix_cache::io::PrefixCheckpointLayoutError::Runtime(rt_err) => {
                    rt_err
                }
                other => flm_runtime::RuntimeError::CorruptedPrefix(other.to_string()),
            })
    }

    /// Return the path to the most recently written `.flmprefix.slot{0,1}` checkpoint for `session_id` (`L139.B.2`).
    #[must_use]
    pub fn latest_rolling_checkpoint_path(&self, session_id: &str) -> Option<std::path::PathBuf> {
        let guard = self
            .session_rolling_checkpoints
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "session_rolling_checkpoints mutex poisoned; recovering");
                poisoned.into_inner()
            });
        guard.get(session_id).cloned()
    }

    /// Return the most recent [`crate::inference::lora_cache::RollingCheckpointWriteStats`] for `session_id` (`L180.F`).
    #[must_use]
    pub fn last_rolling_checkpoint_stats(
        &self,
        session_id: &str,
    ) -> Option<crate::inference::lora_cache::RollingCheckpointWriteStats> {
        let guard = self
            .session_checkpoint_stats
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "session_checkpoint_stats mutex poisoned; recovering");
                poisoned.into_inner()
            });
        guard.get(session_id).cloned()
    }

    /// Return the most recent request-scoped `Arc<[ToolSpec]>` passed to `generate_stream_with_plan` (`L180.F`).
    #[must_use]
    pub fn last_scoped_request_tools(
        &self,
    ) -> Option<Arc<[flm_tokenizer::chat_template::ToolSpec]>> {
        let guard = self.last_request_tools.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_request_tools mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.clone()
    }

    /// Return the most recent [`flm_tokenizer::PromptPlan`] passed to `InferenceBackend::generate_stream_with_plan` (`L128.A.1`).
    #[must_use]
    pub fn last_prompt_plan(&self) -> Option<flm_tokenizer::PromptPlan> {
        let guard = self.last_prompt_plan.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "last_prompt_plan mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.clone()
    }

    /// Configure an explicit prefill hold duration so concurrent HTTP requests deterministically
    /// queue inside [`flm_runtime::PrefillAdmissionQueue`] when `max_active_prefill_slots` is saturated.
    pub fn set_prefill_gate_delay(&self, delay: Duration) {
        let mut guard = self.prefill_gate_delay.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "prefill_gate_delay mutex poisoned; recovering");
            poisoned.into_inner()
        });
        *guard = delay;
    }

    /// Return the ordered list of [`SessionId`]s admitted to prefill execution slots.
    #[must_use]
    pub fn admitted_prefill_sessions(&self) -> Vec<SessionId> {
        self.prefill_tracker.admitted_sessions()
    }

    /// Snapshot live [`PrefillAdmissionStats`] from the [`flm_runtime::PrefillAdmissionTracker`].
    #[must_use]
    pub fn prefill_admission_stats(&self) -> PrefillAdmissionStats {
        self.prefill_tracker.snapshot()
    }

    /// Resolve a tenant label to its deterministic [`TenantId`].
    #[must_use]
    pub fn resolve_tenant_id(tenant_label: Option<&str>) -> (TenantId, String) {
        let label = match tenant_label.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => s,
            None => DEFAULT_PUBLIC_TENANT_LABEL,
        };
        (TenantId::from_api_key(label), label.to_owned())
    }

    /// Return the bound [`TenantScope`] for `session_id`, if registered in [`flm_runtime::TenantRegistry`].
    #[must_use]
    pub fn tenant_scope_for_session(&self, session_id: &SessionId) -> Option<Arc<TenantScope>> {
        let owner_tid = self.tenant_registry.find_session_owner(session_id)?;
        self.tenant_registry.get(owner_tid)
    }

    /// Return the bound tenant label string for `session_id`, if registered.
    #[must_use]
    pub fn tenant_label_for_session(&self, session_id: &SessionId) -> Option<String> {
        let guard = self.session_histories.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "session_histories mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard
            .get(session_id)
            .map(|entry| entry.tenant_label.clone())
    }

    /// Return the number of 16-token base-model [`RadixKvCache`] page hits recorded for `tenant_label`.
    #[must_use]
    pub fn radix_reused_page_hits(&self, tenant_label: &str) -> u64 {
        self.radix_reused_page_hits_for_adapter(tenant_label, flm_runtime::AdapterSetDigest::EMPTY)
    }

    /// Return the number of 16-token [`RadixKvCache`] page hits recorded for `(tenant_label, adapter_digest)` (`L179.A`).
    #[must_use]
    pub fn radix_reused_page_hits_for_adapter(
        &self,
        tenant_label: &str,
        adapter_digest: flm_runtime::AdapterSetDigest,
    ) -> u64 {
        let (tid, _) = Self::resolve_tenant_id(Some(tenant_label));
        let key = AdapterCacheKey::new(tid, adapter_digest);
        let guard = self.radix_caches.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "radix_caches mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.get(&key).map_or(0, RadixKvCache::reused_page_hits)
    }

    /// Return the cumulative prompt tokens reused from `chunk_caches` for `(tenant_label, adapter_digest)` (`L179.A`).
    #[must_use]
    pub fn chunk_reused_tokens_for_adapter(
        &self,
        tenant_label: &str,
        adapter_digest: flm_runtime::AdapterSetDigest,
    ) -> u64 {
        let (tid, _) = Self::resolve_tenant_id(Some(tenant_label));
        let key = AdapterCacheKey::new(tid, adapter_digest);
        let guard = self.chunk_caches.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "chunk_caches mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.get(&key).map_or(
            0,
            crate::inference::chunk_cache::ChunkCache::total_reused_tokens,
        )
    }

    /// Return the number of resident 16-token `HybridPrefixNode` entries in `tenant_label`'s base [`RadixKvCache`].
    #[must_use]
    pub fn radix_resident_nodes(&self, tenant_label: &str) -> usize {
        self.radix_resident_nodes_for_adapter(tenant_label, flm_runtime::AdapterSetDigest::EMPTY)
    }

    /// Return the number of resident 16-token `HybridPrefixNode` entries in `(tenant_label, adapter_digest)`'s [`RadixKvCache`] (`L179.A`).
    #[must_use]
    pub fn radix_resident_nodes_for_adapter(
        &self,
        tenant_label: &str,
        adapter_digest: flm_runtime::AdapterSetDigest,
    ) -> usize {
        let (tid, _) = Self::resolve_tenant_id(Some(tenant_label));
        let key = AdapterCacheKey::new(tid, adapter_digest);
        let guard = self.radix_caches.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "radix_caches mutex poisoned; recovering");
            poisoned.into_inner()
        });
        guard.get(&key).map_or(0, RadixKvCache::num_resident_nodes)
    }

    /// Parse a wire priority string into [`RunPriority`].
    #[must_use]
    pub fn parse_priority(raw: Option<&str>) -> RunPriority {
        match raw.map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case(PRIORITY_HEADER_INTERACTIVE) => {
                RunPriority::Interactive
            }
            Some(s) if s.eq_ignore_ascii_case(PRIORITY_HEADER_BULK) => RunPriority::Bulk,
            _ => RunPriority::Background,
        }
    }

    /// Return a reference to the attached [`Runtime`], if present.
    #[must_use]
    pub const fn runtime(&self) -> Option<&Arc<Runtime>> {
        self.runtime.as_ref()
    }

    /// Return a reference to the attached [`LocalBackend`], if present.
    #[must_use]
    pub const fn local_backend(&self) -> Option<&Arc<LocalBackend>> {
        self.local_backend.as_ref()
    }

    /// Return the active [`RuntimeOptions`].
    #[must_use]
    pub const fn options(&self) -> &RuntimeOptions {
        &self.options
    }

    /// Return the underlying [`TenantRegistry`].
    #[must_use]
    pub const fn tenant_registry(&self) -> &Arc<TenantRegistry> {
        &self.tenant_registry
    }
}

#[cfg(test)]
mod rolling_checkpoint_tests {
    use std::sync::Arc;

    use flm_runtime::{Runtime, RuntimeOptions};

    use super::RuntimeBackend;

    #[test]
    fn test_rolling_checkpoint_reuses_cached_session_state_incrementally() {
        let tiny_dir = std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/flm-tiny"
        ));
        let spill_tmp = tempfile::tempdir().expect("tempdir");
        let device = flm_engine::select_compute_device(flm_engine::DevicePreference::Cpu)
            .expect("cpu device");
        let engine =
            Arc::new(flm_engine::Engine::load(device, &tiny_dir).expect("load flm-tiny engine"));
        let mut opts = RuntimeOptions::default();
        opts.state_tiering.spill_dir = Some(spill_tmp.path().to_path_buf());
        let runtime = Arc::new(Runtime::new(engine, opts).expect("init runtime"));
        let backend = RuntimeBackend::new_with_model(runtime, "flm-tiny");

        let sid = flm_runtime::SessionId::new("sess-inc-ckpt");
        let (tid, label) = RuntimeBackend::resolve_tenant_id(None);
        {
            let mut hist = backend
                .session_histories
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            hist.insert(
                sid.clone(),
                crate::inference::lora_cache::SessionHistoryEntry::new(
                    tid,
                    label.clone(),
                    flm_runtime::AdapterSetDigest::EMPTY,
                    vec![1_u32, 5, 9, 13, 17, 21],
                ),
            );
        }

        let ckpt_t1 = backend
            .write_session_rolling_checkpoint(sid.as_str(), 0, 4)
            .expect("write turn 1 rolling checkpoint");
        assert!(ckpt_t1.is_file());
        let cached_t1 = backend.session_state(sid.as_str()).expect("cached t1");
        assert_eq!(cached_t1.step, 4);
        assert_eq!(cached_t1.token_history, vec![1_u32, 5, 9, 13]);

        // Extending from 4 -> 6 tokens incrementally advances cached state from step 4..6.
        let ckpt_t2 = backend
            .write_session_rolling_checkpoint(sid.as_str(), 1, 6)
            .expect("write turn 2 incremental rolling checkpoint");
        assert!(ckpt_t2.is_file());
        let incremental_state = backend.session_state(sid.as_str()).expect("cached t2");
        assert_eq!(incremental_state.step, 6);
        assert_eq!(
            incremental_state.token_history,
            vec![1_u32, 5, 9, 13, 17, 21]
        );

        // Verify close numerical parity (< 5e-4 across intermediate FP8 E4M3 anchor snap at step 4)
        // against a cold full-sequence 0..6 checkpoint build, and verify non-degenerate activations.
        backend.purge_session_artifacts(&sid);
        {
            let mut hist = backend
                .session_histories
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            hist.insert(
                sid.clone(),
                crate::inference::lora_cache::SessionHistoryEntry::new(
                    tid,
                    label,
                    flm_runtime::AdapterSetDigest::EMPTY,
                    vec![1_u32, 5, 9, 13, 17, 21],
                ),
            );
        }
        backend
            .write_session_rolling_checkpoint(sid.as_str(), 1, 6)
            .expect("write cold 6-token rolling checkpoint");
        let cold_state = backend.session_state(sid.as_str()).expect("cold state");
        let hidden_size = backend
            .runtime
            .as_ref()
            .expect("runtime")
            .engine()
            .model
            .config
            .hidden_size;
        let inc_hidden = incremental_state
            .model_state
            .last_hidden
            .get(..hidden_size)
            .expect("incremental hidden slice");
        let cold_hidden = cold_state
            .model_state
            .last_hidden
            .get(..hidden_size)
            .expect("cold hidden slice");
        let max_abs_diff = inc_hidden
            .iter()
            .zip(cold_hidden)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_mag = cold_hidden.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_mag > 1e-3,
            "expected non-zero hidden state, got {max_mag}"
        );
        assert!(
            max_abs_diff < 5e-4,
            "incremental O(delta T) rolling checkpoint drifted from cold O(T) prefill: max_abs_diff={max_abs_diff}"
        );
        let validated = backend
            .open_session_rolling_checkpoint_validated(sid.as_str())
            .expect("validate rolling checkpoint")
            .expect("checkpoint present");
        assert_eq!(validated.committed_seq_len, 6);
    }

    #[test]
    fn test_prepare_session_turn_defer_to_runtime_skips_duplicate_prefill_while_enforcing_tenant_isolation()
     {
        use crate::backend::{InferenceBackend, SessionTurnCheckpointPolicy};

        let tiny_dir = std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/flm-tiny"
        ));
        let spill_tmp = tempfile::tempdir().expect("tempdir");
        let device = flm_engine::select_compute_device(flm_engine::DevicePreference::Cpu)
            .expect("cpu device");
        let engine =
            Arc::new(flm_engine::Engine::load(device, &tiny_dir).expect("load flm-tiny engine"));
        let mut opts = RuntimeOptions::default();
        opts.state_tiering.spill_dir = Some(spill_tmp.path().to_path_buf());
        let runtime = Arc::new(Runtime::new(engine, opts).expect("init runtime"));
        let backend = RuntimeBackend::new_with_model(runtime, "flm-tiny");

        let sid = "sess-stream-defer";
        let prompt =
            "System: You are concise.\nUser: Hello world from streaming client.\nAssistant:";
        let res = backend
            .prepare_session_turn_with_policy(
                Some(sid),
                Some("tenant-a"),
                prompt,
                SessionTurnCheckpointPolicy::DeferToRuntime,
            )
            .expect("defer-to-runtime prepare must succeed");
        assert!(res.is_none());
        assert_eq!(
            backend.rolling_checkpoint_prefilled_tokens(),
            0,
            "DeferToRuntime must not run a duplicate synchronous engine.prefill() ahead of Runtime"
        );
        assert!(
            backend.last_rolling_checkpoint_stats(sid).is_none(),
            "DeferToRuntime must not eagerly write a rolling checkpoint before generation"
        );

        let cross_tenant_err = backend
            .prepare_session_turn_with_policy(
                Some(sid),
                Some("tenant-b"),
                prompt,
                SessionTurnCheckpointPolicy::DeferToRuntime,
            )
            .expect_err("cross-tenant session access must still be rejected");
        assert!(
            cross_tenant_err
                .to_string()
                .contains("cross-tenant session access denied"),
            "unexpected error: {cross_tenant_err}"
        );
    }
}
