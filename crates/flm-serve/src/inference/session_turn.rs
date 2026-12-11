//! Adapter-scoped session turn preparation, radix/chunk cache lookup, and prefill admission gating
//! for [`RuntimeBackend`] (`L145.A.1`, `L179.A`).

#![forbid(unsafe_code)]

use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use flm_agent::TurnId;
use flm_runtime::{
    AdapterIdentity, AdapterSetDigest, GenerateRequest, PrefillAdmissionQueue, PrincipalScope,
    Quota, RADIX_BLOCK_TOKENS, RunPriority, SessionId, TenantId,
};
use tokio::sync::{Notify, mpsc};

use crate::{
    backend::InferenceBackend,
    error::ApiError,
    inference::{
        backend::{ADMISSION_QUEUE_EVENT_CAPACITY, RuntimeBackend},
        lora_cache::{AdapterCacheKey, ScopedSessionState},
        sampler_exec::{active_lora_context, enqueue_request_into_decode_wave},
    },
    names,
};

struct PinnedSessionRadixParams<'a> {
    sid_raw: &'a str,
    tid: TenantId,
    tenant_label: String,
    now_inst: std::time::Instant,
    active_identity: AdapterIdentity,
    base_prefix_tokens: &'a [u32],
    prompt_tokens: &'a [u32],
    checkpoint_policy: crate::backend::SessionTurnCheckpointPolicy,
}

impl RuntimeBackend {
    pub(crate) fn enqueue_into_admission_queue(
        &self,
        q: &mut PrefillAdmissionQueue,
        session_id: SessionId,
        priority: RunPriority,
    ) -> (String, Arc<AtomicBool>) {
        let seq = self.next_enqueue_seq.fetch_add(1, Ordering::Relaxed);
        let turn_key = format!("serve-turn-{seq}");
        let cancel_token = Arc::new(AtomicBool::new(false));
        let (tx, mut rx) = mpsc::channel(ADMISSION_QUEUE_EVENT_CAPACITY);
        rx.close();
        let req = GenerateRequest {
            session_id: Some(session_id),
            priority,
            ..GenerateRequest::default()
        };
        q.enqueue(
            TurnId::new(turn_key.clone()),
            Box::new(req),
            tx,
            Arc::clone(&cancel_token),
        );
        (turn_key, cancel_token)
    }

    fn expire_idle_sessions(&self, now_inst: std::time::Instant) {
        let idle_ttl =
            std::time::Duration::from_millis(self.session_idle_ttl_ms.load(Ordering::Acquire));
        if idle_ttl.is_zero() {
            return;
        }
        let expired_sids: Vec<SessionId> = {
            let touched = self
                .session_last_touched
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            touched
                .iter()
                .filter(|(_sid, ts)| now_inst.duration_since(**ts) > idle_ttl)
                .map(|(sid, _ts)| sid.clone())
                .collect()
        };
        for expired_sid in &expired_sids {
            if let Some(owner) = self.tenant_registry.find_session_owner(expired_sid)
                && let Some(scope) = self.tenant_registry.get(owner)
            {
                let was_removed = scope.with_sessions(|reg| reg.evict(expired_sid));
                tracing::trace!(
                    session = %expired_sid,
                    was_removed,
                    "expired idle session from tenant scope"
                );
            }
            self.purge_session_artifacts(expired_sid);
        }
    }

    fn recover_and_write_rolling_checkpoint(
        &self,
        sid_raw: &str,
        active_digest: AdapterSetDigest,
        is_same_adapter_session: bool,
        prompt_token_len: usize,
        committed_seq_len: usize,
        checkpoint_policy: crate::backend::SessionTurnCheckpointPolicy,
    ) -> usize {
        if self.prefix_ring_dir().is_none() {
            return 0;
        }
        let prior_disk_ckpt = if is_same_adapter_session {
            None
        } else {
            match self.open_session_rolling_checkpoint_validated(sid_raw) {
                Ok(ckpt) => ckpt,
                Err(err) => {
                    tracing::warn!(
                        session_id = sid_raw,
                        error = %err,
                        "Ignoring incompatible rolling prefix checkpoint during session recovery"
                    );
                    None
                }
            }
        };
        let mut recovered_checkpoint_tokens = 0usize;
        if let Some(ref ckpt) = prior_disk_ckpt {
            recovered_checkpoint_tokens = ckpt.committed_seq_len.min(prompt_token_len);
            if let Some(ref rt) = self.runtime
                && self
                    .session_state_for_digest(sid_raw, active_digest)
                    .is_none()
            {
                let engine = rt.engine();
                let mut restored_state = flm_engine::SessionState::for_model(&engine.model);
                ckpt.restore_into_session_state(&mut restored_state);
                self.session_states
                    .lock()
                    .unwrap_or_else(|poisoned| {
                        tracing::warn!(
                            error = %poisoned,
                            "session_states mutex poisoned; recovering"
                        );
                        poisoned.into_inner()
                    })
                    .insert(
                        sid_raw.to_owned(),
                        ScopedSessionState::new(active_digest, restored_state, Vec::new()),
                    );
            }
        }
        if checkpoint_policy == crate::backend::SessionTurnCheckpointPolicy::DeferToRuntime {
            return recovered_checkpoint_tokens;
        }
        let chunk_idx = {
            let mut chunk_guard = self.session_turn_chunks.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(
                    error = %poisoned,
                    "session_turn_chunks mutex poisoned; recovering"
                );
                poisoned.into_inner()
            });
            let current = match chunk_guard.get(sid_raw) {
                Some(&c) => c,
                None => prior_disk_ckpt
                    .as_ref()
                    .map_or(0, |ckpt| ckpt.slot_idx.saturating_add(1)),
            };
            chunk_guard.insert(sid_raw.to_owned(), current.saturating_add(1));
            drop(chunk_guard);
            current
        };
        if let Err(err) =
            self.write_session_rolling_checkpoint(sid_raw, chunk_idx, committed_seq_len)
        {
            tracing::warn!(
                session_id = sid_raw,
                chunk_idx,
                error = %err,
                "Failed writing rolling prefix checkpoint during prepare_session_turn"
            );
        }
        recovered_checkpoint_tokens
    }

    fn resolve_turn_lora_scope<'a>(
        &self,
        prompt_tokens: &'a [u32],
    ) -> Result<(AdapterIdentity, &'a [u32]), ApiError> {
        if let Some(ctx) = active_lora_context() {
            let wave_id = ctx
                .manager
                .compute_adapter_identity(ctx.request_lora.as_deref(), None)
                .map_err(|err| ApiError::bad_request(err.to_string()))?;
            enqueue_request_into_decode_wave(wave_id);
            if let Some(ref rt) = self.runtime {
                let resolved = ctx
                    .manager
                    .resolve_effective_adapters(ctx.request_lora.as_deref())
                    .map_err(|err| ApiError::bad_request(err.to_string()))?;
                if !resolved.is_empty() {
                    flm_runtime::lora::validate_resolved_for_model(&rt.engine().model, &resolved)
                        .map_err(|err| ApiError::bad_request(err.to_string()))?;
                }
            }
            let prompt_id = ctx
                .manager
                .compute_adapter_identity(ctx.request_lora.as_deref(), Some(prompt_tokens))
                .map_err(|err| ApiError::bad_request(err.to_string()))?;
            let pre_base = ctx
                .manager
                .pre_invocation_base_tokens(prompt_tokens, ctx.request_lora.as_deref())
                .map_err(|err| ApiError::bad_request(err.to_string()))?;
            return Ok((prompt_id, pre_base));
        }

        let Some(ref rt) = self.runtime else {
            return Ok((AdapterIdentity::none(), prompt_tokens));
        };
        let prompt_id = rt
            .lora_manager()
            .compute_adapter_identity(None, Some(prompt_tokens))
            .map_err(|err| ApiError::bad_request(err.to_string()))?;
        let pre_base = if prompt_id.is_active() {
            rt.lora_manager()
                .pre_invocation_base_tokens(prompt_tokens, None)
                .map_err(|err| ApiError::bad_request(err.to_string()))?
        } else {
            prompt_tokens
        };
        Ok((prompt_id, pre_base))
    }

    fn evaluate_scoped_chunk_reuse(
        &self,
        tid: TenantId,
        active_identity: AdapterIdentity,
        base_prefix_tokens: &[u32],
        prompt_tokens: &[u32],
    ) -> usize {
        let min_toks = self.chunk_cache_min_tokens.load(Ordering::Acquire);
        if min_toks == 0 {
            return 0;
        }
        let active_digest = active_identity.digest();
        let mut caches = self.chunk_caches.lock().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "chunk_caches mutex poisoned; recovering");
            poisoned.into_inner()
        });
        let base_chunk = if base_prefix_tokens.is_empty() {
            0
        } else {
            caches
                .entry(AdapterCacheKey::base(tid))
                .or_insert_with(|| crate::inference::chunk_cache::ChunkCache::new(min_toks))
                .find_and_record_prompt_tokens(base_prefix_tokens, 0)
        };
        let adapter_chunk = if active_identity.is_active() && base_prefix_tokens.is_empty() {
            caches
                .entry(AdapterCacheKey::new(tid, active_digest))
                .or_insert_with(|| crate::inference::chunk_cache::ChunkCache::new(min_toks))
                .find_and_record_prompt_tokens(prompt_tokens, 0)
        } else {
            0
        };
        base_chunk.max(adapter_chunk)
    }

    pub(crate) fn prepare_session_turn_impl(
        &self,
        session_id: Option<&str>,
        tenant_id: Option<&str>,
        prompt: &str,
        checkpoint_policy: crate::backend::SessionTurnCheckpointPolicy,
    ) -> Result<Option<usize>, ApiError> {
        let (tid, tenant_label) = Self::resolve_tenant_id(tenant_id);
        let principal = PrincipalScope::from_api_key(tenant_id);
        tracing::debug!(
            principal = ?principal,
            tenant = %tid,
            "Preparing session turn for tenant"
        );
        let prompt_tokens = self.encode(prompt, false).map_err(ApiError::bad_request)?;
        let (active_identity, base_prefix_tokens) = self.resolve_turn_lora_scope(&prompt_tokens)?;
        let active_digest = active_identity.digest();

        let now_inst = std::time::Instant::now();
        self.expire_idle_sessions(now_inst);

        let (allow_chunk_reuse, radix_reused_tokens) = if let Some(sid_raw) = session_id {
            let (is_same_adapter_session, reused) =
                self.prepare_pinned_session_radix(PinnedSessionRadixParams {
                    sid_raw,
                    tid,
                    tenant_label,
                    now_inst,
                    active_identity,
                    base_prefix_tokens,
                    prompt_tokens: &prompt_tokens,
                    checkpoint_policy,
                })?;
            (
                is_same_adapter_session || active_identity.is_active(),
                reused,
            )
        } else {
            let base_reused =
                self.lookup_and_insert_radix_tokens(AdapterCacheKey::base(tid), base_prefix_tokens);
            let adapter_reused = if active_identity.is_active() {
                self.lookup_and_insert_radix_tokens(
                    AdapterCacheKey::new(tid, active_digest),
                    &prompt_tokens,
                )
            } else {
                0
            };
            (true, base_reused.max(adapter_reused))
        };

        let raw_chunk_reused = self.evaluate_scoped_chunk_reuse(
            tid,
            active_identity,
            base_prefix_tokens,
            &prompt_tokens,
        );
        let chunk_reused = if allow_chunk_reuse {
            raw_chunk_reused
        } else {
            0
        };
        let total_cached = radix_reused_tokens.max(chunk_reused);
        if total_cached > 0 {
            self.record_cached_prefix_tokens_for_digest(session_id, active_digest, total_cached);
            return Ok(Some(total_cached));
        }

        self.record_cached_prefix_tokens_for_digest(session_id, active_digest, 0);
        Ok(None)
    }

    fn prepare_pinned_session_radix(
        &self,
        params: PinnedSessionRadixParams<'_>,
    ) -> Result<(bool, usize), ApiError> {
        let PinnedSessionRadixParams {
            sid_raw,
            tid,
            tenant_label,
            now_inst,
            active_identity,
            base_prefix_tokens,
            prompt_tokens,
            checkpoint_policy,
        } = params;
        let active_digest = active_identity.digest();
        let sid = SessionId::new(sid_raw);
        if let Some(owner_tid) = self.tenant_registry.find_session_owner(&sid)
            && owner_tid != tid
        {
            return Err(ApiError::forbidden(format!(
                "cross-tenant session access denied: session `{sid}` is owned by `{owner_tid}`, requested by `{tid}`"
            )));
        }
        let max_sessions = self.max_sessions_limit.load(Ordering::Acquire).max(1);
        let quota = Quota {
            max_concurrent_sessions: Some(max_sessions),
            ..Quota::default()
        };
        let server_quotas =
            flm_runtime::tenant::TenantServerQuotas::from_quota(&quota, max_sessions);
        let scope = self
            .tenant_registry
            .get_or_create_with_server_quotas(tid, server_quotas);
        let evicted = scope.touch_or_admit_session(&sid);
        for evicted_sid in &evicted {
            self.purge_session_artifacts(evicted_sid);
        }
        self.session_last_touched
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(sid.clone(), now_inst);

        let is_same_adapter_session = {
            let mut histories = self.session_histories.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "session_histories mutex poisoned; recovering");
                poisoned.into_inner()
            });
            let same = histories
                .get(&sid)
                .is_some_and(|prev| prev.tenant_id == tid && prev.adapter_digest == active_digest);
            if !prompt_tokens.is_empty() {
                histories.insert(
                    sid,
                    crate::inference::lora_cache::SessionHistoryEntry::new(
                        tid,
                        tenant_label,
                        active_digest,
                        prompt_tokens.to_vec(),
                    ),
                );
            }
            same
        };
        if !is_same_adapter_session {
            let mut states = self.session_states.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "session_states mutex poisoned; recovering");
                poisoned.into_inner()
            });
            if states
                .get(sid_raw)
                .is_some_and(|st| st.adapter_digest != active_digest)
            {
                states.remove(sid_raw);
            }
        }

        let committed_seq_len = prompt_tokens.len().max(1);
        let recovered_checkpoint_tokens = self.recover_and_write_rolling_checkpoint(
            sid_raw,
            active_digest,
            is_same_adapter_session,
            prompt_tokens.len(),
            committed_seq_len,
            checkpoint_policy,
        );

        let base_reused =
            self.lookup_and_insert_radix_tokens(AdapterCacheKey::base(tid), base_prefix_tokens);
        let adapter_reused = if active_identity.is_active() {
            self.lookup_and_insert_radix_tokens(
                AdapterCacheKey::new(tid, active_digest),
                prompt_tokens,
            )
        } else {
            0
        };
        let radix_hit = if active_identity.is_active() && !base_prefix_tokens.is_empty() {
            base_reused.max(if is_same_adapter_session {
                adapter_reused
            } else {
                0
            })
        } else if is_same_adapter_session {
            base_reused.max(adapter_reused)
        } else {
            0
        };
        Ok((
            is_same_adapter_session,
            radix_hit.max(recovered_checkpoint_tokens),
        ))
    }

    fn lookup_and_insert_radix_tokens(&self, cache_key: AdapterCacheKey, tokens: &[u32]) -> usize {
        let aligned_len = tokens
            .len()
            .saturating_sub(tokens.len() % RADIX_BLOCK_TOKENS);
        if aligned_len < RADIX_BLOCK_TOKENS {
            return 0;
        }
        let Some(radix_slice) = tokens.get(..aligned_len) else {
            return 0;
        };
        let reused_blocks = self
            .radix_caches
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "radix_caches mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .entry(cache_key)
            .or_default()
            .insert_or_reuse_prefix(radix_slice, &[], &[])
            .reused_blocks;
        reused_blocks.saturating_mul(RADIX_BLOCK_TOKENS)
    }

    pub(crate) fn enter_prefill_slot_impl<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = ()> + Send + 'a>> {
        Box::pin(async move {
            let permit = self.acquire_prefill_slot_impl(session_id, priority).await;
            tracing::trace!(?permit, "enter_prefill_slot_impl completed");
        })
    }

    pub(crate) fn acquire_prefill_slot_impl<'a>(
        &'a self,
        session_id: Option<&'a str>,
        priority: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = crate::backend::PrefillTurnSlotPermit> + Send + 'a>> {
        #[derive(Debug)]
        struct PrefillTurnSlotGuard {
            prefill_queue: Arc<Mutex<PrefillAdmissionQueue>>,
            active_admitted_sessions: Arc<Mutex<std::collections::BTreeSet<String>>>,
            prefill_notify: Arc<Notify>,
            turn_key: String,
            cancel_token: Arc<AtomicBool>,
        }

        impl Drop for PrefillTurnSlotGuard {
            fn drop(&mut self) {
                self.cancel_token.store(true, Ordering::Release);
                let mut q = self.prefill_queue.lock().unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "prefill_queue mutex poisoned; recovering");
                    poisoned.into_inner()
                });
                let mut admitted =
                    self.active_admitted_sessions
                        .lock()
                        .unwrap_or_else(|poisoned| {
                            tracing::warn!(
                                error = %poisoned,
                                "active_admitted_sessions mutex poisoned; recovering"
                            );
                            poisoned.into_inner()
                        });
                let drained_cancelled = q.drain_cancelled();
                tracing::trace!(
                    drained_cancelled = drained_cancelled.len(),
                    "drained cancelled prefill queue entries"
                );
                if admitted.remove(&self.turn_key) {
                    q.release_slot();
                    while q.has_available_slot() {
                        let Some(next_task) = q.try_acquire_next() else {
                            break;
                        };
                        admitted.insert(next_task.turn_id.as_str().to_owned());
                    }
                }
                drop(admitted);
                drop(q);
                self.prefill_notify.notify_waiters();
            }
        }

        Box::pin(async move {
            let sid_str = session_id.unwrap_or(names::DEFAULT_ANONYMOUS_SESSION_ID);
            let sid = SessionId::new(sid_str);
            let run_priority = Self::parse_priority(priority);

            let (turn_key, cancel_token, queued) = {
                let mut q = self.prefill_queue.lock().unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "prefill_queue mutex poisoned; recovering");
                    poisoned.into_inner()
                });
                let mut admitted =
                    self.active_admitted_sessions
                        .lock()
                        .unwrap_or_else(|poisoned| {
                            tracing::warn!(
                                error = %poisoned,
                                "active_admitted_sessions mutex poisoned; recovering"
                            );
                            poisoned.into_inner()
                        });
                let drained_cancelled = q.drain_cancelled();
                tracing::trace!(
                    drained_cancelled = drained_cancelled.len(),
                    "drained cancelled prefill queue entries before enqueue"
                );
                let (turn_key, cancel_token) =
                    self.enqueue_into_admission_queue(&mut q, sid, run_priority);
                if q.has_available_slot() {
                    while q.has_available_slot() {
                        let Some(admitted_task) = q.try_acquire_next() else {
                            break;
                        };
                        admitted.insert(admitted_task.turn_id.as_str().to_owned());
                    }
                }
                drop(q);
                let is_queued = !admitted.contains(&turn_key);
                drop(admitted);
                (turn_key, cancel_token, is_queued)
            };

            let slot_guard = PrefillTurnSlotGuard {
                prefill_queue: Arc::clone(&self.prefill_queue),
                active_admitted_sessions: Arc::clone(&self.active_admitted_sessions),
                prefill_notify: Arc::clone(&self.prefill_notify),
                turn_key,
                cancel_token,
            };

            if queued {
                loop {
                    let notified = self.prefill_notify.notified();
                    {
                        let admitted =
                            self.active_admitted_sessions
                                .lock()
                                .unwrap_or_else(|poisoned| {
                                    tracing::warn!(
                                        error = %poisoned,
                                        "active_admitted_sessions mutex poisoned; recovering"
                                    );
                                    poisoned.into_inner()
                                });
                        if admitted.contains(&slot_guard.turn_key) {
                            break;
                        }
                    }
                    notified.await;
                }
            }

            let delay = *self.prefill_gate_delay.lock().unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "prefill_gate_delay mutex poisoned; recovering");
                poisoned.into_inner()
            });
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }

            crate::backend::PrefillTurnSlotPermit::from_guard(slot_guard)
        })
    }
}
