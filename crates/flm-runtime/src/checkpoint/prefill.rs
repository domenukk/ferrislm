//! Prefill prompt slicing across message-boundary anchors and periodic context checkpoints.

use std::sync::{LazyLock, Mutex};

use flm_engine::SessionState;

static PENDING_PREGEN_ANCHOR_PERSIST: LazyLock<Mutex<Option<std::thread::JoinHandle<()>>>> =
    LazyLock::new(|| Mutex::new(None));

/// Wait for any in-flight background pre-generation anchor disk write to finish (`L153.H.3`).
pub(crate) fn flush_pending_pregen_anchor_persist() {
    let handle = PENDING_PREGEN_ANCHOR_PERSIST
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(h) = handle
        && let Err(panic_payload) = h.join()
    {
        tracing::warn!(
            ?panic_payload,
            "Background pre-generation anchor persistence thread panicked"
        );
    }
}

use crate::{
    checkpoint::{
        ContextCheckpoint, fp_scoped_spill_session_id, has_non_uniform_finite_logits,
        pregen_anchor_store_for_spill, push_context_checkpoint,
    },
    session::AnchorSnapshot,
    tiered_state::ColdSpillStore,
    types::SessionId,
    worker::{
        decode::{LoraSlicePrefill, prefill_prompt_slice_with_lora},
        types::{AnchorPrefillParams, WorkerContext},
    },
};

/// Snapshot copies alive at once while a disk anchor is persisted: the host shadow read back from
/// the device, the disk checkpoint, and the warm spill payload.
pub(crate) const DISK_ANCHOR_TRANSIENT_COPIES: u64 = 3;

/// Memory that must remain available after those copies so the decode that follows keeps headroom.
pub(crate) const DISK_ANCHOR_MIN_FREE_BYTES: u64 = 256 * 1024 * 1024;

/// Whether persisting a disk anchor of `snapshot_bytes` fits in `available_bytes` of memory.
///
/// An unknown headroom (`None`, e.g. no OS probe on this platform) keeps persistence enabled.
pub(crate) fn disk_anchor_fits_in_headroom(
    available_bytes: Option<u64>,
    snapshot_bytes: u64,
) -> bool {
    available_bytes.is_none_or(|available| {
        available
            >= snapshot_bytes
                .saturating_mul(DISK_ANCHOR_TRANSIENT_COPIES)
                .saturating_add(DISK_ANCHOR_MIN_FREE_BYTES)
    })
}

/// Upper bound in bytes of one host snapshot of `session`: recurrent state, full-attention KV for
/// every processed token (stored as `f32` on the host), and the logits vector.
pub(crate) fn estimated_snapshot_bytes(session: &SessionState, logits_len: usize) -> u64 {
    let tokens = session.step.max(session.token_history.len());
    let state_floats = session
        .model_state
        .layers
        .iter()
        .map(|layer| match layer {
            flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } => conv_q
                .buffer
                .len()
                .saturating_add(conv_k.buffer.len())
                .saturating_add(conv_v.buffer.len())
                .saturating_add(ssm.state.len()),
            flm_model::model::LayerState::Mla(cache) => {
                tokens.saturating_mul(cache.token_dims().token_floats())
            }
            flm_model::model::LayerState::Gqa(cache) => tokens
                .saturating_mul(cache.kv_heads)
                .saturating_mul(cache.head_dim)
                .saturating_mul(2),
            flm_model::model::LayerState::Mamba2(m2) => {
                use flm_model::modules::recurrent::RecurrentLayerState as _;
                m2.state_bytes().div_ceil(size_of::<f32>())
            }
            flm_model::model::LayerState::Rwkv7(r7) => {
                use flm_model::modules::recurrent::RecurrentLayerState as _;
                r7.state_bytes().div_ceil(size_of::<f32>())
            }
        })
        .fold(logits_len, usize::saturating_add);
    u64::try_from(state_floats).map_or(u64::MAX, |floats| {
        floats.saturating_mul(size_of::<f32>() as u64)
    })
}

/// Whether the current memory headroom admits a disk anchor of `session`, logging when it does not.
fn disk_anchor_headroom_available(
    session: &SessionState,
    session_id: &SessionId,
    logits_len: usize,
) -> bool {
    let snapshot_bytes = estimated_snapshot_bytes(session, logits_len);
    let available_bytes =
        flm_common::telemetry::probe_os_meminfo_bytes().map(|meminfo| meminfo.available_bytes);
    let fits = disk_anchor_fits_in_headroom(available_bytes, snapshot_bytes);
    if !fits {
        tracing::info!(
            session_id = %session_id,
            snapshot_bytes,
            ?available_bytes,
            "Skipping disk pre-generation anchor: memory headroom below the snapshot copy cost"
        );
    }
    fits
}

/// Persist a pre-generation anchor to disk prefix cache (`L153.H.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if GPU synchronization or disk persistence fails.
pub(crate) fn persist_pregen_anchor_to_disk(
    spill_store: &ColdSpillStore,
    fp: crate::prefix_cache::ConfigFingerprint,
    session: &mut SessionState,
    logits: &[f32],
    session_id: &SessionId,
    ctx_checkpoints: &mut Vec<ContextCheckpoint>,
) -> flm_common::Result<()> {
    if !has_non_uniform_finite_logits(logits) {
        tracing::warn!(
            session_id = %session_id,
            step = session.step,
            "Skipping disk pre-generation anchor persistence because logits are uniform/zero"
        );
        return Ok(());
    }
    let is_ephemeral_unpinned = session_id.as_str().starts_with("anon-")
        || !crate::worker::prepare::EphemeralPrefixPolicy::for_request(
            Some(session_id),
            crate::types::SessionExecutionMode::Standard,
        )
        .persist_session;
    if !is_ephemeral_unpinned && disk_anchor_headroom_available(session, session_id, logits.len()) {
        flush_pending_pregen_anchor_persist();
        session.sync_device_to_host_if_dirty()?;
        let ckpt_for_disk = ContextCheckpoint::capture(session, logits);
        let payload = crate::tiered_state::WarmStatePayload::from_hot(session, logits);
        if !session.token_history.is_empty() {
            let ckpt_mem = ckpt_for_disk.clone_without_attention_kv();
            let matches_tail = ctx_checkpoints.last().is_some_and(|c| {
                c.position == session.step && c.token_prefix.len() == session.token_history.len()
            });
            if matches_tail {
                if let Some(last) = ctx_checkpoints.last_mut() {
                    *last = ckpt_mem;
                }
            } else {
                ctx_checkpoints.push(ckpt_mem);
            }
        }
        if session.has_gpu_state() {
            session.model_state.release_host_shadow();
            session.mark_device_state_dirty();
        }
        let store = pregen_anchor_store_for_spill(spill_store, fp);
        std::fs::create_dir_all(store.cache_dir())
            .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        let spill_bg = spill_store.clone();
        let sid_bg = session_id.clone();
        let spill_sid_bg = fp_scoped_spill_session_id(session_id, fp);
        let step_u64 = session.step as u64;
        #[cfg(not(target_arch = "wasm32"))]
        {
            let handle = std::thread::Builder::new()
                .name("flm-anchor-persist".to_owned())
                .spawn(move || {
                    if let Err(err) = crate::prefix_cache::persist_pregen_anchor_to_disk(
                        &store,
                        &sid_bg,
                        &ckpt_for_disk,
                    ) {
                        tracing::warn!(
                            error = %err,
                            session_id = %sid_bg,
                            "Background persist_pregen_anchor_to_disk failed"
                        );
                    }
                    drop(ckpt_for_disk);
                    if let Err(err) = spill_bg.spill_anchor(&spill_sid_bg, step_u64, &payload) {
                        tracing::warn!(
                            error = %err,
                            session_id = %sid_bg,
                            "Background spill_anchor failed"
                        );
                    }
                });
            match handle {
                Ok(h) => {
                    *PENDING_PREGEN_ANCHOR_PERSIST
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(h);
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "Failed to spawn background anchor persist thread; falling back to inline"
                    );
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            crate::prefix_cache::persist_pregen_anchor_to_disk(&store, &sid_bg, &ckpt_for_disk)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            spill_bg
                .spill_anchor(&spill_sid_bg, step_u64, &payload)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
        }
    } else if !session.token_history.is_empty() {
        let matches_tail = ctx_checkpoints.last().is_some_and(|c| {
            c.position == session.step && c.token_prefix.len() == session.token_history.len()
        });
        if !matches_tail {
            let mut ckpt = ContextCheckpoint::capture(session, logits);
            ckpt.clear_attention_kv();
            ctx_checkpoints.push(ckpt);
        }
    }
    for c in ctx_checkpoints.iter_mut() {
        c.clear_attention_kv();
    }
    while ctx_checkpoints.len() > crate::checkpoint::MAX_IN_MEMORY_CTX_CHECKPOINTS {
        ctx_checkpoints.remove(0);
    }
    Ok(())
}

/// Capture an [`AnchorSnapshot`] at a message boundary, evicting the oldest FIFO anchor when `anchors.len() >= max_anchors`.
pub(crate) fn handle_anchor_eviction(
    anchors: &mut Vec<AnchorSnapshot>,
    max_anchors: usize,
    spill_store: &ColdSpillStore,
    session: &mut SessionState,
    logits: &[f32],
) {
    let anchor = if session.gpu_state.is_some() {
        match session.capture_device_anchor(logits) {
            Ok(slot_idx) => {
                anchors.retain(|a| a.device_slot != Some(slot_idx));
                AnchorSnapshot::new_device(
                    session.token_history.clone(),
                    slot_idx,
                    logits.to_vec(),
                    session,
                )
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed to capture device anchor; falling back to host");
                match session.try_snapshot_mut() {
                    Ok(snap) => AnchorSnapshot::new_hot(snap, logits.to_vec()),
                    Err(sync_err) => {
                        tracing::warn!(
                            error = %sync_err,
                            "Skipping boundary host anchor because device sync failed"
                        );
                        return;
                    }
                }
            }
        }
    } else {
        match session.try_snapshot_mut() {
            Ok(snap) => AnchorSnapshot::new_hot(snap, logits.to_vec()),
            Err(sync_err) => {
                tracing::warn!(
                    error = %sync_err,
                    "Skipping boundary host anchor because snapshot failed"
                );
                return;
            }
        }
    };
    while anchors.len() >= max_anchors.max(1) {
        let removed = anchors.remove(0);
        match removed.tiered_state {
            crate::tiered_state::TieredSessionState::Cold { ref spill_path, .. } => {
                if let Err(err) = spill_store.remove(spill_path) {
                    tracing::debug!(error = %err, "Anchor spill cleanup error");
                }
            }
            crate::tiered_state::TieredSessionState::Hot { .. }
            | crate::tiered_state::TieredSessionState::Warm { .. }
            | crate::tiered_state::TieredSessionState::Evicted { .. } => {}
        }
    }
    anchors.push(anchor);
}

/// Prefill prompt slices across message-boundary anchor indices and periodic `ctx_checkpoints` intervals (`L145.A.2`).
pub(crate) fn prefill_with_anchor_boundaries(
    ctx: &WorkerContext<'_>,
    params: &AnchorPrefillParams<'_>,
    session: &mut SessionState,
    logits: &mut [f32],
    anchors: &mut Vec<AnchorSnapshot>,
    ctx_checkpoints: &mut Vec<ContextCheckpoint>,
) -> Option<usize> {
    let max_ctx_ckpts = ctx.options.prefix_cache.ctx_checkpoints;
    let ckpt_interval = ctx
        .options
        .prefix_cache
        .ctx_checkpoint_interval_tokens
        .max(1);

    let mut combined_boundaries: Vec<usize> = params
        .boundary_indices
        .iter()
        .copied()
        .filter(|&b| b > params.reused_len && b <= params.prompt_tokens.len())
        .collect();

    if max_ctx_ckpts > 0 {
        let first_multiple = (params.reused_len.div_euclid(ckpt_interval) + 1) * ckpt_interval;
        let mut pos = first_multiple;
        while pos <= params.prompt_tokens.len() {
            if !combined_boundaries.contains(&pos) {
                combined_boundaries.push(pos);
            }
            pos = pos.saturating_add(ckpt_interval);
        }
    }
    combined_boundaries.sort_unstable();

    let mut current_offset = params.reused_len;
    let mut lora_scratch = crate::lora::LoraEvalScratch::new();
    params
        .lora_binding
        .prepare_scratch(ctx.engine.model.config.hidden_size, &mut lora_scratch);
    for boundary in combined_boundaries {
        if boundary <= current_offset || boundary > params.prompt_tokens.len() {
            continue;
        }
        let chunk = params
            .prompt_tokens
            .get(current_offset..boundary)
            .unwrap_or(&[]);
        if !prefill_prompt_slice_with_lora(
            ctx.engine,
            LoraSlicePrefill {
                binding: params.lora_binding,
                full_prompt_tokens: params.prompt_tokens,
                slice_start_pos: current_offset,
                tokens: chunk,
            },
            session,
            logits,
            &mut lora_scratch,
            params.event_tx,
            params.cancel_token,
        ) {
            return None;
        }
        current_offset = boundary;
        if let Some(prefix) = params.prompt_tokens.get(..boundary) {
            session.token_history.clear();
            session.token_history.extend_from_slice(prefix);
        }
        if params.max_anchors > 0
            && boundary < params.prompt_tokens.len()
            && params.boundary_indices.contains(&boundary)
        {
            let spill_store = ctx.session_registry.spill_store().clone();
            handle_anchor_eviction(anchors, params.max_anchors, &spill_store, session, logits);
        }
        if max_ctx_ckpts > 0 && boundary.is_multiple_of(ckpt_interval) {
            push_context_checkpoint(ctx_checkpoints, max_ctx_ckpts, session, logits);
        }
    }
    Some(current_offset)
}

#[cfg(test)]
mod tests {
    use flm_engine::SessionState;
    use flm_model::{ModelConfig, model::LayerState};
    use flm_testkit::TinyModelSpec;

    use super::{
        DISK_ANCHOR_MIN_FREE_BYTES, DISK_ANCHOR_TRANSIENT_COPIES, disk_anchor_fits_in_headroom,
        estimated_snapshot_bytes,
    };

    const MIB: u64 = 1024 * 1024;
    const TINY_VOCAB: usize = 256;

    fn bytes_of_floats(floats: usize) -> u64 {
        u64::try_from(floats).expect("float count fits u64") * 4
    }

    fn tiny_session() -> SessionState {
        let spec = TinyModelSpec {
            num_layers: 2,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: TINY_VOCAB,
        };
        let config = ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny config");
        SessionState::from_config(&config)
    }

    #[test]
    fn disk_anchor_needs_room_for_every_transient_copy_plus_the_free_floor() {
        let snapshot = 100 * MIB;
        let needed = snapshot * DISK_ANCHOR_TRANSIENT_COPIES + DISK_ANCHOR_MIN_FREE_BYTES;
        assert!(disk_anchor_fits_in_headroom(Some(needed), snapshot));
        assert!(!disk_anchor_fits_in_headroom(Some(needed - 1), snapshot));
        assert!(
            disk_anchor_fits_in_headroom(None, snapshot),
            "an unknown headroom keeps persistence enabled"
        );
        assert!(
            !disk_anchor_fits_in_headroom(Some(0), 0),
            "the free floor always applies"
        );
        assert!(
            !disk_anchor_fits_in_headroom(Some(u64::MAX - 1), u64::MAX),
            "saturating arithmetic never wraps into a fit"
        );
    }

    #[test]
    fn snapshot_estimate_counts_recurrent_state_logits_and_per_token_attention_kv() {
        let mut session = tiny_session();
        let recurrent_floats: usize = session
            .model_state
            .layers
            .iter()
            .map(|layer| match layer {
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                } => {
                    conv_q.buffer.len()
                        + conv_k.buffer.len()
                        + conv_v.buffer.len()
                        + ssm.state.len()
                }
                LayerState::Mla(_) | LayerState::Gqa(_) => 0,
                LayerState::Mamba2(m2) => {
                    use flm_model::modules::recurrent::RecurrentLayerState as _;
                    m2.state_bytes().div_ceil(size_of::<f32>())
                }
                LayerState::Rwkv7(r7) => {
                    use flm_model::modules::recurrent::RecurrentLayerState as _;
                    r7.state_bytes().div_ceil(size_of::<f32>())
                }
            })
            .sum();
        let per_token_floats: usize = session
            .model_state
            .layers
            .iter()
            .map(|layer| match layer {
                LayerState::Mla(cache) => cache.token_dims().token_floats(),
                LayerState::Gqa(cache) => cache.kv_heads * cache.head_dim * 2,
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => 0,
            })
            .sum();
        assert!(
            per_token_floats > 0,
            "the tiny model has attention layers whose KV grows per token"
        );

        let empty = estimated_snapshot_bytes(&session, TINY_VOCAB);
        assert_eq!(empty, bytes_of_floats(recurrent_floats + TINY_VOCAB));

        session.step = 10;
        session.token_history = (0..10).collect();
        let ten_tokens = estimated_snapshot_bytes(&session, TINY_VOCAB);
        assert_eq!(ten_tokens - empty, bytes_of_floats(10 * per_token_floats));

        session.token_history = (0..25).collect();
        assert_eq!(
            estimated_snapshot_bytes(&session, TINY_VOCAB) - empty,
            bytes_of_floats(25 * per_token_floats),
            "a history longer than the step counts every token"
        );
    }
}
