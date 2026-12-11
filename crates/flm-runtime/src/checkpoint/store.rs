//! Disk persistence and bounded in-memory session storage for [`ContextCheckpoint`] lists.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

use super::ContextCheckpoint;
use crate::{
    tiered_state::ColdSpillStore,
    types::{PrincipalScope, SessionId},
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ScopedCheckpointKey {
    registry_id: Option<u64>,
    scope: PrincipalScope,
    session_id: SessionId,
}

static SESSION_CTX_CHECKPOINTS: LazyLock<
    Mutex<HashMap<ScopedCheckpointKey, Vec<ContextCheckpoint>>>,
> = LazyLock::new(|| Mutex::new(HashMap::new()));

const MAX_CTX_CHECKPOINT_SESSIONS: usize = 32;
pub(crate) const MAX_IN_MEMORY_CTX_CHECKPOINTS: usize =
    flm_common::memory_budget::DEFAULT_ANCHOR_RING_CAPACITY;

fn sanitize_session_filename_id(session_id: &SessionId) -> String {
    session_id
        .as_str()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Persist a context checkpoint to disk prefix cache (`L153.H.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if serialization or file writing fails.
pub fn persist_checkpoint_to_disk(
    spill_dir: &Path,
    session_id: &SessionId,
    ckpt: &ContextCheckpoint,
) -> flm_common::Result<PathBuf> {
    std::fs::create_dir_all(spill_dir).map_err(flm_common::Error::Io)?;
    let safe_id = sanitize_session_filename_id(session_id);
    let file_path = spill_dir.join(format!(
        "{safe_id}{}",
        crate::config::CHECKPOINT_JSON_FILE_EXT
    ));
    let bytes = ckpt.pack_binary()?;
    std::fs::write(&file_path, bytes).map_err(flm_common::Error::Io)?;
    Ok(file_path)
}

/// Load a persisted context checkpoint from disk prefix cache (`L153.H.3`).
///
/// # Errors
/// Returns [`flm_common::Error`] if an existing disk checkpoint file cannot be read or deserialized.
pub fn load_checkpoint_from_disk(
    spill_dir: &Path,
    session_id: &SessionId,
) -> flm_common::Result<Option<ContextCheckpoint>> {
    let safe_id = sanitize_session_filename_id(session_id);
    let file_path = spill_dir.join(format!(
        "{safe_id}{}",
        crate::config::CHECKPOINT_JSON_FILE_EXT
    ));
    if !file_path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&file_path).map_err(flm_common::Error::Io)?;
    ContextCheckpoint::unpack_binary_or_json(&bytes).map(Some)
}

pub(crate) fn pregen_anchor_store_for_spill(
    spill_store: &ColdSpillStore,
    fp: crate::prefix_cache::ConfigFingerprint,
) -> crate::prefix_cache::PersistentPregenAnchorStore {
    let compat_key = if fp.has_active_adapter() {
        crate::prefix_cache::AdapterIdentity::from_digest(fp.adapter_digest())
            .with_compatibility_key(spill_store.compat_key())
    } else {
        spill_store.compat_key().clone()
    };
    crate::prefix_cache::PersistentPregenAnchorStore::new(
        spill_store.spill_dir().to_path_buf(),
        compat_key,
    )
}

pub(crate) fn fp_scoped_spill_session_id(
    session_id: &SessionId,
    fp: crate::prefix_cache::ConfigFingerprint,
) -> SessionId {
    if !fp.has_active_adapter() {
        return session_id.clone();
    }
    let adapter_hex = crate::prefix_cache::hex_encode_32(fp.adapter_digest().raw());
    SessionId::new(format!("{}:lora:{adapter_hex}", session_id.as_str()))
}

fn store_scoped_key_checkpoints(key: ScopedCheckpointKey, mut checkpoints: Vec<ContextCheckpoint>) {
    if checkpoints.len() > MAX_IN_MEMORY_CTX_CHECKPOINTS {
        let excess = checkpoints.len() - MAX_IN_MEMORY_CTX_CHECKPOINTS;
        checkpoints.drain(..excess);
    }
    let mut guard = SESSION_CTX_CHECKPOINTS.lock().unwrap_or_else(|poison| {
        tracing::warn!(error = %poison, "SESSION_CTX_CHECKPOINTS mutex poisoned; recovering");
        poison.into_inner()
    });
    if checkpoints.is_empty() {
        guard.remove(&key);
    } else {
        if !guard.contains_key(&key) {
            let partition_count = guard
                .keys()
                .filter(|k| k.registry_id == key.registry_id && k.scope == key.scope)
                .count();
            if partition_count >= MAX_CTX_CHECKPOINT_SESSIONS
                && let Some(evict_key) = guard
                    .keys()
                    .find(|k| k.registry_id == key.registry_id && k.scope == key.scope)
                    .cloned()
            {
                guard.remove(&evict_key);
            }
        }
        guard.insert(key, checkpoints);
    }
}

/// Store the periodic [`ContextCheckpoint`] list scoped strictly to `(registry_id, scope, session_id)`.
pub fn store_scoped_session_ctx_checkpoints(
    registry_id: u64,
    scope: &PrincipalScope,
    session_id: &SessionId,
    checkpoints: Vec<ContextCheckpoint>,
) {
    store_scoped_key_checkpoints(
        ScopedCheckpointKey {
            registry_id: Some(registry_id),
            scope: scope.clone(),
            session_id: session_id.clone(),
        },
        checkpoints,
    );
}

fn take_key_checkpoints(key: &ScopedCheckpointKey) -> Vec<ContextCheckpoint> {
    let mut guard = SESSION_CTX_CHECKPOINTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let removed = guard.remove(key);
    drop(guard);
    let Some(checkpoints) = removed else {
        return Vec::new();
    };
    checkpoints
}

fn get_key_checkpoints(key: &ScopedCheckpointKey) -> Vec<ContextCheckpoint> {
    let guard = SESSION_CTX_CHECKPOINTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let out = guard.get(key).map_or_else(Vec::new, Clone::clone);
    drop(guard);
    out
}

/// Take the stored periodic [`ContextCheckpoint`] list scoped strictly to `(registry_id, scope, session_id)`.
#[must_use]
pub fn take_scoped_session_ctx_checkpoints(
    registry_id: u64,
    scope: &PrincipalScope,
    session_id: &SessionId,
) -> Vec<ContextCheckpoint> {
    take_key_checkpoints(&ScopedCheckpointKey {
        registry_id: Some(registry_id),
        scope: scope.clone(),
        session_id: session_id.clone(),
    })
}

/// Inspect the stored periodic [`ContextCheckpoint`] list scoped strictly to `(registry_id, scope, session_id)`.
#[must_use]
pub fn get_scoped_session_ctx_checkpoints(
    registry_id: u64,
    scope: &PrincipalScope,
    session_id: &SessionId,
) -> Vec<ContextCheckpoint> {
    get_key_checkpoints(&ScopedCheckpointKey {
        registry_id: Some(registry_id),
        scope: scope.clone(),
        session_id: session_id.clone(),
    })
}

/// Clear all stored periodic [`ContextCheckpoint`] lists owned by `registry_id`.
pub fn clear_registry_ctx_checkpoints(registry_id: u64) {
    SESSION_CTX_CHECKPOINTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|key, _| key.registry_id != Some(registry_id));
}

/// Store the periodic [`ContextCheckpoint`] list for `session_id` (`L145.A.2`, `L153.H.3`, `L176.C.1`).
pub fn store_session_ctx_checkpoints(session_id: &SessionId, checkpoints: Vec<ContextCheckpoint>) {
    store_scoped_key_checkpoints(
        ScopedCheckpointKey {
            registry_id: None,
            scope: PrincipalScope::default(),
            session_id: session_id.clone(),
        },
        checkpoints,
    );
}

/// Clear all stored periodic [`ContextCheckpoint`] lists across all sessions.
pub fn clear_all_session_ctx_checkpoints() {
    SESSION_CTX_CHECKPOINTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

/// Returns `true` when `logits` contains at least two distinct finite values.
#[must_use]
pub fn has_non_uniform_finite_logits(logits: &[f32]) -> bool {
    let mut first_finite: Option<f32> = None;
    for &val in logits.iter().filter(|v| v.is_finite()) {
        if let Some(first) = first_finite {
            if (val - first).abs() > f32::EPSILON {
                return true;
            }
        } else {
            first_finite = Some(val);
        }
    }
    false
}

/// Take the stored periodic [`ContextCheckpoint`] list strictly for unscoped `session_id` (`L145.A.2`, `L153.H.3`).
#[must_use]
pub fn take_session_ctx_checkpoints(session_id: &SessionId) -> Vec<ContextCheckpoint> {
    take_key_checkpoints(&ScopedCheckpointKey {
        registry_id: None,
        scope: PrincipalScope::default(),
        session_id: session_id.clone(),
    })
}

/// Inspect the stored periodic [`ContextCheckpoint`] list strictly for unscoped `session_id` (`L145.A.2`, `L153.H.3`).
#[must_use]
pub fn get_session_ctx_checkpoints(session_id: &SessionId) -> Vec<ContextCheckpoint> {
    get_key_checkpoints(&ScopedCheckpointKey {
        registry_id: None,
        scope: PrincipalScope::default(),
        session_id: session_id.clone(),
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_common::GenerationConfig;
    use flm_engine::{DevicePreference, Engine, SessionState, select_compute_device};
    use flm_model::{ModelConfig, model::Model};
    use flm_testkit::TinyModelSpec;
    use flm_tokenizer::BpeTokenizer;

    use crate::checkpoint::{
        ContextCheckpointConfig, push_context_checkpoint, restore_and_prefill_from_divergence,
    };

    fn cpu_test_engine() -> Engine {
        let spec = TinyModelSpec {
            num_layers: 2,
            num_experts: 8,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 64,
        };
        let cfg = ModelConfig::from_json_str(&spec.config_json_string()).expect("tiny config");
        let device = select_compute_device(DevicePreference::Cpu).expect("CPU device");
        let model = Model::zeros(device, &cfg);
        Engine::new(
            Arc::new(model),
            Arc::new(BpeTokenizer::dummy()),
            GenerationConfig::default(),
        )
        .expect("engine")
        .with_force_cpu(true)
    }

    #[test]
    fn test_push_context_checkpoint_fifo_drain_and_borrowed_divergence_restore() {
        let engine = cpu_test_engine();
        let mut session = SessionState::for_model(&engine.model);
        session.force_cpu = true;
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
        let cfg = ContextCheckpointConfig::new(2, 2);
        let mut checkpoints = Vec::new();

        // Prefill 6 tokens with interval=2, max_checkpoints=2 -> captures at 2, 4, 6 and drains 2.
        let initial_prompt = [1_u32, 2, 3, 4, 5, 6];
        let (reused, prefilled) = restore_and_prefill_from_divergence(
            &engine,
            &initial_prompt,
            cfg,
            &mut session,
            &mut logits,
            &mut checkpoints,
        )
        .expect("initial prefill");
        assert_eq!((reused, prefilled), (0, 6));
        let positions: Vec<usize> = checkpoints.iter().map(|c| c.position).collect();
        assert_eq!(positions, vec![4, 6]);

        // Diverge at index 4 (`[1, 2, 3, 4, 9, 10]`): borrows checkpoint at pos 4 and prefills 2 suffix tokens.
        let divergent_prompt = [1_u32, 2, 3, 4, 9, 10];
        let (restored_pos, suffix_prefilled) = restore_and_prefill_from_divergence(
            &engine,
            &divergent_prompt,
            cfg,
            &mut session,
            &mut logits,
            &mut checkpoints,
        )
        .expect("divergent restore");
        assert_eq!((restored_pos, suffix_prefilled), (4, 2));
        assert_eq!(session.token_history, divergent_prompt);

        // Verify drain(..excess) when checkpoints temporarily exceed capacity.
        session.step = 8;
        push_context_checkpoint(&mut checkpoints, 1, &session, &logits);
        assert_eq!(checkpoints.len(), 1);
        assert_eq!(checkpoints[0].position, 8);
    }
}
