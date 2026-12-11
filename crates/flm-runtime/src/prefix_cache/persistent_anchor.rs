//! Disk-backed persistence for pre-generation anchors across runtime restarts (`L153.H.3`).
//!
//! Persists a session's pre-generation [`crate::checkpoint::ContextCheckpoint`], token prefix, and
//! [`PrefixCompatibilityKey`] under the `.flmprefix` prefix cache directory (`docs/design/prefix_cache.md`)
//! so an application restart resumes a conversation with [`crate::types::ReuseOutcome::AnchorRestore`]
//! without re-prefilling the persisted prompt prefix.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use flm_agent::Role;
use flm_engine::SessionState;
use serde::{Deserialize, Serialize};

use crate::{
    checkpoint::ContextCheckpoint,
    error::{Result, RuntimeError},
    prefix_cache::{PrefixCompatibilityKey, common_prefix_length, first_divergence_index},
    types::{ReuseOutcome, SessionId},
};

/// Minimum common prefix length required to truncate a persisted pure-attention anchor on divergence (`L171.C.1`).
pub const MIN_TRUNCATABLE_ANCHOR_PREFIX: usize = 16;

/// File prefix for persisted pre-generation anchor envelopes.
pub const PREGEN_ANCHOR_FILE_PREFIX: &str = "pregen_anchor_";
/// File extension for persisted pre-generation anchor envelopes (`docs/design/prefix_cache.md`).
pub const PREGEN_ANCHOR_FILE_EXT: &str = ".flmprefix";
/// Temporary file suffix used before atomic `rename(2)` (`docs/design/prefix_cache.md` §4).
const PREGEN_ANCHOR_TMP_SUFFIX: &str = ".tmp";

/// Serialized on-disk envelope for a session's pre-generation anchor (`L153.H.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersistedPregenAnchor {
    /// Pinned session identifier that owns this anchor.
    pub session_id: SessionId,
    /// Prefix compatibility key (`model`, `quant`, `LoRA` adapter stack) verified on load.
    pub compat_key: PrefixCompatibilityKey,
    /// Captured pre-generation context checkpoint (`token_prefix`, `logits`, KDA/SWA state).
    pub checkpoint: ContextCheckpoint,
    /// 64-bit `xxh3` integrity digest of the serialized checkpoint payload (`docs/design/prefix_cache.md` §2.3).
    pub payload_xxh3: u64,
}

/// Outcome of resuming a session from a disk-persisted pre-generation anchor (`L153.H.3`).
#[derive(Debug, Clone, PartialEq)]
pub struct PregenAnchorResumeOutcome {
    /// Reuse classification (`ReuseOutcome::AnchorRestore` on hit, `ReuseOutcome::Miss` on miss).
    pub reuse_outcome: ReuseOutcome,
    /// Number of prompt prefix tokens restored from the persisted anchor without re-prefill.
    pub reused_tokens: u32,
    /// Remaining suffix tokens `[reused_tokens..]` that still require prefill.
    pub remaining_tokens: Vec<u32>,
    /// Restored logits at the anchor boundary when `reuse_outcome` is `AnchorRestore`.
    pub restored_logits: Option<Vec<f32>>,
}

/// Disk-backed store for persisting and reloading pre-generation session anchors (`L153.H.3`).
#[derive(Debug, Clone)]
pub struct PersistentPregenAnchorStore {
    cache_dir: PathBuf,
    compat_key: PrefixCompatibilityKey,
}

impl PersistentPregenAnchorStore {
    /// Construct a new [`PersistentPregenAnchorStore`] rooted at `cache_dir` with `compat_key`.
    #[must_use]
    pub const fn new(cache_dir: PathBuf, compat_key: PrefixCompatibilityKey) -> Self {
        Self {
            cache_dir,
            compat_key,
        }
    }

    /// Return the directory where `.flmprefix` pre-generation anchors are stored.
    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Return the active [`PrefixCompatibilityKey`] enforced on load.
    #[must_use]
    pub const fn compat_key(&self) -> &PrefixCompatibilityKey {
        &self.compat_key
    }

    /// Compute the deterministic `.flmprefix` path for `session_id`.
    #[must_use]
    pub fn anchor_path(&self, session_id: &SessionId) -> PathBuf {
        let id_hash = xxhash_rust::xxh3::xxh3_64(session_id.as_str().as_bytes());
        self.cache_dir.join(format!(
            "{PREGEN_ANCHOR_FILE_PREFIX}{id_hash:016x}{PREGEN_ANCHOR_FILE_EXT}"
        ))
    }

    /// Persist a session's pre-generation [`ContextCheckpoint`] to disk (`L153.H.3`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if writing or renaming the anchor file fails.
    pub fn persist_anchor(
        &self,
        session_id: &SessionId,
        checkpoint: &ContextCheckpoint,
    ) -> Result<PathBuf> {
        persist_pregen_anchor_to_disk(self, session_id, checkpoint)
    }

    /// Load a persisted pre-generation anchor for `session_id` from disk (`L153.H.3`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if reading or validating the anchor file fails.
    pub fn load_anchor(&self, session_id: &SessionId) -> Result<Option<PersistedPregenAnchor>> {
        load_persisted_pregen_anchor(self, session_id)
    }

    /// Resume `session` after an app restart from the persisted pre-generation anchor (`L153.H.3`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if loading or restoring the anchor fails.
    pub fn resume_session(
        &self,
        session_id: &SessionId,
        session: &mut SessionState,
        prompt_tokens: &[u32],
        divergence_role: Role,
    ) -> Result<PregenAnchorResumeOutcome> {
        resume_session_from_persisted_pregen_anchor(
            self,
            session_id,
            session,
            prompt_tokens,
            divergence_role,
        )
    }
}

/// Binary magic header for compact `PersistedPregenAnchor` `.flmprefix` files.
const PREGEN_ANCHOR_BINARY_MAGIC: &[u8; 8] = b"FLMPREG1";

/// Persist a session's pre-generation [`ContextCheckpoint`] to disk under `store` (`L153.H.3`).
///
/// # Errors
/// Returns [`RuntimeError`] if directory creation, serialization, or atomic rename fails.
pub fn persist_pregen_anchor_to_disk(
    store: &PersistentPregenAnchorStore,
    session_id: &SessionId,
    checkpoint: &ContextCheckpoint,
) -> Result<PathBuf> {
    let target_path = store.anchor_path(session_id);
    std::fs::create_dir_all(store.cache_dir()).map_err(|err| {
        RuntimeError::Internal(format!("Failed to create pregen anchor cache dir: {err}"))
    })?;
    let (skeleton, lengths, slices) = checkpoint.to_skeleton_and_f32_slices();
    let header_json = serde_json::to_vec(&(session_id, store.compat_key(), skeleton, lengths))
        .map_err(|err| {
            RuntimeError::Internal(format!("Failed to serialize pregen anchor header: {err}"))
        })?;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    hasher.update(&header_json);
    for slice in &slices {
        let raw = bytemuck::cast_slice::<f32, u8>(slice);
        hasher.update(raw);
    }
    let payload_xxh3 = hasher.digest();
    let tmp_path = target_path.with_extension(
        format!("{PREGEN_ANCHOR_FILE_EXT}{PREGEN_ANCHOR_TMP_SUFFIX}").trim_start_matches('.'),
    );
    {
        use std::io::Write;
        let file = std::fs::File::create(&tmp_path).map_err(|err| {
            RuntimeError::Internal(format!("Failed to create pregen anchor temp file: {err}"))
        })?;
        let mut writer = std::io::BufWriter::with_capacity(256 * 1024, file);
        let write_result = (|| -> std::io::Result<()> {
            writer.write_all(PREGEN_ANCHOR_BINARY_MAGIC)?;
            writer.write_all(&payload_xxh3.to_le_bytes())?;
            writer.write_all(&(header_json.len() as u64).to_le_bytes())?;
            writer.write_all(&header_json)?;
            for slice in slices {
                writer.write_all(bytemuck::cast_slice::<f32, u8>(slice))?;
            }
            writer.flush()
        })();
        if let Err(err) = write_result {
            drop(writer);
            drop(std::fs::remove_file(&tmp_path));
            return Err(RuntimeError::Internal(format!(
                "Failed to write pregen anchor temp file: {err}"
            )));
        }
    }
    std::fs::rename(&tmp_path, &target_path).map_err(|err| {
        RuntimeError::Internal(format!("Failed to rename pregen anchor file: {err}"))
    })?;
    Ok(target_path)
}

/// Load and validate a persisted pre-generation anchor for `session_id` from disk (`L153.H.3`).
///
/// # Errors
/// Returns [`RuntimeError::CorruptedPrefix`] if compatibility key or `xxh3` integrity check fails.
pub fn load_persisted_pregen_anchor(
    store: &PersistentPregenAnchorStore,
    session_id: &SessionId,
) -> Result<Option<PersistedPregenAnchor>> {
    crate::checkpoint::flush_pending_pregen_anchor_persist();
    let path = store.anchor_path(session_id);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).map_err(|err| {
        RuntimeError::CorruptedPrefix(format!("Failed to read persisted pregen anchor: {err}"))
    })?;
    if bytes.starts_with(PREGEN_ANCHOR_BINARY_MAGIC) {
        let hash_slice = bytes.get(8..16).ok_or_else(|| {
            RuntimeError::CorruptedPrefix(
                "Truncated persisted pregen anchor binary header".to_owned(),
            )
        })?;
        let hash_bytes: [u8; 8] = <[u8; 8]>::try_from(hash_slice).map_err(|err| {
            RuntimeError::CorruptedPrefix(format!(
                "Invalid persisted pregen anchor hash slice: {err}"
            ))
        })?;
        let payload_xxh3 = u64::from_le_bytes(hash_bytes);
        let len_slice = bytes.get(16..24).ok_or_else(|| {
            RuntimeError::CorruptedPrefix(
                "Truncated persisted pregen anchor header length".to_owned(),
            )
        })?;
        let len_bytes: [u8; 8] = <[u8; 8]>::try_from(len_slice).map_err(|err| {
            RuntimeError::CorruptedPrefix(format!(
                "Invalid persisted pregen anchor length slice: {err}"
            ))
        })?;
        let header_len = usize::try_from(u64::from_le_bytes(len_bytes)).map_err(|err| {
            RuntimeError::CorruptedPrefix(format!("Invalid pregen anchor header length: {err}"))
        })?;
        let body = bytes.get(24..).ok_or_else(|| {
            RuntimeError::CorruptedPrefix("Truncated persisted pregen anchor body".to_owned())
        })?;
        if xxhash_rust::xxh3::xxh3_64(body) != payload_xxh3 {
            return Err(RuntimeError::CorruptedPrefix(
                "Persisted pregen anchor xxh3 checksum mismatch".to_owned(),
            ));
        }
        let header_slice = body.get(..header_len).ok_or_else(|| {
            RuntimeError::CorruptedPrefix(
                "Truncated persisted pregen anchor JSON header".to_owned(),
            )
        })?;
        let (persisted_sid, compat_key, mut checkpoint, lengths): (
            SessionId,
            PrefixCompatibilityKey,
            ContextCheckpoint,
            Vec<usize>,
        ) = serde_json::from_slice(header_slice).map_err(|err| {
            RuntimeError::CorruptedPrefix(format!("Invalid persisted pregen anchor header: {err}"))
        })?;
        if &compat_key != store.compat_key() || &persisted_sid != session_id {
            return Err(RuntimeError::CorruptedPrefix(
                "Persisted pregen anchor compatibility key or session_id mismatch".to_owned(),
            ));
        }
        let raw_f32_bytes = body.get(header_len..).unwrap_or(&[]);
        checkpoint
            .hydrate_from_f32_bytes(&lengths, raw_f32_bytes)
            .map_err(|err| RuntimeError::CorruptedPrefix(err.to_string()))?;
        return Ok(Some(PersistedPregenAnchor {
            session_id: persisted_sid,
            compat_key,
            checkpoint,
            payload_xxh3,
        }));
    }
    let envelope: PersistedPregenAnchor = serde_json::from_slice(&bytes).map_err(|err| {
        RuntimeError::CorruptedPrefix(format!("Invalid persisted pregen anchor JSON: {err}"))
    })?;
    if &envelope.compat_key != store.compat_key() || &envelope.session_id != session_id {
        return Err(RuntimeError::CorruptedPrefix(
            "Persisted pregen anchor compatibility key or session_id mismatch".to_owned(),
        ));
    }
    let ckpt_bytes = serde_json::to_vec(&envelope.checkpoint).map_err(|err| {
        RuntimeError::CorruptedPrefix(format!("Failed to re-verify checkpoint bytes: {err}"))
    })?;
    if xxhash_rust::xxh3::xxh3_64(&ckpt_bytes) != envelope.payload_xxh3 {
        return Err(RuntimeError::CorruptedPrefix(
            "Persisted pregen anchor xxh3 checksum mismatch".to_owned(),
        ));
    }
    Ok(Some(envelope))
}

/// Resume `session` after an app restart from the persisted pre-generation anchor (`L153.H.3`).
///
/// # Errors
/// Returns [`RuntimeError`] if reading or restoring the persisted checkpoint fails.
pub fn resume_session_from_persisted_pregen_anchor(
    store: &PersistentPregenAnchorStore,
    session_id: &SessionId,
    session: &mut SessionState,
    prompt_tokens: &[u32],
    divergence_role: Role,
) -> Result<PregenAnchorResumeOutcome> {
    let Some(persisted) = load_persisted_pregen_anchor(store, session_id)? else {
        return Ok(PregenAnchorResumeOutcome {
            reuse_outcome: ReuseOutcome::Miss {
                divergence_index: 0,
                divergence_role,
            },
            reused_tokens: 0,
            remaining_tokens: prompt_tokens.to_vec(),
            restored_logits: None,
        });
    };
    let ckpt = &persisted.checkpoint;
    if ckpt.token_prefix.is_empty() {
        return Ok(PregenAnchorResumeOutcome {
            reuse_outcome: ReuseOutcome::Miss {
                divergence_index: 0,
                divergence_role,
            },
            reused_tokens: 0,
            remaining_tokens: prompt_tokens.to_vec(),
            restored_logits: None,
        });
    }
    let target_pos = if prompt_tokens.starts_with(&ckpt.token_prefix) {
        ckpt.position
    } else {
        let lcp = common_prefix_length(&ckpt.token_prefix, prompt_tokens).min(ckpt.position);
        let trunc_pos = if lcp == prompt_tokens.len() {
            lcp.saturating_sub(1)
        } else {
            lcp
        };
        if !ckpt.can_truncate_to_prefix() || trunc_pos < MIN_TRUNCATABLE_ANCHOR_PREFIX {
            let div_idx = first_divergence_index(&ckpt.token_prefix, prompt_tokens);
            return Ok(PregenAnchorResumeOutcome {
                reuse_outcome: ReuseOutcome::Miss {
                    divergence_index: div_idx,
                    divergence_role,
                },
                reused_tokens: 0,
                remaining_tokens: prompt_tokens.to_vec(),
                restored_logits: None,
            });
        }
        trunc_pos
    };
    let restored_logits = ckpt
        .restore_restarted_session_to_prefix(session, target_pos)
        .map_err(|err| RuntimeError::Engine(format!("Failed to restore pregen anchor: {err}")))?;
    let anchor_position = u32::try_from(target_pos)
        .map_err(|err| RuntimeError::Internal(format!("Anchor position overflowed u32: {err}")))?;
    let remaining_tokens = prompt_tokens
        .get(target_pos..)
        .map_or_else(Vec::new, <[u32]>::to_vec);
    Ok(PregenAnchorResumeOutcome {
        reuse_outcome: ReuseOutcome::AnchorRestore { anchor_position },
        reused_tokens: anchor_position,
        remaining_tokens,
        restored_logits: Some(restored_logits),
    })
}
