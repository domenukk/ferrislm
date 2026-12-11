#![forbid(unsafe_code)]
//! Portable `.flmstate` archive format (`FlmStateExportBundle`, `FORMAT_VERSION = 1`).
//!
//! Implements 6-domain OS-agnostic persistence parity (`L73.E.2`), `n`-day trajectory windowing (`L73.F.1`),
//! and cross-device state import & mid-stream/cron resume (`L73.F.2`).

use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
};

use flm_agent::{
    AsyncTaskId, DurableAsyncTaskRecord, DurableGenerationCheckpoint, DurableLedgerSnapshot,
    DurableLedgerStore, DurableTimerRecord, PermissionGrantRecord, PermissionGrantScope,
    goal_persistence::PersistedGoalRecord,
};
use flm_config::FlmConfig;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    app::ChatApp,
    app_snapshot::AppStateSnapshot,
    error::ChatError,
    events::ChatEventRecord,
    hex::encode_lower,
    host_callback_store::HostCallbackConversationStore,
    ledger_store::{OpfsIndexedDbLedgerStore, RedbDurableLedgerStore},
    permission_store::RedbPermissionGrantStore,
    redb_store::{RedbTrajectoryStore, SECS_PER_DAY},
    scripts::ScheduledScriptRecord,
    session_state::SessionState,
    store::ConversationStore,
    tree::ConversationTree,
    types::{AttachmentRef, ConversationId, current_timestamp_secs},
};

/// Magic header prefix of every `.flmstate` portable archive (`L73.F.1`).
pub const FLMSTATE_MAGIC: &[u8; 8] = b"FLMSTATE";

/// Format version of unencrypted `.flmstate` archives (`L73.F.1`, permitted only when `includes_secrets == false`).
pub const FLMSTATE_FORMAT_VERSION: u32 = 1;

/// Format version of `StorageKey`-encrypted `.flmstate` archives (`SEC-05`, `B-02`).
pub const FLMSTATE_ENCRYPTED_KEY_FORMAT_VERSION: u32 = 2;

/// Format version of passphrase-derived (`PBKDF2-HMAC-SHA256`) encrypted `.flmstate` archives (`SEC-05`, `B-02`).
pub const FLMSTATE_ENCRYPTED_PASSPHRASE_FORMAT_VERSION: u32 = 3;

/// Byte length of the binary `.flmstate` outer frame header (`magic[8] + version[4] + uncompressed_len[8] + sha256[32]`).
pub const FLMSTATE_HEADER_LEN: usize = 8 + 4 + 8 + 32;

/// Maximum decompressed `.flmstate` payload size (`64 MiB`) to guard against RLE decompression bombs.
pub const MAX_DECOMPRESSED_BUNDLE_BYTES: usize = 64 * 1024 * 1024;

/// Export options controlling trajectory history windowing, attachments, `BoxVfs`, and secret redaction (`L73.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateExportOptions {
    /// Optional rolling window in days (`Some(1)`, `Some(7)`, `Some(30)`, `Some(0)` for config/tasks only, or `None` for all history).
    pub trajectory_days: Option<u32>,
    /// Whether to include content-addressed media attachment blobs in the bundle.
    pub include_attachments: bool,
    /// Whether to include `BoxVfs` virtual workspace files in the bundle.
    pub include_box_vfs_workspace: bool,
    /// Whether to include raw inline secrets (`false` by default to prevent accidental credential leakage).
    pub include_secrets: bool,
}

impl Default for StateExportOptions {
    fn default() -> Self {
        Self {
            trajectory_days: None,
            include_attachments: true,
            include_box_vfs_workspace: true,
            include_secrets: false,
        }
    }
}

/// Cross-device conflict resolution policy when importing a `.flmstate` bundle (`L73.F.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StateImportPolicy {
    /// Replace existing state across all 6 persistence domains with the imported bundle.
    ReplaceAll,
    /// CRDT-like merge retaining the newer record for each conversation, timer, task, grant, and `[ext]` key.
    #[default]
    MergeKeepNewer,
}

/// Exported attachment blob pairing metadata with content bytes (`L73.E.2`, `L73.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedAttachmentBlob {
    /// Attachment reference metadata.
    pub metadata: AttachmentRef,
    /// Raw attachment content bytes.
    pub bytes: Vec<u8>,
}

/// Per-section SHA-256 integrity manifest embedded inside `.flmstate` (`L73.F.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateBundleManifest {
    /// Archive format version (`1`, `2`, or `3`).
    pub format_version: u32,
    /// Export timestamp in Unix milliseconds.
    pub exported_at_unix_ms: u64,
    /// Source workspace root path (used for cross-platform path normalization on import).
    pub source_workspace_root: String,
    /// Per-domain SHA-256 hex digests (`config`, `trajectories`, `timers`, `tasks`, `grants`, `session`).
    pub section_digests: BTreeMap<String, String>,
    /// Whether unredacted inline secrets were included in this export (`SEC-05`, `B-02`).
    #[serde(default)]
    pub includes_secrets: bool,
}

/// Portable 6-domain state bundle (`L73.E.2`, `L73.F.1`, `L73.F.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlmStateExportBundle {
    /// Integrity manifest with format version and per-domain SHA-256 digests.
    pub manifest: StateBundleManifest,
    /// Domain 1: `FlmConfig` (`agent.toml` + `[ext]` + `mcp.json`).
    pub config: FlmConfig,
    /// Domain 2a: `ConversationTree` trajectories (filtered by `trajectory_days`).
    pub conversations: Vec<ConversationTree>,
    /// Domain 2b: Per-conversation `ChatEventRecord` logs.
    pub events: BTreeMap<ConversationId, Vec<ChatEventRecord>>,
    /// Domain 2c: Content-addressed media attachments.
    pub attachments: BTreeMap<String, ExportedAttachmentBlob>,
    /// Domain 3a: Durable scheduled timers (`TABLE_SCHEDULED_TIMERS`).
    pub scheduled_timers: BTreeMap<String, DurableTimerRecord>,
    /// Domain 3b: Durable scheduled Python/shell scripts (`TABLE_SCHEDULED_SCRIPTS`).
    pub scheduled_scripts: BTreeMap<String, ScheduledScriptRecord>,
    /// Domain 4a: Durable async background tasks (`TABLE_ASYNC_TASKS`).
    pub async_tasks: BTreeMap<AsyncTaskId, DurableAsyncTaskRecord>,
    /// Domain 4b: Conversation goal summaries (`GoalSummaries`).
    pub goal_summaries: BTreeMap<String, PersistedGoalRecord>,
    /// Domain 5: Durable permission grant records (`TABLE_PERMISSION_GRANTS`).
    pub permission_grants: Vec<PermissionGrantRecord>,
    /// Domain 6a: UI & session state (`TABLE_SESSION_STATE`).
    pub session_state: SessionState,
    /// Domain 6b: Application state snapshot (`TABLE_APP_STATE_SNAPSHOT`).
    pub app_state_snapshot: Option<AppStateSnapshot>,
    /// Domain 6c: Active workspace `cwd` and `BoxVfs` workspace files.
    pub workspace_cwd: String,
    /// Domain 6d: `BoxVfs` workspace file map (`relative_path -> bytes`).
    pub box_vfs_files: BTreeMap<String, Vec<u8>>,
    /// Domain 6d-dirs: Empty `BoxVfs` / workspace directory paths (`relative_path`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub box_vfs_dirs: Vec<String>,
    /// Domain 6e: Active mid-stream `DurableGenerationCheckpoint` records (`TABLE_CHECKPOINTS`).
    pub generation_checkpoints: Vec<DurableGenerationCheckpoint>,
    /// Domain 6f: Pending interactive tool approvals (`TABLE_PENDING_APPROVALS`).
    #[serde(default)]
    pub pending_approvals: Vec<crate::durable_control::PendingApprovalRecord>,
    /// Domain 6g: Durable queued turn entries (`TABLE_TURN_QUEUE`).
    #[serde(default)]
    pub turn_queue: Vec<crate::durable_control::QueuedTurnRecord>,
    /// Domain 6h: Per-turn deterministic Radix KV cache snapshot identifiers (`L81.J`).
    #[serde(default)]
    pub radix_kv_snapshots: BTreeMap<crate::types::TurnId, crate::session_state::RadixKvSnapshotId>,
    /// Domain 6i: Per-turn pending async tool handles (`L81.J`).
    #[serde(default)]
    pub pending_tool_handles:
        BTreeMap<crate::types::TurnId, Vec<crate::session_state::PendingAsyncToolHandle>>,
}

/// Summary of an imported `.flmstate` bundle (`L73.F.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateImportSummary {
    /// Number of conversations imported or merged.
    pub conversations_imported: usize,
    /// Number of scheduled timers re-armed.
    pub timers_rearmed: usize,
    /// Number of scheduled scripts restored.
    pub scripts_restored: usize,
    /// Number of async tasks restored.
    pub async_tasks_restored: usize,
    /// Number of permission grants loaded into `Policy`.
    pub permission_grants_loaded: usize,
    /// Number of mid-stream `DurableGenerationCheckpoint`s staged for autoresume.
    pub checkpoints_resumed: usize,
    /// Normalized target workspace root on the destination device.
    pub normalized_workspace_root: String,
}

fn sha256_hex_of_json<T: Serialize>(value: &T) -> Result<String, ChatError> {
    let canonical = serde_json::to_value(value)?;
    let bytes = serde_json::to_vec(&canonical)?;
    let digest = Sha256::digest(&bytes);
    Ok(encode_lower(&digest))
}

fn compute_section_digests(
    bundle: &FlmStateExportBundle,
) -> Result<BTreeMap<String, String>, ChatError> {
    let mut map = BTreeMap::new();
    let config_digest = sha256_hex_of_json(&bundle.config)?;
    map.insert("config".to_owned(), config_digest);
    let trajectories_digest =
        sha256_hex_of_json(&(&bundle.conversations, &bundle.events, &bundle.attachments))?;
    map.insert("trajectories".to_owned(), trajectories_digest);
    let timers_digest = sha256_hex_of_json(&(&bundle.scheduled_timers, &bundle.scheduled_scripts))?;
    map.insert("timers".to_owned(), timers_digest);
    let tasks_digest = sha256_hex_of_json(&(
        &bundle.async_tasks,
        &bundle.goal_summaries,
        &bundle.pending_tool_handles,
    ))?;
    map.insert("tasks".to_owned(), tasks_digest);
    let grants_digest =
        sha256_hex_of_json(&(&bundle.permission_grants, &bundle.pending_approvals))?;
    map.insert("grants".to_owned(), grants_digest);
    let session_digest = sha256_hex_of_json(&(
        &bundle.session_state,
        &bundle.app_state_snapshot,
        &bundle.workspace_cwd,
        &bundle.box_vfs_files,
        &bundle.generation_checkpoints,
        &bundle.turn_queue,
        &bundle.radix_kv_snapshots,
    ))?;
    map.insert("session".to_owned(), session_digest);
    if !bundle.box_vfs_dirs.is_empty() {
        let dirs_digest = sha256_hex_of_json(&bundle.box_vfs_dirs)?;
        map.insert("workspace_dirs".to_owned(), dirs_digest);
    }
    Ok(map)
}

/// Deterministic RLE/LZ byte compressor for `.flmstate` binary envelopes (`L73.F.1`).
#[must_use]
pub fn compress_flmstate_payload(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        let Some(&b) = input.get(i) else {
            break;
        };
        let mut run = 1usize;
        while i + run < input.len() && input.get(i + run) == Some(&b) && run < 255 {
            run += 1;
        }
        if run >= 4 || b == 0xFF {
            out.push(0xFF);
            out.push(u8::try_from(run).unwrap_or(255));
            out.push(b);
            i += run;
        } else {
            out.push(b);
            i += 1;
        }
    }
    out
}

fn compress_payload(input: &[u8]) -> Vec<u8> {
    compress_flmstate_payload(input)
}

fn decompress_payload(input: &[u8], expected_len: usize) -> Result<Vec<u8>, ChatError> {
    if expected_len > MAX_DECOMPRESSED_BUNDLE_BYTES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "corrupted .flmstate payload length {expected_len} exceeds maximum {MAX_DECOMPRESSED_BUNDLE_BYTES} bytes"
            ),
        });
    }
    let mut out = Vec::with_capacity(expected_len.min(MAX_DECOMPRESSED_BUNDLE_BYTES));
    let mut i = 0;
    while i < input.len() {
        let Some(&current) = input.get(i) else {
            break;
        };
        if current == 0xFF {
            let Some(&count_byte) = input.get(i + 1) else {
                return Err(ChatError::InvalidArgument {
                    reason: "corrupted .flmstate compressed stream (truncated RLE token)"
                        .to_owned(),
                });
            };
            let Some(&byte) = input.get(i + 2) else {
                return Err(ChatError::InvalidArgument {
                    reason: "corrupted .flmstate compressed stream (truncated RLE token)"
                        .to_owned(),
                });
            };
            let count = usize::from(count_byte);
            if out.len().saturating_add(count) > MAX_DECOMPRESSED_BUNDLE_BYTES {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "decompressed .flmstate payload exceeds maximum {MAX_DECOMPRESSED_BUNDLE_BYTES} bytes"
                    ),
                });
            }
            out.extend(std::iter::repeat_n(byte, count));
            i += 3;
        } else {
            if out.len().saturating_add(1) > MAX_DECOMPRESSED_BUNDLE_BYTES {
                return Err(ChatError::InvalidArgument {
                    reason: format!(
                        "decompressed .flmstate payload exceeds maximum {MAX_DECOMPRESSED_BUNDLE_BYTES} bytes"
                    ),
                });
            }
            out.push(current);
            i += 1;
        }
    }
    if out.len() != expected_len {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "corrupted .flmstate payload length: expected {expected_len} bytes, got {} bytes",
                out.len()
            ),
        });
    }
    Ok(out)
}

fn frame_flmstate_archive(version: u32, uncompressed_len: usize, payload: &[u8]) -> Vec<u8> {
    let payload_sha256 = Sha256::digest(payload);
    let len_u64 = match u64::try_from(uncompressed_len).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let mut archive = Vec::with_capacity(FLMSTATE_HEADER_LEN + payload.len());
    archive.extend_from_slice(FLMSTATE_MAGIC);
    archive.extend_from_slice(&version.to_le_bytes());
    archive.extend_from_slice(&len_u64.to_le_bytes());
    archive.extend_from_slice(&payload_sha256);
    archive.extend_from_slice(payload);
    archive
}

fn parse_and_verify_flmstate_header(bytes: &[u8]) -> Result<(u32, usize, &[u8]), ChatError> {
    if bytes.len() < FLMSTATE_HEADER_LEN {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: buffer shorter than header".to_owned(),
        });
    }
    let Some(magic) = bytes.get(0..8) else {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: buffer shorter than header".to_owned(),
        });
    };
    if magic != FLMSTATE_MAGIC {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: bad magic header".to_owned(),
        });
    }
    let Some(ver_bytes) = bytes.get(8..12) else {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: missing version".to_owned(),
        });
    };
    let mut ver_arr = [0u8; 4];
    ver_arr.copy_from_slice(ver_bytes);
    let version = u32::from_le_bytes(ver_arr);

    let Some(len_bytes) = bytes.get(12..20) else {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: missing length".to_owned(),
        });
    };
    let mut len_arr = [0u8; 8];
    len_arr.copy_from_slice(len_bytes);
    let uncompressed_len = usize::try_from(u64::from_le_bytes(len_arr)).map_err(|_unused| {
        ChatError::InvalidArgument {
            reason: "invalid .flmstate uncompressed length".to_owned(),
        }
    })?;
    let Some(expected_sha256) = bytes.get(20..52) else {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: missing expected sha256".to_owned(),
        });
    };
    let Some(payload) = bytes.get(52..) else {
        return Err(ChatError::InvalidArgument {
            reason: "invalid .flmstate archive: missing compressed payload".to_owned(),
        });
    };
    let actual_sha256 = Sha256::digest(payload);
    if actual_sha256.as_slice() != expected_sha256 {
        return Err(ChatError::InvalidArgument {
            reason: "SHA-256 integrity verification failed for .flmstate payload".to_owned(),
        });
    }
    Ok((version, uncompressed_len, payload))
}

fn decode_and_verify_bundle_manifest(
    compressed: &[u8],
    uncompressed_len: usize,
    encrypted: bool,
) -> Result<FlmStateExportBundle, ChatError> {
    let json_bytes = decompress_payload(compressed, uncompressed_len)?;
    let bundle: FlmStateExportBundle =
        serde_json::from_slice(&json_bytes).map_err(|err| ChatError::InvalidArgument {
            reason: format!("invalid .flmstate JSON document: {err}"),
        })?;
    if !encrypted && bundle.manifest.includes_secrets {
        return Err(ChatError::InvalidArgument {
            reason: "refusing unencrypted .flmstate archive claiming includes_secrets=true"
                .to_owned(),
        });
    }
    let recomputed = compute_section_digests(&bundle)?;
    if bundle.manifest.section_digests.is_empty()
        || bundle.manifest.section_digests.len() != recomputed.len()
    {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "invalid .flmstate manifest: expected {} section digests, got {}",
                recomputed.len(),
                bundle.manifest.section_digests.len()
            ),
        });
    }
    for (section, actual_hex) in &recomputed {
        let Some(expected_hex) = bundle.manifest.section_digests.get(section) else {
            return Err(ChatError::InvalidArgument {
                reason: format!("missing required manifest section '{section}' in .flmstate"),
            });
        };
        if actual_hex != expected_hex {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "SHA-256 manifest tamper detected in section '{section}': expected {expected_hex}, got {actual_hex}"
                ),
            });
        }
    }
    Ok(bundle)
}

impl FlmStateExportBundle {
    fn prepare_compressed_payload(
        &self,
        format_version: u32,
    ) -> Result<(usize, Vec<u8>), ChatError> {
        let mut normalized = self.clone();
        normalized.manifest.format_version = format_version;
        normalized.manifest.section_digests = compute_section_digests(&normalized)?;
        let json_bytes = serde_json::to_vec(&normalized)?;
        let compressed = compress_payload(&json_bytes);
        Ok((json_bytes.len(), compressed))
    }

    /// Serializes this [`FlmStateExportBundle`] into an unencrypted binary `.flmstate` archive with
    /// `FORMAT_VERSION = 1` and a 32-byte SHA-256 integrity header (`L73.F.1`).
    ///
    /// Refuses bundles where `manifest.includes_secrets == true` (`B-02`); callers exporting secrets
    /// must supply a [`crate::encryption::StorageKey`] or passphrase.
    ///
    /// # Errors
    /// Returns [`ChatError`] if `includes_secrets` is set without encryption or serialization fails.
    pub fn to_flmstate_bytes(&self) -> Result<Vec<u8>, ChatError> {
        if self.manifest.includes_secrets {
            return Err(ChatError::InvalidArgument {
                reason: "refusing to serialize unencrypted .flmstate archive when include_secrets=true; supply a StorageKey or passphrase".to_owned(),
            });
        }
        let (uncompressed_len, compressed) =
            self.prepare_compressed_payload(FLMSTATE_FORMAT_VERSION)?;
        Ok(frame_flmstate_archive(
            FLMSTATE_FORMAT_VERSION,
            uncompressed_len,
            &compressed,
        ))
    }

    /// Serializes and encrypts this [`FlmStateExportBundle`] using `key` via [`crate::encryption::EncryptionCipher`] (`B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if serialization or AEAD encryption fails.
    pub fn to_encrypted_flmstate_bytes(
        &self,
        key: &crate::encryption::StorageKey,
    ) -> Result<Vec<u8>, ChatError> {
        let (uncompressed_len, compressed) =
            self.prepare_compressed_payload(FLMSTATE_ENCRYPTED_KEY_FORMAT_VERSION)?;
        let cipher = crate::encryption::EncryptionCipher::new(key.clone());
        let encrypted_envelope = cipher.encrypt(&compressed)?;
        Ok(frame_flmstate_archive(
            FLMSTATE_ENCRYPTED_KEY_FORMAT_VERSION,
            uncompressed_len,
            &encrypted_envelope,
        ))
    }

    /// Serializes and encrypts this [`FlmStateExportBundle`] using a human `passphrase` derived via
    /// PBKDF2-HMAC-SHA256 + HKDF-SHA256 + AES-256-GCM (`B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if `passphrase` is empty, CSPRNG fails, or encryption fails.
    pub fn to_flmstate_bytes_with_passphrase(
        &self,
        passphrase: &str,
    ) -> Result<Vec<u8>, ChatError> {
        let pbkdf2_salt = crate::encryption::generate_random_salt()?;
        let key = crate::encryption::StorageKey::derive_from_passphrase(passphrase, &pbkdf2_salt)?;
        let (uncompressed_len, compressed) =
            self.prepare_compressed_payload(FLMSTATE_ENCRYPTED_PASSPHRASE_FORMAT_VERSION)?;
        let cipher = crate::encryption::EncryptionCipher::new(key);
        let encrypted_envelope = cipher.encrypt(&compressed)?;
        let mut payload =
            Vec::with_capacity(crate::encryption::SALT_LEN_BYTES + encrypted_envelope.len());
        payload.extend_from_slice(&pbkdf2_salt);
        payload.extend_from_slice(&encrypted_envelope);
        Ok(frame_flmstate_archive(
            FLMSTATE_ENCRYPTED_PASSPHRASE_FORMAT_VERSION,
            uncompressed_len,
            &payload,
        ))
    }

    /// Decodes and verifies a binary `.flmstate` archive (`FORMAT_VERSION = 1`), checking the magic header,
    /// `FORMAT_VERSION`, outer SHA-256 payload digest, and every per-domain SHA-256 manifest entry (`L73.F.1`).
    ///
    /// # Errors
    /// Returns [`ChatError::DecryptionFailed`] if the archive is encrypted (`version` 2 or 3), or
    /// [`ChatError::InvalidArgument`] if the header, version, or any SHA-256 digest is tampered with.
    pub fn from_flmstate_bytes(bytes: &[u8]) -> Result<Self, ChatError> {
        Self::from_flmstate_bytes_with_optional_key(bytes, None)
    }

    /// Decodes a `.flmstate` archive using `key` when the archive is encrypted with `FORMAT_VERSION = 2`.
    ///
    /// # Errors
    /// Returns [`ChatError`] on missing/wrong decryption key or SHA-256 integrity failure.
    pub fn from_flmstate_bytes_with_optional_key(
        bytes: &[u8],
        key: Option<&crate::encryption::StorageKey>,
    ) -> Result<Self, ChatError> {
        if !bytes.starts_with(FLMSTATE_MAGIC) && web_json_bridge::looks_like_web_json_bundle(bytes)
        {
            // SEC-05: plaintext flmstate-web-v1 JSON is never AEAD-encrypted, so never allow
            // unencrypted secrets regardless of whether the local store has a StorageKey.
            return web_json_bridge::decode_web_json_state_bundle(bytes, false);
        }
        let (version, uncompressed_len, payload) = parse_and_verify_flmstate_header(bytes)?;
        match version {
            FLMSTATE_FORMAT_VERSION => {
                decode_and_verify_bundle_manifest(payload, uncompressed_len, false)
            }
            FLMSTATE_ENCRYPTED_KEY_FORMAT_VERSION => {
                let Some(storage_key) = key else {
                    return Err(ChatError::DecryptionFailed {
                        details: "encrypted .flmstate archive requires a StorageKey".to_owned(),
                    });
                };
                let cipher = crate::encryption::EncryptionCipher::new(storage_key.clone());
                let compressed = cipher.decrypt(payload)?;
                decode_and_verify_bundle_manifest(&compressed, uncompressed_len, true)
            }
            FLMSTATE_ENCRYPTED_PASSPHRASE_FORMAT_VERSION => Err(ChatError::DecryptionFailed {
                details: "passphrase-encrypted .flmstate archive requires passphrase decryption"
                    .to_owned(),
            }),
            other => Err(ChatError::InvalidArgument {
                reason: format!(
                    "unsupported .flmstate format_version {other} (expected {FLMSTATE_FORMAT_VERSION})"
                ),
            }),
        }
    }

    /// Decodes and verifies a `StorageKey`-encrypted `.flmstate` archive (`FORMAT_VERSION = 2`, `B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError::DecryptionFailed`] on wrong key/tampered AEAD tag, or [`ChatError::InvalidArgument`]
    /// if the archive is not encrypted or manifest digests fail.
    pub fn from_encrypted_flmstate_bytes(
        bytes: &[u8],
        key: &crate::encryption::StorageKey,
    ) -> Result<Self, ChatError> {
        let (version, uncompressed_len, payload) = parse_and_verify_flmstate_header(bytes)?;
        if version != FLMSTATE_ENCRYPTED_KEY_FORMAT_VERSION {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "expected encrypted .flmstate format_version {FLMSTATE_ENCRYPTED_KEY_FORMAT_VERSION}, got {version}"
                ),
            });
        }
        let cipher = crate::encryption::EncryptionCipher::new(key.clone());
        let compressed = cipher.decrypt(payload)?;
        decode_and_verify_bundle_manifest(&compressed, uncompressed_len, true)
    }

    /// Decodes and verifies a passphrase-encrypted `.flmstate` archive (`FORMAT_VERSION = 3`, `B-02`).
    ///
    /// # Errors
    /// Returns [`ChatError`] on wrong passphrase, tampered ciphertext, or invalid manifest digests.
    pub fn from_flmstate_bytes_with_passphrase(
        bytes: &[u8],
        passphrase: &str,
    ) -> Result<Self, ChatError> {
        let (version, uncompressed_len, payload) = parse_and_verify_flmstate_header(bytes)?;
        if version != FLMSTATE_ENCRYPTED_PASSPHRASE_FORMAT_VERSION {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "expected passphrase-encrypted .flmstate format_version {FLMSTATE_ENCRYPTED_PASSPHRASE_FORMAT_VERSION}, got {version}"
                ),
            });
        }
        let Some(salt_slice) = payload.get(..crate::encryption::SALT_LEN_BYTES) else {
            return Err(ChatError::DecryptionFailed {
                details: "truncated PBKDF2 salt in passphrase-encrypted .flmstate".to_owned(),
            });
        };
        let Some(envelope) = payload.get(crate::encryption::SALT_LEN_BYTES..) else {
            return Err(ChatError::DecryptionFailed {
                details: "missing AEAD envelope in passphrase-encrypted .flmstate".to_owned(),
            });
        };
        let mut pbkdf2_salt = [0u8; crate::encryption::SALT_LEN_BYTES];
        pbkdf2_salt.copy_from_slice(salt_slice);
        let key = crate::encryption::StorageKey::derive_from_passphrase(passphrase, &pbkdf2_salt)?;
        let cipher = crate::encryption::EncryptionCipher::new(key);
        let compressed = cipher.decrypt(envelope)?;
        decode_and_verify_bundle_manifest(&compressed, uncompressed_len, true)
    }

    /// Validates and decodes a `.flmstate` archive, failing closed if payload or section SHA-256
    /// integrity checks fail (`SEC-05`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if the archive is malformed, corrupted, or tampered.
    pub fn salvage_from_flmstate_bytes(bytes: &[u8]) -> Result<Self, ChatError> {
        Self::from_flmstate_bytes(bytes)
    }
}

/// Filters `tree` to keep messages within `[cutoff_secs, now]`, always preserving ancestor chain
/// nodes up to the root so tree integrity is never broken (`L73.F.1`).
#[must_use]
pub fn filter_tree_by_window(
    tree: &ConversationTree,
    cutoff_secs: u64,
) -> Option<ConversationTree> {
    if tree.updated_at < cutoff_secs {
        return None;
    }
    if tree.nodes.is_empty() {
        return Some(tree.clone());
    }
    let mut keep_ids = HashSet::new();
    for (node_id, node) in &tree.nodes {
        if node.created_at >= cutoff_secs || node.parent.is_none() {
            keep_ids.insert(node_id.clone());
            let mut cursor = node.parent.clone();
            while let Some(pid) = cursor {
                if !keep_ids.insert(pid.clone()) {
                    break;
                }
                cursor = tree
                    .nodes
                    .get(&pid)
                    .and_then(|parent| parent.parent.clone());
            }
        }
    }
    if keep_ids.is_empty() {
        return None;
    }
    let mut filtered = tree.clone();
    filtered.nodes.retain(|id, _| keep_ids.contains(id));
    for node in filtered.nodes.values_mut() {
        node.children.retain(|child_id| keep_ids.contains(child_id));
    }
    if let Some(ref cur) = filtered.cursor
        && !filtered.nodes.contains_key(cur)
    {
        filtered.cursor = filtered
            .nodes
            .values()
            .max_by(|a, b| {
                a.created_at
                    .cmp(&b.created_at)
                    .then_with(|| a.id.0.cmp(&b.id.0))
            })
            .map(|n| n.id.clone())
            .or_else(|| filtered.root.clone());
    }
    Some(filtered)
}

fn join_normal_components(target_root: &Path, candidate: &Path) -> PathBuf {
    let mut out = target_root.to_path_buf();
    for comp in candidate.components() {
        if let std::path::Component::Normal(seg) = comp {
            out.push(seg);
        }
    }
    out
}

/// Normalizes a source path from `source_root` onto `target_root` (`L73.F.2`), stripping any `..` segments.
#[must_use]
pub fn normalize_cross_device_path(
    raw_path: &Path,
    source_root: &str,
    target_root: &Path,
) -> PathBuf {
    if !source_root.is_empty()
        && let Ok(stripped) = raw_path.strip_prefix(Path::new(source_root))
    {
        return join_normal_components(target_root, stripped);
    }
    if raw_path.is_relative() {
        return join_normal_components(target_root, raw_path);
    }
    target_root.join(
        raw_path
            .file_name()
            .unwrap_or_else(|| std::ffi::OsStr::new("workspace")),
    )
}

mod portable_handoff;
mod state_bundle_tail;
mod web_json_bridge;
pub use portable_handoff::{
    MAX_EXPORTED_BOX_VFS_FILE_BYTES, MAX_EXPORTED_BOX_VFS_FILES, MAX_EXPORTED_BOX_VFS_TOTAL_BYTES,
    validate_clean_box_vfs_relative_path,
};
pub use state_bundle_tail::import_state_bundle_to_web_or_mobile_target;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decompress_payload_enforces_max_decompressed_bundle_bytes() {
        // Build an RLE stream whose expanded length exceeds MAX_DECOMPRESSED_BUNDLE_BYTES:
        // Each [0xFF, 255, b'A'] expands to 255 bytes; (MAX_DECOMPRESSED_BUNDLE_BYTES / 255) + 2 chunks exceed the cap.
        let repeat_chunks = MAX_DECOMPRESSED_BUNDLE_BYTES.div_ceil(255) + 2;
        let mut rle_bomb = Vec::with_capacity(repeat_chunks * 3);
        for _ in 0..repeat_chunks {
            rle_bomb.extend_from_slice(&[0xFF, 255, b'A']);
        }

        let res = decompress_payload(&rle_bomb, MAX_DECOMPRESSED_BUNDLE_BYTES);
        assert!(
            matches!(res, Err(ChatError::InvalidArgument { .. })),
            "RLE bomb exceeding MAX_DECOMPRESSED_BUNDLE_BYTES must be rejected"
        );

        let over_expected = decompress_payload(b"x", MAX_DECOMPRESSED_BUNDLE_BYTES + 1);
        assert!(matches!(
            over_expected,
            Err(ChatError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn test_normalize_cross_device_path_strips_parent_dir_segments() {
        let target_root = Path::new("/data/target_ws");
        let remapped_rel =
            normalize_cross_device_path(Path::new("../../etc/passwd"), "/old/src_ws", target_root);
        assert_eq!(remapped_rel, PathBuf::from("/data/target_ws/etc/passwd"));
        assert!(remapped_rel.starts_with(target_root));

        let remapped_prefixed = normalize_cross_device_path(
            Path::new("/old/src_ws/../../secret/key"),
            "/old/src_ws",
            target_root,
        );
        assert_eq!(
            remapped_prefixed,
            PathBuf::from("/data/target_ws/secret/key")
        );
        assert!(remapped_prefixed.starts_with(target_root));
    }
}
