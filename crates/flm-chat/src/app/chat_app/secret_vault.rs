#![forbid(unsafe_code)]
//! Authenticated `AES-256-GCM` OS keystore vault (`[S-01]`) and typed `SecretResolver` hook
//! shared across `ChatApp` and `flm-ffi` (`Wave R3`).

use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_config::model_tiers::{
    ENV_REF_PREFIX, KEYCHAIN_REF_PREFIX, KEYSTORE_VAULT_FILE_NAME, SecretLookupFn,
    VAULT_REF_PREFIX, is_valid_env_var_name,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    app::ChatApp,
    encryption::{EncryptionCipher, STORAGE_KEY_BYTES, StorageKey},
    error::ChatError,
};

/// Schema format version for the authenticated OS keystore vault (`[S-01]`).
pub const VAULT_SCHEMA_VERSION: u32 = 2;

/// Domain separation prefix for per-`wire_key` vault AEAD subkeys (`[S-01]`).
pub const VAULT_ENTRY_DOMAIN: &[u8] = b"flm-ffi-vault-entry-key-v2:";

/// Domain separation prefix for outer container AEAD encryption (`[S-01]`).
pub const VAULT_CONTAINER_DOMAIN: &[u8] = b"flm-ffi-vault-container-key-v2";

/// Context label for outer container AEAD subkey derivation (`[S-01]`).
pub const VAULT_CONTAINER_CONTEXT_LABEL: &[u8] = b"container";

/// Diagnostic label for the vault master keyfile (`[S-01]`).
pub const VAULT_KEYFILE_LABEL: &str = "vault master keyfile";

/// Diagnostic label for the vault container file (`[S-01]`).
pub const VAULT_CONTAINER_LABEL: &str = "vault container file";

/// Sidecar master-key filename suffix (`0o600` permissions).
pub const VAULT_KEYFILE_SUFFIX: &str = ".key";

/// Atomic temporary write filename suffix for `keystore_vault.enc`.
pub const VAULT_TEMP_SUFFIX: &str = ".tmp";

/// POSIX `0600` (`rw-------`) owner-only file permission mode for keystore vault files.
pub const VAULT_OWNER_READ_WRITE_MODE: u32 = 0o600;

/// Maximum allowed UTF-8 byte length for a vault `wire_key` identifier.
pub const MAX_VAULT_WIRE_KEY_BYTES: usize = 1_024;

/// Maximum allowed byte size (`16 MiB`) when reading an encrypted vault container file.
pub const MAX_VAULT_FILE_BYTES: u64 = 16 * 1_024 * 1_024;

/// Shared runtime secret resolver hook (`Fn(&str) -> Option<String> + Send + Sync`) registered on [`ChatApp`].
pub type SecretResolver = Arc<SecretLookupFn>;

static VAULT_FILE_OP_MUTEX: Mutex<()> = Mutex::new(());
static NEXT_VAULT_TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn lock_vault_file_ops() -> MutexGuard<'static, ()> {
    VAULT_FILE_OP_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Zeroizes a mutable byte slice using a compiler fence (`[S-01]`).
pub fn wipe_vault_bytes(buf: &mut [u8]) {
    for byte in buf.iter_mut() {
        *byte = 0;
    }
    std::hint::black_box(&mut *buf);
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// Zeroizes a mutable `String`'s backing buffer (`[S-01]`).
pub fn wipe_vault_string(secret: &mut String) {
    let mut bytes = std::mem::take(secret).into_bytes();
    wipe_vault_bytes(&mut bytes);
}

#[cfg(unix)]
const fn unix_o_nofollow_flag() -> i32 {
    flm_common::UNIX_O_NOFOLLOW
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedVaultPayload {
    version: u32,
    entries_hex: BTreeMap<String, String>,
}

fn validate_wire_key(wire_key: &str) -> Result<&str, ChatError> {
    let trimmed = wire_key.trim();
    if trimmed.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "vault wire_key must not be empty".to_owned(),
        });
    }
    if trimmed.len() > MAX_VAULT_WIRE_KEY_BYTES {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "vault wire_key length {} exceeds maximum {MAX_VAULT_WIRE_KEY_BYTES} bytes",
                trimmed.len()
            ),
        });
    }
    Ok(trimmed)
}

fn validate_vault_path(raw_path: &str) -> Result<PathBuf, ChatError> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "vault_path must not be empty".to_owned(),
        });
    }
    if trimmed.contains('\0') {
        return Err(ChatError::InvalidArgument {
            reason: "vault_path must not contain NUL bytes".to_owned(),
        });
    }
    let path = PathBuf::from(trimmed);
    if path
        .components()
        .any(|comp| matches!(comp, Component::ParentDir))
    {
        return Err(ChatError::InvalidArgument {
            reason: "vault_path must not contain parent-directory ('..') traversal components"
                .to_owned(),
        });
    }
    if path.file_name().is_none() {
        return Err(ChatError::InvalidArgument {
            reason: "vault_path must specify a file name".to_owned(),
        });
    }
    Ok(path)
}

fn parse_non_zero_storage_key(raw: &[u8]) -> Result<StorageKey, ChatError> {
    let key = StorageKey::from_slice(raw)?;
    if key.as_bytes().iter().all(|&b| b == 0) {
        return Err(ChatError::InvalidKey {
            details: "all-zero 32-byte storage key is forbidden".to_owned(),
        });
    }
    Ok(key)
}

fn derive_context_subkey(master_key: &StorageKey, domain: &[u8], context: &[u8]) -> StorageKey {
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(master_key.as_bytes());
    let len_u32 = match u32::try_from(context.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    hasher.update(len_u32.to_le_bytes());
    hasher.update(context);
    let digest = hasher.finalize();
    let mut bytes = [0u8; STORAGE_KEY_BYTES];
    bytes.copy_from_slice(&digest);
    let subkey = StorageKey::from_bytes(bytes);
    wipe_vault_bytes(&mut bytes);
    subkey
}

fn ensure_not_symlink_or_hardlink_metadata(
    meta: &std::fs::Metadata,
    path: &Path,
    label: &str,
) -> Result<(), ChatError> {
    let file_type = meta.file_type();
    if file_type.is_symlink() {
        return Err(ChatError::InvalidArgument {
            reason: format!("refusing symlink {label} '{}'", path.display()),
        });
    }
    if !file_type.is_file() {
        return Err(ChatError::InvalidArgument {
            reason: format!("{label} '{}' must be a regular file", path.display()),
        });
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if meta.nlink() != 1 {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "refusing hardlinked {label} '{}' (nlink={})",
                    path.display(),
                    meta.nlink()
                ),
            });
        }
    }
    Ok(())
}

fn ensure_safe_overwrite_destination(target_path: &Path, label: &str) -> Result<(), ChatError> {
    match std::fs::symlink_metadata(target_path) {
        Ok(meta) => ensure_not_symlink_or_hardlink_metadata(&meta, target_path, label),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(ChatError::Io {
            details: format!(
                "failed inspecting {label} metadata '{}': {err}",
                target_path.display()
            ),
        }),
    }
}

fn read_regular_single_link_file_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
    tighten_owner_mode: bool,
) -> Result<Option<Vec<u8>>, ChatError> {
    let pre_meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(ChatError::Io {
                details: format!(
                    "failed inspecting {label} metadata '{}': {err}",
                    path.display()
                ),
            });
        }
    };
    ensure_not_symlink_or_hardlink_metadata(&pre_meta, path, label)?;

    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        open_opts.custom_flags(unix_o_nofollow_flag());
    }

    let file = open_opts
        .open(path)
        .map_err(|err| ChatError::InvalidArgument {
            reason: format!("failed opening {label} '{}': {err}", path.display()),
        })?;

    let fd_meta = file.metadata().map_err(|err| ChatError::Io {
        details: format!(
            "failed querying open descriptor metadata for {label} '{}': {err}",
            path.display()
        ),
    })?;
    ensure_not_symlink_or_hardlink_metadata(&fd_meta, path, label)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if (fd_meta.dev(), fd_meta.ino()) != (pre_meta.dev(), pre_meta.ino()) {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "TOCTOU file replacement detected while opening {label} '{}'",
                    path.display()
                ),
            });
        }
        if tighten_owner_mode {
            use std::os::unix::fs::PermissionsExt as _;
            if let Err(err) =
                file.set_permissions(std::fs::Permissions::from_mode(VAULT_OWNER_READ_WRITE_MODE))
            {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed tightening permissions on existing vault file descriptor"
                );
            }
        }
    }
    #[cfg(not(unix))]
    if tighten_owner_mode {
        tracing::trace!(path = %path.display(), "non-unix permission tightening skipped");
    }

    if fd_meta.len() > max_bytes {
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "{label} '{}' size {} exceeds maximum allowed {max_bytes} bytes",
                path.display(),
                fd_meta.len()
            ),
        });
    }

    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| {
            wipe_vault_bytes(&mut buf);
            ChatError::Io {
                details: format!("failed reading {label} '{}': {err}", path.display()),
            }
        })?;

    if u64::try_from(buf.len()).map_or(true, |len| len > max_bytes) {
        let observed = buf.len();
        wipe_vault_bytes(&mut buf);
        return Err(ChatError::InvalidArgument {
            reason: format!(
                "{label} '{}' read length {observed} exceeds maximum allowed {max_bytes} bytes",
                path.display()
            ),
        });
    }

    Ok(Some(buf))
}

fn cleanup_temp_file(tmp_path: &Path) {
    if let Err(err) = std::fs::remove_file(tmp_path)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            path = %tmp_path.display(),
            error = %err,
            "failed unlinking temporary vault file after error"
        );
    }
}

fn build_unique_temp_path(target_path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = NEXT_VAULT_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut tmp_os = target_path.as_os_str().to_os_string();
    tmp_os.push(format!(".{pid}.{seq}{VAULT_TEMP_SUFFIX}"));
    PathBuf::from(tmp_os)
}

fn write_and_sync_temp_file(tmp_path: &Path, bytes: &[u8]) -> Result<(), ChatError> {
    let mut open_opts = std::fs::OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        open_opts
            .mode(VAULT_OWNER_READ_WRITE_MODE)
            .custom_flags(unix_o_nofollow_flag());
    }

    let mut file = open_opts
        .open(tmp_path)
        .map_err(|err| ChatError::Internal {
            details: format!(
                "failed creating exclusive temporary vault file '{}': {err}",
                tmp_path.display()
            ),
        })?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let perms = std::fs::Permissions::from_mode(VAULT_OWNER_READ_WRITE_MODE);
        if let Err(err) = file.set_permissions(perms) {
            drop(file);
            cleanup_temp_file(tmp_path);
            return Err(ChatError::Internal {
                details: format!(
                    "failed enforcing 0600 permissions on '{}': {err}",
                    tmp_path.display()
                ),
            });
        }
    }

    if let Err(err) = file.write_all(bytes) {
        drop(file);
        cleanup_temp_file(tmp_path);
        return Err(ChatError::Internal {
            details: format!(
                "failed writing vault payload to '{}': {err}",
                tmp_path.display()
            ),
        });
    }
    if let Err(err) = file.sync_all() {
        drop(file);
        cleanup_temp_file(tmp_path);
        return Err(ChatError::Internal {
            details: format!(
                "failed syncing vault payload '{}': {err}",
                tmp_path.display()
            ),
        });
    }
    Ok(())
}

fn write_atomic_owner_only(target_path: &Path, bytes: &[u8], label: &str) -> Result<(), ChatError> {
    if let Some(parent) = target_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|err| ChatError::Internal {
            details: format!(
                "failed creating vault directory '{}': {err}",
                parent.display()
            ),
        })?;
    }
    ensure_safe_overwrite_destination(target_path, label)?;

    let tmp_path = build_unique_temp_path(target_path);
    write_and_sync_temp_file(&tmp_path, bytes)?;

    if let Err(err) = std::fs::rename(&tmp_path, target_path) {
        cleanup_temp_file(&tmp_path);
        return Err(ChatError::Internal {
            details: format!(
                "failed atomically renaming '{}' -> '{}': {err}",
                tmp_path.display(),
                target_path.display()
            ),
        });
    }
    Ok(())
}

fn keyfile_path_for_vault(vault_path: &Path) -> PathBuf {
    let mut os = vault_path.as_os_str().to_os_string();
    os.push(VAULT_KEYFILE_SUFFIX);
    PathBuf::from(os)
}

fn resolve_or_init_master_key(
    vault_path: &Path,
    custom_master_key: Option<&[u8]>,
) -> Result<StorageKey, ChatError> {
    if let Some(raw) = custom_master_key {
        return parse_non_zero_storage_key(raw);
    }
    let key_path = keyfile_path_for_vault(vault_path);
    let max_key_bytes = match u64::try_from(STORAGE_KEY_BYTES).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 32,
    };
    if let Some(mut raw_bytes) =
        read_regular_single_link_file_bounded(&key_path, max_key_bytes, VAULT_KEYFILE_LABEL, true)?
    {
        let parsed = parse_non_zero_storage_key(&raw_bytes);
        wipe_vault_bytes(&mut raw_bytes);
        return parsed;
    }

    let generated = StorageKey::generate()?;
    if generated.as_bytes().iter().all(|&b| b == 0) {
        return Err(ChatError::InvalidKey {
            details: "generated all-zero 32-byte storage key is forbidden".to_owned(),
        });
    }
    write_atomic_owner_only(&key_path, generated.as_bytes(), VAULT_KEYFILE_LABEL)?;
    Ok(generated)
}

fn parse_vault_entries_bytes(
    raw: &[u8],
    master_key: &StorageKey,
) -> Result<BTreeMap<String, Vec<u8>>, ChatError> {
    if raw.is_empty() {
        return Ok(BTreeMap::new());
    }
    let container_key = derive_context_subkey(
        master_key,
        VAULT_CONTAINER_DOMAIN,
        VAULT_CONTAINER_CONTEXT_LABEL,
    );
    let container_cipher = EncryptionCipher::new(container_key);
    let mut decrypted = container_cipher.decrypt(raw)?;
    let parse_res = serde_json::from_slice::<PersistedVaultPayload>(&decrypted);
    wipe_vault_bytes(&mut decrypted);
    let parsed = parse_res.map_err(|err| ChatError::DecryptionFailed {
        details: format!("corrupted decrypted vault JSON payload: {err}"),
    })?;
    if parsed.version != VAULT_SCHEMA_VERSION {
        return Err(ChatError::DecryptionFailed {
            details: format!(
                "unsupported vault schema version {}, expected {VAULT_SCHEMA_VERSION}",
                parsed.version
            ),
        });
    }
    let mut entries = BTreeMap::new();
    for (k, hex_ct) in parsed.entries_hex {
        let bytes = hex::decode(&hex_ct).map_err(|err| ChatError::DecryptionFailed {
            details: format!("corrupted hex entry in vault for key '{k}': {err}"),
        })?;
        entries.insert(k, bytes);
    }
    Ok(entries)
}

fn load_existing_vault_raw(vault_path: &Path) -> Result<Option<Vec<u8>>, ChatError> {
    read_regular_single_link_file_bounded(
        vault_path,
        MAX_VAULT_FILE_BYTES,
        VAULT_CONTAINER_LABEL,
        true,
    )
}

fn save_vault_map(
    vault_path: &Path,
    master_key: &StorageKey,
    entries: &BTreeMap<String, Vec<u8>>,
) -> Result<(), ChatError> {
    let entries_hex = entries
        .iter()
        .map(|(k, v)| (k.clone(), hex::encode(v)))
        .collect();
    let payload = PersistedVaultPayload {
        version: VAULT_SCHEMA_VERSION,
        entries_hex,
    };
    let mut serialized = serde_json::to_vec(&payload).map_err(|err| ChatError::Internal {
        details: format!("failed serializing vault payload: {err}"),
    })?;
    let container_key = derive_context_subkey(
        master_key,
        VAULT_CONTAINER_DOMAIN,
        VAULT_CONTAINER_CONTEXT_LABEL,
    );
    let container_cipher = EncryptionCipher::new(container_key);
    let envelope_res = container_cipher.encrypt(&serialized);
    wipe_vault_bytes(&mut serialized);
    let envelope = envelope_res?;
    write_atomic_owner_only(vault_path, &envelope, VAULT_CONTAINER_LABEL)
}

fn encrypt_entry_bytes(
    master_key: &StorageKey,
    wire_key: &str,
    plaintext: &str,
) -> Result<Vec<u8>, ChatError> {
    let subkey = derive_context_subkey(master_key, VAULT_ENTRY_DOMAIN, wire_key.as_bytes());
    EncryptionCipher::new(subkey).encrypt(plaintext.as_bytes())
}

fn decrypt_entry_bytes(
    master_key: &StorageKey,
    wire_key: &str,
    envelope: &[u8],
) -> Result<String, ChatError> {
    let subkey = derive_context_subkey(master_key, VAULT_ENTRY_DOMAIN, wire_key.as_bytes());
    let mut plain_bytes = EncryptionCipher::new(subkey).decrypt(envelope)?;
    match String::from_utf8(plain_bytes) {
        Ok(s) => Ok(s),
        Err(err) => {
            let utf8_err = err.utf8_error();
            plain_bytes = err.into_bytes();
            wipe_vault_bytes(&mut plain_bytes);
            Err(ChatError::DecryptionFailed {
                details: format!(
                    "decrypted vault entry for '{wire_key}' is not valid UTF-8: {utf8_err}"
                ),
            })
        }
    }
}

/// Encrypts `plaintext` into an authenticated `E0ENC` `AES-256-GCM` envelope bound to `wire_key` (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `master_key` or `wire_key` is invalid or encryption fails.
pub fn keystore_vault_encrypt_secret(
    mut master_key: Vec<u8>,
    wire_key: &str,
    mut plaintext: String,
) -> Result<Vec<u8>, ChatError> {
    let key_res = parse_non_zero_storage_key(&master_key);
    wipe_vault_bytes(&mut master_key);
    let key = match key_res {
        Ok(k) => k,
        Err(err) => {
            wipe_vault_string(&mut plaintext);
            return Err(err);
        }
    };
    let res = validate_wire_key(wire_key)
        .and_then(|valid_wire_key| encrypt_entry_bytes(&key, valid_wire_key, &plaintext));
    wipe_vault_string(&mut plaintext);
    res
}

/// Decrypts an authenticated `E0ENC` `AES-256-GCM` envelope bound to `wire_key` (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `master_key`, `wire_key`, or `envelope` authentication fails.
pub fn keystore_vault_decrypt_secret(
    mut master_key: Vec<u8>,
    wire_key: &str,
    envelope: &[u8],
) -> Result<String, ChatError> {
    let key_res = parse_non_zero_storage_key(&master_key);
    wipe_vault_bytes(&mut master_key);
    let key = key_res?;
    let valid_wire_key = validate_wire_key(wire_key)?;
    decrypt_entry_bytes(&key, valid_wire_key, envelope)
}

/// Encrypts and atomically persists `secret` under `wire_key` in `vault_path` (`0o600`) (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if validation, authentication, or atomic file persistence fails.
pub fn keystore_vault_write_secret(
    vault_path: &str,
    wire_key: &str,
    mut secret: String,
    mut custom_master_key: Option<Vec<u8>>,
) -> Result<(), ChatError> {
    let op_guard = lock_vault_file_ops();
    let outcome = (|| {
        let path = validate_vault_path(vault_path)?;
        let valid_wire_key = validate_wire_key(wire_key)?.to_owned();
        ensure_safe_overwrite_destination(&path, VAULT_CONTAINER_LABEL)?;
        let master_key = resolve_or_init_master_key(&path, custom_master_key.as_deref())?;
        let existing_raw = load_existing_vault_raw(&path)?;
        let mut map = match existing_raw {
            Some(raw) => parse_vault_entries_bytes(&raw, &master_key)?,
            None => BTreeMap::new(),
        };
        let encrypted = encrypt_entry_bytes(&master_key, &valid_wire_key, &secret)?;
        map.insert(valid_wire_key, encrypted);
        save_vault_map(&path, &master_key, &map)
    })();
    wipe_vault_string(&mut secret);
    if let Some(ref mut key_vec) = custom_master_key {
        wipe_vault_bytes(key_vec);
    }
    drop(op_guard);
    outcome
}

/// Reads and authenticates `wire_key` from `vault_path`, returning `Ok(None)` when absent (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `vault_path` or `wire_key` is invalid or authentication fails.
pub fn keystore_vault_read_secret(
    vault_path: &str,
    wire_key: &str,
    mut custom_master_key: Option<Vec<u8>>,
) -> Result<Option<String>, ChatError> {
    let op_guard = lock_vault_file_ops();
    let outcome = (|| {
        let path = validate_vault_path(vault_path)?;
        let valid_wire_key = validate_wire_key(wire_key)?;
        let Some(raw) = load_existing_vault_raw(&path)? else {
            if custom_master_key.is_none() {
                let key_path = keyfile_path_for_vault(&path);
                ensure_safe_overwrite_destination(&key_path, VAULT_KEYFILE_LABEL)?;
            }
            return Ok(None);
        };
        let master_key = resolve_or_init_master_key(&path, custom_master_key.as_deref())?;
        let map = parse_vault_entries_bytes(&raw, &master_key)?;
        let Some(envelope) = map.get(valid_wire_key) else {
            return Ok(None);
        };
        let plain = decrypt_entry_bytes(&master_key, valid_wire_key, envelope)?;
        Ok(Some(plain))
    })();
    if let Some(ref mut key_vec) = custom_master_key {
        wipe_vault_bytes(key_vec);
    }
    drop(op_guard);
    outcome
}

/// Deletes `wire_key` from `vault_path`, returning `Ok(true)` if an entry was removed (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if validation, authentication, or saving fails.
pub fn keystore_vault_delete_secret(
    vault_path: &str,
    wire_key: &str,
    mut custom_master_key: Option<Vec<u8>>,
) -> Result<bool, ChatError> {
    let op_guard = lock_vault_file_ops();
    let outcome = (|| {
        let path = validate_vault_path(vault_path)?;
        let valid_wire_key = validate_wire_key(wire_key)?;
        let Some(raw) = load_existing_vault_raw(&path)? else {
            if custom_master_key.is_none() {
                let key_path = keyfile_path_for_vault(&path);
                ensure_safe_overwrite_destination(&key_path, VAULT_KEYFILE_LABEL)?;
            }
            return Ok(false);
        };
        let master_key = resolve_or_init_master_key(&path, custom_master_key.as_deref())?;
        let mut map = parse_vault_entries_bytes(&raw, &master_key)?;
        let removed = map.remove(valid_wire_key).is_some();
        if removed {
            save_vault_map(&path, &master_key, &map)?;
        }
        Ok(removed)
    })();
    if let Some(ref mut key_vec) = custom_master_key {
        wipe_vault_bytes(key_vec);
    }
    drop(op_guard);
    outcome
}

/// Lists raw authenticated `E0ENC` `(wire_key, ciphertext)` pairs stored in `vault_path` (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `vault_path` is invalid or container authentication fails.
pub fn keystore_vault_list_ciphertexts(
    vault_path: &str,
    mut custom_master_key: Option<Vec<u8>>,
) -> Result<Vec<(String, Vec<u8>)>, ChatError> {
    let op_guard = lock_vault_file_ops();
    let outcome = (|| {
        let path = validate_vault_path(vault_path)?;
        let Some(raw) = load_existing_vault_raw(&path)? else {
            if custom_master_key.is_none() {
                let key_path = keyfile_path_for_vault(&path);
                ensure_safe_overwrite_destination(&key_path, VAULT_KEYFILE_LABEL)?;
            }
            return Ok(Vec::new());
        };
        let master_key = resolve_or_init_master_key(&path, custom_master_key.as_deref())?;
        let map = parse_vault_entries_bytes(&raw, &master_key)?;
        Ok(map.into_iter().collect())
    })();
    if let Some(ref mut key_vec) = custom_master_key {
        wipe_vault_bytes(key_vec);
    }
    drop(op_guard);
    outcome
}

/// Constructs the default [`SecretResolver`] bound to `<store_dir>/keystore_vault.enc` (`Wave R3`).
///
/// Decrypts `vault:<wire_key>` entries from `<store_dir>/keystore_vault.enc` and resolves
/// `env:<VAR>` from `std::env::var(VAR)` when `VAR` is valid `[A-Z0-9_]+`.
#[must_use]
pub fn build_store_dir_secret_resolver(store_dir: &Path) -> SecretResolver {
    let vault_file_str = store_dir
        .join(KEYSTORE_VAULT_FILE_NAME)
        .to_string_lossy()
        .into_owned();
    Arc::new(move |raw_ref: &str| {
        let trimmed = raw_ref.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(wire_key) = trimmed.strip_prefix(VAULT_REF_PREFIX) {
            let clean_wk = wire_key.trim();
            if clean_wk.is_empty() {
                return None;
            }
            return match keystore_vault_read_secret(&vault_file_str, clean_wk, None) {
                Ok(val) => val.filter(|s| !s.trim().is_empty()),
                Err(err) => {
                    tracing::warn!(
                        wire_key = %clean_wk,
                        error = %err,
                        "failed decrypting secret from keystore_vault.enc"
                    );
                    None
                }
            };
        }
        if let Some(env_var) = trimmed.strip_prefix(ENV_REF_PREFIX) {
            let var_name = env_var.trim();
            if is_valid_env_var_name(var_name)
                && let Ok(env_secret) = std::env::var(var_name)
            {
                let trimmed_secret = env_secret.trim();
                if !trimmed_secret.is_empty() {
                    return Some(trimmed_secret.to_owned());
                }
            }
            return flm_config::resolve_secret_from_env_or_local_files(var_name);
        }
        if let Some(kc_key) = trimmed.strip_prefix(KEYCHAIN_REF_PREFIX) {
            return match flm_config::SecretRef::Keychain(kc_key.trim().to_owned()).resolve() {
                Ok(val) => val.filter(|s| !s.trim().is_empty()),
                Err(err) => {
                    tracing::debug!(error = %err, "keychain resolution failed in SecretResolver");
                    None
                }
            };
        }
        match keystore_vault_read_secret(&vault_file_str, trimmed, None) {
            Ok(val) => val.filter(|s| !s.trim().is_empty()),
            Err(err) => {
                tracing::debug!(wire_key = %trimmed, error = %err, "direct wire_key vault lookup failed");
                None
            }
        }
    })
}

impl ChatApp {
    /// Registers or replaces the typed [`SecretResolver`] hook on this [`ChatApp`] (`Wave R3`).
    pub fn set_secret_resolver(&self, resolver: Option<SecretResolver>) {
        let mut guard = self
            .inner
            .secret_resolver
            .write()
            .unwrap_or_else(crate::db_recovery::recover_poisoned_lock);
        *guard = resolver;
        drop(guard);
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
    }

    /// Returns the currently registered [`SecretResolver`], if any (`Wave R3`).
    #[must_use]
    pub fn secret_resolver(&self) -> Option<SecretResolver> {
        self.inner.secret_resolver()
    }

    /// Resolves a `vault:<wire_key>` or `env:<VAR>` secret reference through the registered [`SecretResolver`].
    #[must_use]
    pub fn resolve_secret(&self, secret_ref: &str) -> Option<String> {
        self.inner.resolve_secret(secret_ref)
    }

    /// Encrypts and persists `secret` under `wire_key` in `<store_dir>/keystore_vault.enc` (`Wave R3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if vault encryption or atomic persistence fails.
    pub fn write_vault_secret(&self, wire_key: &str, secret: &str) -> Result<(), ChatError> {
        let vault_path = self
            .store_dir()
            .join(KEYSTORE_VAULT_FILE_NAME)
            .to_string_lossy()
            .into_owned();
        keystore_vault_write_secret(&vault_path, wire_key, secret.to_owned(), None)?;
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
        Ok(())
    }

    /// Deletes `wire_key` from `<store_dir>/keystore_vault.enc` (`Wave R3`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if vault authentication or persistence fails.
    pub fn delete_vault_secret(&self, wire_key: &str) -> Result<bool, ChatError> {
        let vault_path = self
            .store_dir()
            .join(KEYSTORE_VAULT_FILE_NAME)
            .to_string_lossy()
            .into_owned();
        let removed = keystore_vault_delete_secret(&vault_path, wire_key, None)?;
        self.inner
            .sync_model_tier_and_subagent_backends(&self.config_snapshot());
        Ok(removed)
    }
}
