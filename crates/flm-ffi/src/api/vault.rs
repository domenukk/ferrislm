#![forbid(unsafe_code)]
//! Authenticated pure-Rust OS keystore vault (`[S-01]`).
//!
//! Delegates to the shared `flm_chat::secret_vault` Single Source of Truth (`AES-256-GCM` `E0ENC`
//! envelopes, context-bound per-`wire_key` subkeys, serialized file locks, `O_NOFOLLOW` single-link
//! checks, bounded reads, and atomic `0o600` temp-file persistence).

use flm_chat::{
    ChatError,
    app::secret_vault::{
        keystore_vault_decrypt_secret, keystore_vault_delete_secret, keystore_vault_encrypt_secret,
        keystore_vault_list_ciphertexts, keystore_vault_read_secret, keystore_vault_write_secret,
    },
};
use serde::{Deserialize, Serialize};

use crate::state::run_boundary_sync;

/// Encrypted vault entry snapshot returned by [`vault_list_ciphertexts`] for test auditing (`[S-01]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultCiphertextEntryDto {
    /// Canonical secret identifier (`"flm_secure_api_bearer_token"`, `"flm_secure_hf_bearer_token"`, etc.).
    pub wire_key: String,
    /// Authenticated `E0ENC` `AES-256-GCM` envelope bytes (`magic || salt || nonce || ciphertext || tag`).
    pub ciphertext: Vec<u8>,
}

/// Encrypts a secret into an authenticated `E0ENC` `AES-256-GCM` envelope bound to `wire_key` (`[S-01]`).
///
/// Uses OS CSPRNG (`SystemRandom`) 16-byte salt + 12-byte IV on every invocation so encrypting the
/// same secret twice under the same `wire_key` produces distinct ciphertexts.
///
/// # Errors
/// Returns [`ChatError`] if `master_key` is not 32 non-zero bytes, `wire_key` is empty/oversized,
/// or CSPRNG/AEAD fails.
#[flutter_rust_bridge::frb(sync)]
pub fn vault_encrypt_secret(
    master_key: Vec<u8>,
    wire_key: String,
    plaintext: String,
) -> Result<Vec<u8>, ChatError> {
    run_boundary_sync(move || keystore_vault_encrypt_secret(master_key, &wire_key, plaintext))
}

/// Decrypts and authenticates an `E0ENC` `AES-256-GCM` secret envelope bound to `wire_key` (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError::DecryptionFailed`] if the envelope was tampered with, truncated, or encrypted
/// under a different `master_key` or `wire_key`, or [`ChatError::InvalidKey`] if `master_key` is invalid.
#[flutter_rust_bridge::frb(sync)]
pub fn vault_decrypt_secret(
    master_key: Vec<u8>,
    wire_key: String,
    envelope: Vec<u8>,
) -> Result<String, ChatError> {
    run_boundary_sync(move || keystore_vault_decrypt_secret(master_key, &wire_key, &envelope))
}

/// Encrypts and atomically persists `secret` under `wire_key` in `vault_path` (`0o600` permissions) (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `vault_path` or `wire_key` is invalid, `custom_master_key` is invalid or
/// all-zero, an existing vault/keyfile is a symlink/hardlink/oversized or fails authentication,
/// or atomic file persistence fails.
pub fn vault_write_secret(
    vault_path: String,
    wire_key: String,
    secret: String,
    custom_master_key: Option<Vec<u8>>,
) -> Result<(), ChatError> {
    run_boundary_sync(move || {
        keystore_vault_write_secret(&vault_path, &wire_key, secret, custom_master_key)?;
        match crate::state::get_app() {
            Ok(app) => {
                app.inner()
                    .sync_model_tier_and_subagent_backends(&app.config_snapshot());
            }
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    "skipping backend sync on vault_write_secret before app initialization"
                );
            }
        }
        Ok(())
    })
}

/// Reads and authenticates `wire_key` from `vault_path`, returning `Ok(None)` when absent (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `vault_path` or `wire_key` is invalid, or if the vault/keyfile is a
/// symlink/hardlink/oversized or fails `AES-256-GCM` authentication.
pub fn vault_read_secret(
    vault_path: String,
    wire_key: String,
    custom_master_key: Option<Vec<u8>>,
) -> Result<Option<String>, ChatError> {
    run_boundary_sync(move || keystore_vault_read_secret(&vault_path, &wire_key, custom_master_key))
}

/// Deletes `wire_key` from `vault_path`, returning `Ok(true)` if an entry was removed (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `vault_path` or `wire_key` is invalid, or if authenticating/saving fails.
pub fn vault_delete_secret(
    vault_path: String,
    wire_key: String,
    custom_master_key: Option<Vec<u8>>,
) -> Result<bool, ChatError> {
    run_boundary_sync(move || {
        let removed = keystore_vault_delete_secret(&vault_path, &wire_key, custom_master_key)?;
        match crate::state::get_app() {
            Ok(app) => {
                app.inner()
                    .sync_model_tier_and_subagent_backends(&app.config_snapshot());
            }
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    "skipping backend sync on vault_write_secret before app initialization"
                );
            }
        }
        Ok(removed)
    })
}

/// Lists raw authenticated `E0ENC` entry ciphertexts stored in `vault_path` (`[S-01]`).
///
/// # Errors
/// Returns [`ChatError`] if `vault_path` is invalid or container authentication fails.
pub fn vault_list_ciphertexts(
    vault_path: String,
    custom_master_key: Option<Vec<u8>>,
) -> Result<Vec<VaultCiphertextEntryDto>, ChatError> {
    run_boundary_sync(move || {
        let entries = keystore_vault_list_ciphertexts(&vault_path, custom_master_key)?;
        Ok(entries
            .into_iter()
            .map(|(wire_key, ciphertext)| VaultCiphertextEntryDto {
                wire_key,
                ciphertext,
            })
            .collect())
    })
}

#[cfg(test)]
mod tests {
    use flm_chat::encryption::STORAGE_KEY_BYTES;

    use super::*;

    #[test]
    fn vault_encrypt_uses_unique_csprng_nonces_and_rejects_cross_key_or_bitflip_tamper() {
        let key = vec![0x42_u8; STORAGE_KEY_BYTES];
        let ct1 = vault_encrypt_secret(
            key.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            "sk-live-secret-12345".to_owned(),
        )
        .expect("encrypt 1");
        let ct2 = vault_encrypt_secret(
            key.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            "sk-live-secret-12345".to_owned(),
        )
        .expect("encrypt 2");
        assert_ne!(
            ct1, ct2,
            "fresh CSPRNG salt+IV must prevent keystream reuse"
        );
        assert!(ct1.starts_with(b"E0ENC"));

        let dec = vault_decrypt_secret(
            key.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            ct1.clone(),
        )
        .expect("decrypt 1");
        assert_eq!(dec, "sk-live-secret-12345");

        let wrong_wire = vault_decrypt_secret(
            key.clone(),
            "flm_secure_hf_bearer_token".to_owned(),
            ct1.clone(),
        );
        assert!(matches!(
            wrong_wire,
            Err(ChatError::DecryptionFailed { .. })
        ));

        let mut tampered = ct1;
        if let Some(last) = tampered.last_mut() {
            *last ^= 0x01;
        }
        let bitflip = vault_decrypt_secret(key, "flm_secure_api_bearer_token".to_owned(), tampered);
        assert!(matches!(bitflip, Err(ChatError::DecryptionFailed { .. })));
    }

    #[test]
    fn vault_file_write_read_list_and_delete_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let vault_file = dir.path().join("keystore_vault.enc");
        let vault_str = vault_file.to_string_lossy().into_owned();

        vault_write_secret(
            vault_str.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            "sk-vault-roundtrip-999".to_owned(),
            None,
        )
        .expect("write secret");

        let read_back = vault_read_secret(
            vault_str.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            None,
        )
        .expect("read secret");
        assert_eq!(read_back.as_deref(), Some("sk-vault-roundtrip-999"));

        let entries = vault_list_ciphertexts(vault_str.clone(), None).expect("list ciphertexts");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].wire_key, "flm_secure_api_bearer_token");
        assert!(entries[0].ciphertext.starts_with(b"E0ENC"));

        let deleted = vault_delete_secret(
            vault_str.clone(),
            "flm_secure_api_bearer_token".to_owned(),
            None,
        )
        .expect("delete secret");
        assert!(deleted);
        assert_eq!(
            vault_read_secret(vault_str, "flm_secure_api_bearer_token".to_owned(), None)
                .expect("read after delete"),
            None
        );
    }
}
