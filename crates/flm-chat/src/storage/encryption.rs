//! Storage encryption layer providing authenticated at-rest encryption for conversation files.
//!
//! Envelope format:
//! ```text
//! +---------------+-----------------+------------------+-------------------+----------------+
//! | Magic (5B)    | Salt (16B)      | Nonce (12B)      | Ciphertext (var)  | Auth Tag (16B) |
//! | "E0ENC"       | random salt     | random 96-bit IV | encrypted payload | GCM tag        |
//! +---------------+-----------------+------------------+-------------------+----------------+
//! ```

use std::fmt;

use aes_gcm::{
    Aes256Gcm, KeyInit, Nonce,
    aead::{Aead, Payload},
};
use base64::Engine;

use crate::error::ChatError;

/// PBKDF2-HMAC-SHA256 iteration count for passphrase-derived storage keys (`OWASP` minimum >= 210,000).
pub const PBKDF2_ITERATIONS: u32 = 210_000;

#[cfg(not(target_arch = "wasm32"))]
fn fill_os_random_bytes(dest: &mut [u8]) -> Result<(), ChatError> {
    use ring::rand::{SecureRandom as _, SystemRandom};

    SystemRandom::new()
        .fill(dest)
        .map_err(|_unspecified| ChatError::Internal {
            details: "OS CSPRNG entropy generation failed".to_owned(),
        })
}

#[cfg(target_arch = "wasm32")]
fn fill_os_random_bytes(dest: &mut [u8]) -> Result<(), ChatError> {
    getrandom::getrandom(dest).map_err(|err| ChatError::Internal {
        details: format!("WebCrypto CSPRNG entropy generation failed: {err}"),
    })
}

/// Generates a fresh cryptographically secure 16-byte salt from the OS CSPRNG.
///
/// # Errors
/// Returns [`ChatError::Internal`] if the OS CSPRNG fails.
pub fn generate_random_salt() -> Result<[u8; SALT_LEN_BYTES], ChatError> {
    let mut salt = [0u8; SALT_LEN_BYTES];
    fill_os_random_bytes(&mut salt)?;
    Ok(salt)
}

/// Number of bytes in a 256-bit storage encryption key.
pub const STORAGE_KEY_BYTES: usize = 32;

/// Length of the header magic identifier bytes.
pub const MAGIC_LEN_BYTES: usize = 5;

/// Header magic bytes identifying an Flm encrypted envelope (`E0ENC`).
pub const ENVELOPE_MAGIC: &[u8; MAGIC_LEN_BYTES] = b"E0ENC";

/// Prefix string for encrypted line records in append-only event logs.
pub const ENCRYPTED_LINE_PREFIX: &str = "E0ENC:";

/// Length in bytes of the per-envelope cryptographic salt.
pub const SALT_LEN_BYTES: usize = 16;

/// Length in bytes of the 96-bit nonce/IV used by AES-256-GCM.
pub const NONCE_LEN_BYTES: usize = 12;

/// Length in bytes of the 128-bit Polyval/GCM authentication tag.
pub const TAG_LEN_BYTES: usize = 16;

/// Total length of the envelope header prefix (`MAGIC + SALT + NONCE`).
pub const HEADER_LEN_BYTES: usize = MAGIC_LEN_BYTES + SALT_LEN_BYTES + NONCE_LEN_BYTES;

/// Minimum allowable length of a valid encrypted envelope (`HEADER + TAG`).
pub const MIN_ENVELOPE_LEN_BYTES: usize = HEADER_LEN_BYTES + TAG_LEN_BYTES;

/// Domain separation string for subkey derivation.
pub const KEY_DERIVATION_DOMAIN: &[u8; 23] = b"flm-chat-storage-key-v1";

/// Strongly typed cryptographic 256-bit key for storage encryption.
#[derive(Clone, PartialEq, Eq)]
pub struct StorageKey {
    bytes: [u8; STORAGE_KEY_BYTES],
}

impl StorageKey {
    /// Generates a new cryptographically secure random storage key from the OS CSPRNG.
    ///
    /// # Errors
    /// Returns [`ChatError::Internal`] if OS CSPRNG entropy generation fails.
    pub fn generate() -> Result<Self, ChatError> {
        let mut bytes = [0u8; STORAGE_KEY_BYTES];
        fill_os_random_bytes(&mut bytes)?;
        Ok(Self { bytes })
    }

    /// Derives a 256-bit [`StorageKey`] from a human passphrase and 16-byte salt using
    /// PBKDF2-HMAC-SHA256 (`PBKDF2_ITERATIONS`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidKey`] if `passphrase` is empty, or [`ChatError::Internal`] on KDF failure.
    pub fn derive_from_passphrase(
        passphrase: &str,
        salt: &[u8; SALT_LEN_BYTES],
    ) -> Result<Self, ChatError> {
        if passphrase.trim().is_empty() {
            return Err(ChatError::InvalidKey {
                details: "passphrase must not be empty".to_owned(),
            });
        }
        let bytes = pbkdf2_hmac_sha256_key(passphrase.as_bytes(), salt)?;
        Ok(Self { bytes })
    }

    /// Creates a storage key from raw 32-byte array.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; STORAGE_KEY_BYTES]) -> Self {
        Self { bytes }
    }

    /// Creates a storage key from a borrowed byte slice.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidKey`] if slice length is not exactly 32 bytes.
    pub fn from_slice(slice: &[u8]) -> Result<Self, ChatError> {
        if slice.len() != STORAGE_KEY_BYTES {
            return Err(ChatError::InvalidKey {
                details: format!(
                    "key length must be exactly {STORAGE_KEY_BYTES} bytes, got {}",
                    slice.len()
                ),
            });
        }
        let mut bytes = [0u8; STORAGE_KEY_BYTES];
        bytes.copy_from_slice(slice);
        Ok(Self { bytes })
    }

    /// Borrows the raw 32-byte key material.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; STORAGE_KEY_BYTES] {
        &self.bytes
    }
}

impl fmt::Debug for StorageKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StorageKey([REDACTED])")
    }
}

impl fmt::Display for StorageKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StorageKey([REDACTED])")
    }
}

/// Trait implemented by platform keystore integrations or custom key providers.
pub trait KeyProvider: Send + Sync + fmt::Debug {
    /// Retrieves the encryption storage key.
    ///
    /// # Errors
    /// Returns [`ChatError`] if key cannot be obtained from the keystore.
    fn get_key(&self) -> Result<StorageKey, ChatError>;
}

/// Static in-memory key provider wrapping a pre-loaded [`StorageKey`].
#[derive(Clone)]
pub struct StaticKeyProvider {
    key: StorageKey,
}

impl StaticKeyProvider {
    /// Creates a new static key provider with the given key.
    #[must_use]
    pub const fn new(key: StorageKey) -> Self {
        Self { key }
    }
}

impl KeyProvider for StaticKeyProvider {
    fn get_key(&self) -> Result<StorageKey, ChatError> {
        Ok(self.key.clone())
    }
}

impl fmt::Debug for StaticKeyProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StaticKeyProvider([REDACTED])")
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct HkdfSubkeyLen;

#[cfg(not(target_arch = "wasm32"))]
impl ring::hkdf::KeyType for HkdfSubkeyLen {
    fn len(&self) -> usize {
        STORAGE_KEY_BYTES
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pbkdf2_hmac_sha256_key(
    passphrase: &[u8],
    salt: &[u8; SALT_LEN_BYTES],
) -> Result<[u8; STORAGE_KEY_BYTES], ChatError> {
    let iterations =
        std::num::NonZeroU32::new(PBKDF2_ITERATIONS).ok_or_else(|| ChatError::Internal {
            details: "PBKDF2 iteration count must be non-zero".to_owned(),
        })?;
    let mut out = [0u8; STORAGE_KEY_BYTES];
    ring::pbkdf2::derive(
        ring::pbkdf2::PBKDF2_HMAC_SHA256,
        iterations,
        salt,
        passphrase,
        &mut out,
    );
    Ok(out)
}

#[cfg(target_arch = "wasm32")]
fn hmac_sha256_wasm(key: &[u8], data: &[u8]) -> [u8; STORAGE_KEY_BYTES] {
    use sha2::Digest as _;
    const BLOCK_LEN: usize = 64;
    let mut key_block = [0u8; BLOCK_LEN];
    if key.len() > BLOCK_LEN {
        let hashed = sha2::Sha256::digest(key);
        key_block[..STORAGE_KEY_BYTES].copy_from_slice(&hashed);
    } else if let Some(dst) = key_block.get_mut(..key.len()) {
        dst.copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK_LEN];
    let mut opad = [0x5cu8; BLOCK_LEN];
    for ((ip, op), &kb) in ipad.iter_mut().zip(opad.iter_mut()).zip(key_block.iter()) {
        *ip ^= kb;
        *op ^= kb;
    }
    let mut inner = sha2::Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = sha2::Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let outer_digest = outer.finalize();
    let mut out = [0u8; STORAGE_KEY_BYTES];
    out.copy_from_slice(&outer_digest);
    out
}

#[cfg(target_arch = "wasm32")]
fn pbkdf2_hmac_sha256_key(
    passphrase: &[u8],
    salt: &[u8; SALT_LEN_BYTES],
) -> Result<[u8; STORAGE_KEY_BYTES], ChatError> {
    if PBKDF2_ITERATIONS == 0 {
        return Err(ChatError::Internal {
            details: "PBKDF2 iteration count must be non-zero".to_owned(),
        });
    }
    let mut salt_block = Vec::with_capacity(SALT_LEN_BYTES + 4);
    salt_block.extend_from_slice(salt);
    salt_block.extend_from_slice(&1_u32.to_be_bytes());
    let mut u = hmac_sha256_wasm(passphrase, &salt_block);
    let mut acc = u;
    for _ in 1..PBKDF2_ITERATIONS {
        u = hmac_sha256_wasm(passphrase, &u);
        for (a, &b) in acc.iter_mut().zip(u.iter()) {
            *a ^= b;
        }
    }
    Ok(acc)
}

/// Derives a 32-byte encryption subkey from a master key and per-envelope salt via HKDF-SHA256.
#[cfg(not(target_arch = "wasm32"))]
fn derive_envelope_key(
    master_key: &StorageKey,
    salt: &[u8; SALT_LEN_BYTES],
) -> Result<[u8; STORAGE_KEY_BYTES], ChatError> {
    let hkdf_salt = ring::hkdf::Salt::new(ring::hkdf::HKDF_SHA256, salt);
    let prk = hkdf_salt.extract(master_key.as_bytes());
    let info = [KEY_DERIVATION_DOMAIN.as_slice()];
    let okm = prk
        .expand(&info, HkdfSubkeyLen)
        .map_err(|_unspecified| ChatError::Internal {
            details: "HKDF-SHA256 subkey expansion failed".to_owned(),
        })?;
    let mut derived = [0u8; STORAGE_KEY_BYTES];
    okm.fill(&mut derived)
        .map_err(|_unspecified| ChatError::Internal {
            details: "HKDF-SHA256 subkey fill failed".to_owned(),
        })?;
    Ok(derived)
}

#[cfg(target_arch = "wasm32")]
fn derive_envelope_key(
    master_key: &StorageKey,
    salt: &[u8; SALT_LEN_BYTES],
) -> [u8; STORAGE_KEY_BYTES] {
    let prk = hmac_sha256_wasm(salt, master_key.as_bytes());
    let mut expand_input = Vec::with_capacity(KEY_DERIVATION_DOMAIN.len() + 1);
    expand_input.extend_from_slice(KEY_DERIVATION_DOMAIN);
    expand_input.push(0x01);
    hmac_sha256_wasm(&prk, &expand_input)
}

fn derive_envelope_cipher(
    master_key: &StorageKey,
    salt: &[u8; SALT_LEN_BYTES],
) -> Result<Aes256Gcm, ChatError> {
    #[cfg(not(target_arch = "wasm32"))]
    let derived_key = derive_envelope_key(master_key, salt)?;
    #[cfg(target_arch = "wasm32")]
    let derived_key = derive_envelope_key(master_key, salt);

    Aes256Gcm::new_from_slice(&derived_key).map_err(|err| ChatError::Internal {
        details: format!("cipher initialization failed: {err}"),
    })
}

/// Authenticated cipher for encrypting and decrypting storage envelopes and event lines.
#[derive(Clone)]
pub struct EncryptionCipher {
    key: StorageKey,
}

impl EncryptionCipher {
    /// Creates an encryption cipher initialized with the provided storage key.
    #[must_use]
    pub const fn new(key: StorageKey) -> Self {
        Self { key }
    }

    /// Accesses the underlying storage key reference.
    #[must_use]
    pub const fn key(&self) -> &StorageKey {
        &self.key
    }

    /// Checks if a byte slice starts with the Flm envelope magic header and meets minimum length.
    #[must_use]
    pub fn is_encrypted_envelope(bytes: &[u8]) -> bool {
        bytes.len() >= MIN_ENVELOPE_LEN_BYTES && bytes.starts_with(ENVELOPE_MAGIC)
    }

    /// Encrypts plaintext bytes into a self-contained authenticated envelope.
    ///
    /// # Errors
    /// Returns [`ChatError::DecryptionFailed`] if encryption primitives fail.
    pub fn encrypt(&self, plaintext: &[u8]) -> Result<Vec<u8>, ChatError> {
        let mut salt = [0u8; SALT_LEN_BYTES];
        let mut nonce_bytes = [0u8; NONCE_LEN_BYTES];
        fill_os_random_bytes(&mut salt)?;
        fill_os_random_bytes(&mut nonce_bytes)?;

        let cipher = derive_envelope_cipher(&self.key, &salt)?;

        let nonce = Nonce::from(nonce_bytes);
        let payload = Payload {
            msg: plaintext,
            aad: ENVELOPE_MAGIC.as_slice(),
        };

        let ciphertext_and_tag =
            cipher
                .encrypt(&nonce, payload)
                .map_err(|err| ChatError::Internal {
                    details: format!("AEAD encryption failed: {err}"),
                })?;

        let total_len = HEADER_LEN_BYTES.saturating_add(ciphertext_and_tag.len());
        let mut envelope = Vec::with_capacity(total_len);
        envelope.extend_from_slice(ENVELOPE_MAGIC);
        envelope.extend_from_slice(&salt);
        envelope.extend_from_slice(&nonce_bytes);
        envelope.extend_from_slice(&ciphertext_and_tag);

        Ok(envelope)
    }

    /// Decrypts and verifies an authenticated envelope, returning the plaintext bytes.
    ///
    /// # Errors
    /// Returns [`ChatError::DecryptionFailed`] if envelope is malformed, truncated, or tampered.
    pub fn decrypt(&self, envelope: &[u8]) -> Result<Vec<u8>, ChatError> {
        if envelope.len() < MIN_ENVELOPE_LEN_BYTES {
            return Err(ChatError::DecryptionFailed {
                details: format!(
                    "envelope too short: {} bytes, expected at least {MIN_ENVELOPE_LEN_BYTES}",
                    envelope.len()
                ),
            });
        }

        if !envelope.starts_with(ENVELOPE_MAGIC) {
            return Err(ChatError::DecryptionFailed {
                details: "invalid envelope magic header; expected 'E0ENC'".to_owned(),
            });
        }

        let salt_end = MAGIC_LEN_BYTES.saturating_add(SALT_LEN_BYTES);
        let nonce_end = salt_end.saturating_add(NONCE_LEN_BYTES);

        let salt_slice =
            envelope
                .get(MAGIC_LEN_BYTES..salt_end)
                .ok_or_else(|| ChatError::DecryptionFailed {
                    details: "failed reading salt from envelope header".to_owned(),
                })?;
        let nonce_slice =
            envelope
                .get(salt_end..nonce_end)
                .ok_or_else(|| ChatError::DecryptionFailed {
                    details: "failed reading nonce from envelope header".to_owned(),
                })?;
        let ciphertext_and_tag =
            envelope
                .get(nonce_end..)
                .ok_or_else(|| ChatError::DecryptionFailed {
                    details: "failed reading ciphertext from envelope".to_owned(),
                })?;

        let mut salt = [0u8; SALT_LEN_BYTES];
        salt.copy_from_slice(salt_slice);

        let cipher = derive_envelope_cipher(&self.key, &salt)?;

        let mut nonce_bytes = [0u8; NONCE_LEN_BYTES];
        nonce_bytes.copy_from_slice(nonce_slice);
        let nonce = Nonce::from(nonce_bytes);
        let payload = Payload {
            msg: ciphertext_and_tag,
            aad: ENVELOPE_MAGIC.as_slice(),
        };

        cipher
            .decrypt(&nonce, payload)
            .map_err(|err| ChatError::DecryptionFailed {
                details: format!("AEAD authentication or key verification failed: {err}"),
            })
    }

    /// Encrypts a single plaintext line into a prefixed base64 string for `.jsonl` logging.
    ///
    /// # Errors
    /// Returns [`ChatError`] on encryption failure.
    pub fn encrypt_line(&self, plaintext_line: &str) -> Result<String, ChatError> {
        let envelope = self.encrypt(plaintext_line.as_bytes())?;
        let encoded = base64::engine::general_purpose::STANDARD.encode(&envelope);
        let mut line =
            String::with_capacity(ENCRYPTED_LINE_PREFIX.len().saturating_add(encoded.len()));
        line.push_str(ENCRYPTED_LINE_PREFIX);
        line.push_str(&encoded);
        Ok(line)
    }

    /// Decrypts a prefixed base64 line back to its original plaintext string.
    ///
    /// # Errors
    /// Returns [`ChatError::DecryptionFailed`] if prefix is missing, base64 is invalid, or decryption fails.
    pub fn decrypt_line(&self, line: &str) -> Result<String, ChatError> {
        let trimmed = line.trim();
        let stripped = trimmed.strip_prefix(ENCRYPTED_LINE_PREFIX).ok_or_else(|| {
            ChatError::DecryptionFailed {
                details: format!(
                    "line does not start with expected prefix '{ENCRYPTED_LINE_PREFIX}'"
                ),
            }
        })?;

        let envelope = base64::engine::general_purpose::STANDARD
            .decode(stripped)
            .map_err(|err| ChatError::DecryptionFailed {
                details: format!("corrupted base64 payload: {err}"),
            })?;

        let plaintext_bytes = self.decrypt(&envelope)?;
        String::from_utf8(plaintext_bytes).map_err(|err| ChatError::DecryptionFailed {
            details: format!("decrypted payload is not valid UTF-8: {err}"),
        })
    }
}

impl fmt::Debug for EncryptionCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("EncryptionCipher([REDACTED])")
    }
}
