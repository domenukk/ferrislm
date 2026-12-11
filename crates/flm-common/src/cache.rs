//! Cache definitions (`L113.C.1`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Key under [`PrefixCompatibilityKey::active_lora_map`] storing the active adapter digest (`docs/design/training_and_quant.md` §4.11).
pub const ACTIVE_ADAPTER_DIGEST_KEY: &str = "active_adapter_sha256";

/// Canonical value stored in `active_lora_map` when no adapter is active (`None`).
pub const ACTIVE_ADAPTER_NONE_VALUE: &str = "none";

fn hex_encode_32(bytes: &[u8; 32]) -> String {
    let mut hex = String::with_capacity(64);
    for &byte in bytes {
        let hi = char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0');
        let lo = char::from_digit(u32::from(byte & 0x0F), 16).unwrap_or('0');
        hex.push(hi);
        hex.push(lo);
    }
    hex
}

fn hex_decode_32(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut digest = [0u8; 32];
    let bytes = hex.as_bytes();
    for (i, slot) in digest.iter_mut().enumerate() {
        let hi = bytes.get(i * 2).and_then(|&c| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        })?;
        let lo = bytes.get(i * 2 + 1).and_then(|&c| match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        })?;
        *slot = (hi << 4) | lo;
    }
    Some(digest)
}

/// Identifies the exact hardware and software conditions for a cached prefix (`L113.C.1`).
///
/// Single-source-of-truth compatibility key shared across `.flmprefix` safetensors,
/// `RadixKvCache`, `InteriorKdaSnapshot`, and `RollingPrefixRing`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct PrefixCompatibilityKey {
    /// Checkpoint / model identifier.
    #[serde(default)]
    pub checkpoint_id: String,
    /// Configuration revision.
    #[serde(default)]
    pub config_revision: String,
    /// Active `LoRA` map (includes [`ACTIVE_ADAPTER_DIGEST_KEY`] for `AdapterSetDigest`).
    #[serde(default)]
    pub active_lora_map: BTreeMap<String, String>,
    /// Quantization structure.
    #[serde(default)]
    pub quant_struct: String,
    /// `DType` sizes.
    #[serde(default)]
    pub dtype_sizes: BTreeMap<String, usize>,
    /// Shader revision hash.
    #[serde(default)]
    pub shader_revision_hash: String,
}

/// Errors raised when cache keys do not match.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrefixKeyError {
    /// Compatibility key mismatch.
    #[error("Compatibility key mismatch. Expected {expected:?}, got {actual:?}")]
    Mismatch {
        /// Expected key.
        expected: Box<PrefixCompatibilityKey>,
        /// Actual key.
        actual: Box<PrefixCompatibilityKey>,
    },
    /// Invalid metadata.
    #[error("Invalid or missing PrefixCompatibilityKey in metadata")]
    InvalidMetadata,
}

impl PrefixCompatibilityKey {
    /// Create a compatibility key for `model_id` and a 32-byte `lora_adapter_set_hash` (`L113.C.1`).
    #[must_use]
    pub fn new(model_id: impl Into<String>, lora_adapter_set_hash: impl Into<[u8; 32]>) -> Self {
        let raw_hash: [u8; 32] = lora_adapter_set_hash.into();
        let mut active_lora_map = BTreeMap::new();
        let canonical = if raw_hash == [0u8; 32] {
            ACTIVE_ADAPTER_NONE_VALUE.to_owned()
        } else {
            hex_encode_32(&raw_hash)
        };
        active_lora_map.insert(ACTIVE_ADAPTER_DIGEST_KEY.to_owned(), canonical);
        Self {
            checkpoint_id: model_id.into(),
            config_revision: String::new(),
            active_lora_map,
            quant_struct: String::new(),
            dtype_sizes: BTreeMap::new(),
            shader_revision_hash: String::new(),
        }
    }

    /// Canonical model / checkpoint identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.checkpoint_id
    }

    /// Extract the 32-byte `LoRA` adapter set SHA-256 digest recorded in `active_lora_map` (`[0u8; 32]` when none).
    #[must_use]
    pub fn lora_adapter_set_hash(&self) -> [u8; 32] {
        if let Some(val) = self.active_lora_map.get(ACTIVE_ADAPTER_DIGEST_KEY) {
            if val == ACTIVE_ADAPTER_NONE_VALUE {
                return [0u8; 32];
            }
            if let Some(raw) = hex_decode_32(val) {
                return raw;
            }
        }
        [0u8; 32]
    }

    /// Validates compatibility against another key, returning an error on mismatch.
    ///
    /// # Errors
    /// Returns `PrefixKeyError::Mismatch` if keys do not match.
    pub fn validate(&self, other: &Self) -> Result<(), PrefixKeyError> {
        if self == other {
            Ok(())
        } else {
            Err(PrefixKeyError::Mismatch {
                expected: Box::new(self.clone()),
                actual: Box::new(other.clone()),
            })
        }
    }
}
