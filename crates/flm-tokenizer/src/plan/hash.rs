//! 64-bit FNV-1a rolling hash for prefix cache tracking with media digest substitution (`docs/design/multimodal_tokenizer.md` §2, §5.5).

use serde::{Deserialize, Serialize};

/// 64-bit FNV-1a offset basis (`0xcbf29ce484222325`).
pub const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;
/// 64-bit FNV-1a prime (`0x00000100000001b3`).
pub const FNV_PRIME_64: u64 = 0x0000_0100_0000_01b3;

/// 64-bit rolling hash representing token sequence prefixes with media content integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PrefixHash(u64);

impl PrefixHash {
    /// Create an empty prefix hash initialized with the 64-bit FNV offset basis.
    #[must_use]
    pub const fn empty() -> Self {
        Self(FNV_OFFSET_BASIS_64)
    }

    /// Extend the rolling hash by incorporating a single 32-bit token.
    #[must_use]
    pub fn extend_token(self, token: u32) -> Self {
        let mut h = self.0;
        for &b in &token.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        Self(h)
    }

    /// Extend the rolling hash by incorporating arbitrary bytes (e.g. SHA-256 digest).
    #[must_use]
    pub fn extend_bytes(self, bytes: &[u8]) -> Self {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        Self(h)
    }

    /// Return the raw 64-bit hash integer.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for PrefixHash {
    fn default() -> Self {
        Self::empty()
    }
}

impl From<u64> for PrefixHash {
    fn from(val: u64) -> Self {
        Self(val)
    }
}

impl std::fmt::Display for PrefixHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}
