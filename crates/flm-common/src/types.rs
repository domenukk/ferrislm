//! Strongly-typed identifiers and newtypes for model components.

use std::{fmt, ops::Deref};

use serde::{Deserialize, Serialize};

/// Strongly-typed zero-based layer index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct LayerIdx(pub usize);

impl LayerIdx {
    /// Create a new `LayerIdx`.
    #[must_use]
    pub const fn new(idx: usize) -> Self {
        Self(idx)
    }

    /// Inner numeric index as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }

    /// Inner numeric index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl From<usize> for LayerIdx {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<LayerIdx> for usize {
    fn from(v: LayerIdx) -> Self {
        v.0
    }
}

impl Deref for LayerIdx {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for LayerIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed expert identifier in a Mixture of Experts layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct ExpertId(pub usize);

impl ExpertId {
    /// Create a new `ExpertId`.
    #[must_use]
    pub const fn new(id: usize) -> Self {
        Self(id)
    }

    /// Inner numeric ID as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for ExpertId {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<ExpertId> for usize {
    fn from(v: ExpertId) -> Self {
        v.0
    }
}

impl Deref for ExpertId {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for ExpertId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed expert cache slot identifier in the streaming pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct SlotId(pub usize);

impl SlotId {
    /// Create a new `SlotId`.
    #[must_use]
    pub const fn new(id: usize) -> Self {
        Self(id)
    }

    /// Inner numeric ID as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for SlotId {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<SlotId> for usize {
    fn from(v: SlotId) -> Self {
        v.0
    }
}

impl Deref for SlotId {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Residency pin classification for `SlotPool` entries under `Class S` MoE streaming (`L106.E.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum SlotPinClass {
    /// Promoted Hot-expert LRU entry retained across decode steps (`lru_generation > 0`).
    #[default]
    HotLru,
    /// Pinned for the current committed target token (`j == 0`).
    ActiveStep,
    /// Quarantined cold expert streamed from SSD for speculative draft positions `j >= 1`.
    /// Promoted to [`Self::HotLru`] only if `j <= accepted_drafts`; reclaimed immediately if `j > accepted_drafts`.
    SpeculativeTransient,
}

/// Strongly-typed vocabulary token identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct TokenId(pub u32);

impl TokenId {
    /// Sentinel invalid token index (e.g. returned on GPU NaN or uninitialized state).
    pub const INVALID: Self = Self(u32::MAX);

    /// Create a new `TokenId`.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Inner numeric ID as `u32`.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl From<u32> for TokenId {
    fn from(v: u32) -> Self {
        Self(v)
    }
}

impl From<TokenId> for u32 {
    fn from(v: TokenId) -> Self {
        v.0
    }
}

impl Deref for TokenId {
    type Target = u32;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed attention head index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct HeadIdx(pub usize);

impl HeadIdx {
    /// Create a new `HeadIdx`.
    #[must_use]
    pub const fn new(idx: usize) -> Self {
        Self(idx)
    }

    /// Inner numeric index as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }

    /// Inner numeric index as `usize`.
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0
    }
}

impl From<usize> for HeadIdx {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<HeadIdx> for usize {
    fn from(v: HeadIdx) -> Self {
        v.0
    }
}

impl Deref for HeadIdx {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for HeadIdx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed count of attention heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct HeadCount(pub usize);

impl HeadCount {
    /// Create a new `HeadCount`.
    #[must_use]
    pub const fn new(count: usize) -> Self {
        Self(count)
    }

    /// Inner numeric count as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for HeadCount {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<HeadCount> for usize {
    fn from(v: HeadCount) -> Self {
        v.0
    }
}

impl Deref for HeadCount {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for HeadCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed count of experts in an `MoE` layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct ExpertCount(pub usize);

impl ExpertCount {
    /// Create a new `ExpertCount`.
    #[must_use]
    pub const fn new(count: usize) -> Self {
        Self(count)
    }

    /// Inner numeric count as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for ExpertCount {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<ExpertCount> for usize {
    fn from(v: ExpertCount) -> Self {
        v.0
    }
}

impl Deref for ExpertCount {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for ExpertCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly-typed sliding window context size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(transparent)]
pub struct WindowSize(pub usize);

impl WindowSize {
    /// Create a new `WindowSize`.
    #[must_use]
    pub const fn new(size: usize) -> Self {
        Self(size)
    }

    /// Inner numeric size as `usize`.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl From<usize> for WindowSize {
    fn from(v: usize) -> Self {
        Self(v)
    }
}

impl From<WindowSize> for usize {
    fn from(v: WindowSize) -> Self {
        v.0
    }
}

impl Deref for WindowSize {
    type Target = usize;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for WindowSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// FNV-1a 64-bit offset basis.
pub const FNV_OFFSET_BASIS_64: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
pub const FNV_PRIME_64: u64 = 0x0100_0000_01b3;

/// Architecture and runtime parameters for configuration fingerprinting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModelFingerprintParams<'a> {
    /// Number of hidden layers.
    pub num_hidden_layers: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Hidden dimension size.
    pub hidden_size: usize,
    /// Intermediate dimension size.
    pub intermediate_size: usize,
    /// Number of routed experts.
    pub num_experts: usize,
    /// Number of activated experts per token.
    pub num_experts_per_tok: usize,
    /// Model positional embedding ceiling.
    pub max_position_embeddings: usize,
    /// Maximum context window limit for this execution.
    pub max_context: usize,
    /// Optional `LoRA` adapter identifier.
    pub lora_adapter: Option<&'a str>,
    /// Optional quantization scheme name.
    pub quantization: Option<&'a str>,
}

/// 64-bit fingerprint identifying model configuration, weights, `LoRA` adapter, quantization, and max context (`docs/design/serve.md` §16.4.7).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct ConfigFingerprint(pub u64);

impl ConfigFingerprint {
    /// Create an empty configuration fingerprint initialized with the FNV offset basis.
    #[must_use]
    pub const fn empty() -> Self {
        Self(FNV_OFFSET_BASIS_64)
    }

    /// Create a fingerprint from a raw 64-bit integer.
    #[must_use]
    pub const fn from_raw(val: u64) -> Self {
        Self(val)
    }

    /// Return the raw 64-bit fingerprint value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Compute fingerprint from model architecture and runtime configuration parameters.
    #[must_use]
    pub fn from_params(params: &ModelFingerprintParams<'_>) -> Self {
        let mut h = FNV_OFFSET_BASIS_64;
        let dims = [
            params.num_hidden_layers,
            params.vocab_size,
            params.hidden_size,
            params.intermediate_size,
            params.num_experts,
            params.num_experts_per_tok,
            params.max_position_embeddings,
            params.max_context,
        ];
        for dim in dims {
            for &b in &dim.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(FNV_PRIME_64);
            }
        }
        if let Some(lora) = params.lora_adapter {
            for &b in lora.as_bytes() {
                for &byte in &u32::from(b).to_le_bytes() {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(FNV_PRIME_64);
                }
            }
        }
        if let Some(quant) = params.quantization {
            for &b in quant.as_bytes() {
                for &byte in &u32::from(b).to_le_bytes() {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(FNV_PRIME_64);
                }
            }
        }
        Self(h)
    }

    /// Compute fingerprint for a preset and system prompt.
    #[must_use]
    pub fn from_preset(
        model_id: &str,
        preset_id: &str,
        system_prompt_hash: u64,
        max_context: usize,
    ) -> Self {
        let mut h = FNV_OFFSET_BASIS_64;
        for &b in model_id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        for &b in preset_id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        for &b in &system_prompt_hash.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        for &b in &max_context.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        Self(h)
    }
}

impl fmt::Display for ConfigFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

impl From<u64> for ConfigFingerprint {
    fn from(v: u64) -> Self {
        Self(v)
    }
}

impl From<ConfigFingerprint> for u64 {
    fn from(v: ConfigFingerprint) -> Self {
        v.0
    }
}

impl Deref for ConfigFingerprint {
    type Target = u64;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

const HEX_CHARS_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_CHARS_UPPER: &[u8; 16] = b"0123456789ABCDEF";

const fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Errors occurring during hexadecimal parsing of a [`WeightDigest`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParseDigestError {
    /// The input string had an unexpected length.
    #[error("Invalid digest hex length: expected {expected} characters, got {actual}")]
    InvalidLength {
        /// Expected character count.
        expected: usize,
        /// Actual character count.
        actual: usize,
    },
    /// An invalid hexadecimal character was encountered.
    #[error("Invalid hexadecimal character '{char}' at byte index {index}")]
    InvalidHex {
        /// The invalid character encountered.
        char: char,
        /// Position in the input string.
        index: usize,
    },
}

/// Strongly-typed 256-bit cryptographic digest of model weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct WeightDigest(pub [u8; Self::BYTE_LEN]);

impl WeightDigest {
    /// Number of bytes in a 256-bit digest (`32`).
    pub const BYTE_LEN: usize = 32;

    /// Number of hexadecimal characters in a 256-bit digest (`64`).
    pub const HEX_LEN: usize = 64;

    /// Sentinel digest used for synthetic or unquantized test weights (`[0xAA; 32]`).
    pub const DEFAULT: Self = Self([0xAA; Self::BYTE_LEN]);

    /// All-zero digest (`[0x00; 32]`).
    pub const ZERO: Self = Self([0u8; Self::BYTE_LEN]);

    /// Creates a new `WeightDigest` from a 32-byte array.
    #[must_use]
    pub const fn new(digest: [u8; Self::BYTE_LEN]) -> Self {
        Self(digest)
    }

    /// Creates a new `WeightDigest` from raw bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; Self::BYTE_LEN]) -> Self {
        Self(bytes)
    }

    /// Returns a reference to the inner 32-byte array.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; Self::BYTE_LEN] {
        &self.0
    }

    /// Consumes the wrapper and returns the inner 32-byte array.
    #[must_use]
    pub const fn into_inner(self) -> [u8; Self::BYTE_LEN] {
        self.0
    }

    /// Converts the digest to a lowercase 64-byte ASCII hexadecimal representation on the stack.
    #[must_use]
    pub fn to_hex(&self) -> [u8; Self::HEX_LEN] {
        let mut out = [0u8; Self::HEX_LEN];
        for (&b, chunk) in self.0.iter().zip(out.as_chunks_mut::<2>().0.iter_mut()) {
            let hi = usize::from(b >> 4);
            let lo = usize::from(b & 0x0f);
            if let Some((slot0, rest)) = chunk.split_first_mut()
                && let Some(slot1) = rest.first_mut()
                && let (Some(&c0), Some(&c1)) = (HEX_CHARS_LOWER.get(hi), HEX_CHARS_LOWER.get(lo))
            {
                *slot0 = c0;
                *slot1 = c1;
            }
        }
        out
    }

    /// Converts the digest to an uppercase 64-byte ASCII hexadecimal representation on the stack.
    #[must_use]
    pub fn to_hex_upper(&self) -> [u8; Self::HEX_LEN] {
        let mut out = [0u8; Self::HEX_LEN];
        for (&b, chunk) in self.0.iter().zip(out.as_chunks_mut::<2>().0.iter_mut()) {
            let hi = usize::from(b >> 4);
            let lo = usize::from(b & 0x0f);
            if let Some((slot0, rest)) = chunk.split_first_mut()
                && let Some(slot1) = rest.first_mut()
                && let (Some(&c0), Some(&c1)) = (HEX_CHARS_UPPER.get(hi), HEX_CHARS_UPPER.get(lo))
            {
                *slot0 = c0;
                *slot1 = c1;
            }
        }
        out
    }

    /// Parses a 64-character hexadecimal string into a [`WeightDigest`].
    ///
    /// # Errors
    /// Returns [`ParseDigestError::InvalidLength`] if length is not exactly 64, or
    /// [`ParseDigestError::InvalidHex`] if a non-hex character is encountered.
    pub fn parse_hex(s: &str) -> Result<Self, ParseDigestError> {
        if s.len() != Self::HEX_LEN {
            return Err(ParseDigestError::InvalidLength {
                expected: Self::HEX_LEN,
                actual: s.len(),
            });
        }
        let bytes = s.as_bytes();
        let mut out = [0u8; Self::BYTE_LEN];
        for (i, (chunk, slot)) in bytes
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.iter_mut())
            .enumerate()
        {
            let (Some(&hi_byte), Some(&lo_byte)) = (chunk.first(), chunk.get(1)) else {
                return Err(ParseDigestError::InvalidLength {
                    expected: Self::HEX_LEN,
                    actual: s.len(),
                });
            };
            let Some(hi) = decode_hex_nibble(hi_byte) else {
                return Err(ParseDigestError::InvalidHex {
                    char: hi_byte as char,
                    index: i.saturating_mul(2),
                });
            };
            let Some(lo) = decode_hex_nibble(lo_byte) else {
                return Err(ParseDigestError::InvalidHex {
                    char: lo_byte as char,
                    index: i.saturating_mul(2).saturating_add(1),
                });
            };
            *slot = (hi << 4) | lo;
        }
        Ok(Self(out))
    }
}

impl Default for WeightDigest {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Deref for WeightDigest {
    type Target = [u8; Self::BYTE_LEN];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<[u8; Self::BYTE_LEN]> for WeightDigest {
    fn as_ref(&self) -> &[u8; Self::BYTE_LEN] {
        &self.0
    }
}

impl AsRef<[u8]> for WeightDigest {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<[u8; Self::BYTE_LEN]> for WeightDigest {
    fn from(v: [u8; Self::BYTE_LEN]) -> Self {
        Self(v)
    }
}

impl From<WeightDigest> for [u8; WeightDigest::BYTE_LEN] {
    fn from(v: WeightDigest) -> Self {
        v.0
    }
}

impl std::str::FromStr for WeightDigest {
    type Err = ParseDigestError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_hex(s)
    }
}

impl fmt::Display for WeightDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use std::fmt::Write;
        for &b in &self.to_hex() {
            f.write_char(char::from(b))?;
        }
        Ok(())
    }
}

impl fmt::LowerHex for WeightDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use std::fmt::Write;
        for &b in &self.to_hex() {
            f.write_char(char::from(b))?;
        }
        Ok(())
    }
}

impl fmt::UpperHex for WeightDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use std::fmt::Write;
        for &b in &self.to_hex_upper() {
            f.write_char(char::from(b))?;
        }
        Ok(())
    }
}

impl Serialize for WeightDigest {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        if serializer.is_human_readable() {
            let hex = self.to_hex();
            let s = std::str::from_utf8(&hex).map_err(serde::ser::Error::custom)?;
            serializer.serialize_str(s)
        } else {
            serializer.serialize_bytes(&self.0)
        }
    }
}

impl<'de> Deserialize<'de> for WeightDigest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct DigestVisitor;

        impl<'de> serde::de::Visitor<'de> for DigestVisitor {
            type Value = WeightDigest;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 64-character hexadecimal string or 32-byte sequence")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                WeightDigest::parse_hex(v).map_err(serde::de::Error::custom)
            }

            fn visit_bytes<E>(self, v: &[u8]) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                if v.len() == WeightDigest::BYTE_LEN {
                    let mut arr = [0u8; WeightDigest::BYTE_LEN];
                    arr.copy_from_slice(v);
                    Ok(WeightDigest(arr))
                } else {
                    Err(serde::de::Error::invalid_length(v.len(), &self))
                }
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut arr = [0u8; WeightDigest::BYTE_LEN];
                let mut count = 0;
                while let Some(byte) = seq.next_element::<u8>()? {
                    if let Some(slot) = arr.get_mut(count) {
                        *slot = byte;
                        count = count.saturating_add(1);
                    } else {
                        return Err(serde::de::Error::invalid_length(
                            count.saturating_add(1),
                            &self,
                        ));
                    }
                }
                if count != WeightDigest::BYTE_LEN {
                    return Err(serde::de::Error::invalid_length(count, &self));
                }
                Ok(WeightDigest(arr))
            }
        }

        if deserializer.is_human_readable() {
            deserializer.deserialize_any(DigestVisitor)
        } else {
            deserializer.deserialize_bytes(DigestVisitor)
        }
    }
}
