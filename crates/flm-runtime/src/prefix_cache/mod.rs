//! 64-bit rolling hash, prefix matching decision, and config fingerprinting (`docs/design/serve.md` §16.4.7).
//!
//! Reuses KV caches and recurrent SSM states across turns with shared prefixes.

use flm_agent::TokenCount;
use flm_engine::SessionState;
use serde::{Deserialize, Serialize};

use crate::{
    config::{FNV_OFFSET_BASIS_64, FNV_PRIME_64},
    types::SessionId,
};

/// Strongly typed prefix matching decision ensuring recurrence soundness (`docs/design/serve.md` §16.4.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixMatchDecision {
    /// Exact prefix extension: cached history is an exact prefix of prompt tokens.
    Extension {
        /// Number of prompt tokens reused from cached state.
        reused: TokenCount,
    },
    /// Pure-attention truncatable match: model has zero recurrent layers, so the KV cache
    /// can be truncated to `common` tokens and reused directly (`L153.B.3`).
    Truncatable {
        /// Number of common prefix tokens matched (`common_prefix_length`).
        common: usize,
    },
    /// Divergent match: prompt diverged from cached history at some point before the end.
    ///
    /// KDA recurrent state CANNOT be rolled back; state MUST NOT be reused.
    Divergent {
        /// Number of common prefix tokens matched.
        matched: TokenCount,
        /// Total length of the cached session's token history.
        total: TokenCount,
    },
    /// No common prefix tokens matched.
    Miss,
    /// Previously unsuccessful disk lookup (avoids redundant io).
    NegativeCache,
}

impl PrefixMatchDecision {
    /// Returns true if this decision is an exact prefix extension.
    #[must_use]
    pub const fn is_extension(&self) -> bool {
        matches!(self, Self::Extension { .. })
    }

    /// Returns true if this decision is a pure-attention truncatable match (`L153.B.3`).
    #[must_use]
    pub const fn is_truncatable(&self) -> bool {
        matches!(self, Self::Truncatable { .. })
    }

    /// Returns the common prefix length if this decision is `Extension` or `Truncatable` (`L153.B.3`).
    #[must_use]
    pub const fn common_prefix_length(&self) -> Option<usize> {
        match self {
            Self::Extension { reused } => Some(reused.get() as usize),
            Self::Truncatable { common } => Some(*common),
            _ => None,
        }
    }

    /// Returns the number of reused tokens if this is an extension or truncatable match.
    #[must_use]
    pub fn reused_tokens(&self) -> Option<TokenCount> {
        match self {
            Self::Extension { reused } => Some(*reused),
            Self::Truncatable { common } => match u32::try_from(*common) {
                Ok(c) => Some(TokenCount::new(c)),
                Err(err) => {
                    tracing::warn!(error = %err, common = *common, "Truncatable common prefix length overflowed u32");
                    Some(TokenCount::new(u32::MAX))
                }
            },
            _ => None,
        }
    }
}

/// Outcome of a prefix cache search or pinned lookup (`docs/design/serve.md` §16.4.7).
#[derive(Debug, Clone)]
pub struct PrefixMatchOutcome {
    /// Matched session ID if candidate found.
    pub session_id: Option<SessionId>,
    /// Strongly-typed prefix matching decision.
    pub decision: PrefixMatchDecision,
    /// Extracted session state if decision is an Extension.
    pub state: Option<(SessionState, Vec<f32>)>,
    /// Whether the match was from an anchor checkpoint.
    pub is_anchor: bool,
    /// GPU anchor ring slot index if matched anchor is device-resident (`L153.B.1`).
    pub device_slot: Option<usize>,
}

impl PrefixMatchOutcome {
    /// Construct a cache miss outcome with no state.
    #[must_use]
    pub const fn miss() -> Self {
        Self {
            session_id: None,
            decision: PrefixMatchDecision::Miss,
            state: None,
            is_anchor: false,
            device_slot: None,
        }
    }

    /// Returns the number of reused tokens if this outcome is an extension match.
    #[must_use]
    pub fn reused_tokens(&self) -> Option<TokenCount> {
        self.decision.reused_tokens()
    }
}

/// Key under [`flm_common::cache::PrefixCompatibilityKey::active_lora_map`] storing the active adapter digest (`docs/design/training_and_quant.md` §4.11).
pub const ACTIVE_ADAPTER_DIGEST_KEY: &str = "active_adapter_sha256";

/// Canonical value stored in `active_lora_map` when no adapter is active (`None`).
pub const ACTIVE_ADAPTER_NONE_VALUE: &str = "none";

const ADAPTER_TAG_NONE: u8 = 0x00;
const ADAPTER_TAG_ACTIVE: u8 = 0x01;

/// Strong identifier for a fine-tuned `LoRA` / Recover-LoRA adapter (`L80.E.2`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AdapterId(pub String);

impl AdapterId {
    /// Create a new adapter identifier.
    #[must_use]
    pub const fn new(id: String) -> Self {
        Self(id)
    }

    /// Access the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

const MILLI_SCALE_FACTOR: f64 = 1000.0;
const F64_MANTISSA_BITS: u32 = 52;
const F64_EXP_MASK: u64 = 0x7FF;
const F64_EXP_BIAS: u32 = 1023;
const F64_MANTISSA_MASK: u64 = (1_u64 << F64_MANTISSA_BITS) - 1;
const F64_IMPLICIT_BIT: u64 = 1_u64 << F64_MANTISSA_BITS;

/// Adapter scaling factor in thousandths (milli-scale, e.g. 1000 = 1.0) (`L80.E.2`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
pub struct ScaleMilli(pub u32);

impl ScaleMilli {
    /// Create a new scale in thousandths.
    #[must_use]
    pub const fn new(scale_milli: u32) -> Self {
        Self(scale_milli)
    }

    /// Convert a floating-point `scale` into thousandths (`ScaleMilli`) without heap allocation (`L145.D.2`, `L174.C.2`).
    #[must_use]
    pub fn from_scale(scale: f32) -> Self {
        if !scale.is_finite() || scale <= 0.0 {
            return Self(0);
        }
        let rounded = (f64::from(scale) * MILLI_SCALE_FACTOR).round();
        if !rounded.is_finite() || rounded < 1.0 {
            return Self(0);
        }
        if rounded >= f64::from(u32::MAX) {
            return Self(u32::MAX);
        }
        let bits = rounded.to_bits();
        let biased_exp = match u32::try_from((bits >> F64_MANTISSA_BITS) & F64_EXP_MASK) {
            Ok(exp) => exp,
            Err(err) => {
                tracing::debug!(error = %err, "IEEE-754 biased exponent exceeded u32");
                return Self(0);
            }
        };
        let Some(exp) = biased_exp.checked_sub(F64_EXP_BIAS) else {
            return Self(0);
        };
        let Some(shift) = F64_MANTISSA_BITS.checked_sub(exp) else {
            return Self(u32::MAX);
        };
        let sig = (bits & F64_MANTISSA_MASK) | F64_IMPLICIT_BIT;
        match u32::try_from(sig >> shift) {
            Ok(val) => Self(val),
            Err(err) => {
                tracing::debug!(error = %err, "IEEE-754 integer mantissa exceeded u32");
                Self(u32::MAX)
            }
        }
    }

    /// Return the raw scale value.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// 64-bit bitmask indicating which model layers the adapter is active on (`L80.E.2`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
pub struct LayerMask(pub u64);

impl LayerMask {
    /// Create a new layer mask.
    #[must_use]
    pub const fn new(mask: u64) -> Self {
        Self(mask)
    }

    /// Return the raw 64-bit bitmask.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Canonical 32-byte SHA-256 digest of the active `(AdapterId, ScaleMilli, LayerMask)` set (`L75.I.2`, `L80.E.2`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub struct AdapterSetDigest(pub [u8; 32]);

impl AdapterSetDigest {
    /// Canonical all-zero `AdapterSetDigest` when no `LoRA` adapter is active.
    pub const EMPTY: Self = Self([0u8; 32]);

    /// Construct an `AdapterSetDigest` from raw 32 bytes.
    #[must_use]
    pub const fn from_raw(raw: [u8; 32]) -> Self {
        Self(raw)
    }

    /// Return the raw 32-byte digest array by reference.
    #[must_use]
    pub const fn raw(&self) -> &[u8; 32] {
        &self.0
    }

    /// Return the raw 32-byte digest array by value.
    #[must_use]
    pub const fn into_raw(self) -> [u8; 32] {
        self.0
    }

    /// Compute canonical SHA-256 digest from an active `(AdapterId, ScaleMilli, LayerMask)` set (`L80.E.2`).
    #[must_use]
    pub fn from_active_set(active_set: &[(AdapterId, ScaleMilli, LayerMask)]) -> Self {
        if active_set.is_empty() {
            return Self::EMPTY;
        }
        let mut sorted = active_set.to_vec();
        sorted.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut payload = Vec::new();
        for (adapter_id, scale, mask) in sorted {
            payload.extend_from_slice(adapter_id.as_str().as_bytes());
            payload.push(b':');
            payload.extend_from_slice(&scale.get().to_le_bytes());
            payload.push(b':');
            payload.extend_from_slice(&mask.get().to_le_bytes());
            payload.push(b';');
        }
        Self(radix::sha256_digest(&payload))
    }
}

impl std::ops::Deref for AdapterSetDigest {
    type Target = [u8; 32];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<[u8; 32]> for AdapterSetDigest {
    fn from(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }
}

impl From<AdapterSetDigest> for [u8; 32] {
    fn from(digest: AdapterSetDigest) -> Self {
        digest.0
    }
}

impl AsRef<[u8; 32]> for AdapterSetDigest {
    fn as_ref(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Canonical all-zero `AdapterSetDigest` when no `LoRA` adapter is active (`L75.I.2`).
pub const EMPTY_ADAPTER_SET_DIGEST: AdapterSetDigest = AdapterSetDigest::EMPTY;

/// Active `LoRA` / `Recover-LoRA` adapter identity entering the [`RadixKvCache`] and durable.
///
/// prefix-cache key (`docs/design/training_and_quant.md` §4.11, `L74.I.1`, `L75.I.2`).
///
/// An active adapter changes every hidden state it touches, so KV entries produced under one
/// adapter are invalid under another — and under `None`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub enum AdapterIdentity {
    /// No active adapter (`"none"`).
    #[default]
    None,
    /// Active adapter identified by its 32-byte SHA-256 digest.
    Active {
        /// 32-byte SHA-256 digest of the active adapter weights and configuration.
        digest_sha256: [u8; 32],
    },
}

/// Encode a 32-byte digest into a 64-character lowercase hexadecimal string.
#[must_use]
pub(crate) fn hex_encode_32(bytes: &[u8; 32]) -> String {
    let mut hex = String::with_capacity(64);
    for &byte in bytes {
        let hi = char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0');
        let lo = char::from_digit(u32::from(byte & 0x0F), 16).unwrap_or('0');
        hex.push(hi);
        hex.push(lo);
    }
    hex
}

impl AdapterIdentity {
    /// Construct the no-adapter (`None`) identity.
    #[must_use]
    pub const fn none() -> Self {
        Self::None
    }

    /// Construct an active adapter identity from a precomputed 32-byte SHA-256 digest.
    #[must_use]
    pub const fn from_sha256(digest_sha256: [u8; 32]) -> Self {
        Self::Active { digest_sha256 }
    }

    /// Construct an [`AdapterIdentity`] from a 32-byte [`AdapterSetDigest`] (`[0u8; 32]` maps to `None`, `L75.I.2`).
    #[must_use]
    pub fn from_digest(digest: AdapterSetDigest) -> Self {
        if digest == EMPTY_ADAPTER_SET_DIGEST {
            Self::None
        } else {
            Self::Active {
                digest_sha256: digest.into_raw(),
            }
        }
    }

    /// Return the 32-byte [`AdapterSetDigest`] for this identity (`EMPTY_ADAPTER_SET_DIGEST` when `None`, `L75.I.2`).
    #[must_use]
    pub const fn digest(self) -> AdapterSetDigest {
        match self {
            Self::None => EMPTY_ADAPTER_SET_DIGEST,
            Self::Active { digest_sha256 } => AdapterSetDigest(digest_sha256),
        }
    }

    /// Construct an active adapter identity by computing the SHA-256 digest of raw adapter bytes.
    #[must_use]
    pub fn from_adapter_bytes(bytes: &[u8]) -> Self {
        Self::Active {
            digest_sha256: radix::sha256_digest(bytes),
        }
    }

    /// Returns `true` when an adapter is active.
    #[must_use]
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Active { .. })
    }

    /// Returns the 32-byte SHA-256 digest if an adapter is active.
    #[must_use]
    pub const fn digest_sha256(&self) -> Option<&[u8; 32]> {
        match self {
            Self::None => None,
            Self::Active { digest_sha256 } => Some(digest_sha256),
        }
    }

    /// Returns the 33-byte canonical tag representation (`0x00` + 32 zeros for `None`, `0x01` + 32-byte digest for `Active`).
    #[must_use]
    pub const fn domain_tag_bytes(self) -> [u8; 33] {
        match self {
            Self::None => [ADAPTER_TAG_NONE; 33],
            Self::Active { digest_sha256 } => {
                let [
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                    b8,
                    b9,
                    b10,
                    b11,
                    b12,
                    b13,
                    b14,
                    b15,
                    b16,
                    b17,
                    b18,
                    b19,
                    b20,
                    b21,
                    b22,
                    b23,
                    b24,
                    b25,
                    b26,
                    b27,
                    b28,
                    b29,
                    b30,
                    b31,
                ] = digest_sha256;
                [
                    ADAPTER_TAG_ACTIVE,
                    b0,
                    b1,
                    b2,
                    b3,
                    b4,
                    b5,
                    b6,
                    b7,
                    b8,
                    b9,
                    b10,
                    b11,
                    b12,
                    b13,
                    b14,
                    b15,
                    b16,
                    b17,
                    b18,
                    b19,
                    b20,
                    b21,
                    b22,
                    b23,
                    b24,
                    b25,
                    b26,
                    b27,
                    b28,
                    b29,
                    b30,
                    b31,
                ]
            }
        }
    }

    /// Returns `"none"` when inactive or the 64-character lowercase hex SHA-256 digest when active.
    #[must_use]
    pub fn canonical_value(self) -> String {
        match self {
            Self::None => ACTIVE_ADAPTER_NONE_VALUE.to_owned(),
            Self::Active { digest_sha256 } => hex_encode_32(&digest_sha256),
        }
    }

    /// Record this adapter identity into `key.active_lora_map` under [`ACTIVE_ADAPTER_DIGEST_KEY`].
    pub fn apply_to_compatibility_key(self, key: &mut PrefixCompatibilityKey) {
        key.active_lora_map
            .insert(ACTIVE_ADAPTER_DIGEST_KEY.to_owned(), self.canonical_value());
    }

    /// Return a copy of `key` updated with this [`AdapterIdentity`].
    #[must_use]
    pub fn with_compatibility_key(self, key: &PrefixCompatibilityKey) -> PrefixCompatibilityKey {
        let mut updated = key.clone();
        self.apply_to_compatibility_key(&mut updated);
        updated
    }

    /// Extract the [`AdapterIdentity`] recorded in `key.active_lora_map`.
    #[must_use]
    pub fn from_compatibility_key(key: &PrefixCompatibilityKey) -> Self {
        if let Some(val) = key.active_lora_map.get(ACTIVE_ADAPTER_DIGEST_KEY) {
            if val == ACTIVE_ADAPTER_NONE_VALUE {
                return Self::None;
            }
            if val.len() == 64 {
                let mut digest = [0_u8; 32];
                let bytes = val.as_bytes();
                let mut ok = true;
                for (i, slot) in digest.iter_mut().enumerate() {
                    let hi = bytes.get(i * 2).and_then(|&c| match c {
                        b'0'..=b'9' => Some(c - b'0'),
                        b'a'..=b'f' => Some(c - b'a' + 10),
                        b'A'..=b'F' => Some(c - b'A' + 10),
                        _ => None,
                    });
                    let lo = bytes.get(i * 2 + 1).and_then(|&c| match c {
                        b'0'..=b'9' => Some(c - b'0'),
                        b'a'..=b'f' => Some(c - b'a' + 10),
                        b'A'..=b'F' => Some(c - b'A' + 10),
                        _ => None,
                    });
                    if let (Some(h), Some(l)) = (hi, lo) {
                        *slot = (h << 4) | l;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return Self::Active {
                        digest_sha256: digest,
                    };
                }
            }
            return Self::from_adapter_bytes(val.as_bytes());
        }
        if key.active_lora_map.is_empty() {
            Self::None
        } else {
            let mut buf = Vec::new();
            for (k, v) in &key.active_lora_map {
                buf.extend_from_slice(k.as_bytes());
                buf.push(b'=');
                buf.extend_from_slice(v.as_bytes());
                buf.push(b';');
            }
            Self::from_adapter_bytes(&buf)
        }
    }
}

/// 64-bit fingerprint paired with its 32-byte SHA-256 [`AdapterSetDigest`] identifying model.
///
/// configuration, weights, `LoRA` adapter, quantization, and max context (`docs/design/serve.md` §16.4.7, `docs/design/prefix_cache.md` §10.6 `AC-PC-12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(from = "u64", into = "u64")]
pub struct ConfigFingerprint {
    raw: u64,
    adapter_digest: AdapterSetDigest,
    has_active_adapter: bool,
}

impl Default for ConfigFingerprint {
    fn default() -> Self {
        Self::empty()
    }
}

impl From<u64> for ConfigFingerprint {
    fn from(raw: u64) -> Self {
        Self::from_raw(raw)
    }
}

impl From<ConfigFingerprint> for u64 {
    fn from(fp: ConfigFingerprint) -> Self {
        fp.raw
    }
}

impl ConfigFingerprint {
    /// Create an empty configuration fingerprint initialized with the FNV offset basis and [`EMPTY_ADAPTER_SET_DIGEST`].
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            raw: FNV_OFFSET_BASIS_64,
            adapter_digest: EMPTY_ADAPTER_SET_DIGEST,
            has_active_adapter: false,
        }
    }

    /// Construct a fingerprint from a raw 64-bit value, deriving a full 32-byte SHA-256 [`AdapterSetDigest`] when non-empty.
    #[must_use]
    pub fn from_raw(raw: u64) -> Self {
        let adapter_digest = if raw == 0 || raw == FNV_OFFSET_BASIS_64 {
            EMPTY_ADAPTER_SET_DIGEST
        } else {
            AdapterSetDigest(radix::sha256_digest(&raw.to_le_bytes()))
        };
        Self {
            raw,
            adapter_digest,
            has_active_adapter: false,
        }
    }

    /// Construct a fingerprint from a raw 64-bit value and an explicit 32-byte SHA-256 [`AdapterSetDigest`].
    #[must_use]
    pub fn with_adapter_digest(raw: u64, adapter_digest: AdapterSetDigest) -> Self {
        let has_active_adapter = adapter_digest != EMPTY_ADAPTER_SET_DIGEST;
        Self {
            raw,
            adapter_digest,
            has_active_adapter,
        }
    }

    /// Return the raw 64-bit fingerprint value.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.raw
    }

    /// Return the 32-byte SHA-256 [`AdapterSetDigest`] associated with this configuration (`AC-PC-12`).
    #[must_use]
    pub const fn adapter_digest(self) -> AdapterSetDigest {
        self.adapter_digest
    }

    /// Returns `true` when an active `LoRA` adapter set was folded into this fingerprint (`L179.A`).
    #[must_use]
    pub const fn has_active_adapter(self) -> bool {
        self.has_active_adapter
    }

    /// Incorporate an active [`AdapterIdentity`] (and its 32-byte [`AdapterSetDigest`]) into this
    /// fingerprint if not already bound to the exact same digest (`L179.A`).
    #[must_use]
    pub fn with_mixed_adapter(self, adapter: AdapterIdentity) -> Self {
        if !adapter.is_active() {
            return self;
        }
        let target_digest = adapter.digest();
        if self.has_active_adapter && self.adapter_digest == target_digest {
            return self;
        }
        let mixed = PrefixHash::new(self.raw).extend_adapter(adapter);
        Self {
            raw: mixed.get(),
            adapter_digest: target_digest,
            has_active_adapter: true,
        }
    }

    /// Compute fingerprint covering model configuration, `LoRA` adapter, quantization, and max context.
    #[must_use]
    pub fn from_config(
        config: &flm_model::ModelConfig,
        lora_adapter: Option<&str>,
        quantization: Option<&str>,
        max_context: usize,
    ) -> Self {
        let adapter = lora_adapter.map_or(AdapterIdentity::None, |s| {
            AdapterIdentity::from_adapter_bytes(s.as_bytes())
        });
        Self::from_config_with_adapter(config, adapter, quantization, max_context)
    }

    /// Compute fingerprint covering model configuration, strongly typed [`AdapterIdentity`], quantization, and max context.
    #[must_use]
    pub fn from_config_with_adapter(
        config: &flm_model::ModelConfig,
        adapter: AdapterIdentity,
        quantization: Option<&str>,
        max_context: usize,
    ) -> Self {
        let mut h = PrefixHash::from_adapter(adapter);
        h = h.extend_usize(config.num_hidden_layers);
        h = h.extend_usize(config.vocab_size);
        h = h.extend_usize(config.hidden_size);
        h = h.extend_usize(config.intermediate_size);
        h = h.extend_usize(config.num_experts);
        h = h.extend_usize(config.num_experts_per_tok);
        h = h.extend_usize(config.max_position_embeddings);
        h = h.extend_usize(max_context);
        if let Some(quant) = quantization {
            for &b in quant.as_bytes() {
                h = h.extend(u32::from(b));
            }
        }
        let adapter_digest = if adapter.is_active() {
            adapter.digest()
        } else {
            AdapterSetDigest(radix::sha256_digest(&h.get().to_le_bytes()))
        };
        Self {
            raw: h.get(),
            adapter_digest,
            has_active_adapter: adapter.is_active(),
        }
    }
}

/// 64-bit rolling hash representing token sequence prefixes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub struct PrefixHash(u64);

impl PrefixHash {
    /// Wrap a raw 64-bit prefix hash value.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Create an empty prefix hash initialized with the 64-bit FNV offset basis.
    #[must_use]
    pub const fn empty() -> Self {
        Self(FNV_OFFSET_BASIS_64)
    }

    /// Seed a [`PrefixHash`] from the active [`AdapterIdentity`] (`docs/design/training_and_quant.md` §4.11).
    #[must_use]
    pub const fn from_adapter(adapter: AdapterIdentity) -> Self {
        Self::empty().extend_adapter(adapter)
    }

    /// Incorporate an [`AdapterIdentity`] domain tag into the rolling hash.
    #[must_use]
    pub const fn extend_adapter(self, adapter: AdapterIdentity) -> Self {
        let tag = adapter.domain_tag_bytes();
        let mut h = self.0;
        let mut rest: &[u8] = &tag;
        while let [b, tail @ ..] = rest {
            h ^= *b as u64;
            h = h.wrapping_mul(FNV_PRIME_64);
            rest = tail;
        }
        Self(h)
    }

    /// Extend the rolling hash by incorporating a single 32-bit token.
    #[must_use]
    pub const fn extend(self, token: u32) -> Self {
        let [b0, b1, b2, b3] = token.to_le_bytes();
        let mut h = self.0;
        h ^= b0 as u64;
        h = h.wrapping_mul(FNV_PRIME_64);
        h ^= b1 as u64;
        h = h.wrapping_mul(FNV_PRIME_64);
        h ^= b2 as u64;
        h = h.wrapping_mul(FNV_PRIME_64);
        h ^= b3 as u64;
        h = h.wrapping_mul(FNV_PRIME_64);
        Self(h)
    }

    /// Incrementally extend the rolling hash across a slice of newly appended 32-bit tokens (`L174.C.2`).
    #[must_use]
    pub const fn extend_tokens(mut self, new_tokens: &[u32]) -> Self {
        let mut rest = new_tokens;
        while let [token, tail @ ..] = rest {
            self = self.extend(*token);
            rest = tail;
        }
        self
    }

    /// Extend the rolling hash by incorporating a `usize` value.
    #[must_use]
    pub fn extend_usize(self, val: usize) -> Self {
        let mut h = self.0;
        for &b in &val.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME_64);
        }
        Self(h)
    }

    /// Compute the prefix hash for a slice of token IDs under `AdapterIdentity::None`.
    #[must_use]
    pub const fn from_tokens(tokens: &[u32]) -> Self {
        Self::from_tokens_with_adapter(AdapterIdentity::None, tokens)
    }

    /// Compute the prefix hash for a slice of token IDs scoped to `adapter`.
    #[must_use]
    pub const fn from_tokens_with_adapter(adapter: AdapterIdentity, tokens: &[u32]) -> Self {
        Self::from_adapter(adapter).extend_tokens(tokens)
    }

    /// Return the raw 64-bit hash integer.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Return the raw 64-bit hash integer as a `u64`.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Strongly typed radix-tree edge key `(PrefixHash, TokenId, AdapterSetDigest)` (`L180.F`).
///
/// Ensures KV blocks evaluated under `LoRA` adapter set `A` can never be matched or forked
/// by a request with adapter set `B` or empty `[]`, and edges from distinct parent prefixes
/// never collide.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixEdgeKey {
    /// Rolling prefix hash of the parent prefix prior to `token_id`.
    pub parent_hash: PrefixHash,
    /// Outgoing token identifier along this radix edge.
    pub token_id: flm_common::TokenId,
    /// Active `LoRA` adapter set digest scoping this transition.
    pub adapter_digest: AdapterSetDigest,
}

impl RadixEdgeKey {
    /// Construct a new strongly typed `(parent_hash, token_id, adapter_digest)` radix edge key.
    #[must_use]
    pub const fn new(
        parent_hash: PrefixHash,
        token_id: flm_common::TokenId,
        adapter_digest: AdapterSetDigest,
    ) -> Self {
        Self {
            parent_hash,
            token_id,
            adapter_digest,
        }
    }
}

/// Strongly typed radix-tree block node key `(PrefixHash, AdapterSetDigest, PrincipalScope)` (`L180.F`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixNodeKey {
    /// Cumulative rolling prefix hash at the 16-token block boundary.
    pub prefix_hash: PrefixHash,
    /// Active `LoRA` adapter set digest under which the block was computed.
    pub adapter_digest: AdapterSetDigest,
    /// Principal security scope owning the block.
    pub scope: crate::types::PrincipalScope,
}

impl RadixNodeKey {
    /// Construct a new scoped block node key.
    #[must_use]
    pub const fn new(
        prefix_hash: PrefixHash,
        adapter_digest: AdapterSetDigest,
        scope: crate::types::PrincipalScope,
    ) -> Self {
        Self {
            prefix_hash,
            adapter_digest,
            scope,
        }
    }
}

/// Compute rolling prefix hashes for all prefix lengths of the given token slice.
///
/// Returns a vector of length `tokens.len` where index `i` contains the hash of `tokens[..=i]`.
#[must_use]
pub fn compute_rolling_prefix_hashes(tokens: &[u32]) -> Vec<PrefixHash> {
    let mut hashes = Vec::with_capacity(tokens.len());
    let mut current = PrefixHash::from_adapter(AdapterIdentity::None);
    for &t in tokens {
        current = current.extend(t);
        hashes.push(current);
    }
    hashes
}

/// Find the longest common prefix match between `prompt_tokens` and a candidate `candidate_tokens`.
///
/// Returns the number of matching tokens from the start.
#[must_use]
pub fn common_prefix_length(prompt_tokens: &[u32], candidate_tokens: &[u32]) -> usize {
    let max_len = prompt_tokens.len().min(candidate_tokens.len());
    let mut matched = 0;
    while matched < max_len {
        let p_tok = prompt_tokens.get(matched);
        let c_tok = candidate_tokens.get(matched);
        if p_tok == c_tok && p_tok.is_some() {
            matched = matched.saturating_add(1);
        } else {
            break;
        }
    }
    matched
}

/// Compute the first differing token index between candidate cached history and prompt tokens (`L153.F.2`).
#[must_use]
pub fn first_divergence_index(cached: &[u32], prompt: &[u32]) -> u32 {
    let min_len = cached.len().min(prompt.len());
    let diff = cached
        .iter()
        .zip(prompt.iter())
        .position(|(a, b)| a != b)
        .unwrap_or(min_len);
    match u32::try_from(diff) {
        Ok(idx) => idx,
        Err(err) => {
            tracing::warn!(error = %err, diff, "Divergence index overflowed u32");
            u32::MAX
        }
    }
}

/// Classify the prefix match decision between cached history and a new prompt (`docs/design/serve.md` §16.4.7).
///
/// Ensures the extension-only recurrence invariant is strictly checked.
#[must_use]
pub fn classify_prefix_match(history: &[u32], prompt: &[u32]) -> PrefixMatchDecision {
    let matched = common_prefix_length(history, prompt);
    let matched_u32 = match u32::try_from(matched) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, matched, "Matched token count overflowed u32");
            u32::MAX
        }
    };
    let total_u32 = match u32::try_from(history.len()) {
        Ok(c) => c,
        Err(err) => {
            tracing::warn!(error = %err, history_len = history.len(), "History token count overflowed u32");
            u32::MAX
        }
    };

    if matched == 0 {
        tracing::trace!(
            history_len = history.len(),
            prompt_len = prompt.len(),
            "Prefix match miss: zero matching tokens"
        );
        PrefixMatchDecision::Miss
    } else if matched == history.len() && history.len() <= prompt.len() {
        PrefixMatchDecision::Extension {
            reused: TokenCount::new(matched_u32),
        }
    } else {
        tracing::debug!(
            matched = matched_u32,
            total = total_u32,
            "Prefix match divergent: common prefix truncated or diverging"
        );
        PrefixMatchDecision::Divergent {
            matched: TokenCount::new(matched_u32),
            total: TokenCount::new(total_u32),
        }
    }
}

/// Returns `true` only when `spec` has `0` recurrent KDA/SSM/short-conv layers (`L153.B.3`).
#[must_use]
pub fn supports_truncatable_prefix_recovery(spec: &flm_common::ModelSpec) -> bool {
    !spec.layers.is_empty()
        && !spec
            .layers
            .iter()
            .any(|layer| matches!(layer.attention, flm_common::AttentionKind::Kda))
}

/// Classify prefix match decision aware of `ModelSpec` recurrence capabilities (`L153.B.3`).
///
/// Pure-attention models (`supports_truncatable_prefix_recovery(spec) == true`) upgrade a
/// non-empty `Divergent` suffix match into `PrefixMatchDecision::Truncatable { common }`,
/// whereas hybrid KDA models always return `PrefixMatchDecision::Divergent`.
#[must_use]
pub fn classify_prefix_match_for_spec(
    spec: &flm_common::ModelSpec,
    history: &[u32],
    prompt: &[u32],
) -> PrefixMatchDecision {
    let decision = classify_prefix_match(history, prompt);
    match decision {
        PrefixMatchDecision::Divergent { matched, .. }
            if matched.get() > 0 && supports_truncatable_prefix_recovery(spec) =>
        {
            PrefixMatchDecision::Truncatable {
                common: matched.get() as usize,
            }
        }
        other => other,
    }
}

const WARN_SYNC_GPU_BEFORE_TRUNCATE_FAILED: &str =
    "Failed to sync GPU device buffers before truncating pure-attention session";

/// Truncate a pure-attention session's append-only KV caches and token history to `common_prefix_length` (`L153.B.3`).
///
/// Returns `false` without mutating `state` if `spec` or `state` contains any recurrent KDA layers.
pub fn truncate_pure_attention_session_to_prefix(
    spec: &flm_common::ModelSpec,
    state: &mut SessionState,
    common_prefix_length: usize,
) -> bool {
    if !supports_truncatable_prefix_recovery(spec) {
        return false;
    }
    if state
        .model_state
        .layers
        .iter()
        .any(|layer| matches!(layer, flm_model::model::LayerState::Kda { .. }))
    {
        return false;
    }
    let has_wrapped_ring_layer = state.model_state.layers.iter().any(|layer| {
        if let flm_model::model::LayerState::Gqa(cache) = layer {
            matches!(
                cache.effective_layout(cache.max_seq_len),
                flm_model::modules::gqa::KvLayout::Ring { window, .. }
                    if window > 0 && cache.len() > cache.physical_capacity(cache.max_seq_len)
            )
        } else {
            false
        }
    });
    if state.gpu_state.is_some() && has_wrapped_ring_layer {
        if let Err(err) = state.sync_device_to_host_if_dirty() {
            tracing::warn!(error = %err, "{WARN_SYNC_GPU_BEFORE_TRUNCATE_FAILED}");
            return false;
        }
        state.detach_device_state();
    }
    let target_len = common_prefix_length.min(state.token_history.len());
    let lens = vec![Some(target_len); state.model_state.layers.len()];
    state.model_state.truncate_attention_caches(&lens);
    state.token_history.truncate(target_len);
    state.step = target_len;
    true
}
/// Prefix cache storage and zero-`RssAnon` mmap management (`L43.5`).
pub mod cache;
/// Prefix Io Backend
pub mod io;
/// Disk-backed persistence for pre-generation anchors across restarts (`L153.H.3`).
pub mod persistent_anchor;
/// Unified Hybrid GQA + KDA Recurrent Radix-Tree Prefix Cache (`L49.1`).
pub mod radix;
/// Radix splits module.
pub mod radix_splits;
/// Rolling double-buffered safetensors ring and checkpoint restoration (`L103.I.1`).
pub mod rolling;
/// Lock-free read-sharded radix prefix cache (`L152.D.1`).
pub mod sharded;

pub use cache::{
    BoundPrefixCompatibilityKey, PrefixCache, PrefixCacheEntry, PrefixCacheError,
    PrefixEntryStorage, compute_model_compat_key, default_prefix_compatibility_key,
};
pub use flm_common::types::WeightDigest;
pub use io::{
    MAX_PREFIX_RELOAD_HEAP_DELTA_BYTES, OPFS_REUSABLE_CHUNK_BYTES, PREFIX_RELOAD_ALIGNMENT_BYTES,
    PrefixCheckpointLayout, PrefixCheckpointLayoutError, PrefixIoBackend, PrefixReloadStats,
    reload_prefix_into_device_slice, save_prefix_safetensors, stream_prefix_payload_chunks,
};
pub use persistent_anchor::{
    PREGEN_ANCHOR_FILE_EXT, PREGEN_ANCHOR_FILE_PREFIX, PersistedPregenAnchor,
    PersistentPregenAnchorStore, PregenAnchorResumeOutcome, load_persisted_pregen_anchor,
    persist_pregen_anchor_to_disk, resume_session_from_persisted_pregen_anchor,
};
pub use radix::{
    DEFAULT_KV_PAGE_FLOATS, DEFAULT_MOE_NUM_EXPERTS, DEFAULT_MOE_TOP_K, HybridPrefillPassResult,
    HybridPrefixNode, InteriorKdaSnapshot, KDA_CHECKPOINT_STRIDE_BLOCKS, KDA_STRIDE_TOKENS,
    KvPageBlock, KvSnapshotStore, MAX_TARGET_RESTORE_MS, MEDIA_KEY_TAG, MediaTokenSpan,
    PRE_THINKING_SUFFIX_TOKENS, PageDigest, PendingBranchSnapshot, PrefillStreamingMode,
    PrefixCompatibilityKey, PrerouterRouteTable, RADIX_BLOCK_TOKENS, RadixKvCache,
    RadixPrefixLease, RecurrentSnapshotSplits, RecurrentStateCheckpoint, SharedSessionSnapshot,
    advance_kda_recurrent_segment, clamp_seed_token_offset, effective_key_tokens, fold_sha256_pos,
    inside_atomic_media_item, rewind_atomic_media_offset, select_recovery_streaming_mode,
};
pub use radix_splits::{
    LinearPrefixLookupResult, compute_rolling_prefix_hashes_with_adapter,
    select_deepest_anchor_binary_search,
};
pub use rolling::{
    CheckpointSyncMode, PREFIX_RING_SLOT_COUNT, RollingPrefixCheckpoint, RollingPrefixRing,
    validate_turn_id,
};
pub use sharded::{RadixShardMetrics, ShardedRadixConfig, ShardedRadixKvCache};
