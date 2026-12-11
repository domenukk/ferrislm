#![forbid(unsafe_code)]
//! `[memory]` configuration section (`docs/design/memory_budget_and_hot_path.md` §1.1, Track L75.G.1).
//!
//! Defines strongly typed `ByteSize`, `UnitFraction`, and `MemoryConfig` for configuring per-device
//! expert residency, KV cache, host reserve, and IO staging memory budgets.

use std::{fmt, hash::Hash, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::error::ConfigError;

/// Default fraction of the measured usable budget allocated to GPU-resident expert bundles (`0.75`).
pub const DEFAULT_EXPERT_CACHE_FRACTION: f64 = 0.75;

/// Minimum host RAM reserve watermark in bytes (`256 MiB`).
pub const MIN_HOST_RESERVE_BYTES: u64 = 256 * 1024 * 1024;

/// Bytes per Kibibyte (`1024`).
pub const KIB_BYTES: u64 = 1024;

/// Bytes per Mebibyte (`1024 * 1024`).
pub const MIB_BYTES: u64 = 1024 * 1024;

/// Bytes per Gibibyte (`1024 * 1024 * 1024`).
pub const GIB_BYTES: u64 = 1024 * 1024 * 1024;

const TWO_POW_32_F64: f64 = 4_294_967_296.0;
const F64_SIGN_SHIFT: u32 = 63;
const F64_EXP_SHIFT: u32 = 52;
const F64_EXP_MASK: u64 = 0x7ff;
const F64_EXP_BIAS: u64 = 1_023;
const F64_MANTISSA_BITS: u64 = 52;
const F64_IMPLICIT_ONE: u64 = 1_u64 << F64_MANTISSA_BITS;
const F64_MANTISSA_MASK: u64 = F64_IMPLICIT_ONE - 1;
const U64_BIT_WIDTH: u64 = 64;

/// Converts `v` to `f64` via high and low `u32` halves without lossy `as` casts.
#[must_use]
pub fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * TWO_POW_32_F64 + f64::from(lo)
}

/// Converts `v` to `u64` with IEEE-754 truncating saturation (`<= 0.0` and `NaN` yield `0`,
/// `>= 2^64` and `+inf` yield [`u64::MAX`]) without lossy `as` casts.
#[must_use]
pub const fn f64_to_u64_saturating(v: f64) -> u64 {
    if v.is_nan() {
        return 0;
    }
    let bits = v.to_bits();
    if (bits >> F64_SIGN_SHIFT) != 0 {
        return 0;
    }
    let biased_exp = (bits >> F64_EXP_SHIFT) & F64_EXP_MASK;
    if biased_exp < F64_EXP_BIAS {
        return 0;
    }
    let exp = biased_exp - F64_EXP_BIAS;
    if exp >= U64_BIT_WIDTH {
        return u64::MAX;
    }
    let significand = (bits & F64_MANTISSA_MASK) | F64_IMPLICIT_ONE;
    if exp >= F64_MANTISSA_BITS {
        significand << (exp - F64_MANTISSA_BITS)
    } else {
        significand >> (F64_MANTISSA_BITS - exp)
    }
}

/// Dotted configuration key for `expert_cache_max_bytes`.
pub const KEY_EXPERT_CACHE_MAX_BYTES: &str = "memory.expert_cache_max_bytes";
/// Dotted configuration key for `expert_cache_fraction`.
pub const KEY_EXPERT_CACHE_FRACTION: &str = "memory.expert_cache_fraction";
/// Dotted configuration key for `kv_cache_max_bytes`.
pub const KEY_KV_CACHE_MAX_BYTES: &str = "memory.kv_cache_max_bytes";
/// Dotted configuration key for `host_reserve_bytes`.
pub const KEY_HOST_RESERVE_BYTES: &str = "memory.host_reserve_bytes";
/// Dotted configuration key for `io_staging_bytes`.
pub const KEY_IO_STAGING_BYTES: &str = "memory.io_staging_bytes";
/// Dotted configuration key for `sessions`.
pub const KEY_SESSIONS: &str = "memory.sessions";
/// Dotted configuration key for `mode` (`MemoryCoexistenceMode`, `L115.E.1`).
pub const KEY_MEMORY_MODE: &str = "memory.mode";
/// Dotted configuration key for `max_total_bytes` (`--max-ram`, `L115.E.1`).
pub const KEY_MAX_TOTAL_BYTES: &str = "memory.max_total_bytes";

/// Canonical environment variable for explicit maximum context length (`[backends.local].max_context`).
pub const ENV_FLM_MAX_CONTEXT: &str = "FLM_MAX_CONTEXT";
/// Canonical environment variable for explicit prefill batch / chunk size (`--batch-size`).
pub const ENV_FLM_BATCH_SIZE: &str = "FLM_BATCH_SIZE";
/// Canonical environment variable for total inference memory ceiling (`[memory].max_total_bytes`).
pub const ENV_FLM_MAX_RAM: &str = "FLM_MAX_RAM";
/// Canonical environment variable for minimum host RAM reserve (`[memory].host_reserve_bytes`).
pub const ENV_FLM_LEAVE_FREE_RAM: &str = "FLM_LEAVE_FREE_RAM";
/// Canonical environment variable for memory coexistence policy (`[memory].mode`).
pub const ENV_FLM_MEMORY_MODE: &str = "FLM_MEMORY_MODE";
/// Canonical environment variable for companion speculative draft model (`[speculative].draft_model`).
pub const ENV_FLM_MODEL_DRAFT: &str = "FLM_MODEL_DRAFT";

/// Canonical CLI flag for explicit context length (`--ctx-size`).
pub const FLAG_CTX_SIZE: &str = "--ctx-size";
/// Canonical CLI `=`-prefix flag for explicit context length (`--ctx-size=`).
pub const FLAG_CTX_SIZE_EQ: &str = "--ctx-size=";
/// Canonical CLI flag for explicit prefill batch size (`--batch-size`).
pub const FLAG_BATCH_SIZE: &str = "--batch-size";
/// Canonical CLI `=`-prefix flag for explicit prefill batch size (`--batch-size=`).
pub const FLAG_BATCH_SIZE_EQ: &str = "--batch-size=";
/// Canonical CLI flag for total inference RAM ceiling (`--max-ram`).
pub const FLAG_MAX_RAM: &str = "--max-ram";
/// Canonical CLI `=`-prefix flag for total inference RAM ceiling (`--max-ram=`).
pub const FLAG_MAX_RAM_EQ: &str = "--max-ram=";
/// Canonical CLI flag for minimum host RAM kept free (`--leave-free-ram`).
pub const FLAG_LEAVE_FREE_RAM: &str = "--leave-free-ram";
/// Canonical CLI `=`-prefix flag for minimum host RAM kept free (`--leave-free-ram=`).
pub const FLAG_LEAVE_FREE_RAM_EQ: &str = "--leave-free-ram=";
/// Canonical CLI flag for memory coexistence policy (`--memory-mode`).
pub const FLAG_MEMORY_MODE: &str = "--memory-mode";
/// Canonical CLI `=`-prefix flag for memory coexistence policy (`--memory-mode=`).
pub const FLAG_MEMORY_MODE_EQ: &str = "--memory-mode=";
/// Canonical CLI flag for companion speculative draft model (`--model-draft`).
pub const FLAG_MODEL_DRAFT: &str = "--model-draft";
/// Canonical CLI `=`-prefix flag for companion speculative draft model (`--model-draft=`).
pub const FLAG_MODEL_DRAFT_EQ: &str = "--model-draft=";

/// Minimum available host RAM (`4 GiB`) to recommend the `Small` (`~4B`) local model tier.
pub const MIN_RAM_BYTES_LOCAL_SMALL_TIER: u64 = 4 * GIB_BYTES;
/// Minimum available host RAM (`6 GiB`) to recommend the `Medium` (`~8B`) local model tier.
pub const MIN_RAM_BYTES_LOCAL_MEDIUM_TIER: u64 = 6 * GIB_BYTES;
/// Minimum available host RAM (`12 GiB`) to recommend the `XLarge` (`~35B` streamed MoE) local model tier.
pub const MIN_RAM_BYTES_LOCAL_XLARGE_TIER: u64 = 12 * GIB_BYTES;

/// Maps available host RAM bytes to the recommended local [`crate::ModelTierSlot`] (`SSOT` for `flm init` and FFI probing).
#[must_use]
pub const fn recommend_local_tier_for_ram_bytes(
    available_ram_bytes: u64,
) -> crate::tiers::ModelTierSlot {
    if available_ram_bytes >= MIN_RAM_BYTES_LOCAL_XLARGE_TIER {
        crate::tiers::ModelTierSlot::XLarge
    } else if available_ram_bytes >= MIN_RAM_BYTES_LOCAL_MEDIUM_TIER {
        crate::tiers::ModelTierSlot::Medium
    } else if available_ram_bytes >= MIN_RAM_BYTES_LOCAL_SMALL_TIER {
        crate::tiers::ModelTierSlot::Small
    } else {
        crate::tiers::ModelTierSlot::Tiny
    }
}

/// Strongly typed byte count supporting human-readable TOML strings (`"6 GiB"`, `"256 MiB"`) and integer byte literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ByteSize(pub u64);

impl ByteSize {
    /// Create a [`ByteSize`] from raw bytes.
    #[must_use]
    pub const fn from_bytes(bytes: u64) -> Self {
        Self(bytes)
    }

    /// Create a [`ByteSize`] from Mebibytes (`MiB`).
    #[must_use]
    pub const fn mib(mib: u64) -> Self {
        Self(mib.saturating_mul(MIB_BYTES))
    }

    /// Create a [`ByteSize`] from Gibibytes (`GiB`).
    #[must_use]
    pub const fn gib(gib: u64) -> Self {
        Self(gib.saturating_mul(GIB_BYTES))
    }

    /// Return the underlying count in bytes.
    #[must_use]
    pub const fn as_bytes(self) -> u64 {
        self.0
    }
}

impl From<u64> for ByteSize {
    fn from(bytes: u64) -> Self {
        Self(bytes)
    }
}

impl From<ByteSize> for u64 {
    fn from(size: ByteSize) -> Self {
        size.0
    }
}

impl fmt::Display for ByteSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let b = self.0;
        if b > 0 && b.is_multiple_of(GIB_BYTES) {
            write!(f, "{} GiB", b.div_euclid(GIB_BYTES))
        } else if b > 0 && b.is_multiple_of(MIB_BYTES) {
            write!(f, "{} MiB", b.div_euclid(MIB_BYTES))
        } else if b > 0 && b.is_multiple_of(KIB_BYTES) {
            write!(f, "{} KiB", b.div_euclid(KIB_BYTES))
        } else {
            write!(f, "{b} B")
        }
    }
}

impl FromStr for ByteSize {
    type Err = ConfigError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim();
        if s.is_empty() {
            return Err(ConfigError::InvalidValue {
                key: "memory".to_owned(),
                value: raw.to_owned(),
                expected: "a byte count such as '6 GiB', '256 MiB', or an integer".to_owned(),
            });
        }
        match s.parse::<u64>() {
            Ok(exact) => return Ok(Self(exact)),
            Err(_not_plain_int) => {}
        }
        let split_pos = s
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(s.len());
        let (num_part, unit_part) = s.split_at(split_pos);
        let value =
            num_part
                .trim()
                .parse::<f64>()
                .map_err(|_unused| ConfigError::InvalidValue {
                    key: "memory".to_owned(),
                    value: raw.to_owned(),
                    expected: "a positive number followed by B, KiB, MiB, or GiB".to_owned(),
                })?;
        if !value.is_finite() || value < 0.0 {
            return Err(ConfigError::InvalidValue {
                key: "memory".to_owned(),
                value: raw.to_owned(),
                expected: "a non-negative finite byte count".to_owned(),
            });
        }
        let multiplier: u64 = match unit_part.trim().to_ascii_lowercase().as_str() {
            "" | "b" | "byte" | "bytes" => 1,
            "k" | "kb" | "kib" => KIB_BYTES,
            "m" | "mb" | "mib" => MIB_BYTES,
            "g" | "gb" | "gib" => GIB_BYTES,
            _ => {
                return Err(ConfigError::InvalidValue {
                    key: "memory".to_owned(),
                    value: raw.to_owned(),
                    expected: "unit B, KiB, MiB, or GiB".to_owned(),
                });
            }
        };
        let bytes = f64_to_u64_saturating((value * u64_to_f64(multiplier)).round());
        Ok(Self(bytes))
    }
}

impl Serialize for ByteSize {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ByteSize {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ByteSizeVisitor;

        impl de::Visitor<'_> for ByteSizeVisitor {
            type Value = ByteSize;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a byte size string (e.g. '6 GiB', '256 MiB') or integer bytes")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ByteSize(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                let u = u64::try_from(v)
                    .map_err(|_unused| E::custom("byte size must be a non-negative integer"))?;
                Ok(ByteSize(u))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                ByteSize::from_str(v).map_err(E::custom)
            }
        }

        deserializer.deserialize_any(ByteSizeVisitor)
    }
}

/// A unit fraction in `(0.0, 1.0]` with bitwise equality (`docs/design/memory_budget_and_hot_path.md` §1.1).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct UnitFraction(f64);

impl UnitFraction {
    /// Default expert cache fraction (`0.75`).
    pub const DEFAULT: Self = Self(DEFAULT_EXPERT_CACHE_FRACTION);

    /// Construct a validated [`UnitFraction`] in `(0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `value` is not finite or outside `(0.0, 1.0]`.
    pub fn new(value: f64) -> Result<Self, ConfigError> {
        if !value.is_finite() || value <= 0.0 || value > 1.0 {
            return Err(ConfigError::InvalidValue {
                key: KEY_EXPERT_CACHE_FRACTION.to_owned(),
                value: value.to_string(),
                expected: "a number in (0.0, 1.0]".to_owned(),
            });
        }
        Ok(Self(value + 0.0))
    }

    /// Return the underlying `f64` fraction in `(0.0, 1.0]`.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// Multiply `bytes` by this fraction, rounding down to whole bytes.
    #[must_use]
    pub fn scale_bytes(self, bytes: u64) -> u64 {
        let scaled = f64_to_u64_saturating(u64_to_f64(bytes) * self.0);
        scaled.min(bytes)
    }
}

impl Default for UnitFraction {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl PartialEq for UnitFraction {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for UnitFraction {}

impl Hash for UnitFraction {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for UnitFraction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl TryFrom<f64> for UnitFraction {
    type Error = ConfigError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<UnitFraction> for f64 {
    fn from(value: UnitFraction) -> Self {
        value.0
    }
}

/// Memory coexistence policy governing reclaimable ceiling vs. peer desktop app protection (`L115.E.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryCoexistenceMode {
    /// Claims full reclaimable ceiling (`ReclaimableCeiling - host_reserve_bytes`), letting `SlotPool`
    /// progressively expand so Android `lmkd` evicts cached background apps while guarded by PSI (`L115.E.1`).
    #[serde(alias = "max", alias = "max_performance", alias = "MaxPerformance")]
    MaxPerformance,
    /// Reclaims `100%` of inactive/purgeable file cache while leaving `85%` of active peer desktop app
    /// anonymous memory (`Chrome`, `VS Code`) + `host_reserve_bytes` untouched (`L115.E.1`).
    #[serde(
        alias = "balanced",
        alias = "balanced_auto",
        alias = "BalancedAuto",
        alias = "auto"
    )]
    BalancedAuto,
    /// Strictly uses only currently free/cache pages (`InstantAvailable`) without pressuring any peer process (`L115.E.1`).
    #[serde(
        alias = "coexist",
        alias = "coexist_friendly",
        alias = "CoexistFriendly",
        alias = "low"
    )]
    CoexistFriendly,
}

impl MemoryCoexistenceMode {
    /// Default coexistence policy for the current platform (`MaxPerformance` on mobile foreground, `BalancedAuto` on desktop).
    #[must_use]
    pub const fn platform_default() -> Self {
        if cfg!(any(target_os = "android", target_os = "ios")) {
            Self::MaxPerformance
        } else {
            Self::BalancedAuto
        }
    }

    /// Canonical wire/CLI identifier for this coexistence mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxPerformance => "max_performance",
            Self::BalancedAuto => "balanced_auto",
            Self::CoexistFriendly => "coexist_friendly",
        }
    }
}

impl Default for MemoryCoexistenceMode {
    fn default() -> Self {
        Self::platform_default()
    }
}

impl fmt::Display for MemoryCoexistenceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryCoexistenceMode {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "max" | "max_performance" | "maxperformance" => Ok(Self::MaxPerformance),
            "balanced" | "balanced_auto" | "balancedauto" | "auto" => Ok(Self::BalancedAuto),
            "coexist" | "coexist_friendly" | "coexistfriendly" | "low" => Ok(Self::CoexistFriendly),
            _ => Err(ConfigError::InvalidValue {
                key: KEY_MEMORY_MODE.to_owned(),
                value: s.to_owned(),
                expected: "'max' ('max_performance'), 'balanced' ('balanced_auto'), or 'coexist' ('coexist_friendly')".to_owned(),
            }),
        }
    }
}

/// `[memory]` configuration section in `agent.toml` (`docs/design/memory_budget_and_hot_path.md` §1.1).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryConfig {
    /// Coexistence mode (`MaxPerformance`, `BalancedAuto`, `CoexistFriendly`) (`L115.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<MemoryCoexistenceMode>,
    /// Hard cap on total engine memory (`expert_cache + kv_cache + io_staging`, `--max-ram`) (`L115.E.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_bytes: Option<ByteSize>,
    /// Hard cap for GPU-resident expert bundles. Absent = derived from the device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_cache_max_bytes: Option<ByteSize>,
    /// Fraction of the measured usable budget to give experts when no absolute cap is set (default `0.75`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_cache_fraction: Option<UnitFraction>,
    /// Cap for paged KV + recurrent state across all sessions. Absent = derived.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_max_bytes: Option<ByteSize>,
    /// Host RAM kept free for the OS and the app shell. Default: meminfo safety watermark (`3/16` of `MemTotal`, `>= 256 MiB`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_reserve_bytes: Option<ByteSize>,
    /// IO staging ring for expert uploads. Default: derived from measured storage bandwidth x prefetch depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io_staging_bytes: Option<ByteSize>,
    /// Target concurrent session count. Absent = derived from device and spec (`L80.C.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sessions: Option<usize>,
}

impl MemoryConfig {
    /// Returns `true` if all `[memory]` fields are absent (default derived policy).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.mode.is_none()
            && self.max_total_bytes.is_none()
            && self.expert_cache_max_bytes.is_none()
            && self.expert_cache_fraction.is_none()
            && self.kv_cache_max_bytes.is_none()
            && self.host_reserve_bytes.is_none()
            && self.io_staging_bytes.is_none()
            && self.sessions.is_none()
    }

    /// Return the configured [`MemoryCoexistenceMode`] or [`MemoryCoexistenceMode::platform_default`].
    #[must_use]
    pub fn effective_mode(&self) -> MemoryCoexistenceMode {
        self.mode
            .unwrap_or_else(MemoryCoexistenceMode::platform_default)
    }

    /// Return the configured [`UnitFraction`] or [`UnitFraction::DEFAULT`] (`0.75`).
    #[must_use]
    pub fn effective_expert_cache_fraction(&self) -> UnitFraction {
        self.expert_cache_fraction.unwrap_or(UnitFraction::DEFAULT)
    }

    /// Validate configuration invariants independent of device profile.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if a configured byte cap is zero or sessions is zero.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if let Some(frac) = self.expert_cache_fraction {
            UnitFraction::new(frac.get())?;
        }
        if let Some(sessions) = self.sessions
            && sessions == 0
        {
            return Err(ConfigError::InvalidValue {
                key: KEY_SESSIONS.to_owned(),
                value: "0".to_owned(),
                expected: "a positive non-zero session count".to_owned(),
            });
        }
        for (key, val) in [
            (KEY_MAX_TOTAL_BYTES, self.max_total_bytes),
            (KEY_EXPERT_CACHE_MAX_BYTES, self.expert_cache_max_bytes),
            (KEY_KV_CACHE_MAX_BYTES, self.kv_cache_max_bytes),
            (KEY_IO_STAGING_BYTES, self.io_staging_bytes),
        ] {
            if let Some(bytes) = val
                && bytes.as_bytes() == 0
            {
                return Err(ConfigError::InvalidValue {
                    key: key.to_owned(),
                    value: "0".to_owned(),
                    expected: "a positive non-zero byte count".to_owned(),
                });
            }
        }
        Ok(())
    }
}
