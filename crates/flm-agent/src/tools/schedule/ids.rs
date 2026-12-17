#![forbid(unsafe_code)]
//! Stack-allocated `CompactId` newtypes and `AsyncHandle` discriminated union (`TODO L72.A.3`).

use std::{borrow::Borrow, fmt, num::NonZeroU8, ops::Deref, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Maximum byte length of a stack-allocated compact ID.
pub const COMPACT_ID_MAX_BYTES: usize = 22;
/// Maximum byte length of the hex suffix in a compact ID.
pub const COMPACT_ID_MAX_SUFFIX_BYTES: usize = 16;
/// Domain prefix for task identifiers.
pub const TASK_ID_PREFIX: &str = "task_";
/// Domain prefix for subagent identifiers.
pub const SUBAGENT_ID_PREFIX: &str = "sub_";
/// Domain prefix for timer identifiers.
pub const TIMER_ID_PREFIX: &str = "tmr_";
/// Canonical prefix for interactive user questions (`"qst_"`).
pub const QUESTION_ID_PREFIX: &str = "qst_";
/// Canonical prefix for deferred system intents (`"int_"`).
pub const INTENT_ID_PREFIX: &str = "int_";
/// Canonical prefix for reactive event subscriptions (`"evt_"`).
pub const SUBSCRIPTION_ID_PREFIX: &str = "evt_";
/// Canonical JSON Schema regular expression pattern covering all six [`AsyncHandle`] domains.
pub const ASYNC_HANDLE_SCHEMA_PATTERN: &str = "^(task|sub|tmr|qst|int|evt)_[0-9a-f]{1,16}$";
/// Error returned when parsing a [`CompactId`], domain handle newtype, or [`AsyncHandle`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// Input is empty, exceeds 22 bytes, has a mismatched prefix, or contains non-hex suffix chars.
    #[error("malformed async handle '{raw}': {reason}")]
    MalformedHandle {
        /// Raw string that failed validation.
        raw: String,
        /// Validation failure reason.
        reason: &'static str,
    },
    /// Unknown task or subagent handle in `append_task_log` (`L72.F.2`).
    #[error("unknown task or subagent handle '{task_id}'")]
    UnknownTaskId {
        /// Unrecognized task or subagent identifier.
        task_id: String,
    },
}
/// 23-byte stack-allocated `Copy` ASCII identifier (`bytes: [u8; 22]`, `len: NonZeroU8`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompactId {
    bytes: [u8; COMPACT_ID_MAX_BYTES],
    len: NonZeroU8,
}
impl CompactId {
    /// Parses `raw` after verifying `expected_prefix` and `1..=16` lowercase hex suffix bytes.
    ///
    /// # Errors
    /// Returns [`Error::MalformedHandle`] when `raw` is empty, longer than 22 bytes, lacks
    /// `expected_prefix`, or has a suffix that is not `1..=16` lowercase hex digits.
    pub fn parse_with_prefix(raw: &str, expected_prefix: &'static str) -> Result<Self, Error> {
        if raw.len() > COMPACT_ID_MAX_BYTES {
            return Err(Error::MalformedHandle {
                raw: raw.to_owned(),
                reason: "handle exceeds 22-byte CompactId capacity",
            });
        }
        // `raw.len <= COMPACT_ID_MAX_BYTES` (22) always fits the one-byte length field.
        let len_byte = u8::try_from(raw.len()).map_err(|err| {
            tracing::error!(
                error = %err,
                len = raw.len(),
                "CompactId length byte overflow after the capacity bound check"
            );
            Error::MalformedHandle {
                raw: raw.to_owned(),
                reason: "handle length does not fit the CompactId length byte",
            }
        })?;
        let Some(len) = NonZeroU8::new(len_byte) else {
            return Err(Error::MalformedHandle {
                raw: String::new(),
                reason: "handle cannot be empty",
            });
        };
        let Some(suffix) = raw.strip_prefix(expected_prefix) else {
            return Err(Error::MalformedHandle {
                raw: raw.to_owned(),
                reason: "missing or mismatched domain prefix",
            });
        };
        let valid_hex = suffix
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase());
        if raw.len() > COMPACT_ID_MAX_BYTES
            || suffix.is_empty()
            || suffix.len() > COMPACT_ID_MAX_SUFFIX_BYTES
            || !valid_hex
        {
            return Err(Error::MalformedHandle {
                raw: raw.to_owned(),
                reason: "handle suffix must be 1..=16 lowercase hex digits [0-9a-f]",
            });
        }
        let mut bytes = [0u8; COMPACT_ID_MAX_BYTES];
        if let Some(dst) = bytes.get_mut(..raw.len()) {
            dst.copy_from_slice(raw.as_bytes());
        }
        Ok(Self { bytes, len })
    }
    /// Formats a sequential 64-bit counter with `prefix` (e.g. `task_0001`).
    #[must_use]
    pub fn from_seq(prefix: &'static str, seq: u64) -> Self {
        let formatted = format!("{prefix}{seq:04x}");
        let n = formatted.len().min(COMPACT_ID_MAX_BYTES);
        let len_u8 = match u8::try_from(n) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    ?err,
                    n,
                    "CompactId byte length exceeded u8::MAX; clamping to 1"
                );
                1
            }
        };
        let len = NonZeroU8::new(len_u8).unwrap_or(NonZeroU8::MIN);
        let mut bytes = [0u8; COMPACT_ID_MAX_BYTES];
        if let (Some(dst), Some(src)) = (bytes.get_mut(..n), formatted.as_bytes().get(..n)) {
            dst.copy_from_slice(src);
        }
        Self { bytes, len }
    }
    /// Generates a collision-free 16-hex-digit [`CompactId`] using `fast_rands::RomuDuoJrRand` (`L72.E.5`).
    #[must_use]
    pub fn random_hex16(prefix: &'static str) -> Self {
        use fast_rands::Rand;
        static NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let nonce = NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let raw =
            fast_rands::RomuDuoJrRand::new().next() ^ nonce.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let formatted = format!("{prefix}{raw:016x}");
        let n = formatted.len().min(COMPACT_ID_MAX_BYTES);
        let len_u8 = match u8::try_from(n) {
            Ok(v) => v,
            Err(err) => {
                tracing::warn!(
                    ?err,
                    n,
                    "CompactId random_hex16 length exceeded u8::MAX; clamping to 1"
                );
                1
            }
        };
        let len = NonZeroU8::new(len_u8).unwrap_or(NonZeroU8::MIN);
        let mut bytes = [0u8; COMPACT_ID_MAX_BYTES];
        if let (Some(dst), Some(src)) = (bytes.get_mut(..n), formatted.as_bytes().get(..n)) {
            dst.copy_from_slice(src);
        }
        Self { bytes, len }
    }
    /// Parses the lowercase hex suffix after `prefix` into a `u64` sequence counter when valid.
    #[must_use]
    pub fn seq_u64(&self, prefix: &'static str) -> Option<u64> {
        let suffix = self.as_str().strip_prefix(prefix)?;
        match u64::from_str_radix(suffix, 16) {
            Ok(val) => Some(val),
            Err(err) => {
                tracing::trace!(raw = self.as_str(), error = %err, "CompactId suffix did not parse as u64 hex");
                None
            }
        }
    }
    /// Returns the borrowed UTF-8 string slice with zero heap allocation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match std::str::from_utf8(self.bytes.split_at(self.len.get() as usize).0) {
            Ok(s) => s,
            Err(utf8_err) => {
                tracing::warn!(?utf8_err, "CompactId contained invalid UTF-8 bytes");
                ""
            }
        }
    }
}
impl fmt::Debug for CompactId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl fmt::Display for CompactId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
fn json_string_schema(pattern: &str) -> schemars::Schema {
    schemars::json_schema!({ "type": "string", "pattern": pattern })
}
macro_rules! define_compact_handle {
    ($name:ident, $prefix:ident, $doc:literal) => {
        #[doc = $doc]
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(CompactId);
        impl $name {
            /// Domain prefix constant for this handle type.
            pub const PREFIX: &'static str = $prefix;
            /// Parses `raw` into this strongly-typed handle.
            ///
            /// # Errors
            /// Returns [`Error::MalformedHandle`] if `raw` is not a valid handle for this prefix.
            pub fn parse(raw: &str) -> Result<Self, Error> {
                CompactId::parse_with_prefix(raw, $prefix).map(Self)
            }
            /// Constructs a sequential handle (e.g. `task_0001`).
            #[must_use]
            pub fn from_seq(seq: u64) -> Self {
                Self(CompactId::from_seq($prefix, seq))
            }
            /// Generates a 16-hex-digit handle using `fast_rands` (e.g. `sub_<16-hex>`).
            #[must_use]
            pub fn random_hex16() -> Self {
                Self(CompactId::random_hex16($prefix))
            }
            /// Parses the hex sequence suffix of this handle when it fits in `u64`.
            #[must_use]
            pub fn seq_u64(&self) -> Option<u64> {
                self.0.seq_u64($prefix)
            }
            /// Borrows the canonical string representation without allocation.
            #[must_use]
            pub fn as_str(&self) -> &str {
                self.0.as_str()
            }
        }

        impl Deref for $name {
            type Target = str;
            fn deref(&self) -> &str {
                self.0.as_str()
            }
        }
        impl AsRef<str> for $name {
            fn as_ref(&self) -> &str {
                self.0.as_str()
            }
        }
        impl Borrow<str> for $name {
            fn borrow(&self) -> &str {
                self.0.as_str()
            }
        }
        impl PartialEq<str> for $name {
            fn eq(&self, other: &str) -> bool {
                self.as_str() == other
            }
        }
        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }
        impl Default for $name {
            fn default() -> Self {
                Self::from_seq(0)
            }
        }
        impl FromStr for $name {
            type Err = Error;
            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::parse(s)
            }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(self.as_str())
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let s = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
                Self::parse(&s).map_err(serde::de::Error::custom)
            }
        }
        impl schemars::JsonSchema for $name {
            fn schema_name() -> std::borrow::Cow<'static, str> {
                std::borrow::Cow::Borrowed(stringify!($name))
            }
            fn inline_schema() -> bool {
                true
            }
            fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
                json_string_schema(&format!("^{}[0-9a-f]{{1,16}}$", $prefix))
            }
        }
    };
}

define_compact_handle!(AsyncTaskId, TASK_ID_PREFIX, "Async task handle.");
define_compact_handle!(SubagentRunId, SUBAGENT_ID_PREFIX, "Subagent run handle.");
define_compact_handle!(TimerId, TIMER_ID_PREFIX, "Scheduled timer handle.");
define_compact_handle!(QuestionId, QUESTION_ID_PREFIX, "User question handle.");
define_compact_handle!(IntentId, INTENT_ID_PREFIX, "Deferred intent handle.");
define_compact_handle!(
    SubscriptionId,
    SUBSCRIPTION_ID_PREFIX,
    "Subscription handle."
);

/// Niche-optimized 24-byte discriminated handle covering all 6 asynchronous domains (`size_of::<AsyncHandle> == 24`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AsyncHandle {
    /// Background tool execution handle (`task_<hex>`).
    Task(AsyncTaskId),
    /// Child subagent run handle (`sub_<hex>`).
    Subagent(SubagentRunId),
    /// Scheduled timer or cron handle (`tmr_<hex>`).
    Timer(TimerId),
    /// User question handle (`qst_<hex>`).
    Question(QuestionId),
    /// Deferred intent handle (`int_0001`).
    Intent(IntentId),
    /// Subscription handle (`sub_0001`).
    Subscription(SubscriptionId),
}

impl AsyncHandle {
    /// Borrows the canonical string representation without allocation.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Task(id) => id.as_str(),
            Self::Subagent(id) => id.as_str(),
            Self::Timer(id) => id.as_str(),
            Self::Question(id) => id.as_str(),
            Self::Intent(id) => id.as_str(),
            Self::Subscription(id) => id.as_str(),
        }
    }
}

impl Deref for AsyncHandle {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl fmt::Debug for AsyncHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl fmt::Display for AsyncHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl FromStr for AsyncHandle {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match () {
            () if s.starts_with(TASK_ID_PREFIX) => AsyncTaskId::parse(s).map(Self::Task),
            () if s.starts_with(SUBAGENT_ID_PREFIX) => SubagentRunId::parse(s).map(Self::Subagent),
            () if s.starts_with(TIMER_ID_PREFIX) => TimerId::parse(s).map(Self::Timer),
            () if s.starts_with(QUESTION_ID_PREFIX) => QuestionId::parse(s).map(Self::Question),
            () if s.starts_with(INTENT_ID_PREFIX) => IntentId::parse(s).map(Self::Intent),
            () if s.starts_with(SUBSCRIPTION_ID_PREFIX) => {
                SubscriptionId::parse(s).map(Self::Subscription)
            }
            () => Err(Error::MalformedHandle {
                raw: s.to_owned(),
                reason: "expected prefix in {task_, sub_, tmr_, qst_, int_, evt_}",
            }),
        }
    }
}
impl Serialize for AsyncHandle {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}
impl<'de> Deserialize<'de> for AsyncHandle {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;
        Self::from_str(&s).map_err(serde::de::Error::custom)
    }
}
impl schemars::JsonSchema for AsyncHandle {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("AsyncHandle")
    }
    fn inline_schema() -> bool {
        true
    }
    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        json_string_schema(ASYNC_HANDLE_SCHEMA_PATTERN)
    }
}
