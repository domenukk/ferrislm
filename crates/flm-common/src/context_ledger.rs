#![forbid(unsafe_code)]
//! Rust-owned `ContextLedger` and `ContextCapacity` single source of truth
//! (`docs/design/context_and_sampling.md` §25.2–§25.3, Track `L114.A`).
//!
//! Every token count in [`ContextLedger`] is produced by the active tokenizer
//! (`InferenceBackend::count_tokens`) or by the multimodal `PromptPlan` placeholder-span
//! calculation — never estimated, defaulted, or reconciled in a host shell.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::model_card::TokenCount;

/// Machine identifier for the system prompt context zone (`Zone 0a`).
pub const STR_ZONE_SYSTEM_PROMPT: &str = "system_prompt";
/// Machine identifier for the tool schemas context zone (`Zone 0b`).
pub const STR_ZONE_TOOL_SCHEMAS: &str = "tool_schemas";
/// Machine identifier for the skills catalog context zone (`Zone 0c`).
pub const STR_ZONE_SKILL_CATALOG: &str = "skill_catalog";
/// Machine identifier for the workspace and memories context zone (`Zone 1a`).
pub const STR_ZONE_WORKSPACE_AND_MEMORIES: &str = "workspace_and_memories";
/// Machine identifier for the multimodal attachments context zone (`PromptPlan` spans).
pub const STR_ZONE_ATTACHMENTS: &str = "attachments";
/// Machine identifier for the conversation dialogue and tool outputs zone (`Zone 2`).
pub const STR_ZONE_CONVERSATION: &str = "conversation";

/// Diagnostic string when no model is attached to provide a context window.
pub const STR_CAPACITY_MODEL_NOT_ATTACHED: &str = "context: model not attached";
/// Diagnostic string when a checkpoint declares a zero-length context window.
pub const STR_CAPACITY_ZERO_WINDOW: &str =
    "context: checkpoint declared zero max_position_embeddings";
/// Diagnostic prefix when a checkpoint's `max_position_embeddings` exceeds `u32::MAX`.
pub const STR_CAPACITY_OVERFLOW_PREFIX: &str =
    "context: max_position_embeddings exceeds u32::MAX token capacity";

/// Typed reason why [`ContextCapacity`] is unavailable (`docs/design/context_and_sampling.md` §25.2).
///
/// Also serves as [`ContextCapacityError`] for fallible `usize -> TokenCount` window conversion (`L114.A.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ContextCapacityUnavailable {
    /// No model is currently attached to the backend/session.
    ModelNotAttached,
    /// The checkpoint declared `max_position_embeddings == 0`.
    ZeroContextWindow,
    /// The checkpoint's `max_position_embeddings` does not fit in `u32` (`TokenCount`).
    WindowOverflowsU32 {
        /// Raw `max_position_embeddings` value that overflowed `u32`.
        raw_value: u64,
    },
}

/// Error alias for fallible `max_position_embeddings` conversion (`L114.A.4`).
pub type ContextCapacityError = ContextCapacityUnavailable;

impl fmt::Display for ContextCapacityUnavailable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelNotAttached => f.write_str(STR_CAPACITY_MODEL_NOT_ATTACHED),
            Self::ZeroContextWindow => f.write_str(STR_CAPACITY_ZERO_WINDOW),
            Self::WindowOverflowsU32 { raw_value } => {
                f.write_str(STR_CAPACITY_OVERFLOW_PREFIX)?;
                write!(f, " ({raw_value})")
            }
        }
    }
}

impl std::error::Error for ContextCapacityUnavailable {}

/// Context window capacity sum type (`docs/design/context_and_sampling.md` §25.2).
///
/// Makes "capacity not yet known" unrepresentable as a number, eliminating magic sentinel integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "status", content = "value", rename_all = "snake_case")]
pub enum ContextCapacity {
    /// Concrete capacity derived from the loaded checkpoint's `ModelConfig.max_position_embeddings`.
    Known(TokenCount),
    /// No model is attached, or the checkpoint did not declare a valid `u32` token window.
    Unavailable {
        /// Typed diagnostic reason explaining why capacity is unavailable.
        reason: ContextCapacityUnavailable,
    },
}

impl Default for ContextCapacity {
    fn default() -> Self {
        Self::Unavailable {
            reason: ContextCapacityUnavailable::ModelNotAttached,
        }
    }
}

impl ContextCapacity {
    /// Fallibly resolves a `usize` `max_position_embeddings` value into a [`TokenCount`] (`L114.A.4`).
    ///
    /// # Errors
    /// Returns [`ContextCapacityUnavailable::ZeroContextWindow`] when `config_val == 0` or
    /// [`ContextCapacityUnavailable::WindowOverflowsU32`] when `config_val > u32::MAX as usize`.
    pub fn try_from_max_position_embeddings(
        config_val: usize,
    ) -> Result<TokenCount, ContextCapacityError> {
        if config_val == 0 {
            return Err(ContextCapacityUnavailable::ZeroContextWindow);
        }
        u32::try_from(config_val)
            .map(TokenCount::new)
            .map_err(
                |_overflow_err| ContextCapacityUnavailable::WindowOverflowsU32 {
                    raw_value: config_val as u64,
                },
            )
    }

    /// Resolves a `usize` `max_position_embeddings` value into a [`ContextCapacity`] tri-state.
    #[must_use]
    pub fn from_max_position_embeddings(config_val: usize) -> Self {
        match Self::try_from_max_position_embeddings(config_val) {
            Ok(tokens) => Self::Known(tokens),
            Err(reason) => Self::Unavailable { reason },
        }
    }

    /// Constructs a [`ContextCapacity`] from a [`TokenCount`] reported by [`BackendCaps`](crate::TokenCount).
    #[must_use]
    pub const fn from_backend_caps_tokens(tokens: TokenCount) -> Self {
        if tokens.get() == 0 {
            Self::Unavailable {
                reason: ContextCapacityUnavailable::ModelNotAttached,
            }
        } else {
            Self::Known(tokens)
        }
    }

    /// Returns the known [`TokenCount`] when `Self::Known`, or `None` when `Self::Unavailable`.
    #[must_use]
    pub const fn known_tokens(&self) -> Option<TokenCount> {
        match self {
            Self::Known(tokens) => Some(*tokens),
            Self::Unavailable { .. } => None,
        }
    }

    /// Returns `true` if the capacity is [`ContextCapacity::Known`].
    #[must_use]
    pub const fn is_known(&self) -> bool {
        matches!(self, Self::Known(_))
    }

    /// Returns `true` if the capacity is [`ContextCapacity::Unavailable`].
    #[must_use]
    pub const fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable { .. })
    }

    /// Applies an optional user override (`[backends.local].max_context`), narrowing `Known` capacity
    /// or surfacing `Unavailable` if the override itself overflows `u32` (`L114.A.4`).
    #[must_use]
    pub fn with_max_context_override(self, max_context: Option<usize>) -> Self {
        let Some(limit_usize) = max_context else {
            return self;
        };
        match Self::try_from_max_position_embeddings(limit_usize) {
            Ok(limit_tokens) => match self {
                Self::Known(current) => {
                    let clamped = current.get().min(limit_tokens.get());
                    Self::Known(TokenCount::new(clamped))
                }
                Self::Unavailable { reason } => Self::Unavailable { reason },
            },
            Err(reason) => Self::Unavailable { reason },
        }
    }

    /// Encodes `self` for flat FFI wire transport (`0` for `Unavailable`, `tokens.get()` for `Known`).
    #[must_use]
    pub const fn to_wire_u32(self) -> u32 {
        match self {
            Self::Known(tokens) => tokens.get(),
            Self::Unavailable { .. } => 0,
        }
    }

    /// Decodes a flat FFI wire `u32` into [`ContextCapacity`] (`0` -> `Unavailable`, `n > 0` -> `Known(n)`).
    #[must_use]
    pub const fn from_wire_u32(wire_val: u32) -> Self {
        if wire_val == 0 {
            Self::Unavailable {
                reason: ContextCapacityUnavailable::ModelNotAttached,
            }
        } else {
            Self::Known(TokenCount::new(wire_val))
        }
    }
}

impl fmt::Display for ContextCapacity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Known(tokens) => write!(f, "{} tokens", tokens.get()),
            Self::Unavailable { reason } => fmt::Display::fmt(reason, f),
        }
    }
}

/// Fallibly converts `config_val` (`ModelConfig.max_position_embeddings`) to [`TokenCount`] (`L114.A.4`).
///
/// # Errors
/// Returns [`ContextCapacityError`] if `config_val == 0` or `config_val > u32::MAX as usize`.
pub fn try_resolve_max_context_length(
    config_val: usize,
) -> Result<TokenCount, ContextCapacityError> {
    ContextCapacity::try_from_max_position_embeddings(config_val)
}

/// Resolves `config_val` (`ModelConfig.max_position_embeddings`) to [`ContextCapacity`] (`L114.A.4`).
#[must_use]
pub fn resolve_context_capacity(config_val: usize) -> ContextCapacity {
    ContextCapacity::from_max_position_embeddings(config_val)
}

/// Named zone within the model context window (`docs/design/context_and_sampling.md` §25.3, `L114.A.1`, `L114.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextZone {
    /// Zone 0a: System prompt and persona instructions.
    SystemPrompt,
    /// Zone 0b: Active tool declarations and JSON schemas.
    ToolSchemas,
    /// Zone 0c: Skills catalog and active `SKILL.md` frontmatter/bodies.
    SkillCatalog,
    /// Zone 1a: Workspace roots, file attachments metadata, and persistent memories.
    WorkspaceAndMemories,
    /// Multimodal attachment placeholder token spans from `PromptPlan` (`L114.A.3`).
    Attachments,
    /// Zone 2: Conversation turn history, reasoning traces, and tool call outputs.
    Conversation,
}

impl ContextZone {
    /// Returns the static machine identifier for this context zone.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SystemPrompt => STR_ZONE_SYSTEM_PROMPT,
            Self::ToolSchemas => STR_ZONE_TOOL_SCHEMAS,
            Self::SkillCatalog => STR_ZONE_SKILL_CATALOG,
            Self::WorkspaceAndMemories => STR_ZONE_WORKSPACE_AND_MEMORIES,
            Self::Attachments => STR_ZONE_ATTACHMENTS,
            Self::Conversation => STR_ZONE_CONVERSATION,
        }
    }

    /// Returns whether this zone is pinned in prefix-cache `Zone 0` by default.
    #[must_use]
    pub const fn cached_in_zone0_by_default(self) -> bool {
        matches!(
            self,
            Self::SystemPrompt | Self::ToolSchemas | Self::SkillCatalog
        )
    }
}

impl fmt::Display for ContextZone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Measured token occupancy for a single [`ContextZone`] (`docs/design/context_and_sampling.md` §25.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContextZoneUsage {
    /// Context window zone identifier.
    pub zone: ContextZone,
    /// Tokenizer-measured token count (`== tokenizer.encode(zone_text).len()`, never estimated).
    pub tokens: TokenCount,
    /// Whether this zone resides in prefix-cache Zone 0.
    pub cached_in_zone0: bool,
}

impl ContextZoneUsage {
    /// Constructs a measured [`ContextZoneUsage`] entry.
    #[must_use]
    pub const fn new(zone: ContextZone, tokens: TokenCount, cached_in_zone0: bool) -> Self {
        Self {
            zone,
            tokens,
            cached_in_zone0,
        }
    }
}

/// Cross-surface tokenizer-measured context ledger (`docs/design/context_and_sampling.md` §25.3).
///
/// `used` is always derived by summing `zones` and is never independently clamped to `capacity`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ContextLedger {
    /// Model-derived context window capacity (`Known(TokenCount)` or `Unavailable`).
    pub capacity: ContextCapacity,
    /// Per-zone measured token counts.
    pub zones: Vec<ContextZoneUsage>,
    /// Total tokens currently occupying the context window (derived sum over `zones`).
    pub used: TokenCount,
}

impl ContextLedger {
    /// Constructs an empty [`ContextLedger`] for the given [`ContextCapacity`].
    #[must_use]
    pub const fn new(capacity: ContextCapacity) -> Self {
        Self {
            capacity,
            zones: Vec::new(),
            used: TokenCount::new(0),
        }
    }

    /// Constructs a [`ContextLedger`] from pre-measured [`ContextZoneUsage`] entries,
    /// deriving `used` strictly by summation over `zones`.
    #[must_use]
    pub fn from_zones(capacity: ContextCapacity, zones: Vec<ContextZoneUsage>) -> Self {
        let used = Self::sum_zones(&zones);
        Self {
            capacity,
            zones,
            used,
        }
    }

    /// Measures each `(ContextZone, zone_text)` slice through `count_tokens` (`InferenceBackend::count_tokens`)
    /// and optional multimodal `attachment_span_counts` (`PromptPlan` placeholder-span lengths),
    /// assembling a [`ContextLedger`] with zero estimation.
    ///
    /// # Errors
    /// Propagates any tokenizer error returned by `count_tokens`.
    pub fn measure<F, E>(
        capacity: ContextCapacity,
        zone_texts: &[(ContextZone, &str)],
        attachment_span_counts: &[TokenCount],
        mut count_tokens: F,
    ) -> Result<Self, E>
    where
        F: FnMut(&str) -> Result<TokenCount, E>,
    {
        let mut zones = Vec::with_capacity(zone_texts.len().saturating_add(1));
        for &(zone, text) in zone_texts {
            let tokens = if text.is_empty() {
                TokenCount::new(0)
            } else {
                count_tokens(text)?
            };
            zones.push(ContextZoneUsage::new(
                zone,
                tokens,
                zone.cached_in_zone0_by_default(),
            ));
        }
        if !attachment_span_counts.is_empty() {
            let total_attachment_tokens = attachment_span_counts
                .iter()
                .fold(0_u32, |acc, c| acc.saturating_add(c.get()));
            zones.push(ContextZoneUsage::new(
                ContextZone::Attachments,
                TokenCount::new(total_attachment_tokens),
                ContextZone::Attachments.cached_in_zone0_by_default(),
            ));
        }
        Ok(Self::from_zones(capacity, zones))
    }

    /// Returns the total tokens used across all zones, derived strictly by summing `self.zones`.
    #[must_use]
    pub fn used(&self) -> TokenCount {
        Self::sum_zones(&self.zones)
    }

    /// Returns the measured token count for `target_zone`.
    #[must_use]
    pub fn zone_tokens(&self, target_zone: ContextZone) -> TokenCount {
        let sum = self
            .zones
            .iter()
            .filter(|z| z.zone == target_zone)
            .fold(0_u32, |acc, z| acc.saturating_add(z.tokens.get()));
        TokenCount::new(sum)
    }

    /// Returns the sum of non-conversation baseline zones (`SystemPrompt`, `ToolSchemas`,
    /// `SkillCatalog`, `WorkspaceAndMemories`, and `Attachments`).
    #[must_use]
    pub fn baseline_tokens(&self) -> TokenCount {
        let sum = self
            .zones
            .iter()
            .filter(|z| z.zone != ContextZone::Conversation)
            .fold(0_u32, |acc, z| acc.saturating_add(z.tokens.get()));
        TokenCount::new(sum)
    }

    /// Appends or updates a [`ContextZoneUsage`] entry and recomputes `self.used` by summation.
    pub fn set_zone(&mut self, zone: ContextZone, tokens: TokenCount, cached_in_zone0: bool) {
        if let Some(existing) = self.zones.iter_mut().find(|z| z.zone == zone) {
            existing.tokens = tokens;
            existing.cached_in_zone0 = cached_in_zone0;
        } else {
            self.zones
                .push(ContextZoneUsage::new(zone, tokens, cached_in_zone0));
        }
        self.used = Self::sum_zones(&self.zones);
    }

    fn sum_zones(zones: &[ContextZoneUsage]) -> TokenCount {
        let sum = zones
            .iter()
            .fold(0_u32, |acc, z| acc.saturating_add(z.tokens.get()));
        TokenCount::new(sum)
    }
}
