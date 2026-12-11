#![forbid(unsafe_code)]
//! Shared catalogue, model context-window, and context-ledger domain helpers for RPC/FFI surfaces (`L168.A.2`, `L181.A`).

use flm_common::{
    context_ledger::{
        ContextCapacity, ContextCapacityUnavailable, ContextLedger, ContextZone, ContextZoneUsage,
    },
    model_card::TokenCount,
    tiers::{CloudProviderPreset, TurnRoutingDirective},
};
use serde::{Deserialize, Serialize};

const COMPAT_SUPPORTED: &str = "supported";
const COMPAT_SUPPORTED_QUANTIZED: &str = "supportedQuantized";
const COMPAT_UNSUPPORTED: &str = "unsupported";

const BADGE_GGUF_QUANTIZED: &str = "Compatible (GGUF / quantized)";
const BADGE_4BIT_SAFETENSORS: &str = "Compatible (4-bit quantized SafeTensors)";
const BADGE_SAFETENSORS: &str = "Compatible (SafeTensors)";
const BADGE_UNSUPPORTED_AWQ_GPTQ: &str =
    "AWQ/GPTQ quantization is unsupported; use SafeTensors, GGUF, or 4-bit MLX/FLM";

#[cfg(not(target_arch = "wasm32"))]
const DEFAULT_INSPECT_MAX_CONTEXT_TOKENS: u32 = 131_072;
#[cfg(not(target_arch = "wasm32"))]
const MIN_INSPECT_MAX_CONTEXT_TOKENS: u32 = 4_096;
#[cfg(not(target_arch = "wasm32"))]
const TOOLS_ENABLED_CONTEXT_FLOOR_TOKENS: u32 = 32_768;

/// Parses a cloud provider preset slug into [`CloudProviderPreset`].
#[must_use]
pub fn parse_cloud_preset_slug(raw: &str) -> CloudProviderPreset {
    match raw.trim().to_ascii_lowercase().as_str() {
        "google" | "gemini" => CloudProviderPreset::Google,
        "anthropic" | "claude" => CloudProviderPreset::Anthropic,
        "openai" | "gpt" => CloudProviderPreset::OpenAi,
        "mistral" | "pixtral" | "codestral" => CloudProviderPreset::Mistral,
        "openrouter" => CloudProviderPreset::OpenRouter,
        "groq" => CloudProviderPreset::Groq,
        "deepseek" => CloudProviderPreset::DeepSeek,
        "flm_serve" | "flm-serve" | "peer" => CloudProviderPreset::FlmServe,
        _ => CloudProviderPreset::Custom,
    }
}

/// Classifies a Hugging Face repository identifier into `(compatibility_kind, badge)` (`L168.A.2`, `L181.A`).
#[must_use]
pub fn classify_repo_compatibility_kind(repo_id: &str) -> (&'static str, String) {
    let lower = repo_id.trim().to_ascii_lowercase();
    if lower.contains("awq") || lower.contains("gptq") {
        return (COMPAT_UNSUPPORTED, BADGE_UNSUPPORTED_AWQ_GPTQ.to_owned());
    }
    if lower.contains("gguf") {
        return (COMPAT_SUPPORTED_QUANTIZED, BADGE_GGUF_QUANTIZED.to_owned());
    }
    if lower.contains("4bit") || lower.contains("q4") || lower.contains("int4") {
        return (
            COMPAT_SUPPORTED_QUANTIZED,
            BADGE_4BIT_SAFETENSORS.to_owned(),
        );
    }
    (COMPAT_SUPPORTED, BADGE_SAFETENSORS.to_owned())
}

/// Resolves the advertised context window in tokens for `model_id` given an optional local `max_context` override.
#[must_use]
pub fn resolve_model_context_window(
    model_id: &str,
    local_max_context: Option<usize>,
) -> Option<u32> {
    let trimmed = model_id.trim();
    if let Some(os_preset) = flm_config::OsSystemProviderPreset::from_id_or_slug(trimmed) {
        return Some(os_preset.default_context_window());
    }
    if let Some(rest) = trimmed.strip_prefix("cloud:") {
        let (preset_slug, remote_id) = match rest.split_once('/') {
            Some(pair) => pair,
            None => ("custom", rest),
        };
        let preset = parse_cloud_preset_slug(preset_slug);
        return Some(
            flm_config::infer_known_cloud_model_metadata(preset, remote_id).context_window,
        );
    }
    let raw = local_max_context?;
    match u32::try_from(raw) {
        Ok(n) => Some(n),
        Err(err) => {
            tracing::debug!(error = %err, "local max_context exceeded u32");
            None
        }
    }
}

/// Wire representation of [`TurnRoutingDirective`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TurnRoutingDirectiveWire<'a> {
    /// Pinned explicit model identifier.
    PinModel {
        /// Model ID.
        model_id: &'a str,
    },
    /// Pinned capability tier slot.
    PinTier {
        /// Tier slug.
        tier: &'static str,
    },
    /// Smart scheduler with cloud escalation policy.
    SmartSchedule {
        /// Cloud escalation policy slug.
        cloud_policy: &'static str,
    },
}

/// Projects a [`TurnRoutingDirective`] onto its JSON wire tag representation.
#[must_use]
pub fn serialize_turn_routing_directive(
    directive: &TurnRoutingDirective,
) -> TurnRoutingDirectiveWire<'_> {
    match directive {
        TurnRoutingDirective::PinModel { model_id, .. } => {
            TurnRoutingDirectiveWire::PinModel { model_id }
        }
        TurnRoutingDirective::PinTier { tier, .. } => TurnRoutingDirectiveWire::PinTier {
            tier: tier.as_str(),
        },
        TurnRoutingDirective::SmartSchedule { cloud_policy } => {
            TurnRoutingDirectiveWire::SmartSchedule {
                cloud_policy: cloud_policy.as_str(),
            }
        }
    }
}

/// Deserializable wire representation of [`ContextCapacity`].
#[derive(Debug, Clone, Deserialize)]
pub struct WireCapacityDto {
    /// `"known"` or `"unavailable"`.
    pub status: String,
    /// Context window token count when `"known"`.
    pub value: Option<u32>,
    /// Unavailability reason string when `"unavailable"`.
    pub reason: Option<String>,
}

impl WireCapacityDto {
    /// Converts this wire DTO into a strongly-typed [`ContextCapacity`].
    #[must_use]
    pub fn into_capacity(self) -> ContextCapacity {
        if self.status == "known" {
            let raw = match self.value.as_ref() {
                Some(&val) => val,
                None => 0,
            };
            if raw > 0 {
                return ContextCapacity::Known(TokenCount::new(raw));
            }
            return ContextCapacity::Unavailable {
                reason: ContextCapacityUnavailable::ZeroContextWindow,
            };
        }
        let reason = match self.reason.as_deref() {
            Some(r) if r.contains("zero") => ContextCapacityUnavailable::ZeroContextWindow,
            _ => ContextCapacityUnavailable::ModelNotAttached,
        };
        ContextCapacity::Unavailable { reason }
    }
}

/// Serialized wire representation of [`ContextCapacity`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum WireCapacityResponse {
    /// Known context token limit.
    Known {
        /// Token limit.
        value: u32,
    },
    /// Context capacity unavailable.
    Unavailable {
        /// Diagnostic reason.
        reason: String,
    },
}

/// Converts [`ContextCapacity`] to [`WireCapacityResponse`].
#[must_use]
pub fn capacity_to_wire_response(capacity: &ContextCapacity) -> WireCapacityResponse {
    match capacity {
        ContextCapacity::Known(limit) => WireCapacityResponse::Known { value: limit.get() },
        ContextCapacity::Unavailable { reason } => WireCapacityResponse::Unavailable {
            reason: reason.to_string(),
        },
    }
}

/// Deserializable wire span for a single [`ContextZone`].
#[derive(Debug, Clone, Deserialize)]
pub struct WireZoneSpanDto {
    /// Zone identifier string.
    pub zone: String,
    /// Token count in this zone.
    pub tokens: u32,
    /// Whether this zone is cached in Zone 0.
    pub cached_in_zone0: bool,
}

/// Deserializable wire representation of [`ContextLedger`].
#[derive(Debug, Clone, Deserialize)]
pub struct WireLedgerDto {
    /// Context window capacity.
    pub capacity: WireCapacityDto,
    /// Per-zone token usage spans.
    pub zones: Vec<WireZoneSpanDto>,
}

impl WireLedgerDto {
    /// Converts this wire DTO into a strongly-typed [`ContextLedger`].
    #[must_use]
    pub fn into_ledger(self) -> ContextLedger {
        let zones: Vec<ContextZoneUsage> = self
            .zones
            .into_iter()
            .map(|z| {
                let zone = match z.zone.as_str() {
                    "system_prompt" | "SystemPrompt" => ContextZone::SystemPrompt,
                    "tool_schemas" | "ToolSchemas" => ContextZone::ToolSchemas,
                    "skill_catalog" | "SkillCatalog" => ContextZone::SkillCatalog,
                    "workspace_and_memories" | "WorkspaceAndMemories" => {
                        ContextZone::WorkspaceAndMemories
                    }
                    "attachments" | "Attachments" => ContextZone::Attachments,
                    _ => ContextZone::Conversation,
                };
                ContextZoneUsage {
                    zone,
                    tokens: TokenCount::new(z.tokens),
                    cached_in_zone0: z.cached_in_zone0,
                }
            })
            .collect();
        ContextLedger::from_zones(self.capacity.into_capacity(), zones)
    }
}

/// Serialized wire usage entry for one [`ContextZone`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WireZoneUsageResponse {
    /// Canonical `snake_case` zone key.
    pub zone: &'static str,
    /// Token count.
    pub tokens: u32,
    /// Whether cached in Zone 0.
    pub cached_in_zone0: bool,
}

/// Serialized wire response for [`ContextLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContextLedgerWireResponse {
    /// Capacity envelope.
    pub capacity: WireCapacityResponse,
    /// Zone usage entries.
    pub zones: Vec<WireZoneUsageResponse>,
    /// Total tokens used across all zones.
    pub used: u32,
}

/// Canonical `snake_case` wire key for `zone`.
#[must_use]
pub const fn zone_wire_key(zone: ContextZone) -> &'static str {
    match zone {
        ContextZone::SystemPrompt => "system_prompt",
        ContextZone::ToolSchemas => "tool_schemas",
        ContextZone::SkillCatalog => "skill_catalog",
        ContextZone::WorkspaceAndMemories => "workspace_and_memories",
        ContextZone::Attachments => "attachments",
        ContextZone::Conversation => "conversation",
    }
}

/// Converts a [`ContextLedger`] into its [`ContextLedgerWireResponse`].
#[must_use]
pub fn ledger_to_wire_response(ledger: &ContextLedger) -> ContextLedgerWireResponse {
    let zones = ledger
        .zones
        .iter()
        .map(|z| WireZoneUsageResponse {
            zone: zone_wire_key(z.zone),
            tokens: z.tokens.get(),
            cached_in_zone0: z.cached_in_zone0,
        })
        .collect();
    ContextLedgerWireResponse {
        capacity: capacity_to_wire_response(&ledger.capacity),
        zones,
        used: ledger.used().get(),
    }
}

/// Resolves a [`flm_agent::ContextInspectorReport`] from an optional [`crate::ChatApp`] or baseline default.
#[cfg(not(target_arch = "wasm32"))]
pub async fn inspect_context_report_or_baseline(
    app: Option<&crate::ChatApp>,
    conv_id: Option<&str>,
    max_context_tokens: Option<u32>,
    supports_tools: Option<bool>,
) -> flm_agent::ContextInspectorReport {
    let max_ctx = max_context_tokens
        .unwrap_or(DEFAULT_INSPECT_MAX_CONTEXT_TOKENS)
        .max(MIN_INSPECT_MAX_CONTEXT_TOKENS);
    let tools_enabled =
        !matches!(supports_tools, Some(false)) && max_ctx > TOOLS_ENABLED_CONTEXT_FLOOR_TOKENS;
    if let Some(chat_app) = app {
        let cid_opt = conv_id
            .filter(|s| !s.trim().is_empty())
            .map(crate::ConversationId::new);
        match chat_app
            .inspect_context_with_overrides(cid_opt.as_ref(), max_context_tokens, supports_tools)
            .await
        {
            Ok(mut rep) => {
                if rep.max_context_tokens == 0 {
                    rep.max_context_tokens = max_ctx;
                }
                return rep;
            }
            Err(err) => {
                tracing::debug!(error = %err, "inspect_context_with_overrides failed; using baseline default");
            }
        }
    }
    flm_agent::ContextPlanner::inspect_baseline_default(max_ctx, tools_enabled)
}

/// Resolves an optional [`flm_agent::context::budget::ContextDrilldownDetail`] from an optional [`crate::ChatApp`] or baseline default.
#[cfg(not(target_arch = "wasm32"))]
pub async fn inspect_context_drilldown_or_baseline(
    app: Option<&crate::ChatApp>,
    conv_id: Option<&str>,
    target: &str,
    max_context_tokens: Option<u32>,
    supports_tools: Option<bool>,
) -> Option<flm_agent::context::budget::ContextDrilldownDetail> {
    let max_ctx = max_context_tokens
        .unwrap_or(DEFAULT_INSPECT_MAX_CONTEXT_TOKENS)
        .max(MIN_INSPECT_MAX_CONTEXT_TOKENS);
    let tools_enabled =
        !matches!(supports_tools, Some(false)) && max_ctx > TOOLS_ENABLED_CONTEXT_FLOOR_TOKENS;
    if let Some(chat_app) = app {
        let cid_opt = conv_id
            .filter(|s| !s.trim().is_empty())
            .map(crate::ConversationId::new);
        match chat_app
            .inspect_context_drilldown_with_overrides(
                cid_opt.as_ref(),
                target,
                max_context_tokens,
                supports_tools,
            )
            .await
        {
            Ok(Some(d)) => return Some(d),
            Ok(None) => {
                return flm_agent::ContextPlanner::inspect_baseline_drilldown(
                    max_ctx,
                    tools_enabled,
                    target,
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "inspect_context_drilldown_with_overrides failed; using baseline drilldown");
            }
        }
    }
    flm_agent::ContextPlanner::inspect_baseline_drilldown(max_ctx, tools_enabled, target)
}
