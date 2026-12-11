#![forbid(unsafe_code)]
//! Canonical capability and selection guidance for [`ModelTierSlot`].
//!
//! Shared as a single source of truth across:
//! - Pre-agent auto-routing (`tier_router_triage_system.tmpl.md` and higher-tier tradeoff table),
//! - CLI inspection (`flm models` / `flm models list-tiers`),
//! - App and Web model pickers, routing tier selectors, onboarding, and Agents overview
//!   (`model_tier_descriptors_generated.dart` via `scripts/gen_slash_commands.py`).

use super::{
    ModelTierSlot, TIER_LARGE_CLOUD_STR, TIER_LARGE_STR, TIER_MEDIUM_STR, TIER_SMALL_CLOUD_STR,
    TIER_SMALL_STR, TIER_TINY_STR, TIER_XLARGE_STR,
};

/// Canonical capability and selection metadata for a [`ModelTierSlot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelTierDescriptor {
    /// Canonical `snake_case` tier identifier (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`).
    pub id: &'static str,
    /// Concise tier tag shown on chips and badges (`Tiny`, `Small`, `Medium`, `Large`, `XLarge`, `Cloud Small`, `Cloud Large`).
    pub short_label: &'static str,
    /// Display label including typical parameter scale (`Tiny (0.5B–2B)`, `Medium (6B–9B)`, `Cloud Small`).
    pub label: &'static str,
    /// Compact parameter/locality range (`0.5B–2B`, `2B–4B`, `6B–9B`, `12B–35B`, `70B+`, `API`).
    pub range_label: &'static str,
    /// Short task-oriented role title (`Quick Q&A`, `Light Text`, `Everyday Coding`, `Multi-File & Agents`, `Deep Reasoning`, `Fast Cloud`, `Frontier Cloud`).
    pub role_title: &'static str,
    /// Plain-English description of what tasks this tier handles best, shown in model pickers and injected into pre-agent triage.
    pub best_for: &'static str,
    /// Optional concise boundary note appended to the pre-agent triage rubric (empty when none).
    pub triage_guardrail: &'static str,
    /// `true` when executed via a remote/cloud API endpoint; `false` when executed on-device.
    pub is_cloud: bool,
}

impl ModelTierDescriptor {
    /// Formats a single Markdown bullet line for the pre-agent triage routing rubric.
    #[must_use]
    pub fn format_triage_bullet(self) -> String {
        if self.triage_guardrail.is_empty() {
            format!("- `{}`: {}", self.id, self.best_for)
        } else {
            format!(
                "- `{}`: {} ({})",
                self.id, self.best_for, self.triage_guardrail
            )
        }
    }
}

/// Ordered canonical descriptors for all 7 [`ModelTierSlot`] variants (`ModelTierSlot::ALL`).
pub const ALL_MODEL_TIER_DESCRIPTORS: [ModelTierDescriptor; 7] = [
    ModelTierDescriptor {
        id: TIER_TINY_STR,
        short_label: "Tiny",
        label: "Tiny (0.5B–2B)",
        range_label: "0.5B–2B",
        role_title: "Quick Q&A",
        best_for: "Instant replies, quick Q&A, and 1-step file lookups",
        triage_guardrail: "no coding or edits",
        is_cloud: false,
    },
    ModelTierDescriptor {
        id: TIER_SMALL_STR,
        short_label: "Small",
        label: "Small (2B–4B)",
        range_label: "2B–4B",
        role_title: "Light Text",
        best_for: "Light prose, translation, and short summaries",
        triage_guardrail: "never coding or proofs",
        is_cloud: false,
    },
    ModelTierDescriptor {
        id: TIER_MEDIUM_STR,
        short_label: "Medium",
        label: "Medium (6B–9B)",
        range_label: "6B–9B",
        role_title: "Everyday Coding",
        best_for: "Single-file coding, scripts, webpages, unit tests, and debugging",
        triage_guardrail: "",
        is_cloud: false,
    },
    ModelTierDescriptor {
        id: TIER_LARGE_STR,
        short_label: "Large",
        label: "Large (12B–35B)",
        range_label: "12B–35B",
        role_title: "Multi-File & Agents",
        best_for: "Multi-file web and server apps, subagent workflows, refactors, and complex debugging",
        triage_guardrail: "",
        is_cloud: false,
    },
    ModelTierDescriptor {
        id: TIER_XLARGE_STR,
        short_label: "XLarge",
        label: "XLarge (70B+)",
        range_label: "70B+",
        role_title: "Deep Reasoning",
        best_for: "Formal proofs, distributed systems design, and deep synthesis",
        triage_guardrail: "",
        is_cloud: false,
    },
    ModelTierDescriptor {
        id: TIER_SMALL_CLOUD_STR,
        short_label: "Cloud Small",
        label: "Cloud Small",
        range_label: "API",
        role_title: "Fast Cloud",
        best_for: "Fast cloud coding, multi-file apps, and tool workflows",
        triage_guardrail: "",
        is_cloud: true,
    },
    ModelTierDescriptor {
        id: TIER_LARGE_CLOUD_STR,
        short_label: "Cloud Large",
        label: "Cloud Large",
        range_label: "API",
        role_title: "Frontier Cloud",
        best_for: "Frontier cloud reasoning, formal proofs, and system architecture",
        triage_guardrail: "",
        is_cloud: true,
    },
];

/// Formats the canonical `route_to_tier` bullet list for the supplied candidate `slots`.
///
/// Deduplicates slots while preserving [`ModelTierSlot::ALL`] ascending rank order so Zone-0
/// triage prompts remain deterministic and only describe tiers actually available for routing.
#[must_use]
pub fn format_tier_routing_rubric(slots: &[ModelTierSlot]) -> String {
    let mut lines: Vec<String> = Vec::with_capacity(slots.len());
    for candidate in ModelTierSlot::ALL {
        if slots.contains(&candidate) {
            lines.push(candidate.descriptor().format_triage_bullet());
        }
    }
    lines.join("\n")
}
