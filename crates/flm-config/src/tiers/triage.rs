//! Pre-agent triage decision parsing, active 7-slot tier roster, and turn schedule provenance.

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};

use super::{ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TurnRoutingDirective};

/// Structured decision emitted by the lightweight Pre-Agent (`Tiny` / active model) during turn triage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "action")]
pub enum TriageDecision {
    /// **(a) Trivial Direct Reply**: The pre-agent determined the request is trivial enough to answer
    /// immediately without tools, and included the complete final `response` in the structured payload.
    #[serde(alias = "reply", alias = "a")]
    DirectReply {
        /// Assessed task complexity.
        #[serde(default)]
        complexity: TaskComplexity,
        /// Brief explanation of why the pre-agent answered directly.
        #[serde(default)]
        reason: String,
        /// Complete user-facing response text.
        response: String,
    },
    /// **(b) Continue Work With Tools**: The pre-agent determined it can handle the request itself,
    /// but needs to invoke tools (`file_read`, `web_search`, `calculator`, `shell`, etc.) in the full agent loop.
    #[serde(alias = "tools", alias = "continue", alias = "b")]
    ContinueWithTools {
        /// Assessed task complexity.
        #[serde(default)]
        complexity: TaskComplexity,
        /// Recommended thinking intensity for the tool-use loop.
        #[serde(default)]
        thinking_mode: RecommendedThinkingMode,
        /// Brief explanation of why the current model is continuing with tools.
        #[serde(default)]
        reason: String,
    },
    /// **(c) Route to Higher / Cloud Tier**: The pre-agent determined the problem exceeds its tier
    /// and selected a specific target tier (`Small`, `Large`, `SmallCloud`, or `LargeCloud`) plus thinking intensity.
    #[serde(alias = "route", alias = "escalate", alias = "c")]
    RouteToTier {
        /// Assessed task complexity.
        #[serde(default)]
        complexity: TaskComplexity,
        /// Target model tier slot to delegate the turn to.
        target_tier: ModelTierSlot,
        /// Recommended thinking intensity for the downstream model.
        #[serde(default)]
        thinking_mode: RecommendedThinkingMode,
        /// Brief explanation of the compute/cost/complexity trade-off behind this routing decision.
        #[serde(default)]
        reason: String,
    },
}

impl TriageDecision {
    /// Returns the human-readable action tag (`"direct_reply"`, `"continue_with_tools"`, or `"route_to_tier"`).
    #[must_use]
    pub const fn action_name(&self) -> &'static str {
        match self {
            Self::DirectReply { .. } => "direct_reply",
            Self::ContinueWithTools { .. } => "continue_with_tools",
            Self::RouteToTier { .. } => "route_to_tier",
        }
    }

    /// Returns the recommended [`RecommendedThinkingMode`] from this decision.
    #[must_use]
    pub const fn recommended_thinking_mode(&self) -> RecommendedThinkingMode {
        match self {
            Self::DirectReply { .. } => RecommendedThinkingMode::Off,
            Self::ContinueWithTools { thinking_mode, .. }
            | Self::RouteToTier { thinking_mode, .. } => *thinking_mode,
        }
    }
}

/// Structured error returned when parsing a [`TriageDecision`] from a small model's output fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriageParseError {
    /// Output contained no JSON object (`{ ... }`).
    MissingJsonObject,
    /// JSON syntax or schema deserialization failed.
    InvalidJsonSchema(String),
    /// `DirectReply` was chosen but `response` was empty.
    EmptyDirectReply,
    /// `RouteToTier` targeted a tier that is not in `permitted_higher_tiers`.
    DisallowedTargetTier {
        /// The tier requested by the model.
        requested: ModelTierSlot,
        /// The tiers actually permitted for this request.
        permitted: Vec<ModelTierSlot>,
    },
}

impl fmt::Display for TriageParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingJsonObject => {
                f.write_str("output did not contain a JSON object (`{...}`)")
            }
            Self::InvalidJsonSchema(err) => write!(f, "invalid triage JSON schema: {err}"),
            Self::EmptyDirectReply => {
                f.write_str("action 'direct_reply' requires a non-empty 'response' field")
            }
            Self::DisallowedTargetTier {
                requested,
                permitted,
            } => {
                let allowed_list: Vec<&str> = permitted.iter().map(|t| t.as_str()).collect();
                write!(
                    f,
                    "target_tier '{requested}' is not available or permitted (allowed: {allowed_list:?})"
                )
            }
        }
    }
}

/// Strips optional `<think>...</think>` blocks and markdown code fences to extract the outermost JSON object.
fn extract_json_object_slice(raw: &str) -> Option<&str> {
    let after_think = match raw.rfind("</think>") {
        Some(idx) => &raw[idx + "</think>".len()..],
        None => raw,
    };
    let trimmed = after_think.trim();
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    (end >= start).then_some(&trimmed[start..=end])
}

/// Tolerantly parses and validates a [`TriageDecision`] emitted by a small model (`0.5B–2B`).
///
/// # Errors
/// Returns [`TriageParseError`] if no valid JSON object is found, required fields are missing,
/// or `target_tier` is not in `permitted_higher_tiers`.
pub fn parse_triage_decision_json(
    raw_output: &str,
    permitted_higher_tiers: &[ModelTierSlot],
) -> Result<TriageDecision, TriageParseError> {
    let json_slice =
        extract_json_object_slice(raw_output).ok_or(TriageParseError::MissingJsonObject)?;
    let decision: TriageDecision = serde_json::from_str(json_slice)
        .map_err(|err| TriageParseError::InvalidJsonSchema(err.to_string()))?;

    match &decision {
        TriageDecision::DirectReply { response, .. } => {
            if response.trim().is_empty() {
                return Err(TriageParseError::EmptyDirectReply);
            }
        }
        TriageDecision::ContinueWithTools { .. } => {}
        TriageDecision::RouteToTier { target_tier, .. } => {
            if !permitted_higher_tiers.contains(target_tier) {
                return Err(TriageParseError::DisallowedTargetTier {
                    requested: *target_tier,
                    permitted: permitted_higher_tiers.to_vec(),
                });
            }
        }
    }
    Ok(decision)
}

/// Generates a compact, deterministic repair prompt when a small model fails to emit valid triage JSON.
#[must_use]
pub fn build_triage_retry_repair_prompt(
    error: &TriageParseError,
    permitted_higher_tiers: &[ModelTierSlot],
) -> String {
    let allowed: Vec<&str> = permitted_higher_tiers.iter().map(|t| t.as_str()).collect();
    format!(
        "FORMAT ERROR: {error}.\n\
         Reply ONLY with a single raw JSON object (no markdown fences, no extra text) matching one of:\n\
         1) {{\"action\":\"direct_reply\",\"complexity\":\"trivial\",\"reason\":\"...\",\"response\":\"<final answer>\"}}\n\
         2) {{\"action\":\"continue_with_tools\",\"complexity\":\"low\",\"thinking_mode\":\"light\",\"reason\":\"...\"}}\n\
         3) {{\"action\":\"route_to_tier\",\"complexity\":\"high\",\"target_tier\":\"<one of {allowed:?}>\",\"thinking_mode\":\"deep\",\"reason\":\"...\"}}"
    )
}

/// Active model roster enforcing **at most ONE active model per [`ModelTierSlot`]** (7 slots).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveTierRoster {
    /// Active model ID for [`ModelTierSlot::Tiny`] (must be local).
    pub tiny: Option<String>,
    /// Active model ID for [`ModelTierSlot::Small`] (must be local).
    pub small: Option<String>,
    /// Active model ID for [`ModelTierSlot::Medium`] (must be local).
    pub medium: Option<String>,
    /// Active model ID for [`ModelTierSlot::Large`] (must be local).
    pub large: Option<String>,
    /// Active model ID for [`ModelTierSlot::XLarge`] (must be local).
    pub xlarge: Option<String>,
    /// Active model ID for [`ModelTierSlot::SmallCloud`] (must be remote/cloud).
    pub small_cloud: Option<String>,
    /// Active model ID for [`ModelTierSlot::LargeCloud`] (must be remote/cloud).
    pub large_cloud: Option<String>,
}

impl ActiveTierRoster {
    /// Returns the active model ID assigned to `slot`, if any.
    #[must_use]
    pub fn get(&self, slot: ModelTierSlot) -> Option<&str> {
        match slot {
            ModelTierSlot::Tiny => self.tiny.as_deref(),
            ModelTierSlot::Small => self.small.as_deref(),
            ModelTierSlot::Medium => self.medium.as_deref(),
            ModelTierSlot::Large => self.large.as_deref(),
            ModelTierSlot::XLarge => self.xlarge.as_deref(),
            ModelTierSlot::SmallCloud => self.small_cloud.as_deref(),
            ModelTierSlot::LargeCloud => self.large_cloud.as_deref(),
        }
    }

    /// Assigns (or clears when `None` or blank) `model_id` to `slot` and clears any other slot
    /// currently holding the same model ID (`eq_ignore_ascii_case`), without locality checks.
    pub fn assign_exclusive_slot(
        &mut self,
        slot: ModelTierSlot,
        model_id: Option<String>,
    ) -> Option<String> {
        let normalized = model_id
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        if let Some(ref assigned_id) = normalized {
            for other_slot in ModelTierSlot::ALL {
                if other_slot != slot
                    && self
                        .get(other_slot)
                        .is_some_and(|existing| existing.eq_ignore_ascii_case(assigned_id))
                {
                    match other_slot {
                        ModelTierSlot::Tiny => self.tiny = None,
                        ModelTierSlot::Small => self.small = None,
                        ModelTierSlot::Medium => self.medium = None,
                        ModelTierSlot::Large => self.large = None,
                        ModelTierSlot::XLarge => self.xlarge = None,
                        ModelTierSlot::SmallCloud => self.small_cloud = None,
                        ModelTierSlot::LargeCloud => self.large_cloud = None,
                    }
                }
            }
        }
        let slot_ref = match slot {
            ModelTierSlot::Tiny => &mut self.tiny,
            ModelTierSlot::Small => &mut self.small,
            ModelTierSlot::Medium => &mut self.medium,
            ModelTierSlot::Large => &mut self.large,
            ModelTierSlot::XLarge => &mut self.xlarge,
            ModelTierSlot::SmallCloud => &mut self.small_cloud,
            ModelTierSlot::LargeCloud => &mut self.large_cloud,
        };
        std::mem::replace(slot_ref, normalized)
    }

    /// Assigns (or clears when `None`) the single active model for `slot`, enforcing locality invariants.
    ///
    /// # Errors
    /// Returns an error if a remote cloud model is assigned to a local tier slot or vice versa.
    pub fn set_active(
        &mut self,
        slot: ModelTierSlot,
        model_id: Option<String>,
        is_remote: bool,
    ) -> Result<Option<String>, String> {
        if let Some(ref id) = model_id {
            if slot.is_local() && is_remote {
                return Err(format!(
                    "cannot assign remote cloud model '{id}' to local tier slot '{slot}'"
                ));
            }
            if slot.is_cloud() && !is_remote {
                return Err(format!(
                    "cannot assign local model '{id}' to cloud tier slot '{slot}'"
                ));
            }
        }
        Ok(self.assign_exclusive_slot(slot, model_id))
    }

    /// Returns all [`ModelTierSlot`]s where `model_id` is currently the single active model.
    #[must_use]
    pub fn active_slots_for_model(&self, model_id: &str) -> Vec<ModelTierSlot> {
        ModelTierSlot::ALL
            .into_iter()
            .filter(|&slot| {
                self.get(slot)
                    .is_some_and(|active| active.eq_ignore_ascii_case(model_id))
            })
            .collect()
    }

    /// Returns a map of all currently populated `(ModelTierSlot, model_id)` pairs.
    #[must_use]
    pub fn populated_tiers(&self) -> BTreeMap<ModelTierSlot, String> {
        let mut map = BTreeMap::new();
        for slot in ModelTierSlot::ALL {
            if let Some(id) = self.get(slot) {
                map.insert(slot, id.to_owned());
            }
        }
        map
    }
}

/// Complete provenance trace explaining how a turn was scheduled, triaged, coalesced, or upgraded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnScheduleTrace {
    /// User routing directive in effect for this turn.
    pub directive: TurnRoutingDirective,
    /// Number of other agents/requests already in flight when this turn entered the scheduler.
    pub in_flight_agents_at_admission: usize,
    /// Initial tier selected before pre-agent triage (e.g. `Tiny`, or the already-active model's tier).
    pub initial_tier: Option<ModelTierSlot>,
    /// Model ID that executed the pre-agent triage step, if triage ran.
    pub pre_agent_model_id: Option<String>,
    /// Structured decision returned by the pre-agent, if triage ran.
    pub triage_decision: Option<TriageDecision>,
    /// Number of triage generation attempts (`1` when valid on first try).
    pub triage_attempts: u8,
    /// `true` if another agent was already running and this request batched onto its active prefill / engine slot.
    pub coalesced_into_active_prefill: bool,
    /// Populated when the scheduler dynamically upgraded the target tier to a larger local model
    /// that already had free prefill capacity on the accelerator (`0 ms` swap cost).
    pub dynamically_upgraded_from_tier: Option<ModelTierSlot>,
    /// Final resolved [`ModelTierSlot`] that executed (or answered) the turn.
    pub final_tier: Option<ModelTierSlot>,
    /// Final resolved model ID that produced the response.
    pub final_model_id: String,
    /// Final applied thinking intensity mode.
    pub applied_thinking_mode: RecommendedThinkingMode,
    /// Concise human-readable summary badge for UI display, CLI output, and HTTP headers.
    pub routing_summary_badge: String,
}

impl TurnScheduleTrace {
    /// Builds a concise, user-facing provenance badge summarizing the pre-agent and final execution model.
    #[must_use]
    pub fn format_summary_badge(
        pre_agent_model_id: Option<&str>,
        triage_decision: Option<&TriageDecision>,
        coalesced_into_active_prefill: bool,
        dynamically_upgraded_from_tier: Option<ModelTierSlot>,
        final_tier: Option<ModelTierSlot>,
        final_model_id: &str,
        applied_thinking_mode: RecommendedThinkingMode,
    ) -> String {
        let tier_label = final_tier.map_or("Pinned", ModelTierSlot::display_name);
        let think_suffix = if applied_thinking_mode.is_enabled() {
            format!(" • think:{}", applied_thinking_mode.as_str())
        } else {
            String::new()
        };
        let coalesce_suffix = if coalesced_into_active_prefill {
            " • batched prefill"
        } else {
            ""
        };
        let upgrade_suffix = match dynamically_upgraded_from_tier {
            Some(from) => format!(" • free-prefill upgrade from {}", from.as_str()),
            None => String::new(),
        };

        match (pre_agent_model_id, triage_decision) {
            (Some(pre_id), Some(TriageDecision::DirectReply { .. })) => {
                format!("{tier_label} ({pre_id}) → Direct reply{coalesce_suffix}")
            }
            (Some(pre_id), Some(TriageDecision::ContinueWithTools { .. })) => format!(
                "{tier_label} ({pre_id} → {final_model_id}) • Tools{think_suffix}{coalesce_suffix}{upgrade_suffix}"
            ),
            (Some(pre_id), Some(TriageDecision::RouteToTier { complexity, .. })) => format!(
                "Triage ({pre_id}, {}) → {tier_label} ({final_model_id}){think_suffix}{coalesce_suffix}{upgrade_suffix}",
                complexity.as_str()
            ),
            _ => format!(
                "{tier_label} ({final_model_id}){think_suffix}{coalesce_suffix}{upgrade_suffix}"
            ),
        }
    }
}
