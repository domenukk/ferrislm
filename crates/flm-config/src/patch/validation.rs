//! Validation and canonicalization helpers for [`crate::patch::ConfigPatch`].

use std::str::FromStr;

use crate::{
    error::ConfigError,
    schema::EngineMoeConfig,
    tiers::{
        MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY, ModelTierSlot, ORCHESTRATOR_MODE_AUTO_STR,
        ORCHESTRATOR_MODE_DISABLED_STR, ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR,
        ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR, OrchestratorSubagentMode,
        TIER_LARGE_CLOUD_STR, TIER_LARGE_STR, TIER_MEDIUM_STR, TIER_SMALL_CLOUD_STR,
        TIER_SMALL_STR, TIER_TINY_STR, TIER_XLARGE_STR,
    },
};

#[doc(hidden)]
pub mod raw_templates {
    md_tmpl::include_template!("prompts/subagent_roles.tmpl.md" => subagent_roles);
}

pub use raw_templates::subagent_roles::{self, SubagentRole};

/// Canonical explore subagent role name.
pub const ROLE_EXPLORE: &str = "explore";
/// Canonical coder subagent role name.
pub const ROLE_CODER: &str = "coder";
/// Canonical plan subagent role name.
pub const ROLE_PLAN: &str = "plan";
/// Canonical verifier subagent role name.
pub const ROLE_VERIFIER: &str = "verifier";
/// Canonical reviewer subagent role name.
pub const ROLE_REVIEWER: &str = "reviewer";

/// All canonical specialist subagent role identifiers.
pub const CANONICAL_SUBAGENT_ROLES: &[&str] = &[
    ROLE_EXPLORE,
    ROLE_CODER,
    ROLE_PLAN,
    ROLE_VERIFIER,
    ROLE_REVIEWER,
];

/// Recognized canonical specialist subagent roles and standard aliases.
pub const KNOWN_SUBAGENT_ROLES: &[&str] = &[
    ROLE_EXPLORE,
    "explorer",
    "search",
    ROLE_CODER,
    "code",
    "developer",
    ROLE_PLAN,
    "planner",
    "architect",
    ROLE_VERIFIER,
    "verify",
    "test",
    "tester",
    ROLE_REVIEWER,
    "review",
    "auditor",
];

impl SubagentRole {
    /// Canonical lowercase slug for this role.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Explore => ROLE_EXPLORE,
            Self::Coder => ROLE_CODER,
            Self::Plan => ROLE_PLAN,
            Self::Verifier => ROLE_VERIFIER,
            Self::Reviewer => ROLE_REVIEWER,
        }
    }

    /// Default [`ModelTierSlot`] assigned to this specialist subagent role.
    #[must_use]
    pub const fn default_tier(self) -> ModelTierSlot {
        match self {
            Self::Explore => ModelTierSlot::Tiny,
            Self::Coder | Self::Verifier => ModelTierSlot::Small,
            Self::Plan | Self::Reviewer => ModelTierSlot::Large,
        }
    }

    /// Standard aliases recognized for this canonical role.
    #[must_use]
    pub const fn aliases(self) -> &'static [&'static str] {
        match self {
            Self::Explore => &["explorer", "search"],
            Self::Coder => &["code", "developer"],
            Self::Plan => &["planner", "architect"],
            Self::Verifier => &["verify", "test", "tester"],
            Self::Reviewer => &["review", "auditor"],
        }
    }

    /// Renders the canonical role slug via `prompts/subagent_roles.tmpl.md`.
    ///
    /// # Errors
    /// Returns [`md_tmpl::TemplateError`] if template rendering fails.
    pub fn render_via_md_tmpl(self) -> Result<String, md_tmpl::TemplateError> {
        let rendered = subagent_roles::Params::builder()
            .role(self)
            .build()
            .render()?;
        Ok(rendered.trim().to_owned())
    }

    /// Resolves a canonical role or standard alias (case-insensitive) to [`Self`].
    #[must_use]
    pub fn from_role_or_alias(role: &str) -> Option<Self> {
        let trimmed = role.trim();
        if trimmed.is_empty() {
            return None;
        }
        match <Self as FromStr>::from_str(trimmed) {
            Ok(parsed) => return Some(parsed),
            Err(err) => {
                tracing::trace!(
                    error = %err,
                    trimmed,
                    "role is not an exact SubagentRole variant; checking aliases"
                );
            }
        }
        let lower = trimmed.to_ascii_lowercase();
        Self::ALL.iter().copied().find(|candidate| {
            candidate.slug() == lower || candidate.aliases().contains(&lower.as_str())
        })
    }
}

/// Maps a known canonical subagent role or standard alias (case-insensitive) to its canonical role slug.
#[must_use]
pub fn canonical_subagent_role(role: &str) -> Option<&'static str> {
    SubagentRole::from_role_or_alias(role).map(SubagentRole::slug)
}

/// Validates that `model_id` for `slot` is either `None` or non-empty without whitespace.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `model_id` is present but empty or blank.
pub fn validate_model_tier_active_id(
    slot: ModelTierSlot,
    model_id: &Option<String>,
) -> Result<Option<&str>, ConfigError> {
    match model_id {
        Some(id) => {
            let trimmed = id.trim();
            if trimmed.is_empty() {
                return Err(ConfigError::InvalidValue {
                    key: format!("model_tiers.active.{}", slot.as_str()),
                    value: id.clone(),
                    expected: "non-empty model ID or None".to_owned(),
                });
            }
            Ok(Some(trimmed))
        }
        None => Ok(None),
    }
}

/// Validates that `role` is a known, non-empty subagent role identifier and returns its canonical role slug.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `role` is empty or not in [`KNOWN_SUBAGENT_ROLES`].
pub fn validate_subagent_role(role: &str) -> Result<String, ConfigError> {
    let trimmed = role.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "model_tiers.subagent_role_tiers".to_owned(),
            value: role.to_owned(),
            expected: "non-empty subagent role identifier".to_owned(),
        });
    }
    let lower = trimmed.to_ascii_lowercase();
    let Some(canonical) = canonical_subagent_role(&lower) else {
        return Err(ConfigError::InvalidValue {
            key: format!("model_tiers.subagent_role_tiers.{lower}"),
            value: lower,
            expected: format!(
                "one of canonical subagent roles: {ROLE_EXPLORE}, {ROLE_CODER}, {ROLE_PLAN}, {ROLE_VERIFIER}, {ROLE_REVIEWER}"
            ),
        });
    };
    Ok(canonical.to_owned())
}

/// Parses a model tier slot from a string slug.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `slug` does not match any valid [`ModelTierSlot`].
pub fn parse_model_tier_slot(slug: &str) -> Result<ModelTierSlot, ConfigError> {
    ModelTierSlot::from_str(slug).map_err(|err| {
        tracing::debug!(error = %err, slug, "failed to parse model tier slot");
        ConfigError::InvalidValue {
            key: "model_tiers.slot".to_owned(),
            value: slug.to_owned(),
            expected: format!(
                "one of: {TIER_TINY_STR}, {TIER_SMALL_STR}, {TIER_MEDIUM_STR}, {TIER_LARGE_STR}, {TIER_XLARGE_STR}, {TIER_SMALL_CLOUD_STR}, {TIER_LARGE_CLOUD_STR}"
            ),
        }
    })
}

/// Parses an [`OrchestratorSubagentMode`] from a `snake_case` or `kebab-case` string (`L194.B`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `raw` does not match any valid [`OrchestratorSubagentMode`].
pub fn parse_orchestrator_subagent_mode(
    raw: &str,
) -> Result<OrchestratorSubagentMode, ConfigError> {
    OrchestratorSubagentMode::from_str(raw).map_err(|err| {
        tracing::debug!(error = %err, raw, "failed to parse orchestrator subagent mode");
        ConfigError::InvalidValue {
            key: MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY.to_owned(),
            value: raw.to_owned(),
            expected: format!(
                "one of: {ORCHESTRATOR_MODE_DISABLED_STR}, {ORCHESTRATOR_MODE_AUTO_STR}, {ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR}, {ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR}"
            ),
        }
    })
}

/// Normalizes legacy policy tool override names (`file_read`, `file_write`, `http_fetch`, etc.)
/// to canonical runtime tool identifiers (`read_file`, `write_file`, `web_fetch`).
#[must_use]
pub fn canonical_policy_tool_key(tool: &str) -> String {
    match tool.trim().to_ascii_lowercase().as_str() {
        "file_read" | "read" | "read_file" => "read_file".to_owned(),
        "file_write" | "write" | "write_file" => "write_file".to_owned(),
        "http_fetch" | "web_fetch" => "web_fetch".to_owned(),
        "bash" | "exec_shell" | "shell" => "shell".to_owned(),
        "edit" | "multiedit" | "edit_file" => "edit_file".to_owned(),
        other => other.to_owned(),
    }
}

/// Returns known legacy aliases for canonical tool identifiers.
#[must_use]
pub const fn legacy_policy_tool_aliases(canonical: &str) -> &'static [&'static str] {
    if canonical.eq_ignore_ascii_case("read_file") {
        &["file_read", "read"]
    } else if canonical.eq_ignore_ascii_case("write_file") {
        &["file_write", "write"]
    } else if canonical.eq_ignore_ascii_case("web_fetch") {
        &["http_fetch"]
    } else if canonical.eq_ignore_ascii_case("shell") {
        &["bash", "exec_shell"]
    } else if canonical.eq_ignore_ascii_case("edit_file") {
        &["edit", "multiedit"]
    } else {
        &[]
    }
}

/// Canonicalizes permission class name or returns an error if unrecognized.
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `class_name` is not a valid permission class.
pub fn canonical_policy_class_key(class_name: &str) -> Result<&'static str, ConfigError> {
    match class_name.trim().to_ascii_lowercase().as_str() {
        "pure" => Ok("pure"),
        "read_local" => Ok("read_local"),
        "write_local" => Ok("write_local"),
        "network" => Ok("network"),
        "dangerous" => Ok("dangerous"),
        _ => Err(ConfigError::InvalidValue {
            key: format!("policy.{}", class_name.trim()),
            value: class_name.to_owned(),
            expected: "permission class in {pure, read_local, write_local, network, dangerous}"
                .to_owned(),
        }),
    }
}

/// Minimum quantum token slice size for `[scheduling].quantum_tokens` (`L150.B.1`).
pub const MIN_QUANTUM_TOKENS: usize = 1;
/// Maximum quantum token slice size for `[scheduling].quantum_tokens` (`L150.B.1`).
pub const MAX_QUANTUM_TOKENS: usize = 4096;
/// Minimum priority credit weight for `[scheduling]` classes (`L150.B.1`).
pub const MIN_SCHEDULING_WEIGHT: u32 = 1;
/// Maximum priority credit weight for `[scheduling]` classes (`L150.B.1`).
pub const MAX_SCHEDULING_WEIGHT: u32 = 64;
/// Minimum concurrent run ceiling when `[scheduling].max_concurrent_runs` is set (`L150.B.1`).
pub const MIN_MAX_CONCURRENT_RUNS: usize = 1;

/// Validates `[scheduling]` token concurrency and priority weight bounds (`L150.B.1`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `quantum_tokens`, any priority weight, or
/// `max_concurrent_runs` violates the allowed bounds.
pub fn validate_scheduling_limits(
    quantum_tokens: usize,
    interactive_weight: u32,
    background_weight: u32,
    bulk_weight: u32,
    max_concurrent_runs: Option<usize>,
) -> Result<(), ConfigError> {
    if !(MIN_QUANTUM_TOKENS..=MAX_QUANTUM_TOKENS).contains(&quantum_tokens) {
        return Err(ConfigError::InvalidValue {
            key: "scheduling.quantum_tokens".to_owned(),
            value: quantum_tokens.to_string(),
            expected: format!("integer in {MIN_QUANTUM_TOKENS}..={MAX_QUANTUM_TOKENS}"),
        });
    }
    for (field, weight) in [
        ("scheduling.interactive_weight", interactive_weight),
        ("scheduling.background_weight", background_weight),
        ("scheduling.bulk_weight", bulk_weight),
    ] {
        if !(MIN_SCHEDULING_WEIGHT..=MAX_SCHEDULING_WEIGHT).contains(&weight) {
            return Err(ConfigError::InvalidValue {
                key: field.to_owned(),
                value: weight.to_string(),
                expected: format!("integer in {MIN_SCHEDULING_WEIGHT}..={MAX_SCHEDULING_WEIGHT}"),
            });
        }
    }
    if let Some(runs) = max_concurrent_runs
        && runs < MIN_MAX_CONCURRENT_RUNS
    {
        return Err(ConfigError::InvalidValue {
            key: "scheduling.max_concurrent_runs".to_owned(),
            value: runs.to_string(),
            expected: format!("positive integer >= {MIN_MAX_CONCURRENT_RUNS}"),
        });
    }
    Ok(())
}

/// Minimum active expert count per token for `[engine.moe].min_k` (`L150.B.2`).
pub const MIN_MOE_EXPERTS_K: usize = 1;
/// Maximum active expert count per token for `[engine.moe].max_k` (`L150.B.2`).
pub const MAX_MOE_EXPERTS_K: usize = 64;
/// Minimum dynamic Top-$p$ expert routing cutoff for `[engine.moe].top_p_experts` (`L150.B.2`).
pub const MIN_MOE_TOP_P_EXPERTS: f32 = 0.05;
/// Maximum dynamic Top-$p$ expert routing cutoff for `[engine.moe].top_p_experts` (`L150.B.2`).
pub const MAX_MOE_TOP_P_EXPERTS: f32 = 1.0;
/// Minimum locality bias delta for `[engine.moe].locality_bias_delta` (`L150.B.2`).
pub const MIN_MOE_LOCALITY_BIAS_DELTA: f32 = 0.0;
/// Maximum locality bias delta for `[engine.moe].locality_bias_delta` (`L150.B.2`).
pub const MAX_MOE_LOCALITY_BIAS_DELTA: f32 = 1.0;
/// Minimum singleton miss weight floor for `[engine.moe].singleton_miss_weight_floor` (`L150.B.2`).
pub const MIN_MOE_SINGLETON_MISS_WEIGHT_FLOOR: f32 = 0.0;
/// Maximum singleton miss weight floor for `[engine.moe].singleton_miss_weight_floor` (`L150.B.2`).
pub const MAX_MOE_SINGLETON_MISS_WEIGHT_FLOOR: f32 = 1.0;
/// Minimum cold experts loaded per layer for `[engine.moe].max_cold_experts_per_layer` (`L150.B.2`).
pub const MIN_MOE_MAX_COLD_EXPERTS_PER_LAYER: usize = 1;

/// Validates `[engine.moe]` routing and expert cache configuration bounds (`L150.B.2`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `min_k`, `max_k`, `top_p_experts`,
/// `locality_bias_delta`, `singleton_miss_weight_floor`, or `max_cold_experts_per_layer`
/// violates allowed bounds.
pub fn validate_engine_moe(moe: &EngineMoeConfig) -> Result<(), ConfigError> {
    if !(MIN_MOE_EXPERTS_K..=MAX_MOE_EXPERTS_K).contains(&moe.min_k) {
        return Err(ConfigError::InvalidValue {
            key: "engine.moe.min_k".to_owned(),
            value: moe.min_k.to_string(),
            expected: format!("integer in {MIN_MOE_EXPERTS_K}..={MAX_MOE_EXPERTS_K}"),
        });
    }
    if moe.max_k < moe.min_k || moe.max_k > MAX_MOE_EXPERTS_K {
        return Err(ConfigError::InvalidValue {
            key: "engine.moe.max_k".to_owned(),
            value: moe.max_k.to_string(),
            expected: format!("integer in {}..={MAX_MOE_EXPERTS_K} (>= min_k)", moe.min_k),
        });
    }
    if let Some(p) = moe.top_p_experts
        && (!p.is_finite() || !(MIN_MOE_TOP_P_EXPERTS..=MAX_MOE_TOP_P_EXPERTS).contains(&p))
    {
        return Err(ConfigError::InvalidValue {
            key: "engine.moe.top_p_experts".to_owned(),
            value: p.to_string(),
            expected: format!("float in {MIN_MOE_TOP_P_EXPERTS}..={MAX_MOE_TOP_P_EXPERTS}"),
        });
    }
    if !moe.locality_bias_delta.is_finite()
        || !(MIN_MOE_LOCALITY_BIAS_DELTA..=MAX_MOE_LOCALITY_BIAS_DELTA)
            .contains(&moe.locality_bias_delta)
    {
        return Err(ConfigError::InvalidValue {
            key: "engine.moe.locality_bias_delta".to_owned(),
            value: moe.locality_bias_delta.to_string(),
            expected: format!(
                "float in {MIN_MOE_LOCALITY_BIAS_DELTA}..={MAX_MOE_LOCALITY_BIAS_DELTA}"
            ),
        });
    }
    if !moe.singleton_miss_weight_floor.is_finite()
        || !(MIN_MOE_SINGLETON_MISS_WEIGHT_FLOOR..=MAX_MOE_SINGLETON_MISS_WEIGHT_FLOOR)
            .contains(&moe.singleton_miss_weight_floor)
    {
        return Err(ConfigError::InvalidValue {
            key: "engine.moe.singleton_miss_weight_floor".to_owned(),
            value: moe.singleton_miss_weight_floor.to_string(),
            expected: format!(
                "float in {MIN_MOE_SINGLETON_MISS_WEIGHT_FLOOR}..={MAX_MOE_SINGLETON_MISS_WEIGHT_FLOOR}"
            ),
        });
    }
    if moe.max_cold_experts_per_layer < MIN_MOE_MAX_COLD_EXPERTS_PER_LAYER {
        return Err(ConfigError::InvalidValue {
            key: "engine.moe.max_cold_experts_per_layer".to_owned(),
            value: moe.max_cold_experts_per_layer.to_string(),
            expected: format!("positive integer >= {MIN_MOE_MAX_COLD_EXPERTS_PER_LAYER}"),
        });
    }
    Ok(())
}

/// Minimum agent loop turn steps for `[agent].max_turn_steps` (`L150.B.3`).
pub const MIN_AGENT_MAX_TURN_STEPS: usize = 1;
/// Maximum agent loop turn steps for `[agent].max_turn_steps` (`L150.B.3`).
pub const MAX_AGENT_MAX_TURN_STEPS: usize = 500;
/// Minimum tool execution timeout in seconds for `[agent].tool_timeout_secs` (`L150.B.3`).
pub const MIN_AGENT_TOOL_TIMEOUT_SECS: u64 = 1;
/// Maximum tool execution timeout in seconds for `[agent].tool_timeout_secs` (`L150.B.3`).
pub const MAX_AGENT_TOOL_TIMEOUT_SECS: u64 = 86_400;
/// Minimum async background upgrade threshold in milliseconds for `[agent].async_upgrade_threshold_ms` (`L150.B.3`).
pub const MIN_AGENT_ASYNC_UPGRADE_THRESHOLD_MS: u64 = 100;
/// Maximum async background upgrade threshold in milliseconds for `[agent].async_upgrade_threshold_ms` (`L150.B.3`).
pub const MAX_AGENT_ASYNC_UPGRADE_THRESHOLD_MS: u64 = 600_000;

/// Validates `[agent]` runtime loop and tool execution tunable bounds (`L150.B.3`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `max_turn_steps` is outside `1..=500`,
/// `tool_timeout_secs` is outside `1..=86_400`, or `async_upgrade_threshold_ms` is outside
/// `100..=600_000`.
pub fn validate_agent_tunables(
    max_turn_steps: usize,
    tool_timeout_secs: u64,
    async_upgrade_threshold_ms: u64,
) -> Result<(), ConfigError> {
    if !(MIN_AGENT_MAX_TURN_STEPS..=MAX_AGENT_MAX_TURN_STEPS).contains(&max_turn_steps) {
        return Err(ConfigError::InvalidValue {
            key: "agent.max_turn_steps".to_owned(),
            value: max_turn_steps.to_string(),
            expected: format!("integer in {MIN_AGENT_MAX_TURN_STEPS}..={MAX_AGENT_MAX_TURN_STEPS}"),
        });
    }
    if !(MIN_AGENT_TOOL_TIMEOUT_SECS..=MAX_AGENT_TOOL_TIMEOUT_SECS).contains(&tool_timeout_secs) {
        return Err(ConfigError::InvalidValue {
            key: "agent.tool_timeout_secs".to_owned(),
            value: tool_timeout_secs.to_string(),
            expected: format!(
                "integer in {MIN_AGENT_TOOL_TIMEOUT_SECS}..={MAX_AGENT_TOOL_TIMEOUT_SECS}"
            ),
        });
    }
    if !(MIN_AGENT_ASYNC_UPGRADE_THRESHOLD_MS..=MAX_AGENT_ASYNC_UPGRADE_THRESHOLD_MS)
        .contains(&async_upgrade_threshold_ms)
    {
        return Err(ConfigError::InvalidValue {
            key: "agent.async_upgrade_threshold_ms".to_owned(),
            value: async_upgrade_threshold_ms.to_string(),
            expected: format!(
                "integer in {MIN_AGENT_ASYNC_UPGRADE_THRESHOLD_MS}..={MAX_AGENT_ASYNC_UPGRADE_THRESHOLD_MS}"
            ),
        });
    }
    Ok(())
}

/// Validates `[keybindings].leader_key` is non-empty after trimming (`L150.C.2`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `leader_key.trim()` is empty.
pub fn validate_keybindings_leader_key(leader_key: &str) -> Result<&str, ConfigError> {
    let trimmed = leader_key.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: "keybindings.leader_key".to_owned(),
            value: leader_key.to_owned(),
            expected: "non-empty leader key (e.g. '<Space>', ',', or '\\\\')".to_owned(),
        });
    }
    Ok(trimmed)
}

/// Default keychain reference key for Hugging Face Bearer tokens (`L150.F.1`).
pub const DEFAULT_HUB_TOKEN_KEYCHAIN_KEY: &str = "hf-token";
/// Minimum concurrent file transfers for `[hub].max_parallel_files` (`L150.F.1`).
pub const MIN_HUB_PARALLEL_FILES: usize = 1;
/// Minimum snapshot interval in turns for `[storage].snapshot_interval_turns` (`L150.F.2`).
pub const MIN_SNAPSHOT_INTERVAL_TURNS: usize = 1;
/// Minimum sampling temperature for `[sampling].temperature` (`L150.F.3`).
pub const MIN_SAMPLING_DEFAULTS_TEMPERATURE: f32 = 0.0;
/// Maximum sampling temperature for `[sampling].temperature` (`L150.F.3`).
pub const MAX_SAMPLING_DEFAULTS_TEMPERATURE: f32 = 2.0;
/// Exclusive lower bound for `[sampling].top_p` (`L150.F.3`).
pub const MIN_SAMPLING_DEFAULTS_TOP_P_EXCLUSIVE: f32 = 0.0;
/// Inclusive upper bound for `[sampling].top_p` (`L150.F.3`).
pub const MAX_SAMPLING_DEFAULTS_TOP_P: f32 = 1.0;
/// Minimum candidate count for `[sampling].top_k` (`L150.F.3`).
pub const MIN_SAMPLING_DEFAULTS_TOP_K: usize = 1;
/// Minimum output token cap for `[sampling].max_output_tokens` (`L150.F.3`).
pub const MIN_SAMPLING_DEFAULTS_MAX_TOKENS: usize = 1;
/// Maximum output token cap for `[sampling].max_output_tokens` (`L150.F.3`).
pub const MAX_SAMPLING_DEFAULTS_MAX_TOKENS: usize = 1_048_576;

/// Parses a `[hub]` token input string into an optional [`crate::secrets::SecretRef`] (`L150.F.1`).
///
/// Empty strings clear the token reference (`Ok(None)`). Strings starting with `env:` or
/// `keychain:` are parsed as [`crate::secrets::SecretRef`]; non-empty strings without a scheme prefix
/// map to `keychain:hf-token` so raw secret literals are never persisted in `agent.toml`.
///
/// # Errors
/// Returns [`ConfigError::MalformedSecretRef`] if `env:` or `keychain:` has an empty key.
pub fn parse_hub_token_ref(token: &str) -> Result<Option<crate::secrets::SecretRef>, ConfigError> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    match crate::secrets::SecretRef::from_str(trimmed) {
        Ok(secret_ref) => Ok(Some(secret_ref)),
        Err(ConfigError::RawSecretLiteralForbidden { .. }) => Ok(Some(
            crate::secrets::SecretRef::keychain(DEFAULT_HUB_TOKEN_KEYCHAIN_KEY),
        )),
        Err(err) => Err(err),
    }
}

/// Validates `[hub]` mirror endpoint URL, transfer parallelism, and token reference (`L150.F.1`).
///
/// # Errors
/// Returns [`ConfigError`] if `endpoint` is non-empty and not a valid `http(s)://` URL, if
/// `max_parallel_files` is outside `1..=32`, or if `token` is a malformed secret ref.
pub fn validate_hub_settings(
    endpoint: Option<&str>,
    max_parallel_files: Option<usize>,
    token: Option<&str>,
) -> Result<(), ConfigError> {
    if let Some(ep) = endpoint {
        let trimmed = ep.trim();
        if !trimmed.is_empty() {
            crate::hub::validate_hub_endpoint(trimmed)?;
        }
    }
    if let Some(n) = max_parallel_files
        && !(MIN_HUB_PARALLEL_FILES..=crate::hub::MAX_HUB_PARALLEL_FILES).contains(&n)
    {
        return Err(ConfigError::InvalidValue {
            key: crate::hub::HUB_MAX_PARALLEL_FILES_KEY.to_owned(),
            value: n.to_string(),
            expected: format!(
                "integer between {MIN_HUB_PARALLEL_FILES} and {}",
                crate::hub::MAX_HUB_PARALLEL_FILES
            ),
        });
    }
    if let Some(tok) = token {
        let parsed = parse_hub_token_ref(tok)?;
        tracing::trace!(?parsed, "validated hub token ref");
    }
    Ok(())
}

/// Validates `[storage]` retention days and periodic snapshot turn stride (`L150.F.2`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `snapshot_interval_turns` is `Some(0)`.
pub fn validate_storage_retention(
    _retention_days: Option<u32>,
    snapshot_interval_turns: Option<usize>,
) -> Result<(), ConfigError> {
    if let Some(turns) = snapshot_interval_turns
        && turns < MIN_SNAPSHOT_INTERVAL_TURNS
    {
        return Err(ConfigError::InvalidValue {
            key: "storage.snapshot_interval_turns".to_owned(),
            value: turns.to_string(),
            expected: format!("positive integer >= {MIN_SNAPSHOT_INTERVAL_TURNS}"),
        });
    }
    Ok(())
}

/// Validates `[sampling]` default generation parameters (`L150.F.3`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if `temperature`, `top_p`, `top_k`, or `max_tokens`
/// violates allowed range bounds.
pub fn validate_sampling_defaults(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    max_tokens: Option<usize>,
) -> Result<(), ConfigError> {
    if let Some(t) = temperature
        && (!t.is_finite()
            || !(MIN_SAMPLING_DEFAULTS_TEMPERATURE..=MAX_SAMPLING_DEFAULTS_TEMPERATURE)
                .contains(&t))
    {
        return Err(ConfigError::InvalidValue {
            key: crate::sampling::SAMPLING_TEMPERATURE_KEY.to_owned(),
            value: t.to_string(),
            expected: format!(
                "a number in [{MIN_SAMPLING_DEFAULTS_TEMPERATURE}, {MAX_SAMPLING_DEFAULTS_TEMPERATURE}]"
            ),
        });
    }
    if let Some(p) = top_p
        && (!p.is_finite()
            || p <= MIN_SAMPLING_DEFAULTS_TOP_P_EXCLUSIVE
            || p > MAX_SAMPLING_DEFAULTS_TOP_P)
    {
        return Err(ConfigError::InvalidValue {
            key: crate::sampling::SAMPLING_TOP_P_KEY.to_owned(),
            value: p.to_string(),
            expected: format!(
                "a number in ({MIN_SAMPLING_DEFAULTS_TOP_P_EXCLUSIVE}, {MAX_SAMPLING_DEFAULTS_TOP_P}]"
            ),
        });
    }
    if let Some(k) = top_k
        && k < MIN_SAMPLING_DEFAULTS_TOP_K
    {
        return Err(ConfigError::InvalidValue {
            key: "sampling.top_k".to_owned(),
            value: k.to_string(),
            expected: format!("an integer >= {MIN_SAMPLING_DEFAULTS_TOP_K}"),
        });
    }
    if let Some(m) = max_tokens
        && !(MIN_SAMPLING_DEFAULTS_MAX_TOKENS..=MAX_SAMPLING_DEFAULTS_MAX_TOKENS).contains(&m)
    {
        return Err(ConfigError::InvalidValue {
            key: crate::sampling::SAMPLING_MAX_OUTPUT_TOKENS_KEY.to_owned(),
            value: m.to_string(),
            expected: format!(
                "an integer in [{MIN_SAMPLING_DEFAULTS_MAX_TOKENS}, {MAX_SAMPLING_DEFAULTS_MAX_TOKENS}]"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{patch::ConfigPatch, schema::FlmConfig};

    #[test]
    fn test_scheduling_limits_patch_applies_and_rejects_zero() -> Result<(), ConfigError> {
        let mut cfg = FlmConfig::default();
        let patch = ConfigPatch::SchedulingLimits {
            quantum_tokens: 128,
            interactive_weight: 6,
            background_weight: 3,
            bulk_weight: 1,
            max_concurrent_runs: Some(4),
        };
        patch.apply_to(&mut cfg)?;
        assert_eq!(cfg.scheduling.quantum_tokens, 128);
        assert_eq!(cfg.scheduling.interactive_weight, 6);
        assert_eq!(cfg.scheduling.background_weight, 3);
        assert_eq!(cfg.scheduling.bulk_weight, 1);
        assert_eq!(cfg.scheduling.max_concurrent_runs, Some(4));

        assert!(matches!(
            validate_scheduling_limits(0, 4, 2, 1, None),
            Err(ConfigError::InvalidValue { .. })
        ));
        assert!(matches!(
            validate_scheduling_limits(64, 0, 2, 1, None),
            Err(ConfigError::InvalidValue { .. })
        ));
        assert!(matches!(
            validate_scheduling_limits(64, 4, 2, 1, Some(0)),
            Err(ConfigError::InvalidValue { .. })
        ));
        Ok(())
    }

    #[test]
    fn test_engine_moe_patch_applies_and_rejects_invalid_range() -> Result<(), ConfigError> {
        let mut cfg = FlmConfig::default();
        let class_s = EngineMoeConfig::default_class_s();
        let patch_s = ConfigPatch::EngineMoe(class_s.clone());
        assert_eq!(patch_s.kind(), "engine_moe");
        patch_s.apply_to(&mut cfg)?;
        assert_eq!(cfg.engine.moe, class_s);

        let user_toml_s =
            ConfigPatch::apply_patches_to_user_toml(Some("# Header comment\n"), &[patch_s], &cfg)?;
        assert!(user_toml_s.contains("# Header comment"));
        assert!(user_toml_s.contains("[engine.moe]"));
        assert!(user_toml_s.contains("top_p_experts = 0.9"));
        assert!(user_toml_s.contains("max_cold_experts_per_layer = 24"));

        let class_r = EngineMoeConfig {
            max_cold_experts_per_layer: 256,
            ..EngineMoeConfig::default_class_r()
        };
        let patch_r = ConfigPatch::EngineMoe(class_r.clone());
        patch_r.apply_to(&mut cfg)?;
        assert_eq!(cfg.engine.moe, class_r);

        let user_toml_r =
            ConfigPatch::apply_patches_to_user_toml(Some(&user_toml_s), &[patch_r], &cfg)?;
        assert!(!user_toml_r.contains("top_p_experts"));
        assert!(user_toml_r.contains("max_cold_experts_per_layer = 256"));

        // Reject min_k == 0
        let invalid_zero_min = ConfigPatch::EngineMoe(EngineMoeConfig {
            min_k: 0,
            ..EngineMoeConfig::default_class_s()
        });
        assert!(matches!(
            invalid_zero_min.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "engine.moe.min_k"
        ));

        // Reject min_k > max_k
        let invalid_range = ConfigPatch::EngineMoe(EngineMoeConfig {
            min_k: 8,
            max_k: 4,
            ..EngineMoeConfig::default_class_s()
        });
        assert!(matches!(
            invalid_range.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "engine.moe.max_k"
        ));

        // Reject max_k > 64
        let invalid_max_k = ConfigPatch::EngineMoe(EngineMoeConfig {
            min_k: 2,
            max_k: 65,
            ..EngineMoeConfig::default_class_s()
        });
        assert!(matches!(
            invalid_max_k.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "engine.moe.max_k"
        ));

        // Reject top_p_experts out of 0.05..=1.0
        let invalid_top_p = ConfigPatch::EngineMoe(EngineMoeConfig {
            top_p_experts: Some(0.01),
            ..EngineMoeConfig::default_class_s()
        });
        assert!(matches!(
            invalid_top_p.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "engine.moe.top_p_experts"
        ));

        // Reject max_cold_experts_per_layer == 0
        let invalid_cold = ConfigPatch::EngineMoe(EngineMoeConfig {
            max_cold_experts_per_layer: 0,
            ..EngineMoeConfig::default_class_s()
        });
        assert!(matches!(
            invalid_cold.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "engine.moe.max_cold_experts_per_layer"
        ));

        Ok(())
    }

    #[test]
    fn test_agent_tunables_patch_applies_and_rejects_zero() -> Result<(), ConfigError> {
        let mut cfg = FlmConfig::default();
        let patch = ConfigPatch::AgentTunables {
            max_turn_steps: 45,
            tool_timeout_secs: 180,
            async_upgrade_threshold_ms: 7_500,
        };
        assert_eq!(patch.kind(), "agent_tunables");
        patch.apply_to(&mut cfg)?;
        assert_eq!(cfg.agent.max_turn_steps, 45);
        assert_eq!(cfg.agent.tool_timeout_secs, 180);
        assert_eq!(cfg.agent.async_upgrade_threshold_ms, 7_500);

        let user_toml =
            ConfigPatch::apply_patches_to_user_toml(Some("# User comment\n"), &[patch], &cfg)?;
        assert!(user_toml.contains("# User comment"));
        assert!(user_toml.contains("[agent]"));
        assert!(user_toml.contains("max_turn_steps = 45"));
        assert!(user_toml.contains("tool_timeout_secs = 180"));
        assert!(user_toml.contains("async_upgrade_threshold_ms = 7500"));

        assert!(matches!(
            validate_agent_tunables(0, 120, 5_000),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.max_turn_steps"
        ));
        assert!(matches!(
            validate_agent_tunables(501, 120, 5_000),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.max_turn_steps"
        ));
        assert!(matches!(
            validate_agent_tunables(30, 0, 5_000),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.tool_timeout_secs"
        ));
        assert!(matches!(
            validate_agent_tunables(30, 86_401, 5_000),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.tool_timeout_secs"
        ));
        assert!(matches!(
            validate_agent_tunables(30, 120, 0),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.async_upgrade_threshold_ms"
        ));
        assert!(matches!(
            validate_agent_tunables(30, 120, 600_001),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.async_upgrade_threshold_ms"
        ));

        let invalid_patch = ConfigPatch::AgentTunables {
            max_turn_steps: 0,
            tool_timeout_secs: 120,
            async_upgrade_threshold_ms: 5_000,
        };
        assert!(matches!(
            invalid_patch.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "agent.max_turn_steps"
        ));
        Ok(())
    }

    #[test]
    fn test_notification_settings_patch_applies_and_roundtrips() -> Result<(), ConfigError> {
        let mut cfg = FlmConfig::default();
        let patch = ConfigPatch::NotificationSettings {
            system_notifications: false,
            sound: false,
            attention_banner: true,
        };
        assert_eq!(patch.kind(), "notification_settings");
        patch.apply_to(&mut cfg)?;
        assert!(!cfg.notifications.os_notifications_on_decision);
        assert!(!cfg.notifications.os_notifications_on_completion);
        assert!(cfg.notifications.notify_on_decision_required);
        assert!(cfg.notifications.notify_on_background_turn_complete);
        assert!(!cfg.notifications.cli_terminal_bell_on_decision);
        assert!(cfg.notifications.in_app_decision_banners);
        assert!(cfg.notifications.in_app_completion_banners);

        let user_toml =
            ConfigPatch::apply_patches_to_user_toml(Some("# User comment\n"), &[patch], &cfg)?;
        assert!(user_toml.contains("# User comment"));
        assert!(user_toml.contains("[notifications]"));
        assert!(user_toml.contains("os_notifications_on_decision = false"));
        assert!(user_toml.contains("os_notifications_on_completion = false"));
        assert!(user_toml.contains("notify_on_decision_required = true"));
        assert!(user_toml.contains("notify_on_background_turn_complete = true"));
        assert!(user_toml.contains("cli_terminal_bell_on_decision = false"));
        assert!(user_toml.contains("in_app_decision_banners = true"));
        assert!(user_toml.contains("in_app_completion_banners = true"));

        let parsed = FlmConfig::from_toml(&user_toml)?;
        assert!(!parsed.notifications.os_notifications_on_decision);
        assert!(!parsed.notifications.os_notifications_on_completion);
        assert!(parsed.notifications.notify_on_decision_required);
        assert!(parsed.notifications.notify_on_background_turn_complete);
        assert!(!parsed.notifications.cli_terminal_bell_on_decision);
        assert!(parsed.notifications.in_app_decision_banners);
        assert!(parsed.notifications.in_app_completion_banners);

        let mute_all = ConfigPatch::NotificationSettings {
            system_notifications: false,
            sound: false,
            attention_banner: false,
        };
        mute_all.apply_to(&mut cfg)?;
        assert!(!cfg.notifications.notify_on_decision_required);
        assert!(!cfg.notifications.notify_on_background_turn_complete);
        assert!(!cfg.notifications.in_app_decision_banners);
        assert!(!cfg.notifications.in_app_completion_banners);
        let muted_toml =
            ConfigPatch::apply_patches_to_user_toml(Some(&user_toml), &[mute_all], &cfg)?;
        let parsed_muted = FlmConfig::from_toml(&muted_toml)?;
        assert!(!parsed_muted.notifications.notify_on_decision_required);
        assert!(
            !parsed_muted
                .notifications
                .notify_on_background_turn_complete
        );
        Ok(())
    }

    #[test]
    fn test_keybindings_patch_applies_and_roundtrips() -> Result<(), ConfigError> {
        let mut cfg = FlmConfig::default();
        assert!(!cfg.keybindings.vim_mode);
        assert_eq!(cfg.keybindings.leader_key, "<Space>");

        let patch = ConfigPatch::Keybindings {
            vim_mode: true,
            leader_key: ",".to_owned(),
        };
        assert_eq!(patch.kind(), "keybindings");
        patch.apply_to(&mut cfg)?;
        assert!(cfg.keybindings.vim_mode);
        assert_eq!(cfg.keybindings.leader_key, ",");

        let user_toml =
            ConfigPatch::apply_patches_to_user_toml(Some("# User comment\n"), &[patch], &cfg)?;
        assert!(user_toml.contains("# User comment"));
        assert!(user_toml.contains("[keybindings]"));
        assert!(user_toml.contains("vim_mode = true"));
        assert!(user_toml.contains("leader_key = \",\""));

        let parsed = FlmConfig::from_toml(&user_toml)?;
        assert!(parsed.keybindings.vim_mode);
        assert_eq!(parsed.keybindings.leader_key, ",");

        let empty_leader = ConfigPatch::Keybindings {
            vim_mode: true,
            leader_key: "   ".to_owned(),
        };
        assert!(matches!(
            empty_leader.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "keybindings.leader_key"
        ));
        Ok(())
    }

    #[test]
    fn test_phase_f_patches_apply_validate_and_roundtrip() -> Result<(), ConfigError> {
        let mut cfg = FlmConfig::default();

        // 1. HubSettings (`L150.F.1`)
        let hub_patch = ConfigPatch::HubSettings {
            endpoint: Some("https://hf-mirror.com".to_owned()),
            max_parallel_files: Some(8),
            token: Some("env:HF_TOKEN".to_owned()),
        };
        assert_eq!(hub_patch.kind(), "hub_settings");
        hub_patch.apply_to(&mut cfg)?;
        assert_eq!(cfg.hub.endpoint.as_deref(), Some("https://hf-mirror.com"));
        assert_eq!(cfg.hub.max_parallel_files, 8);
        assert_eq!(
            cfg.hub.token_ref,
            Some(crate::secrets::SecretRef::env("HF_TOKEN"))
        );

        let user_toml_hub =
            ConfigPatch::apply_patches_to_user_toml(Some("# Hub comment\n"), &[hub_patch], &cfg)?;
        assert!(user_toml_hub.contains("# Hub comment"));
        assert!(user_toml_hub.contains("[hub]"));
        assert!(user_toml_hub.contains("endpoint = \"https://hf-mirror.com\""));
        assert!(user_toml_hub.contains("max_parallel_files = 8"));
        assert!(user_toml_hub.contains("token_ref = \"env:HF_TOKEN\""));

        let parsed_hub = FlmConfig::from_toml(&user_toml_hub)?;
        assert_eq!(
            parsed_hub.hub.endpoint.as_deref(),
            Some("https://hf-mirror.com")
        );
        assert_eq!(parsed_hub.hub.max_parallel_files, 8);
        assert_eq!(
            parsed_hub.hub.token_ref,
            Some(crate::secrets::SecretRef::env("HF_TOKEN"))
        );

        // Reject invalid URL scheme (`ftp://...`)
        let bad_scheme_hub = ConfigPatch::HubSettings {
            endpoint: Some("ftp://mirror.example.com".to_owned()),
            max_parallel_files: Some(4),
            token: None,
        };
        assert!(matches!(
            bad_scheme_hub.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == crate::hub::HUB_ENDPOINT_KEY
        ));

        // Reject out-of-range max_parallel_files
        let zero_parallel = ConfigPatch::HubSettings {
            endpoint: None,
            max_parallel_files: Some(0),
            token: None,
        };
        assert!(matches!(
            zero_parallel.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == crate::hub::HUB_MAX_PARALLEL_FILES_KEY
        ));

        // 2. StorageRetention (`L150.F.2`)
        let storage_patch = ConfigPatch::StorageRetention {
            retention_days: Some(30),
            snapshot_interval_turns: Some(5),
        };
        assert_eq!(storage_patch.kind(), "storage_retention");
        storage_patch.apply_to(&mut cfg)?;
        assert_eq!(cfg.storage.retention_days, Some(30));
        assert_eq!(cfg.session.retention_days, 30);
        assert_eq!(cfg.storage.snapshot_interval_turns, Some(5));

        let user_toml_storage =
            ConfigPatch::apply_patches_to_user_toml(Some(&user_toml_hub), &[storage_patch], &cfg)?;
        assert!(user_toml_storage.contains("[storage]"));
        assert!(user_toml_storage.contains("retention_days = 30"));
        assert!(user_toml_storage.contains("snapshot_interval_turns = 5"));
        let parsed_storage = FlmConfig::from_toml(&user_toml_storage)?;
        assert_eq!(parsed_storage.storage.retention_days, Some(30));
        assert_eq!(parsed_storage.storage.snapshot_interval_turns, Some(5));

        let invalid_storage = ConfigPatch::StorageRetention {
            retention_days: Some(30),
            snapshot_interval_turns: Some(0),
        };
        assert!(matches!(
            invalid_storage.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "storage.snapshot_interval_turns"
        ));

        // 3. SamplingDefaults (`L150.F.3`)
        let sampling_patch = ConfigPatch::SamplingDefaults {
            temperature: Some(0.8),
            top_p: Some(0.95),
            top_k: Some(40),
            max_tokens: Some(8192),
        };
        assert_eq!(sampling_patch.kind(), "sampling_defaults");
        sampling_patch.apply_to(&mut cfg)?;
        assert!((cfg.sampling.temperature.as_f32() - 0.8).abs() < 1e-5);
        assert!((cfg.sampling.top_p.as_f32() - 0.95).abs() < 1e-5);
        assert_eq!(cfg.sampling.top_k, Some(40));
        assert_eq!(cfg.sampling.max_output_tokens, 8192);

        let user_toml_sampling = ConfigPatch::apply_patches_to_user_toml(
            Some(&user_toml_storage),
            &[sampling_patch],
            &cfg,
        )?;
        assert!(user_toml_sampling.contains("[sampling]"));
        assert!(user_toml_sampling.contains("top_k = 40"));
        assert!(user_toml_sampling.contains("max_output_tokens = 8192"));
        let parsed_sampling = FlmConfig::from_toml(&user_toml_sampling)?;
        assert_eq!(parsed_sampling.sampling.top_k, Some(40));
        assert_eq!(parsed_sampling.sampling.max_output_tokens, 8192);

        // 4. McpExposeBuiltinToolsAsServer & ShellDefaultEngine in-memory vs TOML document parity
        let mcp_enable = ConfigPatch::McpExposeBuiltinToolsAsServer(true);
        mcp_enable.apply_to(&mut cfg)?;
        let toml_mcp_en = ConfigPatch::apply_patches_to_user_toml(Some(""), &[mcp_enable], &cfg)?;
        let parsed_mcp_en = FlmConfig::from_toml(&toml_mcp_en)?;
        assert_eq!(parsed_mcp_en.mcp, cfg.mcp);

        let mcp_disable = ConfigPatch::McpExposeBuiltinToolsAsServer(false);
        mcp_disable.apply_to(&mut cfg)?;
        let toml_mcp_dis =
            ConfigPatch::apply_patches_to_user_toml(Some(&toml_mcp_en), &[mcp_disable], &cfg)?;
        let parsed_mcp_dis = FlmConfig::from_toml(&toml_mcp_dis)?;
        assert_eq!(parsed_mcp_dis.mcp, cfg.mcp);

        let shell_set = ConfigPatch::ShellDefaultEngine("zsh".to_owned());
        shell_set.apply_to(&mut cfg)?;
        let toml_shell_set = ConfigPatch::apply_patches_to_user_toml(Some(""), &[shell_set], &cfg)?;
        assert_eq!(
            FlmConfig::from_toml(&toml_shell_set)?
                .shell
                .default_engine
                .as_deref(),
            Some("zsh")
        );

        let shell_clear = ConfigPatch::ShellDefaultEngine("   ".to_owned());
        shell_clear.apply_to(&mut cfg)?;
        let toml_shell_clear =
            ConfigPatch::apply_patches_to_user_toml(Some(&toml_shell_set), &[shell_clear], &cfg)?;
        assert!(!toml_shell_clear.contains("default_engine"));
        assert_eq!(
            FlmConfig::from_toml(&toml_shell_clear)?
                .shell
                .default_engine,
            None
        );

        let invalid_sampling_temp = ConfigPatch::SamplingDefaults {
            temperature: Some(2.5),
            top_p: None,
            top_k: None,
            max_tokens: None,
        };
        assert!(matches!(
            invalid_sampling_temp.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == crate::sampling::SAMPLING_TEMPERATURE_KEY
        ));

        let invalid_sampling_top_k = ConfigPatch::SamplingDefaults {
            temperature: None,
            top_p: None,
            top_k: Some(0),
            max_tokens: None,
        };
        assert!(matches!(
            invalid_sampling_top_k.apply_to(&mut cfg),
            Err(ConfigError::InvalidValue { ref key, .. }) if key == "sampling.top_k"
        ));

        Ok(())
    }

    #[test]
    fn test_parse_model_tier_slot_error_lists_all_seven_tiers() {
        let err = parse_model_tier_slot("nonexistent_tier")
            .expect_err("invalid tier slot slug must return ConfigError::InvalidValue");
        match err {
            ConfigError::InvalidValue { expected, .. } => {
                for tier_str in [
                    TIER_TINY_STR,
                    TIER_SMALL_STR,
                    TIER_MEDIUM_STR,
                    TIER_LARGE_STR,
                    TIER_XLARGE_STR,
                    TIER_SMALL_CLOUD_STR,
                    TIER_LARGE_CLOUD_STR,
                ] {
                    assert!(
                        expected.contains(tier_str),
                        "expected string '{expected}' must contain '{tier_str}'"
                    );
                }
            }
            other => panic!("expected ConfigError::InvalidValue, got {other:?}"),
        }
    }
}
