#![forbid(unsafe_code)]
//! `FlmConfig` allowlist/denylist helper methods and command pattern matching.

use std::{net::IpAddr, path::Path, str::FromStr};

use crate::{
    error::ConfigError,
    hooks::HookConfig,
    schema::{
        ApprovalGrantScope, Decision, FlmConfig, SessionExecutionMode,
        shell_safety::{
            candidate_glob_or_traversal_targets_denylist,
            contains_disallowed_shell_allowlist_syntax, contains_shell_chaining_or_redirection,
            dequote_shell_command, expand_home_env_vars_variants, is_dangerous_find_command,
            match_command_pattern, split_shell_segments_and_unwrap,
        },
    },
    security::{expand_tilde_for_denylist, is_ssrf_blocked_hostname, is_ssrf_blocked_ip},
};

impl FlmConfig {
    /// Checks if a path is within the app-local workspace root.
    #[must_use]
    pub fn is_inside_app_local_sandbox(&self, path: &Path) -> bool {
        let Ok(root) = crate::security::try_resolve_path_preserving_nonexistent(Path::new(
            &self.sandbox.app_local_root,
        )) else {
            return false;
        };
        let Ok(resolved_target) = crate::security::try_resolve_path_preserving_nonexistent(path)
        else {
            return false;
        };
        resolved_target.starts_with(&root)
    }

    /// Checks if an exact file path is present in the allowlist.
    #[must_use]
    pub fn is_file_allowlisted(&self, path: &Path) -> bool {
        let Ok(resolved_target) = crate::security::try_resolve_path_preserving_nonexistent(path)
        else {
            return false;
        };
        self.filesystem.allowlist.files.iter().any(|allowed_str| {
            crate::security::try_resolve_path_preserving_nonexistent(Path::new(allowed_str))
                .is_ok_and(|allowed_path| resolved_target == allowed_path)
        })
    }

    /// Checks if a path resides inside an allowlisted directory.
    #[must_use]
    pub fn is_dir_allowlisted(&self, path: &Path) -> bool {
        let Ok(resolved_target) = crate::security::try_resolve_path_preserving_nonexistent(path)
        else {
            return false;
        };
        self.filesystem
            .allowlist
            .directories
            .iter()
            .any(|allowed_str| {
                crate::security::try_resolve_path_preserving_nonexistent(Path::new(allowed_str))
                    .is_ok_and(|allowed_dir| resolved_target.starts_with(&allowed_dir))
            })
    }

    /// Checks if a shell command matches any hard-blocked deny pattern or forbidden `find -exec`/`-delete`.
    #[must_use]
    pub fn is_shell_command_hard_denied(&self, command: &str) -> bool {
        let trimmed = command.trim();
        let dequoted = dequote_shell_command(trimmed);
        if is_dangerous_find_command(trimmed) || is_dangerous_find_command(&dequoted) {
            return true;
        }
        let mut segments = split_shell_segments_and_unwrap(trimmed);
        for dseg in split_shell_segments_and_unwrap(&dequoted) {
            if !segments.contains(&dseg) {
                segments.push(dseg);
            }
        }
        if self.shell.deny_patterns.iter().any(|pattern| {
            match_deny_pattern(pattern, trimmed)
                || match_deny_pattern(pattern, &dequoted)
                || segments
                    .iter()
                    .any(|seg| match_deny_pattern(pattern, seg.as_str()))
        }) {
            return true;
        }

        let mut check_variants = vec![trimmed.to_owned(), dequoted.clone()];
        for expanded in expand_home_env_vars_variants(trimmed) {
            if !check_variants.contains(&expanded) {
                check_variants.push(expanded);
            }
        }
        for expanded in expand_home_env_vars_variants(&dequoted) {
            if !check_variants.contains(&expanded) {
                check_variants.push(expanded);
            }
        }

        for check_str in &check_variants {
            for raw_token in check_str.split(|c: char| {
                c.is_whitespace() || matches!(c, ';' | '|' | '&' | '(' | ')' | '<' | '>' | '`')
            }) {
                let token = raw_token.trim_matches(|c: char| matches!(c, '"' | '\''));
                if token.is_empty() {
                    continue;
                }
                let candidate = token.split_once('=').map_or(token, |(_k, v)| {
                    v.trim_matches(|c: char| matches!(c, '"' | '\''))
                });
                let dequoted_cand = dequote_shell_command(candidate);
                for cand in [candidate, dequoted_cand.as_str()] {
                    if (cand.contains('/') || cand.contains('\\') || cand.starts_with('~'))
                        && (self.is_path_hard_denied(Path::new(cand))
                            || candidate_glob_or_traversal_targets_denylist(
                                cand,
                                &self.filesystem.denylist.paths,
                            ))
                    {
                        return true;
                    }
                    if candidate_glob_or_traversal_targets_denylist(
                        cand,
                        &self.filesystem.denylist.paths,
                    ) {
                        return true;
                    }
                }
            }
        }

        for denied_str in &self.filesystem.denylist.paths {
            let clean_denied = denied_str.trim();
            if clean_denied.is_empty() {
                continue;
            }
            if check_variants
                .iter()
                .any(|v| command_mentions_denied_token(v, clean_denied))
            {
                return true;
            }
            let expanded = expand_tilde_for_denylist(Path::new(clean_denied));
            let expanded_str = expanded.to_string_lossy();
            if !expanded_str.is_empty()
                && check_variants
                    .iter()
                    .any(|v| command_mentions_denied_token(v, expanded_str.as_ref()))
            {
                return true;
            }
            if let Some(home_rel) = clean_denied
                .strip_prefix("~/")
                .or_else(|| clean_denied.strip_prefix("~\\"))
                .map(|s| s.trim_start_matches(['/', '\\']))
                && !home_rel.is_empty()
                && check_variants
                    .iter()
                    .any(|v| command_mentions_home_relative_suffix(v, home_rel))
            {
                return true;
            }
        }

        false
    }

    /// Checks if a shell command matches any allowlisted pattern (rejecting command chaining, subshells, redirections, quotes/globs/`~`/`..`, and dangerous `find`).
    #[must_use]
    pub fn is_shell_command_allowlisted(&self, command: &str) -> bool {
        let trimmed = command.trim();
        if trimmed.is_empty()
            || contains_shell_chaining_or_redirection(trimmed)
            || contains_disallowed_shell_allowlist_syntax(trimmed)
            || is_dangerous_find_command(trimmed)
            || self.is_shell_command_hard_denied(trimmed)
        {
            return false;
        }
        self.shell
            .command_patterns
            .iter()
            .any(|pattern| match_command_pattern(pattern, trimmed))
    }

    /// Applies a granular approval grant scope from an interactive popup to this config.
    pub fn apply_grant_scope(&mut self, scope: &ApprovalGrantScope, target: &str) -> bool {
        match scope {
            ApprovalGrantScope::AllowThisFileAlways => {
                let clean = target.trim().to_owned();
                if !self.filesystem.allowlist.files.contains(&clean) {
                    self.filesystem.allowlist.files.push(clean);
                    return true;
                }
            }
            ApprovalGrantScope::AllowThisFolderAlways => {
                let p = Path::new(target.trim());
                let folder = if p.is_dir() {
                    target.trim().to_owned()
                } else if let Some(parent) = p.parent() {
                    parent.to_string_lossy().to_string()
                } else {
                    target.trim().to_owned()
                };
                if !self.filesystem.allowlist.directories.contains(&folder) {
                    self.filesystem.allowlist.directories.push(folder);
                    return true;
                }
            }
            ApprovalGrantScope::NeverAllowPath => {
                let clean = target.trim().to_owned();
                if !self.filesystem.denylist.paths.contains(&clean) {
                    self.filesystem.denylist.paths.push(clean);
                    return true;
                }
            }
            ApprovalGrantScope::AllowExactCommandAlways => {
                let clean = target.trim().to_owned();
                if !self.shell.command_patterns.contains(&clean) {
                    self.shell.command_patterns.push(clean);
                    return true;
                }
            }
            ApprovalGrantScope::AllowCommandPrefixAlways => {
                let prefix = if target.trim().ends_with('*') {
                    target.trim().to_owned()
                } else {
                    format!("{}*", target.trim())
                };
                if !self.shell.command_patterns.contains(&prefix) {
                    self.shell.command_patterns.push(prefix);
                    return true;
                }
            }
            ApprovalGrantScope::NeverAllowCommand => {
                let clean = target.trim().to_owned();
                if !self.shell.deny_patterns.contains(&clean) {
                    self.shell.deny_patterns.push(clean);
                    return true;
                }
            }
            ApprovalGrantScope::AllowOnce
            | ApprovalGrantScope::AllowForSession
            | ApprovalGrantScope::DenyOnce
            | ApprovalGrantScope::RunCommandOnce
            | ApprovalGrantScope::AllowCommandForSession
            | ApprovalGrantScope::AbortScript => {}
        }
        false
    }

    /// Resolve the user-facing hook scopes, lowest precedence first: global, project, session.
    ///
    /// See [`HookConfig::resolve_scopes`] for the override semantics.
    #[must_use]
    pub fn resolve_hooks(
        global: &[HookConfig],
        project: &[HookConfig],
        session: &[HookConfig],
    ) -> Vec<HookConfig> {
        HookConfig::resolve_scopes(&[global, project, session])
    }

    /// Evaluates filesystem access authorization for a given path and operation.
    #[must_use]
    pub fn evaluate_fs_access(
        &self,
        mode: SessionExecutionMode,
        path: &Path,
        is_write: bool,
    ) -> Decision {
        if self.is_path_hard_denied(path) {
            return Decision::Deny;
        }

        if mode.is_anonymous() {
            if is_write && self.sandbox.strict_ram_only_in_anonymous {
                return Decision::Deny;
            }
            if self.is_inside_app_local_sandbox(path) {
                return Decision::Approve;
            }
            return Decision::AskUser;
        }

        if mode.is_yolo() {
            return Decision::Approve;
        }

        if self.sandbox.allow_app_local_writes_in_standard && self.is_inside_app_local_sandbox(path)
        {
            return Decision::Approve;
        }

        if self.is_file_allowlisted(path) || self.is_dir_allowlisted(path) {
            return Decision::Approve;
        }

        Decision::AskUser
    }

    /// Evaluates desktop/mobile shell command authorization.
    #[must_use]
    pub fn evaluate_shell_command(&self, mode: SessionExecutionMode, command: &str) -> Decision {
        const SHELL_TOOL_KEY: &str = "shell";

        if !self.shell.enabled_on_desktop && !self.shell.enabled_on_mobile {
            return Decision::Deny;
        }

        if self.is_shell_command_hard_denied(command) {
            return Decision::Deny;
        }

        if mode.is_anonymous() || mode.is_plan_read_only() {
            return Decision::Deny;
        }

        let explicit_policy = self
            .policy
            .tool_overrides
            .get(SHELL_TOOL_KEY)
            .copied()
            .unwrap_or(self.policy.dangerous);
        if explicit_policy.is_denied() {
            return Decision::Deny;
        }
        if explicit_policy.is_approved() {
            return Decision::Approve;
        }

        if mode.is_yolo() || self.shell.full_shell {
            return Decision::Approve;
        }

        if self.is_shell_command_allowlisted(command) {
            return Decision::Approve;
        }

        Decision::AskUser
    }

    /// Evaluates network fetch authorization.
    #[must_use]
    pub fn evaluate_network_access(
        &self,
        mode: SessionExecutionMode,
        host: &str,
        ip: &IpAddr,
    ) -> Decision {
        if is_ssrf_blocked_hostname(host) {
            return Decision::Deny;
        }

        if is_ssrf_blocked_ip(ip, self.network.allow_lan_access) {
            return Decision::Deny;
        }

        let clean_host = host.trim().to_ascii_lowercase();
        if self
            .network
            .blocked_domains
            .iter()
            .any(|d| clean_host == d.to_ascii_lowercase() || clean_host.ends_with(&format!(".{d}")))
        {
            return Decision::Deny;
        }

        if mode.is_yolo() || mode.is_anonymous() {
            return Decision::Approve;
        }

        if !self.network.allowed_domains.is_empty() {
            let matched = self.network.allowed_domains.iter().any(|d| {
                clean_host == d.to_ascii_lowercase() || clean_host.ends_with(&format!(".{d}"))
            });
            if matched {
                return Decision::Approve;
            }
            return Decision::AskUser;
        }

        Decision::Approve
    }

    /// Checks if a path matches any hard denylist entry, failing closed (`true`) if symlink
    /// indirection exceeds [`crate::security::MAX_SYMLINK_DEPTH`].
    #[must_use]
    pub fn is_path_hard_denied(&self, path: &Path) -> bool {
        let Ok(normalized_target) = crate::security::try_resolve_path_for_denylist(path) else {
            tracing::warn!(
                path = %path.display(),
                "Failing closed in is_path_hard_denied due to excessive symlink indirection"
            );
            return true;
        };
        for denied_str in &self.filesystem.denylist.paths {
            if crate::security::path_matches_denylist_entry(&normalized_target, denied_str) {
                return true;
            }
        }
        false
    }
}

fn command_mentions_home_relative_suffix(command: &str, home_rel: &str) -> bool {
    let needle = format!("/{home_rel}");
    let mut start = 0usize;
    while let Some(rel) = command.get(start..).and_then(|s| s.find(&needle)) {
        let idx = start + rel;
        let end = idx + needle.len();
        let right_ok = end == command.len()
            || command
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_some_and(|ch| is_shell_path_boundary_char(ch) || ch == '/' || ch == '\\');
        let prefix = command.get(..idx).unwrap_or("");
        let left_looks_like_var_or_tilde = prefix
            .rsplit_once(is_shell_path_boundary_char)
            .map_or(prefix, |(_before, tok)| tok);
        if right_ok
            && (left_looks_like_var_or_tilde.starts_with('$')
                || left_looks_like_var_or_tilde.starts_with('~'))
        {
            return true;
        }
        start = idx.saturating_add(1);
    }
    false
}

fn match_deny_pattern(pattern: &str, command: &str) -> bool {
    let p = pattern.trim();
    let c = command.trim();
    if p == "*" {
        return true;
    }
    if let Some(prefix) = p.strip_suffix('*') {
        c.starts_with(prefix)
    } else {
        c == p
    }
}

const fn is_shell_path_boundary_char(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '"' | '\'' | ';' | '|' | '&' | '(' | ')' | '<' | '>' | '=' | ':' | '`'
        )
}

fn command_mentions_denied_token(command: &str, denied: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = command.get(start..).and_then(|s| s.find(denied)) {
        let idx = start + rel;
        let end = idx + denied.len();
        let left_ok = idx == 0
            || command
                .get(..idx)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|ch| is_shell_path_boundary_char(ch) || ch == '/' || ch == '\\');
        let right_ok = end == command.len()
            || command
                .get(end..)
                .and_then(|s| s.chars().next())
                .is_some_and(|ch| is_shell_path_boundary_char(ch) || ch == '/' || ch == '\\');
        if left_ok && right_ok {
            return true;
        }
        start = idx.saturating_add(1);
    }
    false
}

pub(super) const fn default_schema_version() -> u32 {
    crate::DEFAULT_SCHEMA_VERSION
}

pub(super) const fn default_true() -> bool {
    true
}

pub(super) fn default_routing_target() -> String {
    "local".to_owned()
}

pub(super) const fn default_long_context_threshold() -> usize {
    96_000
}

pub(super) const fn default_quantum_tokens() -> usize {
    64
}

pub(super) const fn default_interactive_weight() -> u32 {
    4
}

pub(super) const fn default_background_weight() -> u32 {
    2
}

pub(super) const fn default_bulk_weight() -> u32 {
    1
}

impl FlmConfig {
    /// Validates integrity of configuration entries (denylist existence, allowlist validity).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if any configuration invariant is violated.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.execution.validate()?;
        self.server.validate()?;
        self.session.validate()?;
        self.agent.validate()?;
        self.sampling.validate()?;
        self.memory.validate()?;
        self.hub.validate()?;
        self.keybindings.validate()?;
        self.mcp.validate()?;
        self.ext.validate()?;
        self.engine.validate()?;
        self.model_tiers.validate()?;
        self.placement.validate()?;
        self.adapters.validate()?;
        for (idx, remote) in self.backends.remote.iter().enumerate() {
            remote.require_default_model()?;
            if remote.resolved_endpoint().trim().is_empty() {
                return Err(ConfigError::InvalidValue {
                    key: format!("backends.remote[{idx}].endpoint"),
                    value: remote.endpoint.clone(),
                    expected: "an explicit non-empty HTTP/HTTPS endpoint URL".to_owned(),
                });
            }
        }
        for file in &self.filesystem.allowlist.files {
            if file.trim().is_empty() {
                return Err(ConfigError::UnresolvableAllowlistEntry {
                    path: file.clone(),
                    reason: "allowlist file path cannot be empty".to_owned(),
                });
            }
        }
        for dir in &self.filesystem.allowlist.directories {
            if dir.trim().is_empty() {
                return Err(ConfigError::UnresolvableAllowlistEntry {
                    path: dir.clone(),
                    reason: "allowlist directory path cannot be empty".to_owned(),
                });
            }
        }
        for path in &self.filesystem.denylist.paths {
            if path.trim().is_empty() {
                return Err(ConfigError::UnresolvableAllowlistEntry {
                    path: path.clone(),
                    reason: "denylist path cannot be empty".to_owned(),
                });
            }
        }
        Ok(())
    }
}

impl FlmConfig {
    /// Returns the configured model path, if any.
    #[must_use]
    pub fn model_path(&self) -> Option<&str> {
        self.backends.local.model_path.as_deref()
    }

    /// Returns the configured server port, if any.
    #[must_use]
    pub const fn port(&self) -> Option<u16> {
        self.server.port
    }

    /// Returns the configured server host, if any.
    #[must_use]
    pub fn host(&self) -> Option<&str> {
        self.server.host.as_deref()
    }

    /// Returns the configured server API key, if any.
    #[must_use]
    pub fn api_key(&self) -> Option<&str> {
        self.server.api_key.as_deref()
    }

    /// Returns the default session execution mode.
    #[must_use]
    pub const fn execution_mode(&self) -> SessionExecutionMode {
        self.execution.default_mode
    }

    /// Returns `true` if `model_id` is permitted by `routing.allowed_models`
    /// (when `routing.allowed_models` is empty, no allowlist restriction is applied).
    #[must_use]
    pub fn is_model_allowed(&self, model_id: &str) -> bool {
        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.routing.allowed_models.is_empty()
            || self
                .routing
                .allowed_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(trimmed))
    }

    /// Computes a hash of the hook configuration to be mixed into the `ConfigFingerprint`.
    #[must_use]
    pub fn hook_fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.hooks.hash(&mut hasher);
        hasher.finish()
    }

    /// Parses an `FlmConfig` (`FlmConfig`) from a TOML string, denying unknown fields.
    ///
    /// # Errors
    /// Returns [`ConfigError::TomlParse`] if the TOML is malformed or contains unknown keys.
    pub fn from_toml(content: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(content).map_err(|err| ConfigError::TomlParse {
            file: None,
            message: err.to_string(),
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Serializes this configuration to a formatted TOML string.
    ///
    /// # Errors
    /// Returns [`ConfigError::TomlSerialize`] if serialization fails.
    pub fn to_toml(&self) -> Result<String, ConfigError> {
        toml::to_string_pretty(self).map_err(|err| ConfigError::TomlSerialize {
            message: err.to_string(),
        })
    }
}

use serde::{Deserialize, Serialize};

/// `[engine.moe]` dynamic Top-$p$ routing and cold-tail pruning configuration (`L83.A.9`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineMoeConfig {
    /// Dynamic Top-$p$ expert routing cutoff (`Some(0.90)` in `Class S`, `None` in `Class R`).
    #[serde(default)]
    pub top_p_experts: Option<f32>,
    /// Minimum number of experts retained per token (`2`).
    #[serde(default = "default_moe_min_k")]
    pub min_k: usize,
    /// Maximum number of experts selected per token (`6`).
    #[serde(default = "default_moe_max_k")]
    pub max_k: usize,
    /// Additive logit bonus for resident experts when `cold_slot_pressure > 0.85` (`0.03` in `Class S`, `0.0` in `Class R`).
    #[serde(default)]
    pub locality_bias_delta: f32,
    /// Maximum unique cold experts loaded per layer in `Class S` prefill (`24`).
    #[serde(default = "default_moe_max_cold_experts")]
    pub max_cold_experts_per_layer: usize,
    /// Singleton miss weight floor (`0.04` in `Class S`, `0.0` in `Class R`).
    #[serde(default)]
    pub singleton_miss_weight_floor: f32,
}

impl Default for EngineMoeConfig {
    fn default() -> Self {
        Self::default_class_r()
    }
}

impl EngineMoeConfig {
    /// `Class R` default (`top_p_experts: None`, `locality_bias_delta: 0.0`, `singleton_miss_weight_floor: 0.0`).
    #[must_use]
    pub const fn default_class_r() -> Self {
        Self {
            top_p_experts: None,
            min_k: 2,
            max_k: 6,
            locality_bias_delta: 0.0,
            max_cold_experts_per_layer: usize::MAX,
            singleton_miss_weight_floor: 0.0,
        }
    }

    /// `Class S` default (`top_p_experts: Some(0.90)`, `min_k: 2`, `max_k: 6`, `locality_bias_delta: 0.03`, `max_cold_experts_per_layer: 24`, `singleton_miss_weight_floor: 0.04`).
    #[must_use]
    pub const fn default_class_s() -> Self {
        Self {
            top_p_experts: Some(0.90),
            min_k: 2,
            max_k: 6,
            locality_bias_delta: 0.03,
            max_cold_experts_per_layer: 24,
            singleton_miss_weight_floor: 0.04,
        }
    }
}

impl PartialEq for EngineMoeConfig {
    fn eq(&self, other: &Self) -> bool {
        self.top_p_experts.map(f32::to_bits) == other.top_p_experts.map(f32::to_bits)
            && self.min_k == other.min_k
            && self.max_k == other.max_k
            && self.locality_bias_delta.to_bits() == other.locality_bias_delta.to_bits()
            && self.max_cold_experts_per_layer == other.max_cold_experts_per_layer
            && self.singleton_miss_weight_floor.to_bits()
                == other.singleton_miss_weight_floor.to_bits()
    }
}
impl Eq for EngineMoeConfig {}

/// Canonical dot-path configuration key for `[engine].wgpu_shader_bounds` (`L192.B`).
pub const ENGINE_WGPU_SHADER_BOUNDS_KEY: &str = "engine.wgpu_shader_bounds";

/// Canonical serialized value for [`WgpuShaderBoundsConfig::Checked`].
pub const WGPU_SHADER_BOUNDS_CHECKED_STR: &str = "checked";

/// Canonical serialized value for [`WgpuShaderBoundsConfig::Trusted`].
pub const WGPU_SHADER_BOUNDS_TRUSTED_STR: &str = "trusted";

/// Shader runtime bounds-check policy for the native `wgpu` backend
/// (`[engine].wgpu_shader_bounds`, `L192.B`, `L196.B`).
///
/// Defaults to [`Self::default_for_native_platform`]: [`Self::Trusted`] on native Apple macOS and
/// iOS (eliminating Naga's injected Metal bounds-check overhead on audited first-party shaders) and
/// [`Self::Checked`] on all other targets. Explicit `wgpu_shader_bounds = "checked"` or
/// `GPU_COMPUTE_WGPU_TRUSTED_SHADERS=0|false` overrides Apple back to [`Self::Checked`], and
/// `wasm32` browser WebGPU unconditionally enforces [`Self::Checked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WgpuShaderBoundsConfig {
    /// Enforce Naga runtime buffer bounds checks and loop bounding.
    Checked,
    /// Omit Naga runtime bounds checks and loop bounding on native `wgpu` targets.
    Trusted,
}

impl Default for WgpuShaderBoundsConfig {
    fn default() -> Self {
        Self::default_for_native_platform()
    }
}

impl WgpuShaderBoundsConfig {
    /// Returns the canonical default for `(is_apple_vendor, is_wasm32)` (`L196.B`).
    ///
    /// Returns [`Self::Trusted`] strictly on native Apple (`is_apple_vendor && !is_wasm32`) and
    /// [`Self::Checked`] on Linux, Windows, Android, and all `wasm32` browser targets.
    #[must_use]
    pub const fn default_for_target(is_apple_vendor: bool, is_wasm32: bool) -> Self {
        if is_apple_vendor && !is_wasm32 {
            Self::Trusted
        } else {
            Self::Checked
        }
    }

    /// Returns the platform-native default (`Trusted` on native macOS/iOS, `Checked` elsewhere; `L196.B`).
    #[must_use]
    pub const fn default_for_native_platform() -> Self {
        Self::default_for_target(cfg!(target_vendor = "apple"), cfg!(target_arch = "wasm32"))
    }

    /// Parses the canonical setting string (`"checked"` or `"trusted"`).
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] for any unrecognized string.
    pub fn parse(raw: &str) -> Result<Self, ConfigError> {
        match raw.trim() {
            WGPU_SHADER_BOUNDS_CHECKED_STR => Ok(Self::Checked),
            WGPU_SHADER_BOUNDS_TRUSTED_STR => Ok(Self::Trusted),
            other => Err(ConfigError::InvalidValue {
                key: ENGINE_WGPU_SHADER_BOUNDS_KEY.to_owned(),
                value: other.to_owned(),
                expected: "'checked' or 'trusted'".to_owned(),
            }),
        }
    }

    /// Returns the canonical serialized representation (`"checked"` or `"trusted"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checked => WGPU_SHADER_BOUNDS_CHECKED_STR,
            Self::Trusted => WGPU_SHADER_BOUNDS_TRUSTED_STR,
        }
    }

    /// Returns `true` when [`Self::Trusted`] is selected.
    #[must_use]
    pub const fn is_trusted(self) -> bool {
        matches!(self, Self::Trusted)
    }
}

impl std::fmt::Display for WgpuShaderBoundsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for WgpuShaderBoundsConfig {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// `[engine]` inference engine and MoE execution tunables (`L83.A.9`, `L192.B`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// Native `wgpu` shader runtime bounds-check policy (`"checked"` or `"trusted"`, `L192.B`).
    #[serde(default)]
    pub wgpu_shader_bounds: WgpuShaderBoundsConfig,
    /// Optional explicit KV cache precision override (`[engine] kv_cache_type`, `Track L197`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_type: Option<super::KvCacheTypeConfig>,
    /// Training-free `WHT-2bit` sparse KV page-selection policy (`[engine.sparse_kv]`, `Track L197`).
    #[serde(default)]
    pub sparse_kv: super::SparseKvConfig,
    /// MoE routing and prefill tail-pruning configuration (`[engine.moe]`).
    #[serde(default)]
    pub moe: EngineMoeConfig,
    /// Multi-device placement configuration (`[engine.placement]`, `L140.A.2`).
    #[serde(default)]
    pub placement: EnginePlacementConfig,
}

impl EngineConfig {
    /// Returns `true` if `self` equals [`Self::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// # Errors
    /// Returns [`ConfigError`] if sparse KV or placement configuration is invalid.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.sparse_kv.validate()?;
        self.placement.validate()
    }
}

/// Multi-device partitioning strategy (`--split-mode none|layer|row`, `L140.A.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitMode {
    /// Single-device execution (no partitioning).
    #[default]
    None,
    /// Contiguous layer-range pipeline partitioning across devices.
    Layer,
    /// Tensor row-parallel partitioning across devices.
    Row,
}

impl SplitMode {
    /// Parses a split mode from a string (`"none"`, `"layer"`, `"row"`).
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the mode is unrecognized.
    pub fn parse(s: &str) -> Result<Self, ConfigError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "single" => Ok(Self::None),
            "layer" | "layers" => Ok(Self::Layer),
            "row" | "rows" => Ok(Self::Row),
            other => Err(ConfigError::InvalidValue {
                key: "engine.placement.split_mode".to_owned(),
                value: other.to_owned(),
                expected: "'none', 'layer', or 'row'".to_owned(),
            }),
        }
    }

    /// Static string representation of the split mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Layer => "layer",
            Self::Row => "row",
        }
    }
}

impl FromStr for SplitMode {
    type Err = ConfigError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// `[engine.placement]` multi-device partitioning and tensor split configuration (`L140.A.2`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EnginePlacementConfig {
    /// Multi-device partitioning mode (`none`, `layer`, `row`).
    #[serde(default)]
    pub split_mode: SplitMode,
    /// Ordered list of device indices assigned to the placement plan.
    #[serde(default)]
    pub devices: Vec<usize>,
    /// Proportional VRAM or layer split weights per device.
    #[serde(default)]
    pub tensor_split: Vec<f32>,
}

impl PartialEq for EnginePlacementConfig {
    fn eq(&self, other: &Self) -> bool {
        self.split_mode == other.split_mode
            && self.devices == other.devices
            && self.tensor_split.len() == other.tensor_split.len()
            && self
                .tensor_split
                .iter()
                .zip(other.tensor_split.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }
}

impl Eq for EnginePlacementConfig {}

impl EnginePlacementConfig {
    /// Returns `true` if `self` equals [`Self::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// # Errors
    /// Returns [`ConfigError`] if `tensor_split` does not match device count or contains invalid floats.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let device_count = if self.devices.is_empty() {
            1
        } else {
            self.devices.len()
        };
        if !self.tensor_split.is_empty() && self.tensor_split.len() != device_count {
            return Err(ConfigError::InvalidValue {
                key: "engine.placement.tensor_split".to_owned(),
                value: format!("len={}", self.tensor_split.len()),
                expected: format!("matching device count ({device_count})"),
            });
        }
        for (i, &w) in self.tensor_split.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(ConfigError::InvalidValue {
                    key: format!("engine.placement.tensor_split[{i}]"),
                    value: w.to_string(),
                    expected: "finite and non-negative".to_owned(),
                });
            }
        }
        Ok(())
    }
}

const fn default_moe_min_k() -> usize {
    2
}
const fn default_moe_max_k() -> usize {
    6
}
const fn default_moe_max_cold_experts() -> usize {
    24
}

/// Thread scheduling priority for CPU workers (`[cpu] priority = "normal" | "high"`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum CpuPriority {
    /// Standard scheduling priority.
    #[default]
    Normal,
    /// Elevated priority for latency-sensitive execution.
    High,
}

impl CpuPriority {
    /// Returns the static string representation of this priority.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::High => "high",
        }
    }
}

impl std::fmt::Display for CpuPriority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CpuPriority {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "normal" => Ok(Self::Normal),
            "high" => Ok(Self::High),
            other => Err(ConfigError::InvalidValue {
                key: "cpu.priority".to_owned(),
                value: other.to_owned(),
                expected: "one of: normal, high".to_owned(),
            }),
        }
    }
}

/// CPU execution configuration table in `agent.toml` (`[cpu]`, `L141.A.2` / `L141.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuConfig {
    /// Thread count for generation / decode (`[cpu] threads`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    /// Thread count for batch / prompt prefill (`[cpu] threads_batch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads_batch: Option<usize>,
    /// Threadpool spin-polling duration before park in microseconds (`[cpu] poll_us`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poll_us: Option<u64>,
    /// CPU core affinity list (`[cpu] affinity = [0, 1, 2, 3]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub affinity: Vec<usize>,
    /// Thread scheduling priority (`[cpu] priority = "normal" | "high"`).
    #[serde(default)]
    pub priority: CpuPriority,
    /// Load-time 4-row interleaved weight repack for resident host projections (`[cpu] repack = true`).
    #[serde(default = "default_true")]
    pub repack: bool,
    /// Lock mapped weight regions into RAM to prevent page swapping (`[cpu] mlock = false`, `L141.C.2`).
    #[serde(default)]
    pub mlock: bool,
}

impl Default for CpuConfig {
    fn default() -> Self {
        Self {
            threads: None,
            threads_batch: None,
            poll_us: None,
            affinity: Vec::new(),
            priority: CpuPriority::default(),
            repack: true,
            mlock: false,
        }
    }
}

impl CpuConfig {
    /// Returns `true` when [`CpuConfig`] matches default values.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }

    /// Validates CPU configuration settings and rejects legacy environment variables.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `threads` or `threads_batch` is 0,
    /// or [`ConfigError::LegacyEnvVarSet`] if `FLM_CPU_THREADS` is present.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.threads == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "cpu.threads".to_owned(),
                value: "0".to_owned(),
                expected: "a non-zero positive integer".to_owned(),
            });
        }
        if self.threads_batch == Some(0) {
            return Err(ConfigError::InvalidValue {
                key: "cpu.threads_batch".to_owned(),
                value: "0".to_owned(),
                expected: "a non-zero positive integer".to_owned(),
            });
        }
        if std::env::var_os("FLM_CPU_THREADS").is_some() {
            return Err(ConfigError::LegacyEnvVarSet {
                legacy_var: "FLM_CPU_THREADS".to_owned(),
                replacement_var: "[cpu] threads".to_owned(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{CpuConfig, FlmConfig};

    #[test]
    fn test_cpu_config_repack_default_and_toml_parse() -> Result<(), Box<dyn std::error::Error>> {
        let default_cpu = CpuConfig::default();
        assert!(
            default_cpu.repack,
            "CpuConfig::default().repack must be true"
        );
        assert!(
            !default_cpu.mlock,
            "CpuConfig::default().mlock must default to false"
        );

        let cfg_default: FlmConfig = toml::from_str("")?;
        assert!(cfg_default.cpu.repack, "[cpu] repack must default to true");
        assert!(!cfg_default.cpu.mlock, "[cpu] mlock must default to false");

        let cfg_disabled: FlmConfig = toml::from_str("[cpu]\nrepack = false\n")?;
        assert!(
            !cfg_disabled.cpu.repack,
            "[cpu] repack = false must parse as false"
        );

        let cfg_enabled: FlmConfig = toml::from_str("[cpu]\nrepack = true\n")?;
        assert!(
            cfg_enabled.cpu.repack,
            "[cpu] repack = true must parse as true"
        );

        let cfg_mlock_true: FlmConfig = toml::from_str("[cpu]\nmlock = true\n")?;
        assert!(
            cfg_mlock_true.cpu.mlock,
            "[cpu] mlock = true must parse as true"
        );

        let cfg_mlock_false: FlmConfig = toml::from_str("[cpu]\nmlock = false\n")?;
        assert!(
            !cfg_mlock_false.cpu.mlock,
            "[cpu] mlock = false must parse as false"
        );
        Ok(())
    }
}
