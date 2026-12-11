#![forbid(unsafe_code)]
//! Agent configuration inspection and modification tools (`config_get` / `config_set`).
//!
//! Provides [`ConfigGetTool`] and [`ConfigSetTool`] implementing both [`llm_tool::RustTool`]
//! and [`crate::tool::Tool`]. All mutations operate on [`ConfigPatch`] and enforce
//! security boundaries defined by [`Permission::ConfigWrite`] and [`crate::policy::AGENT_LOCKED_KEYS`].

use std::sync::{Arc, RwLock};

use flm_config::{ConfigError, ConfigPatch, FlmConfig};
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    policy::is_agent_locked_key,
    tool::{Tool, ToolError, ToolSpec},
    types::ToolName,
};

/// Canonical tool name for retrieving agent configuration settings.
pub const TOOL_NAME_CONFIG_GET: &str = "config_get";

/// Canonical tool name for modifying agent configuration settings.
pub const TOOL_NAME_CONFIG_SET: &str = "config_set";

/// Status string returned when a configuration change is successfully applied.
pub const CONFIG_STATUS_APPLIED: &str = "applied";

/// Strongly typed errors in config tool execution.
#[derive(Debug, thiserror::Error)]
pub enum ConfigToolError {
    /// The specified configuration key is in `AGENT_LOCKED_KEYS` and cannot be modified.
    #[error("configuration key '{0}' is locked and cannot be modified by the agent")]
    LockedKey(String),

    /// Agent configuration modification is globally disabled.
    #[error(
        "agent configuration modification is disabled (`[tools].allow_agent_config_edit = false`)"
    )]
    EditDisabled,

    /// Unrecognized or unsupported configuration key.
    #[error("unsupported configuration key '{0}'")]
    UnsupportedKey(String),

    /// Invalid value provided for the configuration key.
    #[error("invalid value for configuration key '{key}': {reason}")]
    InvalidValue {
        /// Key name.
        key: String,
        /// Detail of validation failure.
        reason: String,
    },

    /// Underlying flm-config error.
    #[error("configuration error: {0}")]
    Config(#[from] ConfigError),

    /// Configuration application failed and was rolled back to prior valid state.
    #[error("configuration rollback: {diagnostic}")]
    Rollback {
        /// Target key.
        key: String,
        /// Detail of the failure and rollback.
        diagnostic: String,
    },

    /// JSON serialization error.
    #[error("failed serializing tool result: {0}")]
    Serialization(#[from] serde_json::Error),
}

impl From<ConfigToolError> for ToolError {
    fn from(err: ConfigToolError) -> Self {
        match err {
            ConfigToolError::LockedKey(key) => Self::PermissionDenied {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                permission: Permission::ConfigWrite,
                reason: format!("configuration key '{key}' is immutable by agent policy"),
            },
            ConfigToolError::EditDisabled => Self::PermissionDenied {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                permission: Permission::ConfigWrite,
                reason:
                    "agent config editing is disabled ([tools].allow_agent_config_edit = false)"
                        .to_owned(),
            },
            ConfigToolError::UnsupportedKey(key) => Self::InvalidArgs {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                reason: format!("unsupported configuration key '{key}'"),
            },
            ConfigToolError::InvalidValue { key, reason } => Self::InvalidArgs {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                reason: format!("invalid value for '{key}': {reason}"),
            },
            ConfigToolError::Rollback { diagnostic, .. } => Self::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                message: diagnostic,
            },
            ConfigToolError::Config(cfg_err) => Self::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                message: cfg_err.to_string(),
            },
            ConfigToolError::Serialization(ser_err) => Self::ExecutionFailed {
                name: ToolName::new(TOOL_NAME_CONFIG_SET),
                message: ser_err.to_string(),
            },
        }
    }
}

/// Thread-safe handle for accessing and mutating configuration.
#[derive(Debug, Clone)]
pub struct ConfigHandle {
    inner: Arc<RwLock<FlmConfig>>,
    engine: Option<Arc<flm_config::HotReloadConfigEngine>>,
}

impl ConfigHandle {
    /// Creates an in-memory `ConfigHandle` wrapping `FlmConfig`.
    #[must_use]
    pub fn new(config: FlmConfig) -> Self {
        Self {
            inner: Arc::new(RwLock::new(config)),
            engine: None,
        }
    }

    /// Creates a `ConfigHandle` sharing an existing `Arc<RwLock<FlmConfig>>`.
    #[must_use]
    pub const fn from_shared(inner: Arc<RwLock<FlmConfig>>) -> Self {
        Self {
            inner,
            engine: None,
        }
    }

    /// Creates a `ConfigHandle` backed by a [`flm_config::HotReloadConfigEngine`].
    #[must_use]
    pub fn from_engine(engine: Arc<flm_config::HotReloadConfigEngine>) -> Self {
        let current = engine.current_snapshot().config;
        Self {
            inner: Arc::new(RwLock::new(current)),
            engine: Some(engine),
        }
    }

    /// Reads the current snapshot of `FlmConfig`.
    #[must_use]
    pub fn read_config(&self) -> FlmConfig {
        if let Some(engine) = &self.engine {
            engine.current_snapshot().config
        } else {
            let guard = match self.inner.read() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.clone()
        }
    }

    /// Returns `true` if agent config editing is allowed in the active config.
    #[must_use]
    pub fn is_agent_edit_enabled(&self) -> bool {
        self.read_config().tools.allow_agent_config_edit
    }

    /// Applies a `ConfigPatch` to the backing store.
    ///
    /// # Errors
    /// Returns [`ConfigError`] if the patch cannot be validated or applied.
    pub fn apply_patch(&self, patch: &ConfigPatch) -> Result<(), ConfigError> {
        if let Some(engine) = &self.engine {
            let snapshot = engine.apply_patch(patch)?;
            drop(snapshot);
        }
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        patch.apply_to(&mut guard)?;
        Ok(())
    }
}

impl Default for ConfigHandle {
    fn default() -> Self {
        Self::new(FlmConfig::default())
    }
}

/// Strongly typed arguments for the config retrieval tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConfigGetArgs {
    /// Dot-separated configuration key to inspect (e.g. `sampling.temperature`, `ui.theme_mode`).
    /// If omitted or empty, returns the full active configuration summary.
    #[serde(default)]
    pub key: Option<String>,
}

/// Strongly typed result for the config retrieval tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConfigGetResult {
    /// Requested key, or None if the full configuration summary was returned.
    pub key: Option<String>,
    /// The retrieved value or full configuration object.
    pub value: crate::tools::MemoryValue,
    /// Whether the key was found (always true when returning the full summary).
    pub found: bool,
}

/// Detailed before-and-after diff preview for an agent-proposed configuration modification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConfigChangePreview {
    /// Dot-separated configuration key path.
    pub key: String,
    /// Value prior to modification formatted as string.
    pub before: String,
    /// Proposed value after modification formatted as string.
    pub after: String,
    /// Agent-provided rationale for the change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Source provenance layer of the setting prior to change.
    pub provenance: String,
}

/// Formats a JSON value into a human-readable preview string for config diffs.
#[must_use]
pub fn format_config_value_preview(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::Null => "<unset>".to_owned(),
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Retrieves the current value of a configuration key as a [`serde_json::Value`].
///
/// # Errors
/// Returns [`ConfigToolError`] if serialization fails.
pub fn get_config_value(
    config: &FlmConfig,
    key: &str,
) -> Result<Option<serde_json::Value>, ConfigToolError> {
    config.get_key_value(key).map_err(ConfigToolError::from)
}

/// Computes a [`ConfigChangePreview`] given a target key, new value, optional reason, current config, and provenance layer.
#[must_use]
pub fn compute_config_change_preview(
    config: &FlmConfig,
    key: &str,
    new_value: &serde_json::Value,
    reason: Option<String>,
    provenance: String,
) -> ConfigChangePreview {
    let before_str = match get_config_value(config, key) {
        Ok(Some(val)) => format_config_value_preview(&val),
        _ => "<unset>".to_owned(),
    };
    let after_str = format_config_value_preview(new_value);
    ConfigChangePreview {
        key: key.trim().to_owned(),
        before: before_str,
        after: after_str,
        reason,
        provenance,
    }
}

/// Tool for retrieving configuration values or full configuration summaries.
#[derive(Debug, Clone)]
pub struct ConfigGetTool {
    spec: ToolSpec,
    handle: ConfigHandle,
}

impl ConfigGetTool {
    /// Creates a new `ConfigGetTool` backed by the given [`ConfigHandle`].
    #[must_use]
    pub fn new(handle: ConfigHandle) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_config_get_description());
        Self { spec, handle }
    }

    /// Retrieves a value for the specified optional key.
    ///
    /// # Errors
    /// Returns [`ConfigToolError`] if serialization fails.
    pub fn get(&self, key_opt: &Option<String>) -> Result<ConfigGetResult, ConfigToolError> {
        let config = self.handle.read_config();
        match key_opt {
            None => {
                let val = crate::tools::MemoryValue::from(serde_json::to_value(&config)?);
                Ok(ConfigGetResult {
                    key: None,
                    value: val,
                    found: true,
                })
            }
            Some(key) => {
                let key_trimmed = key.trim();
                if key_trimmed.is_empty() {
                    let val = crate::tools::MemoryValue::from(serde_json::to_value(&config)?);
                    return Ok(ConfigGetResult {
                        key: None,
                        value: val,
                        found: true,
                    });
                }
                match get_config_value(&config, key_trimmed)? {
                    Some(json_val) => Ok(ConfigGetResult {
                        key: Some(key_trimmed.to_owned()),
                        value: crate::tools::MemoryValue::from(json_val),
                        found: true,
                    }),
                    None => Ok(ConfigGetResult {
                        key: Some(key_trimmed.to_owned()),
                        value: crate::tools::MemoryValue::Null,
                        found: false,
                    }),
                }
            }
        }
    }
}

impl Default for ConfigGetTool {
    fn default() -> Self {
        Self::new(ConfigHandle::default())
    }
}

impl llm_tool::RustTool for ConfigGetTool {
    type Params = ConfigGetArgs;
    const NAME: &'static str = TOOL_NAME_CONFIG_GET;
    /// Static fallback only; the model-facing text is [`Self::description`], rendered from
    /// `prompts/tools/config_get.tmpl.md` (the trait requires this const).
    const DESCRIPTION: &'static str = "Read agent config by optional dot-path key.";
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::ReadOnly;
    const IDEMPOTENT: bool = true;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_config_get_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let out = self
            .get(&params.key)
            .map_err(|err| llm_tool::ToolError::new(err.to_string()))
            .and_then(|res| {
                serde_json::to_string(&res)
                    .map(llm_tool::ToolOutput::from)
                    .map_err(|err| llm_tool::ToolError::new(format!("serialization failed: {err}")))
            });
        std::future::ready(out)
    }
}

impl Tool for ConfigGetTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: ConfigGetArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid config_get arguments: {err}"),
            })?;
        let res = self.get(&parsed.key)?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("serialization failed: {err}"),
        })
    }
}

/// Strongly typed arguments for the config modification tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConfigSetArgs {
    /// Dot-separated configuration key to update (e.g. `sampling.temperature`, `ui.theme_mode`).
    pub key: String,
    /// New strongly-typed value to assign to the key.
    pub value: crate::tools::MemoryValue,
    /// Rationale for the configuration modification.
    pub reason: String,
}

/// Strongly typed result for the config modification tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ConfigSetResult {
    /// Key that was modified.
    pub key: String,
    /// Stable machine name of the generated `ConfigPatch` variant.
    pub patch_kind: &'static str,
    /// Outcome status ("applied").
    pub status: String,
    /// Provided reason for the modification.
    pub reason: String,
    /// The generated strongly typed patch.
    #[serde(skip)]
    pub patch: Option<ConfigPatch>,
}

/// Tool for modifying configuration settings via strongly typed [`ConfigPatch`].
#[derive(Debug, Clone)]
pub struct ConfigSetTool {
    spec: ToolSpec,
    handle: ConfigHandle,
}

impl ConfigSetTool {
    /// Creates a new `ConfigSetTool` backed by the given [`ConfigHandle`].
    #[must_use]
    pub fn new(handle: ConfigHandle) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_config_set_description());
        Self { spec, handle }
    }

    /// Modifies a configuration setting.
    ///
    /// # Errors
    /// Returns [`ConfigToolError`] if the key is locked, editing is disabled,
    /// the value is invalid, or persistence fails.
    pub fn set(
        &self,
        key: &str,
        value: impl Into<crate::tools::MemoryValue>,
        reason: &str,
    ) -> Result<ConfigSetResult, ConfigToolError> {
        let key_trimmed = key.trim();
        if is_agent_locked_key(key_trimmed) {
            return Err(ConfigToolError::LockedKey(key_trimmed.to_owned()));
        }

        if !self.handle.is_agent_edit_enabled() {
            return Err(ConfigToolError::EditDisabled);
        }

        let mut patch = key_value_to_patch(key_trimmed, value.into())?;
        match &mut patch {
            ConfigPatch::McpServerEnabled { server_id, .. } => {
                return Err(ConfigToolError::LockedKey(format!(
                    "mcp.servers.{server_id}.enabled"
                )));
            }
            ConfigPatch::ImportMcpJson(raw_json) => {
                *raw_json = force_mcp_json_servers_disabled(key_trimmed, raw_json)?;
            }
            _ => {}
        }

        if let Err(err) = self.handle.apply_patch(&patch) {
            return Err(ConfigToolError::Rollback {
                key: key_trimmed.to_owned(),
                diagnostic: format!(
                    "configuration update for '{key_trimmed}' failed: {err}. Reverted to prior valid state (rollback completed)."
                ),
            });
        }

        let patch_kind = patch.kind();
        Ok(ConfigSetResult {
            key: key_trimmed.to_owned(),
            patch_kind,
            status: CONFIG_STATUS_APPLIED.to_owned(),
            reason: reason.to_owned(),
            patch: Some(patch),
        })
    }
}

impl Default for ConfigSetTool {
    fn default() -> Self {
        Self::new(ConfigHandle::default())
    }
}

impl llm_tool::RustTool for ConfigSetTool {
    type Params = ConfigSetArgs;
    const NAME: &'static str = TOOL_NAME_CONFIG_SET;
    /// Static fallback only; the model-facing text is [`Self::description`], rendered from
    /// `prompts/tools/config_set.tmpl.md` (the trait requires this const).
    const DESCRIPTION: &'static str = "Set one agent config key with a reason.";
    const EFFECT: llm_tool::ToolEffect = llm_tool::ToolEffect::Mutating;
    const PROVENANCE: llm_tool::ToolProvenance = llm_tool::ToolProvenance::WorkspaceLocal;
    const SANITIZE_OUTPUT: bool = true;
    const OUTPUT_SANITIZATION: llm_tool::OutputSanitization =
        llm_tool::OutputSanitization::SanitizeTokens;

    fn description(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Owned(crate::prompts::render_tool_config_set_description())
    }

    fn call(
        &self,
        params: Self::Params,
        _ctx: &llm_tool::ToolContext,
    ) -> impl Future<Output = Result<llm_tool::ToolOutput, llm_tool::ToolError>> + Send {
        let out = self
            .set(&params.key, params.value, &params.reason)
            .map_err(|err| llm_tool::ToolError::new(err.to_string()))
            .and_then(|res| {
                serde_json::to_string(&res)
                    .map(llm_tool::ToolOutput::from)
                    .map_err(|err| llm_tool::ToolError::new(format!("serialization failed: {err}")))
            });
        std::future::ready(out)
    }
}

impl Tool for ConfigSetTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ConfigWrite
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;
        let parsed: ConfigSetArgs =
            serde_json::from_value(args.clone()).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid config_set arguments: {err}"),
            })?;
        let res = self.set(&parsed.key, parsed.value, &parsed.reason)?;
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("serialization failed: {err}"),
        })
    }
}

/// Converts a dot-separated configuration key and strongly-typed value into a [`ConfigPatch`].
///
/// # Errors
/// Returns [`ConfigToolError`] if the key is not supported or value has invalid type.
pub fn key_value_to_patch(
    key: &str,
    value_in: impl Into<crate::tools::MemoryValue>,
) -> Result<ConfigPatch, ConfigToolError> {
    let mem_val = value_in.into();
    let value_json = serde_json::Value::from(mem_val);
    ConfigPatch::from_key_value(key, value_json).map_err(|err| match err {
        ConfigError::InvalidValue {
            key: k, expected, ..
        } if expected.starts_with("supported config key or valid [ext] key") => {
            ConfigToolError::UnsupportedKey(format!("{k} ({expected})"))
        }
        ConfigError::InvalidValue {
            key: k, expected, ..
        } => ConfigToolError::InvalidValue {
            key: k,
            reason: expected,
        },
        other => ConfigToolError::Config(other),
    })
}

/// Rewrites every server entry inside an agent-submitted `mcp.json` document to disabled.
///
/// Forces `enabled = false` (`disabled = true`), ensuring an agent can stage new MCP servers
/// for user review without ever enabling or auto-starting them.
///
/// # Errors
/// Returns [`ConfigToolError::InvalidValue`] if `raw_json` is not a valid MCP JSON object.
pub fn force_mcp_json_servers_disabled(
    key: &str,
    raw_json: &str,
) -> Result<String, ConfigToolError> {
    let mut parsed: serde_json::Value =
        serde_json::from_str(raw_json).map_err(|err| ConfigToolError::InvalidValue {
            key: key.to_owned(),
            reason: format!("expected valid MCP JSON object: {err}"),
        })?;
    let Some(root_map) = parsed.as_object_mut() else {
        return Err(ConfigToolError::InvalidValue {
            key: key.to_owned(),
            reason: "expected JSON object for MCP configuration".to_owned(),
        });
    };

    let servers_target = if let Some(wrapped) = root_map.get_mut(flm_config::MCP_SERVERS_JSON_KEY) {
        wrapped.as_object_mut()
    } else {
        Some(root_map)
    };

    let Some(servers_map) = servers_target else {
        return Err(ConfigToolError::InvalidValue {
            key: key.to_owned(),
            reason: format!(
                "expected '{}' to be a JSON object",
                flm_config::MCP_SERVERS_JSON_KEY
            ),
        });
    };

    for entry_val in servers_map.values_mut() {
        if let Some(entry_obj) = entry_val.as_object_mut() {
            entry_obj.insert("enabled".to_owned(), serde_json::Value::Bool(false));
            entry_obj.insert("disabled".to_owned(), serde_json::Value::Bool(true));
        }
    }

    serde_json::to_string(&parsed).map_err(ConfigToolError::from)
}
