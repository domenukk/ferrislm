#![forbid(unsafe_code)]
//! Strongly-typed [`super::ConfigPatch`] variants and `toml_edit` persistence (`L181.D`).
//!
//! Covers `[lsp]`/`[formatters]`, `[cpu]`, `[speculative]`, `[engine.placement]`/`[placement]`,
//! `[adapters]`, `[memory]`, `[[hooks]]`, and structured JSON patch envelopes.

use serde::{Deserialize, Serialize};

use super::{
    ConfigPatch,
    document::{ensure_subtable, ensure_table, remove_table_key, to_toml_i64},
};
use crate::{
    adapters::ControlVectorEntryConfig,
    error::ConfigError,
    hooks::{HookConfig, HookErrorPolicy, HookEventName, HookKindConfig, HookMatcherConfig},
    mcp::McpServerExposureScope,
    memory::{ByteSize, KEY_MAX_TOTAL_BYTES, MemoryCoexistenceMode},
    placement::{
        ClusterPeerConfig, ClusterRoutingMode, LayerRangeSpec, PipelineTopology, PlacementConfig,
        RemoteLayerRangePeerConfig, WireActivationDType,
    },
    sampling::FiniteF64,
    schema::{CpuPriority, FlmConfig, SplitMode},
};

const MAX_CPU_THREADS: usize = 256;
const MIN_DRAFT_TOKENS: usize = 1;
const MAX_DRAFT_TOKENS: usize = 16;
const MIN_CONTROL_VECTOR_SCALE: f32 = -2.0;
const MAX_CONTROL_VECTOR_SCALE: f32 = 2.0;

const SECTION_LSP: &str = "lsp";
const SECTION_FORMATTERS: &str = "formatters";
const SECTION_CPU: &str = "cpu";
const SECTION_SPECULATIVE: &str = "speculative";
const SECTION_ENGINE: &str = "engine";
const SECTION_PLACEMENT: &str = "placement";
const SECTION_ADAPTERS: &str = "adapters";
const SECTION_MEMORY: &str = "memory";
const SECTION_HOOKS: &str = "hooks";

const KEY_ENABLED: &str = "enabled";
const KEY_FORMAT_ON_EDIT: &str = "format_on_edit";
const KEY_THREADS: &str = "threads";
const KEY_THREADS_BATCH: &str = "threads_batch";
const KEY_POLL_US: &str = "poll_us";
const KEY_PRIORITY: &str = "priority";
const KEY_REPACK: &str = "repack";
const KEY_NGRAM_STATIC: &str = "ngram_static";
const KEY_DRAFT_MODEL: &str = "draft_model";
const KEY_DRAFT_MAX: &str = "draft_max";
const KEY_DRAFT_MIN: &str = "draft_min";
const KEY_DRAFT_P_MIN: &str = "draft_p_min";
const KEY_SPLIT_MODE: &str = "split_mode";
const KEY_LAYER_RANGE: &str = "layer_range";
const KEY_ROUTING_MODE: &str = "routing_mode";
const KEY_ACTIVATION_DTYPE: &str = "activation_dtype";
const KEY_TOPOLOGY: &str = "topology";
const KEY_REMOTE: &str = "remote";
const KEY_PEERS: &str = "peers";
const KEY_NAME: &str = "name";
const KEY_URL: &str = "url";
const KEY_LAYERS: &str = "layers";
const KEY_TOKEN_REF: &str = "token_ref";
const KEY_TLS_CERT_FP: &str = "tls_cert_fp";
const KEY_ROLES: &str = "roles";
const KEY_REQUEST_ROUTING: &str = "request_routing";
const KEY_LAYER_RANGE_WORKER: &str = "layer_range_worker";
const KEY_MCP_TOOLS: &str = "mcp_tools";
const KEY_CONTROL_VECTORS: &str = "control_vectors";
const KEY_CONTROL_VECTOR_LAYERS: &str = "control_vector_layers";
const KEY_PATH: &str = "path";
const KEY_SCALE: &str = "scale";
const KEY_MODE: &str = "mode";
const KEY_MAX_TOTAL_BYTES_FIELD: &str = "max_total_bytes";
const KEY_STRUCTURED_JSON: &str = "structured_json";
const KEY_KIND: &str = "kind";
const KEY_VALUE: &str = "value";
const KEY_PATCHES: &str = "patches";
const KEY_KV_KEY: &str = "key";
const KIND_BATCH: &str = "batch";
const KIND_LOCAL_MODEL_PATH: &str = "local_model_path";
const KIND_MCP_SERVER_EXPOSURE_SCOPE: &str = "mcp_server_exposure_scope";
const KIND_MCP_SERVER_AUTH_TOKEN: &str = "mcp_server_auth_token";
const KIND_MCP_EXPOSE_BUILTIN: &str = "mcp_expose_builtin_tools_as_server";
const KIND_SHELL_ENABLED_ON_MOBILE: &str = "shell_enabled_on_mobile";
const KIND_SHELL_TERMUX_BRIDGE_ENABLED: &str = "shell_termux_bridge_enabled";
const KIND_SHELL_DEFAULT_ENGINE: &str = "shell_default_engine";
const KIND_SHELL_COMMAND_PATTERNS: &str = "shell_command_patterns";
const KIND_POLICY_ALLOWLIST_FILES: &str = "policy_allowlist_files";
const KIND_POLICY_ALLOWLIST_DIRS: &str = "policy_allowlist_directories";
const KIND_SANDBOX_ALLOW_LAN: &str = "sandbox_allow_lan";
const KIND_ORCHESTRATOR_SUBAGENT_MODE: &str = "orchestrator_subagent_mode";
const KEY_CPU_THREADS: &str = "cpu.threads";
const KEY_CPU_THREADS_BATCH: &str = "cpu.threads_batch";
const KEY_CPU_POLL_US: &str = "cpu.poll_us";
const KEY_SPEC_DRAFT_MAX: &str = "speculative.draft_max";
const KEY_SPEC_DRAFT_MIN: &str = "speculative.draft_min";
const KEY_SPEC_DRAFT_P_MIN: &str = "speculative.draft_p_min";
const KEY_ADAPTER_LAYERS_START: &str = "adapters.control_vector_layers[0]";
const KEY_ADAPTER_LAYERS_END: &str = "adapters.control_vector_layers[1]";
const KEY_HOOKS_COMMAND: &str = "hooks.command";

/// Tri-state update action for an optional configuration field (`Keep`, `Clear`, or `Set(T)`),
/// eliminating boolean trap flags on patch payloads (`L181.D`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", content = "value", rename_all = "snake_case")]
pub enum PatchFieldUpdate<T> {
    /// Leave the existing field value untouched.
    #[default]
    Keep,
    /// Clear the field back to `None` / default.
    Clear,
    /// Set the field to the provided value.
    Set(T),
}

impl<T> PatchFieldUpdate<T> {
    /// Returns `true` when this field update does not mutate the target field.
    #[must_use]
    pub const fn is_keep(&self) -> bool {
        matches!(self, Self::Keep)
    }
}

/// Speculative decoding mode selector for [`SpeculativeDecodingPatchData`] (`L181.D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculativeModePatch {
    /// Disable speculative decoding (clears both `ngram_static` and `draft_model`).
    Disabled,
    /// Enable static n-gram speculative cache (clears `draft_model`).
    NgramStatic,
    /// Enable companion draft model (clears `ngram_static`).
    DraftModel,
}

/// Strongly-typed `[lsp]` and `[formatters]` patch payload (`L181.D`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CodeIntelligencePatchData {
    /// Optional `[lsp].enabled` update.
    #[serde(default)]
    pub lsp_enabled: Option<bool>,
    /// Optional `[formatters].format_on_edit` (and `[formatters].enabled`) update.
    #[serde(default, alias = "format_on_save")]
    pub format_on_edit: Option<bool>,
}

/// Strongly-typed `[cpu]` execution patch payload (`L181.D`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuExecutionPatchData {
    /// Decode thread count update (`[cpu].threads`).
    #[serde(default)]
    pub threads: PatchFieldUpdate<usize>,
    /// Prefill/batch thread count update (`[cpu].threads_batch`).
    #[serde(default)]
    pub threads_batch: PatchFieldUpdate<usize>,
    /// Spin-poll microseconds update (`[cpu].poll_us`).
    #[serde(default)]
    pub poll_us: PatchFieldUpdate<u64>,
    /// Optional thread scheduling priority (`[cpu].priority`).
    #[serde(default)]
    pub priority: Option<CpuPriority>,
    /// Optional load-time weight repack toggle (`[cpu].repack`).
    #[serde(default)]
    pub repack: Option<bool>,
}

/// Strongly-typed `[speculative]` decoding patch payload (`L181.D`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeculativeDecodingPatchData {
    /// Optional speculative mode transition.
    #[serde(default)]
    pub mode: Option<SpeculativeModePatch>,
    /// Static n-gram cache path update (`[speculative].ngram_static`).
    #[serde(default)]
    pub ngram_static: PatchFieldUpdate<String>,
    /// Companion draft model identifier update (`[speculative].draft_model`).
    #[serde(default)]
    pub draft_model: PatchFieldUpdate<String>,
    /// Maximum draft tokens per round (`[speculative].draft_max`, `1..=16`).
    #[serde(default)]
    pub draft_max: PatchFieldUpdate<usize>,
    /// Minimum draft tokens before threshold check (`[speculative].draft_min`, `>= 1`).
    #[serde(default)]
    pub draft_min: PatchFieldUpdate<usize>,
    /// Minimum greedy softmax probability (`[speculative].draft_p_min`, `0.0..=1.0`).
    #[serde(default)]
    pub draft_p_min: PatchFieldUpdate<f64>,
}

/// Strongly-typed `[engine.placement]`, `[placement]`, and `[adapters]` patch payload (`L181.D`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementAndAdaptersPatchData {
    /// Optional `[engine.placement].split_mode` update.
    #[serde(default)]
    pub split_mode: Option<SplitMode>,
    /// Worker layer range update (`[placement].layer_range`).
    #[serde(default)]
    pub layer_range: PatchFieldUpdate<LayerRangeSpec>,
    /// Optional cluster routing mode update (`[placement].routing_mode`).
    #[serde(default)]
    pub routing_mode: Option<ClusterRoutingMode>,
    /// Optional wire activation precision update (`[placement].activation_dtype`).
    #[serde(default)]
    pub activation_dtype: Option<WireActivationDType>,
    /// Optional pipeline dispatch topology update (`[placement].topology`).
    #[serde(default)]
    pub topology: Option<PipelineTopology>,
    /// Optional replacement list for `[placement].remote` (empty clears).
    #[serde(default)]
    pub remote_peers: Option<Vec<RemoteLayerRangePeerConfig>>,
    /// Optional replacement list for `[[placement.peers]]` (empty clears).
    #[serde(default)]
    pub cluster_peers: Option<Vec<ClusterPeerConfig>>,
    /// Optional replacement list for `[adapters].control_vectors` (empty clears).
    #[serde(default)]
    pub control_vectors: Option<Vec<ControlVectorEntryConfig>>,
    /// Inclusive `[start, end]` layer range update for `[adapters].control_vector_layers`.
    #[serde(default)]
    pub control_vector_layers: PatchFieldUpdate<[usize; 2]>,
}

/// Strongly-typed `[memory]` coexistence and RAM cap patch payload (`L181.D`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryBudgetPatchData {
    /// Optional `[memory].mode` update.
    #[serde(default)]
    pub mode: Option<MemoryCoexistenceMode>,
    /// Optional `[memory].max_total_bytes` update.
    #[serde(default)]
    pub max_total_bytes: PatchFieldUpdate<u64>,
}

/// Strongly-typed `[[hooks]]` command registration payload (`L181.D`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppendHookPatchData {
    /// Lifecycle event triggering the hook.
    pub event: HookEventName,
    /// Failure handling policy.
    #[serde(default)]
    pub on_error: HookErrorPolicy,
    /// Shell command executed by the hook.
    pub command: String,
}

fn validate_cpu_patch(data: &CpuExecutionPatchData) -> Result<(), ConfigError> {
    if data.threads.is_keep()
        && data.threads_batch.is_keep()
        && data.poll_us.is_keep()
        && data.priority.is_none()
        && data.repack.is_none()
    {
        return Err(ConfigError::InvalidValue {
            key: SECTION_CPU.to_owned(),
            value: String::new(),
            expected: "at least one [cpu] field update".to_owned(),
        });
    }
    if let PatchFieldUpdate::Set(n) = data.threads
        && (n == 0 || n > MAX_CPU_THREADS)
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_CPU_THREADS.to_owned(),
            value: n.to_string(),
            expected: format!("integer in 1..={MAX_CPU_THREADS}"),
        });
    }
    if let PatchFieldUpdate::Set(n) = data.threads_batch
        && (n == 0 || n > MAX_CPU_THREADS)
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_CPU_THREADS_BATCH.to_owned(),
            value: n.to_string(),
            expected: format!("integer in 1..={MAX_CPU_THREADS}"),
        });
    }
    Ok(())
}

fn validate_speculative_patch(data: &SpeculativeDecodingPatchData) -> Result<(), ConfigError> {
    if data.mode.is_none()
        && data.ngram_static.is_keep()
        && data.draft_model.is_keep()
        && data.draft_max.is_keep()
        && data.draft_min.is_keep()
        && data.draft_p_min.is_keep()
    {
        return Err(ConfigError::InvalidValue {
            key: SECTION_SPECULATIVE.to_owned(),
            value: String::new(),
            expected: "at least one [speculative] field update".to_owned(),
        });
    }
    if let PatchFieldUpdate::Set(max_v) = data.draft_max
        && !(MIN_DRAFT_TOKENS..=MAX_DRAFT_TOKENS).contains(&max_v)
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_SPEC_DRAFT_MAX.to_owned(),
            value: max_v.to_string(),
            expected: format!("integer in {MIN_DRAFT_TOKENS}..={MAX_DRAFT_TOKENS}"),
        });
    }
    if let PatchFieldUpdate::Set(min_v) = data.draft_min
        && !(MIN_DRAFT_TOKENS..=MAX_DRAFT_TOKENS).contains(&min_v)
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_SPEC_DRAFT_MIN.to_owned(),
            value: min_v.to_string(),
            expected: format!("integer in {MIN_DRAFT_TOKENS}..={MAX_DRAFT_TOKENS}"),
        });
    }
    if let (PatchFieldUpdate::Set(min_v), PatchFieldUpdate::Set(max_v)) =
        (&data.draft_min, &data.draft_max)
        && min_v > max_v
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_SPEC_DRAFT_MIN.to_owned(),
            value: min_v.to_string(),
            expected: format!("<= draft_max ({max_v})"),
        });
    }
    if let PatchFieldUpdate::Set(p) = data.draft_p_min
        && (!p.is_finite() || !(0.0..=1.0).contains(&p))
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_SPEC_DRAFT_P_MIN.to_owned(),
            value: p.to_string(),
            expected: "finite probability in 0.0..=1.0".to_owned(),
        });
    }
    Ok(())
}

fn validate_placement_and_adapters_patch(
    data: &PlacementAndAdaptersPatchData,
) -> Result<(), ConfigError> {
    if data.remote_peers.is_some() || data.cluster_peers.is_some() {
        let candidate = PlacementConfig {
            routing_mode: match data.routing_mode {
                Some(mode) => mode,
                None => ClusterRoutingMode::Auto,
            },
            remote: match &data.remote_peers {
                Some(remote) => remote.clone(),
                None => Vec::new(),
            },
            peers: match &data.cluster_peers {
                Some(peers) => peers.clone(),
                None => Vec::new(),
            },
            ..PlacementConfig::default()
        };
        candidate.validate()?;
    }
    if let Some(vectors) = &data.control_vectors {
        for (idx, entry) in vectors.iter().enumerate() {
            entry.validate(idx)?;
            if !(MIN_CONTROL_VECTOR_SCALE..=MAX_CONTROL_VECTOR_SCALE).contains(&entry.scale) {
                return Err(ConfigError::InvalidValue {
                    key: format!("adapters.control_vectors.scale[{idx}]"),
                    value: entry.scale.to_string(),
                    expected: format!(
                        "scale in {MIN_CONTROL_VECTOR_SCALE}..={MAX_CONTROL_VECTOR_SCALE}"
                    ),
                });
            }
        }
    }
    if let PatchFieldUpdate::Set([start, end]) = data.control_vector_layers
        && start > end
    {
        return Err(ConfigError::InvalidValue {
            key: crate::adapters::ADAPTERS_CONTROL_VECTOR_LAYERS_KEY.to_owned(),
            value: format!("[{start}, {end}]"),
            expected: "inclusive layer range [start, end] with start <= end".to_owned(),
        });
    }
    Ok(())
}

fn validate_memory_budget_patch(data: &MemoryBudgetPatchData) -> Result<(), ConfigError> {
    if data.max_total_bytes == PatchFieldUpdate::Set(0) {
        return Err(ConfigError::InvalidValue {
            key: KEY_MAX_TOTAL_BYTES.to_owned(),
            value: "0".to_owned(),
            expected: "positive non-zero byte budget".to_owned(),
        });
    }
    Ok(())
}

fn validate_append_hook_patch(data: &AppendHookPatchData) -> Result<&str, ConfigError> {
    let clean = data.command.trim();
    if clean.is_empty() {
        return Err(ConfigError::InvalidValue {
            key: KEY_HOOKS_COMMAND.to_owned(),
            value: data.command.clone(),
            expected: "non-empty hook command".to_owned(),
        });
    }
    Ok(clean)
}

/// Decodes a JSON [`serde_json::Value`] into a strongly-typed [`ConfigPatch`] (`L181.D`).
///
/// Supports internally-tagged struct/unit variants (`{"kind": "...", ...}`), scalar/list/batch
/// newtype envelopes (`{"kind": "...", "value": ...}`, `{"kind": "batch", "patches": [...]}`),
/// and dot-key envelopes (`{"key": "...", "value": ...}`).
///
/// # Errors
/// Returns [`ConfigError::InvalidValue`] if the JSON structure or domain values are invalid,
/// or if nested `structured_json` is supplied.
pub fn decode_config_patch_json_value(val: serde_json::Value) -> Result<ConfigPatch, ConfigError> {
    if let Some(obj) = val.as_object() {
        if let Some(kind) = obj.get(KEY_KIND).and_then(serde_json::Value::as_str) {
            if let Some(special) = decode_newtype_or_batch_patch(kind, obj)? {
                return Ok(special);
            }
        } else if let Some(kv_key) = obj.get(KEY_KV_KEY).and_then(serde_json::Value::as_str) {
            let kv_val = obj
                .get(KEY_VALUE)
                .cloned()
                .ok_or_else(|| ConfigError::InvalidValue {
                    key: kv_key.to_owned(),
                    value: serde_json::Value::Object(obj.clone()).to_string(),
                    expected: "explicit `value` field alongside `key`".to_owned(),
                })?;
            return ConfigPatch::from_key_value(kv_key, kv_val);
        }
    }
    let raw_repr = val.to_string();
    let parsed: ConfigPatch =
        serde_json::from_value(val).map_err(|err| ConfigError::InvalidValue {
            key: KEY_STRUCTURED_JSON.to_owned(),
            value: raw_repr.clone(),
            expected: format!("valid ConfigPatch JSON object ({err})"),
        })?;
    if matches!(parsed, ConfigPatch::StructuredJson(_)) {
        return Err(ConfigError::InvalidValue {
            key: KEY_STRUCTURED_JSON.to_owned(),
            value: raw_repr,
            expected: "concrete ConfigPatch variant (nested structured_json is forbidden)"
                .to_owned(),
        });
    }
    Ok(parsed)
}

fn decode_newtype_or_batch_patch(
    kind: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<ConfigPatch>, ConfigError> {
    match kind {
        KEY_STRUCTURED_JSON => Err(ConfigError::InvalidValue {
            key: KEY_STRUCTURED_JSON.to_owned(),
            value: serde_json::Value::Object(obj.clone()).to_string(),
            expected: "concrete ConfigPatch variant (nested structured_json is forbidden)"
                .to_owned(),
        }),
        KIND_BATCH => {
            let arr = obj
                .get(KEY_PATCHES)
                .or_else(|| obj.get(KEY_VALUE))
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| ConfigError::InvalidValue {
                    key: KIND_BATCH.to_owned(),
                    value: serde_json::Value::Object(obj.clone()).to_string(),
                    expected: "JSON array in `patches`".to_owned(),
                })?;
            let mut decoded = Vec::with_capacity(arr.len());
            for item in arr {
                decoded.push(decode_config_patch_json_value(item.clone())?);
            }
            Ok(Some(ConfigPatch::Batch(decoded)))
        }
        KIND_LOCAL_MODEL_PATH => {
            let path = require_str_field(kind, KEY_PATH, obj)?;
            Ok(Some(ConfigPatch::LocalModelPath(path)))
        }
        KIND_MCP_SERVER_EXPOSURE_SCOPE => {
            let raw = require_str_field(kind, "scope", obj)?;
            let scope = McpServerExposureScope::parse_scope(&raw).ok_or_else(|| {
                ConfigError::InvalidValue {
                    key: KIND_MCP_SERVER_EXPOSURE_SCOPE.to_owned(),
                    value: raw,
                    expected: "one of: disabled, unix_socket_only, loopback_only, general"
                        .to_owned(),
                }
            })?;
            Ok(Some(ConfigPatch::McpServerExposureScope(scope)))
        }
        KIND_MCP_SERVER_AUTH_TOKEN => {
            let tok = match obj.get(KEY_VALUE).or_else(|| obj.get("token")) {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::String(s)) => {
                    let trimmed = s.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_owned())
                }
                Some(other) => {
                    return Err(ConfigError::InvalidValue {
                        key: KIND_MCP_SERVER_AUTH_TOKEN.to_owned(),
                        value: other.to_string(),
                        expected: "string or null in `value`".to_owned(),
                    });
                }
            };
            Ok(Some(ConfigPatch::McpServerAuthToken(tok)))
        }
        KIND_MCP_EXPOSE_BUILTIN => Ok(Some(ConfigPatch::McpExposeBuiltinToolsAsServer(
            require_bool_field(kind, KEY_ENABLED, obj)?,
        ))),
        KIND_SHELL_ENABLED_ON_MOBILE => Ok(Some(ConfigPatch::ShellEnabledOnMobile(
            require_bool_field(kind, KEY_ENABLED, obj)?,
        ))),
        KIND_SHELL_TERMUX_BRIDGE_ENABLED => Ok(Some(ConfigPatch::ShellTermuxBridgeEnabled(
            require_bool_field(kind, KEY_ENABLED, obj)?,
        ))),
        KIND_SHELL_DEFAULT_ENGINE => Ok(Some(ConfigPatch::ShellDefaultEngine(require_str_field(
            kind, "engine", obj,
        )?))),
        KIND_SHELL_COMMAND_PATTERNS => Ok(Some(ConfigPatch::ShellCommandPatterns(
            require_string_vec_field(kind, "patterns", obj)?,
        ))),
        KIND_POLICY_ALLOWLIST_FILES => Ok(Some(ConfigPatch::PolicyAllowlistFiles(
            require_string_vec_field(kind, "files", obj)?,
        ))),
        KIND_POLICY_ALLOWLIST_DIRS => Ok(Some(ConfigPatch::PolicyAllowlistDirectories(
            require_string_vec_field(kind, "directories", obj)?,
        ))),
        KIND_SANDBOX_ALLOW_LAN => Ok(Some(ConfigPatch::SandboxAllowLan(require_bool_field(
            kind,
            "allow_lan",
            obj,
        )?))),
        KIND_ORCHESTRATOR_SUBAGENT_MODE => {
            let raw = require_str_field(kind, KEY_MODE, obj)?;
            let mode = super::validation::parse_orchestrator_subagent_mode(&raw)?;
            Ok(Some(ConfigPatch::OrchestratorSubagentMode(mode)))
        }
        _ => Ok(None),
    }
}

fn require_str_field(
    kind: &str,
    alt_key: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<String, ConfigError> {
    obj.get(KEY_VALUE)
        .or_else(|| obj.get(alt_key))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ConfigError::InvalidValue {
            key: kind.to_owned(),
            value: serde_json::Value::Object(obj.clone()).to_string(),
            expected: format!("string in `value` or `{alt_key}`"),
        })
}

fn require_bool_field(
    kind: &str,
    alt_key: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<bool, ConfigError> {
    obj.get(KEY_VALUE)
        .or_else(|| obj.get(alt_key))
        .and_then(serde_json::Value::as_bool)
        .ok_or_else(|| ConfigError::InvalidValue {
            key: kind.to_owned(),
            value: serde_json::Value::Object(obj.clone()).to_string(),
            expected: format!("boolean in `value` or `{alt_key}`"),
        })
}

fn require_string_vec_field(
    kind: &str,
    alt_key: &str,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<Vec<String>, ConfigError> {
    let val = obj
        .get(KEY_VALUE)
        .or_else(|| obj.get(alt_key))
        .cloned()
        .ok_or_else(|| ConfigError::InvalidValue {
            key: kind.to_owned(),
            value: serde_json::Value::Object(obj.clone()).to_string(),
            expected: format!("string array in `value` or `{alt_key}`"),
        })?;
    serde_json::from_value::<Vec<String>>(val).map_err(|err| ConfigError::InvalidValue {
        key: kind.to_owned(),
        value: serde_json::Value::Object(obj.clone()).to_string(),
        expected: format!("string array in `value` or `{alt_key}` ({err})"),
    })
}

pub(super) fn decode_structured_json_patch(raw_json: &str) -> Result<ConfigPatch, ConfigError> {
    let parsed_val: serde_json::Value =
        serde_json::from_str(raw_json).map_err(|err| ConfigError::InvalidValue {
            key: KEY_STRUCTURED_JSON.to_owned(),
            value: raw_json.to_owned(),
            expected: format!("valid ConfigPatch JSON object ({err})"),
        })?;
    decode_config_patch_json_value(parsed_val)
}

const JSON_OBJECT_PREFIX: char = '{';

impl ConfigPatch {
    /// Constructs [`Self::StructuredJson`] when `raw` begins with a JSON object (`{...}`),
    /// or [`Self::RawTomlOverride`] otherwise (`L181.D`).
    #[must_use]
    pub fn from_raw_toml_or_json(raw: String) -> Self {
        if raw.trim_start().starts_with(JSON_OBJECT_PREFIX) {
            Self::StructuredJson(raw)
        } else {
            Self::RawTomlOverride(raw)
        }
    }

    pub(super) fn apply_advanced_to_config(
        &self,
        config: &mut FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::CodeIntelligence(data) => {
                if data.lsp_enabled.is_none() && data.format_on_edit.is_none() {
                    return Err(ConfigError::InvalidValue {
                        key: SECTION_LSP.to_owned(),
                        value: String::new(),
                        expected: "lsp_enabled and/or format_on_edit".to_owned(),
                    });
                }
                if let Some(lsp_en) = data.lsp_enabled {
                    config.lsp.enabled = lsp_en;
                }
                if let Some(fmt_en) = data.format_on_edit {
                    config.formatters.format_on_edit = fmt_en;
                    if fmt_en {
                        config.formatters.enabled = true;
                    }
                }
            }
            Self::CpuExecution(data) => {
                validate_cpu_patch(data)?;
                match data.threads {
                    PatchFieldUpdate::Keep => {}
                    PatchFieldUpdate::Clear => config.cpu.threads = None,
                    PatchFieldUpdate::Set(v) => config.cpu.threads = Some(v),
                }
                match data.threads_batch {
                    PatchFieldUpdate::Keep => {}
                    PatchFieldUpdate::Clear => config.cpu.threads_batch = None,
                    PatchFieldUpdate::Set(v) => config.cpu.threads_batch = Some(v),
                }
                match data.poll_us {
                    PatchFieldUpdate::Keep => {}
                    PatchFieldUpdate::Clear => config.cpu.poll_us = None,
                    PatchFieldUpdate::Set(v) => config.cpu.poll_us = Some(v),
                }
                if let Some(priority) = data.priority {
                    config.cpu.priority = priority;
                }
                if let Some(repack) = data.repack {
                    config.cpu.repack = repack;
                }
            }
            Self::SpeculativeDecoding(data) => {
                apply_speculative_to_config(&mut config.speculative, data)?;
            }
            Self::PlacementAndAdapters(data) => {
                apply_placement_and_adapters_to_config(config, data)?;
            }
            Self::MemoryBudget(data) => {
                validate_memory_budget_patch(data)?;
                if let Some(mode) = data.mode {
                    config.memory.mode = Some(mode);
                }
                match data.max_total_bytes {
                    PatchFieldUpdate::Keep => {}
                    PatchFieldUpdate::Clear => config.memory.max_total_bytes = None,
                    PatchFieldUpdate::Set(bytes) => {
                        config.memory.max_total_bytes = Some(ByteSize::from_bytes(bytes));
                    }
                }
            }
            Self::AppendHook(data) => {
                let clean_cmd = validate_append_hook_patch(data)?;
                config.hooks.push(HookConfig {
                    event: data.event,
                    matcher: HookMatcherConfig::default(),
                    kind: HookKindConfig::Command {
                        command: clean_cmd.to_owned(),
                    },
                    timeout: None,
                    on_error: data.on_error,
                });
            }
            Self::ClearHooks => {
                config.hooks.clear();
            }
            Self::StructuredJson(raw_json) => {
                let decoded = decode_structured_json_patch(raw_json)?;
                decoded.apply_to(config)?;
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn apply_advanced_to_toml_doc(
        &self,
        doc: &mut toml_edit::DocumentMut,
        merged_user_cfg: &FlmConfig,
    ) -> Result<(), ConfigError> {
        match self {
            Self::CodeIntelligence(data) => {
                if let Some(lsp_en) = data.lsp_enabled {
                    ensure_table(doc, SECTION_LSP)[KEY_ENABLED] = toml_edit::value(lsp_en);
                }
                if let Some(fmt_en) = data.format_on_edit {
                    let fmt_tab = ensure_table(doc, SECTION_FORMATTERS);
                    fmt_tab[KEY_FORMAT_ON_EDIT] = toml_edit::value(fmt_en);
                    if fmt_en {
                        fmt_tab[KEY_ENABLED] = toml_edit::value(true);
                    }
                }
            }
            Self::CpuExecution(data) => {
                validate_cpu_patch(data)?;
                apply_cpu_to_toml_doc(doc, data)?;
            }
            Self::SpeculativeDecoding(data) => {
                validate_speculative_patch(data)?;
                apply_speculative_to_toml_doc(doc, data)?;
            }
            Self::PlacementAndAdapters(data) => {
                validate_placement_and_adapters_patch(data)?;
                apply_placement_and_adapters_to_toml_doc(doc, data)?;
            }
            Self::MemoryBudget(data) => {
                validate_memory_budget_patch(data)?;
                let mem_tab = ensure_table(doc, SECTION_MEMORY);
                if let Some(mode) = data.mode {
                    mem_tab[KEY_MODE] = toml_edit::value(mode.as_str());
                }
                match data.max_total_bytes {
                    PatchFieldUpdate::Keep => {}
                    PatchFieldUpdate::Clear => {
                        if remove_table_key(mem_tab, KEY_MAX_TOTAL_BYTES_FIELD) {
                            tracing::debug!("cleared memory.max_total_bytes from toml");
                        }
                    }
                    PatchFieldUpdate::Set(bytes) => {
                        mem_tab[KEY_MAX_TOTAL_BYTES_FIELD] =
                            toml_edit::value(to_toml_i64(KEY_MAX_TOTAL_BYTES, bytes)?);
                    }
                }
            }
            Self::AppendHook(data) => {
                validate_append_hook_patch(data)?;
                sync_hooks_to_toml_doc(doc, &merged_user_cfg.hooks)?;
            }
            Self::ClearHooks if doc.remove(SECTION_HOOKS).is_some() => {
                tracing::debug!("cleared [[hooks]] from toml");
            }
            Self::StructuredJson(raw_json) => {
                let decoded = decode_structured_json_patch(raw_json)?;
                decoded.apply_to_toml_doc(doc, merged_user_cfg)?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn apply_speculative_to_config(
    spec: &mut crate::schema::SpeculativeConfig,
    data: &SpeculativeDecodingPatchData,
) -> Result<(), ConfigError> {
    validate_speculative_patch(data)?;
    match data.mode {
        Some(SpeculativeModePatch::Disabled) => {
            spec.ngram_static = None;
            spec.draft_model = None;
        }
        Some(SpeculativeModePatch::NgramStatic) => {
            spec.draft_model = None;
        }
        Some(SpeculativeModePatch::DraftModel) => {
            spec.ngram_static = None;
        }
        None => {}
    }
    match &data.ngram_static {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => spec.ngram_static = None,
        PatchFieldUpdate::Set(path) => {
            let trimmed = path.trim();
            spec.ngram_static = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        }
    }
    match &data.draft_model {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => spec.draft_model = None,
        PatchFieldUpdate::Set(model) => {
            let trimmed = model.trim();
            spec.draft_model = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        }
    }
    match data.draft_max {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => spec.draft_max = None,
        PatchFieldUpdate::Set(v) => spec.draft_max = Some(v),
    }
    match data.draft_min {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => spec.draft_min = None,
        PatchFieldUpdate::Set(v) => spec.draft_min = Some(v),
    }
    match data.draft_p_min {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => spec.draft_p_min = None,
        PatchFieldUpdate::Set(p) => {
            spec.draft_p_min = Some(FiniteF64::new(p)?);
        }
    }
    if let (Some(min_v), Some(max_v)) = (spec.draft_min, spec.draft_max)
        && min_v > max_v
    {
        return Err(ConfigError::InvalidValue {
            key: KEY_SPEC_DRAFT_MIN.to_owned(),
            value: min_v.to_string(),
            expected: format!("<= draft_max ({max_v})"),
        });
    }
    Ok(())
}

fn apply_placement_and_adapters_to_config(
    config: &mut FlmConfig,
    data: &PlacementAndAdaptersPatchData,
) -> Result<(), ConfigError> {
    validate_placement_and_adapters_patch(data)?;
    if let Some(mode) = data.split_mode {
        config.engine.placement.split_mode = mode;
    }
    match data.layer_range {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => config.placement.layer_range = None,
        PatchFieldUpdate::Set(range) => config.placement.layer_range = Some(range),
    }
    if let Some(routing) = data.routing_mode {
        config.placement.routing_mode = routing;
    }
    if let Some(dtype) = data.activation_dtype {
        config.placement.activation_dtype = dtype;
    }
    if let Some(topology) = data.topology {
        config.placement.topology = topology;
    }
    if let Some(remote) = &data.remote_peers {
        config.placement.remote.clone_from(remote);
    }
    if let Some(peers) = &data.cluster_peers {
        config.placement.peers.clone_from(peers);
    }
    config.placement.validate()?;
    if let Some(vectors) = &data.control_vectors {
        config.adapters.control_vectors.clone_from(vectors);
    }
    match data.control_vector_layers {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => config.adapters.control_vector_layers = None,
        PatchFieldUpdate::Set(bounds) => config.adapters.control_vector_layers = Some(bounds),
    }
    Ok(())
}

fn apply_cpu_to_toml_doc(
    doc: &mut toml_edit::DocumentMut,
    data: &CpuExecutionPatchData,
) -> Result<(), ConfigError> {
    let cpu_tab = ensure_table(doc, SECTION_CPU);
    match data.threads {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => {
            if remove_table_key(cpu_tab, KEY_THREADS) {
                tracing::debug!("cleared cpu.threads from toml");
            }
        }
        PatchFieldUpdate::Set(v) => {
            cpu_tab[KEY_THREADS] = toml_edit::value(to_toml_i64(KEY_CPU_THREADS, v)?);
        }
    }
    match data.threads_batch {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => {
            if remove_table_key(cpu_tab, KEY_THREADS_BATCH) {
                tracing::debug!("cleared cpu.threads_batch from toml");
            }
        }
        PatchFieldUpdate::Set(v) => {
            cpu_tab[KEY_THREADS_BATCH] = toml_edit::value(to_toml_i64(KEY_CPU_THREADS_BATCH, v)?);
        }
    }
    match data.poll_us {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => {
            if remove_table_key(cpu_tab, KEY_POLL_US) {
                tracing::debug!("cleared cpu.poll_us from toml");
            }
        }
        PatchFieldUpdate::Set(v) => {
            cpu_tab[KEY_POLL_US] = toml_edit::value(to_toml_i64(KEY_CPU_POLL_US, v)?);
        }
    }
    if let Some(priority) = data.priority {
        cpu_tab[KEY_PRIORITY] = toml_edit::value(priority.as_str());
    }
    if let Some(repack) = data.repack {
        cpu_tab[KEY_REPACK] = toml_edit::value(repack);
    }
    Ok(())
}

fn clear_table_key_logged(item: &mut toml_edit::Item, key: &str) {
    if remove_table_key(item, key) {
        tracing::debug!(key, "cleared key from toml");
    }
}

fn apply_speculative_to_toml_doc(
    doc: &mut toml_edit::DocumentMut,
    data: &SpeculativeDecodingPatchData,
) -> Result<(), ConfigError> {
    let spec_tab = ensure_table(doc, SECTION_SPECULATIVE);
    match data.mode {
        Some(SpeculativeModePatch::Disabled) => {
            clear_table_key_logged(spec_tab, KEY_NGRAM_STATIC);
            clear_table_key_logged(spec_tab, KEY_DRAFT_MODEL);
        }
        Some(SpeculativeModePatch::NgramStatic) => {
            clear_table_key_logged(spec_tab, KEY_DRAFT_MODEL);
        }
        Some(SpeculativeModePatch::DraftModel) => {
            clear_table_key_logged(spec_tab, KEY_NGRAM_STATIC);
        }
        None => {}
    }
    match &data.ngram_static {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => clear_table_key_logged(spec_tab, KEY_NGRAM_STATIC),
        PatchFieldUpdate::Set(path) => {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                clear_table_key_logged(spec_tab, KEY_NGRAM_STATIC);
            } else {
                spec_tab[KEY_NGRAM_STATIC] = toml_edit::value(trimmed);
            }
        }
    }
    match &data.draft_model {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => clear_table_key_logged(spec_tab, KEY_DRAFT_MODEL),
        PatchFieldUpdate::Set(model) => {
            let trimmed = model.trim();
            if trimmed.is_empty() {
                clear_table_key_logged(spec_tab, KEY_DRAFT_MODEL);
            } else {
                spec_tab[KEY_DRAFT_MODEL] = toml_edit::value(trimmed);
            }
        }
    }
    match data.draft_max {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => clear_table_key_logged(spec_tab, KEY_DRAFT_MAX),
        PatchFieldUpdate::Set(v) => {
            spec_tab[KEY_DRAFT_MAX] = toml_edit::value(to_toml_i64(KEY_SPEC_DRAFT_MAX, v)?);
        }
    }
    match data.draft_min {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => clear_table_key_logged(spec_tab, KEY_DRAFT_MIN),
        PatchFieldUpdate::Set(v) => {
            spec_tab[KEY_DRAFT_MIN] = toml_edit::value(to_toml_i64(KEY_SPEC_DRAFT_MIN, v)?);
        }
    }
    match data.draft_p_min {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => clear_table_key_logged(spec_tab, KEY_DRAFT_P_MIN),
        PatchFieldUpdate::Set(p) => {
            spec_tab[KEY_DRAFT_P_MIN] = toml_edit::value(p);
        }
    }
    Ok(())
}

fn apply_placement_and_adapters_to_toml_doc(
    doc: &mut toml_edit::DocumentMut,
    data: &PlacementAndAdaptersPatchData,
) -> Result<(), ConfigError> {
    if let Some(mode) = data.split_mode {
        ensure_subtable(doc, SECTION_ENGINE, SECTION_PLACEMENT)[KEY_SPLIT_MODE] =
            toml_edit::value(mode.as_str());
    }
    match data.layer_range {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => {
            clear_table_key_logged(ensure_table(doc, SECTION_PLACEMENT), KEY_LAYER_RANGE);
        }
        PatchFieldUpdate::Set(range) => {
            ensure_table(doc, SECTION_PLACEMENT)[KEY_LAYER_RANGE] =
                toml_edit::value(range.to_string());
        }
    }
    if let Some(routing) = data.routing_mode {
        ensure_table(doc, SECTION_PLACEMENT)[KEY_ROUTING_MODE] = toml_edit::value(routing.as_str());
    }
    if let Some(dtype) = data.activation_dtype {
        ensure_table(doc, SECTION_PLACEMENT)[KEY_ACTIVATION_DTYPE] =
            toml_edit::value(dtype.as_str());
    }
    if let Some(topology) = data.topology {
        ensure_table(doc, SECTION_PLACEMENT)[KEY_TOPOLOGY] = toml_edit::value(topology.as_str());
    }
    if let Some(remote_peers) = &data.remote_peers {
        sync_remote_peers_to_toml_doc(doc, remote_peers);
    }
    if let Some(cluster_peers) = &data.cluster_peers {
        sync_cluster_peers_to_toml_doc(doc, cluster_peers);
    }
    if let Some(vectors) = &data.control_vectors {
        let adapters_tab = ensure_table(doc, SECTION_ADAPTERS);
        if vectors.is_empty() {
            clear_table_key_logged(adapters_tab, KEY_CONTROL_VECTORS);
        } else {
            let mut arr = toml_edit::Array::new();
            for vec_entry in vectors {
                let mut inline = toml_edit::InlineTable::new();
                inline.insert(KEY_PATH, toml_edit::Value::from(vec_entry.path.trim()));
                inline.insert(
                    KEY_SCALE,
                    toml_edit::Value::from(f64::from(vec_entry.scale)),
                );
                arr.push(toml_edit::Value::InlineTable(inline));
            }
            adapters_tab[KEY_CONTROL_VECTORS] = toml_edit::value(arr);
        }
    }
    match data.control_vector_layers {
        PatchFieldUpdate::Keep => {}
        PatchFieldUpdate::Clear => {
            clear_table_key_logged(
                ensure_table(doc, SECTION_ADAPTERS),
                KEY_CONTROL_VECTOR_LAYERS,
            );
        }
        PatchFieldUpdate::Set([start, end]) => {
            let mut arr = toml_edit::Array::new();
            arr.push(to_toml_i64(KEY_ADAPTER_LAYERS_START, start)?);
            arr.push(to_toml_i64(KEY_ADAPTER_LAYERS_END, end)?);
            ensure_table(doc, SECTION_ADAPTERS)[KEY_CONTROL_VECTOR_LAYERS] = toml_edit::value(arr);
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct HooksTomlWrapper<'a> {
    hooks: &'a [HookConfig],
}

fn sync_remote_peers_to_toml_doc(
    doc: &mut toml_edit::DocumentMut,
    remote_peers: &[RemoteLayerRangePeerConfig],
) {
    let placement_tab = ensure_table(doc, SECTION_PLACEMENT);
    if remote_peers.is_empty() {
        clear_table_key_logged(placement_tab, KEY_REMOTE);
        return;
    }
    let mut arr = toml_edit::Array::new();
    for peer in remote_peers {
        let mut inline = toml_edit::InlineTable::new();
        inline.insert(KEY_URL, toml_edit::Value::from(peer.url.trim()));
        inline.insert(KEY_LAYERS, toml_edit::Value::from(peer.layers.to_string()));
        if let Some(token_ref) = &peer.token_ref {
            inline.insert(KEY_TOKEN_REF, toml_edit::Value::from(token_ref.to_string()));
        }
        arr.push(toml_edit::Value::InlineTable(inline));
    }
    placement_tab[KEY_REMOTE] = toml_edit::value(arr);
}

fn sync_cluster_peers_to_toml_doc(
    doc: &mut toml_edit::DocumentMut,
    cluster_peers: &[ClusterPeerConfig],
) {
    let placement_tab = ensure_table(doc, SECTION_PLACEMENT);
    if cluster_peers.is_empty() {
        clear_table_key_logged(placement_tab, KEY_PEERS);
        return;
    }
    let mut arr = toml_edit::Array::new();
    for peer in cluster_peers {
        let mut inline = toml_edit::InlineTable::new();
        inline.insert(KEY_NAME, toml_edit::Value::from(peer.name.trim()));
        inline.insert(KEY_URL, toml_edit::Value::from(peer.url.trim()));
        if let Some(token_ref) = &peer.token_ref {
            inline.insert(KEY_TOKEN_REF, toml_edit::Value::from(token_ref.to_string()));
        }
        if let Some(fp) = &peer.tls_cert_fp {
            inline.insert(KEY_TLS_CERT_FP, toml_edit::Value::from(fp.trim()));
        }
        let mut roles_inline = toml_edit::InlineTable::new();
        roles_inline.insert(
            KEY_REQUEST_ROUTING,
            toml_edit::Value::from(peer.roles.request_routing),
        );
        roles_inline.insert(
            KEY_LAYER_RANGE_WORKER,
            toml_edit::Value::from(peer.roles.layer_range_worker),
        );
        roles_inline.insert(KEY_MCP_TOOLS, toml_edit::Value::from(peer.roles.mcp_tools));
        inline.insert(KEY_ROLES, toml_edit::Value::InlineTable(roles_inline));
        if let Some(range) = peer.layer_range {
            inline.insert(KEY_LAYER_RANGE, toml_edit::Value::from(range.to_string()));
        }
        arr.push(toml_edit::Value::InlineTable(inline));
    }
    placement_tab[KEY_PEERS] = toml_edit::value(arr);
}

fn sync_hooks_to_toml_doc(
    doc: &mut toml_edit::DocumentMut,
    hooks: &[HookConfig],
) -> Result<(), ConfigError> {
    if hooks.is_empty() {
        if doc.remove(SECTION_HOOKS).is_some() {
            tracing::debug!("removed empty [[hooks]] from toml");
        }
        return Ok(());
    }
    let sub = toml_edit::ser::to_document(&HooksTomlWrapper { hooks }).map_err(|err| {
        ConfigError::TomlSerialize {
            message: err.to_string(),
        }
    })?;
    if let Some(hooks_item) = sub.get(SECTION_HOOKS) {
        doc[SECTION_HOOKS] = hooks_item.clone();
    }
    Ok(())
}
