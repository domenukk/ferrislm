//! Wire data transfer objects (DTOs) for tool calling, structured response format, and native capabilities.
//!
//! Enforces `docs/design/serve.md` §16.5, §16.6, and §18.3: strongly-typed serialization for `OpenAI` tool
//! calling protocols, strict schema enforcement, and Flm native capability telemetry.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::names;

/// Status of the readiness probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadyStatus {
    /// Service is fully ready to accept execution traffic.
    Ready,
    /// Service is initializing or shutting down.
    NotReady,
}

/// Hardware execution platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    /// CPU execution (fallback or optimized).
    Cpu,
    /// Apple Metal GPU execution.
    Metal,
    /// Vulkan GPU execution.
    Vulkan,
    /// CUDA GPU execution.
    Cuda,
    /// WebGPU executed in browser.
    Webgpu,
}

/// Decision for a pending user approval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Explicitly approved by user.
    Approved,
    /// Explicitly rejected by user.
    Rejected,
}

fn default_function_type() -> String {
    names::TOOL_TYPE_FUNCTION.to_owned()
}

/// Specification of a tool callable by the model in an OpenAI-compatible request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionTool {
    /// The type of the tool. Currently only `"function"` is supported.
    #[serde(rename = "type", default = "default_function_type")]
    pub tool_type: String,
    /// Function metadata and JSON Schema parameter definitions.
    pub function: FunctionDefinition,
}

/// Detailed schema and descriptor of a callable tool function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionDefinition {
    /// Name of the function to be called.
    pub name: String,
    /// Optional human-readable description of function behavior.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema defining the valid arguments expected by the function.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    /// Whether strict JSON Schema adherence is enforced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// Policy governing model tool invocation choice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    /// String mode indicator (`"none"`, `"auto"`, `"required"`).
    Mode(String),
    /// Explicit named tool selection object.
    Named {
        /// Type tag, always `"function"`.
        #[serde(rename = "type", default = "default_function_type")]
        choice_type: String,
        /// Named function specification.
        function: NamedFunctionChoice,
    },
}

impl ToolChoice {
    /// Returns whether this tool choice explicitly disables tool calling (`"none"`).
    #[must_use]
    pub fn is_none(&self) -> bool {
        match self {
            Self::Mode(mode) => mode.eq_ignore_ascii_case(names::TOOL_CHOICE_NONE),
            Self::Named { .. } => false,
        }
    }

    /// Returns whether this tool choice forces tool execution (`"required"` or named function).
    #[must_use]
    pub fn is_required(&self) -> bool {
        match self {
            Self::Mode(mode) => mode.eq_ignore_ascii_case(names::TOOL_CHOICE_REQUIRED),
            Self::Named { .. } => true,
        }
    }

    /// Returns the target function name if a specific function was mandated.
    #[must_use]
    pub fn target_function_name(&self) -> Option<&str> {
        match self {
            Self::Mode(_) => None,
            Self::Named { function, .. } => Some(&function.name),
        }
    }
}

/// Named function selector payload in [`ToolChoice::Named`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedFunctionChoice {
    /// The name of the specific function to call.
    pub name: String,
}

/// Structured output constraint format for model responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Standard unstructured plain text generation.
    Text,
    /// Guarantees valid JSON object output.
    JsonObject,
    /// Constrains output to a strict JSON Schema definition.
    JsonSchema {
        /// Schema specification metadata and validation tree.
        json_schema: JsonSchemaDefinition,
    },
}

/// JSON Schema wrapper for structured output responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonSchemaDefinition {
    /// Name identifying the schema.
    pub name: String,
    /// Optional description of the schema purpose.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema definition value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<serde_json::Value>,
    /// Whether strict constrained decoding is required.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// A tool invocation generated by the model in a completed assistant message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionMessageToolCall {
    /// Unique identifier for this tool call.
    pub id: String,
    /// Tool type tag, always `"function"`.
    #[serde(rename = "type")]
    pub tool_type: String,
    /// Function name and serialized JSON arguments string.
    pub function: FunctionCallPayload,
}

/// Function payload containing name and serialized JSON arguments string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionCallPayload {
    /// Name of the function invoked.
    pub name: String,
    /// Serialized JSON arguments string as emitted by model.
    pub arguments: String,
}

/// Incremental tool call delta emitted during SSE streaming generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionChunkDeltaToolCall {
    /// Index of this tool call in the output stream.
    pub index: usize,
    /// Optional tool call ID emitted on the first chunk of a call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Optional tool type emitted on the first chunk of a call.
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub tool_type: Option<String>,
    /// Incremental function name or arguments string delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDeltaPayload>,
}

/// Incremental function payload delta in a streaming chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FunctionCallDeltaPayload {
    /// Function name if newly emitted in this chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Incremental arguments JSON substring delta.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// Readiness probe endpoint response schema (`GET /readyz`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadyResponse {
    /// Operational status string (`"ready"` or `"not_ready"`).
    pub status: ReadyStatus,
    /// Loaded model identifier.
    pub model: String,
    /// Number of free inference execution slots.
    pub slots_free: usize,
}

/// Device and platform telemetry descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceInfoReport {
    /// Device identifier string.
    pub device_name: String,
    /// Operating system and platform name.
    pub platform: Platform,
    /// Model execution path.
    pub execution_path: String,
    /// Whether device uses unified host/GPU memory.
    pub unified_memory: bool,
}

impl DeviceInfoReport {
    /// Construct a new [`DeviceInfoReport`].
    #[must_use]
    pub const fn new(
        device_name: String,
        platform: Platform,
        execution_path: String,
        unified_memory: bool,
    ) -> Self {
        Self {
            device_name,
            platform,
            execution_path,
            unified_memory,
        }
    }

    /// Construct a [`DeviceInfoReport`] by querying active properties from an [`InferenceBackend`](crate::backend::InferenceBackend).
    #[must_use]
    pub fn from_backend<B: crate::backend::InferenceBackend + ?Sized>(backend: &B) -> Self {
        Self {
            device_name: backend.adapter_name(),
            platform: backend.platform(),
            execution_path: backend.execution_path().to_owned(),
            unified_memory: backend.unified_memory(),
        }
    }
}

/// Live shard coverage and session slot telemetry exposed when a server serves a layer range.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerRangeCapabilitiesInfo {
    /// Inclusive starting decoder layer index served by this node.
    pub start_layer: usize,
    /// Exclusive ending decoder layer index served by this node.
    pub end_layer: usize,
    /// Resident weight bytes of active decoder layers on this worker shard.
    pub active_layer_weight_bytes: u64,
    /// Number of session KV/recurrent state slots currently resident.
    pub active_sessions: usize,
    /// Maximum concurrent session state slots retained before LRU eviction.
    pub max_sessions: usize,
    /// Whether GPU compute acceleration is active for the layer range.
    pub gpu_enabled: bool,
    /// Maximum downstream peer-to-peer ring hops accepted by this worker.
    pub max_ring_hops: usize,
}

/// Live battery, charging, thermal, and link transport telemetry reported by a mobile cluster worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevicePowerTelemetryDto {
    /// Host battery level percentage (`0..=100`).
    pub battery_percent: u8,
    /// Whether the device is plugged into external power or fully charged.
    pub is_charging: bool,
    /// Host OS thermal status code (`0..=6` on Android, `0..=3` on iOS).
    pub thermal_status_level: u8,
    /// Whether the device is actively thermally throttling.
    pub thermal_throttling: bool,
    /// Preferred active LAN transport classification (`"ethernet"`, `"usb"`, `"wifi_6ghz"`, `"wifi_5ghz"`, `"wifi_24ghz"`, `"wifi"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_transport: Option<String>,
}

/// Prior silent model-load crash (`afterLoadDeath`) cap reported by `GET /v1/flm/capabilities`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadCrashCapDto {
    /// Model identifier whose prior shard load died before completing.
    pub model_id: String,
    /// Consecutive un-cleared load crashes recorded on this worker (`1` halves share; `>= 2` excludes).
    pub consecutive_deaths: u8,
    /// Memory bytes pledged on the last interrupted load attempt.
    pub prior_pledge_bytes: u64,
    /// Last cleanly loaded memory pledge in bytes, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_clean_pledge_bytes: Option<u64>,
    /// Reduced post-crash memory pledge cap in bytes (`None` when excluded).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_pledge_cap_bytes: Option<u64>,
    /// `true` when this device should be left out as an ask-only spare to avoid crash-looping.
    pub exclude_worker: bool,
}

/// Capabilities response schema (`GET /v1/flm/capabilities`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilitiesResponse {
    /// Model identifier.
    pub model: String,
    /// Whether reasoning channel (`<think>`) is natively supported.
    pub supports_reasoning: bool,
    /// Whether native tool calling is supported.
    pub supports_tools: bool,
    /// Whether strict constrained decoding is available.
    pub constrained_decoding: bool,
    /// Maximum configured context window in tokens (`None` when no model is loaded or unknown).
    pub max_context_length: Option<usize>,
    /// Active weight quantization method.
    pub quantization: String,
    /// Device capabilities and limits report.
    pub device: DeviceInfoReport,
    /// Free volume storage in bytes available for model/PLE shard downloads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_disk_bytes: Option<u64>,
    /// Granted GPU `maxStorageBufferBindingSize` / `maxStorageBufferRange` limit in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_storage_binding_bytes: Option<u64>,
    /// Post-crash memory pledge cap when a prior shard load was silently killed by the OS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_crash_cap: Option<LoadCrashCapDto>,
    /// Live worker shard coverage and session health when serving a pipeline layer range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_range_info: Option<LayerRangeCapabilitiesInfo>,
    /// Live battery, thermal, and preferred link telemetry when reported by a mobile worker node.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_power: Option<DevicePowerTelemetryDto>,
}

/// Incoming client message frame on the native WebSocket endpoint (`/ws/v1/chat`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientWsFrame {
    /// Initial client handshake frame.
    Hello {
        /// Requested protocol version.
        #[serde(default)]
        protocol_version: Option<u32>,
        /// Client identifier string.
        #[serde(default)]
        client: Option<String>,
        /// Session resume token.
        #[serde(default)]
        resume: Option<String>,
    },
    /// Chat turn execution request.
    Send {
        /// Optional conversation session identifier.
        #[serde(default)]
        conversation: Option<String>,
        /// User message payload.
        input: flm_chat::UserInput,
        /// Model system preset identifier.
        #[serde(default)]
        preset: Option<String>,
    },
    /// Tool invocation approval or rejection response from client.
    Approval {
        /// Tool call approval ID.
        id: String,
        /// Approval decision string.
        decision: String,
    },
    /// Stop generation command.
    Stop {
        /// Turn ID to cancel.
        #[serde(default)]
        turn: Option<String>,
    },
    /// Ping heartbeat frame.
    Ping,
}
