#![forbid(unsafe_code)]
//! Data Transfer Objects and strong identifier validation for Flm FFI.

use flm_agent::ApprovalId;
pub use flm_chat::ChatError;
use flm_chat::{ConversationId, MessageId, PresetId, ToolCallId, TurnId};
pub use flm_runtime::{MemoryTrimLevel, MemoryTrimReport};

/// Configuration for the active inference backend.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum FfiBackendConfig {
    /// Local on-device inference using `flm-runtime`/`LocalBackend`.
    Local {
        /// Absolute path to the unzipped safetensors model checklist directory.
        model_dir: String,
    },
    /// Remote network inference via HTTP/SSE.
    Remote {
        /// Base URL for the remote server.
        url: String,
        /// Optional authentication token.
        auth_token: Option<String>,
    },
}

/// High-level configuration parameters provided from Flutter/Dart on initialization.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AppConfig {
    /// Filesystem storage root path for conversations and snapshots.
    pub store_dir: String,
    /// Optional directory path for downloaded models.
    pub models_dir: Option<String>,
    /// Optional limit on total conversations retained in store.
    pub max_conversations: Option<usize>,
    /// Frequency of turns between periodic snapshots.
    pub snapshot_interval_turns: Option<usize>,
    /// Default preset identifier to initialize conversations with.
    pub default_preset: Option<String>,
    /// Maximum tokens per generation turn.
    pub max_turn_tokens: Option<u32>,
    /// Maximum attachment size in bytes.
    pub max_attachment_bytes: Option<usize>,
    /// Whether to generate conversation titles automatically in the background.
    pub auto_title: Option<bool>,
}

/// Execution path reported by the active inference engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExecutionPath {
    /// Vulkan compute GPU inference acceleration.
    GpuVulkan,
    /// WebGPU in-browser local inference acceleration (flm-web).
    WebGpu,
    /// Reference CPU fallback implementation.
    CpuReference,
    /// Remote network inference backend (flm-serve).
    Remote,
    /// Synthetic in-memory mock backend.
    Mock,
}

impl From<flm_chat::ExecutionPath> for ExecutionPath {
    fn from(ep: flm_chat::ExecutionPath) -> Self {
        match ep {
            flm_chat::ExecutionPath::GpuVulkan => Self::GpuVulkan,
            flm_chat::ExecutionPath::WebGpu => Self::WebGpu,
            flm_chat::ExecutionPath::CpuReference => Self::CpuReference,
            flm_chat::ExecutionPath::Remote => Self::Remote,
            flm_chat::ExecutionPath::Mock => Self::Mock,
        }
    }
}

/// Capability report for feature gating and UI banners.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BackendCaps {
    /// Whether backend natively emits reasoning tokens.
    pub supports_reasoning: bool,
    /// Whether backend supports native tool calling.
    pub supports_tools: bool,
    /// Maximum allowable context window size in tokens.
    pub max_context_length: u32,
    /// Active execution path.
    pub execution_path: ExecutionPath,
}

/// Structured log record bridged into the Flutter UI isolate.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LogRecord {
    /// Log severity level string.
    pub level: String,
    /// Tracing target subsystem.
    pub target: String,
    /// Log message contents.
    pub message: String,
    /// UTC timestamp in milliseconds.
    pub timestamp_millis: u128,
}

/// Model acquisition and local repack progress stages.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum DownloadProgress {
    /// File download in progress.
    Downloading {
        /// Bytes downloaded so far.
        done_bytes: u64,
        /// Total file size in bytes.
        total_bytes: u64,
        /// Instantaneous download speed in bytes per second.
        bytes_per_s: f64,
        /// Estimated seconds remaining.
        eta_secs: Option<u64>,
    },
    /// SHA-256 integrity verification.
    Verifying {
        /// Bytes hashed so far.
        bytes_done: u64,
        /// Total bytes to hash.
        bytes_total: u64,
    },
    /// 4096-byte alignment repacking.
    Repacking {
        /// Tensors aligned so far.
        tensors_done: u32,
        /// Total tensors in checkpoint.
        tensors_total: u32,
    },
    /// Model is installed and ready for inference.
    Ready {
        /// Local directory path of installed model.
        path: String,
        /// Total disk footprint in bytes.
        bytes_on_disk: u64,
    },
    /// Model acquisition failed.
    Failed {
        /// Diagnostic error description.
        error: String,
    },
}

/// Installation lifecycle of a catalogue model on the local device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ModelInstallState {
    /// Known hub alias that has not been downloaded into local storage.
    NotInstalled,
    /// Weights are currently being downloaded.
    Downloading,
    /// Checkpoint is undergoing offline repacking.
    Repacking,
    /// Fully installed and ready for inference.
    Ready,
    /// Installation, download, or verification failed.
    Failed,
}

impl From<flm_chat::ModelStatus> for ModelInstallState {
    fn from(status: flm_chat::ModelStatus) -> Self {
        match status {
            flm_chat::ModelStatus::Ready => Self::Ready,
            flm_chat::ModelStatus::Downloading => Self::Downloading,
            flm_chat::ModelStatus::Repacking => Self::Repacking,
            flm_chat::ModelStatus::Failed => Self::Failed,
        }
    }
}

/// Element data type of an unquantized checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ModelWeightDType {
    /// 32-bit IEEE-754 floating point.
    F32,
    /// 16-bit IEEE-754 floating point.
    F16,
    /// 16-bit Brain floating point.
    BF16,
    /// 32-bit unsigned integer.
    U32,
    /// 32-bit signed integer.
    I32,
    /// 8-bit unsigned integer.
    U8,
    /// Data type added to `flm-common` after this bridge version; not modelled here.
    Unrecognized,
}

impl From<flm_common::DType> for ModelWeightDType {
    fn from(dtype: flm_common::DType) -> Self {
        match dtype {
            flm_common::DType::F32 => Self::F32,
            flm_common::DType::F16 => Self::F16,
            flm_common::DType::BF16 => Self::BF16,
            flm_common::DType::U32 => Self::U32,
            flm_common::DType::I32 => Self::I32,
            flm_common::DType::U8 => Self::U8,
            _ => Self::Unrecognized,
        }
    }
}

/// Weight quantization scheme parsed from an installed `model_spec.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ModelQuantization {
    /// 4-bit affine quantization with per-group scales and biases.
    Affine4Bit {
        /// Number of elements sharing one scale and bias.
        group_size: u64,
    },
    /// Unquantized floating point weights.
    Plain {
        /// Element data type of the stored weights.
        dtype: ModelWeightDType,
    },
    /// GPTQ 4-bit quantization.
    Gptq4 {
        /// Number of elements per quantization group.
        group_size: u64,
        /// Whether activation-order permutation is applied.
        act_order: bool,
    },
    /// AWQ 4-bit quantization.
    Awq4 {
        /// Number of elements per quantization group.
        group_size: u64,
    },
    /// 8-bit affine quantization.
    Affine8Bit {
        /// Number of elements per quantization group.
        group_size: u64,
    },
    /// Microscaling FP4 (MXFP4).
    Mxfp4,
    /// Block FP8 (E4M3).
    Fp8E4m3 {
        /// Number of elements sharing a block scale.
        block_size: u64,
    },
}

impl From<flm_common::QuantScheme> for ModelQuantization {
    fn from(scheme: flm_common::QuantScheme) -> Self {
        match scheme {
            flm_common::QuantScheme::Affine4Bit { group_size } => Self::Affine4Bit {
                group_size: group_size as u64,
            },
            flm_common::QuantScheme::Affine8Bit { group_size } => Self::Affine8Bit {
                group_size: group_size as u64,
            },
            flm_common::QuantScheme::Mxfp4 => Self::Mxfp4,
            flm_common::QuantScheme::Fp8E4m3 { block_size } => Self::Fp8E4m3 {
                block_size: block_size as u64,
            },
            flm_common::QuantScheme::Plain { dtype } => Self::Plain {
                dtype: dtype.into(),
            },
            flm_common::QuantScheme::Gptq4 {
                group_size,
                act_order,
            } => Self::Gptq4 {
                group_size: group_size as u64,
                act_order,
            },
            flm_common::QuantScheme::Awq4 { group_size } => Self::Awq4 {
                group_size: group_size as u64,
            },
            flm_common::QuantScheme::Q4K
            | flm_common::QuantScheme::Q3K
            | flm_common::QuantScheme::Q2K
            | flm_common::QuantScheme::Iq4Xs => Self::Affine4Bit { group_size: 256 },
            flm_common::QuantScheme::Iq4Nl => Self::Affine4Bit { group_size: 32 },
            flm_common::QuantScheme::Q6K | flm_common::QuantScheme::Q5K => {
                Self::Affine8Bit { group_size: 256 }
            }
        }
    }
}

/// Typed model catalogue entry combining installed checkpoints and known hub aliases.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelCatalogueEntry {
    /// Catalogue identifier (`os/apple-foundation-models`, `os/android-gemini-nano`, short alias, or remote ID).
    pub id: String,
    /// User-visible friendly name (`Apple Intelligence (iOS ANE)`, `Gemini Nano (Android AICore NPU)`, etc.).
    pub display_name: String,
    /// Unified 3-way runtime family (`"os_system"`, `"local_weights"`, or `"cloud_api"`).
    pub runtime_family: String,
    /// Concise provider badge (`"Apple FoundationModels (ANE)"`, `"Google AICore (NPU)"`, `"Local Weights (Installed)"`, `"Cloud API (google)"`).
    pub provider_label: String,
    /// Resident weight RAM overhead inside the app process (`0` for `os_system` and `cloud_api`).
    pub app_ram_overhead_bytes: u64,
    /// Human-readable weight/family size tag.
    pub size_tag: String,
    /// Canonical hub repository (`owner/name`) when the entry maps to a known alias.
    pub hub_repo: Option<String>,
    /// Local installation lifecycle state.
    pub install_state: ModelInstallState,
    /// Diagnostic message attached to the current install state.
    pub status_message: Option<String>,
    /// Local directory of the installed checkpoint, if present on disk.
    pub local_path: Option<String>,
    /// Bytes consumed on local storage (zero when not installed or when `os_system`/`cloud_api`).
    pub disk_usage_bytes: u64,
    /// Architecture identifier parsed from the installed model specification.
    pub architecture: Option<String>,
    /// Number of hidden transformer layers parsed from the installed model specification.
    pub num_hidden_layers: Option<u64>,
    /// Weight quantization scheme parsed from the installed model specification.
    pub quantization: Option<ModelQuantization>,
    /// Whether the checkpoint accepts image input.
    pub supports_vision: bool,
    /// Whether the checkpoint accepts raw audio input.
    pub supports_audio: bool,
    /// Whether the checkpoint emits chain-of-thought reasoning.
    pub supports_thinking: bool,
    /// Whether the checkpoint supports structured tool calling.
    pub supports_tools: bool,
}

/// Validates and converts a string into a [`ConversationId`].
///
/// # Errors
/// Returns [`ChatError::MalformedId`] if string is empty or invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn parse_conversation_id(s: &str) -> Result<ConversationId, ChatError> {
    ConversationId::try_from(s).map_err(Into::into)
}

/// Validates and converts a string into a [`TurnId`].
///
/// # Errors
/// Returns [`ChatError::MalformedId`] if string is empty or invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn parse_turn_id(s: &str) -> Result<TurnId, ChatError> {
    TurnId::try_from(s).map_err(Into::into)
}

/// Validates and converts a string into a [`MessageId`].
///
/// # Errors
/// Returns [`ChatError::MalformedId`] if string is empty or invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn parse_message_id(s: &str) -> Result<MessageId, ChatError> {
    MessageId::try_from(s).map_err(Into::into)
}

/// Validates and converts a string into a [`ToolCallId`].
///
/// # Errors
/// Returns [`ChatError::MalformedId`] if string is empty or invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn parse_tool_call_id(s: &str) -> Result<ToolCallId, ChatError> {
    ToolCallId::try_from(s).map_err(Into::into)
}

/// Validates and converts a string into an [`ApprovalId`].
///
/// # Errors
/// Returns [`ChatError::MalformedId`] if string is empty or invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn parse_approval_id(s: &str) -> Result<ApprovalId, ChatError> {
    ApprovalId::try_from(s).map_err(Into::into)
}

/// Validates and converts a string into a [`PresetId`].
///
/// # Errors
/// Returns [`ChatError::MalformedId`] if string is empty or invalid.
#[flutter_rust_bridge::frb(ignore)]
pub fn parse_preset_id(s: &str) -> Result<PresetId, ChatError> {
    PresetId::try_from(s)
}

/// Structured tagged-union outcome returned by `execute_slash_command` across the FFI boundary (`L83.H.2`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SlashCommandOutcome {
    /// Opened a forked child side conversation via `/side`.
    SideOpened {
        /// Child conversation identifier.
        child_conversation_id: String,
        /// Pinned parent conversation identifier.
        parent_conversation_id: String,
        /// Number of shared `RadixKvCache` prefix tokens inherited via `fork_snapshot`.
        reused_prefix_tokens: usize,
        /// Optional initial prompt executed in the side thread.
        initial_prompt: Option<String>,
    },
    /// Ephemeral `/btw` side query answer.
    BtwAnswered {
        /// Original question string.
        question: String,
        /// Synthesized answer text.
        answer: String,
        /// Number of parent `RadixKvCache` tokens reused via `fork_snapshot`.
        reused_prefix_tokens: usize,
        /// Number of history tokens re-prefilled (`0` on warm cache).
        reprefilled_history_tokens: usize,
    },
    /// Cloned a background session via `/fork`.
    Forked {
        /// New independent conversation identifier.
        new_conversation_id: String,
        /// Source conversation identifier.
        source_conversation_id: String,
        /// Shared `RadixKvCache` prefix tokens inherited via `fork_snapshot`.
        reused_prefix_tokens: usize,
        /// Optional initial prompt executed in the forked session.
        initial_prompt: Option<String>,
    },
    /// Created an in-place named branch inside `ConversationTree`.
    Branched {
        /// Allocated branch identifier.
        branch_id: String,
        /// Human-readable branch name.
        branch_name: String,
        /// Shared `RadixKvCache` prefix tokens inherited via `fork_snapshot`.
        reused_prefix_tokens: usize,
    },
    /// Toggled read-only `/plan` mode or approved the active plan.
    PlanModeChanged {
        /// True when `SessionExecutionMode::PlanReadOnly` is enabled.
        enabled: bool,
        /// True when `/plan approve` promoted the plan.
        approved: bool,
    },
    /// Thinking mode was changed via `/think`.
    ThinkingChanged {
        /// Canonical thinking mode string (`"on"`, `"off"`, `"auto"`, `"compact"`).
        mode: String,
    },
    /// Switched active model via `/model`.
    ModelSwitched {
        /// Target model identifier.
        model_id: String,
    },
    /// Cleared conversation message nodes while preserving root via `/clear`.
    Clear,
    /// Undid recent message(s) via `/undo`.
    Undone {
        /// Number of messages undone.
        message_count: usize,
    },
    /// Rewound conversation/code state via `/rewind [N] [conversation|code|both|summarize]`.
    Rewound {
        /// Number of turns rewound.
        turns: usize,
        /// Canonical rewind mode string (`"conversation"`, `"code"`, `"both"`, `"summarize"`).
        mode: String,
        /// Target node identifier after rewind.
        target_node_id: String,
        /// Number of restored workspace files.
        restored_files_count: usize,
        /// Human-readable summary markdown.
        summary: String,
    },
    /// Formatted markdown message output for chat/system banner display.
    Message {
        /// Markdown message text.
        text: String,
    },
}

impl From<flm_chat::SlashCommandOutcome> for SlashCommandOutcome {
    fn from(outcome: flm_chat::SlashCommandOutcome) -> Self {
        match outcome {
            flm_chat::SlashCommandOutcome::SideOpened {
                child_conversation_id,
                parent_conversation_id,
                reused_prefix_tokens,
                initial_prompt,
            } => Self::SideOpened {
                child_conversation_id: child_conversation_id.to_string(),
                parent_conversation_id: parent_conversation_id.to_string(),
                reused_prefix_tokens,
                initial_prompt,
            },
            flm_chat::SlashCommandOutcome::BtwAnswer {
                question,
                answer,
                reused_prefix_tokens,
                reprefilled_history_tokens,
            } => Self::BtwAnswered {
                question,
                answer,
                reused_prefix_tokens,
                reprefilled_history_tokens,
            },
            flm_chat::SlashCommandOutcome::Forked {
                forked_conversation_id,
                source_conversation_id,
                reused_prefix_tokens,
                initial_prompt,
            } => Self::Forked {
                new_conversation_id: forked_conversation_id.to_string(),
                source_conversation_id: source_conversation_id.to_string(),
                reused_prefix_tokens,
                initial_prompt,
            },
            flm_chat::SlashCommandOutcome::Branched {
                branch_id,
                branch_name,
                reused_prefix_tokens,
            } => Self::Branched {
                branch_id,
                branch_name,
                reused_prefix_tokens,
            },
            flm_chat::SlashCommandOutcome::PlanModeChanged { enabled, approved } => {
                Self::PlanModeChanged { enabled, approved }
            }
            flm_chat::SlashCommandOutcome::ThinkingChanged { mode } => Self::ThinkingChanged {
                mode: format!("{mode:?}").to_ascii_lowercase(),
            },
            flm_chat::SlashCommandOutcome::ModelSwitched { model_id } => {
                Self::ModelSwitched { model_id }
            }
            flm_chat::SlashCommandOutcome::Clear => Self::Clear,
            flm_chat::SlashCommandOutcome::Undone { message_count } => {
                Self::Undone { message_count }
            }
            flm_chat::SlashCommandOutcome::Message(text) => {
                if let Some(env) = flm_chat::rewind::RewindOutcome::decode_outcome_markdown(&text) {
                    let target_node_id = env.new_cursor.unwrap_or_else(String::new);
                    let restored_files_count = env.restored_files.len();
                    Self::Rewound {
                        turns: env.turns,
                        mode: env.mode,
                        target_node_id,
                        restored_files_count,
                        summary: env.summary,
                    }
                } else {
                    Self::Message { text }
                }
            }
            other => Self::Message {
                text: other.to_display_markdown(),
            },
        }
    }
}

/// Sort criterion for Hugging Face Hub model discovery (`L98.C.1`, `L198.F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum HubSortOrderDto {
    /// Sort by Hugging Face `trendingScore` descending.
    #[default]
    Trending,
    /// Sort by total downloads descending.
    Downloads,
    /// Sort by community likes descending.
    Likes,
    /// Sort by last modified timestamp descending.
    LastModified,
    /// Sort by repository creation date descending (`Latest`).
    CreatedAt,
    /// Sort by estimated disk size / parameter count ascending (`Smallest`).
    SizeAsc,
    /// Sort by estimated disk size / parameter count descending (`Largest`).
    SizeDesc,
    /// Composite pure-Rust ranking combining trending, freshness, community, efficiency, RAM fit, and compatibility (`Optimal`).
    Optimal,
}

impl HubSortOrderDto {
    /// Returns the Hugging Face `/api/models` `sort` query parameter value.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub const fn as_hf_query_param(self) -> &'static str {
        match self {
            Self::Optimal | Self::Trending | Self::SizeAsc | Self::SizeDesc => "trendingScore",
            Self::Downloads => "downloads",
            Self::Likes => "likes",
            Self::LastModified => "lastModified",
            Self::CreatedAt => "createdAt",
        }
    }

    /// Returns the canonical `snake_case` identifier for this sort order.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub const fn as_id(self) -> &'static str {
        match self {
            Self::Optimal => flm_get::SORT_KEY_OPTIMAL,
            Self::Trending => "trending",
            Self::Downloads => "downloads",
            Self::Likes => "likes",
            Self::LastModified => "last_modified",
            Self::CreatedAt => "created_at",
            Self::SizeAsc => "smallest",
            Self::SizeDesc => "largest",
        }
    }
}

/// Parameter-count size bucket for filtering Hugging Face Hub models (`L98.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ModelSizeBucketDto {
    /// All model sizes without parameter filtering.
    #[default]
    All,
    /// Sub-1B parameter models (`<1B`).
    Sub1B,
    /// 1B to 3B parameter models (`1B–3B`).
    B1To3,
    /// 4B-class parameter models (`4B (3B–5B)`).
    B3To5,
    /// 8B-class parameter models (`8B (7B–10B)`).
    B7To10,
    /// 10B to 20B parameter models (`10B–20B`).
    B10To20,
    /// 20B+ parameter models (`20B+`).
    Over20B,
}

impl ModelSizeBucketDto {
    /// Inclusive lower and upper parameter bounds `(min_params, max_params)`.
    #[must_use]
    pub const fn param_bounds(self) -> (u64, u64) {
        match self {
            Self::All => (0, u64::MAX),
            Self::Sub1B => (0, 999_999_999),
            Self::B1To3 => (1_000_000_000, 2_999_999_999),
            Self::B3To5 => (3_000_000_000, 5_500_000_000),
            Self::B7To10 => (5_500_000_001, 10_000_000_000),
            Self::B10To20 => (10_000_000_001, 20_000_000_000),
            Self::Over20B => (20_000_000_001, u64::MAX),
        }
    }

    /// Returns `true` if `parameter_count` falls within this size bucket.
    #[must_use]
    pub const fn matches(self, parameter_count: Option<u64>) -> bool {
        if matches!(self, Self::All) {
            return true;
        }
        let Some(params) = parameter_count else {
            return false;
        };
        let (min_p, max_p) = self.param_bounds();
        params >= min_p && params <= max_p
    }
}

/// Canonical UI descriptor for a [`ModelSizeBucketDto`] filter chip (`L98.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelSizeBucketDescriptorDto {
    /// Strongly-typed bucket enum variant.
    pub bucket: ModelSizeBucketDto,
    /// Canonical stable identifier (`"all"`, `"sub_1b"`, `"1b_3b"`, `"3b_5b"`, `"7b_10b"`, `"10b_20b"`, `"over_20b"`).
    pub id: String,
    /// Full display label (`"All"`, `"<1B"`, `"1B–3B"`, `"4B (3B–5B)"`, `"8B (7B–10B)"`, `"10B–20B"`, `"20B+"`).
    pub label: String,
    /// Compact chip label (`"All"`, `"<1B"`, `"1B–3B"`, `"4B"`, `"8B"`, `"10B–20B"`, `"20B+"`).
    pub short_label: String,
    /// Inclusive lower bound in parameters (`0` for `All` and `Sub1B`).
    pub min_params: u64,
    /// Inclusive upper bound in parameters (`u64::MAX` for `All` and `Over20B`).
    pub max_params: u64,
    /// Recommended device VRAM/unified memory in GiB for 4-bit inference.
    pub recommended_vram_gb: u32,
}

/// Compatibility classification of a Hugging Face repository with `flm` (`L98.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FlmCompatibilityKindDto {
    /// Directly supported unquantized or native safetensors checkpoint.
    Supported,
    /// Directly supported quantized checkpoint (MLX 4-bit, GPTQ, AWQ, FP8).
    SupportedQuantized,
    /// Safetensors or model config requires live inspection before confirming architecture support.
    InspectRequired,
    /// Unsupported format (e.g. GGUF-only without safetensors or non-LLM pipeline).
    Unsupported,
}

/// Parameters for querying Hugging Face Hub models across the FFI boundary (`L98.C.1`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HubSearchRequestDto {
    /// Optional free-text search query (`"qwen3"`, `"gemma"`, `"owner/repo"`).
    pub query: Option<String>,
    /// Optional author/organization filter (`"mlx-community"`, `"Qwen"`).
    pub author: Option<String>,
    /// Target model parameter count bucket.
    pub size_bucket: ModelSizeBucketDto,
    /// Sort criterion (`Trending`, `Downloads`, `Likes`, `LastModified`).
    pub sort: HubSortOrderDto,
    /// Maximum number of results to return (`1..=100`).
    pub limit: u32,
    /// When `true`, filters out [`FlmCompatibilityKindDto::Unsupported`] models.
    pub compatible_only: bool,
    /// When `true`, merges matching pinned official models from `KNOWN_HUB_ALIASES`.
    pub include_pinned: bool,
    /// Optional Hugging Face endpoint override (e.g. local test server or mirror URL).
    pub hub_endpoint: Option<String>,
    /// Optional environment variable name containing the Hugging Face bearer token.
    pub hub_token_env: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_id_parsers_valid() {
        assert!(parse_conversation_id("conv-123").is_ok());
        assert!(parse_turn_id("turn-456").is_ok());
        assert!(parse_message_id("msg-789").is_ok());
        assert!(parse_tool_call_id("tc-abc").is_ok());
        assert!(parse_approval_id("appr-def").is_ok());
        assert!(parse_preset_id("assistant").is_ok());
    }

    #[test]
    fn test_id_parsers_invalid_empty_or_null() {
        assert!(matches!(
            parse_conversation_id("   "),
            Err(ChatError::MalformedId { .. })
        ));
        assert!(matches!(
            parse_turn_id("turn\0bad"),
            Err(ChatError::MalformedId { .. })
        ));
        assert!(matches!(
            parse_message_id(""),
            Err(ChatError::MalformedId { .. })
        ));
        assert!(matches!(
            parse_tool_call_id("tool\x00abc"),
            Err(ChatError::MalformedId { .. })
        ));
        assert!(matches!(
            parse_approval_id(""),
            Err(ChatError::MalformedId { .. })
        ));
        assert!(matches!(
            parse_preset_id(" "),
            Err(ChatError::MalformedId { .. })
        ));
    }
}
