#![forbid(unsafe_code)]
//! Centralized constants for Flm FFI and bridge operations.

/// Flush interval in milliseconds for streaming delta coalescing (UI frame budget 16ms).
pub const UI_FLUSH_MS: u64 = 16;

/// Debounce window in milliseconds for UI session state persistence writes, owned by
/// `flm-config` (`[session].session_state_debounce_ms`, `L75.J.5`) and re-exported here.
pub use flm_config::SESSION_STATE_DEBOUNCE_MS;

/// Default bounded sink capacity for event streams.
pub const SINK_CAPACITY: usize = 64;
/// Capacity threshold for backpressure buffering.
pub const BACKPRESSURE_CAPACITY: usize = 64;
/// Threshold of pending stream events to declare sink congestion.
pub const SINK_CONGESTION_THRESHOLD: usize = 2;
/// Maximum buffered bytes in coalescer before forced flush to prevent unbounded memory growth.
pub const MAX_BUFFERED_BYTES: usize = 65_536;

/// Maximum log records queued for Dart subscribers before shedding.
pub const MAX_LOG_QUEUE_SIZE: usize = 256;

/// Default download progress tick frequency in milliseconds.
pub const PROGRESS_TICK_MS: u64 = 100;

/// Punctuation marks that trigger an immediate delta flush.
pub const SENTENCE_PUNCTUATION: [char; 4] = ['.', '!', '?', '\n'];
/// Alias for sentence terminators.
pub const SENTENCE_TERMINATORS: [char; 4] = SENTENCE_PUNCTUATION;

/// Default synthetic/reference model name.
pub const DEFAULT_MODEL_ID: &str = "edge0-8b";

/// Default preset name for new conversations.
pub const DEFAULT_PRESET_NAME: &str = "assistant";

/// Tracing log level tag strings.
pub const LEVEL_TRACE: &str = "TRACE";
/// Log level string for debug.
pub const LEVEL_DEBUG: &str = "DEBUG";
/// Log level string for info.
pub const LEVEL_INFO: &str = "INFO";
/// Log level string for warn.
pub const LEVEL_WARN: &str = "WARN";
/// Log level string for error.
pub const LEVEL_ERROR: &str = "ERROR";

/// Subsystem target identifiers.
pub const TARGET_FLM: &str = "flm";
/// Subsystem target identifier for FFI layer.
pub const TARGET_FLM_FFI: &str = "flm_ffi";
/// Subsystem target identifier for coalescing layer.
pub const TARGET_FLM_COALESCE: &str = "flm_ffi::coalesce";
/// Subsystem target identifier for tracing subscriber.
pub const TARGET_FLM_LOG: &str = "flm_ffi::log";

/// Diagnostic error messages.
pub const ERR_APP_NOT_INITIALIZED: &str = "ChatApp has not been initialized with init_app";
/// Error message for path traversal rejection.
pub const ERR_PATH_ESCAPE: &str = "Path traversal rejected: path escapes allowed root directory";
/// Error message for null byte in path string.
pub const ERR_NULL_BYTE: &str = "Path contains an illegal null byte";
/// Error message for malformed or empty identifier.
pub const ERR_MALFORMED_ID: &str = "Malformed or empty identifier";
/// Error message for panic caught at boundary.
pub const ERR_PANIC_CAUGHT: &str = "Internal panic caught at FFI boundary";

/// Error message for closed stream sink.
pub const ERR_SINK_CLOSED: &str = "Dart StreamSink closed";
/// Error message when a turn event stream closes without emitting Done or Error.
pub const ERR_STREAM_TERMINATED_EARLY: &str =
    "Turn stream ended unexpectedly before completion; you can resend or edit the prompt.";

/// Directory names.
pub const DIR_MODELS: &str = "models";
/// Directory name for attachments.
pub const DIR_ATTACHMENTS: &str = "attachments";

/// Default model identifier advertised when no model is explicitly selected yet for embedded server.
pub const DEFAULT_EMBEDDED_MODEL_ID: &str = "flm-local";

/// Default maximum concurrent requests for the embedded app server.
pub const DEFAULT_EMBEDDED_MAX_CONCURRENT: usize = 4;

/// Default queue capacity for the embedded app server.
pub const DEFAULT_EMBEDDED_MAX_QUEUE: usize = 16;

/// String identifier for standard session mode.
pub const SESSION_MODE_STANDARD: &str = "standard";
/// String identifier for anonymous session mode.
pub const SESSION_MODE_ANONYMOUS: &str = "anonymous";
/// String identifier for yolo session mode.
pub const SESSION_MODE_YOLO: &str = "yolo";
/// Canonical remote backend identifier.
pub const REMOTE_BACKEND_ID: &str = "remote";

/// Minimum interval between consecutive `DownloadProgress::Downloading` frames over FFI.
pub const MIN_PROGRESS_EMIT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// Total number of progress stages reported during local model mounting (`L80.H.7`).
pub const MODEL_MOUNT_TOTAL_STAGES: u64 = 5;

/// Maximum directory ancestor depth inspected from `current_dir()` when linking workspace models.
pub const MAX_CWD_ANCESTOR_MODEL_SCAN_DEPTH: usize = 8;

/// Maximum directory ancestor depth inspected from `current_exe()` when linking workspace models.
pub const MAX_EXE_ANCESTOR_MODEL_SCAN_DEPTH: usize = 12;

/// Environment variable overriding the workspace models directory.
pub const ENV_FLM_MODELS_DIR: &str = "FLM_MODELS_DIR";

/// Optional override pinning the FFI compute backend (`wgpu` or `vulkan`) regardless of target,
/// so desktop hosts can exercise the iOS `wgpu`/Metal path.
pub const ENV_FLM_FFI_GPU_BACKEND: &str = "FLM_FFI_GPU_BACKEND";
/// [`ENV_FLM_FFI_GPU_BACKEND`] value selecting `gpu_compute::wgpu::WgpuDevice`.
pub const GPU_BACKEND_NAME_WGPU: &str = "wgpu";
/// [`ENV_FLM_FFI_GPU_BACKEND`] value selecting `gpu_compute::vulkan::Context`.
pub const GPU_BACKEND_NAME_VULKAN: &str = "vulkan";

/// Android data directory environment variable name.
pub const ENV_ANDROID_DATA: &str = "ANDROID_DATA";

/// Android external storage environment variable name.
pub const ENV_EXTERNAL_STORAGE: &str = "EXTERNAL_STORAGE";

/// Subdirectory under `ANDROID_DATA` used for temporary model storage.
pub const ANDROID_LOCAL_SUBDIR: &str = "local";

/// Temporary directory segment under `ANDROID_DATA/local`.
pub const ANDROID_TMP_SUBDIR: &str = "tmp";

/// Standard POSIX / iOS sandbox home directory environment variable name.
pub const ENV_HOME: &str = "HOME";

/// Standard iOS/macOS `Documents` directory segment under `HOME`.
pub const APPLE_DOCUMENTS_SUBDIR: &str = "Documents";

/// Standard `flm_store` directory segment under `Documents` or `tmp`.
pub const FLM_STORE_SUBDIR: &str = "flm_store";

/// Minimum retained sample count required for comparative English benchmark parity & MPR receipts (`L76.E.5`).
pub const MIN_BENCHMARK_PARITY_SAMPLES: usize = 20;

/// Minimum hexadecimal character length for a valid commit SHA receipt stamp (`L76.E.5`).
pub const MIN_COMMIT_SHA_HEX_LEN: usize = 7;

/// Lower quantile (`p10`) for MPR dispersion `MPR = (p90 - p10) / p50` (`L76.E.5`).
pub const MPR_P10_QUANTILE: f64 = 0.10;

/// Median quantile (`p50`) for MPR dispersion `MPR = (p90 - p10) / p50` (`L76.E.5`).
pub const MPR_P50_QUANTILE: f64 = 0.50;

/// Upper quantile (`p90`) for MPR dispersion `MPR = (p90 - p10) / p50` (`L76.E.5`).
pub const MPR_P90_QUANTILE: f64 = 0.90;

/// Numerical tolerance when cross-checking recorded `MPR` against `(p90 - p10) / p50` (`L76.E.5`).
pub const MPR_DISPERSION_TOLERANCE: f64 = 1.0e-3;

/// Standardized English benchmark prompt for native client / engine parity (`L76.E.5`).
pub const STANDARD_ENGLISH_BENCHMARK_PROMPT: &str = "Explain the design principles of a memory-tier-adaptive hybrid MoE and Multi-Head Latent Attention language model runtime on unified-memory edge devices in clear, concise English.";

/// Standardized English benchmark token stream chunks for deterministic parity & latency measurement (`L76.E.5`).
pub const STANDARD_ENGLISH_BENCHMARK_TOKENS: [&str; 16] = [
    "Memory-tier-adaptive ",
    "inference ",
    "partitions ",
    "model ",
    "weights ",
    "into ",
    "always-resident ",
    "shared ",
    "attention ",
    "tensors ",
    "and ",
    "demand-paged ",
    "sparse ",
    "MoE ",
    "expert ",
    "bundles.",
];

/// Error message when benchmark sample count is below `MIN_BENCHMARK_PARITY_SAMPLES` (`20`).
pub const ERR_INSUFFICIENT_BENCHMARK_SAMPLES: &str =
    "Benchmark parity suite requires at least 20 samples (n >= 20)";

/// Error message when commit SHA stamp is missing or not valid hexadecimal.
pub const ERR_INVALID_COMMIT_SHA: &str =
    "Commit SHA must be a non-empty hexadecimal git revision string";

/// Error message when native client FFI stream output diverges from reference engine output.
pub const ERR_BENCHMARK_PARITY_MISMATCH: &str =
    "Native client coalesced English token stream diverged from reference engine output";

/// Error message when a markdown benchmark receipt is missing required MPR fields.
pub const ERR_BENCHMARK_RECEIPT_MISSING: &str =
    "Benchmark receipt section or MPR dispersion fields missing from markdown";

/// SSE event name for `TerminalBlockStarted` (`L92.B.2`).
pub const SSE_EVENT_TERMINAL_BLOCK_STARTED: &str = "terminal_block_started";
/// SSE event name for `TerminalOutputDelta` (`L92.B.2`).
pub const SSE_EVENT_TERMINAL_OUTPUT_DELTA: &str = "terminal_output_delta";
/// SSE event name for `TerminalBlockFinished` (`L92.B.2`).
pub const SSE_EVENT_TERMINAL_BLOCK_FINISHED: &str = "terminal_block_finished";

/// Canonical fit badge label when a model fits comfortably (`L150.D.2`).
pub const FIT_BADGE_COMFORTABLE: &str = "Fits comfortably";
/// Canonical fit badge label when a model fits with tight headroom or step-downs (`L150.D.2`).
pub const FIT_BADGE_TIGHT: &str = "Tight fit";
/// Canonical fit badge label when a model exceeds available device RAM/VRAM (`L150.D.2`).
pub const FIT_BADGE_EXCEEDS_RAM: &str = "Exceeds RAM";
/// Bytes per MiB (`1024 * 1024`).
pub const BYTES_PER_MIB: u64 = 1_048_576;
/// Bytes per KiB (`1024`).
pub const BYTES_PER_KIB: u64 = 1_024;
/// KiB per MiB (`1024`).
pub const KIB_PER_MIB: u64 = 1_024;

/// Recommended preset alias for Class R resident GPU hardware (`>= 8 GiB VRAM` or `>= 12 GiB RAM`).
pub const PRESET_EDGE0_8B_Q4: &str = "edge0-8b-q4";
/// Recommended preset alias for Class S streaming GPU hardware (`6..12 GiB RAM` or `4..8 GiB VRAM`).
pub const PRESET_EDGE0_8B_STREAMING: &str = "edge0-8b-streaming";
/// Recommended compact preset alias for CPU-only hosts (`>= 4 GiB RAM`) and `4..6 GiB` GPUs.
pub const PRESET_QWEN35_4B: &str = flm_get::constants::SHORT_ALIAS_QWEN35_4B;
/// Recommended sub-1B preset alias for low-RAM (`< 4 GiB`) CPU-only and mobile hosts.
pub const PRESET_QWEN35_0_8B: &str = flm_get::constants::SHORT_ALIAS_QWEN35_0_8B;
/// Canonical Class R resident hardware tier identifier.
pub const HARDWARE_TIER_RESIDENT: &str = "class_r_resident";
/// Canonical Class S streaming hardware tier identifier.
pub const HARDWARE_TIER_STREAMING: &str = "class_s_streaming";
/// Canonical CPU-only / software-rasterizer hardware tier identifier.
pub const HARDWARE_TIER_CPU_ONLY: &str = "cpu_only";
/// Lowercase substring markers identifying software rasterizers or CPU-only compute adapters.
pub const SOFTWARE_OR_CPU_ADAPTER_MARKERS: [&str; 9] = [
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "softpipe",
    "software rasterizer",
    "microsoft basic render",
    "microsoft warp",
    "cpu simd",
    "integrated vulkan / cpu simd",
];
/// Exact lowercase word identifying the Windows D3D12 WARP software rasterizer.
pub(crate) const SOFTWARE_ADAPTER_WORD_WARP: &str = "warp";
/// Exact lowercase identifier for the host CPU compute device.
pub const ADAPTER_NAME_CPU_EXACT: &str = "cpu";
/// Discrete DRM Vulkan GPU label when sysfs reports VRAM without an active compute context.
pub const DISCRETE_DRM_GPU_LABEL: &str = "Discrete DRM Vulkan GPU";
/// Common checkpoint filenames probed in Training Studio header inspection.
pub const STUDIO_CANDIDATE_SAFETENSORS_FILES: [&str; 4] = [
    "model.safetensors",
    "teacher.safetensors",
    "adapter_model.safetensors",
    "teacher_topk_logits.distil.safetensors",
];
/// Safetensors file extension without leading dot.
pub const EXT_SAFETENSORS: &str = "safetensors";
/// Model configuration filename inside checkpoint directories.
pub const FILE_CONFIG_JSON: &str = "config.json";
/// Fallback accelerator label when no discrete GPU or NPU device name is found.
pub const DEFAULT_ACCELERATOR_NAME: &str = "Integrated Vulkan / CPU SIMD";
/// Fallback host CPU model label when `/proc/cpuinfo` does not expose a model string (`L150.E.2`).
pub const DEFAULT_CPU_MODEL: &str = "Host CPU";
/// Fallback available system RAM (MiB) when `/proc/meminfo` is unavailable.
pub const DEFAULT_FALLBACK_RAM_MIB: u64 = 16_384;
/// Fallback available VRAM (MiB) when no discrete GPU sysfs budget is exposed.
pub const DEFAULT_FALLBACK_VRAM_MIB: u64 = 8_192;

/// Environment variable gating physical-weights execution in `context_and_decode_integrity_test` (`L114.D.1`).
pub const ENV_TEST_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
/// UI snippet create key action string (`L84.A.8`).
pub const CONNECTION_SNIPPET_CREATE_KEY_ACTION: &str = "[+ Create API Key]";
/// UI snippet CLI instructions (`L84.A.8`).
pub const CONNECTION_SNIPPET_CLI_INSTRUCTION: &str = "No API key exists; run `[+ Create API Key]` in Settings or `flm serve --generate-api-key <client>` before connecting.";
/// Hint explaining how to remediate missing Vulkan compute ICD (`L84.A.8`).
pub const MISSING_VULKAN_REMEDIATION_HINT: &str = "No Vulkan 1.2+ compute ICD detected. Install Mesa RADV/ANV, NVIDIA Vulkan driver, or MoltenVK to enable GPU acceleration.";
/// Maximum short ASCII token byte length for BPE heuristic (`L114.D.1`).
pub const BPE_SHORT_ASCII_TOKEN_MAX_BYTES: usize = 8;
/// Estimated subword bytes per token for BPE heuristic (`L114.D.1`).
pub const BPE_SUBWORD_BYTES_PER_TOKEN: usize = 4;
/// Ceiling offset for BPE token estimation (`L114.D.1`).
pub const BPE_SUBWORD_CEIL_OFFSET: usize = BPE_SUBWORD_BYTES_PER_TOKEN - 1;
/// Diagnostics bytes per MiB.
pub const DIAGNOSTICS_BYTES_PER_MIB: u64 = 1_048_576;

/// Error returned when the embedded server is started without any named API key (`L84.A.8`).
pub const ERR_EMBEDDED_SERVER_REQUIRES_NAMED_KEY: &str = "embedded server requires at least one named API key (named_api_key_specs is empty); mint one with generate_named_api_key";
/// Error prefix when the mounted model's chat template style cannot be detected (`L84.E.1`).
pub const ERR_EMBEDDED_CHAT_TEMPLATE_UNDETECTED: &str = "embedded server cannot determine the mounted model's chat template style and refuses to serve with a guessed template";
/// Error prefix when the mounted model directory's metadata cannot be read (`L84.E.3`).
pub const ERR_EMBEDDED_MODEL_METADATA_UNREADABLE: &str =
    "embedded server cannot read the mounted model directory metadata";

/// Subdirectory name for workspace `.flm` directory.
pub const WORKSPACE_FLM_DIR: &str = ".flm";
/// Subdirectory name for workspace `.ferrislm` directory.
pub const WORKSPACE_FERRISLM_DIR: &str = ".ferrislm";
/// Subdirectory name for workspace `memory` directory.
pub const WORKSPACE_MEMORY_SUBDIR: &str = "memory";
/// Telegram channel identifier.
pub const CHANNEL_ID_TELEGRAM: &str = "telegram";
/// Slack channel identifier.
pub const CHANNEL_ID_SLACK: &str = "slack";
/// Discord channel identifier.
pub const CHANNEL_ID_DISCORD: &str = "discord";
/// Webhook chat channel identifier.
pub const CHANNEL_ID_WEBHOOK_CHAT: &str = "webhook_chat";
/// Estimated bytes per token for prompt context budgeting.
pub const BYTES_PER_ESTIMATED_TOKEN: usize = 4;
/// Hours per UTC day.
pub const HOURS_PER_UTC_DAY: u8 = 24;
/// Minutes per hour.
pub const MINUTES_PER_HOUR: u8 = 60;

/// Default connect timeout in seconds for Hugging Face Hub search on slow connections.
pub const DEFAULT_HUB_SEARCH_CONNECT_TIMEOUT_SECS: u64 = 15;
/// Default per-chunk / request timeout in milliseconds for Hugging Face Hub search on slow connections.
pub const DEFAULT_HUB_SEARCH_REQUEST_TIMEOUT_MS: u64 = 30_000;
/// Default maximum retries for Hugging Face Hub search on transient network errors.
pub const DEFAULT_HUB_SEARCH_MAX_RETRIES: usize = 3;
/// Default base retry backoff in milliseconds for Hugging Face Hub search.
pub const DEFAULT_HUB_SEARCH_RETRY_BACKOFF_MS: u64 = 500;
/// Canonical prefix for remote cloud catalogue model IDs.
pub const REMOTE_MODEL_PREFIX: &str = "cloud:";
/// Canonical prefix for on-device OS system model IDs.
pub const OS_SYSTEM_MODEL_PREFIX: &str = "os/";
/// Default peer status string returned for newly paired or configured cluster nodes (`L162.D.1`).
pub const DEFAULT_CLUSTER_PEER_STATUS: &str = "healthy";
/// Status string reported when a cluster peer is configured in `[placement].peers` but has not been live-probed yet.
pub const CONFIGURED_CLUSTER_PEER_STATUS: &str = "configured";
/// Path prefix for embedded MCP server routes (`L168.A.3`).
pub const PATH_MCP_PREFIX: &str = "/mcp";
/// HTTP header name for API key authentication (`L168.A.3`).
pub const HEADER_X_API_KEY: &str = "x-api-key";
/// HTTP header name for MCP token authentication (`L168.A.3`).
pub const HEADER_X_MCP_TOKEN: &str = "x-mcp-token";
/// HTTP Authorization Bearer scheme prefix (`L168.A.3`).
pub const BEARER_PREFIX: &str = "Bearer";
/// Relative file path storing the active Jujutsu repository subpath in `.jj`.
pub const ACTIVE_REPO_SUBPATH_FILE: &str = ".jj/active_repo_subpath";
/// Milliseconds per second conversion factor.
pub const MS_PER_SEC: f64 = 1000.0;
/// Maximum weight shard size (`4 GiB`) when estimating multi-shard `SafeTensors` layouts (`L165.F.1`).
pub const MAX_SAFETENSORS_SHARD_BYTES: u64 = 4 * 1_024 * 1_024 * 1_024;
/// Parameter threshold (`2.5B`) below or equal to which a model receives the `"fast"` (Fast/Compact) capability badge (`L165.F.1`).
pub const FAST_COMPACT_MAX_PARAMS: u64 = 2_500_000_000;
/// Disk size threshold (`2.0 GB`) below or equal to which a model receives the `"fast"` (Fast/Compact) capability badge (`L165.F.1`).
pub const FAST_COMPACT_MAX_DISK_BYTES: u64 = 2_000_000_000;
/// Default desktop/mobile host memory budget (`8 GiB`) used when `host_budget_bytes` is omitted.
pub const DEFAULT_STUDIO_HOST_BUDGET_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Default scratch disk budget (`32 GiB`) used when `scratch_disk_budget_bytes` is omitted.
pub const DEFAULT_STUDIO_SCRATCH_DISK_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// Default corpus rollout position count (`64,000`) used in studio scratch disk estimation.
pub const DEFAULT_STUDIO_ROLLOUT_POSITIONS: u64 = 64_000;

/// Default benchmark preset name for latency probing.
pub const DEFAULT_BENCHMARK_PRESET_NAME: &str = "Quick 16-Token Probe";
/// Default benchmark prompt tokens.
pub const DEFAULT_BENCHMARK_PROMPT_TOKENS: u32 = 32;
/// Default benchmark decode tokens.
pub const DEFAULT_BENCHMARK_DECODE_TOKENS: u32 = 16;
/// Default benchmark warmup tokens.
pub const DEFAULT_BENCHMARK_WARMUP_TOKENS: u32 = 4;
/// File name for optional on-device autorun benchmark configuration under `Documents/`.
pub const AUTORUN_BENCH_FILE_NAME: &str = "autorun_bench.json";
/// File name for on-device benchmark receipts output under `Documents/`.
pub const BENCHMARK_RECEIPTS_FILE_NAME: &str = "benchmark_receipts.json";
/// File name for live on-device benchmark progress output under `Documents/`.
pub const BENCHMARK_PROGRESS_FILE_NAME: &str = "benchmark_progress.json";

/// Maximum model layer count before software-emulated Vulkan (`llvmpipe`, `lavapipe`, `swiftshader`)
/// crosses over to native host SIMD CPU execution (`B.69`).
pub const SOFTWARE_VULKAN_MAX_LAYERS_BEFORE_CPU_CROSSOVER: usize = 8;

/// Canonical identifier for the `<1B` Hub size bucket (`L98.C.1`).
pub const BUCKET_ID_SUB_1B: &str = "sub_1b";
/// Canonical identifier for the `1B–3B` Hub size bucket (`L98.C.1`).
pub const BUCKET_ID_1B_3B: &str = "1b_3b";
/// Canonical identifier for the `3B–5B` Hub size bucket (`L98.C.1`).
pub const BUCKET_ID_3B_5B: &str = "3b_5b";
/// Canonical identifier for the `7B–10B` Hub size bucket (`L98.C.1`).
pub const BUCKET_ID_7B_10B: &str = "7b_10b";
/// Canonical identifier for the `10B–20B` Hub size bucket (`L98.C.1`).
pub const BUCKET_ID_10B_20B: &str = "10b_20b";
/// Canonical identifier for the `20B+` Hub size bucket (`L98.C.1`).
pub const BUCKET_ID_OVER_20B: &str = "over_20b";
/// Default architecture label when Hub repository metadata does not declare a normalized family.
pub const DEFAULT_ARCH_TRANSFORMER: &str = "transformer";
/// Display label for unknown parameter counts on Hub model summaries.
pub const UNKNOWN_PARAMS_LABEL: &str = "Unknown";

/// Fallback serialized empty `MdDocument` JSON AST (`L125.B.1`).
pub const EMPTY_DOCUMENT_JSON: &str = "{\"blocks\":[]}";
/// Fallback serialized empty JSON array (`L125.B.1`).
pub const EMPTY_ARRAY_JSON: &str = "[]";
/// Fallback serialized empty JSON object (`L125.B.1`).
pub const EMPTY_OBJECT_JSON: &str = "{}";
/// Fallback serialized empty `MathNode::Text` JSON AST (`L125.B.1`).
pub const EMPTY_MATH_NODE_JSON: &str = "{\"type\":\"Text\",\"text\":\"\",\"is_italic\":false,\"is_bold\":false,\"is_monospace\":false,\"token_kind\":\"Plain\"}";
/// Canonical fence language identifier for LaTeX math blocks (`L125.B.1`).
pub const MATH_CODE_LANGUAGE: &str = "math";
/// Opening XML tag emitted around streamed reasoning chunks (`L106.I.2`).
pub const OPEN_THINK_TAG: &str = "<think>";
/// Closing XML tag emitted around streamed reasoning chunks (`L106.I.2`).
pub const CLOSE_THINK_TAG: &str = "</think>";

/// Schema format version for the authenticated `flm-ffi` OS keystore vault (`[S-01]`).
pub const VAULT_SCHEMA_VERSION: u32 = 2;
/// Domain separation prefix for per-`wire_key` vault AEAD subkeys (`[S-01]`).
pub const VAULT_ENTRY_DOMAIN: &[u8] = b"flm-ffi-vault-entry-key-v2:";
/// Domain separation prefix for outer container AEAD encryption (`[S-01]`).
pub const VAULT_CONTAINER_DOMAIN: &[u8] = b"flm-ffi-vault-container-key-v2";
/// Context label for outer container AEAD subkey derivation (`[S-01]`).
pub const VAULT_CONTAINER_CONTEXT_LABEL: &[u8] = b"container";
/// Human-readable diagnostic label for the vault master keyfile (`[S-01]`).
pub const VAULT_KEYFILE_LABEL: &str = "vault master keyfile";
/// Human-readable diagnostic label for the vault container file (`[S-01]`).
pub const VAULT_CONTAINER_LABEL: &str = "vault container file";
/// Sidecar master-key filename suffix (`0o600` permissions) when no custom master key is provided (`[S-01]`).
pub const VAULT_KEYFILE_SUFFIX: &str = ".key";
/// Atomic temporary write filename suffix for `keystore_vault.enc` (`[S-01]`).
pub const VAULT_TEMP_SUFFIX: &str = ".tmp";
/// POSIX `0600` (`rw-------`) owner-only file permission mode for keystore vault files (`[S-01]`).
pub const VAULT_OWNER_READ_WRITE_MODE: u32 = 0o600;
/// Maximum allowed UTF-8 byte length for a vault `wire_key` identifier (`[S-01]`).
pub const MAX_VAULT_WIRE_KEY_BYTES: usize = 1_024;
/// Maximum allowed byte size (`16 MiB`) when reading an encrypted vault container file (`[S-01]`).
pub const MAX_VAULT_FILE_BYTES: u64 = 16 * 1_024 * 1_024;
/// Canonical `[routing].default` value targeting the local on-device backend.
pub const ROUTING_DEFAULT_LOCAL: &str = "local";

/// Minimum available VRAM (MiB) to recommend streamed `edge0-8b-streaming` on GPU hardware.
pub const STREAMING_8B_VRAM_THRESHOLD_MIB: u64 = 4_096;

/// Minimum available system RAM (MiB) to recommend streamed `edge0-8b-streaming` on GPU hardware (`6 GiB`).
pub const STREAMING_8B_RAM_THRESHOLD_MIB: u64 =
    flm_config::MIN_RAM_BYTES_LOCAL_MEDIUM_TIER.div_euclid(BYTES_PER_MIB);

/// Minimum available system RAM (MiB) to recommend compact `qwen3.5-4b` instead of `qwen3.5-0.8b` (`4 GiB`).
pub const COMPACT_4B_RAM_THRESHOLD_MIB: u64 =
    flm_config::MIN_RAM_BYTES_LOCAL_SMALL_TIER.div_euclid(BYTES_PER_MIB);

// Terminal FFI wire identifiers & sentinels (`crates/flm-ffi/src/api/terminal.rs`).
pub(crate) const EMPTY_STR: &str = "";
pub(crate) const TERM_KIND_CONTAINER: &str = "container";
pub(crate) const TERM_KIND_SANDBOX: &str = "sandbox";
pub(crate) const TERM_KIND_FULL_PTY: &str = "full_pty";
pub(crate) const TERM_VIRTUAL_WORKSPACE_CWD: &str = "/workspace";
pub(crate) const TERM_VIRTUAL_WORKSPACE_SLASH: &str = "/workspace/";
pub(crate) const TERM_ROOT_SLASH: &str = "/";
pub(crate) const TERM_TILDE: &str = "~";
pub(crate) const TERM_SIGINT_BYTE: &str = "\u{3}";
pub(crate) const TERM_EOF_BYTE: &str = "\u{4}";
pub(crate) const TERM_SESSION_SEP: char = '|';
pub(crate) const TERM_JSON_OPEN_BRACE: char = '{';
pub(crate) const TERM_KIND_VT100: &str = "vt100";
pub(crate) const TERM_KIND_PTY_VT100: &str = "pty_vt100";
pub(crate) const TERM_MODE_VT100: &str = "vt100";
pub(crate) const TERM_MODE_LIVE: &str = "live";
pub(crate) const TERM_VT100_CTRL_PREFIX: char = '\0';
pub(crate) const TERM_LIVE_VT100_CMD_LABEL: &str = "live_vt100_pty";
pub(crate) const TERM_STATUS_RUNNING: &str = "running";
pub(crate) const TERM_STATUS_CANCELLED: &str = "cancelled";
pub(crate) const TERM_LIVE_BLOCK_ID_BASE: u64 = 900_000;
