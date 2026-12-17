#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub mod backend;
pub mod browser_tools;
pub mod chat_store;
pub mod config_store;
pub mod download;
pub mod download_config;
pub mod error;
pub mod hf_hub;
pub mod manifest;
pub mod markdown_wasm;
pub mod memory_budget;
pub mod opfs_handle;
pub mod probe;
pub mod prompt_media;
pub mod protocol;
pub mod quota;
pub mod rpc;
pub mod source;
pub mod ssh_vault_wasm;
pub mod storage;
pub mod terminal;
pub mod verified_dir;
pub mod wasm_worker_entry;
pub mod worker;

pub use backend::{
    WebGenerationHandle, WebLocalBackend, WebStreamTokenParser, load_engine_from_opfs,
    load_engine_from_opfs_with_multiplexer,
};
pub use browser_tools::{
    MAX_BROWSER_PROMPT_ACTIVE_TOOLS, all_browser_agent_tool_specs,
    browser_agent_tool_specs_for_messages, browser_tool_config_alias, is_browser_tool_enabled,
};
pub use chat_store::{
    CHAT_STORE_SHARD_EXTENSION, CHAT_STORE_TEMP_SUFFIX, DEFAULT_WEB_CHAT_CONVS_DIR,
    DEFAULT_WEB_CHAT_STORE_LOCATION, DEFAULT_WEB_CHAT_STORE_PATH, LEGACY_WEB_CHAT_STORE_PATH,
    MAX_CONVERSATION_ID_LEN, OpfsChatStore, ValidatedConversationId, WEB_CHAT_STORE_SCHEMA_VERSION,
    WEB_CHAT_STORE_SHARDED_SCHEMA_VERSION, WORKER_EVENT_TRAJECTORY_WAKEUP_ENQUEUED,
    WebChatConversationShard, WebChatStoreIndex, WebChatStoreSnapshot, WebControlRequest,
    WebControlResponse, WebEngineDiagnostics, WebPersistedAttachmentRef, WebPersistedConversation,
    WebPersistedConversationSummary, WebPersistedInFlightTurn, WebPersistedNodeStatus,
    WebPersistedQueuedTurn, WebPersistedSessionState, WebPersistedToolCall, WebPersistedToolResult,
    WebPersistedToolTiming, WebPersistedTrajectoryNode, WebPersistedTurnStats,
    WebTrajectoryWakeupPumpResponse, dispatch_shared_chat_store_request,
    pump_shared_web_terminal_wakeups,
};
pub use config_store::{
    CONFIG_TEMP_SUFFIX, DEFAULT_CONFIG_LOCATION, DEFAULT_CONFIG_PATH, OpfsConfigStore,
    THEME_QUERY_PARAM,
};
pub use download::{
    BrowserDownloadBridge, DEFAULT_CHUNK_SIZE_BYTES, DEFAULT_MAX_RETRIES, DownloadConfig,
    DownloadManager, DownloadOptions, DownloadProgress, ROLLING_SHA256_CHUNK_BYTES,
    RangeRequestHeaders, RollingSha256Verifier, StorageBackend, StorageQuotaReport,
};
pub use download_config::{
    DEFAULT_CHUNK_IDLE_TIMEOUT_MS, DEFAULT_MAX_RETRY_DURATION_MS, DEFAULT_RETRY_BACKOFF_MS,
};
pub use error::{EngineComponent, Result, WebError};
pub use flm_stream::{
    DEFAULT_STAGING_RING_BUFFER_BYTES, ExternalMemoryStreamer, MappedGpuStagingRing,
    PreadBundleCacheStats, STAGING_RING_BUFFER_COUNT, StagingBatchMetrics, StagingRingMetrics,
    UploadTransferItem, WASM32_AVAIL_CACHE_DIVISOR, WASM32_MAX_BUNDLE_CACHE_BYTES,
    compute_bundle_cache_entries,
};
pub use hf_hub::{
    DEFAULT_HF_HUB_BASE_URL, DEFAULT_HF_REVISION, DownloadControlFlags, FetchHubTransport,
    HfHubBrowserClient, HfLfsInfo, HfModelApiInfo, HfRepoSpec, HfSiblingEntry, HubToken,
    OpfsPartProgressMeta, compute_retry_backoff_ms, compute_sha256_hex, format_range_header,
    is_retryable_http_status, parse_retry_after_ms, part_meta_opfs_key,
};
pub use manifest::{
    DEFAULT_8B_MODEL_ID, DEFAULT_8B_QUANT_SCHEME, DEFAULT_8B_TOTAL_BYTES,
    DEFAULT_MANIFEST_FILENAME, DEFAULT_TINY_MODEL_ID, DEFAULT_TINY_QUANT_SCHEME, ModelArtefact,
    ModelManifest, VerifiedFileRecord, VerifiedManifest, VerifiedManifestExt, resolve_manifest_url,
};
pub use memory_budget::{
    ANDROID_HIGH_RAM_TAB_CAP_BYTES, ANDROID_LOW_RAM_TAB_CAP_BYTES, ANDROID_MID_RAM_TAB_CAP_BYTES,
    BROWSER_LOAD_DEATH_BREADCRUMB_KEY, BROWSER_MAX_RECOVERABLE_LOAD_DEATHS, BrowserMemoryBudget,
    BrowserMemoryPolicy, BrowserPostCrashAction, BrowserTabCapExceeded, IOS_SAFARI_TAB_CAP_BYTES,
    LoadDeathBreadcrumb, MAX_STREAM_WINDOW_BYTES, active_browser_memory_policy,
    browser_memory_budget, browser_memory_budget_for_user_agent,
};
pub use opfs_handle::{
    OpfsSyncHandle, active_opfs_sync_handle_count, list_opfs_files_with_prefix, open_opfs_file,
    query_opfs_file_size,
};
#[cfg(not(target_arch = "wasm32"))]
pub use opfs_handle::{clear_mock_files, lock_mock_test, register_mock_file};
pub use probe::{
    BrowserModelVerdict, CapabilityProbe, ProbeOptions, REQUIRED_BINDING_BYTES_9B,
    REQUIRED_BINDING_BYTES_35B, REQUIRED_BINDING_BYTES_DEFAULT, REQUIRED_BUFFER_BYTES_9B,
    REQUIRED_BUFFER_BYTES_35B, REQUIRED_BUFFER_BYTES_DEFAULT, REQUIRED_STORAGE_BYTES_9B,
    REQUIRED_STORAGE_BYTES_35B, REQUIRED_STORAGE_BYTES_DEFAULT, WebGpuCapabilityStatus,
    default_required_binding_bytes, default_required_buffer_bytes, default_required_storage_bytes,
};
pub use protocol::{OpfsCachedModelEntry, WorkerRequest, WorkerResponse, WorkerToolCallItem};
pub use quota::{PersistenceStatus, QuotaCheckStatus, StorageQuotaInfo, StorageQuotaManager};
pub use rpc::{
    ConfigPatchWireValue, WorkerRpcDispatch, WorkerRpcRequest, parse_worker_rpc_request,
    worker_rpc_deserialize_pass_count,
};
pub use source::{
    BlobSliceReader, BlobSliceSource, MAX_BLOB_SLICE_SAFE_OFFSET_U64, OpfsByteSource, OpfsSource,
    ShardedOpfsSource,
};
pub use storage::{
    CHROMIUM_OPFS_HANDLE_BUDGET, DEFAULT_OPFS_HANDLE_BUDGET, EXPERT_BUNDLE_PACKED_FILENAME,
    MIN_OPFS_HANDLE_BUDGET, MOBILE_OPFS_HANDLE_BUDGET, OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES,
    OPFS_INGEST_STRIP_BYTES, OPFS_READ_CHUNK_ALIGNMENT_BYTES, OPFS_WRITE_QUANTUM_BYTES,
    OpfsHandleMultiplexer, OpfsIoPriority, OpfsMultiplexerStats, OpfsScopedHandleGuard,
    SAFARI_OPFS_HANDLE_BUDGET, StreamingBundleIngestor, classify_opfs_handle_budget,
    detect_platform_opfs_handle_budget, shared_worker_opfs_multiplexer,
};
pub use terminal::{
    DEFAULT_WEB_WORKSPACE_CWD, OPFS_WORKSPACE_URI_PREFIX, WEB_RPC_PARSE_DEEPLINK,
    WEB_RPC_PARSE_TURN_ROUTING_DIRECTIVE, WEB_RPC_RUN_SCRIPT, WEB_RPC_SLASH_COMMAND,
    WEB_RPC_TERMINAL_EXEC, WEB_RPC_TOOL_CALL, WEB_RPC_TOOL_CALL_RESULT, WEB_RPC_WORKSPACE_LIST_DIR,
    WEB_RPC_WORKSPACE_READ_FILE, WEB_RPC_WORKSPACE_ROOTS, WEB_RPC_WORKSPACE_WRITE_FILE,
    WebTerminalSession, available_web_terminal_engines, default_web_terminal_engine,
    dispatch_web_terminal_rpc, try_dispatch_web_terminal_rpc,
};
pub use verified_dir::VerifiedOpfsModelDir;
pub use wasm_worker_entry::{
    BrowserWorkerRuntime, dispatch_chat_store_rpc_json, dispatch_hub_search_rpc_json,
    flm_chat_store_dispatch_json, flm_classify_ascii_art, flm_compute_sha256_hex,
    flm_dispose_markdown_stream, flm_expand_inline_math_json, flm_extract_reader_markdown_json,
    flm_highlight_file_json, flm_hub_search_dispatch_json, flm_parse_latex_json,
    flm_parse_markdown_json, flm_parse_markdown_streaming_delta_json,
    flm_parse_markdown_streaming_json, flm_pump_shared_terminal_wakeups_json,
    flm_ssh_vault_dispatch_json, flm_terminal_dispatch_json, flm_tick_shared_terminal_timers,
    flm_worker_control_signal_json,
};
pub use worker::{WorkerHost, try_dispatch_worker_control_signal_json};
