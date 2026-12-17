#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
extern crate self as flm_chat;

pub mod commands;
pub mod domain_rpc;
pub mod names;
pub mod sdk;
pub mod storage;
pub mod turn;

#[cfg(not(target_arch = "wasm32"))]
pub use app::activity_controls;
#[cfg(not(target_arch = "wasm32"))]
pub use app::agent_subsystems;
/// Core chat application orchestrator, state management, and lifecycle façade.
pub mod app;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_device;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_mount;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_overview;
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub use app::app_quantize;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_queue;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_recovery;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_run;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_snapshot;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_supervise;
#[cfg(not(target_arch = "wasm32"))]
pub use app::app_vcs;
pub mod artifact;
pub use app::attention;
pub use storage::attachments;
/// Backend
/// backend module for chat backend routing
pub mod backend;
pub mod os_system_backend;
#[cfg(not(target_arch = "wasm32"))]
pub use app::background_service_budget;
#[cfg(not(target_arch = "wasm32"))]
pub use os_system_backend::build_os_system_catalogue_listing;
pub use os_system_backend::{
    ModelRuntimeDescriptor, OsSystemChatRequest, OsSystemInferenceBackend, OsSystemRuntimeHandler,
    OsSystemRuntimeStatus, SharedOsSystemRuntimeRegistry, global_os_system_runtime_registry,
};
pub mod catalogue;
#[cfg(not(target_arch = "wasm32"))]
pub use app::cold_start;
pub use storage::checkpoint;
pub mod composer;
pub use app::config_service;
pub use composer::*;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::crash_resume;
#[cfg(not(target_arch = "wasm32"))]
pub mod db_recovery;
/// Lock-poisoning recovery helpers for browser WebAssembly targets.
#[cfg(target_arch = "wasm32")]
pub mod db_recovery {
    /// Recovers the inner guard from a poisoned `Mutex` or `RwLock` on `wasm32`.
    pub fn recover_poisoned_lock<T>(poisoned: std::sync::PoisonError<T>) -> T {
        tracing::warn!("Mutex or RwLock poisoned on wasm32; recovering inner guard");
        poisoned.into_inner()
    }
}
pub use app::deeplink;
#[cfg(not(target_arch = "wasm32"))]
pub use db_recovery::{
    CarvedDatabasePayload, DatabaseRecoveryReport, DeepStorageRecoverySummary,
    FILE_TRAJECTORIES_RECOVERY_JOURNAL, FILE_TRAJECTORIES_REDB_BACKUP,
    REDB_CORRUPT_QUARANTINE_SUFFIX, carve_records_from_corrupt_bytes, merge_conversation_trees,
    recent_db_recovery_reports,
};
pub use ensemble::{
    EnsembleBranchSpec, EnsembleBranchState, EnsembleCoordinator, EnsembleResolutionOutcome,
    EnsembleTurnGroup,
};
pub use storage::encryption;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::durable_control;
pub use turn::{durable_deltas, ensemble};
pub mod error;
pub use storage::export;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::handoff_capsule;
pub use turn::{events, events_sse};
pub mod hex;
pub use storage::host_callback_store;
pub mod interaction;
#[cfg(not(target_arch = "wasm32"))]
pub use app::live_visibility;
#[cfg(not(target_arch = "wasm32"))]
pub use storage::ledger_store;
pub mod maintenance;
#[cfg(not(target_arch = "wasm32"))]
pub use app::mcp_http_transport;
#[cfg(not(target_arch = "wasm32"))]
pub use app::models;
pub use app::{model_card, notifications, overview, overview_details, ownership, presets, project};
#[cfg(not(target_arch = "wasm32"))]
pub use commands::advisor_cmd;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::batch_cmd;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::permissions_doctor;
pub use commands::plan_mode;
pub use model_card::{
    BoundChatMessage, Fitness, ModelBinding, ModelCard, ModelCardBackendKind, ModelGeometry,
    ModelMeasurements, RoleFitness, fork_branch_for_regenerate, parse_composer_model_pin,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ownership::spawn_managed;
pub use ownership::{
    AsyncTaskKind, OWNED_TASK_ID_PREFIX, OwnedTask, SUBPROCESS_TERM_GRACE, TaskOwnershipTree,
    reap_process_group_graceful, reap_process_group_handle, spawn_background_owned,
};
#[cfg(not(target_arch = "wasm32"))]
pub use storage::permission_store;
#[cfg(not(target_arch = "wasm32"))]
pub use storage::redb_decisions;
#[cfg(not(target_arch = "wasm32"))]
pub use storage::redb_store;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::radix_cache;
pub use turn::{goal_loop, live_phase, nerd_stats, prompt_history, queue, references};
pub mod remote_providers;
pub mod remote_transport;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::review;
pub use commands::rewind_modes as rewind;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::resume;
pub use turn::run;
#[cfg(not(target_arch = "wasm32"))]
pub mod scripts;
pub use app::studio_features;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::simplify;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::slash_btw_side;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::slash_commands;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::slash_commands_ext::encode_osc52_clipboard_sequence;
#[cfg(not(target_arch = "wasm32"))]
pub use commands::slash_outcome;
#[cfg(not(target_arch = "wasm32"))]
pub use speculative_prefill::{
    GATE_R_DISABLE_SPECULATIVE_PREFILL, SpeculativePrefillManager, SpeculativePrefillReceipt,
    SpeculativePrefillTask,
};
#[cfg(not(target_arch = "wasm32"))]
pub use storage::state_bundle;
#[cfg(not(target_arch = "wasm32"))]
pub use storage::storage_analyzer;
#[cfg(not(target_arch = "wasm32"))]
pub use storage::store_actor;
pub use storage::{search, store};
#[cfg(not(target_arch = "wasm32"))]
pub use storage_analyzer::{
    StorageBreakdownReport, StorageCleanupReceipt, StorageCleanupRequest, StorageItemEntry,
    StorageQueryFilter, StorageResourceCategory, StorageSortField,
};
#[cfg(not(target_arch = "wasm32"))]
pub use turn::speculative_prefill;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::step_scheduler;
#[cfg(all(not(target_arch = "wasm32"), feature = "local-inference"))]
pub use turn::tier_router;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::title_gen;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::turn_control;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::turn_exec;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::turn_finish;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::turn_prompt;
#[cfg(not(target_arch = "wasm32"))]
pub use turn::turn_tool_dispatch;
pub use turn::{
    progressive_disclosure, session_state, stats, trajectory_page, trajectory_view, tree, tree_nav,
};
pub mod types;
#[cfg(not(target_arch = "wasm32"))]
pub mod universal_mesh;
#[cfg(not(target_arch = "wasm32"))]
pub use app::terminal;
pub use app::vfs;
#[cfg(not(target_arch = "wasm32"))]
pub use app::workspace;
#[cfg(not(target_arch = "wasm32"))]
pub use app::{
    ChatApp, ChatConfig, RegeneratedTurn, SessionInteractionMode, StatsHandle, TurnStream,
};
#[cfg(not(target_arch = "wasm32"))]
pub use app_device::TurnDeviceEvaluation;
#[cfg(not(target_arch = "wasm32"))]
pub use app_queue::SubmitOrQueueOutcome;
#[cfg(not(target_arch = "wasm32"))]
pub use app_snapshot::{AppLedgerSnapshotBundle, AppStateSnapshot};
pub use artifact::{
    ArtifactDiff, ArtifactKind, ArtifactRecord, ArtifactStore, ArtifactVersion, DiffHunk, DiffKind,
    DiffLine, ParsedArtifactEnvelope, parse_artifact_envelopes,
};
pub use attachments::{
    AttachmentId, AttachmentStore, AttachmentStoreBackend, DEFAULT_MAX_ATTACHMENT_BYTES, GcReport,
    HostAttachmentCallbacks, HostCallbackAttachmentStore, HostStoredBlob, MediaMimeKind,
    OPFS_MEDIA_DB_URI_PREFIX, SharedMemoryAttachmentBackend, calculate_attachment_refcounts,
    compute_sha256, detect_mime,
};
pub use attention::{
    AttentionAlert, AttentionAlertKind, CliOscNotificationSink, DecisionAndAttentionHub,
    HostNotificationSink, InMemoryNotificationSink, OsNotificationPayload,
    REDACTED_COMPLETION_OS_BODY, REDACTED_COMPLETION_OS_TITLE, REDACTED_DECISION_OS_BODY,
    REDACTED_DECISION_OS_TITLE,
};
pub use backend::{
    BackendRouter, BackendTarget, BrowserFetchChunkSource, BrowserFetchTransport,
    DEFAULT_CHAT_COMPLETIONS_PATH, DEFAULT_REMOTE_CONTEXT_TOKENS, HttpClientTransport,
    HybridDelegationOutcome, HybridDelegationSpec, MockBackend, ParsedSseDelta, RemoteHttpBackend,
    RemoteHttpRequest, RemoteHttpResponse, ReqwestTransport, SSE_DATA_PREFIX, SSE_DONE_MARKER,
    SSE_EVENT_PREFIX, SseFrame, SseLineParser, execute_hybrid_delegated_turn,
    parse_sse_frame_delta,
};
#[cfg(not(target_arch = "wasm32"))]
pub use background_service_budget::{
    BackgroundMemoryLimitExceeded, BackgroundRamAllowanceExceeded, BackgroundServiceError,
    BackgroundSubagentFootprint, BackgroundSubagentRoute, BackgroundWorkerMetrics,
    BackgroundWorkloadClass, HEADLESS_WORKER_BASE_OVERHEAD_BYTES, HeadlessBackgroundWorker,
    HeadlessNoopBackend, LazyBackgroundBackend, MAX_PURE_BACKGROUND_PROCESS_ALLOC_BYTES,
    init_headless_background_worker, select_background_subagent_route,
};
#[cfg(not(target_arch = "wasm32"))]
pub use batch_cmd::{
    BatchExecutionOutcome, BatchExecutionPlan, BatchUnitReceipt, BatchWorkUnit,
    MAX_BATCH_WORK_UNITS, MAX_CONCURRENT_BATCH_SUBAGENTS, MIN_BATCH_WORK_UNITS,
    execute_batch_plan_in_worktrees,
};
pub use catalogue::{
    DEFAULT_MODEL_NAME, FILE_CONFIG_JSON, FILE_DOWNLOADING_MARKER, FILE_FAILED_MARKER,
    FILE_MODEL_SPEC, FILE_REPACKING_MARKER, MODEL_STATUS_DOWNLOADING, MODEL_STATUS_FAILED,
    MODEL_STATUS_READY, MODEL_STATUS_REPACKING, ModelCatalogue, ModelEntry, ModelStatus,
    calculate_dir_disk_usage,
};
#[cfg(not(target_arch = "wasm32"))]
pub use cold_start::{
    ColdStartExecutionSummary, PersistedVfsSnapshot, RuntimePersistenceState,
    VfsSnapshotCoordinator, execute_cold_start_recovery,
};
pub use commands::insights_recap::{
    FrictionHotspot, FrictionKind, MAX_ACTIVE_SESSION_LOOPS, MAX_LOOP_INTERVAL_SECS,
    MIN_LOOP_INTERVAL_SECS, RecapTailState, SESSION_LOOP_ID_PREFIX, SessionInsightsReport,
    SessionLoopRegistry, SessionLoopSpec, SessionRecap, ToolUsageStat, escape_html,
    parse_loop_interval,
};
#[cfg(not(target_arch = "wasm32"))]
pub use commands::verify_cmd;
pub use config_service::{ConfigService, DEFAULT_CONFIG_BROADCAST_CAPACITY};
#[cfg(not(target_arch = "wasm32"))]
pub use context_attachment::{
    AttachmentResolutionContext, ByteRange, ContextAttachment, LineRange, MAX_ATTACHMENT_BYTES,
    MAX_TURN_ATTACHMENT_BYTES, UserInput as ContextualUserInput, parse_cli_attach_spec,
    prepare_turn_request,
};
#[cfg(not(target_arch = "wasm32"))]
pub use crash_resume::{
    RADIX_KV_SNAPSHOT_PREFIX, checkpoint_in_flight_delta, compute_radix_kv_snapshot_id,
    derive_turn_rng_seed, encode_delta_token_ids, persist_before_turn_generation,
    resolve_checkpoint_stride, strip_resumed_prefix,
};
pub use deeplink::{
    DEEPLINK_HOST_CHAT, DEEPLINK_HOST_OPEN, DEEPLINK_HOST_PRESET, DeepLinkError,
    FLM_DEEPLINK_PREFIX, FLM_DEEPLINK_SCHEME, FlmDeepLink, MAX_DEEPLINK_PRESET_ID_CHARS,
    MAX_DEEPLINK_PROMPT_CHARS, MAX_DEEPLINK_URI_BYTES, parse_flm_deeplink,
};
pub use durable_deltas::{
    CHECKPOINT_STRIDE, CheckpointContext, CompactionSummary, GROUP_COMMIT_MAX_LATENCY,
    GROUP_COMMIT_MAX_LATENCY_MS, GROUP_COMMIT_TOKEN_THRESHOLD, GroupCommitBuffer, PushResult,
    compact_turn_deltas, materialize_tree_from_events,
};
pub use encryption::{
    ENCRYPTED_LINE_PREFIX, ENVELOPE_MAGIC, EncryptionCipher, HEADER_LEN_BYTES,
    KEY_DERIVATION_DOMAIN, KeyProvider, MAGIC_LEN_BYTES, MIN_ENVELOPE_LEN_BYTES, NONCE_LEN_BYTES,
    SALT_LEN_BYTES, STORAGE_KEY_BYTES, StaticKeyProvider, StorageKey, TAG_LEN_BYTES,
};
pub use error::ChatError;
pub use events::{
    ChatEvent, ChatEventRecord, DEFAULT_TELEMETRY_BACKEND_LABEL, EVENT_TYPE_DELTA,
    EVENT_TYPE_EVENT_LOSS, EVENT_TYPE_INFERENCE_TELEMETRY, EVENT_TYPE_LIVE_PHASE_CHANGED,
    EVENT_TYPE_OPERATION_PROGRESS, EVENT_TYPE_USER_QUESTION_REQUESTED, InferenceTelemetry,
    InferenceTelemetryEvent, OperationKind, OperationProgress, OperationStage,
    format_cli_compaction_box,
};
pub use export::{
    CursorRecovery, ImportedTrajectory, JsonlImportReport, SkippedLine, SkippedLineKind,
    TRAJECTORY_JSONL_EXTENSION, TRAJECTORY_JSONL_FORMAT, TRAJECTORY_JSONL_VERSION,
    TrajectorySidecar, export_to_jsonl, export_to_markdown, import_from_jsonl,
};
pub use flm_agent::{
    BackendCaps, ContentPart, Decision, DurableGenerationCheckpoint, ExecutionPath,
    GenerateRequest, InferenceBackend, MalformedIdError, Message, MessageMeta,
    ModelDefaultSampling, Permission, Policy, Role, Tool, ToolError, ToolRegistry, is_valid_id_str,
    mcp::{McpRpcDirection, McpRpcLogEntry},
};
pub use flm_config::{ConfigError, ConfigOverviewSnapshot, ConfigPatch, MemoryConfigStore};
pub use flm_tokenizer::{MediaKind, processor, vad};
pub use goal_loop::{
    ActiveGoalState, DEFAULT_MAX_GOAL_EVALUATION_TURNS, GoalCommand, GoalJudgeVerdict, GoalStatus,
    GoalTurnEndAction, GoalVerdictStatus, MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS,
    MAX_GOAL_CONDITION_CHARS, apply_goal_command, build_goal_judge_prompt,
    evaluate_goal_at_turn_end, parse_goal_command, parse_goal_judge_verdict,
};
#[cfg(not(target_arch = "wasm32"))]
pub use handoff_capsule::{
    ConversationHandoffCapsule, HANDOFF_CAPSULE_VERSION, HANDOFF_URI_PREFIX,
    merge_handoff_capsules, normalize_capsule,
};
pub use host_callback_store::{
    HostCallbackConversationStore, HostConversationCallbacks, SQLITE_WAL_PRAGMA_HEADER,
    SharedHostDatabase, TrajectoryDbState,
};
#[cfg(not(target_arch = "wasm32"))]
pub use ledger_store::{
    FILE_OPFS_LEDGER_JSON, KEY_APP_STATE_SNAPSHOT_CURRENT, KEY_DURABLE_LEDGER_CURRENT,
    OpfsIndexedDbLedgerStore, RedbDurableLedgerStore, TABLE_APP_STATE_SNAPSHOT, TABLE_ASYNC_TASKS,
    TABLE_DURABLE_LEDGER, TABLE_SCHEDULED_SCRIPTS, TABLE_SCHEDULED_TIMERS,
};
pub use live_phase::{LiveInferencePhase, LivePhaseSnapshot};
pub use maintenance::{
    DEFAULT_ZLIB_COMPRESSION_LEVEL, FLMZ_HEADER_LEN, FLMZ_MAGIC_HEADER,
    MAX_COMPRESSED_TOOL_PAYLOAD_BYTES, MAX_DECOMPRESSED_SNAPSHOT_BYTES,
    MIN_SNAPSHOT_COMPRESSION_BYTES, MaintenancePlan, MaintenanceReport,
    PRESERVED_RECENT_MESSAGES_ON_COMPRESS, TreeCompactionStats, build_maintenance_plan,
    compact_conversation_tree, compress_flmz, decompress_flmz_if_present, is_flmz_compressed,
    run_generic_store_maintenance, truncate_historical_payload,
};
pub use nerd_stats::{LayerTimingBreakdown, TurnNerdStats};
pub use notifications::{
    DEFAULT_NOTICE_DEDUP_WINDOW_MS, NoticePlacement, NoticeSeverity, NotificationCoordinator,
    NotifyUserArgs, NotifyUserTool, SystemBannerPriority, TOOL_NAME_NOTIFY_USER, UserNotice,
    UserNoticeBroker,
};
pub use overview::{
    ConversationLiveState, ConversationOverviewIndex, MAX_PREVIEW_CHARS, PendingDecisionKind,
    UnreadBadgeKind, truncate_preview,
};
pub use overview_details::{
    ConversationDetails, ConversationSubagentSummary, DEFAULT_SUBAGENT_MODEL,
    DEFAULT_SUBAGENT_ROLE, HISTORICAL_SUBAGENT_ID_PREFIX, SUBAGENT_STATUS_COMPLETED,
    SUBAGENT_STATUS_FAILED, collect_conversation_subagents,
};
#[cfg(not(target_arch = "wasm32"))]
pub use permission_store::{PermissionGrantStore, RedbPermissionGrantStore};
#[cfg(not(target_arch = "wasm32"))]
pub use permissions_doctor::{
    AllowlistMiningReport, DEFAULT_MIN_APPROVAL_REPETITIONS, DeepDoctorInput, DeepDoctorReport,
    HIGH_WASTE_SKILL_TOKENS, LastDeniedToolCall, MAX_HEALTHY_MCP_PING_MS,
    MAX_INSTRUCTION_FILE_BYTES, MAX_INSTRUCTION_FILE_LINES, PS_LOG_TAIL_LINES, PermissionProfile,
    PsTaskEntry, SAFE_READONLY_SHELL_PREFIXES, apply_permission_profile,
    execute_one_shot_approve_retry, is_safe_readonly_command, list_background_tasks_ps,
    mine_allowlist_from_approval_records, mine_fewer_permission_prompts_from_store,
    normalize_readonly_command_pattern, run_deep_doctor, stop_background_task,
};
pub use plan_mode::{
    CapabilitySet, PlanArtifact, PlanCommand, approve_plan, enforce_plan_mode_gate,
    parse_plan_command,
};
pub use presets::{Preset, PresetRegistry};
#[cfg(not(target_arch = "wasm32"))]
pub use project::FileProjectStore;
pub use project::{
    FILE_PROJECTS_JSON, InMemoryProjectStore, PinnedDoc, ProjectArtifact, ProjectId, ProjectStore,
    ProjectWorkspace,
};
pub use prompt_history::{PromptHistoryState, is_cursor_at_first_line, is_cursor_at_last_line};
pub use queue::{
    QUEUE_STATE_ACTIVE, QUEUE_STATE_PAUSED_APPROVAL, QUEUE_STATE_PAUSED_ERROR, QueueItemKind,
    QueueState, QueuedMessageItem, TurnQueueController,
};
#[cfg(not(target_arch = "wasm32"))]
pub use redb_decisions::{
    META_STORE_GENERATION_KEY, PendingDecisionRecord, PendingEscalationRecord,
    PendingPlanApprovalRecord, PendingQuestionRecord, TABLE_PENDING_DECISIONS,
    overlay_pending_decisions_on_summaries,
};
#[cfg(not(target_arch = "wasm32"))]
pub use redb_store::{FILE_TRAJECTORIES_REDB, RedbTrajectoryStore};
pub use references::{TrajectoryRefItem, TrajectoryRefKind};
#[cfg(not(target_arch = "wasm32"))]
pub use resume::{
    DegradationAction, InterruptedToolInfo, NON_IDEMPOTENT_TOOL_NOTICE, ResumePromptReason,
    ResumedTurn, ResumptionEvaluationContext, SessionStart, SessionStartPayload,
    detect_interrupted_tool, evaluate_degradation_ladder, is_kv_snapshot_restorable,
    make_session_start_payload, resume_in_flight_turns,
};
#[cfg(not(target_arch = "wasm32"))]
pub use review::{
    AppliedReviewFix, DEFAULT_SECURITY_REVIEW_BASE_REF, FindingSeverity, ModelDrivenReviewReport,
    ReviewCategory, ReviewCommandArgs, ReviewFinding, ReviewScope, SecurityFinding,
    SecurityReviewReport, SecurityVulnerabilityClass, apply_review_fixes_in_memory,
    apply_review_fixes_to_disk, extract_added_diff_lines, run_model_driven_review,
    run_security_review,
};
pub use rewind::{
    RewindMode, RewindOutcome, SummarizeDirection, ensure_pre_mutation_checkpoint, execute_rewind,
};
pub use run::{
    ModelRef, RunHandle, RunId, RunPriority, RunRegistry, RunSnapshot, RunSpec, RunStatus,
    SessionExecutionMode, SwarmActivitySummary,
};
pub use search::{
    ConversationSearchIndex, ConversationSearchResult, DEFAULT_SEARCH_LIMIT,
    DEFAULT_SEARCH_SNIPPET_RADIUS, HighlightOffset, MAX_SNIPPET_CHARS, MIN_TRIGRAM_LEN_CHARS,
    SNIPPET_ELLIPSIS, SearchDocument, create_bounded_snippet,
};
pub use session_state::{
    InFlightTurnRef, PendingAsyncToolHandle, PendingToolHandleStatus, RadixKvSnapshotId,
    SessionState,
};
#[cfg(not(target_arch = "wasm32"))]
pub use simplify::{
    SIMPLIFY_READONLY_CAPABILITIES, SIMPLIFY_SUBAGENT_COUNT, SimplifyAuditorRole,
    SimplifyExecutionReport, SimplifyHunk, SimplifySubagentReceipt, apply_simplify_hunks_in_memory,
    deduplicate_simplify_hunks, execute_four_subagent_simplify,
};
#[cfg(not(target_arch = "wasm32"))]
pub use slash_commands::SlashCommandOutcome;
#[cfg(not(target_arch = "wasm32"))]
pub use state_bundle::{
    ExportedAttachmentBlob, FLMSTATE_FORMAT_VERSION, FLMSTATE_MAGIC, FlmStateExportBundle,
    StateBundleManifest, StateExportOptions, StateImportPolicy, StateImportSummary,
    filter_tree_by_window, import_state_bundle_to_web_or_mobile_target,
    normalize_cross_device_path,
};
pub use stats::{AggregateStats, RollingStatsWindow, StatsTracker, TurnSample};
#[cfg(not(target_arch = "wasm32"))]
pub use step_scheduler::{
    LocalStepScheduler, StepExecutionPermit, StepScheduleRequest, TurnScheduleScope,
    VIRTUAL_WORK_SCALE, effective_step_priority, priority_weight_for,
    resolve_live_scheduling_config, resolve_step_concurrency_limit,
};
#[cfg(not(target_arch = "wasm32"))]
pub use store::FileConversationStore;
pub use store::{
    BookmarkEntry, ConversationStore, DEFAULT_TRAJECTORY_PAGE_SIZE, InMemoryConversationStore,
    InMemorySessionStore, MAX_INLINE_UI_PAYLOAD_BYTES, MessagePage, RunLifecycleState, StoreFuture,
    SubagentStateSnapshot, TrajectoryRepository, UI_PAYLOAD_TRUNCATED_MARKER, build_message_page,
};
pub use studio_features::{
    AdaptiveRoutingDecision, BATTERY_SAVER_STATUS_BADGE, BATTERY_SAVER_THRESHOLD_PERCENT,
    DeviceStatusPolicy, DeviceStatusSnapshot, FLM_INSPECTOR_JS, FLM_SANDBOX_SCHEME,
    InspectedDomElement, MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B, MobileDeviceBridge,
    ModelSwitchOutcome, PausedBackgroundLowRam, RecoveredRunEntry, SemanticDomInspection,
    StalledRecoveryReport, StalledRunRecoveryCoordinator, SubagentModelTier,
    SuspendedByOsBackground, ThermalStateLevel, ThermalThrottlePolicy, W3C_WEBVIEW_POLYFILL_JS,
    WebviewActResult, WebviewAction, WebviewAutomationBridge, WebviewLogEntry,
    export_single_file_html, resume_all_stalled, switch_conversation_model,
};
#[cfg(not(target_arch = "wasm32"))]
pub use terminal::{
    DEFAULT_TERMINAL_HUB_EVENT_CAPACITY, DEFAULT_WORKSPACE_TERMINAL_ID, LiveTerminalSessionBridge,
    MAX_TERMINAL_HISTORY, MAX_TERMINAL_SCROLLBACK_BYTES, PersistedTerminalSession,
    RESTARTED_SCROLLBACK_MARKER, SharedWorkspaceCwd, TABLE_TERMINAL_SESSIONS, TerminalChunk,
    TerminalId, TerminalKind, TerminalSessionHub, TerminalSessionInterruptor, UserTerminalSession,
    execute_agent_shell_in_shared_cwd, load_terminal_session_from_table,
    save_terminal_session_to_table,
};
#[cfg(not(target_arch = "wasm32"))]
pub use title_gen::{
    MAX_TITLE_CHARS, MAX_TITLE_WORDS, MIN_TITLE_WORDS, background_title_gen_allowed,
    build_title_prompt, execute_title_gen, sanitize_title, should_generate_title,
};
pub use trajectory_page::{
    CHARS_PER_TOKEN_ESTIMATE, TrajectoryMessage, TrajectoryPage, build_trajectory_page,
    estimate_content_tokens, find_trajectory_message,
};
pub use trajectory_view::{
    COLLAPSE_TOOL_STEPS_THRESHOLD, HumanPromptAnchor, MAX_PROMPT_ANCHOR_SNIPPET_CHARS,
    TrajectoryDigest, TrajectoryStepSummary, compute_turn_trajectory_digest, format_prompts_table,
    list_human_prompt_anchors,
};
pub use tree::{ConversationTree, DEFAULT_CONVERSATION_TITLE, ForkCowMetrics, MessageNode};
#[cfg(not(target_arch = "wasm32"))]
pub use turn::context_attachment;
#[cfg(not(target_arch = "wasm32"))]
pub use turn_control::{
    CancelInitiator, CancellationScope, PausedToolCallSnapshot, SteerMode, TurnControl,
};
#[cfg(not(target_arch = "wasm32"))]
pub use turn_exec::TurnTerminationPoint;
pub use types::{
    ApprovalDecision, ApprovalId, AttachmentRef, BranchId, ConversationId, ConversationSummary,
    DEFAULT_BRANCH_ID, EventId, ExportFormat, FinishReason, INITIAL_ROOT_BRANCH_ID,
    InputProvenance, LineCommentAnchor, MessageId, PRESET_NAME_ASSISTANT, Page, PresetId,
    StatsFrame, ThinkingMode, TokenCount, ToolCallId, ToolCallTiming, ToolName,
    TurnExecutionStatus, TurnId, TurnStats, Usage, UserInput, current_timestamp_millis,
    current_timestamp_millis_i64, current_timestamp_secs, measure_attachment_tokens,
};
#[cfg(not(target_arch = "wasm32"))]
pub use verify_cmd::{
    VERIFY_SKILLS_REL_DIR, VerifyExecutionReceipt, VerifyProbeSpec, VerifyRecipe,
    execute_verify_recipe, persist_verify_skill_recipe,
};
pub use vfs::{
    ANDROID_SANDBOX_HOST, BufferEntry, BufferKey, BufferMap, DEFAULT_SANDBOX_CSP,
    HtmlInjectionOptions, OBSERVER_TELEMETRY_SHIM_JS, RamAssetStore, SANDBOX_URI_SCHEME,
    ServedAsset, TOUCH_ACTION_CSS, VIEWPORT_META_TAG, VfsConfig, VfsError, detect_mime_type,
    inject_mobile_viewport, inject_telemetry_shim, inject_touch_action_css, parse_sandbox_uri,
    prepare_sandboxed_html, serve_asset,
};
