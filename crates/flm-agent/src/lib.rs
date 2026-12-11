#![doc = include_str!("../README.md")]
#![recursion_limit = "256"]

extern crate self as flm_agent;

pub mod parsing;
pub mod sdk;
pub mod security;
pub mod storage;
pub mod subagents;

pub use subagents::activity_snapshot;
/// Execution loop, step phases, yield handlers, and budget monitoring.
pub mod agent_loop;
pub use subagents::async_lifecycle_fuzzer;
/// Inference backend interfaces, token generation handles, and execution paths.
pub mod backend;
pub use security::broker;
pub use storage::bookmarks;
/// Model capability descriptors, modalities, and negotiation.
pub mod capabilities;
/// Centralized tool catalog snapshot, introspection, and observer traits.
pub mod catalog;
pub use catalog::{
    CatalogAwareTool, McpToolCatalogEntry, ToolCatalogSnapshot, ToolGroup, ToolGroupSummary,
};
/// Unified configuration schema and re-exports from `flm_config`.
pub mod config;
/// Context budget planning, estimation, and compaction.
pub mod context;
pub use security::hardening;
pub use storage::goal_persistence;
pub use subagents::{delivery_guard, execution_control};
/// Hooks module
pub mod hooks;
/// Extended HTTP, Agent, and structured JSON hook runners (`Claude Code` parity).
pub mod hooks_extended;
pub use security::host_capabilities;
pub mod ios_appstore_policy;
pub use inbox::inbox_compaction;
pub use sandbox as workspace_context;
pub use security::sandbox;
/// Message data structures, content parts, and role taxonomy.
pub mod message;
pub use model_roster::{
    LIST_MODELS_TOOL_DESCRIPTION, ListModelsArgs, ListModelsTool, MAX_MODEL_ROSTER_ROWS,
    ModelRosterRow, RosterModelResidency, RosterModelSizeClass, RosterSpeedMeasurement,
    RosterWorkerFitness, RoutingReason, TOOL_NAME_LIST_MODELS, render_model_roster_zone,
};
pub use prompts::{model_roster, skill_categories};
/// Constants, identifier strings, and configuration defaults.
pub mod names;
pub use inbox::notification_bridge;
/// Recallable tool observations: bounded provenance-preserving store plus the `read_observation` tool.
pub mod observation;
#[cfg(not(target_arch = "wasm32"))]
pub use ownership::spawn_managed;
pub use ownership::{
    AsyncTaskKind as OwnedTaskKind, OWNED_TASK_ID_PREFIX, OwnedTask, SUBPROCESS_TERM_GRACE,
    TaskOwnershipTree, reap_process_group_graceful, reap_process_group_handle,
    spawn_background_owned,
};
pub use parsing::parser;
pub use security::{permission, policy};
pub use storage::ownership;
pub mod post_edit_hook;
pub use prompts::profile;
pub use subagents::process_group;
/// Canonical prompt construction and chat message mapping.
pub mod prompts;
pub use parsing::grammar_automaton;
pub use prompts as prompt;
pub use prompts::prompt_zones;
pub use security::quarantine;
pub use storage::provenance;
/// Dynamic tool registry and specification provider.
pub mod registry;
mod registry_builtins;
pub mod rust_diagnostics;
pub use inbox::subscription_engine;
pub use parsing::{schema_validator, stream};
pub use security::taint;
pub use subagents::subagent_fork;
/// Durable background task execution and checkpointing.
pub mod task;
pub use storage::task_lease;
/// 4-Engine Terminal execution subsystem and command block framing (`L92.A.1`, `L92.A.2`).
pub mod terminal;
/// Tool trait, function tools, and error definitions.
pub mod tool;
pub mod tool_outcome;
pub use prompts::tool_prompts;
pub use tool_outcome::{
    CancelActor, CancelledToolEnvelope, DEFAULT_TOOL_STREAM_CAPACITY, MAX_POST_CANCEL_STEPS,
    MAX_TOOL_STREAM_BUFFER_BYTES, MAX_TOOL_STREAM_FRAME_BYTES, MAX_TOOL_STREAM_RETAINED_EVENTS,
    SurrogateHostBindings, TOOL_STREAM_FLUSH_MS, ToolCtx, ToolOutcome, ToolStreamEvent,
    ToolStreamGovernor, Visibility, current_tool_ctx, next_stream_timestamp_ms, with_tool_ctx,
};
pub use tool_prompts::{
    FORBIDDEN_RUST_TYPE_JARGON, MAX_TOOL_DESCRIPTION_TOKENS, MAX_TOOL_DESCRIPTION_WORDS,
    estimate_tool_description_tokens,
};
/// Built-in agent tools (clock, calculator, random, http, shell, webview).
pub mod tools;
/// Golden transcript test fixtures and replay harnesses.
pub mod transcript;
/// Domain identifiers, token counts, and strongly typed wrappers.
pub mod types;

pub use agent_loop::{
    ASST_STEP_ID_PREFIX, AgentBudgets, AgentLoop, AgentLoopEvent, AgentOutcome, AgentPhase,
    AgentStats, ApprovalFuture, ApprovalProvider, AutoApprover, AutoDenier, BudgetKind,
    CheckpointFuture, CheckpointSink, DEFAULT_GENERATION_TEMPERATURE, DEFAULT_GENERATION_TOP_P,
    DEFAULT_MAX_STEPS, DEFAULT_MAX_TOOL_CALLS, DEFAULT_TOKEN_BUDGET, DEFAULT_WALL_CLOCK_TIMEOUT,
    FinishReason, FnApprovalProvider, FnYieldHandler, LoopDetector, MAX_IDENTICAL_TOOL_CALLS,
    NoopYieldHandler, SYSTEM_MESSAGE_ID, StepControl, TOOL_STEP_ID_PREFIX, TaskStoreCheckpointSink,
    ToolCallSignature, YieldHandler, Yielded, canonical_json, compute_tool_call_hash,
};
pub use backend::{
    BackendCaps, ExecutionPath, GENERATION_CONFIG_JSON_FILENAME, GenerateFuture, GenerateRequest,
    GenerateResult, GenerationHandle, InferenceBackend, ModelDefaultSampling, NextEventFuture,
    TokenEvent, ToolChoice,
};
pub use bookmarks::*;
pub use broker::{
    ApprovalRequest, AuditingPermissionBroker, AutoApproveBroker, AutoDenyBroker,
    BrokerApprovalAdapter, BrokerApprovalFuture, ChannelPermissionBroker, FnPermissionBroker,
    PendingApproval, PermissionAuditEntry, PermissionBroker,
};
pub use capabilities::{
    BackendId, CapabilityBadge, CapabilityError, CostModel, GrammarSupport, ModalitySet,
    ModelCapabilities, ModelRef, ReasoningSupport, SessionReuseSupport, ToolCallingStyle,
    ToolWireFormat, negotiate_capabilities, validate_context, validate_modality,
};
pub use config::{
    AgentConfig, ApprovalGrantScope, ConfigError, DEFAULT_APP_LOCAL_ROOT,
    DEFAULT_CONFIG_RELATIVE_PATH, DEFAULT_SCHEMA_VERSION, ExecutionConfig,
    FilesystemAllowlistConfig, FilesystemConfig, FilesystemDenylistConfig, FlmConfig,
    NetworkConfig, RunPriority, SandboxConfig, SessionExecutionMode, ShellConfig, expand_tilde,
    match_command_pattern,
};
pub use context::{
    ALL_COMPACTION_MODE_DESCRIPTORS, BackendTokenCounter, CharTokenEstimator,
    CompactionModeDescriptor, CompactionPolicyConfig, CompactionRequest, CompactionStageMode,
    ContextBudgetBreakdown, ContextBudgetConfig, ContextCategoryKind, ContextCompactedEvent,
    ContextError, ContextInspectorReport, ContextItemTokenUsage, ContextPlanner,
    ContextSegmentSlice, ContextTurnTokenUsage, ContextVisualization,
    DEFAULT_AUTO_COMPACT_TRIGGER_PCT, DEFAULT_CONTEXT_BAR_WIDTH, DEFAULT_PRESERVED_RECENT_TURNS,
    MAX_RECENT_TERMINAL_ACTIVITY_TOKENS, MAX_TERMINAL_DIGEST_TOKENS, MAX_TOOL_RESULT_PREVIEW_CHARS,
    MIN_ELIDED_TOOL_RESULT_BYTES, OnDemandCompactionOptions, TokenCounter,
    estimate_content_part_tokens, estimate_message_tokens, estimate_messages_tokens,
    estimate_tool_spec_tokens, estimate_tool_specs_tokens,
    inject_recent_terminal_activity_into_messages, parse_compact_command_args,
    render_recent_terminal_activity_digest,
};
pub use delivery_guard::{
    AsyncExecutionContext, CancellationReason, DEFAULT_EXECUTION_CONTEXT_RUN_ID, DeliveredReceipt,
    TerminalDeliveryGuard, TerminalOutcome, build_terminal_inbox_message,
};
pub use execution_control::{
    DEFAULT_RESOURCE_SLACK_BYTES, DEFAULT_RESOURCE_SLACK_FRACTION, ExecutionControlHandle,
    ExecutionState, JobResourceCapViolation, JobResourceKind, JobResourceLimits,
};
pub use hardening::{
    HardenedToolOutput, REASON_POLICY_DENIED, REASON_USER_AUTH_REQUIRED,
    TRUNCATION_MARKER_EXTRA_CAPACITY, TRUNCATION_MARKER_PREFIX, TRUNCATION_MARKER_SUFFIX,
    UNTRUSTED_QUARANTINE_CLOSE_TAG, UNTRUSTED_QUARANTINE_OPEN_TAG, decode_xml_text,
    escape_xml_attr, escape_xml_body, escape_xml_text, estimate_expected_idle,
    execute_batch_hardened, execute_single_hardened, format_tool_error, format_tool_response,
    format_tool_result_value, has_injection_delimiters, is_quarantined,
    neutralize_chatml_delimiters, prevalidate_tool_args, quarantine_untrusted_tool_output,
    sanitize_project_instructions, truncate_tool_result,
};
pub use hooks::{
    CommandHookSpec, GoalCriterion, GoalEvaluation, GoalSpec, GoalTurnEndHook, HookEngine,
    HookEvent, HookExecutionRecord, HookHandler, HookOutcome, HookSource, PromptHook,
    PromptHookEvaluator, SessionStart, SessionStartPayload,
};
pub use hooks_extended::{
    AgentHookEvaluator, AgentHookSpec, DEFAULT_AGENT_HOOK_MAX_STEPS,
    DEFAULT_HTTP_HOOK_TIMEOUT_SECS, HttpHookEnvelope, HttpHookSpec, MAX_HTTP_HOOK_RESPONSE_BYTES,
    StructuredHookStdout, hook_event_from_config_name, interpolate_allowed_header_env,
    parse_hook_timeout_spec, parse_structured_hook_output, register_hooks_from_config,
};
pub use host_capabilities::{CapabilitySet, TargetFamily, TargetPlatformMask};
pub use inbox_compaction::{
    BoundedInboxBatch, CoalescedSubscriptionEnvelope, CompactedInboxItem,
    INLINE_ENVELOPE_BODY_BYTES, InboxPriorityTier, MAX_INBOX_EVENT_ENVELOPE_BYTES,
    MAX_TURN_INBOX_BATCH_BYTES, OverflowDigest, TRUNCATED_HEAD_PREVIEW_BYTES,
    TRUNCATED_TAIL_PREVIEW_BYTES, TaskTerminalEnvelope, classify_message_handle,
    compact_and_bound_inbox_records,
};
pub use mcp::{
    DEFAULT_MCP_LOG_CAPACITY, MUTATING_TOKENS, McpClientManager, McpError, McpJsonRpcToolsResponse,
    McpRpcDirection, McpRpcLogEntry, McpServerAdapter, McpServerTransport, McpToolAccessMode,
    McpToolAnnotations, McpToolSpec, McpToolsListResult, READ_ONLY_VERBS, infer_access_mode,
    infer_access_mode_with_annotations,
};
pub use message::{AssistantRaw, ContentPart, Message, MessageMeta, Role};
pub use names::{DEFAULT_TRAJECTORY_DB_FILENAME, *};
pub use observation::{
    ObservationError, ObservationMatch, ObservationRef, ObservationStore, ObservationStoreConfig,
    ReadObservationArgs, ReadObservationPayload, ReadObservationResult, ReadObservationTool,
    RecalledSearch, RecalledWindow, StoredObservation, parse_elided_marker_ref,
    render_tool_result_elided_marker, search_observation, window_observation,
};
pub use parser::{
    CorpusEntry, ExpectedToolCall, FunctionNameMap, HarmonyParser, ParsedToolCall, ParserDialect,
    StreamEvent, StreamingSpecParser, StreamingToolParser, TAG_THINK_END, TAG_THINK_START,
    TAG_TOOL_CALL_END, TAG_TOOL_CALL_START, TAG_TOOL_RESPONSE_END, TAG_TOOL_RESPONSE_START,
    TemplateDiffAnalyzer, ThinkingFsmState, ToolCallDelta, ToolCallParserSpec, all_corpora,
    coalesce_stream_events, corpus_for_dialect, parse_tool_calls, parse_tool_calls_with_offset,
    parse_tool_calls_with_spec, parse_with_spec, repair_json, standard_corpora, verify_all_corpora,
    verify_dialect_corpus,
};
pub use parsing::commands;
pub use permission::{
    ALL_PERMISSIONS, DEFAULT_SUBAGENT_PERMISSIONS, PERM_CONFIG_WRITE_STR, PERM_DANGEROUS_STR,
    PERM_NETWORK_STR, PERM_PURE_STR, PERM_READ_LOCAL_STR, PERM_WRITE_LOCAL_STR, Permission,
};
pub use policy::{
    AGENT_LOCKED_KEYS, ConversationGrants, DECISION_APPROVE_STR, DECISION_ASK_USER_STR,
    DECISION_DENY_STR, Decision, PLAN_ARTIFACT_EXTENSION, PLAN_ARTIFACTS_DIR_PREFIX,
    PLAN_ARTIFACTS_SUBPATH_MARKER, PermissionGrantDecision, PermissionGrantRecord,
    PermissionGrantScope, Policy, PolicyError, is_agent_locked_key, is_plan_artifact_mutation_tool,
    is_plan_artifact_path,
};
pub use profile::{
    AgentProfile, AssembledAgent, EffectiveCapabilities, FsAvailability, HostCapabilities,
    NetworkAvailability, PlatformProfile, ProfileError, ShellAvailability, WebViewAvailability,
    mobile_bundle_has_no_shell_tool,
};
pub use prompt::{
    BOOL_FALSE_STR, BOOL_TRUE_STR, SystemPrompt, THINK_CLOSE_TAG, THINK_OPEN_TAG,
    TOOL_CALL_ARGS_SEPARATOR, TOOL_CALL_PREFIX, TOOL_CALL_SUFFIX, TOOL_RESPONSE_IS_ERROR_SEPARATOR,
    TOOL_RESPONSE_OUTPUT_SEPARATOR, TOOL_RESPONSE_PREFIX, TOOL_RESPONSE_SUFFIX,
    map_agent_messages_to_chat, render_agent_prompt, render_full_chat_prompt,
    render_tool_specs_description, strip_inline_think_blocks, to_tokenizer_tool_spec,
    to_tokenizer_tool_specs,
};
pub use provenance::{Provenance, TurnTaint};
pub use registry::{FALLBACK_WORKSPACE_DIR_NAME, RegistryError, ToolCallRequest, ToolRegistry};
pub use sandbox::{
    BoxVfs, HostFsVfs, InMemoryBoxVfs, RelativePathBuf, SandboxEscape, SharedWorkspaceContext,
    VfsDirEntry, WorkspaceContext, WorkspaceRoot, render_project_context,
};
pub use security::auto_classifier::{
    AutoClassifierFuture, AutoModeAssessment, AutoModeAuditRecord, AutoModeClassifier,
    AutoModeEnvironmentPolicy, AutoModePermissionBroker, AutoModeRiskCategory, AutoModeVerdict,
    DEFAULT_ALLOWED_COMMAND_PREFIXES, DEFAULT_CLASSIFIER_MAX_TOKENS, DEFAULT_CLASSIFIER_TIMEOUT,
    DEFAULT_DENIED_COMMAND_PATTERNS, DEFAULT_PROTECTED_PATHS, DEFAULT_TRUSTED_DOMAINS,
    DeterministicAutoClassifier, LlmAutoModeClassifier, MAX_CLASSIFIER_RESPONSE_BYTES,
    MAX_CONFIDENCE_PCT,
};
pub use skills::{
    ConsentRecord, HIGH_TOKEN_SKILL_THRESHOLD, LoadedSkillEntry, MAX_SKILL_CATALOG_CONTEXT_RATIO,
    SkillCatalogInjectionResult, SkillDoctorDiagnostic, SkillLoader, SkillMetadata, SkillSource,
    compute_skill_sha256_hex,
};
pub use storage::{durable, durable_ledger};
#[cfg(not(target_arch = "wasm32"))]
pub use task::FileTaskStore;
pub use task::{
    MemTaskStore, TaskCheckpoint, TaskError, TaskId, TaskKind, TaskRecord, TaskRecovery,
    TaskStatus, TaskStore, TaskStoreFuture, current_timestamp_secs,
};
pub use task_lease::{
    DEFAULT_TASK_LEASE_DURATION_MS, DEFAULT_TASK_MAX_WALL_CLOCK_MS,
    MAX_SUPERVISOR_CHECKIN_DIGEST_BYTES, RunScopeGuard, SupervisorCheckInDigest, TaskLease,
    TimerKind, clamp_park_timeout_budget, clamp_task_summary_row,
};
pub use terminal::{
    CommandBlockId, DEFAULT_TERMINAL_SESSION_ID, DiagnosticSlice, TerminalBlockId,
    TerminalBlockStatus, TerminalCommandBlock, TerminalControlSignal, TerminalExecutionOrigin,
    TerminalExecutionSink, TerminalSendInputOutcome, TerminalTracebackSlicer, UserTerminalSession,
};
pub use tool::{
    AsyncFunctionTool, AsyncHandler, DEFAULT_TOOL_TIMEOUT, ExecutionAffinity, FunctionTool,
    MAX_PARALLEL_TOOL_CALLS, MAX_TOOL_CALLS_PER_TURN, TOOL_ARGS_MAX_BYTES, TOOL_ERR_CANCELLED,
    TOOL_ERR_DENIED_IN_PLAN_MODE, TOOL_ERR_EXECUTION_FAILED, TOOL_ERR_INTERNAL,
    TOOL_ERR_INVALID_ARGS, TOOL_ERR_NOT_FOUND, TOOL_ERR_PERMISSION_DENIED, TOOL_ERR_TIMEOUT,
    TOOL_ERR_TOO_LARGE, TOOL_ERR_UNAVAILABLE, TOOL_ERR_UNKNOWN_TOOL, TOOL_RESULT_MAX_BYTES, Tool,
    ToolError, ToolErrorResponse, ToolFuture, ToolSpec, compact_tool_specs_for_local,
};
#[cfg(test)]
pub use tools::SampleDeviceBridge;
#[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
pub use tools::shell_sandbox::{
    DEFAULT_EGRESS_ALLOWED_PORTS, DEFAULT_EGRESS_HTTP_PORT, DEFAULT_EGRESS_HTTPS_PORT,
    DEFAULT_HEADER_READ_TIMEOUT, DEFAULT_NO_PROXY_VALUE, DEFAULT_UPSTREAM_CONNECT_TIMEOUT,
    ENV_ALL_PROXY, ENV_HTTP_PROXY, ENV_HTTP_PROXY_LOWER, ENV_HTTPS_PROXY, ENV_HTTPS_PROXY_LOWER,
    ENV_NO_PROXY, MAX_PROXY_REQUEST_HEAD_BYTES, SandboxEgressError, SandboxEgressMetrics,
    SandboxEgressPolicy, SandboxEgressProxyHandle, domain_matches_pattern,
};
pub use tools::{
    ANDROID_RESULT_OK, AiIntentEnvelope, AiIntentKind, AiIntentReplyArgs, AiIntentReplyResult,
    AiIntentReplyTool, AndroidBroadcastSubscribeArgs, AndroidBroadcastSubscribeResult,
    AndroidBroadcastSubscribeTool, AndroidDeliveryMode, AndroidIntentArgs, AndroidIntentTool,
    ApiKey, AskQuestionArgs, AskQuestionTool, BATTERY_SAVER_STATUS_BADGE,
    BATTERY_SAVER_THRESHOLD_PERCENT, Batch, BatchArgs, BatchExecutionMode, BatchItemOutcome,
    BatchParams, BatchResult, BatchTool, BatchToolCallSpec, BatteryTool, BroadcastEventRecord,
    CONFIG_STATUS_APPLIED, CalculatorTool, CalendarEventDto, CalendarQueryRequest, Clock,
    ClockTool, ConfigChangePreview, ConfigGetArgs, ConfigGetResult, ConfigGetTool, ConfigHandle,
    ConfigSetArgs, ConfigSetResult, ConfigSetTool, ConfigToolError, ContactDto, ContactEntryDto,
    ContactsCreateTool, ContactsSearchRequest, ConversationHistoryIndex, ConversationSearchTool,
    ConversationTurnRecord, CreateCalendarEventRequest, CronSchedule,
    DEFAULT_BROADCAST_DEBOUNCE_MS, DEFAULT_INTENT_AWAIT_TIMEOUT_MS, DEFAULT_NOTICE_DEDUP_WINDOW_MS,
    DEFAULT_PLAN_SESSION_ID, DEFAULT_SEARCH_RESULT_LIMIT, DEFAULT_TERMINAL_READ_LAST_N_BLOCKS,
    DEFAULT_TODO_SESSION_ID, DEFAULT_WIKIPEDIA_LANG, DeviceBridgeError, DeviceInfoDto,
    DeviceInfoResult, DeviceInfoTool, DeviceLocationDto, DevicePowerSource, DeviceStatusDto,
    DeviceStatusPolicy, DeviceStatusTool, DiffHunk, DiffHunkLine, DiffLineKind,
    EnsembleInspectionContext, ExecuteInTerminalTool, ExternalIntentKind, ExternalIntentSpec,
    FileDiffPayload, FileReadTool, FileViewPayload, FileWriteTool, FsReadTool, FsSandbox,
    FsWriteTool, HealthQueryRequest, HealthSummaryDto, HostDeviceBridge, HttpMethod,
    HttpRequestArgs, HttpRequestBody, HttpRequestResult, HttpRequestTool, HttpRequestTransport,
    ImageSourceSpec, InspectSiblingBranchArgs, InspectSiblingBranchResult,
    InspectSiblingBranchTool, InspectSiblingMode, IntentCompletionPayload, IntentDispatchOutcome,
    IntentExecutionResult, IntentExtraValue, IosLiveActivityArgs, IosLiveActivityOperation,
    IosLiveActivityStateDto, IosLiveActivityTool, IosShortcutArgs, IosShortcutTool, ListDirTool,
    MAX_BUFFERED_BROADCAST_EVENTS, MAX_SEARCH_RESULT_LIMIT, MAX_TERMINAL_READ_LAST_N_BLOCKS,
    MODEL_ID_EDGE0_8B, MODEL_ID_EDGE0_35B, ManageTasksTool, MediaOcrTool, MemoryGetTool,
    MemoryPutTool, MemorySearchTool, MemoryStore, MemoryValue, MobileEventsPollArgs,
    MobileEventsPollResult, MobileEventsPollTool, MobileIntentRuntimeHandle, MockSearchProvider,
    ModelRoutingDecision, MotionActivityState, NetworkConnectivityType, NoticePlacement,
    NoticeSeverity, NotifyUserArgs, NotifyUserTool, OCR_ENGINE_APPLE_VISION_ANE,
    OCR_ENGINE_GOOGLE_MLKIT_NPU, OcrBoundingBox, OcrExtractionResult, OcrTextBlock,
    OsNotificationRecord, PLAN_ARTIFACTS_RELATIVE_DIR, PLAN_ENTER_DESCRIPTION,
    PLAN_EXIT_DESCRIPTION, ParkedTurn, PathSandbox, PendingContactCreate, PerQuestionAnswer,
    PlanEnterArgs, PlanEnterResult, PlanEnterTool, PlanExitArgs, PlanExitResult, PlanExitTool,
    PlanModeSessionState, QuestionOptionSpec, QuestionSpec, RECOMMENDED_OPTION_PREFIX,
    RamBudgetClass, RandomTool, ReadTerminalTool, ResolvedIntentHandlerDto, ResponseFormat,
    SandboxViolation, ScheduleTool, ScheduleToolArgs, SearchFuture, SearchResult,
    SendTerminalInputTool, SettledHandleResult, SharedPlanModeState, SharedTerminalSinkHandle,
    SharedTodoStore, ShellCommandPayload, SiblingAttributedFile, SiblingBranchRecord,
    SpawnSubagentArgs, SpawnSubagentTool, StorageRecoveryAction, StorageRecoveryArgs,
    StorageRecoveryCallback, StorageRecoveryOutput, StorageRecoveryTool, SubagentModelTier,
    SubagentTreeNode, SubagentTreePayload, SyncedHostDeviceState, SystemBannerPriority,
    SystemClock, SystemHostDeviceBridge, TODOREAD_DESCRIPTION, TODOWRITE_DESCRIPTION,
    TOOL_NAME_AI_INTENT_REPLY, TOOL_NAME_ANDROID_BROADCAST_SUBSCRIBE, TOOL_NAME_ANDROID_INTENT,
    TOOL_NAME_ASK_QUESTION, TOOL_NAME_BATCH, TOOL_NAME_CALENDAR_CREATE, TOOL_NAME_CALENDAR_QUERY,
    TOOL_NAME_CONFIG_GET, TOOL_NAME_CONFIG_SET, TOOL_NAME_CONTACTS_CREATE,
    TOOL_NAME_CONTACTS_SEARCH, TOOL_NAME_DEVICE_INFO, TOOL_NAME_DEVICE_LOCATION,
    TOOL_NAME_DEVICE_STATUS, TOOL_NAME_EXTERNAL_INTENT, TOOL_NAME_HEALTH_SUMMARY,
    TOOL_NAME_HTTP_REQUEST, TOOL_NAME_INSPECT_SIBLING_BRANCH, TOOL_NAME_IOS_LIVE_ACTIVITY,
    TOOL_NAME_IOS_SHORTCUT, TOOL_NAME_MANAGE_TASKS, TOOL_NAME_MEDIA_OCR,
    TOOL_NAME_MOBILE_EVENTS_POLL, TOOL_NAME_NOTIFY_USER, TOOL_NAME_PLAN_ENTER, TOOL_NAME_PLAN_EXIT,
    TOOL_NAME_SCHEDULE, TOOL_NAME_SPAWN_SUBAGENT, TOOL_NAME_STORAGE_RECOVERY, TOOL_NAME_TODOREAD,
    TOOL_NAME_TODOWRITE, TOOL_NAME_WIKIPEDIA, TerminalBlockSummary, TerminalExecArgs,
    TerminalExecResult, TerminalExecTool, TerminalReadArgs, TerminalReadResult, TerminalReadTool,
    TerminalSendInputArgs, TerminalSendInputTool, ThermalState, TimerWheelService, TodoItem,
    TodoListSummary, TodoPriority, TodoReadArgs, TodoReadTool, TodoStatus, TodoWriteArgs,
    TodoWriteTool, ToolVisualizationPayload, UnconfiguredDeviceBridge, UserNotice,
    UserNoticeBroker, UserQuestionAnswer, UserQuestionBroker, UserQuestionRequested, VirtualClock,
    WIKIPEDIA_API_USER_AGENT, WaitForArgs, WaitForOutcome, WebSearchProvider, WebSearchTool,
    WikipediaAction, WikipediaArgs, WikipediaHttpTransport, WikipediaResult, WikipediaSearchHit,
    WikipediaSectionItem, WikipediaTool, compute_config_change_preview, execute_batch_specs,
    execute_tool_call_batch, execute_wait_for, format_config_value_preview,
    format_plan_artifact_relative_path, get_config_value, key_value_to_patch,
    register_host_device_tools, resolve_api_key_from_env, should_auto_enable_tts,
    validate_android_intent_args, validate_search_query,
};
#[cfg(not(target_arch = "wasm32"))]
pub use tools::{
    ARG_OUTPUT_FILENAME, ARG_RAW, ARG_SAVE_TO_WORKSPACE, DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_FALLBACK_CONTENT_TYPE, DEFAULT_HTTP_PORT, DEFAULT_HTTP_TIMEOUT, DEFAULT_HTTPS_PORT,
    DEFAULT_MAX_FETCH_BYTES, DEFAULT_MAX_REDIRECTS, DEFAULT_READ_TIMEOUT,
    DEFAULT_SEARCH_HTTP_TIMEOUT, DEFAULT_WGET_MAX_BYTES, HostAllowlist, HttpFetchTool,
    HttpSearchProvider, MAX_FETCH_BYTES_LIMIT, MAX_HEADER_BYTES, MAX_WGET_BYTES_LIMIT,
    MIME_APP_JAVASCRIPT, MIME_APP_JSON, MIME_APP_X_JAVASCRIPT, MIME_APP_XHTML_XML, MIME_APP_XML,
    MIME_TEXT_PREFIX, ParsedUrl, ReaderModeExtractor, ReaderModeResult, TOOL_NAME_WEB_FETCH,
    TOOL_NAME_WGET, WebFetchArgs, WebFetchResult, WebFetchTool, is_allowed_content_type,
    is_rfc1918_ipv4, is_ssrf_blocked_hostname, is_ssrf_blocked_ip, is_ssrf_blocked_ip_ext,
    is_ssrf_blocked_ip_with_options, is_ssrf_blocked_ipv4, is_ssrf_blocked_ipv6,
    parse_alternative_ipv4, parse_ip_or_numeric_host, parse_raw_headers, resolve_redirect_url,
};
#[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
pub use tools::{DEFAULT_SHELL_TIMEOUT, MAX_SHELL_TIMEOUT, ShellTool};
pub use transcript::{
    DirectiveKind, FinishedEventDto, MockScriptBackend, NormalizedEventDto, ScriptDirective,
    TranscriptHarness, normalize_event_to_json, normalize_outcome_to_json,
};
pub use types::{
    ApprovalId, BranchId, ConfigFingerprint, ConversationId, MalformedIdError, MessageId,
    ModelFingerprintParams, SessionId, TOOL_NAME_MAX_LEN, TOOL_NAME_MIN_LEN, TokenCount,
    ToolCallId, ToolName, ToolNameError, TurnId, is_valid_id_str, is_valid_tool_name,
};
pub mod inbox;
pub use inbox::{inbox_sources, log_ring, mailbox};
pub mod mcp;
pub use activity_snapshot::{
    AgentActivitySnapshot, ArcSwap, GoalSummary, OpenQuestionSummary, ParkedTurnSummary,
    PendingIntentSummary, SubagentRunSummary, TimerSummary,
};
pub use commands::{
    ALL_MEMORY_SUBCOMMAND_DESCRIPTORS, ALL_MEMORY_SUBCOMMANDS, ALL_SLASH_COMMAND_DESCRIPTORS,
    ALL_SLASH_COMMAND_NAMES, ALL_THINKING_MODE_DESCRIPTORS, ALL_THINKING_SUBCOMMANDS,
    AdvisorCommand, DEFAULT_MEMORY_NOTE_BODY, DEFAULT_MEMORY_NOTE_KEY, MEMORY_BOOKMARK_SOURCE,
    MEMORY_SUBCMD_ADD, MEMORY_SUBCMD_CLEAR, MEMORY_SUBCMD_CONDENSE, MEMORY_SUBCMD_LIST,
    MEMORY_SUBCMD_OFF, MEMORY_SUBCMD_ON, MEMORY_SUBCMD_REMOVE, MEMORY_SUBCMD_SEARCH,
    MEMORY_TOPIC_NAMESPACE_PREFIX, MemorySubcommand, MemorySubcommandDescriptor,
    RuntimeSlashCommandDescriptor, SlashCommand, SlashCommandDescriptor, SlashCommandError,
    SlashCommandSource, SlashCommandSurface, SlashThinkingMode, ThinkingModeDescriptor,
};
pub use durable::{
    ASYNC_HANDLE_SCHEMA_PATTERN, AsyncHandle, AsyncTaskId, AsyncTaskKind, AsyncTaskRecoveryAction,
    ColdStartRecoveryReport, CompactId, DurableAsyncTaskRecord, DurableAsyncTaskState,
    DurableGenerationCheckpoint, DurableInboxEntry, DurableInboxPayload, DurableMsgId,
    DurableOrchestrator, DurableTimerRecord, DurableTimerState, HandleError, INTENT_ID_PREFIX,
    InboxDeliveryState, IntentId, QUESTION_ID_PREFIX, QuestionId, SUBAGENT_ID_PREFIX,
    SUBSCRIPTION_ID_PREFIX, SubagentRunId, SubscriptionId, TASK_ID_PREFIX, TIMER_ID_PREFIX,
    TimerCancelCondition, TimerId, ToolIdempotencyClass,
};
pub use durable_ledger::{
    DurableLedgerSnapshot, DurableLedgerStore, DurableOpenQuestionRecord,
    DurablePendingIntentRecord, DurableSubscriptionRecord,
};
pub use execution_control::{probe_pid_tree_rss_bytes, probe_process_rss_bytes};
pub use goal_persistence::{DurableGoalLedger, GoalJudgeVerdict, PersistedGoalRecord};
pub use inbox::{
    AgentInbox, AgentInboxMessage, AsyncToolRuntime, DEFAULT_ASYNC_UPGRADE_THRESHOLD_MS,
    IdleAwaitingInbox, ToolCallOutcome,
};
pub use llm_tool::{
    SURROGATE_TOKEN_PREFIX, SURROGATE_TOKEN_SUFFIX, SurrogateHandle, SurrogateVault, ToolProvenance,
};
pub use llm_tool_macros::{llm_prompt, llm_resource, llm_tool};
pub use log_ring::{
    ALARM_SINGLE_LINE_MAX_CHARS, AtomicParkState, DEFAULT_PROGRESS_ALARM_INTERVAL,
    InboxActivitySnapshot, LOG_RING_BUFFER_CAPACITY_BYTES, LogRingBuffer, MAX_INBOX_QUEUE_DEPTH,
    PENDING_ASYNC_PREVIEW_MAX_CHARS, RunInboxSlot, RunParkState, append_to_active_task_log_ring,
    with_active_task_log_ring,
};
pub use mailbox::{
    AgentDirectoryEntry, AgentMailboxHub, AgentMessagePriority, AgentMessageTarget,
    AgentQueuedMessage, DEFAULT_TOOL_OUTPUT_CAP_BYTES, IntrospectedTrajectoryRecord,
    IntrospectedTurnSlice, ListAgentsArgs, ListAgentsTool, MIN_TOOL_OUTPUT_CAP_BYTES,
    SendAgentMessageArgs, SendAgentMessageTool, SteerMode, ToolOutputBudgetGuard,
    TruncatedToolOutput,
};
pub use notification_bridge::{
    HostNotificationBridge, MethodChannelNotificationBridge, NOTIFICATION_METHOD_CHANNEL_NAME,
    NotificationPermissionError, OsDeliveryStatus, OsNotificationPlatform, OsNotificationReceipt,
};
pub use process_group::{
    DEFAULT_PROCESS_GROUP_GRACE, PlatformProcessTerminationStrategy, ProcessGroupGuard,
    ProcessGroupHandle,
};
pub use prompt_zones::RadixKvCache;
pub use prompts::skills;
pub use sdk::{
    Agent, AgentBehavior, AgentBuilder, AgentConfigBuilder, AgentHandle, AgentId, AgyBridge,
    AgyBridgeBuilder, AskUserHandler, AsyncAskUserHandler, AvailableTool, BackendLogLevel,
    BudgetConfig, BuiltinTools, CapabilitiesConfig, CapabilitiesConfigBuilder, ChatResponseHandle,
    ChatResult, CompactionConfig, ComputeDevicePreference, Content, ContentPrimitive,
    ConversationMessage, CustomBackendSpec, Document, EmbeddedAgent, FailoverBackend, GeminiConfig,
    GenerationConfig, HookCallback, HookEntry, HookPoint, HookResult, HookSet, Hooks, HubModelSpec,
    Image, InlineSkill, IntoAgentTools, JsonSchema, LocalModelSpec, McpServer, McpSseServer,
    McpStdioServer, McpStreamableHttpServer, MessageRole, ModelBackendLoader, ModelConfig,
    ModelEntry, ModelSpec, OnCompactionContext, OnInteractionContext, OnSessionEndContext,
    OnSessionStartContext, OnToolErrorContext, PolicyDecision, PolicyRule, PolicySet,
    PostToolCallContext, PostTurnContext, PreToolCallContext, PreToolCallDecideContext,
    PreTurnContext, RemoteModelSpec, RemoteProtocol, ResponseEvent, RunCommandConfig,
    RuntimeConfig, SdkAgentConfig, SdkRemoteBackend, ServiceTier, SessionContext,
    SessionContinuationMode, Step, StopArgs, StopDecision, StopHookResult, StopReason, StreamChunk,
    SubagentConfig, SubagentSkillsConfig, SystemInstructionSection, SystemInstructions,
    ThinkingLevel, ToolErrorContext, ToolExecutionTraceLog, ToolSource, TriggerConfig,
    TriggerEntry, TriggerSet, UsageMetadata, Video, WorkflowProgress, ask_user,
    confirm_run_command, discover_healthy_local_proxy, env_var, load_dotenv, prelude,
    register_model_backend_loader, registered_model_backend_loader,
    resolve_model_spec_with_fallbacks, resolve_single_model_spec, safe_defaults,
};
pub use subagent::{
    CancellationToken, ReportToParentArgs, ReportToParentTool, SubagentCompletedEvent,
    SubagentOutcomeStatus, SubagentSupervisor, TOOL_NAME_REPORT_TO_PARENT,
};
pub use subagents::{subagent, supervision};
pub use subscription_engine::{
    COALESCE_WINDOW_MS, EventSubscriptionEngine, EventSubscriptionRecord, QueuedTriggerOccurrence,
    SubscriptionEngine, SubscriptionRegistration,
};
pub use supervision::{
    AttachMode, ContextForkMode, ResultContract, RunBudget, RunState, SubagentSpec, SuspendReason,
};
pub use terminal::ProcessGroupRegistry;
pub use tools::{
    AdvisorConsultationTracker, ChatTurnAdvisorGuard, ConsultAdvisor, ConsultAdvisorArgs,
    ConsultAdvisorOutcome, ConsultAdvisorParams, ConsultAdvisorTool,
    DEFAULT_ADVISOR_MAX_COMPLETION_TOKENS, DEFAULT_ADVISOR_MAX_PROMPT_TOKENS,
    MAX_ADVISOR_CONSULTATIONS_PER_TURN, PythonTool, PythonToolArgs, PythonToolCallTrace,
    PythonToolResult, TOOL_NAME_CONSULT_ADVISOR, TOOL_NAME_PYTHON, current_advisor_turn_scope,
    schedule::{
        LifecycleTransition, MonotonicInstant, ScheduledPayload, ScheduledTimerRecord,
        ScheduledWorkspaceScriptRequest, TaskSummary, TimerWheelDriver,
    },
    with_advisor_turn_scope,
};
