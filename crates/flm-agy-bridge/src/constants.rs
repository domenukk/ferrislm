//! Named constants for `flm-agy-bridge` configuration, hooks, policy evaluation, and streaming.

/// Default bounded capacity for per-turn `agy-bridge` streaming channels.
pub(crate) const DEFAULT_STREAM_CHANNEL_BUFFER: usize = 256;

/// Ceiling applied when clamping 64-bit token budgets to `u32`.
pub(crate) const MAX_TOKEN_BUDGET_CEILING: u32 = 1_000_000;

/// Minimum allowed timer trigger interval in seconds.
pub(crate) const MIN_TRIGGER_INTERVAL_SECS: u64 = 1;

/// 1-based offset added to `flm-agent`'s 0-based turn index for `agy-bridge` turn hooks.
pub(crate) const ONE_BASED_TURN_OFFSET: u32 = 1;

/// Unknown HTTP status code for non-HTTP stream errors.
pub(crate) const HTTP_STATUS_UNKNOWN: u16 = 0;

/// Conversation file extension used by `flm-agent` `save_dir` persistence.
pub(crate) const CONVERSATION_FILE_EXTENSION: &str = "json";

/// Character separating a conversation identifier from its file extension.
pub(crate) const EXTENSION_DOT_SEPARATOR: char = '.';

/// Separator between environment variable keys and values in `env` wrapper arguments.
pub(crate) const ENV_KV_SEPARATOR: char = '=';

/// ASCII underscore byte allowed in POSIX environment variable names.
pub(crate) const ASCII_UNDERSCORE: u8 = b'_';

/// Fallback conversation trajectory identifier when none is bound.
pub(crate) const DEFAULT_TRAJECTORY_ID: &str = "flm_trajectory";

/// Prefix for step identifiers emitted over `agy-bridge` step streams.
pub(crate) const STEP_ID_SEPARATOR: &str = ":";

/// Preallocated decimal digit capacity for `u32` step indices (`4294967295` = 10 digits).
pub(crate) const STEP_INDEX_DECIMAL_CAPACITY: usize = 10;

/// Opening XML tag prefix indicating an embedded tool call in assistant history text.
pub(crate) const TOOL_CALL_TAG_PREFIX: &str = "<tool_call>";

/// Conversation history role string emitted for tool observation messages.
pub(crate) const HISTORY_ROLE_TOOL: &str = "tool";

/// Hook registration name for session-start bridging.
pub(crate) const HOOK_NAME_SESSION_START: &str = "flm_agy_bridge_on_session_start";

/// Hook registration name for session-end bridging.
pub(crate) const HOOK_NAME_SESSION_END: &str = "flm_agy_bridge_on_session_end";

/// Hook registration name for pre-turn bridging.
pub(crate) const HOOK_NAME_PRE_TURN: &str = "flm_agy_bridge_pre_turn";

/// Hook registration name for post-turn bridging.
pub(crate) const HOOK_NAME_POST_TURN: &str = "flm_agy_bridge_post_turn";

/// Hook registration name for tool-input transformation bridging.
pub(crate) const HOOK_NAME_TRANSFORM_TOOL_INPUT: &str = "flm_agy_bridge_transform_tool_input";

/// Hook registration name for policy + pre-tool-call decision bridging.
pub(crate) const HOOK_NAME_PRE_TOOL_DECIDE: &str = "flm_agy_bridge_pre_tool_call_decide";

/// Hook registration name for post-tool-call bridging and `finish_on_tools` termination.
pub(crate) const HOOK_NAME_POST_TOOL_CALL: &str = "flm_agy_bridge_post_tool_call";

/// Hook registration name for tool-error bridging.
pub(crate) const HOOK_NAME_ON_TOOL_ERROR: &str = "flm_agy_bridge_on_tool_error";

/// Hook registration name for context-compaction bridging.
pub(crate) const HOOK_NAME_ON_COMPACTION: &str = "flm_agy_bridge_on_compaction";

/// Hook registration name for user-interaction bridging.
pub(crate) const HOOK_NAME_ON_INTERACTION: &str = "flm_agy_bridge_on_interaction";

/// Hook registration name for stop/continuation bridging.
pub(crate) const HOOK_NAME_STOP: &str = "flm_agy_bridge_stop";

/// Denial message prefix when a `PolicyRule` denies a tool call.
pub(crate) const POLICY_DENIED_PREFIX: &str = "tool denied by policy rule: ";

/// Denial message prefix when `PolicyRule::AskUser` is rejected by `AskUserHandler`.
pub(crate) const POLICY_CONFIRM_REJECTED_PREFIX: &str =
    "tool confirmation rejected by AskUserHandler: ";

/// Denial message prefix when `PolicyRule::AskUser` has no registered `AskUserHandler`.
pub(crate) const POLICY_MISSING_HANDLER_PREFIX: &str =
    "tool requires AskUserHandler confirmation, but no handler is registered: ";

/// Denial reason returned when an `on_interaction` hook cancels a user interaction.
pub(crate) const INTERACTION_CANCELLED_REASON: &str =
    "interaction cancelled by on_interaction hook";

/// Error message when `SessionContinuationMode::Resume` cannot find the saved trajectory file.
pub(crate) const ERR_RESUME_MISSING_FILE_PREFIX: &str =
    "cannot resume non-existent conversation trajectory: ";

/// Error message when `SessionContinuationMode::CreateOnly` finds an existing trajectory file.
pub(crate) const ERR_CREATE_ONLY_EXISTS_PREFIX: &str =
    "conversation trajectory already exists under CreateOnly mode: ";

/// Error message when `SessionContinuationMode::Resume` is requested without `conversation_id`.
pub(crate) const ERR_RESUME_MISSING_ID: &str =
    "SessionContinuationMode::Resume requires conversation_id to be set";

/// Lock-poisoned diagnostic message for the runtime agent registry.
pub(crate) const ERR_AGENTS_LOCK_POISONED: &str = "FlmRuntime agents RwLock poisoned";

/// Prefix for binary document fallback descriptions when bytes are not UTF-8 text.
pub(crate) const BINARY_DOC_PREFIX: &str = "[Document: ";

/// Middle separator for binary document byte-length descriptions.
pub(crate) const BINARY_DOC_BYTES_LABEL: &str = ", bytes=";

/// Closing bracket for bracketed media descriptions.
pub(crate) const BRACKET_CLOSE: &str = "]";

/// Separator between media description and payload preview.
pub(crate) const MEDIA_DESCRIPTION_SEP: &str = " — ";

/// Shell `env` wrapper command used by `agy_bridge::McpStdioServer`.
pub(crate) const MCP_ENV_WRAPPER_CMD: &str = "env";

/// Default flag for `CompactionConfig::use_model_reported_token_count`.
pub(crate) const DEFAULT_USE_MODEL_REPORTED_TOKENS: bool = true;

/// Shared empty static string slice.
pub(crate) const EMPTY_STR: &str = "";
