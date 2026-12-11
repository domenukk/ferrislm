#![forbid(unsafe_code)]
//! Context planning, token budgeting, and multi-stage history compaction.
//!
//! Provides token budget equations, rolling summarisation, degradation of old tool results,
//! and turn eviction with full non-silent visibility via [`ContextCompactedEvent`].

pub mod budget;
pub mod estimator;
pub mod events;
pub mod inspector;
pub mod planner;
pub mod summary_xml;
pub mod visualizer;

pub use budget::{
    ALL_COMPACTION_MODE_DESCRIPTORS, CompactionModeDescriptor, CompactionPolicyConfig,
    CompactionStageMode, ContextBudgetBreakdown, ContextBudgetConfig, ContextError,
    ContextInspectorReport, ContextItemTokenUsage, ContextTurnTokenUsage,
    DEFAULT_AUTO_COMPACT_TRIGGER_PCT, OnDemandCompactionOptions,
};
pub use estimator::{
    BackendTokenCounter, CharTokenEstimator, TokenCounter, estimate_content_part_tokens,
    estimate_message_tokens, estimate_messages_tokens, estimate_tool_spec_tokens,
    estimate_tool_specs_tokens,
};
pub use events::ContextCompactedEvent;
pub use inspector::ContextInspectionInput;
pub use planner::{
    CompactionRequest, ContextPlanner, DEFAULT_PRESERVED_RECENT_TURNS, FLAG_COMPACT_COMPACTOR,
    FLAG_COMPACT_FOCUS, FLAG_COMPACT_MODEL, MAX_RECENT_TERMINAL_ACTIVITY_TOKENS,
    MAX_TERMINAL_DIGEST_TOKENS, MAX_TOOL_RESULT_PREVIEW_CHARS, MIN_ELIDED_TOOL_RESULT_BYTES,
    PreservedFileOp, PreservedWorkspaceFile, ROLE_PREVIOUS_SUMMARY,
    inject_recent_terminal_activity_into_messages, parse_compact_command_args,
    render_recent_terminal_activity_digest,
};
pub use visualizer::{
    ContextCategoryKind, ContextSegmentSlice, ContextVisualization, DEFAULT_CONTEXT_BAR_WIDTH,
};
