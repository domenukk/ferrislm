#![forbid(unsafe_code)]
//! Identifier type mirrors for external structs from `flm-chat` and `flm-agent`.

pub use flm_chat::types::{
    ApprovalId, BranchId, ConversationId, MessageId, Page, PresetId, RunId, ToolCallId, ToolName,
    TurnId,
};

/// Mirror of [`TurnId`].
#[flutter_rust_bridge::frb(mirror(TurnId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _TurnId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`RunId`].
#[flutter_rust_bridge::frb(mirror(RunId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _RunId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`ConversationId`].
#[flutter_rust_bridge::frb(mirror(ConversationId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ConversationId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`MessageId`].
#[flutter_rust_bridge::frb(mirror(MessageId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _MessageId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`ToolCallId`].
#[flutter_rust_bridge::frb(mirror(ToolCallId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ToolCallId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`ApprovalId`].
#[flutter_rust_bridge::frb(mirror(ApprovalId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ApprovalId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`BranchId`].
#[flutter_rust_bridge::frb(mirror(BranchId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _BranchId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`PresetId`].
#[flutter_rust_bridge::frb(mirror(PresetId))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _PresetId(
    /// Identifier value.
    pub String,
);

/// Mirror of [`ToolName`].
#[flutter_rust_bridge::frb(mirror(ToolName))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct _ToolName(
    /// Tool name value.
    pub String,
);

/// Mirror of [`Page`].
#[flutter_rust_bridge::frb(mirror(Page))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct _Page {
    /// Page offset.
    pub offset: usize,
    /// Page item limit.
    pub limit: usize,
}
