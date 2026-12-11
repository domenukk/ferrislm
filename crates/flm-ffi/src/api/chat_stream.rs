#![forbid(unsafe_code)]
//! Live turn and terminal event wire framing (`WireTurnEvent::TerminalBlockStarted`,
//! `TerminalOutputDelta`, `TerminalBlockFinished`) and SSE serialization (`L92.B.2`).

use std::path::PathBuf;

use flm_agent::{CommandBlockId, DiagnosticSlice, TerminalBlockStatus, TerminalExecutionOrigin};
use flm_chat::ChatEvent;
use serde::{Deserialize, Serialize};

use crate::names::{
    SSE_EVENT_TERMINAL_BLOCK_FINISHED, SSE_EVENT_TERMINAL_BLOCK_STARTED,
    SSE_EVENT_TERMINAL_OUTPUT_DELTA,
};

/// Strongly-typed wire enum representation for live terminal and turn events (`L92.B.2`).
///
/// Serializes with `"event_type"` tag matching [`crate::state::WireTurnEvent`].
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event_type", rename_all = "snake_case")]
pub enum WireTurnEvent {
    /// Live workspace terminal command block started (`L92.B.2`).
    TerminalBlockStarted {
        /// Monotonic command block identifier.
        block_id: u64,
        /// Execution origin (`UserShell`, `AgentShell`, `AgentPython`, `VerifyProbe`).
        origin: TerminalExecutionOrigin,
        /// Command string or script snippet executed.
        command: String,
        /// Working directory when the block began.
        cwd: String,
    },
    /// Live workspace terminal stdout/stderr chunk (`L92.B.2`).
    TerminalOutputDelta {
        /// Monotonic command block identifier.
        block_id: u64,
        /// Monotonic sequence number within the terminal session.
        seq: u64,
        /// Output text chunk.
        text: String,
        /// True when emitted on standard error (`stderr`).
        is_stderr: bool,
    },
    /// Live workspace terminal command block completed (`L92.B.2`).
    TerminalBlockFinished {
        /// Monotonic command block identifier.
        block_id: u64,
        /// Terminal lifecycle status (`Succeeded`, `Failed`, `Interrupted`).
        status: TerminalBlockStatus,
        /// Total execution duration in milliseconds.
        #[serde(skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
        /// Extracted structured traceback / compiler diagnostic slices.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        diagnostic_slices: Vec<DiagnosticSlice>,
    },
    /// General flat turn event envelope (`Delta`, `ToolCall`, `Done`, etc.).
    #[serde(untagged)]
    Envelope(Box<crate::state::WireTurnEvent>),
}

impl WireTurnEvent {
    /// Converts a [`ChatEvent`] into a [`WireTurnEvent`] (`L92.B.2`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn from_chat_event(event: &ChatEvent) -> Self {
        match event {
            ChatEvent::TerminalBlockStarted {
                block_id,
                origin,
                command,
                cwd,
            } => Self::TerminalBlockStarted {
                block_id: block_id.0,
                origin: origin.clone(),
                command: command.clone(),
                cwd: cwd.to_string_lossy().into_owned(),
            },
            ChatEvent::TerminalOutputDelta {
                block_id,
                seq,
                text,
                is_stderr,
            } => Self::TerminalOutputDelta {
                block_id: block_id.0,
                seq: *seq,
                text: text.clone(),
                is_stderr: *is_stderr,
            },
            ChatEvent::TerminalBlockFinished {
                block_id,
                status,
                duration_ms,
                diagnostic_slices,
            } => Self::TerminalBlockFinished {
                block_id: block_id.0,
                status: *status,
                duration_ms: *duration_ms,
                diagnostic_slices: diagnostic_slices.clone(),
            },
            other => Self::Envelope(Box::new(crate::state::WireTurnEvent::from_chat_event(
                other,
            ))),
        }
    }

    /// Converts this [`WireTurnEvent`] back into a [`ChatEvent`] if it is one of the terminal variants.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn to_terminal_chat_event(&self) -> Option<ChatEvent> {
        match self {
            Self::TerminalBlockStarted {
                block_id,
                origin,
                command,
                cwd,
            } => Some(ChatEvent::TerminalBlockStarted {
                block_id: CommandBlockId(*block_id),
                origin: origin.clone(),
                command: command.clone(),
                cwd: PathBuf::from(cwd),
            }),
            Self::TerminalOutputDelta {
                block_id,
                seq,
                text,
                is_stderr,
            } => Some(ChatEvent::TerminalOutputDelta {
                block_id: CommandBlockId(*block_id),
                seq: *seq,
                text: text.clone(),
                is_stderr: *is_stderr,
            }),
            Self::TerminalBlockFinished {
                block_id,
                status,
                duration_ms,
                diagnostic_slices,
            } => Some(ChatEvent::TerminalBlockFinished {
                block_id: CommandBlockId(*block_id),
                status: *status,
                duration_ms: *duration_ms,
                diagnostic_slices: diagnostic_slices.clone(),
            }),
            Self::Envelope(env) => match env.event_type.as_str() {
                "terminal_block_started" => Some(ChatEvent::TerminalBlockStarted {
                    block_id: CommandBlockId(env.block_id?),
                    origin: env.origin.clone()?,
                    command: env.command.clone()?,
                    cwd: PathBuf::from(env.cwd.as_deref()?),
                }),
                "terminal_output_delta" => Some(ChatEvent::TerminalOutputDelta {
                    block_id: CommandBlockId(env.block_id?),
                    seq: env.seq.or(env.since_seq)?,
                    text: env.text.clone()?,
                    is_stderr: matches!(env.is_stderr, Some(true)),
                }),
                "terminal_block_finished" => Some(ChatEvent::TerminalBlockFinished {
                    block_id: CommandBlockId(env.block_id?),
                    status: env.status?,
                    duration_ms: env.duration_ms,
                    diagnostic_slices: env.diagnostic_slices.clone(),
                }),
                _ => None,
            },
        }
    }

    /// Returns the discriminator event type tag string.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn event_type(&self) -> &str {
        match self {
            Self::TerminalBlockStarted { .. } => SSE_EVENT_TERMINAL_BLOCK_STARTED,
            Self::TerminalOutputDelta { .. } => SSE_EVENT_TERMINAL_OUTPUT_DELTA,
            Self::TerminalBlockFinished { .. } => SSE_EVENT_TERMINAL_BLOCK_FINISHED,
            Self::Envelope(env) => env.event_type.as_str(),
        }
    }

    /// Formats this wire event as an SSE frame (`event: <event_type>\ndata: <json>\n\n`).
    ///
    /// # Errors
    /// Returns an error string if JSON serialization fails.
    #[flutter_rust_bridge::frb(ignore)]
    pub fn to_sse_frame(&self) -> Result<String, String> {
        let json = serde_json::to_string(self).map_err(|e| e.to_string())?;
        Ok(format!("event: {}\ndata: {json}\n\n", self.event_type()))
    }

    /// Parses an SSE frame (`event: ...\ndata: ...\n\n` or `data: ...\n\n`) into a [`WireTurnEvent`].
    ///
    /// # Errors
    /// Returns an error string if the frame has no `data:` payload or JSON deserialization fails.
    #[flutter_rust_bridge::frb(ignore)]
    pub fn from_sse_frame(frame: &str) -> Result<Self, String> {
        let data_line = frame
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .ok_or_else(|| String::from("SSE frame missing 'data: ' line"))?;
        serde_json::from_str(data_line).map_err(|e| e.to_string())
    }
}

#[flutter_rust_bridge::frb(ignore)]
impl From<&ChatEvent> for WireTurnEvent {
    fn from(event: &ChatEvent) -> Self {
        Self::from_chat_event(event)
    }
}

#[flutter_rust_bridge::frb(ignore)]
impl From<ChatEvent> for WireTurnEvent {
    fn from(event: ChatEvent) -> Self {
        Self::from_chat_event(&event)
    }
}
