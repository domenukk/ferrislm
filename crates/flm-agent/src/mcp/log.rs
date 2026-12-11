//! Bounded MCP JSON-RPC traffic ring buffer (`L76.D.5`).
//!
//! Every frame a transport sends or receives is recorded here with its direction, server,
//! method, payload, and latency so that `/mcp logs`, `flm mcp logs`, and the Flutter
//! `mcp_traffic_logs` bridge can show what was actually spoken on the wire.

use std::{
    collections::VecDeque,
    sync::{Arc, RwLock},
    time::Duration,
};

use serde::{Deserialize, Serialize};

/// Direction of an MCP JSON-RPC frame (`L76.D.5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpRpcDirection {
    /// Inbound frame received from an MCP server or client.
    Inbound,
    /// Outbound frame sent to an MCP server or client.
    Outbound,
}

/// A recorded MCP JSON-RPC 2.0 traffic frame with timestamp and latency (`L76.D.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpRpcLogEntry {
    /// Unix timestamp in milliseconds when the frame was recorded.
    pub timestamp_ms: u64,
    /// Traffic direction (Inbound or Outbound).
    pub direction: McpRpcDirection,
    /// Identifier of the MCP server involved.
    pub server_id: String,
    /// JSON-RPC method name (e.g. `tools/list`, `tools/call`, `initialize`).
    pub method: String,
    /// Full or summarized JSON payload of the request or response frame.
    pub json_payload: String,
    /// Round-trip or processing latency in milliseconds (0 for outbound requests).
    pub latency_ms: u64,
}

impl McpRpcLogEntry {
    /// Builds an outbound entry stamped with the current wall-clock time.
    #[must_use]
    pub fn outbound(server_id: &str, method: &str, payload: &impl Serialize) -> Self {
        Self {
            timestamp_ms: now_unix_millis(),
            direction: McpRpcDirection::Outbound,
            server_id: server_id.to_owned(),
            method: method.to_owned(),
            json_payload: json_payload_string(payload),
            latency_ms: 0,
        }
    }

    /// Builds an inbound entry stamped with the current wall-clock time and `latency`.
    #[must_use]
    pub fn inbound(
        server_id: &str,
        method: &str,
        payload: &impl Serialize,
        latency: Duration,
    ) -> Self {
        Self {
            timestamp_ms: now_unix_millis(),
            direction: McpRpcDirection::Inbound,
            server_id: server_id.to_owned(),
            method: method.to_owned(),
            json_payload: json_payload_string(payload),
            latency_ms: duration_millis(latency),
        }
    }
}

/// Default bounded capacity of the MCP JSON-RPC traffic ring buffer (`L76.D.5`).
pub const DEFAULT_MCP_LOG_CAPACITY: usize = 256;

/// Shared, cloneable handle to a bounded ring buffer of [`McpRpcLogEntry`] frames.
///
/// Clones share the same underlying buffer, so the [`crate::mcp::McpClientManager`], every
/// bridged [`crate::mcp::McpRegisteredTool`], and every live transport write into one log.
#[derive(Debug, Clone)]
pub struct McpTrafficLog {
    entries: Arc<RwLock<VecDeque<McpRpcLogEntry>>>,
    capacity: usize,
}

impl Default for McpTrafficLog {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_MCP_LOG_CAPACITY)
    }
}

impl McpTrafficLog {
    /// Creates an empty log holding at most `capacity` frames (oldest frames roll off first).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Arc::new(RwLock::new(VecDeque::with_capacity(capacity))),
            capacity,
        }
    }

    /// Maximum number of retained frames.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Records one frame, evicting the oldest frame when the buffer is full.
    pub fn record(&self, entry: McpRpcLogEntry) {
        let mut guard = self.entries.write().unwrap_or_else(|poisoned| {
            tracing::warn!(error = %poisoned, "mcp log entries write lock poisoned; recovering");
            poisoned.into_inner()
        });
        if guard.len() >= self.capacity {
            guard.pop_front();
        }
        guard.push_back(entry);
    }

    /// Returns recorded frames, optionally filtered by `server_id` and bounded to the last `limit`.
    #[must_use]
    pub fn entries(&self, server_id: Option<&str>, limit: Option<usize>) -> Vec<McpRpcLogEntry> {
        let filtered: Vec<McpRpcLogEntry> = self
            .entries
            .read()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp log entries read lock poisoned; recovering");
                poisoned.into_inner()
            })
            .iter()
            .filter(|entry| server_id.is_none_or(|sid| entry.server_id == sid))
            .cloned()
            .collect();
        if let Some(lim) = limit
            && lim < filtered.len()
            && let Some(tail) = filtered.get(filtered.len().saturating_sub(lim)..)
        {
            return tail.to_vec();
        }
        filtered
    }

    /// Removes all recorded frames.
    pub fn clear(&self) {
        self.entries
            .write()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "mcp log entries write lock poisoned; recovering");
                poisoned.into_inner()
            })
            .clear();
    }

    /// Returns the shared handle to the underlying ring buffer.
    #[must_use]
    pub fn shared(&self) -> Arc<RwLock<VecDeque<McpRpcLogEntry>>> {
        Arc::clone(&self.entries)
    }
}

/// Serializes `value` for a log payload; a serialization failure is rendered visibly instead of
/// being dropped.
#[must_use]
pub fn json_payload_string<T: Serialize + ?Sized>(value: &T) -> String {
    match serde_json::to_string(value) {
        Ok(text) => text,
        Err(err) => format!(r#"{{"log_serialization_error":"{err}"}}"#),
    }
}

/// Current wall-clock time as Unix milliseconds (0 when the clock is before the epoch).
#[must_use]
pub fn now_unix_millis() -> u64 {
    flm_common::Clock::now_epoch_ms()
}

/// Saturating conversion of a [`Duration`] to whole milliseconds.
#[must_use]
pub const fn duration_millis(duration: Duration) -> u64 {
    duration
        .as_secs()
        .saturating_mul(1_000)
        .saturating_add(duration.subsec_millis() as u64)
}
