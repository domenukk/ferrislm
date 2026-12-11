//! MCP server and autonomous trigger configuration types (`flm_agent::sdk::mcp_triggers`).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// Configuration for a stdio-spawned MCP server (`agy-bridge` `McpStdioServer` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpStdioServer {
    /// Server name.
    pub name: String,
    /// Executable command.
    pub command: String,
    /// Command-line arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment variables passed to the spawned MCP process.
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// Optional explicit allowlist of tool names exposed from this server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// Optional explicit denylist of tool names hidden from this server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_tools: Option<Vec<String>>,
}

/// Configuration for an HTTP Server-Sent Events (SSE) MCP server (`agy-bridge` `McpSseServer` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpSseServer {
    /// Server name.
    pub name: String,
    /// SSE endpoint URL.
    pub url: String,
    /// Extra HTTP headers sent on SSE requests.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Optional explicit allowlist of tool names exposed from this server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// Optional explicit denylist of tool names hidden from this server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_tools: Option<Vec<String>>,
}

/// Configuration for a Streamable HTTP MCP server (`agy-bridge` `McpStreamableHttpServer` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpStreamableHttpServer {
    /// Server name.
    pub name: String,
    /// Streamable HTTP endpoint URL.
    pub url: String,
    /// Extra HTTP headers sent on requests.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Optional explicit allowlist of tool names exposed from this server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_tools: Option<Vec<String>>,
    /// Optional explicit denylist of tool names hidden from this server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_tools: Option<Vec<String>>,
}

/// MCP server transport configuration (`Stdio`, `Sse`, or `StreamableHttp`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "transport", rename_all = "snake_case")]
pub enum McpServer {
    /// Stdio-spawned MCP process.
    Stdio(McpStdioServer),
    /// HTTP SSE MCP endpoint.
    Sse(McpSseServer),
    /// Streamable HTTP MCP endpoint.
    StreamableHttp(McpStreamableHttpServer),
}

impl McpServer {
    /// Creates a new `Stdio` MCP server configuration.
    #[must_use]
    pub fn stdio(
        name: impl Into<String>,
        command: impl Into<String>,
        args: Vec<impl Into<String>>,
    ) -> Self {
        Self::Stdio(McpStdioServer {
            name: name.into(),
            command: command.into(),
            args: args.into_iter().map(Into::into).collect(),
            env: HashMap::new(),
            allowed_tools: None,
            rejected_tools: None,
        })
    }

    /// Creates a new `Sse` MCP server configuration.
    #[must_use]
    pub fn sse(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self::Sse(McpSseServer {
            name: name.into(),
            url: url.into(),
            headers: HashMap::new(),
            allowed_tools: None,
            rejected_tools: None,
        })
    }

    /// Creates a new `StreamableHttp` MCP server configuration.
    #[must_use]
    pub fn streamable_http(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self::StreamableHttp(McpStreamableHttpServer {
            name: name.into(),
            url: url.into(),
            headers: HashMap::new(),
            allowed_tools: None,
            rejected_tools: None,
        })
    }

    /// Sets environment variables on a `Stdio` MCP server.
    #[must_use]
    pub fn with_env(mut self, env: HashMap<String, String>) -> Self {
        if let Self::Stdio(ref mut s) = self {
            s.env = env;
        }
        self
    }

    /// Sets HTTP headers on an `Sse` or `StreamableHttp` MCP server.
    #[must_use]
    pub fn with_headers(mut self, headers: HashMap<String, String>) -> Self {
        match &mut self {
            Self::Sse(s) => s.headers = headers,
            Self::StreamableHttp(s) => s.headers = headers,
            Self::Stdio(_) => {}
        }
        self
    }

    /// Restricts this MCP server to only expose `tools`.
    #[must_use]
    pub fn with_allowed_tools(mut self, tools: Vec<impl Into<String>>) -> Self {
        let list = Some(tools.into_iter().map(Into::into).collect());
        match &mut self {
            Self::Stdio(s) => s.allowed_tools = list,
            Self::Sse(s) => s.allowed_tools = list,
            Self::StreamableHttp(s) => s.allowed_tools = list,
        }
        self
    }

    /// Hides `tools` from this MCP server.
    #[must_use]
    pub fn with_rejected_tools(mut self, tools: Vec<impl Into<String>>) -> Self {
        let list = Some(tools.into_iter().map(Into::into).collect());
        match &mut self {
            Self::Stdio(s) => s.rejected_tools = list,
            Self::Sse(s) => s.rejected_tools = list,
            Self::StreamableHttp(s) => s.rejected_tools = list,
        }
        self
    }

    /// Returns the server's configured name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Stdio(s) => &s.name,
            Self::Sse(s) => &s.name,
            Self::StreamableHttp(s) => &s.name,
        }
    }
}

/// Autonomous trigger configuration (`SubagentWakeup`, `Timer`, `FileChange`, or `Cron`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriggerConfig {
    /// Wake the parent agent when a subagent completes (`auto_inject`: inject result into parent conversation).
    SubagentWakeup {
        /// Whether subagent outputs are automatically injected into the parent conversation.
        auto_inject: bool,
    },
    /// Fire a periodic timer every `interval_secs` seconds.
    Timer {
        /// Interval in seconds.
        interval_secs: u64,
        /// Prompt injected when the timer fires.
        prompt: String,
        /// Optional maximum number of timer firings.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_fires: Option<u32>,
    },
    /// Fire only when one or more watched filesystem paths change after baseline capture.
    FileChange {
        /// Watched file or directory paths.
        paths: Vec<String>,
        /// Prompt injected when a watched path changes.
        prompt: String,
        /// Polling/debounce interval in milliseconds.
        poll_interval_ms: u64,
    },
    /// Fire on a cron schedule expression.
    Cron {
        /// Standard 5-field cron expression.
        expression: String,
        /// Prompt injected when the schedule triggers.
        prompt: String,
    },
}

/// Named trigger entry (`agy-bridge` `TriggerEntry` compatibility).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriggerEntry {
    /// Unique trigger identifier.
    pub id: String,
    /// Trigger configuration.
    pub config: TriggerConfig,
}

/// Collection of [`TriggerEntry`] items (`agy-bridge` `TriggerSet` compatibility).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriggerSet {
    triggers: Vec<TriggerEntry>,
}

impl TriggerSet {
    /// Creates an empty `TriggerSet`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            triggers: Vec::new(),
        }
    }

    /// Adds a subagent wakeup trigger.
    #[must_use]
    pub fn on_subagent_complete(mut self, id: impl Into<String>, auto_inject: bool) -> Self {
        self.triggers.push(TriggerEntry {
            id: id.into(),
            config: TriggerConfig::SubagentWakeup { auto_inject },
        });
        self
    }

    /// Adds a periodic timer trigger.
    #[must_use]
    pub fn every_secs(
        mut self,
        id: impl Into<String>,
        interval_secs: u64,
        prompt: impl Into<String>,
        max_fires: Option<u32>,
    ) -> Self {
        self.triggers.push(TriggerEntry {
            id: id.into(),
            config: TriggerConfig::Timer {
                interval_secs,
                prompt: prompt.into(),
                max_fires,
            },
        });
        self
    }

    /// Adds a cron schedule trigger.
    #[must_use]
    pub fn cron(
        mut self,
        id: impl Into<String>,
        expression: impl Into<String>,
        prompt: impl Into<String>,
    ) -> Self {
        self.triggers.push(TriggerEntry {
            id: id.into(),
            config: TriggerConfig::Cron {
                expression: expression.into(),
                prompt: prompt.into(),
            },
        });
        self
    }

    /// Consumes this `TriggerSet` and returns the inner `Vec<TriggerEntry>`.
    #[must_use]
    pub fn into_entries(self) -> Vec<TriggerEntry> {
        self.triggers
    }

    /// Returns a slice of configured trigger entries.
    #[must_use]
    pub fn entries(&self) -> &[TriggerEntry] {
        &self.triggers
    }
}
