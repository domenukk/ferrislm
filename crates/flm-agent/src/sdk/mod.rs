//! Ergonomic Embedded Agent SDK and `agy-bridge` drop-in replacement (`flm_agent::sdk`).
//!
//! Enables any Rust project to embed the autonomous `flm-agent` loop, register strongly-typed
//! custom tools (`#[llm_tool]`, closures, or `ToolRegistry`), attach pre/post-tool middleware
//! hooks (`Hooks`), and define models directly in code (`ModelSpec::local_path`, `ModelSpec::hub`,
//! `ModelSpec::remote`, `ModelSpec::openai`, `ModelSpec::openai_compatible`, `ModelSpec::gemini`,
//! `ModelSpec::anthropic`, or `ModelSpec::backend`)
//! with automatic multi-model failover (`fallback_models`).
//!
//! Also provides 100% source-level drop-in compatibility with `agy-bridge` (`AgyBridge`,
//! `AgentConfig`, `CapabilitiesConfig`, `GeminiConfig`, `Hooks`, `PolicyRule`, `prelude::*`).

use std::{collections::HashMap, path::PathBuf, sync::OnceLock};

pub mod agent;
pub mod config;
pub mod handle;
pub mod hooks_runner;
pub mod mcp_triggers;
pub mod middleware;
pub mod models;
pub mod remote_backend;
pub mod remote_wire;
mod remote_wire_types;
pub mod tools_ext;
mod turn_runner;
pub mod types;

/// `agy-bridge`-compatible `content` module (`Content`, `ContentPrimitive`, `Image`, `Document`, `Audio`, `Video`).
pub mod content {
    pub use super::types::{Audio, Content, ContentPrimitive, Document, Image, Video};
}

/// `agy-bridge`-compatible `error` module (`Error`).
pub mod error {
    pub use super::types::Error;
}

/// `agy-bridge`-compatible `hooks` module (`Hooks`, `HookCallback`, `HookEntry`, `HookPoint`, `HookResult`, `HookSet`, context types).
pub mod hooks {
    pub use super::middleware::{
        HookCallback, HookEntry, HookPoint, HookResult, HookSet, Hooks, OnCompactionContext,
        OnInteractionContext, OnSessionEndContext, OnSessionStartContext, OnToolErrorContext,
        PostToolCallContext, PostTurnContext, PreToolCallContext, PreToolCallDecideContext,
        PreTurnContext, SessionContext, StopArgs, StopDecision, StopHookResult, ToolErrorContext,
    };
}

/// `agy-bridge`-compatible `mcp` module (`McpServer`, `McpStdioServer`, `McpSseServer`, `McpStreamableHttpServer`).
pub mod mcp {
    pub use super::mcp_triggers::{
        McpServer, McpSseServer, McpStdioServer, McpStreamableHttpServer,
    };
}

/// `agy-bridge`-compatible `triggers` module (`TriggerConfig`, `TriggerEntry`, `TriggerSet`).
pub mod triggers {
    pub use super::mcp_triggers::{TriggerConfig, TriggerEntry, TriggerSet};
}

/// `agy-bridge`-compatible `policies` module (`PolicyRule`, `PolicySet`, `PolicyDecision`, `AskUserHandler`, `AsyncAskUserHandler`).
pub mod policies {
    pub use super::middleware::{
        AskUserHandler, AsyncAskUserHandler, PolicyDecision, PolicyRule, PolicySet, ask_user,
        confirm_run_command, safe_defaults,
    };
}

/// `agy-bridge`-compatible `streaming` module (`ChatResponseHandle`, `ChatResult`, `ResponseEvent`, `StreamChunk`).
pub mod streaming {
    pub use super::types::{
        ChatResponseHandle, ChatResponseSharedState, ChatResult, ResponseEvent, StreamChunk,
    };
}

/// `agy-bridge`-compatible `tools` module re-exporting `llm_tool` primitives, prompt injection
/// sanitization helpers, and `AvailableTool` / `ToolSource`.
pub mod tools {
    #[doc(hidden)]
    pub use llm_tool::__private;
    pub use llm_tool::{
        EmptyParams, Json, JsonSchema, OutputSanitization, PromptDefinition, PromptOutput,
        PromptRegistry, RegistryItem, ResourceDefinition, ResourceOutput, ResourceRegistry,
        RustPrompt, RustResource, RustTool, SURROGATE_TOKEN_PREFIX, SURROGATE_TOKEN_SUFFIX,
        Sanitized, SharedState, SurrogateHandle, SurrogateVault, ToolContext, ToolDefinition,
        ToolEffect, ToolError, ToolOutput, ToolProvenance, ToolRegistry, definition_of,
        is_quarantined_output, llm_prompt, llm_resource, llm_tool, md_tmpl, neutralize_delimiters,
        quarantine_tool_output, unquarantine_tool_output,
    };

    pub use super::tools_ext::{
        AvailableTool, HookedToolAdapter, IntoAgentTools, LlmRegistryBridgedTool,
        ToolExecutionTraceLog, ToolSource, permission_from_tool_effect,
    };
}

pub use agent::{
    Agent, AgentBuilder, AgentHandle, AgentId, AgyBridge, AgyBridgeBuilder, BackendLogLevel,
    EmbeddedAgent, RuntimeConfig,
};
pub use config::{
    AgentBehavior, AgentConfigBuilder, BudgetConfig, BuiltinTools, CapabilitiesConfig,
    CapabilitiesConfigBuilder, CompactionConfig, DEFAULT_COMPACTION_TOKEN_THRESHOLD,
    DEFAULT_MAX_CONTEXT_TOKENS, InlineSkill, JsonSchema, ModelAPIRetryConfig, RetryConfig,
    RunCommandConfig, SdkAgentConfig, SdkAgentConfig as AgentConfig, SessionContinuationMode,
    SubagentConfig, SubagentSkillsConfig, SystemInstructionSection, SystemInstructions,
};
pub use llm_tool_macros::{llm_prompt, llm_resource, llm_tool};
pub use mcp_triggers::{
    McpServer, McpSseServer, McpStdioServer, McpStreamableHttpServer, TriggerConfig, TriggerEntry,
    TriggerSet,
};
pub use middleware::{
    AskUserHandler, AsyncAskUserHandler, HookCallback, HookEntry, HookPoint, HookResult, HookSet,
    Hooks, OnCompactionContext, OnInteractionContext, OnSessionEndContext, OnSessionStartContext,
    OnToolErrorContext, PolicyDecision, PolicyRule, PolicySet, PostToolCallContext,
    PostTurnContext, PreToolCallContext, PreToolCallDecideContext, PreTurnContext, SessionContext,
    StopArgs, StopDecision, StopHookResult, ToolErrorContext, ask_user, confirm_run_command,
    safe_defaults,
};
pub use models::{
    ANTHROPIC_MESSAGES_URL, CANDIDATE_LOCAL_PROXY_PORTS, ComputeDevicePreference,
    CustomBackendSpec, DEFAULT_LOCAL_PROXY_URL, DEFAULT_REMOTE_CONTEXT_LENGTH,
    ENV_LOCAL_PROXY_URLS, GEMINI_V1BETA_BASE_URL, GeminiConfig, GenerationConfig, HubModelSpec,
    LocalModelSpec, ModelConfig, ModelEntry, ModelSpec, OPENAI_CHAT_COMPLETIONS_URL,
    PROXY_MANAGED_AUTH_SENTINEL, RemoteModelSpec, RemoteProtocol, ServiceTier, ThinkingLevel,
    discover_healthy_local_proxy, probe_local_proxy_port, strip_custom_model_prefix,
};
pub use remote_backend::{
    FailoverBackend, ModelBackendLoader, SdkRemoteBackend, is_permanent_model_error,
    register_model_backend_loader, registered_model_backend_loader,
    resolve_model_spec_with_fallbacks, resolve_single_model_spec,
};
pub use tools_ext::{
    AvailableTool, HookedToolAdapter, IntoAgentTools, LlmRegistryBridgedTool,
    ToolExecutionTraceLog, ToolSource, permission_from_tool_effect,
};
pub use types::{
    Audio, ChatResponseHandle, ChatResponseSharedState, ChatResult, Content, ContentPrimitive,
    ConversationMessage, Document, Error, Image, MessageRole, Modality, ModalityTokenCount,
    ResponseEvent, Step, StopReason, StreamChunk, UsageMetadata, Video, WorkflowProgress,
};

pub use crate::context::{
    budget::{
        ContextDrilldownDetail, ContextInspectorReport, ContextItemTokenUsage,
        ContextTurnTokenUsage,
    },
    visualizer::{
        ContextCategoryKind, ContextSegmentSlice, ContextVisualization, format_bytes_compact,
    },
};

/// Convenience prelude — pull in all embedded agent SDK and `agy-bridge` types with a single import:
///
/// ```rust
/// use flm_agent::prelude::*;
/// ```
pub mod prelude {
    pub use llm_tool::{
        self, EmptyParams, Json, OutputSanitization, RustPrompt, RustResource, RustTool,
        SURROGATE_TOKEN_PREFIX, SURROGATE_TOKEN_SUFFIX, Sanitized, SharedState, SurrogateHandle,
        SurrogateVault, ToolContext, ToolDefinition, ToolEffect, ToolError, ToolOutput,
        ToolProvenance, is_quarantined_output, neutralize_delimiters, quarantine_tool_output,
        unquarantine_tool_output,
    };
    pub use llm_tool_macros::{llm_prompt, llm_resource, llm_tool};

    pub use super::{
        Agent, AgentBehavior, AgentBuilder, AgentConfig, AgentConfigBuilder, AgentHandle,
        AgyBridge, AgyBridgeBuilder, AskUserHandler, AsyncAskUserHandler, Audio, AvailableTool,
        BackendLogLevel, BudgetConfig, BuiltinTools, CapabilitiesConfig, ChatResponseHandle,
        ChatResult, CompactionConfig, ComputeDevicePreference, Content, ContentPrimitive,
        ConversationMessage, Document, EmbeddedAgent, Error, FailoverBackend, GeminiConfig,
        GenerationConfig, HookCallback, HookEntry, HookPoint, HookResult, HookSet, Hooks,
        HubModelSpec, Image, InlineSkill, IntoAgentTools, JsonSchema, LocalModelSpec, McpServer,
        McpSseServer, McpStdioServer, McpStreamableHttpServer, MessageRole, Modality,
        ModalityTokenCount, ModelConfig, ModelEntry, ModelSpec, OnCompactionContext,
        OnInteractionContext, OnSessionEndContext, OnSessionStartContext, OnToolErrorContext,
        PolicyDecision, PolicyRule, PolicySet, PostToolCallContext, PostTurnContext,
        PreToolCallContext, PreToolCallDecideContext, PreTurnContext, RemoteModelSpec,
        RemoteProtocol, ResponseEvent, RunCommandConfig, RuntimeConfig, SdkRemoteBackend,
        ServiceTier, SessionContext, SessionContinuationMode, Step, StopArgs, StopDecision,
        StopHookResult, StopReason, StreamChunk, SubagentConfig, SubagentSkillsConfig,
        SystemInstructionSection, SystemInstructions, ThinkingLevel, ToolErrorContext, ToolSource,
        TriggerConfig, TriggerEntry, TriggerSet, UsageMetadata, Video, WorkflowProgress, ask_user,
        confirm_run_command, env_var, load_dotenv, safe_defaults, tools::ToolRegistry,
    };
}

/// Loads environment variables from the nearest `.env` file (walking upward from `CARGO_MANIFEST_DIR`
/// or the current working directory) into a thread-safe in-process cache (`OnceLock`).
///
/// Existing process environment variables always take precedence over `.env` entries.
#[must_use]
pub fn load_dotenv() -> &'static HashMap<String, String> {
    static CACHED: OnceLock<HashMap<String, String>> = OnceLock::new();

    CACHED.get_or_init(|| {
        let start = std::env::var_os("CARGO_MANIFEST_DIR").map_or_else(
            || {
                std::env::current_dir().unwrap_or_else(|err| {
                    tracing::debug!(error = %err, "load_dotenv: current_dir() failed; using '.'");
                    PathBuf::from(".")
                })
            },
            PathBuf::from,
        );

        let mut dir = start.as_path();
        loop {
            let candidate = dir.join(".env");
            if candidate.is_file() {
                let mut env_map = HashMap::new();
                match std::fs::read_to_string(&candidate) {
                    Ok(contents) => {
                        for line in contents.lines() {
                            if let Some((k, v)) = parse_dotenv_line(line)
                                && std::env::var_os(k).is_none()
                            {
                                env_map.insert(k.to_owned(), v.to_owned());
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            path = %candidate.display(),
                            error = %err,
                            "failed reading .env file"
                        );
                    }
                }
                return env_map;
            }
            match dir.parent() {
                Some(parent) => dir = parent,
                None => return HashMap::new(),
            }
        }
    })
}

/// Looks up an environment variable in `std::env::var` first, falling back to the cached `.env`
/// map loaded by [`load_dotenv`].
#[must_use]
pub fn env_var(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(val) => Some(val),
        Err(_not_in_env) => load_dotenv().get(key).cloned(),
    }
}

pub(crate) fn parse_dotenv_line(line: &str) -> Option<(&str, &str)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let (k, v) = trimmed.split_once('=')?;
    let k = k.trim();
    if k.is_empty() {
        return None;
    }
    let v = v.trim();
    let unquoted = v
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(v);
    Some((k, unquoted))
}
