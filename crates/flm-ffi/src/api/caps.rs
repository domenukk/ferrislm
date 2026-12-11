#![forbid(unsafe_code)]
//! Backend inference engine capability discovery API.

use flm_chat::ChatError;

use crate::{
    api::dto::BackendCaps,
    state::{get_app, run_boundary_async},
};

/// Queries the capabilities and execution path of the active inference backend.
///
/// # Errors
/// Returns [`ChatError`] if app is not initialized.
pub async fn capabilities() -> Result<BackendCaps, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        if crate::state::get_local_backend().is_none()
            && !crate::mount::is_remote_execution_or_routing_active(&app)
        {
            let app_for_mount = std::sync::Arc::clone(&app);
            crate::state::spawn_bg_task(async move {
                crate::mount::ensure_ready_model_mounted_with_origin(
                    &app_for_mount,
                    crate::mount::LocalMountOrigin::BackgroundAuto,
                )
                .await;
            });
        }
        let inner_caps = app.capabilities();

        let caps = BackendCaps {
            supports_reasoning: inner_caps.supports_reasoning,
            supports_tools: inner_caps.supports_tools,
            max_context_length: inner_caps.max_context_length.get(),
            execution_path: inner_caps.execution_path.into(),
        };

        Ok(caps)
    })
    .await
}

/// Returns all canonical and runtime-discovered slash command descriptors (built-in commands,
/// workspace/user `SkillLoader` skills, and MCP server commands) as JSON (`L78.A.1`, `L79.A.2`).
#[must_use]
pub fn get_slash_command_descriptors_json() -> String {
    match get_app() {
        Ok(app) => {
            let descriptors = app.runtime_slash_command_descriptors();
            return serde_json::to_string(&descriptors).unwrap_or_else(|err| {
                tracing::warn!(error = %err, "failed serializing runtime slash command descriptors");
                "[]".to_owned()
            });
        }
        Err(err) => {
            tracing::debug!(error = %err, "get_app not initialized in get_slash_command_descriptors_json; using static descriptors");
        }
    }
    let fallback: Vec<flm_agent::commands::RuntimeSlashCommandDescriptor> =
        flm_agent::commands::ALL_SLASH_COMMAND_DESCRIPTORS
            .iter()
            .map(flm_agent::commands::RuntimeSlashCommandDescriptor::from)
            .collect();
    serde_json::to_string(&fallback).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing fallback slash command descriptors");
        "[]".to_owned()
    })
}

/// Returns all canonical compaction mode descriptors as JSON for dynamic client discovery (`L78.F.1`).
#[must_use]
pub fn get_compaction_mode_descriptors_json() -> String {
    serde_json::to_string(flm_agent::context::budget::ALL_COMPACTION_MODE_DESCRIPTORS)
        .unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed serializing compaction mode descriptors");
            "[]".to_owned()
        })
}

/// Returns all canonical thinking mode descriptors as JSON for dynamic client discovery (`L78.A.1`).
#[must_use]
pub fn get_thinking_mode_descriptors_json() -> String {
    serde_json::to_string(flm_agent::commands::ALL_THINKING_MODE_DESCRIPTORS).unwrap_or_else(
        |err| {
            tracing::warn!(error = %err, "failed serializing thinking mode descriptors");
            "[]".to_owned()
        },
    )
}

/// Returns all canonical session execution mode descriptors as JSON for dynamic client discovery (`L78.A.1`).
#[must_use]
pub fn get_session_mode_descriptors_json() -> String {
    serde_json::to_string(flm_config::ALL_SESSION_MODE_DESCRIPTORS).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing session mode descriptors");
        "[]".to_owned()
    })
}

/// Returns all canonical built-in tool descriptors as JSON for dynamic client discovery (`L78.A.1`).
#[must_use]
pub fn get_builtin_tool_descriptors_json() -> String {
    serde_json::to_string(flm_agent::names::ALL_BUILTIN_TOOL_DESCRIPTORS).unwrap_or_else(|err| {
        tracing::warn!(error = %err, "failed serializing builtin tool descriptors");
        "[]".to_owned()
    })
}
