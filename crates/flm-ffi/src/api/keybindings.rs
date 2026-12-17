#![forbid(unsafe_code)]
//! FFI bridge surface for the Unified Keyboard Interaction & Keybindings Engine (`Track L84.J.4`, `L168.A.2`).
//!
//! Exposes `get_keybindings_snapshot`, `handle_composer_key_event`, `dispatch_key_action`,
//! `set_modal_key_context`, and `import_claude_code_keybindings_json` so Flutter Desktop/Mobile
//! and Web share 100% of their chord resolution, context priority stack, and taint-aware HITL
//! confirmation gates with the CLI/TUI.

use std::{
    str::FromStr,
    sync::{Arc, Mutex, OnceLock},
};

use flm_chat::interaction::{
    InteractionEngine, InteractionTurnTaint, KeybindingsSnapshot, SystemMonotonicClock,
};
use flm_config::{KeyAction, KeyContext, KeyHostPlatform, KeybindingConfig, Keystroke};
use serde::Deserialize;

pub use crate::names::{
    DEFAULT_BENCHMARK_DECODE_TOKENS, DEFAULT_BENCHMARK_PRESET_NAME,
    DEFAULT_BENCHMARK_PROMPT_TOKENS, DEFAULT_BENCHMARK_WARMUP_TOKENS,
};

static FFI_INTERACTION_ENGINE: OnceLock<Mutex<InteractionEngine>> = OnceLock::new();

const fn default_host_platform() -> KeyHostPlatform {
    if cfg!(target_os = "macos") {
        KeyHostPlatform::MacOsGui
    } else {
        KeyHostPlatform::LinuxOrWindowsGui
    }
}

fn with_engine<R>(f: impl FnOnce(&mut InteractionEngine) -> R) -> R {
    let mutex = FFI_INTERACTION_ENGINE.get_or_init(|| {
        Mutex::new(InteractionEngine::new(
            KeybindingConfig::default(),
            default_host_platform(),
            Arc::new(SystemMonotonicClock::new()),
        ))
    });
    let mut guard = mutex.lock().unwrap_or_else(|poisoned| {
        tracing::warn!(error = %poisoned, "FFI_INTERACTION_ENGINE mutex poisoned; recovering inner engine");
        poisoned.into_inner()
    });
    f(&mut guard)
}

/// Returns a JSON-serialized [`KeybindingsSnapshot`] of all resolved keybindings for `platform_name`.
///
/// Accepts `"macos_gui"`, `"linux_or_windows_gui"`, or `"terminal_cli"`.
///
/// # Errors
/// Returns an error string if `platform_name` or `agent_toml_override` is invalid.
pub fn get_keybindings_snapshot(
    platform_name: String,
    agent_toml_override: Option<String>,
) -> Result<String, String> {
    let owned_platform = platform_name.into_boxed_str();
    let platform = match owned_platform.trim().to_ascii_lowercase().as_str() {
        "macos" | "macos_gui" => KeyHostPlatform::MacOsGui,
        "cli" | "terminal_cli" => KeyHostPlatform::TerminalCli,
        _ => KeyHostPlatform::LinuxOrWindowsGui,
    };

    let cfg = if let Some(raw_toml) = agent_toml_override {
        let owned_toml = raw_toml.into_boxed_str();
        flm_config::FlmConfig::from_toml(&owned_toml)
            .map_err(|e| e.to_string())?
            .keybindings
    } else {
        with_engine(|engine| engine.config().clone())
    };

    let temp_engine = InteractionEngine::new(cfg, platform, Arc::new(SystemMonotonicClock::new()));
    let snap: KeybindingsSnapshot = temp_engine.snapshot();
    serde_json::to_string(&snap).map_err(|e| e.to_string())
}

/// Feeds a normalized keystroke string into the shared [`InteractionEngine`].
///
/// Returns the JSON-serialized [`flm_chat::interaction::InteractionEffect`] for chords such as
/// `"ctrl+k"`, `"meta+n"`, `"shift+tab"`, or `"escape"`.
///
/// # Errors
/// Returns an error string if `keystroke_str` cannot be parsed.
pub fn handle_composer_key_event(
    keystroke_str: String,
    active_taint: Option<String>,
) -> Result<String, String> {
    let owned_keystroke = keystroke_str.into_boxed_str();
    let stroke = Keystroke::from_str(&owned_keystroke).map_err(|e| e.to_string())?;
    let effect = with_engine(|engine| {
        if let Some(taint_str) = active_taint {
            let owned_taint = taint_str.into_boxed_str();
            let taint = match owned_taint.trim().to_ascii_lowercase().as_str() {
                "external_input_tainted" => InteractionTurnTaint::ExternalInputTainted,
                "untrusted_content_tainted" => InteractionTurnTaint::UntrustedContentTainted,
                _ => InteractionTurnTaint::Trusted,
            };
            engine.set_turn_taint(taint);
        }
        engine.handle_keystroke(stroke)
    });
    serde_json::to_string(&effect).map_err(|e| e.to_string())
}

fn dispatch_legacy_domain_prefix(action_ref: &str) -> Option<Result<String, String>> {
    if let Some(rpc_payload) = action_ref.strip_prefix("__state_bundle__:") {
        return Some(crate::api::state_bundle::handle_state_bundle_rpc_json(
            rpc_payload,
        ));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__device_bridge__:") {
        return Some(crate::api::device_bridge::handle_device_bridge_rpc_json(
            rpc_payload,
        ));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__conversation_rpc__:") {
        return Some(crate::api::conversation::handle_conversation_rpc_json(
            rpc_payload,
        ));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__turn_control__:") {
        return Some(crate::api::chat_turn_control::handle_turn_control_rpc_json(
            rpc_payload,
        ));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__personal_assistant__:") {
        return Some(
            crate::api::personal_assistant::handle_personal_assistant_rpc_json(rpc_payload),
        );
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__slash__:") {
        return Some(crate::domain_ffi::handle_slash_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__benchmark_run__:") {
        return Some(crate::api::benchmark::handle_benchmark_run_rpc_json(
            rpc_payload,
        ));
    }
    if action_ref == "__benchmark_cancel__"
        || action_ref.strip_prefix("__benchmark_cancel__:").is_some()
    {
        return Some(crate::api::benchmark::handle_benchmark_cancel_rpc_json());
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__catalogue_search__:") {
        return Some(crate::domain_ffi::handle_catalogue_search_rpc_json(
            rpc_payload,
        ));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__catalogue_inspect__:") {
        return Some(crate::domain_ffi::handle_catalogue_inspect_rpc_json(
            rpc_payload,
        ));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__catalogue__:") {
        return Some(crate::domain_ffi::handle_catalogue_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__diagnostics__:") {
        return Some(crate::domain_ffi::handle_diagnostics_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__workspace_inspect__:") {
        return Some(crate::api::workspace_inspect::handle_workspace_inspect_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref
        .strip_prefix("__training__:")
        .or_else(|| action_ref.strip_prefix("__training_studio__:"))
        .or_else(|| action_ref.strip_prefix("__adapters__:"))
    {
        return Some(crate::api::training::handle_training_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__storage__:") {
        return Some(crate::api::storage::handle_storage_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__embedded_server__:") {
        return Some(crate::api::embedded_server::handle_embedded_server_rpc_json(rpc_payload));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__host_platform__:") {
        return Some(crate::domain_ffi::handle_host_platform_rpc_json(
            rpc_payload,
        ));
    }
    None
}

fn dispatch_keybinding_meta_rpc(action_ref: &str) -> Option<Result<String, String>> {
    if action_ref == "__system_telemetry__" {
        return Some(crate::domain_ffi::handle_system_telemetry_json());
    }
    if action_ref == "__system_diagnostics__" {
        return Some(crate::domain_ffi::handle_system_diagnostics_json());
    }
    if action_ref == "__flush_gpu_caches__" {
        return Some(crate::flush_gpu_caches().map(|()| "{\"flushed\":true}".to_owned()));
    }
    if let Some(toml_payload) = action_ref.strip_prefix("__code_intelligence__:") {
        let dto = crate::api::diagnostics::parse_code_intelligence_from_toml(toml_payload);
        return Some(serde_json::to_string(&dto).map_err(|e| e.to_string()));
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__keybindings_snapshot__:") {
        #[derive(Deserialize)]
        struct SnapshotReq {
            platform_name: String,
            #[serde(default)]
            agent_toml_override: Option<String>,
        }
        return Some(
            serde_json::from_str::<SnapshotReq>(rpc_payload)
                .map_err(|e| e.to_string())
                .and_then(|req| {
                    get_keybindings_snapshot(req.platform_name, req.agent_toml_override)
                }),
        );
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__keybindings_event__:") {
        #[derive(Deserialize)]
        struct EventReq {
            keystroke_str: String,
            #[serde(default)]
            active_taint: Option<String>,
        }
        return Some(
            serde_json::from_str::<EventReq>(rpc_payload)
                .map_err(|e| e.to_string())
                .and_then(|req| handle_composer_key_event(req.keystroke_str, req.active_taint)),
        );
    }
    if let Some(rpc_payload) = action_ref.strip_prefix("__keybindings_context__:") {
        #[derive(Deserialize)]
        struct ContextReq {
            context_name: String,
            active: bool,
        }
        return Some(
            serde_json::from_str::<ContextReq>(rpc_payload)
                .map_err(|e| e.to_string())
                .and_then(|req| {
                    set_modal_key_context(req.context_name, req.active)?;
                    Ok("{}".to_owned())
                }),
        );
    }
    if let Some(raw_json) = action_ref.strip_prefix("__keybindings_import__:") {
        return Some(import_claude_code_keybindings_json(raw_json.to_owned()));
    }
    None
}

/// Dispatches a canonical [`KeyAction`] identifier through the shared [`InteractionEngine`] (`L168.A.2`).
///
/// Supports canonical keybinding actions such as `"app_command_palette"`, `"chat_cycle_mode"`, and `"confirm_always"`,
/// and delegates any legacy domain prefix cleanly to its typed domain handler.
///
/// # Errors
/// Returns an error string if `action_id` is unknown or validation fails.
pub fn dispatch_key_action(action_id: String) -> Result<String, String> {
    let owned_action = action_id.into_boxed_str();
    let action_ref: &str = &owned_action;

    if let Some(res) = dispatch_legacy_domain_prefix(action_ref) {
        return res;
    }
    if let Some(res) = dispatch_keybinding_meta_rpc(action_ref) {
        return res;
    }
    if let Some(model_id) = action_ref.strip_prefix("select_model:") {
        #[derive(serde::Serialize)]
        struct SelectModelActionWire<'a> {
            selected_model: &'a str,
            optimistic: bool,
        }

        let trimmed = model_id.trim();
        if trimmed.is_empty() {
            return Err("select_model action requires a non-empty model identifier".to_owned());
        }
        let optimistic = match crate::state::get_app() {
            Ok(_app) => {
                let trimmed_owned = trimmed.to_owned();
                crate::domain_ffi::run_domain_rpc_async(async move {
                    crate::api::model::select_model(trimmed_owned)
                        .await
                        .map_err(|e| e.to_string())?;
                    Ok(String::new())
                })?;
                false
            }
            Err(_uninit) => true,
        };

        return serde_json::to_string(&SelectModelActionWire {
            selected_model: trimmed,
            optimistic,
        })
        .map_err(|e| e.to_string());
    }
    let Some(action) = KeyAction::from_action_id(action_ref) else {
        return Err(format!("Unknown KeyAction identifier: {action_ref}"));
    };
    let effect = with_engine(|engine| engine.dispatch_action(action));
    serde_json::to_string(&effect).map_err(|e| e.to_string())
}

/// Activates or deactivates a modal [`KeyContext`] on the shared [`InteractionEngine`].
///
/// Accepts `"confirmation"`, `"diff_and_rewind"`, or `"modal_picker"`.
///
/// # Errors
/// Returns an error string if `context_name` is unknown.
pub fn set_modal_key_context(context_name: String, active: bool) -> Result<(), String> {
    let owned_context = context_name.into_boxed_str();
    let Some(ctx) = KeyContext::from_claude_or_canonical(&owned_context) else {
        return Err(format!("Unknown KeyContext: {owned_context}"));
    };
    with_engine(|engine| {
        if active {
            engine.activate_context(ctx);
        } else {
            engine.deactivate_context(ctx);
        }
    });
    Ok(())
}

/// Imports a Claude Code `keybindings.json` document into the shared [`InteractionEngine`].
///
/// Returns the updated [`KeybindingsSnapshot`] JSON.
///
/// # Errors
/// Returns an error string if the JSON document violates safety locks (`Ctrl+C`/`Ctrl+D`) or syntax rules.
pub fn import_claude_code_keybindings_json(raw_json: String) -> Result<String, String> {
    let owned_json = raw_json.into_boxed_str();
    let (cfg, _diagnostics) =
        KeybindingConfig::from_claude_code_json(&owned_json).map_err(|e| e.to_string())?;
    let snap = with_engine(|engine| {
        engine.update_config(cfg);
        engine.snapshot()
    });
    serde_json::to_string(&snap).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_key_action_handles_select_model_and_rejects_empty_id() {
        crate::state::reset_app();
        let ok_json = match dispatch_key_action("select_model:  qwen3-4b  ".to_owned()) {
            Ok(val) => val,
            Err(err) => panic!("expected select_model to succeed, got: {err}"),
        };
        let parsed: serde_json::Value = match serde_json::from_str(&ok_json) {
            Ok(v) => v,
            Err(err) => panic!("expected valid JSON from select_model, got: {err}"),
        };
        assert_eq!(
            parsed
                .get("selected_model")
                .and_then(serde_json::Value::as_str),
            Some("qwen3-4b")
        );
        assert_eq!(
            parsed
                .get("optimistic")
                .and_then(serde_json::Value::as_bool),
            Some(true)
        );

        let empty_res = dispatch_key_action("select_model:   ".to_owned());
        assert!(empty_res.is_err());
    }
}
