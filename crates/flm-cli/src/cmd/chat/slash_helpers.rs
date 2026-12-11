//! Session tracker slash commands (`/scripts`, `/files`, `/artifacts`, `/noise`, `/fold`, `/unfold`)
//! and preset overlay persistence for `flm chat`.

use flm_chat::{ChatApp, Preset, PresetId};

use super::strip_slash_word;

pub(super) async fn save_session_preset_overlay(app: &ChatApp, preset_raw: &str) {
    let preset_name = preset_raw.trim();
    if preset_name.is_empty()
        || preset_name.contains('/')
        || preset_name.contains('\\')
        || preset_name.contains('.')
        || preset_name.contains("..")
    {
        crate::out_println!(
            "Command error: invalid preset name '{preset_name}' (must not be empty or contain '/', '\\', or '.')"
        );
        return;
    }
    let mut preset = Preset::default_assistant();
    preset.id = PresetId::new(preset_name);
    preset_name.clone_into(&mut preset.name);
    app.presets().write().await.register(preset.clone());
    let presets_dir = app.store_dir().join("presets");
    if let Err(err) = std::fs::create_dir_all(&presets_dir) {
        tracing::warn!(error = %err, "Failed creating presets overlay directory");
    } else {
        let overlay_path = presets_dir.join(format!("{preset_name}.json"));
        match serde_json::to_vec_pretty(&preset) {
            Ok(json) => {
                if let Err(err) = std::fs::write(&overlay_path, json) {
                    tracing::warn!(path = %overlay_path.display(), error = %err, "Failed writing preset overlay");
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failed serializing preset overlay");
            }
        }
    }
    crate::out_println!("Saved session preset overlay: {preset_name}");
}

pub(super) fn handle_session_tracker_slash_command(cmd: &str) -> bool {
    if cmd.eq_ignore_ascii_case("/ferris") || cmd.eq_ignore_ascii_case("/pet") {
        let ferris_banner = crate::mascot::render_default_ferris_cli_banner(
            crate::mascot::FerrisCliMood::Happy,
            crate::mascot::ColorMode::detect(),
        );
        crate::out_print!("{ferris_banner}");
        return true;
    }
    if cmd.eq_ignore_ascii_case("/scripts") {
        if let Some(tracker) = crate::cmd::turn_driver::get_session_tracker() {
            crate::out_println!("{}", tracker.format_scripts_table());
        } else {
            crate::out_println!("No executed scripts recorded in this session.");
        }
        return true;
    }
    if cmd.eq_ignore_ascii_case("/files") {
        if let Some(tracker) = crate::cmd::turn_driver::get_session_tracker() {
            crate::out_println!("{}", tracker.format_files_list());
        } else {
            crate::out_println!("No explored or edited files recorded in this session.");
        }
        return true;
    }
    if cmd.eq_ignore_ascii_case("/artifacts") {
        if let Some(tracker) = crate::cmd::turn_driver::get_session_tracker() {
            crate::out_println!("{}", tracker.format_run_artifacts_summary());
        } else {
            crate::out_println!("No run artifacts recorded in this session.");
        }
        return true;
    }
    if cmd.eq_ignore_ascii_case("/noise") {
        let new_mode = crate::cmd::turn_driver::toggle_session_noise();
        crate::out_println!("Tool noise mode set to: {new_mode:?}");
        return true;
    }
    if let Some(rest) = strip_slash_word(cmd.trim(), "/unfold") {
        let target = if rest.is_empty() { "all" } else { rest };
        if let Some(out) = crate::cmd::turn_driver::unfold_session_step(target) {
            crate::out_println!("{out}");
        } else {
            crate::out_println!("No steps recorded in this session.");
        }
        return true;
    }
    if let Some(rest) = strip_slash_word(cmd.trim(), "/fold") {
        let target = if rest.is_empty() { "all" } else { rest };
        if let Some(out) = crate::cmd::turn_driver::fold_session_step(target) {
            crate::out_println!("{out}");
        } else {
            crate::out_println!("No steps recorded in this session.");
        }
        return true;
    }
    false
}

pub(super) fn repl_workspace_context() -> &'static Result<flm_agent::SharedWorkspaceContext, String>
{
    static REPL_WS_CTX: std::sync::OnceLock<Result<flm_agent::SharedWorkspaceContext, String>> =
        std::sync::OnceLock::new();
    REPL_WS_CTX.get_or_init(|| {
        let cwd = std::env::current_dir().map_err(|err| {
            format!("Failed to read current_dir for REPL workspace context: {err}")
        })?;
        let ctx = flm_agent::WorkspaceContext::new(&cwd).map_err(|err| {
            format!(
                "Failed to initialize WorkspaceContext at {}: {err}",
                cwd.display()
            )
        })?;
        Ok(flm_agent::SharedWorkspaceContext::new(ctx))
    })
}
