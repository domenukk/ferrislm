// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L84.J.1`: Unified `[keybindings]` schema in `agent.toml`,
//! multi-layer precedence merge, lossless Claude Code 17-context `keybindings.json` importer,
//! reserved safety key locks (`Ctrl+C` / `Ctrl+D`), and `$TMUX` / `$STY` environment diagnostics.
#![cfg(test)]

use std::fs;

use flm_config::{
    ChordBindingSpec, CliOverrides, ConfigLoader, EnvProbe, FlmConfig, KeyAction, KeyContext,
    KeyHostPlatform, KeybindingConfig, KeybindingDiagnostic, KeystrokeChord,
};

#[test]
fn parses_agent_toml_keybindings_and_resolves_platform_chords() {
    let raw_toml = r#"
schema_version = 1

[keybindings]
vim_mode = true
chord_timeout_ms = 750
double_tap_window_ms = 350
double_sigint_exit_window_ms = 1800

[keybindings.chat]
chat_external_editor = ["ctrl+g", "ctrl+x ctrl+e"]
chat_stash_push = "none"
chat_submit = "ctrl+enter"

[keybindings.global]
app_command_palette = "primary+p"
"#;

    let cfg = FlmConfig::from_toml(raw_toml).expect("valid keybindings section should parse");
    assert!(cfg.keybindings.vim_mode);
    assert_eq!(cfg.keybindings.chord_timeout_ms, 750);
    assert_eq!(cfg.keybindings.double_tap_window_ms, 350);
    assert_eq!(cfg.keybindings.double_sigint_exit_window_ms, 1800);

    let chat_linux = cfg
        .keybindings
        .resolved_action_chords(KeyContext::Chat, KeyHostPlatform::LinuxOrWindowsGui);
    assert!(
        !chat_linux.contains_key(&KeyAction::ChatStashPush),
        "'none' must unbind default Ctrl+S stash push"
    );
    assert_eq!(
        chat_linux.get(&KeyAction::ChatSubmit),
        Some(&vec![KeystrokeChord::parse("ctrl+enter").expect("chord")])
    );

    let global_mac = cfg
        .keybindings
        .resolved_action_chords(KeyContext::Global, KeyHostPlatform::MacOsGui);
    assert_eq!(
        global_mac.get(&KeyAction::AppCommandPalette),
        Some(&vec![KeystrokeChord::parse("meta+p").expect("mac chord")]),
        "primary+p must resolve to meta+p on MacOsGui"
    );

    let global_cli = cfg
        .keybindings
        .resolved_action_chords(KeyContext::Global, KeyHostPlatform::TerminalCli);
    assert_eq!(
        global_cli.get(&KeyAction::AppCommandPalette),
        Some(&vec![KeystrokeChord::parse("ctrl+p").expect("cli chord")]),
        "primary+p must resolve to ctrl+p on TerminalCli"
    );
}

#[test]
fn merges_keybindings_across_user_global_and_workspace_layers() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let user_file = tmp.path().join("user_agent.toml");
    let workspace_file = tmp.path().join("workspace_agent.toml");

    fs::write(
        &user_file,
        r#"
[keybindings]
vim_mode = true

[keybindings.chat]
chat_external_editor = "ctrl+g"
chat_stash_push = "ctrl+s"
"#,
    )
    .expect("write user_agent.toml");

    fs::write(
        &workspace_file,
        r#"
[keybindings.chat]
chat_stash_push = "none"
chat_cycle_mode = "alt+m"
"#,
    )
    .expect("write workspace_agent.toml");

    let resolved = ConfigLoader::from_layer_paths(flm_config::store::LayerPaths {
        system: None,
        user: Some(user_file),
        workspace: Some(workspace_file),
    })
    .with_cli_overrides(Some(CliOverrides::default()))
    .load()
    .expect("layer merge should succeed");

    assert!(resolved.config.keybindings.vim_mode);
    assert_eq!(
        resolved.config.keybindings.chat.get("chat_external_editor"),
        Some(&ChordBindingSpec::Single("ctrl+g".to_owned()))
    );
    assert_eq!(
        resolved.config.keybindings.chat.get("chat_stash_push"),
        Some(&ChordBindingSpec::Single("none".to_owned()))
    );
    assert_eq!(
        resolved.config.keybindings.chat.get("chat_cycle_mode"),
        Some(&ChordBindingSpec::Single("alt+m".to_owned()))
    );
}

#[test]
fn imports_all_17_claude_code_contexts_losslessly_with_null_unbinding() {
    let claude_json = r#"
{
  "bindings": [
    { "context": "Global", "bindings": { "ctrl+k": "app:openCommandPalette", "ctrl+l": null } },
    { "context": "Chat", "bindings": { "ctrl+x ctrl+e": "chat:externalEditor", "shift+tab": "chat:cycleMode" } },
    { "context": "Autocomplete", "bindings": { "tab": "autocomplete:accept" } },
    { "context": "Confirmation", "bindings": { "y": "confirm:yes", "n": "confirm:no", "a": "confirm:always" } },
    { "context": "HistorySearch", "bindings": { "ctrl+r": "historySearch:next" } },
    { "context": "Transcript", "bindings": { "ctrl+e": "transcript:expandAll" } },
    { "context": "DiffDialog", "bindings": { "l": "diff:nextFile", "h": "diff:previousFile" } },
    { "context": "MessageSelector", "bindings": { "1": "rewind_mode_both" } },
    { "context": "Select", "bindings": { "j": "select:next", "k": "select:previous" } },
    { "context": "ModelPicker", "bindings": { "enter": "modelPicker:accept" } },
    { "context": "ThemePicker", "bindings": { "escape": "select:dismiss" } },
    { "context": "Settings", "bindings": { "escape": "settings:close" } },
    { "context": "Help", "bindings": { "escape": "help:dismiss" } },
    { "context": "Tabs", "bindings": { "tab": "tabs:next" } },
    { "context": "Plugin", "bindings": { "space": "plugin:toggle" } },
    { "context": "Attachments", "bindings": { "backspace": "attachments:remove" } },
    { "context": "Task", "bindings": { "ctrl+b": "task:background" } },
    { "context": "Footer", "bindings": { "ctrl+t": "app:toggleTodos" } }
  ]
}
"#;

    let (cfg, diagnostics) = KeybindingConfig::from_claude_code_json(claude_json)
        .expect("all 17 Claude Code contexts + Footer must import cleanly");
    assert_eq!(diagnostics.len(), 0);

    let global_map = cfg.resolved_action_chords(KeyContext::Global, KeyHostPlatform::TerminalCli);
    assert!(
        !global_map.contains_key(&KeyAction::AppClearScreen),
        "null on ctrl+l in Global must unbind AppClearScreen"
    );
    assert_eq!(
        global_map.get(&KeyAction::AppCommandPalette),
        Some(&vec![KeystrokeChord::parse("ctrl+k").expect("ctrl+k")])
    );

    let chat_map = cfg.resolved_action_chords(KeyContext::Chat, KeyHostPlatform::TerminalCli);
    assert_eq!(
        chat_map.get(&KeyAction::ChatExternalEditor),
        Some(&vec![
            KeystrokeChord::parse("ctrl+x ctrl+e").expect("chord")
        ])
    );
    assert_eq!(
        chat_map.get(&KeyAction::TaskBackground),
        Some(&vec![KeystrokeChord::parse("ctrl+b").expect("ctrl+b")])
    );
}

#[test]
fn rejects_unbinding_or_reassignments_of_reserved_ctrl_c_and_ctrl_d() {
    let unbind_ctrl_c_toml = r#"
[keybindings.global]
app_interrupt = "none"
"#;
    let err = FlmConfig::from_toml(unbind_ctrl_c_toml)
        .expect_err("unbinding app_interrupt (Ctrl+C) must be rejected");
    assert!(
        err.to_string().contains("app_interrupt"),
        "unexpected error: {err}"
    );

    let hijack_ctrl_d_toml = r#"
[keybindings.chat]
chat_submit = "ctrl+d"
"#;
    let err2 = FlmConfig::from_toml(hijack_ctrl_d_toml)
        .expect_err("reassigning Ctrl+D to chat_submit must be rejected");
    assert!(
        err2.to_string().contains("Ctrl+D"),
        "unexpected error: {err2}"
    );

    let claude_unbind_ctrl_c = r#"
{
  "bindings": [
    { "context": "Global", "bindings": { "ctrl+c": null } }
  ]
}
"#;
    let err3 = KeybindingConfig::from_claude_code_json(claude_unbind_ctrl_c)
        .expect_err("Claude Code null unbind of ctrl+c must be rejected");
    assert!(err3.to_string().contains("Ctrl+C"));
}

#[test]
fn diagnoses_tmux_and_gnu_screen_prefix_collisions() {
    let mut cfg = KeybindingConfig::default();
    cfg.chat.insert(
        "chat_stash_push".to_owned(),
        ChordBindingSpec::Single("ctrl+a".to_owned()),
    );

    let probe = EnvProbe {
        is_tmux: true,
        is_gnu_screen: true,
        is_unix_tty: true,
        platform: KeyHostPlatform::TerminalCli,
    };
    let diags = cfg.diagnose_environment(&probe);
    assert!(
        diags.iter().any(|d| matches!(
            d,
            KeybindingDiagnostic::TmuxPrefixConflict {
                context: KeyContext::Chat,
                action: KeyAction::TaskBackground,
                ..
            }
        )),
        "must flag default ctrl+b fallback in TaskBackground under $TMUX: {diags:?}"
    );
    assert!(
        diags.iter().any(|d| matches!(
            d,
            KeybindingDiagnostic::GnuScreenPrefixConflict {
                context: KeyContext::Chat,
                action: KeyAction::ChatStashPush,
                ..
            }
        )),
        "must flag ctrl+a under $STY: {diags:?}"
    );
}
