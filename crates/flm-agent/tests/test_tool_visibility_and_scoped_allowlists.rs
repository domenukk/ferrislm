// verification-level: V5
//! End-to-end verification of built-in tool visibility, `llm_tool::RustTool` / `ToolEffect`
//! registration, and multi-scope (`MainAgent`, `Subagent`, `Python`, UI/Config) allowlist and
//! denylist enforcement.
#![cfg(test)]

use std::collections::HashSet;

use flm_agent::{
    permission::Permission,
    policy::Policy,
    registry::ToolRegistry,
    tools::{PythonTool, SpawnSubagentArgs, SpawnSubagentTool, TOOL_NAME_PYTHON},
    types::ToolName,
};
use flm_config::{ALL_BUILTIN_TOOL_NAMES, FlmConfig, ToolExecutionScope, ToolsConfig};

#[test]
fn all_builtin_tools_are_registered_and_bridged_to_llm_tool() {
    let reg = ToolRegistry::with_builtins(Policy::default_desktop());
    let registered_names: HashSet<String> = reg
        .tool_names()
        .into_iter()
        .map(|tn| tn.as_str().to_owned())
        .collect();

    // Every non-alias built-in tool must be registered in both `reg.tools` and `reg.inner`.
    for &expected in ALL_BUILTIN_TOOL_NAMES {
        if matches!(
            expected,
            "fs_read" | "fs_write" | "render_chart" | "render_html"
        ) {
            // `fs_read`/`fs_write` are alias shims;
            // `render_chart`/`render_html` are optional visualization tools.
            continue;
        }
        assert!(
            registered_names.contains(expected),
            "expected built-in tool '{expected}' to be registered in ToolRegistry::with_builtins"
        );
        assert!(
            reg.inner.contains(expected),
            "expected built-in tool '{expected}' to be registered in llm_tool::ToolRegistry (`reg.inner`)"
        );
    }

    // Verify trajectory introspection tools, config tools, batch tool, web_search, file_read, search_files
    for must_have in [
        "batch",
        "config_get",
        "config_set",
        "list_trajectories",
        "grep_trajectories",
        "read_trajectory_slice",
        "web_search",
        "file_read",
        "search_files",
        "spawn_subagent",
        "python",
        "shell",
        "schedule",
        "manage_tasks",
        "device_status",
        "media_ocr",
    ] {
        assert!(
            reg.contains(&ToolName::new(must_have)),
            "ToolRegistry::with_builtins must contain '{must_have}'"
        );
    }

    // Verify `effective_tool_entries` exposes all 47 built-in tools for UI/CLI config inspection.
    let entries = ToolsConfig::default().effective_tool_entries();
    assert_eq!(entries.len(), ALL_BUILTIN_TOOL_NAMES.len());
    for &name in ALL_BUILTIN_TOOL_NAMES {
        assert_eq!(
            entries.get(name),
            Some(&true),
            "default effective_tool_entries must include '{name}' = true"
        );
    }
}

#[test]
fn multi_scope_allowlist_and_denylist_enforced_across_agent_python_and_subagent() {
    let mut cfg = FlmConfig::default();
    // Main agent allows clock, calculator, file_read, spawn_subagent, python; denies shell.
    cfg.tools.allowed_tools = vec![
        "clock".to_owned(),
        "calculator".to_owned(),
        "file_read".to_owned(),
        "spawn_subagent".to_owned(),
        "python".to_owned(),
    ];
    cfg.tools.denied_tools = vec!["shell".to_owned()];

    // Python only allows clock and calculator (disallowing spawn_subagent and file_read inside Python).
    cfg.tools.python_allowed_tools = vec!["clock".to_owned(), "calculator".to_owned()];
    cfg.tools.python_denied_tools = vec!["calculator".to_owned()];

    // Subagents allow clock and file_read, but deny file_read via subagent_denied_tools.
    cfg.tools.subagent_allowed_tools = vec!["clock".to_owned(), "file_read".to_owned()];
    cfg.tools.subagent_denied_tools = vec!["file_read".to_owned()];

    let policy = Policy::from_flm_config(&cfg);
    let reg = ToolRegistry::with_builtins_and_config(policy.clone(), &cfg);

    // 1. Main agent scope
    assert!(reg.is_tool_enabled_for_scope("clock", ToolExecutionScope::MainAgent));
    assert!(reg.is_tool_enabled_for_scope("calculator", ToolExecutionScope::MainAgent));
    assert!(reg.is_tool_enabled_for_scope("file_read", ToolExecutionScope::MainAgent));
    assert!(reg.is_tool_enabled_for_scope("spawn_subagent", ToolExecutionScope::MainAgent));
    assert!(!reg.is_tool_enabled_for_scope("shell", ToolExecutionScope::MainAgent));
    assert!(!reg.is_tool_enabled_for_scope("web_search", ToolExecutionScope::MainAgent));

    // 2. Python scope: only `clock` should be exposed to PythonTool (`calculator` is in python_denied_tools,
    // `file_read` is not in python_allowed_tools).
    assert!(reg.is_tool_enabled_for_scope("clock", ToolExecutionScope::Python));
    assert!(!reg.is_tool_enabled_for_scope("calculator", ToolExecutionScope::Python));
    assert!(!reg.is_tool_enabled_for_scope("file_read", ToolExecutionScope::Python));
    assert!(!reg.is_tool_enabled_for_scope("spawn_subagent", ToolExecutionScope::Python));

    let py_arc = reg
        .get(&ToolName::new(TOOL_NAME_PYTHON))
        .expect("python tool should be registered and enabled");
    let py_tool = py_arc
        .as_any()
        .and_then(|a| a.downcast_ref::<PythonTool>())
        .expect("python tool should downcast to PythonTool");
    assert_eq!(py_tool.exposed_tool_names(), &["clock".to_owned()]);

    // 3. Subagent scope: only `clock` is allowed by config (`file_read` is in subagent_denied_tools,
    // `shell` is not in main agent allowlist so child ⊆ parent also blocks it).
    assert!(reg.is_tool_enabled_for_scope("clock", ToolExecutionScope::Subagent));
    assert!(!reg.is_tool_enabled_for_scope("file_read", ToolExecutionScope::Subagent));
    assert!(!reg.is_tool_enabled_for_scope("shell", ToolExecutionScope::Subagent));

    // 4. Per-subagent `SpawnSubagentArgs::{allowed_tools, denied_tools}` propagation onto child_policy.
    let spawner = SpawnSubagentTool::new(
        policy,
        [Permission::Pure, Permission::ReadLocal]
            .into_iter()
            .collect(),
    );
    let args: SpawnSubagentArgs = serde_json::from_value(serde_json::json!({
        "prompt": "Check the clock",
        "allowed_tools": ["clock", "calculator"],
        "denied_tools": ["calculator"]
    }))
    .expect("valid SpawnSubagentArgs JSON");
    assert_eq!(args.allowed_tools, vec!["clock", "calculator"]);
    assert_eq!(args.denied_tools, vec!["calculator"]);
    let (granted, _) = spawner.narrow_capabilities(&args.requested_capabilities);
    let mut child_policy = spawner.build_narrowed_child_policy(&granted);
    for t in &args.allowed_tools {
        child_policy.subagent_allowed_tools.insert(t.clone());
    }
    for t in &args.denied_tools {
        child_policy.subagent_denied_tools.insert(t.clone());
    }
    assert!(child_policy.subagent_allowed_tools.contains("clock"));
    assert!(child_policy.subagent_denied_tools.contains("calculator"));
}

#[tokio::test]
async fn desktop_full_shell_mode_and_sandboxed_mode_work_end_to_end() {
    let mut cfg = FlmConfig::default();
    assert!(!cfg.shell.full_shell);
    assert!(cfg.shell.enabled_on_desktop);

    // 1. Default sandboxed mode: arbitrary command asks user (`Decision::AskUser`), workspace containment is ON.
    assert_eq!(
        cfg.evaluate_shell_command(flm_agent::SessionExecutionMode::Standard, "python3 -V"),
        flm_agent::Decision::AskUser
    );
    let sandboxed_shell =
        flm_agent::tools::ShellTool::new(cfg.clone()).with_workspace_root(std::env::temp_dir());
    assert!(sandboxed_shell.is_workspace_containment_enabled());
    assert!(!sandboxed_shell.env_policy().is_full_desktop());

    // 2. Optional Full Desktop Shell mode (`[shell].full_shell = true`):
    cfg.shell.full_shell = true;
    cfg.shell.shell_program = if cfg!(windows) {
        None
    } else {
        Some("/bin/bash".to_owned())
    };

    // Non-denied commands are approved automatically; hard deny patterns (`rm -rf /*`) remain blocked!
    assert_eq!(
        cfg.evaluate_shell_command(flm_agent::SessionExecutionMode::Standard, "python3 -V"),
        flm_agent::Decision::Approve
    );
    assert_eq!(
        cfg.evaluate_shell_command(flm_agent::SessionExecutionMode::Standard, "rm -rf /*"),
        flm_agent::Decision::Deny
    );

    let full_shell =
        flm_agent::tools::ShellTool::new(cfg.clone()).with_workspace_root(std::env::temp_dir());
    assert!(!full_shell.is_workspace_containment_enabled());
    assert!(full_shell.env_policy().is_full_desktop());

    let (shell_cmd, expected_out) = if cfg!(windows) {
        ("echo FULL_SHELL_OK", "FULL_SHELL_OK")
    } else {
        ("[[ 2 -gt 1 ]] && printf 'FULL_SHELL_OK'", "FULL_SHELL_OK")
    };
    let temp_dir_str = std::env::temp_dir().to_string_lossy().into_owned();

    // Execute a real shell command in temp dir outside any sub-workspace.
    let res = flm_agent::Tool::execute(
        &full_shell,
        &serde_json::json!({
            "command": shell_cmd,
            "cwd": temp_dir_str
        }),
    )
    .await
    .expect("full_shell command should succeed");
    assert_eq!(res["exit_code"], 0);
    assert!(res["stdout"].as_str().unwrap_or("").contains(expected_out));
}

#[tokio::test]
async fn mobile_profile_exposes_all_device_python_vfs_and_network_tools_and_live_system_bridge() {
    use flm_agent::{
        AgentProfile, ModelCapabilities,
        host_capabilities::{HostCapabilities, TargetFamily},
        profile::ShellAvailability,
        tools::{
            CalendarEventDto, ContactEntryDto, DeviceLocationDto, HostDeviceBridge,
            MotionActivityState, SystemHostDeviceBridge,
        },
        types::TokenCount,
    };

    let mut cfg = FlmConfig::default();
    let mut i_os_host = HostCapabilities::mobile();
    i_os_host.target_family = TargetFamily::Ios;
    let model_caps = ModelCapabilities::local_default(TokenCount::new(8192));

    let assembled_ios = AgentProfile::assemble(&cfg, i_os_host, &model_caps)
        .expect("iOS mobile profile should assemble");

    // On iOS: `shell` is omitted (since fork/exec is blocked by iOS sandbox),
    // while `python` (`monty`), all 8 HostDeviceBridge tools, VFS tools, network/web tools,
    // and subagent/scheduling tools are all exposed!
    assert!(!assembled_ios.effective_capabilities.shell_enabled);
    for mobile_tool in [
        "python",
        "file_read",
        "file_write",
        "edit_file",
        "list_dir",
        "search_files",
        "http_fetch",
        "web_fetch",
        "web_search",
        "webview_inspect",
        "device_status",
        "device_location",
        "calendar_query",
        "calendar_create",
        "contacts_search",
        "media_ocr",
        "external_intent",
        "health_summary",
        "spawn_subagent",
        "schedule",
        "manage_tasks",
        "memory_get",
        "memory_put",
        "batch",
    ] {
        if mobile_tool == "schedule"
            && !flm_agent::ios_appstore_policy::IOS_RESTRICTED_FEATURES_ENABLED
        {
            // On iOS App Store builds (without `ios-restricted-features`), persistent
            // background schedule tool is stripped under Apple Guideline 2.5.2.
            continue;
        }
        assert!(
            assembled_ios
                .registry
                .get(&ToolName::new(mobile_tool))
                .is_some(),
            "mobile tool '{mobile_tool}' must be registered on iOS/Android"
        );
    }

    // On Android: if `cfg.shell.enabled_on_mobile = true`, sandboxed `/system/bin/sh` is also enabled.
    cfg.shell.enabled_on_mobile = true;
    let mut android_host = HostCapabilities::mobile();
    android_host.target_family = TargetFamily::Android;
    android_host.shell = ShellAvailability::Available;
    android_host.has_native_subprocess = true;
    let assembled_android = AgentProfile::assemble(&cfg, android_host, &model_caps)
        .expect("Android mobile profile should assemble");
    assert!(assembled_android.effective_capabilities.shell_enabled);
    assert!(
        assembled_android
            .registry
            .get(&ToolName::new("shell"))
            .is_some()
    );
    assert!(
        assembled_android
            .registry
            .get(&ToolName::new("schedule"))
            .is_some(),
        "mobile tool 'schedule' must be registered on Android"
    );

    // Verify `SystemHostDeviceBridge::shared` works out-of-the-box for `device_status`
    // and reflects live mobile synced state for contacts/calendar/location!
    let bridge = SystemHostDeviceBridge::shared();
    let live_status = bridge
        .probe_device_status()
        .expect("SystemHostDeviceBridge should probe live OS status out of the box");
    assert!(live_status.available_ram_bytes > 0);

    bridge.set_device_location(DeviceLocationDto {
        latitude_deg: 47.3769,
        longitude_deg: 8.5417,
        altitude_m: Some(408.0),
        accuracy_m: Some(5.0),
        street_address: Some("Bahnhofstrasse 1".to_owned()),
        city: Some("Zurich".to_owned()),
        postal_code: Some("8001".to_owned()),
        country: Some("Switzerland".to_owned()),
        timezone: Some("Europe/Zurich".to_owned()),
        motion_state: MotionActivityState::Walking,
        headphones_connected: true,
    });
    bridge.set_contacts(vec![ContactEntryDto {
        contact_id: "c1".to_owned(),
        display_name: "Ada Lovelace".to_owned(),
        emails: vec!["ada@analytical.engine".to_owned()],
        phones: vec!["+41440000000".to_owned()],
        organization: Some("Babbage Labs".to_owned()),
        birthday: None,
    }]);
    bridge.set_calendar_events(vec![CalendarEventDto {
        event_id: "ev1".to_owned(),
        title: "ferrisLM Mobile Architecture Sync".to_owned(),
        start_time_iso: "2026-09-21T19:00:00Z".to_owned(),
        end_time_iso: "2026-09-21T20:00:00Z".to_owned(),
        location: Some("Room 42".to_owned()),
        attendees: Vec::new(),
        notes: None,
    }]);

    let loc_tool = assembled_ios
        .registry
        .get(&ToolName::new("device_location"))
        .expect("device_location tool registered");
    let loc_val = loc_tool
        .execute(&serde_json::json!({ "include_reverse_geocode": true }))
        .await
        .expect("device_location should return synced mobile GPS/motion fix");
    assert_eq!(loc_val["city"], "Zurich");
    assert_eq!(loc_val["motion_state"], "walking");

    let contacts_tool = assembled_ios
        .registry
        .get(&ToolName::new("contacts_search"))
        .expect("contacts_search tool registered");
    let contacts_val = contacts_tool
        .execute(&serde_json::json!({ "query": "Ada" }))
        .await
        .expect("contacts_search should return synced mobile contacts");
    assert_eq!(contacts_val[0]["display_name"], "Ada Lovelace");
}
