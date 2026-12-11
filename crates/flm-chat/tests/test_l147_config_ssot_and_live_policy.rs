// verification-level: V5
//! Integration tests for `L147.A.1`:
//! 1. Full `FlmConfig` startup hydration in `ChatApp::open` (`[policy]`, `[sandbox]`, `[web_sandbox]`,
//!    `[tools]`, `[execution]`, `[permissions]`).
//! 2. Live `Policy` hot-reload on `ConfigService` updates and deterministic conflict resolution
//!    between `[policy.tool_overrides]` and `[permissions.<tool>]` (`Deny > AskUser > Approve`).
//! 3. `WebSandboxConfig` schema deduplication (`From`/`Into` conversions + `WebviewTool` wiring)
//!    and `retention_days` `SSoT` (`[session].retention_days` primary, `[storage].retention_days` fallback).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{
    Decision, Permission,
    tools::{
        webview_backend::{WebSandboxBackendPreference, WebSandboxConfig},
        webview_js_hooks::WebviewTool,
    },
    types::ToolName,
};
use flm_chat::{ChatApp, ChatConfig, MockBackend, PresetId};
use flm_config::{
    HotReloadOutcome, SessionExecutionMode, WebSandboxBackendModeConfig, WebSandboxTomlConfig,
};

const TOOL_HTTP_FETCH: &str = "http_fetch";
const TOOL_CALCULATOR: &str = "calculator";
const TOOL_SHELL: &str = "shell";
const TOOL_BASH: &str = "bash";
const TOOL_FILE_WRITE: &str = "file_write";
const SECS_PER_DAY: u64 = 86_400;

#[tokio::test]
async fn test_chat_app_open_hydrates_all_flm_config_sections_from_snapshot()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let custom_workspace = temp.path().join("custom_sandbox_root");
    std::fs::create_dir_all(&custom_workspace)?;
    let custom_ws_str = custom_workspace.to_string_lossy().replace('\\', "/");

    let toml_body = format!(
        r#"
[execution]
default_mode = "standard"

[policy]
network = "deny"
write_local = "ask_user"
max_tool_memory_mb = 512
max_python_suspensions = 12

[policy.tool_overrides]
calculator = "ask_user"

[sandbox]
app_local_root = "{custom_ws_str}"
allow_app_local_writes_in_standard = false
allowed_origins = ["https://docs.rs"]

[web_sandbox]
backend_mode = "cdp_chrome"
cdp_endpoint = "http://127.0.0.1:9222"
user_data_dir = "/tmp/flm-cdp-profile"
playwright_executable_path = "/usr/bin/chromium"
custom_init_scripts = ["window.__FLM_HOOK = 1;"]
allow_js_eval = false
allow_external_navigation = true
allow_custom_host_apis = true

[tools]
denied_tools = ["calculator"]
allow_agent_config_edit = false

[permissions.bash]
"*" = "ask"
"cargo test*" = "allow"
"rm -rf *" = "deny"
"#
    );
    std::fs::write(
        temp.path().join(flm_config::CONFIG_FILE_NAME),
        toml_body.as_bytes(),
    )?;

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 500));
    let cfg = ChatConfig::new(temp.path());
    let app = ChatApp::open(cfg, backend).await?;

    let hydrated = &app.inner().config.agent_config;
    assert_eq!(
        hydrated.execution.default_mode,
        SessionExecutionMode::Standard
    );
    assert_eq!(hydrated.policy.network, Decision::Deny);
    assert_eq!(hydrated.policy.write_local, Decision::AskUser);
    assert_eq!(hydrated.policy.max_tool_memory_mb, 512);
    assert_eq!(hydrated.policy.max_python_suspensions, 12);
    assert_eq!(hydrated.sandbox.app_local_root, custom_ws_str);
    assert!(!hydrated.sandbox.allow_app_local_writes_in_standard);
    assert_eq!(
        hydrated.sandbox.allowed_origins,
        vec!["https://docs.rs".to_owned()]
    );
    assert_eq!(app.inner().config.workdir, custom_workspace);
    assert!(!hydrated.tools.allow_agent_config_edit);
    assert!(!hydrated.tools.is_tool_enabled(TOOL_CALCULATOR));

    let policy = app.inner().policy.read().await;
    assert!(policy.deny.contains(&Permission::Network));
    assert!(policy.ask.contains(&Permission::WriteLocal));
    assert_eq!(
        policy.max_tool_memory_bytes,
        512 * usize::try_from(flm_common::constants::MIB)?
    );
    assert_eq!(policy.max_python_suspensions, 12);
    assert!(!policy.allow_agent_config_edit);
    assert_eq!(
        policy.evaluate_permission_matrix(TOOL_BASH, "rm -rf /tmp/foo"),
        Some(Decision::Deny)
    );
    assert_eq!(
        policy.evaluate_permission_matrix(TOOL_BASH, "cargo test --workspace"),
        Some(Decision::Approve)
    );
    drop(policy);

    let tools = app.inner().tools();
    assert!(!tools.is_tool_enabled(TOOL_CALCULATOR));
    assert_eq!(
        tools.check_permission(&ToolName::new(TOOL_HTTP_FETCH), None)?,
        Decision::Deny
    );
    assert_eq!(
        tools.check_permission(&ToolName::new(TOOL_FILE_WRITE), None)?,
        Decision::AskUser
    );

    let wv_cfg = tools
        .webview_sandbox_config()
        .ok_or("webview_inspect tool should expose WebSandboxConfig")?;
    assert_eq!(
        wv_cfg.backend_mode,
        WebSandboxBackendPreference::PlaywrightHeadless
    );
    assert_eq!(
        wv_cfg.cdp_endpoint.as_deref(),
        Some("http://127.0.0.1:9222")
    );
    assert_eq!(
        wv_cfg.user_data_dir.as_deref(),
        Some(std::path::Path::new("/tmp/flm-cdp-profile"))
    );
    assert_eq!(
        wv_cfg.playwright_executable_path.as_deref(),
        Some("/usr/bin/chromium")
    );
    assert_eq!(
        wv_cfg.custom_init_scripts,
        vec!["window.__FLM_HOOK = 1;".to_owned()]
    );
    assert!(!wv_cfg.allow_js_eval);
    assert!(wv_cfg.allow_external_navigation);
    assert!(wv_cfg.allow_custom_host_apis);

    Ok(())
}

#[tokio::test]
async fn test_live_policy_hot_reload_and_decision_max_conflict_resolution()
-> Result<(), Box<dyn std::error::Error>> {
    let temp = tempfile::tempdir()?;
    let config_path = temp.path().join(flm_config::CONFIG_FILE_NAME);
    std::fs::write(
        &config_path,
        r#"
[policy]
network = "ask_user"
"#,
    )?;

    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 500));
    let app = ChatApp::open(ChatConfig::new(temp.path()), backend).await?;

    assert_eq!(
        app.inner()
            .tools()
            .check_permission(&ToolName::new(TOOL_HTTP_FETCH), None)?,
        Decision::AskUser
    );
    assert_eq!(
        app.inner()
            .tools()
            .check_permission(&ToolName::new(TOOL_CALCULATOR), None)?,
        Decision::Approve
    );

    // Hot-reload 1: tighten network to deny and introduce conflicting [policy.tool_overrides] vs [permissions.<tool>]
    // Case A: [policy.tool_overrides] bash = "approve" vs [permissions.bash] "*" = "deny" -> Decision::Deny wins
    // Case B: [policy.tool_overrides] calculator = "ask_user" vs [permissions.calculator] "*" = "allow" -> Decision::AskUser wins
    std::fs::write(
        &config_path,
        r#"
[policy]
network = "deny"

[policy.tool_overrides]
bash = "approve"
calculator = "ask_user"

[permissions.bash]
"*" = "deny"

[permissions.calculator]
"*" = "allow"
"#,
    )?;
    let _snap = app
        .config_service()
        .hot_reload()
        .reload_from_disk_if_changed()?
        .ok_or("expected config change on disk")?;

    let tools = app.inner().tools();
    assert_eq!(
        tools.check_permission(&ToolName::new(TOOL_HTTP_FETCH), None)?,
        Decision::Deny
    );
    assert_eq!(
        tools.check_permission(&ToolName::new(TOOL_SHELL), None)?,
        Decision::Deny
    );
    assert_eq!(
        tools.check_permission(&ToolName::new(TOOL_CALCULATOR), None)?,
        Decision::AskUser
    );

    let live_policy = app.inner().policy.read().await;
    assert!(live_policy.deny.contains(&Permission::Network));
    assert_eq!(
        live_policy.overrides.get(&ToolName::new(TOOL_SHELL)),
        Some(&Decision::Deny)
    );
    assert_eq!(
        live_policy.overrides.get(&ToolName::new(TOOL_CALCULATOR)),
        Some(&Decision::AskUser)
    );
    drop(live_policy);

    // Hot-reload 2: reverse conflict where [policy.tool_overrides] shell = "deny" and [permissions.bash] "*" = "allow"
    std::fs::write(
        &config_path,
        r#"
[policy.tool_overrides]
shell = "deny"

[permissions.bash]
"*" = "allow"
"#,
    )?;
    let reloaded = app
        .config_service()
        .hot_reload()
        .reload_from_disk_if_changed()?
        .ok_or("expected second config change on disk")?;
    assert_eq!(
        reloaded.config.permissions.evaluate(TOOL_BASH, "ls -la"),
        Some(Decision::Deny)
    );
    assert_eq!(
        app.inner()
            .tools()
            .check_permission(&ToolName::new(TOOL_SHELL), None)?,
        Decision::Deny
    );
    assert_eq!(
        app.inner()
            .policy
            .read()
            .await
            .evaluate_permission_matrix(TOOL_SHELL, "ls -la"),
        Some(Decision::Deny)
    );

    Ok(())
}

#[tokio::test]
async fn test_web_sandbox_config_ssot_and_retention_days_precedence()
-> Result<(), Box<dyn std::error::Error>> {
    // 0. Default backend_mode is `Auto` and preserves `WebSandboxBackendPreference::Auto` across SSoT
    let default_toml = WebSandboxTomlConfig::default();
    assert_eq!(default_toml.backend_mode, WebSandboxBackendModeConfig::Auto);
    let default_runtime = WebSandboxConfig::from(&default_toml);
    assert_eq!(
        default_runtime.backend_mode,
        WebSandboxBackendPreference::Auto
    );
    assert_eq!(WebSandboxTomlConfig::from(&default_runtime), default_toml);
    let explicit_dom =
        WebSandboxTomlConfig::new().with_backend_mode(WebSandboxBackendModeConfig::PureRustHtmlDom);
    assert_eq!(
        WebSandboxConfig::from(&explicit_dom).backend_mode,
        WebSandboxBackendPreference::EmbeddedDomEngine
    );
    assert_eq!(
        WebSandboxTomlConfig::from(&WebSandboxConfig::from(&explicit_dom)),
        explicit_dom
    );

    // 1. Bidirectional From/Into conversion between WebSandboxTomlConfig and WebSandboxConfig
    let toml_cfg = WebSandboxTomlConfig::new()
        .with_backend_mode(WebSandboxBackendModeConfig::Playwright)
        .with_cdp_endpoint("ws://127.0.0.1:9333/devtools/browser/1")
        .with_user_data_dir("/var/tmp/flm-browser")
        .with_playwright_executable_path("/opt/chromium/chrome")
        .with_custom_init_scripts(vec![
            "window.__INIT_A = true;".to_owned(),
            "window.__INIT_B = 42;".to_owned(),
        ])
        .with_allow_js_eval(false)
        .with_allow_external_navigation(true)
        .with_allow_custom_host_apis(true);

    let runtime_cfg = WebSandboxConfig::from(&toml_cfg);
    assert_eq!(
        runtime_cfg.backend_mode,
        WebSandboxBackendPreference::PlaywrightHeadless
    );
    assert_eq!(
        runtime_cfg.cdp_endpoint.as_deref(),
        Some("ws://127.0.0.1:9333/devtools/browser/1")
    );
    assert_eq!(
        runtime_cfg.user_data_dir.as_deref(),
        Some(std::path::Path::new("/var/tmp/flm-browser"))
    );
    assert_eq!(
        runtime_cfg.playwright_executable_path.as_deref(),
        Some("/opt/chromium/chrome")
    );
    assert_eq!(
        runtime_cfg.custom_init_scripts,
        vec![
            "window.__INIT_A = true;".to_owned(),
            "window.__INIT_B = 42;".to_owned()
        ]
    );
    assert!(!runtime_cfg.allow_js_eval);
    assert!(runtime_cfg.allow_external_navigation);
    assert!(runtime_cfg.allow_custom_host_apis);

    let roundtrip_toml = WebSandboxTomlConfig::from(&runtime_cfg);
    assert_eq!(roundtrip_toml, toml_cfg);

    // Verify WebviewTool alias and live hot-reload via ConfigService
    let temp = tempfile::tempdir()?;
    let backend = Arc::new(MockBackend::new(vec!["ok".to_owned()], 500));
    let app = ChatApp::open(ChatConfig::new(temp.path()), backend.clone()).await?;
    let outcome = app.config_service().hot_reload().apply_agent_toml_edit(
        r#"
[web_sandbox]
backend_mode = "cdp_chrome"
cdp_endpoint = "http://127.0.0.1:9555"
custom_init_scripts = ["window.__LIVE = true;"]
"#,
    );
    assert!(matches!(outcome, HotReloadOutcome::Applied { .. }));
    let wv_tool: WebviewTool = app
        .inner()
        .tools()
        .webview_tool()
        .ok_or("expected registered WebviewTool")?;
    assert_eq!(
        wv_tool.sandbox_config().cdp_endpoint.as_deref(),
        Some("http://127.0.0.1:9555")
    );
    assert_eq!(
        wv_tool.sandbox_config().backend_mode,
        WebSandboxBackendPreference::PlaywrightHeadless
    );
    assert_eq!(
        wv_tool.sandbox_config().custom_init_scripts,
        vec!["window.__LIVE = true;".to_owned()]
    );

    // 2. retention_days SSoT: [session].retention_days is primary, [storage].retention_days is fallback
    let temp_both = tempfile::tempdir()?;
    std::fs::write(
        temp_both.path().join(flm_config::CONFIG_FILE_NAME),
        r"
[session]
retention_days = 14

[storage]
retention_days = 60
",
    )?;
    let app_both = ChatApp::open(ChatConfig::new(temp_both.path()), backend.clone()).await?;
    assert_eq!(app_both.inner().config.effective_retention_days(), 14);
    assert_eq!(
        app_both.inner().config.agent_config.session.retention_days,
        14
    );

    let _conv_id = app_both.create_conversation(PresetId::assistant()).await?;
    let base_secs = flm_chat::types::current_timestamp_secs();

    // At +7 days (< 14 days), conversation is retained
    let report_7d = app_both
        .run_maintenance_with_config(
            &app_both.inner().config.agent_config.session,
            base_secs + 7 * SECS_PER_DAY,
        )
        .await?;
    assert_eq!(report_7d.removed_conversations, 0);
    assert_eq!(
        app_both
            .conversations(flm_chat::Page::default())
            .await?
            .len(),
        1
    );

    // At +20 days (> 14 days, even though < 60 days), conversation is pruned by [session].retention_days
    let report_20d = app_both
        .run_maintenance_with_config(
            &app_both.inner().config.agent_config.session,
            base_secs + 20 * SECS_PER_DAY,
        )
        .await?;
    assert_eq!(report_20d.removed_conversations, 1);
    assert_eq!(
        app_both
            .conversations(flm_chat::Page::default())
            .await?
            .len(),
        0
    );

    // Fallback when [session].retention_days is not explicitly set in agent.toml
    let temp_fallback = tempfile::tempdir()?;
    std::fs::write(
        temp_fallback.path().join(flm_config::CONFIG_FILE_NAME),
        r"
[storage]
retention_days = 30
",
    )?;
    let app_fallback = ChatApp::open(ChatConfig::new(temp_fallback.path()), backend).await?;
    assert_eq!(app_fallback.inner().config.effective_retention_days(), 30);
    assert_eq!(
        app_fallback
            .inner()
            .config
            .agent_config
            .session
            .retention_days,
        30
    );

    Ok(())
}
