// verification-level: V5
//! Integration tests for `WebSandboxTomlConfig` and 1-Click MCP OAuth PKCE presets (`Track L138.G.4`).
#![cfg(test)]

use flm_config::{
    FlmConfig, McpOAuthPresetId, McpOAuthPresetSpec, WebSandboxBackendModeConfig,
    WebSandboxTomlConfig, all_mcp_oauth_presets,
};

#[test]
fn test_all_six_mcp_oauth_presets_convert_to_mcp_server_config_and_round_trip() {
    let presets = all_mcp_oauth_presets();
    assert_eq!(presets.len(), 6);

    let expected_ids = [
        ("google_workspace", McpOAuthPresetId::GoogleWorkspace),
        ("slack", McpOAuthPresetId::Slack),
        ("github", McpOAuthPresetId::Github),
        ("notion", McpOAuthPresetId::Notion),
        ("home_assistant", McpOAuthPresetId::HomeAssistant),
        ("linear", McpOAuthPresetId::Linear),
    ];

    let mut cfg = FlmConfig::default();

    for (expected_id, expected_variant) in expected_ids {
        let spec =
            McpOAuthPresetSpec::by_id(expected_id).expect("canonical preset ID should resolve");
        assert_eq!(spec.id, expected_id);
        assert_eq!(spec.preset_id, expected_variant);
        assert_eq!(spec.transport, "http_sse");
        assert!(spec.oauth_enabled);
        assert_eq!(spec.auth_type, "oauth_pkce");
        assert!(spec.url.starts_with("https://"));
        assert_ne!(spec.oauth_scopes.len(), 0);

        let srv = spec.to_mcp_server_config();
        assert_eq!(srv.id, expected_id);
        assert!(srv.enabled);
        assert_eq!(srv.http_url(), Some(spec.url.as_str()));
        assert!(srv.oauth_enabled());
        assert_eq!(srv.auth_type(), "oauth_pkce");
        assert_eq!(srv.oauth_scopes(), spec.oauth_scopes);

        cfg.mcp.servers.insert(srv.id.clone(), srv);
    }

    assert!(McpOAuthPresetSpec::by_id("unknown_provider").is_none());

    let serialized = cfg
        .to_toml()
        .expect("serialize FlmConfig with 6 OAuth presets");
    let round_tripped =
        FlmConfig::from_toml(&serialized).expect("deserialize FlmConfig with 6 OAuth presets");
    assert_eq!(round_tripped.mcp.servers.len(), 6);

    for (expected_id, _) in expected_ids {
        let srv = round_tripped
            .mcp
            .servers
            .get(expected_id)
            .expect("preset server should survive TOML round-trip");
        let spec = McpOAuthPresetSpec::by_id(expected_id).expect("preset spec");
        assert!(srv.enabled);
        assert_eq!(srv.http_url(), Some(spec.url.as_str()));
        assert!(srv.oauth_enabled());
        assert_eq!(srv.auth_type(), "oauth_pkce");
        assert_eq!(srv.oauth_scopes(), spec.oauth_scopes);
    }
}

#[test]
fn test_web_sandbox_toml_config_defaults_and_round_trip() {
    let default_cfg = FlmConfig::default();
    assert_eq!(
        default_cfg.web_sandbox,
        WebSandboxTomlConfig {
            backend_mode: WebSandboxBackendModeConfig::Auto,
            cdp_endpoint: None,
            user_data_dir: None,
            playwright_executable_path: None,
            allow_js_eval: false,
            allow_external_navigation: true,
            allow_custom_host_apis: false,
            custom_init_scripts: Vec::new(),
        }
    );
    assert!(default_cfg.web_sandbox.is_default());
    assert_eq!(WebSandboxBackendModeConfig::Auto.as_str(), "auto");
    assert_eq!(
        WebSandboxBackendModeConfig::parse_mode("auto"),
        Some(WebSandboxBackendModeConfig::Auto)
    );
    assert_eq!(
        WebSandboxBackendModeConfig::parse_mode("pure_rust_html_dom"),
        Some(WebSandboxBackendModeConfig::PureRustHtmlDom)
    );

    let default_toml = default_cfg.to_toml().expect("serialize default FlmConfig");
    assert!(!default_toml.contains("[web_sandbox]"));

    let custom_toml = r#"
[web_sandbox]
backend_mode = "cdp_chrome"
cdp_endpoint = "ws://127.0.0.1:9222/devtools/browser/test-id"
user_data_dir = "/tmp/flm-chrome-profile"
playwright_executable_path = "/usr/bin/playwright"
allow_js_eval = true
allow_external_navigation = false
allow_custom_host_apis = true
"#;
    let parsed = FlmConfig::from_toml(custom_toml).expect("parse FlmConfig with [web_sandbox]");
    assert!(!parsed.web_sandbox.is_default());
    assert_eq!(
        parsed.web_sandbox.backend_mode,
        WebSandboxBackendModeConfig::CdpChrome
    );
    assert_eq!(
        parsed.web_sandbox.cdp_endpoint.as_deref(),
        Some("ws://127.0.0.1:9222/devtools/browser/test-id")
    );
    assert_eq!(
        parsed.web_sandbox.user_data_dir.as_deref(),
        Some("/tmp/flm-chrome-profile")
    );
    assert_eq!(
        parsed.web_sandbox.playwright_executable_path.as_deref(),
        Some("/usr/bin/playwright")
    );
    assert!(parsed.web_sandbox.allow_js_eval);
    assert!(!parsed.web_sandbox.allow_external_navigation);
    assert!(parsed.web_sandbox.allow_custom_host_apis);

    let reserialized = parsed
        .to_toml()
        .expect("reserialize FlmConfig with [web_sandbox]");
    assert!(reserialized.contains("[web_sandbox]"));
    let reparsed = FlmConfig::from_toml(&reserialized).expect("reparse FlmConfig");
    assert_eq!(reparsed.web_sandbox, parsed.web_sandbox);
}
