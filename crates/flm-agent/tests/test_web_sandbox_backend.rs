// verification-level: V5
//! Integration tests for `Track L124`: Unified `WebSandboxBackend`, `PlaywrightBrowserBackend`,
//! `LocalWorkspaceWebServer`, multi-page workspace `<a href>` navigation, relative asset bundling,
//! and `WebSandboxSecurityPolicy` permission enforcement.
#![cfg(test)]

use std::{fs, sync::Arc};

use flm_agent::{
    tool::Tool,
    tools::{
        webview::{WebViewInspectTool, WebViewSessionRegistry},
        webview_backend::{
            EmbeddedDomSandboxBackend, PlaywrightBrowserBackend, WebSandboxBackendKind,
            WebSandboxSecurityPolicy, inject_observer_shim, read_workspace_html,
            resolve_contained_workspace_path,
        },
    },
};

#[test]
fn test_workspace_multi_page_bundling_and_link_traversal() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path();

    fs::write(
        ws_root.join("styles.css"),
        "body { background: #112233; color: #ffffff; }",
    )
    .expect("write css");
    fs::write(
        ws_root.join("app.js"),
        "console.log('External bundle script loaded'); document.title = 'Home Ready';",
    )
    .expect("write js");
    fs::write(
        ws_root.join("index.html"),
        r#"<!DOCTYPE html>
<html>
<head>
  <title>Initial Title</title>
  <link rel="stylesheet" href="styles.css">
  <script src="app.js"></script>
</head>
<body>
  <h1>Welcome to FerrisLM Studio</h1>
  <a id="nav-about" href="about.html">About Page</a>
  <button id="mutate-btn" onclick="document.title = 'Clicked Action'">Run Action</button>
</body>
</html>"#,
    )
    .expect("write index.html");
    fs::write(
        ws_root.join("about.html"),
        r"<!DOCTYPE html>
<html>
<head><title>About FerrisLM</title></head>
<body>
  <p>Multi-page local workspace navigation verified.</p>
  <script>console.log('About page script executed');</script>
</body>
</html>",
    )
    .expect("write about.html");

    // 1. Verify read_workspace_html + inject_observer_shim preserves relative links/scripts cleanly
    let raw_index = read_workspace_html(ws_root, "index.html").expect("read index.html");
    let with_shim = inject_observer_shim(&raw_index);
    assert!(with_shim.contains("href=\"styles.css\""));
    assert!(with_shim.contains("src=\"app.js\""));
    assert!(with_shim.contains("window.__flm_observer"));

    // 2. Reject `..` traversal outside workspace root
    assert!(resolve_contained_workspace_path(ws_root, "", "../outside.html").is_err());

    // 3. Verify WebViewInspectTool with PlaywrightBrowserBackend & workspace_root
    let registry = WebViewSessionRegistry::new();
    let tool = WebViewInspectTool::with_registry(registry)
        .with_backend(Arc::new(PlaywrightBrowserBackend::discover()))
        .with_workspace_root(ws_root);
    assert_eq!(
        tool.backend_kind(),
        WebSandboxBackendKind::PlaywrightHeadless
    );

    // Navigate to local workspace file `index.html`
    let nav_res = tool
        .execute_sync(&serde_json::json!({
            "action": "navigate",
            "session_id": "ws-test",
            "url": "index.html"
        }))
        .expect("navigate index.html");
    assert_eq!(nav_res["title"], "Home Ready");
    assert!(nav_res["log_count"].as_u64().unwrap_or(0) >= 1);

    // Click button with `onclick` handler
    let click_btn = tool
        .execute_sync(&serde_json::json!({
            "action": "click",
            "session_id": "ws-test",
            "selector": "#mutate-btn"
        }))
        .expect("click #mutate-btn");
    assert_eq!(click_btn["title"], "Clicked Action");

    // Click `<a id="nav-about" href="about.html">` to traverse to `about.html`
    let click_link = tool
        .execute_sync(&serde_json::json!({
            "action": "click",
            "session_id": "ws-test",
            "selector": "#nav-about"
        }))
        .expect("click #nav-about");
    assert_eq!(click_link["title"], "About FerrisLM");
    assert!(
        click_link["visible_text_summary"]
            .as_str()
            .unwrap_or("")
            .contains("Multi-page local workspace navigation verified")
    );
}

#[test]
fn test_security_policy_blocks_js_eval_and_external_navigation_in_strict_mode() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path();
    fs::write(
        ws_root.join("index.html"),
        "<html><head><title>Local Sandbox</title></head><body>Safe local content</body></html>",
    )
    .expect("write local html");

    let registry = WebViewSessionRegistry::new();
    let strict_tool = WebViewInspectTool::with_registry(registry)
        .with_backend(Arc::new(EmbeddedDomSandboxBackend::new()))
        .with_workspace_root(ws_root)
        .with_security_policy(WebSandboxSecurityPolicy::strict_read_only());

    // Local workspace HTML navigation is ALWAYS allowed so the agent can inspect what it developed
    let local_nav = strict_tool
        .execute_sync(&serde_json::json!({
            "action": "navigate",
            "session_id": "strict-sess",
            "url": "index.html"
        }))
        .expect("local workspace navigate should succeed in strict mode");
    assert_eq!(local_nav["title"], "Local Sandbox");

    // Arbitrary JavaScript `evaluate` is blocked under `strict_read_only` (`allow_js_eval = false`)
    let eval_err = strict_tool
        .execute_sync(&serde_json::json!({
            "action": "evaluate",
            "session_id": "strict-sess",
            "script": "document.title = 'Pwned'"
        }))
        .expect_err("JS evaluate must be rejected when allow_js_eval is false");
    assert!(eval_err.to_string().contains("PermissionDenied"));

    // External non-loopback navigation is blocked under `strict_read_only` (`allow_external_navigation = false`)
    let ext_nav_err = strict_tool
        .execute_sync(&serde_json::json!({
            "action": "navigate",
            "session_id": "strict-sess",
            "url": "https://example.com/external"
        }))
        .expect_err("External navigation must be rejected when allow_external_navigation is false");
    assert!(ext_nav_err.to_string().contains("PermissionDenied"));
}

#[tokio::test]
async fn test_ephemeral_local_workspace_web_server_serves_bundled_html_over_loopback() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let ws_root = temp_dir.path();
    fs::write(ws_root.join("theme.css"), ".hero { color: #00ffcc; }").expect("write theme.css");
    fs::write(
        ws_root.join("index.html"),
        r#"<html><head><title>Loopback App</title><link rel="stylesheet" href="theme.css"></head><body>Loopback Body</body></html>"#,
    )
    .expect("write index.html");

    let registry = WebViewSessionRegistry::shared();
    let server = registry
        .start_session_server(
            "loopback-sess",
            ws_root.to_path_buf(),
            flm_agent::tools::WebSandboxJsHookRegistry::new(),
            true,
            None,
        )
        .expect("start registered workspace web server");
    assert!(server.port() > 0);
    let url = server.url_for("index.html");

    let tool = WebViewInspectTool::with_registry(registry.clone());
    let dom = tool
        .execute(&serde_json::json!({
            "action": "navigate",
            "session_id": "loopback-sess",
            "url": url
        }))
        .await
        .expect("fetch from registered workspace server over loopback");
    assert_eq!(dom["title"], "Loopback App");
    assert!(
        dom["visible_text_summary"]
            .as_str()
            .unwrap_or("")
            .contains("Loopback Body")
    );
    assert!(registry.stop_session_server("loopback-sess"));
}
