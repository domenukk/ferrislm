// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for the sandboxed VFS and asset serving module.
#![cfg(test)]

use std::fs;

use flm_chat::vfs::{
    ANDROID_SANDBOX_HOST, DEFAULT_SANDBOX_CSP, RamAssetStore, SANDBOX_URI_SCHEME, TOUCH_ACTION_CSS,
    VIEWPORT_META_TAG, VfsConfig, VfsError, detect_mime_type, inject_mobile_viewport,
    inject_telemetry_shim, inject_touch_action_css, parse_sandbox_uri, prepare_sandboxed_html,
    serve_asset,
};
use tempfile::tempdir;

#[test]
fn test_parse_sandbox_uri_schemes() {
    let (proj1, path1) = parse_sandbox_uri("flm-sandbox://project-abc123/index.html")
        .expect("valid flm-sandbox scheme");
    assert_eq!(proj1, "abc123");
    assert_eq!(path1, "index.html");

    let (proj2, path2) =
        parse_sandbox_uri("https://flm-sandbox.local/project-my-app/assets/style.css")
            .expect("valid android host uri");
    assert_eq!(proj2, "my-app");
    assert_eq!(path2, "assets/style.css");

    let (proj3, path3) =
        parse_sandbox_uri("flm-sandbox://calc-project").expect("default to index.html");
    assert_eq!(proj3, "calc-project");
    assert_eq!(path3, "index.html");

    let err_scheme = parse_sandbox_uri("http://example.com/project-1/index.html");
    assert!(matches!(err_scheme, Err(VfsError::InvalidUri { .. })));

    let err_empty_proj = parse_sandbox_uri("flm-sandbox:///index.html");
    assert!(matches!(err_empty_proj, Err(VfsError::InvalidUri { .. })));
}

#[test]
fn test_sandbox_path_traversal_rejection() {
    let err_dotdot = parse_sandbox_uri("flm-sandbox://proj-1/../secret.txt");
    assert!(matches!(err_dotdot, Err(VfsError::PathEscape { .. })));

    let err_nested_dotdot = parse_sandbox_uri("flm-sandbox://proj-1/assets/../../etc/passwd");
    assert!(matches!(
        err_nested_dotdot,
        Err(VfsError::PathEscape { .. })
    ));

    let err_nul = parse_sandbox_uri("flm-sandbox://proj-1/index\0.html");
    assert!(matches!(err_nul, Err(VfsError::NullByteDetected(_))));
}

#[test]
fn test_detect_mime_types() {
    assert_eq!(detect_mime_type("index.html"), "text/html; charset=utf-8");
    assert_eq!(
        detect_mime_type("app.js"),
        "application/javascript; charset=utf-8"
    );
    assert_eq!(
        detect_mime_type("module.mjs"),
        "application/javascript; charset=utf-8"
    );
    assert_eq!(detect_mime_type("style.css"), "text/css; charset=utf-8");
    assert_eq!(detect_mime_type("data.json"), "application/json");
    assert_eq!(detect_mime_type("logo.svg"), "image/svg+xml");
    assert_eq!(detect_mime_type("photo.png"), "image/png");
    assert_eq!(detect_mime_type("icon.webp"), "image/webp");
    assert_eq!(detect_mime_type("logic.wasm"), "application/wasm");
    assert_eq!(detect_mime_type("readme.md"), "text/plain; charset=utf-8");
    assert_eq!(detect_mime_type("binary.bin"), "application/octet-stream");
}

#[test]
fn test_html_auto_injection() {
    let raw_html =
        "<!DOCTYPE html><html><head><title>App</title></head><body><h1>Hello</h1></body></html>";
    let with_viewport = inject_mobile_viewport(raw_html);
    assert!(with_viewport.contains(VIEWPORT_META_TAG));

    // Double injection should be a no-op
    let double_viewport = inject_mobile_viewport(&with_viewport);
    assert_eq!(double_viewport, with_viewport);

    let with_touch = inject_touch_action_css(raw_html);
    assert!(with_touch.contains(TOUCH_ACTION_CSS));

    let with_telemetry = inject_telemetry_shim(raw_html);
    assert!(with_telemetry.contains("__flm_observer"));

    let prepared = prepare_sandboxed_html(raw_html, true, true, true);
    assert!(prepared.contains(VIEWPORT_META_TAG));
    assert!(prepared.contains(TOUCH_ACTION_CSS));
    assert!(prepared.contains("__flm_observer"));
}

#[test]
fn test_ram_asset_store_anonymous_mode() {
    let store = RamAssetStore::new();
    let sample_html = b"<!DOCTYPE html><html><body>Test App</body></html>".to_vec();
    store.put(
        "anon-123",
        "index.html",
        sample_html.clone(),
        "text/html; charset=utf-8",
    );

    let fetched = store.get("anon-123", "index.html");
    assert!(fetched.is_some());
    let (data, mime) = fetched.expect("found asset");
    assert_eq!(data, sample_html);
    assert_eq!(mime, "text/html; charset=utf-8");

    let cfg = VfsConfig::default().with_anonymous_mode(true);
    let served = serve_asset(
        &cfg,
        Some(&store),
        "flm-sandbox://project-anon-123/index.html",
    )
    .expect("served from ram buffer");

    assert_eq!(served.status_code, 200);
    assert_eq!(served.mime_type, "text/html; charset=utf-8");
    let served_str = String::from_utf8_lossy(&served.body);
    assert!(served_str.contains(VIEWPORT_META_TAG));
    assert!(served_str.contains("__flm_observer"));

    let has_csp = served
        .headers
        .iter()
        .any(|(k, v)| k == "Content-Security-Policy" && v.contains("flm-sandbox:"));
    assert!(has_csp);

    store.clear();
    assert!(store.get("anon-123", "index.html").is_none());
}

#[test]
fn test_serve_asset_from_disk_workspace() {
    let tmp = tempdir().expect("tempdir");
    let proj_dir = tmp.path().join("proj-alpha");
    fs::create_dir_all(&proj_dir).expect("create proj dir");

    let html_content = "<!DOCTYPE html><html><head><title>Disk App</title></head><body><h1>Offline</h1></body></html>";
    let file_path = proj_dir.join("index.html");
    fs::write(&file_path, html_content).expect("write file");

    let cfg = VfsConfig::new(tmp.path());
    let served = serve_asset(&cfg, None, "flm-sandbox://project-proj-alpha/index.html")
        .expect("served from disk");

    assert_eq!(served.status_code, 200);
    let body_str = String::from_utf8_lossy(&served.body);
    assert!(body_str.contains("Offline"));
    assert!(body_str.contains(VIEWPORT_META_TAG));
    assert!(body_str.contains(TOUCH_ACTION_CSS));
    assert!(body_str.contains("__flm_observer"));

    let not_found = serve_asset(&cfg, None, "flm-sandbox://project-proj-alpha/missing.png");
    assert!(matches!(not_found, Err(VfsError::NotFound { .. })));
}

#[test]
fn test_constants_and_schemes() {
    assert_eq!(SANDBOX_URI_SCHEME, "flm-sandbox");
    assert_eq!(ANDROID_SANDBOX_HOST, "flm-sandbox.local");
    assert!(DEFAULT_SANDBOX_CSP.contains("flm-sandbox:"));
}
