// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for **Track L138.D.1**: Persistent Browser Automation (`Playwright` / CDP
//! User Profile) & Deterministic `[e1]`..`[eN]` Accessibility Refs (`docs/design/personal_assistant_and_channels.md` §5.1–§5.2).
#![cfg(test)]

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

use flm_agent::{
    tool::Tool,
    tools::{
        webview::{DEFAULT_WEBVIEW_TAB_ID, DomElementSnapshot, WebViewAction, WebViewInspectTool},
        webview_backend::{
            CdpBrowserClient, OBSERVER_SHIM_JS, PersistentBrowserProfile, PlaywrightBrowserBackend,
            WebSandboxBackend, WebSandboxBackendKind, WebSandboxBackendPreference,
            WebSandboxConfig,
        },
    },
};

const INTERACTIVE_FORM_HTML: &str = r##"<!DOCTYPE html>
<html>
<head><title>L138 Assistant Portal</title></head>
<body>
  <h1>Sign in to Workspace</h1>
  <input id="email-input" placeholder="you@example.com" oninput="document.getElementById('status-banner').textContent = 'Typed: ' + this.value" onkeydown="document.getElementById('key-banner').textContent = 'Key: ' + event.key" />
  <select id="role-select" onchange="document.getElementById('role-banner').textContent = 'Role: ' + this.value">
    <option value="viewer">Viewer</option>
    <option value="admin">Admin</option>
  </select>
  <button id="submit-btn" onclick="document.getElementById('status-banner').textContent = 'Submitted!'" onmouseenter="document.getElementById('hover-banner').textContent = 'Hovered Submit'">Sign in</button>
  <a id="settings-tab" role="tab" href="#settings">Settings Tab</a>
  <div id="notes-editor" contenteditable="true">Draft notes</div>
  <div id="status-banner">Idle</div>
  <div id="role-banner">Role: viewer</div>
  <div id="key-banner">Key: none</div>
  <div id="hover-banner">Hover: none</div>
</body>
</html>"##;

#[tokio::test]
async fn test_l138_deterministic_aria_refs_and_ref_selector_actions() {
    assert!(OBSERVER_SHIM_JS.contains("data-flm-ref"));
    assert!(OBSERVER_SHIM_JS.contains("aria_ref_summary"));
    assert!(OBSERVER_SHIM_JS.contains("ref_id"));
    assert!(OBSERVER_SHIM_JS.contains("[role=\"tab\"]"));

    let tool = WebViewInspectTool::new();
    let backends = [
        (
            "embedded_dom",
            WebSandboxBackendPreference::EmbeddedDomEngine,
        ),
        (
            "native_webview",
            WebSandboxBackendPreference::NativePlatformWebView,
        ),
        (
            "iframe_srcdoc",
            WebSandboxBackendPreference::WebIframeSrcDoc,
        ),
        (
            "playwright_headless",
            WebSandboxBackendPreference::PlaywrightHeadless,
        ),
    ];

    for (session_id, pref) in backends {
        let dom_res = tool
            .execute(&serde_json::json!({
                "action": "get_dom_state",
                "session_id": session_id,
                "backend_mode": pref,
                "html": INTERACTIVE_FORM_HTML
            }))
            .await;
        let dom_val =
            dom_res.unwrap_or_else(|err| panic!("get_dom_state failed for {session_id}: {err}"));
        let interactive_elements: Vec<DomElementSnapshot> =
            serde_json::from_value(dom_val["interactive_elements"].clone()).unwrap_or_else(|err| {
                panic!("failed to deserialize interactive_elements for {session_id}: {err}")
            });
        let aria_ref_summary: Vec<String> =
            serde_json::from_value(dom_val["aria_ref_summary"].clone()).unwrap_or_else(|err| {
                panic!("failed to deserialize aria_ref_summary for {session_id}: {err}")
            });

        assert_eq!(interactive_elements.len(), 5);
        assert_eq!(interactive_elements[0].ref_id, "e1");
        assert_eq!(interactive_elements[0].tag, "button");
        assert_eq!(interactive_elements[1].ref_id, "e2");
        assert_eq!(interactive_elements[1].tag, "input");
        assert_eq!(interactive_elements[2].ref_id, "e3");
        assert_eq!(interactive_elements[2].tag, "select");
        assert_eq!(interactive_elements[3].ref_id, "e4");
        assert_eq!(interactive_elements[3].tag, "a");
        assert_eq!(interactive_elements[4].ref_id, "e5");
        assert_eq!(interactive_elements[4].tag, "div");

        assert_eq!(aria_ref_summary.len(), 5);
        assert!(aria_ref_summary[0].starts_with("[e1] button \"Sign in\""));
        assert!(aria_ref_summary[1].starts_with("[e2] input"));
        assert!(aria_ref_summary[2].starts_with("[e3] select"));
        assert!(aria_ref_summary[3].starts_with("[e4] a \"Settings Tab\""));
        assert!(aria_ref_summary[4].starts_with("[e5] div \"Draft notes\""));

        // 1. Input via `@e2` without CSS selector
        let input_res = tool
            .execute(&serde_json::json!({
                "action": "input",
                "session_id": session_id,
                "backend_mode": pref,
                "selector": "@e2",
                "text": "alice@ferrislm.dev"
            }))
            .await
            .unwrap_or_else(|e| panic!("input @e2 failed for {session_id}: {e}"));
        assert_eq!(input_res["element_found"], true);
        assert_eq!(input_res["ref_id"], "e2");
        assert!(
            input_res["visible_text_summary"]
                .as_str()
                .unwrap_or("")
                .contains("Typed: alice@ferrislm.dev"),
            "unexpected summary after input for {session_id}: {input_res}"
        );

        // 2. Select via `@e3`
        let select_res = tool
            .execute(&serde_json::json!({
                "action": "select",
                "session_id": session_id,
                "backend_mode": pref,
                "selector": "@e3",
                "value": "admin"
            }))
            .await
            .unwrap_or_else(|e| panic!("select @e3 failed for {session_id}: {e}"));
        assert_eq!(select_res["element_found"], true);
        assert_eq!(select_res["ref_id"], "e3");
        assert_eq!(select_res["selected_value"], "admin");
        assert!(
            select_res["visible_text_summary"]
                .as_str()
                .unwrap_or("")
                .contains("Role: admin")
        );

        // 3. Hover via bare `e1`
        let hover_res = tool
            .execute(&serde_json::json!({
                "action": "hover",
                "session_id": session_id,
                "backend_mode": pref,
                "selector": "e1"
            }))
            .await
            .unwrap_or_else(|e| panic!("hover e1 failed for {session_id}: {e}"));
        assert_eq!(hover_res["element_found"], true);
        assert_eq!(hover_res["ref_id"], "e1");
        assert!(
            hover_res["visible_text_summary"]
                .as_str()
                .unwrap_or("")
                .contains("Hovered Submit")
        );

        // 4. PressKey via `@e2`
        let key_res = tool
            .execute(&serde_json::json!({
                "action": "press_key",
                "session_id": session_id,
                "backend_mode": pref,
                "selector": "@e2",
                "key": "Enter"
            }))
            .await
            .unwrap_or_else(|e| panic!("press_key @e2 failed for {session_id}: {e}"));
        assert_eq!(key_res["success"], true);
        assert_eq!(key_res["ref_id"], "e2");
        assert!(
            key_res["visible_text_summary"]
                .as_str()
                .unwrap_or("")
                .contains("Key: Enter")
        );

        // 5. Click via `@e1`
        let click_res = tool
            .execute(&serde_json::json!({
                "action": "click",
                "session_id": session_id,
                "backend_mode": pref,
                "selector": "@e1"
            }))
            .await
            .unwrap_or_else(|e| panic!("click @e1 failed for {session_id}: {e}"));
        assert_eq!(click_res["element_found"], true);
        assert_eq!(click_res["ref_id"], "e1");
        assert!(
            click_res["visible_text_summary"]
                .as_str()
                .unwrap_or("")
                .contains("Submitted!")
        );
    }
}

#[tokio::test]
async fn test_l138_extended_webview_actions_and_persistent_user_profile() {
    let temp_dir = std::env::temp_dir().join(format!("flm_l138_profile_{}", std::process::id()));
    if temp_dir.exists() {
        let rm_res = std::fs::remove_dir_all(&temp_dir);
        assert!(rm_res.is_ok());
    }

    let config = WebSandboxConfig::default()
        .with_backend_mode(WebSandboxBackendPreference::PlaywrightHeadless)
        .with_user_data_dir(&temp_dir);
    assert_eq!(config.user_data_dir.as_deref(), Some(temp_dir.as_path()));

    // First tool instance: populate cookies, localStorage, scroll, and open a second tab
    let tool_first = WebViewInspectTool::new().with_sandbox_config(config.clone());
    let nav_res = tool_first
        .execute(&serde_json::json!({
            "action": "get_dom_state",
            "session_id": "persistent-sess",
            "html": INTERACTIVE_FORM_HTML
        }))
        .await
        .unwrap_or_else(|e| panic!("initial get_dom_state failed: {e}"));
    assert_eq!(nav_res["active_tab_id"], DEFAULT_WEBVIEW_TAB_ID);

    // Set cookie, localStorage, and open a second tab via evaluate
    let eval_res = tool_first
        .execute(&serde_json::json!({
            "action": "evaluate",
            "session_id": "persistent-sess",
            "script": "document.cookie = 'flm_auth=token_xyz; extra=val'; localStorage.setItem('theme', 'dark'); window.open('https://workspace.local/tab2')"
        }))
        .await
        .unwrap_or_else(|e| panic!("evaluate failed: {e}"));
    assert_eq!(eval_res["status"], "evaluated");
    assert_eq!(eval_res["result"], "tab-2");

    // Scroll the session
    let scroll_res = tool_first
        .execute(&serde_json::json!({
            "action": WebViewAction::Scroll,
            "session_id": "persistent-sess",
            "delta_x": 24.0,
            "delta_y": 320.0
        }))
        .await
        .unwrap_or_else(|e| panic!("scroll failed: {e}"));
    assert_eq!(scroll_res["success"], true);
    assert_eq!(scroll_res["scroll_x"], 24.0);
    assert_eq!(scroll_res["scroll_y"], 320.0);

    // List tabs and switch to tab-2 then back to tab-1
    let list_res = tool_first
        .execute(&serde_json::json!({
            "action": WebViewAction::ListTabs,
            "session_id": "persistent-sess"
        }))
        .await
        .unwrap_or_else(|e| panic!("list_tabs failed: {e}"));
    assert_eq!(list_res["tab_count"], 2);
    assert_eq!(list_res["active_tab_id"], DEFAULT_WEBVIEW_TAB_ID);

    let switch_to_tab2 = tool_first
        .execute(&serde_json::json!({
            "action": WebViewAction::SwitchTab,
            "session_id": "persistent-sess",
            "tab_id": "tab-2"
        }))
        .await
        .unwrap_or_else(|e| panic!("switch_tab to tab-2 failed: {e}"));
    assert_eq!(switch_to_tab2["success"], true);
    assert_eq!(switch_to_tab2["active_tab_id"], "tab-2");

    let switch_res = tool_first
        .execute(&serde_json::json!({
            "action": WebViewAction::SwitchTab,
            "session_id": "persistent-sess",
            "tab_id": DEFAULT_WEBVIEW_TAB_ID
        }))
        .await
        .unwrap_or_else(|e| panic!("switch_tab failed: {e}"));
    assert_eq!(switch_res["success"], true);
    assert_eq!(switch_res["active_tab_id"], DEFAULT_WEBVIEW_TAB_ID);

    // Verify on-disk profile was written by `PersistentBrowserProfile`
    let loaded_profile = PersistentBrowserProfile::load_from_dir(&temp_dir)
        .unwrap_or_else(|| panic!("failed loading profile from dir"));
    assert_eq!(
        loaded_profile.cookies.get("flm_auth").map(String::as_str),
        Some("token_xyz")
    );
    assert_eq!(
        loaded_profile
            .local_storage
            .get("theme")
            .map(String::as_str),
        Some("dark")
    );
    assert_eq!(loaded_profile.tabs.len(), 2);

    // Second tool instance with the same `user_data_dir`: verify session state restores from disk
    let tool_second = WebViewInspectTool::new().with_sandbox_config(config);
    let list_second = tool_second
        .execute(&serde_json::json!({
            "action": "list_tabs",
            "session_id": "restored-sess"
        }))
        .await
        .unwrap_or_else(|e| panic!("list_tabs on second tool failed: {e}"));
    assert_eq!(list_second["tab_count"], 2);

    let cookie_check = tool_second
        .execute(&serde_json::json!({
            "action": "evaluate",
            "session_id": "restored-sess",
            "script": "localStorage.getItem('theme')"
        }))
        .await
        .unwrap_or_else(|e| panic!("localStorage check on second tool failed: {e}"));
    assert_eq!(cookie_check["result"], "dark");

    let rm_res = std::fs::remove_dir_all(&temp_dir);
    assert!(rm_res.is_ok());
}

/// Computes the RFC 6455 `Sec-WebSocket-Accept` header value for a client `Sec-WebSocket-Key`.
fn compute_ws_accept_key(client_key: &str) -> String {
    const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut input = Vec::with_capacity(client_key.len() + GUID.len());
    input.extend_from_slice(client_key.as_bytes());
    input.extend_from_slice(GUID.as_bytes());
    let digest = sha1_digest(&input);
    base64_encode(&digest)
}

fn sha1_digest(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut words = [0u32; 80];
        for (word_slot, &quad) in words
            .iter_mut()
            .take(16)
            .zip(chunk.as_chunks::<4>().0.iter())
        {
            *word_slot = u32::from_be_bytes(quad);
        }
        for idx in 16usize..80usize {
            let w_m3 = match words.get(idx.wrapping_sub(3)) {
                Some(&v) => v,
                None => 0,
            };
            let w_m8 = match words.get(idx.wrapping_sub(8)) {
                Some(&v) => v,
                None => 0,
            };
            let w_m14 = match words.get(idx.wrapping_sub(14)) {
                Some(&v) => v,
                None => 0,
            };
            let w_m16 = match words.get(idx.wrapping_sub(16)) {
                Some(&v) => v,
                None => 0,
            };
            if let Some(target) = words.get_mut(idx) {
                *target = (w_m3 ^ w_m8 ^ w_m14 ^ w_m16).rotate_left(1);
            }
        }
        let (mut state_a, mut state_b, mut state_c, mut state_d, mut state_e) =
            (h0, h1, h2, h3, h4);
        for (step_idx, &word_val) in words.iter().enumerate() {
            let (f_term, k_const) = match step_idx {
                0..=19 => (
                    (state_b & state_c) | ((!state_b) & state_d),
                    0x5A82_7999_u32,
                ),
                20..=39 => (state_b ^ state_c ^ state_d, 0x6ED9_EBA1_u32),
                40..=59 => (
                    (state_b & state_c) | (state_b & state_d) | (state_c & state_d),
                    0x8F1B_BCDC_u32,
                ),
                _ => (state_b ^ state_c ^ state_d, 0xCA62_C1D6_u32),
            };
            let temp_sum = state_a
                .rotate_left(5)
                .wrapping_add(f_term)
                .wrapping_add(state_e)
                .wrapping_add(k_const)
                .wrapping_add(word_val);
            state_e = state_d;
            state_d = state_c;
            state_c = state_b.rotate_left(30);
            state_b = state_a;
            state_a = temp_sum;
        }
        h0 = h0.wrapping_add(state_a);
        h1 = h1.wrapping_add(state_b);
        h2 = h2.wrapping_add(state_c);
        h3 = h3.wrapping_add(state_d);
        h4 = h4.wrapping_add(state_e);
    }

    let mut out = [0u8; 20];
    if let Some(slice) = out.get_mut(0..4) {
        slice.copy_from_slice(&h0.to_be_bytes());
    }
    if let Some(slice) = out.get_mut(4..8) {
        slice.copy_from_slice(&h1.to_be_bytes());
    }
    if let Some(slice) = out.get_mut(8..12) {
        slice.copy_from_slice(&h2.to_be_bytes());
    }
    if let Some(slice) = out.get_mut(12..16) {
        slice.copy_from_slice(&h3.to_be_bytes());
    }
    if let Some(slice) = out.get_mut(16..20) {
        slice.copy_from_slice(&h4.to_be_bytes());
    }
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let (b0, b1, b2) = match chunk {
            [c0, c1, c2, ..] => (*c0, *c1, *c2),
            [c0, c1] => (*c0, *c1, 0),
            [c0] => (*c0, 0, 0),
            [] => (0, 0, 0),
        };
        let i0 = (b0 >> 2) as usize;
        let i1 = (((b0 & 0x03) << 4) | (b1 >> 4)) as usize;
        let i2 = (((b1 & 0x0f) << 2) | (b2 >> 6)) as usize;
        let i3 = (b2 & 0x3f) as usize;
        if let Some(&ch) = TABLE.get(i0) {
            out.push(ch as char);
        }
        if let Some(&ch) = TABLE.get(i1) {
            out.push(ch as char);
        }
        if chunk.len() > 1 {
            if let Some(&ch) = TABLE.get(i2) {
                out.push(ch as char);
            }
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            if let Some(&ch) = TABLE.get(i3) {
                out.push(ch as char);
            }
        } else {
            out.push('=');
        }
    }
    out
}

fn build_cdp_rpc_response(msg: &serde_json::Value, port: u16) -> serde_json::Value {
    let id = msg["id"].as_u64().unwrap_or(1);
    let method = msg["method"].as_str().unwrap_or("");
    let result = match method {
        "Page.navigate" => serde_json::json!({
            "frameId": "frame-main",
            "html": INTERACTIVE_FORM_HTML
        }),
        "Page.captureScreenshot" => serde_json::json!({
            "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        }),
        "Target.getTargets" => serde_json::json!({
            "targetInfos": [
                {
                    "targetId": "tab-1",
                    "type": "page",
                    "title": "L138 Assistant Portal",
                    "url": format!("http://127.0.0.1:{port}/portal"),
                    "attached": true
                },
                {
                    "targetId": "tab-2",
                    "type": "page",
                    "title": "Settings Page",
                    "url": format!("http://127.0.0.1:{port}/settings"),
                    "attached": false
                }
            ]
        }),
        "Target.createTarget" => serde_json::json!({ "targetId": "tab-3" }),
        "Target.activateTarget" => serde_json::json!({ "activated": true }),
        "Runtime.evaluate" => serde_json::json!({
            "result": { "type": "string", "value": "cdp-eval-ok" }
        }),
        _ => serde_json::json!({ "ok": true }),
    };
    serde_json::json!({ "id": id, "result": result })
}

fn handle_mock_cdp_connection(
    mut stream: TcpStream,
    port: u16,
    recorded_methods: &Arc<Mutex<Vec<String>>>,
) {
    let set_timeout = stream.set_read_timeout(Some(Duration::from_secs(2)));
    assert!(set_timeout.is_ok());
    let mut req_buf = Vec::new();
    let mut byte = [0u8; 1];
    while !req_buf.ends_with(b"\r\n\r\n") {
        match stream.read(&mut byte) {
            Ok(0) => return,
            Err(err) => {
                tracing::debug!(error = %err, "mock CDP header read closed");
                return;
            }
            Ok(_) => req_buf.push(byte[0]),
        }
    }
    let header_str = String::from_utf8_lossy(&req_buf);
    if header_str.starts_with("GET /json/version") {
        let body = format!(
            "{{\"Browser\":\"Chrome/138.0\",\"webSocketDebuggerUrl\":\"ws://127.0.0.1:{port}/devtools/browser/flm-l138\"}}"
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let write_res = stream.write_all(resp.as_bytes());
        assert!(write_res.is_ok());
        return;
    }

    if header_str
        .to_ascii_lowercase()
        .contains("upgrade: websocket")
    {
        let ws_key = header_str
            .lines()
            .find_map(|line| {
                let lower = line.to_ascii_lowercase();
                if lower.starts_with("sec-websocket-key:") {
                    Some(line.split_once(':')?.1.trim().to_owned())
                } else {
                    None
                }
            })
            .unwrap_or_else(String::new);
        let accept = compute_ws_accept_key(&ws_key);
        let handshake = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        let write_res = stream.write_all(handshake.as_bytes());
        assert!(write_res.is_ok());

        // Read masked client WebSocket frame
        let mut hdr = [0u8; 2];
        if stream.read_exact(&mut hdr).is_err() {
            return;
        }
        let masked = (hdr[1] & 0x80) != 0;
        let len_code = (hdr[1] & 0x7f) as usize;
        let payload_len = if len_code == 126 {
            let mut ext = [0u8; 2];
            if stream.read_exact(&mut ext).is_err() {
                return;
            }
            u16::from_be_bytes(ext) as usize
        } else if len_code == 127 {
            let mut ext = [0u8; 8];
            if stream.read_exact(&mut ext).is_err() {
                return;
            }
            usize::try_from(u64::from_be_bytes(ext)).unwrap_or(0)
        } else {
            len_code
        };
        let mut mask_key = [0u8; 4];
        if masked && stream.read_exact(&mut mask_key).is_err() {
            return;
        }
        let mut payload = vec![0u8; payload_len];
        if stream.read_exact(&mut payload).is_err() {
            return;
        }
        if masked {
            for (i, b) in payload.iter_mut().enumerate() {
                if let Some(mask) = mask_key.get(i % 4) {
                    *b ^= mask;
                }
            }
        }
        let msg: serde_json::Value = match serde_json::from_slice(&payload) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "invalid JSON in mock CDP frame");
                return;
            }
        };
        if let Some(m) = msg.get("method").and_then(serde_json::Value::as_str)
            && let Ok(mut guard) = recorded_methods.lock()
        {
            guard.push(m.to_owned());
        }
        let resp_val = build_cdp_rpc_response(&msg, port);
        let resp_bytes = match serde_json::to_vec(&resp_val) {
            Ok(b) => b,
            Err(err) => {
                tracing::debug!(error = %err, "failed serializing mock CDP response");
                return;
            }
        };
        let mut frame = Vec::with_capacity(10 + resp_bytes.len());
        frame.push(0x81);
        if resp_bytes.len() < 126 {
            frame.push(u8::try_from(resp_bytes.len()).unwrap_or(0));
        } else {
            frame.push(126);
            let len16 = u16::try_from(resp_bytes.len()).unwrap_or(0);
            frame.extend_from_slice(&len16.to_be_bytes());
        }
        frame.extend_from_slice(&resp_bytes);
        let write_frame = stream.write_all(&frame);
        assert!(write_frame.is_ok());
    }
}

#[tokio::test]
async fn test_l138_live_loopback_cdp_websocket_and_http_json_rpc_session() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .unwrap_or_else(|e| panic!("failed binding mock CDP listener: {e}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("failed reading local_addr: {e}"))
        .port();
    let recorded_methods: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded_methods);

    let server_handle = thread::spawn(move || {
        for stream_res in listener.incoming().take(64) {
            match stream_res {
                Ok(stream) => handle_mock_cdp_connection(stream, port, &recorded_clone),
                Err(err) => {
                    tracing::debug!(error = %err, "mock CDP listener accept stopped");
                    break;
                }
            }
        }
    });

    let cdp_http_endpoint = format!("http://127.0.0.1:{port}");
    let temp_dir = std::env::temp_dir().join(format!("flm_l138_cdp_profile_{port}"));
    if temp_dir.exists() {
        let rm_res = std::fs::remove_dir_all(&temp_dir);
        assert!(rm_res.is_ok());
    }

    // Verify direct `CdpBrowserClient` target discovery over WebSocket upgrade
    let cdp_client = CdpBrowserClient::new(&cdp_http_endpoint);
    let targets = cdp_client
        .get_targets()
        .unwrap_or_else(|e| panic!("CdpBrowserClient::get_targets failed: {e}"));
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0].target_id, "tab-1");
    assert_eq!(targets[1].target_id, "tab-2");

    // Verify `PlaywrightBrowserBackend` and `WebViewInspectTool` end-to-end with `cdp_endpoint` + `user_data_dir`
    let config = WebSandboxConfig::default()
        .with_backend_mode(WebSandboxBackendPreference::PlaywrightHeadless)
        .with_cdp_endpoint(&cdp_http_endpoint)
        .with_user_data_dir(&temp_dir);
    let pw_backend = PlaywrightBrowserBackend::from_config(&config);
    assert_eq!(pw_backend.kind(), WebSandboxBackendKind::PlaywrightHeadless);

    let tool = WebViewInspectTool::new().with_sandbox_config(config);

    // 1. Navigate via CDP (`Page.navigate`)
    let nav_res = tool
        .execute(&serde_json::json!({
            "action": "navigate",
            "session_id": "cdp-sess",
            "url": format!("http://127.0.0.1:{port}/portal")
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP navigate failed: {e}"));
    assert_eq!(nav_res["title"], "L138 Assistant Portal");

    // 2. Inspect DOM state with `[e1]`..`[e5]` refs
    let dom_res = tool
        .execute(&serde_json::json!({
            "action": "get_dom_state",
            "session_id": "cdp-sess"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP get_dom_state failed: {e}"));
    let aria_lines = dom_res["aria_ref_summary"]
        .as_array()
        .unwrap_or_else(|| panic!("missing aria_ref_summary in {dom_res}"));
    assert_eq!(aria_lines.len(), 5);

    // 3. Input (`@e1`), Select (`@e2`), Hover (`@e3`), PressKey (`@e1`), Scroll, Click (`@e3`)
    let input_res = tool
        .execute(&serde_json::json!({
            "action": "input",
            "session_id": "cdp-sess",
            "selector": "@e1",
            "text": "cdp-user@ferrislm.dev"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP input failed: {e}"));
    assert_eq!(input_res["element_found"], true);

    let select_res = tool
        .execute(&serde_json::json!({
            "action": "select",
            "session_id": "cdp-sess",
            "selector": "@e2",
            "value": "admin"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP select failed: {e}"));
    assert_eq!(select_res["element_found"], true);

    let hover_res = tool
        .execute(&serde_json::json!({
            "action": "hover",
            "session_id": "cdp-sess",
            "selector": "@e3"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP hover failed: {e}"));
    assert_eq!(hover_res["element_found"], true);

    let key_res = tool
        .execute(&serde_json::json!({
            "action": "press_key",
            "session_id": "cdp-sess",
            "selector": "@e1",
            "key": "Tab"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP press_key failed: {e}"));
    assert_eq!(key_res["success"], true);

    let scroll_res = tool
        .execute(&serde_json::json!({
            "action": "scroll",
            "session_id": "cdp-sess",
            "delta_x": 0.0,
            "delta_y": 180.0
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP scroll failed: {e}"));
    assert_eq!(scroll_res["scroll_y"], 180.0);

    let click_res = tool
        .execute(&serde_json::json!({
            "action": "click",
            "session_id": "cdp-sess",
            "selector": "@e3"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP click failed: {e}"));
    assert_eq!(click_res["element_found"], true);

    // 4. ListTabs (`Target.getTargets`) and SwitchTab (`Target.activateTarget`)
    let tabs_res = tool
        .execute(&serde_json::json!({
            "action": "list_tabs",
            "session_id": "cdp-sess"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP list_tabs failed: {e}"));
    assert_eq!(tabs_res["tab_count"], 2);

    let switch_res = tool
        .execute(&serde_json::json!({
            "action": "switch_tab",
            "session_id": "cdp-sess",
            "tab_id": "tab-2"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP switch_tab failed: {e}"));
    assert_eq!(switch_res["active_tab_id"], "tab-2");

    // 5. Screenshot (`Page.captureScreenshot`)
    let shot_res = tool
        .execute(&serde_json::json!({
            "action": "screenshot",
            "session_id": "cdp-sess"
        }))
        .await
        .unwrap_or_else(|e| panic!("CDP screenshot failed: {e}"));
    assert!(
        shot_res["screenshot_data_url"]
            .as_str()
            .unwrap_or("")
            .starts_with("data:image/png;base64,"),
        "expected PNG screenshot from CDP, got: {shot_res}"
    );

    drop(server_handle);

    let methods = recorded_methods
        .lock()
        .unwrap_or_else(|e| panic!("poisoned recorded_methods: {e}"))
        .clone();
    assert!(methods.iter().any(|m| m == "Target.getTargets"));
    assert!(methods.iter().any(|m| m == "Page.navigate"));
    assert!(methods.iter().any(|m| m == "Runtime.evaluate"));
    assert!(methods.iter().any(|m| m == "Input.dispatchMouseEvent"));
    assert!(methods.iter().any(|m| m == "Input.dispatchKeyEvent"));
    assert!(methods.iter().any(|m| m == "Target.activateTarget"));
    assert!(methods.iter().any(|m| m == "Page.captureScreenshot"));

    if temp_dir.exists() {
        let rm_res = std::fs::remove_dir_all(&temp_dir);
        assert!(rm_res.is_ok());
    }
}
