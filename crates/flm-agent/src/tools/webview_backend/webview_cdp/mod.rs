#![forbid(unsafe_code)]
//! Persistent Chrome `DevTools` Protocol (`CDP`) Session Client, User Profile State Persistence,
//! and `PlaywrightBrowserBackend` (`Track L138.D.1`).
//!
//! Normative Reference: `docs/design/personal_assistant_and_channels.md` §5.1–§5.2.

use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};

use super::{ENV_VAR_PATH, EmbeddedDomSandboxBackend, WebSandboxConfig, WebSandboxJsHookRegistry};
use crate::tools::webview::{DEFAULT_WEBVIEW_TAB_ID, WebViewSession, WebViewTabState};

const CDP_IO_TIMEOUT: Duration = Duration::from_secs(3);
const PROFILE_STATE_FILENAME: &str = "flm_browser_profile.json";
const WS_HANDSHAKE_KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";

#[derive(Serialize)]
struct EmptyCdpParams {}

#[derive(Serialize)]
struct CdpActivateTargetParams<'a> {
    #[serde(rename = "targetId")]
    target_id: &'a str,
}

#[derive(Serialize)]
struct CdpUrlParams<'a> {
    url: &'a str,
}

#[derive(Serialize)]
struct CdpEvaluateParams<'a> {
    expression: &'a str,
    #[serde(rename = "returnByValue")]
    return_by_value: bool,
    #[serde(rename = "awaitPromise")]
    await_promise: bool,
}

#[derive(Serialize)]
struct CdpScreenshotParams<'a> {
    format: &'a str,
}

#[derive(Serialize)]
struct CdpMouseEventParams<'a> {
    #[serde(rename = "type")]
    event_type: &'a str,
    x: f64,
    y: f64,
    button: &'a str,
    #[serde(rename = "clickCount")]
    click_count: u32,
}

#[derive(Serialize)]
struct CdpKeyEventParams<'a> {
    #[serde(rename = "type")]
    event_type: &'a str,
    key: &'a str,
    text: &'a str,
}

/// Metadata for an open browser tab/page returned by `Target.getTargets` or `/json/list` (`Track L138.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpTargetInfo {
    /// Unique CDP target identifier.
    #[serde(alias = "id", alias = "targetId", default)]
    pub target_id: String,
    /// Target type (typically `"page"`).
    #[serde(rename = "type", default = "default_target_type")]
    pub target_type: String,
    /// Page title.
    #[serde(default)]
    pub title: String,
    /// Current page URL.
    #[serde(default)]
    pub url: String,
    /// Whether a `DevTools` session is currently attached.
    #[serde(default)]
    pub attached: bool,
    /// Optional WebSocket debugger URL for this target.
    #[serde(rename = "webSocketDebuggerUrl", default)]
    pub web_socket_debugger_url: Option<String>,
}

fn default_target_type() -> String {
    "page".to_owned()
}

/// Recorded CDP JSON-RPC command invocation for audit and deterministic test verification (`Track L138.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CdpCallRecord {
    /// Monotonic JSON-RPC request ID.
    pub id: u64,
    /// CDP method name (e.g. `"Page.navigate"`, `"Runtime.evaluate"`, `"Target.getTargets"`).
    pub method: String,
    /// JSON parameters object passed to the method.
    pub params: serde_json::Value,
}

/// Persistent browser profile snapshot stored in `WebSandboxConfig::user_data_dir` (`Track L138.D.1`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PersistentBrowserProfile {
    /// Persistent origin cookies (`name -> value`).
    #[serde(default)]
    pub cookies: BTreeMap<String, String>,
    /// Persistent `window.localStorage` key-value map.
    #[serde(default)]
    pub local_storage: BTreeMap<String, String>,
    /// Open browser tabs/pages across turns.
    #[serde(default)]
    pub tabs: Vec<WebViewTabState>,
    /// Active tab identifier.
    #[serde(default)]
    pub active_tab_id: String,
    /// Horizontal viewport scroll offset.
    #[serde(default)]
    pub scroll_x: f64,
    /// Vertical viewport scroll offset.
    #[serde(default)]
    pub scroll_y: f64,
}

impl PersistentBrowserProfile {
    /// Loads a [`PersistentBrowserProfile`] from `user_data_dir/flm_browser_profile.json` if present.
    #[must_use]
    pub fn load_from_dir(dir: &Path) -> Option<Self> {
        let path = dir.join(PROFILE_STATE_FILENAME);
        let raw = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                tracing::trace!(error = %err, path = %path.display(), "no existing browser profile state file");
                return None;
            }
        };
        match serde_json::from_str::<Self>(&raw) {
            Ok(profile) => Some(profile),
            Err(err) => {
                tracing::warn!(error = %err, path = %path.display(), "failed parsing persistent browser profile");
                None
            }
        }
    }

    /// Saves this [`PersistentBrowserProfile`] to `user_data_dir/flm_browser_profile.json`.
    ///
    /// # Errors
    ///
    /// Returns an error string if creating the directory, serializing the profile, or writing the file fails.
    pub fn save_to_dir(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create user_data_dir {}: {e}", dir.display()))?;
        let path = dir.join(PROFILE_STATE_FILENAME);
        let serialized = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize browser profile: {e}"))?;
        std::fs::write(&path, serialized)
            .map_err(|e| format!("failed to write browser profile {}: {e}", path.display()))
    }

    /// Hydrates `session` with cookies, `localStorage`, and tabs from this profile when not yet populated.
    pub fn hydrate_session(&self, session: &mut WebViewSession) {
        for (k, v) in &self.cookies {
            session
                .cookies
                .entry(k.clone())
                .or_insert_with(|| v.clone());
        }
        for (k, v) in &self.local_storage {
            session
                .local_storage
                .entry(k.clone())
                .or_insert_with(|| v.clone());
        }
        if session.tabs.len() <= 1 && session.dom_snapshot.is_none() && !self.tabs.is_empty() {
            session.tabs.clone_from(&self.tabs);
            if !self.active_tab_id.is_empty() {
                let _switched = session.switch_to_tab(&self.active_tab_id);
            }
        }
    }

    /// Captures the current state of `session` into a [`PersistentBrowserProfile`].
    #[must_use]
    pub fn from_session(session: &WebViewSession) -> Self {
        Self {
            cookies: session
                .cookies
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            local_storage: session
                .local_storage
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            tabs: session.tabs.clone(),
            active_tab_id: session.active_tab_id.clone(),
            scroll_x: session.scroll_x,
            scroll_y: session.scroll_y,
        }
    }
}

/// Chrome `DevTools` Protocol (`CDP`) HTTP & WebSocket JSON-RPC client (`Track L138.D.1`).
#[derive(Debug, Clone)]
pub struct CdpBrowserClient {
    endpoint: String,
    next_id: Arc<AtomicU64>,
    history: Arc<Mutex<Vec<CdpCallRecord>>>,
}

impl CdpBrowserClient {
    /// Creates a new [`CdpBrowserClient`] targeting `endpoint` (`http://127.0.0.1:9222` or `ws://127.0.0.1:9222/...`).
    #[must_use]
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into().trim().to_owned(),
            next_id: Arc::new(AtomicU64::new(1)),
            history: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Returns the configured CDP endpoint URL.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Returns a snapshot of all CDP JSON-RPC commands sent by this client.
    #[must_use]
    pub fn call_history(&self) -> Vec<CdpCallRecord> {
        match self.history.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Sends a CDP JSON-RPC command (`{"id", "method", "params"}`) over WebSocket or HTTP JSON-RPC
    /// and returns the `"result"` payload.
    ///
    /// # Errors
    ///
    /// Returns an error string if serialization, transport connection, or the remote CDP call fails.
    pub fn send_command(
        &self,
        method: &str,
        params: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let record = CdpCallRecord {
            id,
            method: method.to_owned(),
            params: params.clone(),
        };
        match self.history.lock() {
            Ok(mut guard) => guard.push(record),
            Err(poisoned) => poisoned.into_inner().push(record),
        }

        let mut payload_map = serde_json::Map::with_capacity(3);
        payload_map.insert("id".to_owned(), serde_json::Value::from(id));
        payload_map.insert(
            "method".to_owned(),
            serde_json::Value::String(method.to_owned()),
        );
        payload_map.insert("params".to_owned(), params);
        let payload = serde_json::Value::Object(payload_map);
        let raw_json = serde_json::to_string(&payload)
            .map_err(|e| format!("failed serializing CDP command: {e}"))?;

        if self.endpoint.starts_with("ws://") {
            return Self::send_ws_rpc(&self.endpoint, id, &raw_json);
        }
        if let Some(ws_url) = self.discover_ws_url() {
            match Self::send_ws_rpc(&ws_url, id, &raw_json) {
                Ok(val) => return Ok(val),
                Err(e) => {
                    tracing::debug!("WebSocket RPC failed during CDP discovery fallback: {e}");
                }
            }
        }
        self.send_http_rpc(&raw_json)
    }

    fn send_typed_command<P: Serialize>(
        &self,
        method: &str,
        params: &P,
    ) -> Result<serde_json::Value, String> {
        let params_val = serde_json::to_value(params)
            .map_err(|e| format!("failed serializing CDP params for {method}: {e}"))?;
        self.send_command(method, params_val)
    }

    /// Queries `Target.getTargets` to enumerate open browser tabs/pages (`Track L138.D.1`).
    ///
    /// # Errors
    ///
    /// Returns an error string if the `Target.getTargets` RPC fails.
    pub fn get_targets(&self) -> Result<Vec<CdpTargetInfo>, String> {
        let res = self.send_typed_command("Target.getTargets", &EmptyCdpParams {})?;
        if let Some(arr) = res
            .get("targetInfos")
            .or_else(|| res.get("targets"))
            .and_then(serde_json::Value::as_array)
        {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                match serde_json::from_value::<CdpTargetInfo>(item.clone()) {
                    Ok(info) => out.push(info),
                    Err(err) => {
                        tracing::debug!(error = %err, "ignoring malformed CdpTargetInfo item");
                    }
                }
            }
            return Ok(out);
        }
        Ok(Vec::new())
    }

    /// Activates/focuses the browser tab identified by `target_id` (`Target.activateTarget`).
    ///
    /// # Errors
    ///
    /// Returns an error string if the `Target.activateTarget` RPC fails.
    pub fn activate_target(&self, target_id: &str) -> Result<(), String> {
        let _res = self.send_typed_command(
            "Target.activateTarget",
            &CdpActivateTargetParams { target_id },
        )?;
        Ok(())
    }

    /// Creates a new browser tab/page navigated to `url` (`Target.createTarget`).
    ///
    /// # Errors
    ///
    /// Returns an error string if `url` violates HTTP(S)/SSRF policy or if the `Target.createTarget` RPC fails.
    pub fn create_target(&self, url: &str) -> Result<String, String> {
        validate_cdp_navigation_url(url)?;
        let res = self.send_typed_command("Target.createTarget", &CdpUrlParams { url })?;
        Ok(res
            .get("targetId")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("tab-new")
            .to_owned())
    }

    /// Navigates the active CDP page to `url` (`Page.navigate`), returning optional HTML if provided by the endpoint.
    ///
    /// # Errors
    ///
    /// Returns an error string if `url` violates HTTP(S)/SSRF policy or if the `Page.navigate` RPC fails.
    pub fn navigate_page(&self, url: &str) -> Result<Option<String>, String> {
        validate_cdp_navigation_url(url)?;
        let res = self.send_typed_command("Page.navigate", &CdpUrlParams { url })?;
        Ok(res
            .get("html")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned))
    }

    /// Evaluates a JavaScript expression in the active page (`Runtime.evaluate`).
    ///
    /// # Errors
    ///
    /// Returns an error string if the `Runtime.evaluate` RPC fails.
    pub fn evaluate_runtime(&self, expression: &str) -> Result<serde_json::Value, String> {
        self.send_typed_command(
            "Runtime.evaluate",
            &CdpEvaluateParams {
                expression,
                return_by_value: true,
                await_promise: true,
            },
        )
    }

    /// Captures a page screenshot via `Page.captureScreenshot` (returns base64 PNG string).
    ///
    /// # Errors
    ///
    /// Returns an error string if the `Page.captureScreenshot` RPC fails or omits `"data"`.
    pub fn capture_screenshot(&self) -> Result<String, String> {
        let res = self.send_typed_command(
            "Page.captureScreenshot",
            &CdpScreenshotParams { format: "png" },
        )?;
        res.get("data")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| "CDP Page.captureScreenshot response missing 'data'".to_owned())
    }

    /// Dispatches a synthetic mouse event via `Input.dispatchMouseEvent`.
    ///
    /// # Errors
    ///
    /// Returns an error string if the `Input.dispatchMouseEvent` RPC fails.
    pub fn dispatch_mouse_event(
        &self,
        event_type: &str,
        x: f64,
        y: f64,
        button: &str,
        click_count: u32,
    ) -> Result<(), String> {
        let _res = self.send_typed_command(
            "Input.dispatchMouseEvent",
            &CdpMouseEventParams {
                event_type,
                x,
                y,
                button,
                click_count,
            },
        )?;
        Ok(())
    }

    /// Dispatches a synthetic keyboard event via `Input.dispatchKeyEvent`.
    ///
    /// # Errors
    ///
    /// Returns an error string if the `Input.dispatchKeyEvent` RPC fails.
    pub fn dispatch_key_event(&self, event_type: &str, key: &str) -> Result<(), String> {
        let _res = self.send_typed_command(
            "Input.dispatchKeyEvent",
            &CdpKeyEventParams {
                event_type,
                key,
                text: if key.len() == 1 { key } else { "" },
            },
        )?;
        Ok(())
    }

    fn parse_host_port_and_path(url: &str) -> Option<(String, String)> {
        let trimmed = url.trim();
        if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) || trimmed.contains('\\') {
            return None;
        }
        // Reject wss:// and https:// on plaintext std::net::TcpStream CDP client (`SEC-12`).
        let after_scheme = trimmed
            .strip_prefix("ws://")
            .or_else(|| trimmed.strip_prefix("http://"))?;
        let (host_port, path) = match after_scheme.find(['/', '?', '#']) {
            Some(idx) => (&after_scheme[..idx], &after_scheme[idx..]),
            None => (after_scheme, "/"),
        };
        if host_port.is_empty() || host_port.contains('@') {
            return None;
        }
        let formatted_path = if path.starts_with('/') {
            path.to_owned()
        } else {
            format!("/{path}")
        };
        Some((host_port.to_owned(), formatted_path))
    }

    fn discover_ws_url(&self) -> Option<String> {
        const MAX_CDP_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;
        let (sock_addr, expected_host, expected_port, host_hdr, _) =
            match validate_and_resolve_cdp_endpoint(&self.endpoint) {
                Ok(tuple) => tuple,
                Err(err) => {
                    tracing::warn!(endpoint = %self.endpoint, error = %err, "CDP endpoint blocked or invalid during discovery");
                    return None;
                }
            };
        let mut stream = match TcpStream::connect_timeout(&sock_addr, CDP_IO_TIMEOUT) {
            Ok(s) => s,
            Err(err) => {
                tracing::trace!(error = %err, "CDP discovery connect failed");
                return None;
            }
        };
        if let Err(err) = stream.set_read_timeout(Some(CDP_IO_TIMEOUT)) {
            tracing::trace!(error = %err, "failed setting timeout on CDP discovery stream");
        }
        let req =
            format!("GET /json/version HTTP/1.1\r\nHost: {host_hdr}\r\nConnection: close\r\n\r\n");
        if let Err(err) = stream.write_all(req.as_bytes()) {
            tracing::trace!(error = %err, "failed writing /json/version request");
            return None;
        }
        let mut resp = String::new();
        let read_len = match (&mut stream)
            .take(MAX_CDP_RESPONSE_BYTES + 1)
            .read_to_string(&mut resp)
        {
            Ok(n) => n,
            Err(err) => {
                tracing::trace!(error = %err, "failed reading /json/version response");
                return None;
            }
        };
        let exceeded = match u64::try_from(read_len) {
            Ok(n) => n > MAX_CDP_RESPONSE_BYTES,
            Err(conv_err) => {
                tracing::warn!(error = %conv_err, "CDP /json/version length exceeded u64");
                true
            }
        };
        if exceeded {
            tracing::warn!("CDP /json/version response exceeded byte cap");
            return None;
        }
        let (_, body) = resp.split_once("\r\n\r\n")?;
        let parsed = match serde_json::from_str::<serde_json::Value>(body.trim()) {
            Ok(v) => v,
            Err(err) => {
                tracing::trace!(error = %err, "failed parsing /json/version response");
                return None;
            }
        };
        let ws_url = parsed
            .get("webSocketDebuggerUrl")
            .and_then(serde_json::Value::as_str)?;
        if !ws_url.trim().starts_with("ws://") {
            tracing::warn!(ws_url = %ws_url, "Rejected non-ws:// webSocketDebuggerUrl from CDP");
            return None;
        }
        let (ws_host_port, _) = Self::parse_host_port_and_path(ws_url)?;
        let (ws_host, ws_port) = match parse_cdp_authority_host_and_port(&ws_host_port) {
            Ok(pair) => pair,
            Err(err) => {
                tracing::warn!(error = %err, ws_url = %ws_url, "Rejected malformed webSocketDebuggerUrl authority from CDP");
                return None;
            }
        };
        if !ws_host.eq_ignore_ascii_case(&expected_host) || ws_port != expected_port {
            tracing::warn!(
                expected = %format!("{expected_host}:{expected_port}"),
                actual = %format!("{ws_host}:{ws_port}"),
                "Rejected cross-authority webSocketDebuggerUrl from CDP /json/version"
            );
            return None;
        }
        Some(ws_url.trim().to_owned())
    }

    fn send_http_rpc(&self, raw_json: &str) -> Result<serde_json::Value, String> {
        const MAX_CDP_RESPONSE_BYTES: u64 = 8 * 1024 * 1024;
        let (sock_addr, _host, _port, host_hdr, path) =
            validate_and_resolve_cdp_endpoint(&self.endpoint)?;
        let rpc_path = if path == "/" {
            "/json/rpc"
        } else {
            path.as_str()
        };
        let mut stream = TcpStream::connect_timeout(&sock_addr, CDP_IO_TIMEOUT)
            .map_err(|e| format!("failed connecting to CDP HTTP endpoint {host_hdr}: {e}"))?;
        if let Err(err) = stream.set_read_timeout(Some(CDP_IO_TIMEOUT)) {
            tracing::debug!(error = %err, "failed setting CDP HTTP read timeout");
        }
        let req = format!(
            "POST {rpc_path} HTTP/1.1\r\nHost: {host_hdr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw_json}",
            raw_json.len()
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("failed writing CDP HTTP request: {e}"))?;
        let mut resp = String::new();
        let read_len = (&mut stream)
            .take(MAX_CDP_RESPONSE_BYTES + 1)
            .read_to_string(&mut resp)
            .map_err(|e| format!("failed reading CDP HTTP response: {e}"))?;
        let exceeded = match u64::try_from(read_len) {
            Ok(n) => n > MAX_CDP_RESPONSE_BYTES,
            Err(conv_err) => {
                tracing::warn!(error = %conv_err, "CDP HTTP response length exceeded u64");
                true
            }
        };
        if exceeded {
            return Err(format!(
                "CDP HTTP response exceeded maximum {MAX_CDP_RESPONSE_BYTES} bytes"
            ));
        }
        let (_, body) = resp
            .split_once("\r\n\r\n")
            .ok_or_else(|| "malformed HTTP response from CDP endpoint".to_owned())?;
        Self::extract_rpc_result(body.trim())
    }

    fn send_ws_rpc(
        ws_url: &str,
        expected_id: u64,
        raw_json: &str,
    ) -> Result<serde_json::Value, String> {
        let (sock_addr, _host, _port, host_hdr, path) = validate_and_resolve_cdp_endpoint(ws_url)?;
        let mut stream = TcpStream::connect_timeout(&sock_addr, CDP_IO_TIMEOUT)
            .map_err(|e| format!("failed connecting to CDP WebSocket {host_hdr}: {e}"))?;
        if let Err(err) = stream.set_read_timeout(Some(CDP_IO_TIMEOUT)) {
            tracing::debug!(error = %err, "failed setting CDP WebSocket read timeout");
        }
        let handshake = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_hdr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {WS_HANDSHAKE_KEY}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(handshake.as_bytes())
            .map_err(|e| format!("failed writing WebSocket upgrade: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .map_err(|e| format!("failed reading WebSocket status line: {e}"))?;
        if !status_line.contains("101") {
            return Err(format!(
                "WebSocket upgrade rejected: {}",
                status_line.trim()
            ));
        }
        loop {
            let mut hdr = String::new();
            reader
                .read_line(&mut hdr)
                .map_err(|e| format!("failed reading WebSocket header: {e}"))?;
            if hdr == "\r\n" || hdr.is_empty() {
                break;
            }
        }

        let frame = encode_ws_client_text_frame(raw_json.as_bytes());
        reader
            .get_mut()
            .write_all(&frame)
            .map_err(|e| format!("failed writing WebSocket frame: {e}"))?;
        reader
            .get_mut()
            .flush()
            .map_err(|e| format!("failed flushing WebSocket frame: {e}"))?;

        for _ in 0..8 {
            let msg = read_ws_text_frame(&mut reader)?;
            let parsed: serde_json::Value = serde_json::from_str(&msg)
                .map_err(|e| format!("invalid JSON in CDP WebSocket frame: {e}"))?;
            if parsed.get("id").and_then(serde_json::Value::as_u64) == Some(expected_id) {
                if let Some(err_obj) = parsed.get("error") {
                    return Err(format!("CDP RPC error: {err_obj}"));
                }
                return Ok(parsed
                    .get("result")
                    .cloned()
                    .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new())));
            }
        }
        Err(format!(
            "timed out waiting for CDP response id={expected_id}"
        ))
    }

    fn extract_rpc_result(raw_body: &str) -> Result<serde_json::Value, String> {
        let parsed: serde_json::Value = serde_json::from_str(raw_body)
            .map_err(|e| format!("invalid JSON from CDP endpoint: {e}"))?;
        if let Some(err_obj) = parsed.get("error") {
            return Err(format!("CDP RPC error: {err_obj}"));
        }
        Ok(parsed.get("result").cloned().unwrap_or(parsed))
    }
}

fn encode_ws_client_text_frame(payload: &[u8]) -> Vec<u8> {
    let mask_key: [u8; 4] = [0x37, 0xfa, 0x21, 0x3d];
    let mut frame = Vec::with_capacity(payload.len() + 14);
    frame.push(0x81);
    match u8::try_from(payload.len()) {
        Ok(len8) if len8 < 0x7e => {
            frame.push(0x80 | len8);
        }
        _ => match u16::try_from(payload.len()) {
            Ok(len16) => {
                frame.push(0x80 | 0x7e);
                frame.extend_from_slice(&len16.to_be_bytes());
            }
            Err(_overflow) => {
                frame.push(0x80 | 0x7f);
                frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
            }
        },
    }
    frame.extend_from_slice(&mask_key);
    for (idx, &byte) in payload.iter().enumerate() {
        let mask_byte = mask_key.get(idx & 3).copied().unwrap_or(0x37);
        frame.push(byte ^ mask_byte);
    }
    frame
}

fn read_ws_text_frame<R: Read>(reader: &mut R) -> Result<String, String> {
    let mut header = [0u8; 2];
    reader
        .read_exact(&mut header)
        .map_err(|e| format!("failed reading WebSocket frame header: {e}"))?;
    let masked = (header[1] & 0x80) != 0;
    let len_code = usize::from(header[1] & 0x7f);
    let payload_len = if len_code == 126 {
        let mut ext = [0u8; 2];
        reader
            .read_exact(&mut ext)
            .map_err(|e| format!("failed reading 16-bit WebSocket length: {e}"))?;
        usize::from(u16::from_be_bytes(ext))
    } else if len_code == 127 {
        let mut ext = [0u8; 8];
        reader
            .read_exact(&mut ext)
            .map_err(|e| format!("failed reading 64-bit WebSocket length: {e}"))?;
        usize::try_from(u64::from_be_bytes(ext))
            .map_err(|e| format!("64-bit WebSocket payload length exceeds usize: {e}"))?
    } else {
        len_code
    };
    let max_ws_frame_bytes: usize = 32 * 1024 * 1024;
    if payload_len > max_ws_frame_bytes {
        return Err(format!(
            "WebSocket frame payload length {payload_len} exceeds maximum {max_ws_frame_bytes} bytes"
        ));
    }
    let mut mask_key = [0u8; 4];
    if masked {
        reader
            .read_exact(&mut mask_key)
            .map_err(|e| format!("failed reading WebSocket mask key: {e}"))?;
    }
    let mut payload = vec![0u8; payload_len];
    reader
        .read_exact(&mut payload)
        .map_err(|e| format!("failed reading WebSocket frame payload: {e}"))?;
    if masked {
        for (i, b) in payload.iter_mut().enumerate() {
            if let Some(&mask_byte) = mask_key.get(i & 3) {
                *b ^= mask_byte;
            }
        }
    }
    String::from_utf8(payload).map_err(|e| format!("WebSocket payload is not valid UTF-8: {e}"))
}

mod playwright;
pub use playwright::*;
