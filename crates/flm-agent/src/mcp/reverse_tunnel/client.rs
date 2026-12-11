//! Peripheral-side [`ReverseMcpTunnelClient`] and [`ReverseMcpTunnelSession`] watchdog loop (`L138.C.1`, `[P2-1]`).

use std::{sync::Arc, time::Duration};

use serde_json::Value;
use tokio::sync::watch;

use super::{
    BASE_TUNNEL_RECONNECT_DELAY_MS, DEFAULT_MESH_HOST_DEVICE_TOOLS,
    DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT, DEFAULT_TUNNEL_IDLE_READ_TIMEOUT, MAX_TUNNEL_FRAME_BYTES,
    MAX_TUNNEL_RECONNECT_DELAY_MS, MESH_ROUTE_REGISTER, MESH_ROUTE_RESPOND, MESH_ROUTE_TUNNEL,
    MeshTunnelRegisterRequest, MeshTunnelRegisterResponse, MeshTunnelRespondRequest, cfg_err,
    is_safe_mesh_peripheral_tool, normalize_mesh_node_slug, strip_dangerous_mesh_tools,
    transport_err,
};
use crate::{
    mcp::{
        error::McpError,
        log::duration_millis,
        reverse_tunnel_http::{
            TunnelHttpPostParams, http_post_json, open_tunnel_stream, parse_hub_authority,
            parse_strict_http_status, read_bounded_line, validate_tunnel_auth_token,
        },
        server::McpServerAdapter,
        transport::jsonrpc::{
            JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS, JsonRpcError, JsonRpcRequest,
            JsonRpcResponse, METHOD_TOOLS_CALL, METHOD_TOOLS_LIST, ToolsListResult,
        },
    },
    permission::Permission,
    tool::ToolSpec,
    types::ToolName,
};

/// Active handle to a running outbound [`ReverseMcpTunnelClient`] session.
#[derive(Debug)]
pub struct ReverseMcpTunnelSession {
    /// Registration summary returned by the hub.
    pub registration: MeshTunnelRegisterResponse,
    shutdown_tx: watch::Sender<bool>,
    responded_tool_calls_rx: watch::Receiver<usize>,
    task_handle: tokio::task::JoinHandle<()>,
}

impl ReverseMcpTunnelSession {
    /// Returns the number of `tools/call` responses acknowledged by the hub (`POST /v1/flm/mesh/respond`).
    #[must_use]
    pub fn responded_tool_calls(&self) -> usize {
        *self.responded_tool_calls_rx.borrow()
    }

    /// Waits until at least `target` `tools/call` responses have been posted back to the hub and acknowledged,
    /// or the background reverse-tunnel session terminates.
    pub async fn wait_for_responded_tool_calls(&mut self, target: usize) -> usize {
        while *self.responded_tool_calls_rx.borrow_and_update() < target {
            if let Err(err) = self.responded_tool_calls_rx.changed().await {
                tracing::trace!(error = %err, "reverse tunnel responded_tool_calls watch closed");
                break;
            }
        }
        *self.responded_tool_calls_rx.borrow()
    }

    /// Signals the background reverse tunnel task to stop and awaits its termination.
    pub async fn shutdown(self) {
        if let Err(err) = self.shutdown_tx.send(true) {
            tracing::debug!(error = %err, "reverse tunnel session already shut down");
        }
        if let Err(err) = self.task_handle.await {
            tracing::debug!(error = %err, "reverse tunnel background task join finished");
        }
    }
}

/// Peripheral-side client that dials out to a home `flm-serve` or `UniversalPeerNode` hub.
#[derive(Debug)]
pub struct ReverseMcpTunnelClient {
    node_slug: String,
    use_tls: bool,
    tls_host: String,
    connect_addr: String,
    host_header: String,
    auth_token: Option<String>,
    adapter: Arc<McpServerAdapter>,
    extra_tools: Vec<ToolSpec>,
    idle_read_timeout: Duration,
}

impl ReverseMcpTunnelClient {
    /// Creates a new [`ReverseMcpTunnelClient`] for `node_slug` targeting `hub_base_url`.
    ///
    /// # Errors
    /// Returns [`McpError::Configuration`] if `node_slug` or `hub_base_url` is malformed.
    pub fn new(
        node_slug: impl Into<String>,
        hub_base_url: impl Into<String>,
        adapter: Arc<McpServerAdapter>,
    ) -> Result<Self, McpError> {
        let raw_slug = node_slug.into();
        let slug = normalize_mesh_node_slug(&raw_slug).map_err(|r| cfg_err(&raw_slug, r))?;
        let raw_url = hub_base_url.into();
        if raw_url.chars().any(|c| c.is_control() || c.is_whitespace()) {
            return Err(cfg_err(
                &slug,
                "hub URL contains forbidden whitespace or control characters",
            ));
        }
        let base_url = raw_url.trim_end_matches('/').to_owned();
        let (use_tls, tls_host, connect_addr, host_header) = parse_hub_authority(&slug, &base_url)?;
        Ok(Self {
            node_slug: slug,
            use_tls,
            tls_host,
            connect_addr,
            host_header,
            auth_token: None,
            adapter,
            extra_tools: Vec::new(),
            idle_read_timeout: DEFAULT_TUNNEL_IDLE_READ_TIMEOUT,
        })
    }

    /// Configures the Bearer authentication token presented to the hub.
    #[must_use]
    pub fn with_auth_token(mut self, token: impl Into<String>) -> Self {
        self.auth_token = Some(token.into());
        self
    }

    /// Configures the SSE idle read watchdog timeout (default [`DEFAULT_TUNNEL_IDLE_READ_TIMEOUT`], `45s`).
    #[must_use]
    pub const fn with_idle_read_timeout(mut self, timeout: Duration) -> Self {
        self.idle_read_timeout = timeout;
        self
    }

    /// Appends additional [`ToolSpec`]s to advertise during registration.
    #[must_use]
    pub fn with_extra_tool_specs(mut self, specs: Vec<ToolSpec>) -> Self {
        self.extra_tools.extend(specs);
        self
    }

    /// Returns the sanitized [`ToolSpec`] manifest restricting peripheral mesh exposure to
    /// [`DEFAULT_MESH_HOST_DEVICE_TOOLS`] or read-only (`Pure` / `ReadLocal`) non-forbidden tools.
    #[must_use]
    pub fn sanitized_tool_specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self
            .adapter
            .registry
            .llm_definitions()
            .into_iter()
            .filter(|def| is_tool_permitted_on_mesh_adapter(&self.adapter, &def.name))
            .map(|def| {
                ToolSpec::new(
                    ToolName::new(def.name),
                    def.description,
                    def.parameter_schema,
                )
            })
            .collect();
        for extra in &self.extra_tools {
            if is_tool_permitted_on_mesh_adapter(&self.adapter, extra.name.as_str())
                && !specs.iter().any(|s| s.name == extra.name)
            {
                specs.push(extra.clone());
            }
        }
        strip_dangerous_mesh_tools(specs)
    }

    /// Registers this peripheral node with the hub (`POST /v1/flm/mesh/register`) and opens the reverse tunnel (`GET /v1/flm/mesh/tunnel`).
    ///
    /// # Errors
    /// Returns [`McpError`] if registration or opening the tunnel stream fails.
    pub async fn connect(self) -> Result<ReverseMcpTunnelSession, McpError> {
        if let Some(ref tok) = self.auth_token {
            validate_tunnel_auth_token(&self.node_slug, tok)?;
        }

        let reg_req = MeshTunnelRegisterRequest {
            node_slug: self.node_slug.clone(),
            auth_token: self.auth_token.clone(),
            tools: self.sanitized_tool_specs(),
        };
        let reg_body = serde_json::to_string(&reg_req).map_err(|e| McpError::ProtocolError {
            server_id: self.node_slug.clone(),
            reason: e.to_string(),
        })?;

        let (responded_tool_calls_tx, responded_tool_calls_rx) = watch::channel(0usize);
        let cfg = Arc::new(TunnelReconnectEndpoint {
            node_slug: self.node_slug,
            use_tls: self.use_tls,
            tls_host: self.tls_host,
            connect_addr: self.connect_addr,
            host_header: self.host_header,
            auth_token: self.auth_token,
            reg_body,
            idle_read_timeout: self.idle_read_timeout,
            adapter: self.adapter,
            responded_tool_calls_tx,
        });

        let (registration, initial_reader) = establish_tunnel_connection(&cfg).await?;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let task_handle = tokio::spawn(run_tunnel_watchdog_and_reconnect_loop(
            cfg,
            initial_reader,
            shutdown_rx,
        ));

        Ok(ReverseMcpTunnelSession {
            registration,
            shutdown_tx,
            responded_tool_calls_rx,
            task_handle,
        })
    }
}

struct TunnelReconnectEndpoint {
    node_slug: String,
    use_tls: bool,
    tls_host: String,
    connect_addr: String,
    host_header: String,
    auth_token: Option<String>,
    reg_body: String,
    idle_read_timeout: Duration,
    adapter: Arc<McpServerAdapter>,
    responded_tool_calls_tx: watch::Sender<usize>,
}

fn next_decorrelated_reconnect_delay_ms(prev_delay_ms: u64, attempt: u32) -> u64 {
    use fast_rands::Rand as _;
    let low = BASE_TUNNEL_RECONNECT_DELAY_MS;
    let high = prev_delay_ms
        .max(low)
        .saturating_mul(3)
        .min(MAX_TUNNEL_RECONNECT_DELAY_MS)
        .max(low);
    let span = high.saturating_sub(low).saturating_add(1);
    if span <= 1 {
        return low;
    }
    let rand_val = fast_rands::RomuDuoJrRand::new()
        .next()
        .wrapping_add(u64::from(attempt));
    low.saturating_add(rand_val % span)
}

async fn establish_tunnel_connection(
    cfg: &TunnelReconnectEndpoint,
) -> Result<
    (
        MeshTunnelRegisterResponse,
        tokio::io::BufReader<crate::tools::http::client::HttpStream>,
    ),
    McpError,
> {
    use tokio::io::{AsyncWriteExt as _, BufReader};

    let reg_raw = tokio::time::timeout(
        DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT,
        http_post_json(TunnelHttpPostParams {
            server_id: &cfg.node_slug,
            use_tls: cfg.use_tls,
            tls_host: &cfg.tls_host,
            connect_addr: &cfg.connect_addr,
            host_header: &cfg.host_header,
            path: MESH_ROUTE_REGISTER,
            auth_token: cfg.auth_token.as_deref(),
            json_body: &cfg.reg_body,
        }),
    )
    .await
    .map_err(|_elapsed| McpError::Timeout {
        server_id: cfg.node_slug.clone(),
        method: MESH_ROUTE_REGISTER.to_owned(),
        timeout_ms: duration_millis(DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT),
    })??;
    let registration: MeshTunnelRegisterResponse =
        serde_json::from_str(&reg_raw).map_err(|e| McpError::ProtocolError {
            server_id: cfg.node_slug.clone(),
            reason: format!("invalid register response: {e} ({reg_raw})"),
        })?;

    let mut stream = tokio::time::timeout(
        DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT,
        open_tunnel_stream(
            &cfg.node_slug,
            cfg.use_tls,
            &cfg.tls_host,
            &cfg.connect_addr,
        ),
    )
    .await
    .map_err(|_elapsed| McpError::Timeout {
        server_id: cfg.node_slug.clone(),
        method: MESH_ROUTE_TUNNEL.to_owned(),
        timeout_ms: duration_millis(DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT),
    })??;
    let auth_hdr = cfg
        .auth_token
        .as_ref()
        .map_or_else(String::new, |t| format!("Authorization: Bearer {t}\r\n"));
    let get_head = format!(
        "GET {MESH_ROUTE_TUNNEL}?node={} HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\nConnection: keep-alive\r\n{auth_hdr}\r\n",
        cfg.node_slug, cfg.host_header
    );
    tokio::time::timeout(
        DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT,
        stream.write_all(get_head.as_bytes()),
    )
    .await
    .map_err(|e| transport_err(&cfg.node_slug, format!("tunnel GET write timed out: {e}")))?
    .map_err(|e| transport_err(&cfg.node_slug, e))?;
    tokio::time::timeout(DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT, stream.flush())
        .await
        .map_err(|e| transport_err(&cfg.node_slug, format!("tunnel GET flush timed out: {e}")))?
        .map_err(|e| transport_err(&cfg.node_slug, e))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let status_bytes = tokio::time::timeout(
        DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT,
        read_bounded_line(
            &cfg.node_slug,
            &mut reader,
            &mut status_line,
            MAX_TUNNEL_FRAME_BYTES,
        ),
    )
    .await
    .map_err(|e| transport_err(&cfg.node_slug, format!("tunnel status line timed out: {e}")))??;
    if status_bytes == 0 {
        return Err(transport_err(
            &cfg.node_slug,
            "tunnel GET returned empty status line",
        ));
    }
    let status_code = parse_strict_http_status(&cfg.node_slug, &status_line)?;
    if status_code != 200 {
        return Err(transport_err(
            &cfg.node_slug,
            format!(
                "tunnel GET rejected ({status_code}): {}",
                status_line.trim()
            ),
        ));
    }
    loop {
        let mut hdr = String::new();
        let n = tokio::time::timeout(
            DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT,
            read_bounded_line(
                &cfg.node_slug,
                &mut reader,
                &mut hdr,
                MAX_TUNNEL_FRAME_BYTES,
            ),
        )
        .await
        .map_err(|e| {
            transport_err(&cfg.node_slug, format!("tunnel header read timed out: {e}"))
        })??;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
    }
    Ok((registration, reader))
}

async fn pump_single_tunnel_stream(
    cfg: &TunnelReconnectEndpoint,
    reader: &mut tokio::io::BufReader<crate::tools::http::client::HttpStream>,
    shutdown_rx: &mut watch::Receiver<bool>,
) -> bool {
    let mut line = String::new();
    loop {
        if *shutdown_rx.borrow() {
            return true;
        }
        line.clear();
        tokio::select! {
            biased;
            _ = shutdown_rx.changed() => return true,
            timed_read = tokio::time::timeout(
                cfg.idle_read_timeout,
                read_bounded_line(&cfg.node_slug, reader, &mut line, MAX_TUNNEL_FRAME_BYTES),
            ) => {
                let n = match timed_read {
                    Ok(Ok(bytes_read)) => bytes_read,
                    Ok(Err(err)) => {
                        tracing::warn!(node_slug = %cfg.node_slug, error = %err, "reverse tunnel SSE stream read aborted");
                        return false;
                    }
                    Err(_elapsed) => {
                        tracing::warn!(
                            node_slug = %cfg.node_slug,
                            idle_timeout_ms = duration_millis(cfg.idle_read_timeout),
                            "reverse tunnel SSE idle read watchdog expired; reconnecting"
                        );
                        return false;
                    }
                };
                if n == 0 {
                    return false;
                }
                let Some(payload) = line.trim().strip_prefix("data:").map(str::trim) else {
                    continue;
                };
                if !payload.starts_with('{') {
                    continue;
                }
                let rpc_req = match serde_json::from_str::<JsonRpcRequest>(payload) {
                    Ok(req) => req,
                    Err(err) => {
                        tracing::debug!(node_slug = %cfg.node_slug, error = %err, "ignoring malformed SSE JSON-RPC frame");
                        continue;
                    }
                };
                let is_tool_call = rpc_req.method == METHOD_TOOLS_CALL;
                let rpc_resp = tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => return true,
                    resp = execute_peripheral_rpc_safely(&cfg.adapter, &rpc_req) => resp,
                };
                let respond_payload = MeshTunnelRespondRequest {
                    node_slug: cfg.node_slug.clone(),
                    auth_token: cfg.auth_token.clone(),
                    response: rpc_resp,
                };
                let Ok(body) = serde_json::to_string(&respond_payload).map_err(|err| {
                    tracing::warn!(node_slug = %cfg.node_slug, error = %err, "failed serializing reverse tunnel response");
                }) else {
                    continue;
                };
                let post_fut = tokio::time::timeout(
                    DEFAULT_TUNNEL_HANDSHAKE_TIMEOUT,
                    http_post_json(TunnelHttpPostParams {
                        server_id: &cfg.node_slug,
                        use_tls: cfg.use_tls,
                        tls_host: &cfg.tls_host,
                        connect_addr: &cfg.connect_addr,
                        host_header: &cfg.host_header,
                        path: MESH_ROUTE_RESPOND,
                        auth_token: cfg.auth_token.as_deref(),
                        json_body: &body,
                    }),
                );
                tokio::select! {
                    biased;
                    _ = shutdown_rx.changed() => return true,
                    post_res = post_fut => match post_res {
                        Ok(Ok(_resp_body)) => {
                            if is_tool_call {
                                cfg.responded_tool_calls_tx.send_modify(|n| {
                                    *n = n.saturating_add(1);
                                });
                            }
                        }
                        Ok(Err(err)) => tracing::warn!(node_slug = %cfg.node_slug, error = %err, "failed posting reverse tunnel response"),
                        Err(elapsed) => tracing::warn!(node_slug = %cfg.node_slug, error = %elapsed, "timed out posting reverse tunnel response"),
                    },
                }
            }
        }
    }
}

async fn run_tunnel_watchdog_and_reconnect_loop(
    cfg: Arc<TunnelReconnectEndpoint>,
    initial_reader: tokio::io::BufReader<crate::tools::http::client::HttpStream>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let mut reader_opt = Some(initial_reader);
    let mut prev_delay_ms = BASE_TUNNEL_RECONNECT_DELAY_MS;
    let mut attempt: u32 = 0;
    loop {
        if let Some(mut active_reader) = reader_opt.take() {
            if pump_single_tunnel_stream(&cfg, &mut active_reader, &mut shutdown_rx).await {
                return;
            }
            drop(active_reader);
        }
        loop {
            if *shutdown_rx.borrow() {
                return;
            }
            attempt = attempt.saturating_add(1);
            let delay_ms = next_decorrelated_reconnect_delay_ms(prev_delay_ms, attempt);
            prev_delay_ms = delay_ms;
            tokio::select! {
                biased;
                _ = shutdown_rx.changed() => return,
                () = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
            }
            if *shutdown_rx.borrow() {
                return;
            }
            let connect_res = tokio::select! {
                biased;
                _ = shutdown_rx.changed() => return,
                res = establish_tunnel_connection(&cfg) => res,
            };
            match connect_res {
                Ok((_reg, new_reader)) => {
                    reader_opt = Some(new_reader);
                    prev_delay_ms = BASE_TUNNEL_RECONNECT_DELAY_MS;
                    attempt = 0;
                    break;
                }
                Err(err) => {
                    tracing::debug!(
                        node_slug = %cfg.node_slug,
                        attempt,
                        error = %err,
                        "reverse tunnel reconnect attempt failed; backing off"
                    );
                }
            }
        }
    }
}

fn is_tool_permitted_on_mesh_adapter(adapter: &McpServerAdapter, raw_name: &str) -> bool {
    if !is_safe_mesh_peripheral_tool(raw_name) {
        return false;
    }
    let trimmed_raw = raw_name.trim();
    if trimmed_raw.contains("__") {
        return false;
    }
    let short = trimmed_raw.to_ascii_lowercase();
    if DEFAULT_MESH_HOST_DEVICE_TOOLS.contains(&short.as_str()) {
        return true;
    }
    let tname = ToolName::new(trimmed_raw);
    adapter
        .registry
        .get(&tname)
        .is_some_and(|tool| matches!(tool.permission(), Permission::Pure | Permission::ReadLocal))
}

async fn execute_peripheral_rpc_safely(
    adapter: &McpServerAdapter,
    request: &JsonRpcRequest,
) -> JsonRpcResponse {
    if request.method == METHOD_TOOLS_LIST {
        let filtered = ToolsListResult {
            tools: adapter
                .list_tool_specs()
                .into_iter()
                .filter(|spec| is_tool_permitted_on_mesh_adapter(adapter, &spec.name))
                .collect(),
            next_cursor: None,
        };
        return match serde_json::to_value(filtered) {
            Ok(val) => JsonRpcResponse::success(Some(request.id.clone()), val),
            Err(err) => JsonRpcResponse::failure(
                Some(request.id.clone()),
                JsonRpcError::new(JSONRPC_INTERNAL_ERROR, err.to_string()),
            ),
        };
    }
    if request.method == METHOD_TOOLS_CALL {
        let tool_name = request
            .params
            .as_ref()
            .and_then(|p| p.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !is_tool_permitted_on_mesh_adapter(adapter, tool_name) {
            let msg = format!("Tool '{tool_name}' is forbidden on peripheral mesh nodes");
            return JsonRpcResponse::failure(
                Some(request.id.clone()),
                JsonRpcError::new(JSONRPC_INVALID_PARAMS, msg),
            );
        }
    }
    let resp = adapter.handle_jsonrpc_request(request).await;
    if resp.result.is_none() && resp.error.is_none() {
        JsonRpcResponse::failure(
            Some(request.id.clone()),
            JsonRpcError::new(JSONRPC_INTERNAL_ERROR, "empty MCP response"),
        )
    } else {
        resp
    }
}
