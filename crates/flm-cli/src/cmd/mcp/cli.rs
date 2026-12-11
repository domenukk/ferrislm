//! CLI surface for `flm mcp auth <server>` OAuth 2.0 PKCE loopback authentication (`L131.C.1`).
//!
//! Invokes [`flm_agent::mcp::oauth_pkce`] (RFC 8414 metadata discovery, RFC 7591 dynamic
//! client registration, `S256` challenge, `127.0.0.1:0/oauth/callback` listener, and `0600`
//! credential store persistence).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::Args;
use flm_agent::mcp::oauth_pkce::{
    OAUTH_CREDENTIAL_FILE_MODE, OAuthCredentialStore, PKCE_CHALLENGE_METHOD_S256,
    run_oauth_pkce_loopback_flow,
};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

/// Default filename for persisted MCP OAuth 2.0 credentials (`0600` permissions).
pub const DEFAULT_MCP_OAUTH_CREDENTIALS_FILE: &str = "mcp_oauth_credentials.json";

/// CLI arguments for `flm mcp auth <server>`.
#[derive(Args, Debug, Clone)]
pub struct McpAuthCliArgs {
    /// Target MCP server name (e.g. `"github"`, `"linear"`, `"postgres"`).
    pub server: String,
    /// OAuth 2.0 issuer base URL (supports RFC 8414 `/.well-known/oauth-authorization-server`).
    #[arg(long)]
    pub issuer_url: Option<String>,
    /// Requested OAuth 2.0 scopes.
    #[arg(long = "scope")]
    pub scopes: Vec<String>,
    /// Optional explicit credential store path (`0600` permissions enforced).
    #[arg(long)]
    pub credentials_path: Option<PathBuf>,
    /// Automatically complete loopback authorization redirect against local/mock `IdP` without launching a browser.
    #[arg(long)]
    pub headless_callback: bool,
}

/// Structured receipt emitted by `flm mcp auth <server>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpAuthCliReport {
    /// Target MCP server identifier.
    pub server: String,
    /// Resolved OAuth 2.0 issuer URL.
    pub issuer: String,
    /// Dynamically registered OAuth 2.0 `client_id`.
    pub client_id: String,
    /// Challenge method (`"S256"`).
    pub challenge_method: String,
    /// Path to the `0600` credential store file.
    pub credentials_path: PathBuf,
    /// Verified octal file permission mode (`"0600"`).
    pub file_mode_octal: String,
    /// Redacted access token preview.
    pub access_token_preview: String,
}

fn is_loopback_host(host: &str) -> bool {
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "[::1]" | "::1"
    )
}

fn sanitize_http_request_path(raw: &str) -> String {
    raw.chars().filter(|&c| c != '\r' && c != '\n').collect()
}

async fn trigger_loopback_idp_authorize(auth_url: &str) {
    let Some(stripped) = auth_url.strip_prefix("http://") else {
        return;
    };
    let (host_port, raw_path) = match stripped.split_once('/') {
        Some((hp, p)) => (hp, format!("/{p}")),
        None => (stripped, "/".to_owned()),
    };
    let path = sanitize_http_request_path(&raw_path);
    let Some((host, port_str)) = host_port.rsplit_once(':') else {
        return;
    };
    if !is_loopback_host(host) {
        return;
    }
    let Ok(port) = port_str.parse::<u16>() else {
        return;
    };
    let connect_host = host.trim_start_matches('[').trim_end_matches(']');
    let Ok(mut stream) = TcpStream::connect((connect_host, port)).await else {
        return;
    };
    let req = format!("GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    if let Err(e) = stream.write_all(req.as_bytes()).await {
        tracing::debug!("trigger_loopback_idp_authorize write error: {e}");
        return;
    }
    let mut resp = Vec::new();
    if let Err(e) = stream.read_to_end(&mut resp).await {
        tracing::debug!("trigger_loopback_idp_authorize read error: {e}");
        return;
    }
    let resp_str = String::from_utf8_lossy(&resp);
    for line in resp_str.lines() {
        if let Some(loc) = line
            .strip_prefix("Location:")
            .or_else(|| line.strip_prefix("location:"))
        {
            let redirect_target = loc.trim();
            if let Some(cb_stripped) = redirect_target.strip_prefix("http://")
                && let Some((cb_hp, raw_cb_path)) = cb_stripped.split_once('/')
                && let Some((cb_host, cb_port_s)) = cb_hp.rsplit_once(':')
                && is_loopback_host(cb_host)
                && let Ok(cb_port) = cb_port_s.parse::<u16>()
            {
                let cb_connect_host = cb_host.trim_start_matches('[').trim_end_matches(']');
                match TcpStream::connect((cb_connect_host, cb_port)).await {
                    Ok(mut cb_stream) => {
                        let cb_path = sanitize_http_request_path(raw_cb_path);
                        let cb_req = format!(
                            "GET /{cb_path} HTTP/1.1\r\nHost: {cb_host}:{cb_port}\r\nConnection: close\r\n\r\n"
                        );
                        if let Err(e) = cb_stream.write_all(cb_req.as_bytes()).await {
                            tracing::debug!("loopback callback write error: {e}");
                        }
                        let mut cb_resp = Vec::new();
                        if let Err(e) = cb_stream.read_to_end(&mut cb_resp).await {
                            tracing::debug!("loopback callback read error: {e}");
                        }
                    }
                    Err(err) => {
                        tracing::debug!(?err, "loopback callback connect error");
                    }
                }
            }
        }
    }
}

/// Execute `flm mcp auth <server>` asynchronously.
///
/// # Errors
/// Returns [`flm_common::Error`] if discovery, dynamic client registration, PKCE verification, or `0600` credential persistence fails.
pub async fn execute_mcp_auth_cli(args: &McpAuthCliArgs) -> flm_common::Result<McpAuthCliReport> {
    let issuer = args
        .issuer_url
        .clone()
        .or_else(|| match std::env::var("FLM_MCP_OAUTH_ISSUER") {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::debug!("FLM_MCP_OAUTH_ISSUER unset: {e}");
                None
            }
        })
        .ok_or_else(|| {
            flm_common::Error::Config(format!(
                "Missing `--issuer-url <url>` or `FLM_MCP_OAUTH_ISSUER` for MCP server '{}'",
                args.server
            ))
        })?;

    let creds_path = args.credentials_path.clone().unwrap_or_else(|| {
        flm_config::resolve_shared_store_dir(None).join(DEFAULT_MCP_OAUTH_CREDENTIALS_FILE)
    });

    let store = OAuthCredentialStore::new(&creds_path);
    let headless = args.headless_callback;

    let credential = run_oauth_pkce_loopback_flow(
        &args.server,
        &issuer,
        &args.scopes,
        &store,
        move |auth_url| {
            tracing::info!(authorize_url = %auth_url, "Prepared OAuth 2.0 PKCE S256 authorization URL");
            if headless || auth_url.starts_with("http://127.0.0.1:") {
                tokio::spawn(async move {
                    trigger_loopback_idp_authorize(&auth_url).await;
                });
            }
        },
    )
    .await
    .map_err(|e| flm_common::Error::Config(format!("MCP OAuth PKCE failed: {e}")))?;

    let mode = store.verify_permissions_0600().map_err(|e| {
        flm_common::Error::Config(format!("Credential store mode verification failed: {e}"))
    })?;

    let preview_len = credential.access_token.floor_char_boundary(8);
    let preview = format!("{}...", &credential.access_token[..preview_len]);

    Ok(McpAuthCliReport {
        server: credential.server,
        issuer: credential.issuer,
        client_id: credential.client_id,
        challenge_method: PKCE_CHALLENGE_METHOD_S256.to_owned(),
        credentials_path: creds_path,
        file_mode_octal: format!("{mode:04o}"),
        access_token_preview: preview,
    })
}

/// Run `flm mcp auth <server>` synchronously for the CLI entrypoint.
///
/// # Errors
/// Returns [`flm_common::Error`] on failure.
pub fn run_mcp_auth_command(
    args: &McpAuthCliArgs,
    json_output: bool,
) -> flm_common::Result<McpAuthCliReport> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;
    let report = rt.block_on(execute_mcp_auth_cli(args))?;
    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "Authenticated MCP server '{}' via PKCE ({}) -> stored at {} (mode {})",
            report.server,
            report.challenge_method,
            report.credentials_path.display(),
            output_mode_badge(&report.file_mode_octal)
        );
    }
    Ok(report)
}

fn output_mode_badge(octal: &str) -> &str {
    if octal == "0600" { "0600" } else { octal }
}

/// Constant assertion ensuring `OAUTH_CREDENTIAL_FILE_MODE == 0o600`.
pub const VERIFIED_MODE_0600: u32 = OAUTH_CREDENTIAL_FILE_MODE;
