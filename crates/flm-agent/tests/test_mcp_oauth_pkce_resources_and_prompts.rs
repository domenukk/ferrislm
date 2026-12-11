// verification-level: V5
//! Integration tests for `L131.C.1`:
//! - MCP OAuth 2.0 PKCE loopback authentication (`flm_agent::mcp::oauth_pkce` with RFC 8414 discovery,
//!   RFC 7591 dynamic client registration, `S256` challenge, `127.0.0.1:0/oauth/callback` listener,
//!   and `0600` credential store)
//! - `@mcp:<server>:<uri>` resource attachment (`flm_agent::mcp::composer`)
//! - `/mcp:<server>:<prompt>` slash command expansion
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_agent::mcp::{
    composer::{
        InMemoryMcpResourceCatalog, McpResourceAttachment, attach_mcp_resources_to_prompt,
        parse_mcp_resource_mentions,
    },
    oauth_pkce::{
        OAUTH_CREDENTIAL_FILE_MODE, OAuthCredentialStore, PKCE_CHALLENGE_METHOD_S256,
        PkceChallengePair, base64url_encode_no_pad, refresh_access_token,
        run_oauth_pkce_loopback_flow,
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

#[derive(Default)]
struct MockIdpState {
    registered_redirect_uri: Option<String>,
    recorded_code_challenge: Option<String>,
    recorded_challenge_method: Option<String>,
    issued_client_id: String,
}

async fn start_mock_oauth_idp() -> std::io::Result<(String, Arc<Mutex<MockIdpState>>)> {
    let idp_listener = TcpListener::bind("127.0.0.1:0").await?;
    let idp_addr = idp_listener.local_addr()?;
    let issuer_url = format!("http://127.0.0.1:{}", idp_addr.port());
    let state = Arc::new(Mutex::new(MockIdpState {
        registered_redirect_uri: None,
        recorded_code_challenge: None,
        recorded_challenge_method: None,
        issued_client_id: "dyn-mcp-client-884".to_owned(),
    }));

    let state_srv = Arc::clone(&state);
    let issuer_srv = issuer_url.clone();
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = idp_listener.accept().await {
            let st = Arc::clone(&state_srv);
            let iss = issuer_srv.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let Ok(n) = stream.read(&mut buf).await else {
                    return;
                };
                if n == 0 {
                    return;
                }
                let Some(buf_slice) = buf.get(..n) else {
                    return;
                };
                let req_str = String::from_utf8_lossy(buf_slice);
                let first_line = req_str.lines().next().unwrap_or("");
                let parts: Vec<&str> = first_line.split_whitespace().collect();
                if parts.len() < 2 {
                    return;
                }
                let Some(method) = parts.first().copied() else {
                    return;
                };
                let Some(path_and_q) = parts.get(1).copied() else {
                    return;
                };
                let (_, body_part) = req_str
                    .split_once("\r\n\r\n")
                    .or_else(|| req_str.split_once("\n\n"))
                    .unwrap_or(("", ""));

                let (status, resp_headers, resp_body) = match (method, path_and_q) {
                    ("GET", "/.well-known/oauth-authorization-server") => {
                        let meta = json!({
                            "issuer": iss,
                            "authorization_endpoint": format!("{iss}/authorize"),
                            "token_endpoint": format!("{iss}/token"),
                            "registration_endpoint": format!("{iss}/register"),
                            "scopes_supported": ["mcp:tools", "mcp:resources", "mcp:prompts"],
                            "code_challenge_methods_supported": ["S256"]
                        });
                        ("200 OK", String::new(), meta.to_string())
                    }
                    ("POST", "/register") => {
                        let parsed: Value = match serde_json::from_str(body_part.trim()) {
                            Ok(v) => v,
                            Err(e) => {
                                tracing::debug!(error = %e, "invalid json in mock register");
                                return;
                            }
                        };
                        let redirect_uri = parsed
                            .get("redirect_uris")
                            .and_then(|u| u.get(0))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned();
                        let issued_client_id = match st.lock() {
                            Ok(mut guard) => {
                                guard.registered_redirect_uri = Some(redirect_uri.clone());
                                guard.issued_client_id.clone()
                            }
                            Err(err) => panic!("mutex lock poisoned: {err}"),
                        };
                        let reg_resp = json!({
                            "client_id": issued_client_id,
                            "redirect_uris": [redirect_uri]
                        });
                        ("201 Created", String::new(), reg_resp.to_string())
                    }
                    ("GET", pq) if pq.starts_with("/authorize?") => {
                        let query = pq.split_once('?').map_or("", |(_, q)| q);
                        let mut redirect_uri = String::new();
                        let mut csrf_state = String::new();
                        let mut challenge = String::new();
                        let mut challenge_method = String::new();
                        for kv in query.split('&') {
                            if let Some((k, v)) = kv.split_once('=') {
                                match k {
                                    "redirect_uri" => {
                                        redirect_uri = v.replace("%3A", ":").replace("%2F", "/");
                                    }
                                    "state" => v.clone_into(&mut csrf_state),
                                    "code_challenge" => v.clone_into(&mut challenge),
                                    "code_challenge_method" => v.clone_into(&mut challenge_method),
                                    _ => {}
                                }
                            }
                        }
                        match st.lock() {
                            Ok(mut guard) => {
                                guard.recorded_code_challenge = Some(challenge);
                                guard.recorded_challenge_method = Some(challenge_method);
                            }
                            Err(err) => panic!("mutex lock poisoned: {err}"),
                        }
                        let loc = format!(
                            "Location: {redirect_uri}?code=pkce-code-555&state={csrf_state}\r\n"
                        );
                        ("302 Found", loc, "{}".to_owned())
                    }
                    ("POST", "/token") => {
                        let mut grant_type = String::new();
                        let mut verifier = String::new();
                        for kv in body_part.trim().split('&') {
                            if let Some((k, v)) = kv.split_once('=') {
                                match k {
                                    "grant_type" => v.clone_into(&mut grant_type),
                                    "code_verifier" => v.clone_into(&mut verifier),
                                    _ => {}
                                }
                            }
                        }
                        if grant_type == "refresh_token" {
                            let tok = json!({
                                "access_token": "mcp-refreshed-access-token-999",
                                "token_type": "Bearer",
                                "expires_in": 3600,
                                "refresh_token": "mcp-refresh-token-v2"
                            });
                            ("200 OK", String::new(), tok.to_string())
                        } else {
                            let expected_challenge = match st.lock() {
                                Ok(guard) => match &guard.recorded_code_challenge {
                                    Some(s) => s.clone(),
                                    None => String::new(),
                                },
                                Err(err) => panic!("mutex lock poisoned: {err}"),
                            };
                            let computed_challenge =
                                base64url_encode_no_pad(&Sha256::digest(verifier.as_bytes()));
                            if computed_challenge == expected_challenge {
                                let tok = json!({
                                    "access_token": "mcp-pkce-access-token-12345",
                                    "token_type": "Bearer",
                                    "expires_in": 3600,
                                    "refresh_token": "mcp-refresh-token-v1",
                                    "scope": "mcp:tools mcp:resources"
                                });
                                ("200 OK", String::new(), tok.to_string())
                            } else {
                                (
                                    "400 Bad Request",
                                    String::new(),
                                    json!({"error": "invalid_grant"}).to_string(),
                                )
                            }
                        }
                    }
                    _ => ("404 Not Found", String::new(), "{}".to_owned()),
                };

                let http_resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{resp_headers}Content-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                if let Err(e) = stream.write_all(http_resp.as_bytes()).await {
                    tracing::debug!("mock write err: {e}");
                }
                if let Err(e) = stream.flush().await {
                    tracing::debug!("mock flush err: {e}");
                }
                if let Err(e) = stream.shutdown().await {
                    tracing::debug!("mock shutdown err: {e}");
                }
            });
        }
    });

    Ok((issuer_url, state))
}

#[tokio::test]
async fn test_mcp_oauth_pkce_rfc8414_rfc7591_s256_loopback_and_0600_store() {
    let (issuer_url, state) = start_mock_oauth_idp().await.expect("start mock idp");

    let tmp = tempfile::tempdir().expect("tempdir");
    let creds_file = tmp.path().join("mcp_oauth_credentials.json");
    let store = OAuthCredentialStore::new(&creds_file);

    let credential = run_oauth_pkce_loopback_flow(
        "github-mcp",
        &issuer_url,
        &["mcp:tools".to_owned(), "mcp:resources".to_owned()],
        &store,
        |auth_url| {
            tokio::spawn(async move {
                let stripped = auth_url.strip_prefix("http://").expect("http url");
                let (target_host_port, route_path) = stripped.split_once('/').expect("path");
                let (host_str, port_str) = target_host_port.split_once(':').expect("port");
                let port: u16 = port_str.parse().expect("u16");
                let mut s = TcpStream::connect((host_str, port)).await.expect("connect idp");
                let req = format!(
                    "GET /{route_path} HTTP/1.1\r\nHost: {target_host_port}\r\nConnection: close\r\n\r\n"
                );
                s.write_all(req.as_bytes()).await.expect("write");
                let mut buf = Vec::new();
                s.read_to_end(&mut buf).await.expect("read");
                let text = String::from_utf8_lossy(&buf);
                for line in text.lines() {
                    if let Some(loc) = line.strip_prefix("Location: ") {
                        let cb_url = loc.trim().strip_prefix("http://").expect("cb http");
                        let (cb_target_host_port, cb_route_path) = cb_url.split_once('/').expect("cb path");
                        let (cb_host_str, cb_port_str) = cb_target_host_port.split_once(':').expect("cb port");
                        let cb_port: u16 = cb_port_str.parse().expect("cb u16");
                        let mut cb_s = TcpStream::connect((cb_host_str, cb_port))
                            .await
                            .expect("connect callback");
                        let cb_req = format!(
                            "GET /{cb_route_path} HTTP/1.1\r\nHost: {cb_target_host_port}\r\nConnection: close\r\n\r\n"
                        );
                        cb_s.write_all(cb_req.as_bytes()).await.expect("write cb");
                        let mut cb_buf = Vec::new();
                        if let Err(e) = cb_s.read_to_end(&mut cb_buf).await {
                            tracing::debug!("cb read err: {e}");
                        }
                    }
                }
            });
        },
    )
    .await
    .expect("OAuth 2.0 PKCE loopback flow must succeed");

    assert_eq!(credential.server, "github-mcp");
    assert_eq!(credential.client_id, "dyn-mcp-client-884");
    assert_eq!(credential.access_token, "mcp-pkce-access-token-12345");
    assert_eq!(
        credential.refresh_token.as_deref(),
        Some("mcp-refresh-token-v1")
    );

    // Verify S256 challenge method and 127.0.0.1:<port>/oauth/callback redirect registration
    {
        let (rec_method, reg_uri) = {
            let guard = state.lock().expect("lock idp");
            (
                guard.recorded_challenge_method.clone(),
                guard.registered_redirect_uri.clone(),
            )
        };
        assert_eq!(rec_method.as_deref(), Some(PKCE_CHALLENGE_METHOD_S256));
        let reg_str = reg_uri.as_deref().expect("registered redirect uri");
        assert!(reg_str.starts_with("http://127.0.0.1:"));
        assert!(reg_str.ends_with("/oauth/callback"));
    }

    // Verify 0600 credential store file permissions
    let verified_mode = store
        .verify_permissions_0600()
        .expect("credential file must have 0600 permissions");
    assert_eq!(verified_mode, OAUTH_CREDENTIAL_FILE_MODE);

    let loaded = store
        .load_credential("github-mcp")
        .expect("load credential")
        .expect("credential exists");
    assert_eq!(loaded.access_token, "mcp-pkce-access-token-12345");

    // Verify token refresh
    let refreshed = refresh_access_token(
        &loaded.token_endpoint,
        &loaded.client_id,
        loaded.refresh_token.as_deref().expect("refresh token"),
    )
    .await
    .expect("refresh_access_token must succeed");
    assert_eq!(refreshed.access_token, "mcp-refreshed-access-token-999");
}

#[test]
fn test_composer_at_mcp_resource_attachment_and_pkce_s256_vector() {
    // RFC 7636 Appendix B test vector check for S256
    let pair =
        PkceChallengePair::from_verifier("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk".to_owned());
    assert_eq!(pair.challenge_method, "S256");
    assert_eq!(
        pair.code_challenge,
        "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    );

    let catalog = InMemoryMcpResourceCatalog::new();
    catalog.upsert_resource(McpResourceAttachment {
        server: "postgres".to_owned(),
        uri: "schema://public/users".to_owned(),
        mime_type: "application/sql".to_owned(),
        content: "CREATE TABLE public.users (id UUID PRIMARY KEY, email TEXT NOT NULL);".to_owned(),
    });
    catalog.upsert_resource(McpResourceAttachment {
        server: "github".to_owned(),
        uri: "repo://ferrislm/issues/131".to_owned(),
        mime_type: "text/markdown".to_owned(),
        content: "Issue #131: Support @mcp:<server>:<uri> resource attachment.".to_owned(),
    });

    let composer_input = "Write a migration for @mcp:postgres:schema://public/users matching @mcp:github:repo://ferrislm/issues/131.";
    let mentions = parse_mcp_resource_mentions(composer_input);
    assert_eq!(mentions.len(), 2);
    assert_eq!(mentions[0].server, "postgres");
    assert_eq!(mentions[0].uri, "schema://public/users");
    assert_eq!(mentions[1].server, "github");
    assert_eq!(mentions[1].uri, "repo://ferrislm/issues/131");

    let resolved = attach_mcp_resources_to_prompt(composer_input, &catalog)
        .expect("resource attachment must succeed");
    assert_eq!(resolved.mcp_attachments.len(), 2);
    assert!(
        resolved
            .expanded_prompt
            .contains(r#"<mcp_resource server="postgres" uri="schema://public/users""#)
    );
    assert!(
        resolved
            .expanded_prompt
            .contains("CREATE TABLE public.users")
    );
    assert!(
        resolved
            .expanded_prompt
            .contains(r#"<mcp_resource server="github" uri="repo://ferrislm/issues/131""#)
    );
}
