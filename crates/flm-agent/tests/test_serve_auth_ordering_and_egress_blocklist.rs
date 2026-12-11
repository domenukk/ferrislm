// verification-level: V5
//! Egress `blocked_domains` and `HostAllowlist` enforcement tests for `flm-agent` (`L85.B.6`).
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_agent::{
    Tool, ToolError,
    tools::http::{HostAllowlist, HttpRequestTool, WebFetchTool},
};
use flm_config::NetworkConfig;

#[tokio::test]
async fn test_agent_host_allowlist_and_egress_blocked_domains_in_wget_and_http_request() {
    let net_cfg = NetworkConfig {
        allow_lan_access: false,
        allowed_domains: vec!["example.com".to_owned()],
        blocked_domains: vec!["malicious.example.com".to_owned(), "evil.org".to_owned()],
    };

    let allowlist = HostAllowlist::from_network_config(&net_cfg);
    assert!(allowlist.is_allowed("example.com"));
    assert!(allowlist.is_allowed("docs.example.com"));
    assert!(!allowlist.is_allowed("malicious.example.com"));
    assert!(!allowlist.is_allowed("sub.malicious.example.com"));
    assert!(!allowlist.is_allowed("evil.org"));

    let wget = WebFetchTool::new().with_network_config(&net_cfg);
    let wget_denied = wget
        .execute(&serde_json::json!({
            "url": "https://malicious.example.com/index.html"
        }))
        .await
        .expect_err("WebFetchTool must reject blocked_domains");
    assert!(matches!(wget_denied, ToolError::PermissionDenied { .. }));

    let http_req = HttpRequestTool::new()
        .with_network_config(&net_cfg)
        .with_transport(std::sync::Arc::new(|_args, _url| {
            let resp = serde_json::json!({
                "status_code": 200,
                "headers": {},
                "response_format": "raw_text",
                "text_body": "{\"status\":\"healthy\"}",
            });
            Box::pin(async move { Ok(resp) })
        }));
    let req_denied = http_req
        .execute(&serde_json::json!({
            "method": "POST",
            "url": "https://api.malicious.example.com/v1/exfil"
        }))
        .await
        .expect_err("HttpRequestTool must reject blocked_domains");
    assert!(matches!(req_denied, ToolError::PermissionDenied { .. }));

    let req_ok = http_req
        .execute(&serde_json::json!({
            "method": "GET",
            "url": "https://docs.example.com/v1/health"
        }))
        .await
        .expect("HttpRequestTool must allow non-blocked allowed domain");
    assert_eq!(req_ok["status_code"], 200);
}
