// verification-level: V5
//! Tests for milestone L16.11: Web search pluggable provider and API key hygiene.
#![cfg(test)]

use std::{
    io::{Read as _, Write as _},
    net::TcpListener,
    sync::Arc,
};

use flm_agent::{
    ApiKey, Decision, MockSearchProvider, Permission, Policy, SearchResult, Tool, ToolError,
    ToolName, ToolRegistry, WebSearchTool,
    names::{ENV_FLM_WEB_SEARCH_API_KEY, TOOL_NAME_WEB_SEARCH},
    resolve_api_key_from_env, validate_search_query,
};
use serde_json::json;

#[tokio::test]
async fn test_web_search_mock_results() {
    let mock = Arc::new(MockSearchProvider::new());
    mock.add_query_results(
        "rust async",
        vec![
            SearchResult::new(
                "Asynchronous Programming in Rust".to_owned(),
                "https://rust-lang.org/async".to_owned(),
                "A guide to writing asynchronous programs in Rust.".to_owned(),
            ),
            SearchResult::new(
                "Tokio Overview".to_owned(),
                "https://tokio.rs".to_owned(),
                "An asynchronous runtime for Rust.".to_owned(),
            ),
        ],
    );

    let tool = WebSearchTool::new(mock.clone()).with_limits(5, 10);
    assert_eq!(tool.permission(), Permission::Network);
    assert_eq!(tool.name().as_str(), TOOL_NAME_WEB_SEARCH);

    let args = json!({ "query": "rust async", "limit": 1 });
    let Ok(res) = tool.execute(&args).await else {
        panic!("search should succeed");
    };

    assert_eq!(
        res.get("count").and_then(serde_json::Value::as_u64),
        Some(1)
    );
    let Some(results) = res.get("results").and_then(serde_json::Value::as_array) else {
        panic!("results should be array");
    };
    assert_eq!(results.len(), 1);
    let Some(search_hit) = results.first() else {
        panic!("missing first result");
    };
    assert_eq!(
        search_hit.get("title").and_then(serde_json::Value::as_str),
        Some("Asynchronous Programming in Rust")
    );

    let recorded = mock.recorded_queries();
    assert_eq!(recorded.len(), 1);
    let Some(query_entry) = recorded.first() else {
        panic!("missing first record");
    };
    assert_eq!(query_entry.0, "rust async");
    assert_eq!(query_entry.1, 1);
}

#[tokio::test]
async fn test_web_search_query_validation() {
    let tool = WebSearchTool::with_mock();

    // 1. Missing query
    let Err(err_missing) = tool.execute(&json!({})).await else {
        panic!("expected missing query error");
    };
    assert!(matches!(err_missing, ToolError::InvalidArgs { .. }));

    // 2. Empty query string
    let Err(err_empty) = tool.execute(&json!({ "query": "" })).await else {
        panic!("expected empty query error");
    };
    assert!(matches!(err_empty, ToolError::InvalidArgs { .. }));

    // 3. Whitespace-only query
    let Err(err_ws) = tool.execute(&json!({ "query": "   \t\n  " })).await else {
        panic!("expected whitespace query error");
    };
    assert!(matches!(err_ws, ToolError::InvalidArgs { .. }));

    // 4. Overlong query > 1000 chars
    let overlong = "a".repeat(1005);
    let Err(err_overlong) = tool.execute(&json!({ "query": overlong })).await else {
        panic!("expected overlong query error");
    };
    assert!(matches!(err_overlong, ToolError::InvalidArgs { .. }));

    // 5. Standalone validation function
    assert!(validate_search_query("").is_err());
    assert!(validate_search_query("   ").is_err());
    let Ok(validated) = validate_search_query("  rust  ") else {
        panic!("expected valid query");
    };
    assert_eq!(validated, "rust");
}

#[test]
fn test_web_search_api_key_hygiene() {
    let secret = "super-secret-production-key-987654321";
    let key = ApiKey::new(secret);

    // 1. Never leaked in Debug
    let debug_str = format!("{key:?}");
    assert!(!debug_str.contains(secret));
    assert!(debug_str.contains("***"));

    // 2. Never leaked in Display
    let display_str = format!("{key}");
    assert!(!display_str.contains(secret));
    assert_eq!(display_str, "***");

    // 3. Serialized securely as masked
    let Ok(serialized) = serde_json::to_string(&key) else {
        panic!("serialize should succeed");
    };
    assert!(!serialized.contains(secret));
    assert_eq!(serialized, "\"***\"");

    // 4. Env resolution hygiene
    // SAFETY: Single-threaded test execution ensures no concurrent access to environment variables.
    unsafe {
        std::env::set_var(ENV_FLM_WEB_SEARCH_API_KEY, secret);
    }
    let Some(resolved) = resolve_api_key_from_env() else {
        panic!("should resolve key");
    };
    assert_eq!(resolved.expose_secret(), secret);
    assert_eq!(format!("{resolved}"), "***");

    // SAFETY: Single-threaded test execution ensures no concurrent access to environment variables.
    unsafe {
        std::env::remove_var(ENV_FLM_WEB_SEARCH_API_KEY);
    }
    assert!(resolve_api_key_from_env().is_none());
}

#[tokio::test]
async fn test_web_search_http_provider_roundtrip() {
    let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
        panic!("bind listener");
    };
    let Ok(addr) = listener.local_addr() else {
        panic!("local addr");
    };
    let secret = "top-secret-api-key-abc";

    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let n = stream.read(&mut buf).expect("read request bytes");
        let slice = &buf[..n];
        let req_str = String::from_utf8_lossy(slice);
        assert!(req_str.contains("Bearer top-secret-api-key-abc"));

        let body = json!({
            "results": [
                {
                    "title": "Search Result 1",
                    "url": "http://example.com/1",
                    "snippet": "First result snippet"
                }
            ]
        })
        .to_string();

        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let write_res = stream.write_all(resp.as_bytes());
        assert!(write_res.is_ok());
    });

    let endpoint = format!("http://{addr}/search");
    let provider = flm_agent::HttpSearchProvider::new(&endpoint, Some(ApiKey::new(secret)))
        .with_allow_loopback(true);

    let tool = WebSearchTool::new(Arc::new(provider));
    let Ok(result) = tool
        .execute(&json!({ "query": "flm rust", "limit": 5 }))
        .await
    else {
        panic!("search should succeed");
    };

    assert_eq!(
        result.get("count").and_then(serde_json::Value::as_u64),
        Some(1)
    );
    let first_title = result
        .get("results")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|obj| obj.get("title"))
        .and_then(serde_json::Value::as_str);
    assert_eq!(first_title, Some("Search Result 1"));

    assert!(server_handle.join().is_ok());
}

#[test]
fn test_web_search_registry_and_policy() {
    let mut registry = ToolRegistry::with_builtins(Policy::default_desktop());
    registry.register_search_tool(WebSearchTool::with_mock());
    let tool_name = ToolName::new(TOOL_NAME_WEB_SEARCH);

    assert!(registry.contains(&tool_name));
    let Some(tool) = registry.get(&tool_name) else {
        panic!("web_search registered");
    };
    assert_eq!(tool.permission(), Permission::Network);

    // Desktop default: Network is AskUser
    let Ok(decision) = registry.check_permission(&tool_name, None) else {
        panic!("check decision");
    };
    assert_eq!(decision, Decision::AskUser);

    // Mobile default: Network is AskUser
    let mut mobile_reg = ToolRegistry::with_builtins(Policy::default_mobile());
    mobile_reg.register_search_tool(WebSearchTool::with_mock());
    let Ok(mob_decision) = mobile_reg.check_permission(&tool_name, None) else {
        panic!("check mob decision");
    };
    assert_eq!(mob_decision, Decision::AskUser);
}

#[tokio::test]
async fn test_web_search_api_key_hygiene_on_http_failure() {
    let Ok(listener) = TcpListener::bind("127.0.0.1:0") else {
        panic!("bind listener");
    };
    let Ok(addr) = listener.local_addr() else {
        panic!("local addr");
    };
    let secret = "super-confidential-search-token-xyz";

    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept mock connection");
        let mut buf = [0u8; 1024];
        let bytes_read = stream.read(&mut buf).expect("read request");
        assert!(bytes_read > 0);
        let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: 26\r\n\r\n{\"error\": \"unauthorized\"}";
        let write_res = stream.write_all(resp.as_bytes());
        assert!(write_res.is_ok());
    });

    let endpoint = format!("http://{addr}/search");
    let provider = flm_agent::HttpSearchProvider::new(&endpoint, Some(ApiKey::new(secret)))
        .with_allow_loopback(true);

    let tool = WebSearchTool::new(Arc::new(provider));
    let Err(err) = tool.execute(&json!({ "query": "test query" })).await else {
        panic!("expected error on unauthorized response");
    };

    let err_msg = format!("{err}");
    assert!(
        !err_msg.contains(secret),
        "error message must not contain secret key"
    );

    assert!(server_handle.join().is_ok());
}
