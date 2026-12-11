// verification-level: V5
//! Wave-Opt Shard 3 security, taint propagation, binary HTTP `SaveToFile`, `MemoryValue` `Eq`,
//! and `OpenAI` zero-arg tool wire regression suite.

use std::collections::BTreeMap;

use flm_agent::{
    ContentPart, GenerateRequest, Message, Permission, Provenance, Role, Tool, ToolCallId,
    policy::extract_policy_inputs_from_args,
    sdk::{RemoteModelSpec, RemoteProtocol, remote_wire::build_remote_request_payload},
    taint::TurnTaint,
    tools::{
        HttpMethod, HttpRequestArgs, HttpRequestTool, MemoryValue, ResponseFormat,
        SpawnSubagentTool, http::client::truncate_to_utf8,
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[test]
fn test_truncate_to_utf8_preserves_multibyte_boundaries() {
    let sample = "alpha-🦀-omega";
    let bytes = sample.as_bytes();
    for limit in 0..=bytes.len() {
        let prefix = truncate_to_utf8(bytes, limit);
        assert!(prefix.len() <= limit);
        assert!(sample.starts_with(prefix));
    }
}

#[test]
fn test_memory_value_eq_is_transitive_at_ieee754_precision_boundary_and_signed_zero() {
    let base: i64 = 1_i64 << 53;
    let plus_one: i64 = base + 1;
    let as_float = 9_007_199_254_740_992.0_f64;

    let mv_base = MemoryValue::Integer(base);
    let mv_plus_one = MemoryValue::Integer(plus_one);
    let mv_float = MemoryValue::Float(as_float);

    assert_eq!(mv_base, mv_float, "2^53 is exactly representable in f64");
    assert_ne!(
        mv_plus_one, mv_float,
        "2^53 + 1 is not representable in f64 and must not compare equal to 2^53.0"
    );
    assert_ne!(mv_base, mv_plus_one);

    assert_eq!(
        MemoryValue::Float(0.0),
        MemoryValue::Float(-0.0),
        "+0.0 and -0.0 must both equal Integer(0) transitively"
    );
    assert_eq!(MemoryValue::Integer(0), MemoryValue::Float(-0.0));
}

#[test]
fn test_headless_taint_blocks_wget_and_policy_extracts_save_paths() {
    let tainted = TurnTaint::UntrustedNetwork;
    assert!(!tainted.is_headless_tool_call_allowed("wget", Permission::Pure));
    assert!(!tainted.is_headless_tool_call_allowed("curl", Permission::Pure));
    assert!(TurnTaint::Trusted.is_headless_tool_call_allowed("wget", Permission::Network));

    let raw_args: serde_json::Value = serde_json::from_str(
        r#"{"url":"https://example.com/a.bin","save_path":"downloads/a.bin","output_filename":"out.bin"}"#,
    )
    .expect("parse policy args JSON");
    let extracted = extract_policy_inputs_from_args("http_request", &raw_args);
    assert!(extracted.iter().any(|s| s == "downloads/a.bin"));
    assert!(extracted.iter().any(|s| s == "out.bin"));
    assert!(extracted.iter().any(|s| s == "https://example.com/a.bin"));
}

#[tokio::test]
async fn test_http_request_save_to_file_preserves_binary_bytes_and_honors_denylist() {
    let temp = tempfile::tempdir().expect("create workspace tempdir");
    let binary_payload: Vec<u8> = vec![0x89, 0x50, 0x4E, 0x47, 0xFF, 0xFE, 0x00, 0xC3, 0x28];

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local TCP listener");
    let addr = listener.local_addr().expect("read local listener addr");
    let payload_for_srv = binary_payload.clone();
    let server = tokio::spawn(async move {
        let (mut socket, _peer) = listener.accept().await.expect("accept client");
        let mut req_buf = [0_u8; 1024];
        let _n = socket.read(&mut req_buf).await.expect("read request");
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload_for_srv.len()
        );
        socket
            .write_all(header.as_bytes())
            .await
            .expect("write response headers");
        socket
            .write_all(&payload_for_srv)
            .await
            .expect("write binary response body");
    });

    let mut denylist = flm_config::FilesystemDenylistConfig::default();
    denylist.paths.push("forbidden_dir/**".to_owned());

    let tool = HttpRequestTool::new()
        .with_allow_loopback(true)
        .with_workspace_root(temp.path())
        .with_filesystem_denylist(denylist);

    let ok_args = serde_json::to_value(HttpRequestArgs {
        method: HttpMethod::Get,
        url: format!("http://{addr}/blob.bin"),
        headers: BTreeMap::new(),
        query_params: BTreeMap::new(),
        body: None,
        response_format: ResponseFormat::SaveToFile,
        save_path: Some("artifacts/blob.bin".to_owned()),
    })
    .expect("serialize HttpRequestArgs");

    let result_val = tool.execute(&ok_args).await.expect("binary save succeeds");
    server.await.expect("join local HTTP server");

    let saved_bytes =
        std::fs::read(temp.path().join("artifacts/blob.bin")).expect("read saved binary file");
    assert_eq!(
        saved_bytes, binary_payload,
        "SaveToFile must write exact binary bytes without UTF-8 lossy corruption"
    );
    assert!(result_val.to_string().contains("blob.bin"));

    // Verify denylist blocks SaveToFile against `forbidden_dir/secret.bin`
    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind second TCP listener");
    let addr2 = listener2.local_addr().expect("read second addr");
    let server2 = tokio::spawn(async move {
        let (mut socket, _peer) = listener2.accept().await.expect("accept second client");
        let mut req_buf = [0_u8; 1024];
        let _n = socket.read(&mut req_buf).await.expect("read second req");
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
            .await
            .expect("write second response");
    });

    let denied_args = serde_json::to_value(HttpRequestArgs {
        method: HttpMethod::Get,
        url: format!("http://{addr2}/ok"),
        headers: BTreeMap::new(),
        query_params: BTreeMap::new(),
        body: None,
        response_format: ResponseFormat::SaveToFile,
        save_path: Some("forbidden_dir/secret.bin".to_owned()),
    })
    .expect("serialize denied HttpRequestArgs");

    let err = tool
        .execute(&denied_args)
        .await
        .expect_err("denylisted save_path must be denied");
    server2.await.expect("join second server");
    assert!(err.to_string().contains("denylisted"), "got: {err}");
}

#[test]
fn test_spawn_subagent_replayed_provenance_propagates_child_final_taint() {
    let spawn_tool = SpawnSubagentTool::new(
        flm_agent::Policy::default(),
        std::collections::HashSet::new(),
    );

    let mcp_wave_result: serde_json::Value = serde_json::from_str(
        r#"{"status":"completed","granted_capabilities":["pure","read_local"],"output":"clean text summary","final_taint":"external_mcp"}"#,
    )
    .expect("parse mcp wave JSON");
    assert!(matches!(
        spawn_tool.replayed_provenance(&mcp_wave_result),
        Some(Provenance::UntrustedMcp { .. })
    ));

    let net_wave_result: serde_json::Value = serde_json::from_str(
        r#"{"status":"completed","granted_capabilities":["pure","read_local"],"output":"clean text summary","final_taint":"untrusted_network"}"#,
    )
    .expect("parse net wave JSON");
    assert!(matches!(
        spawn_tool.replayed_provenance(&net_wave_result),
        Some(Provenance::Network { .. })
    ));

    let clean_wave_result: serde_json::Value = serde_json::from_str(
        r#"{"status":"completed","granted_capabilities":["pure","read_local"],"output":"clean text summary","final_taint":"trusted"}"#,
    )
    .expect("parse clean wave JSON");
    assert_eq!(spawn_tool.replayed_provenance(&clean_wave_result), None);
}

#[test]
fn test_sdk_openai_wire_normalizes_empty_tool_arguments_to_json_object() {
    let spec = RemoteModelSpec::new(
        "https://api.openai.com/v1/chat/completions",
        "gpt-test-model",
    );
    let mut assistant = Message::new(Role::Assistant, "");
    assistant.content = vec![ContentPart::ToolCall {
        id: ToolCallId::new("call_zero_arg"),
        name: "clock".to_owned(),
        arguments: String::new(),
    }];
    let req = GenerateRequest {
        messages: vec![Message::new(Role::User, "What time is it?"), assistant],
        ..GenerateRequest::default()
    };
    let (_url, _headers, body_json) =
        build_remote_request_payload(&spec, RemoteProtocol::OpenAiCompatible, Some("sk-x"), &req)
            .expect("build OpenAI wire payload");
    assert!(
        body_json.contains(r#""arguments":"{}""#),
        "empty tool call arguments must serialize as \"{{}}\": {body_json}"
    );
}
