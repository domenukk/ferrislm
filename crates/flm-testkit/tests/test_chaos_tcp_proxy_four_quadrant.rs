// verification-level: V5
//! Integration tests for Track `L104.G.1`: `ChaosTcpProxy` & 4-Quadrant Ecosystem Fault-Injection Harness
//! (`DropAfterBytes`, `StallAfterBytes`, `FragmentChunks`, `InjectHttpStatusOnce`, `BandwidthCapBytesPerSec`).
#![cfg(test)]

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::Duration,
};

use flm_testkit::{ChaosFaultRule, ChaosTcpProxy};

fn spawn_range_and_sse_upstream() -> std::io::Result<std::net::SocketAddr> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    thread::Builder::new()
        .name("chaos-test-upstream".to_owned())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut conn = stream;
                let mut req = [0u8; 4096];
                let n = match conn.read(&mut req) {
                    Ok(n) => n,
                    Err(err) => {
                        tracing::debug!(%err, "Upstream read error");
                        continue;
                    }
                };
                let req_str = String::from_utf8_lossy(req.get(..n).unwrap_or(&[]));
                if req_str.contains("GET /hf/shard.safetensors") {
                    // Parse Range: bytes=<start>-
                    let mut start_offset = 0usize;
                    for line in req_str.lines() {
                        if let Some(rest) = line.strip_prefix("Range: bytes=")
                            && let Some(num_str) = rest.trim().strip_suffix('-')
                            && let Ok(parsed) = num_str.parse::<usize>()
                        {
                            start_offset = parsed;
                        }
                    }
                    let full_payload: Vec<u8> = (0u16..1024).map(|i| (i % 251) as u8).collect();
                    let slice = full_payload.get(start_offset..).unwrap_or(&[]);
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    if let Err(err) = conn.write_all(header.as_bytes()) {
                        tracing::debug!(%err, "Upstream write header error");
                        continue;
                    }
                    if let Err(err) = conn.write_all(slice) {
                        tracing::debug!(%err, "Upstream write body error");
                    }
                } else if req_str.contains("POST /v1/chat/completions") {
                    let sse_body = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"lo!\"}}]}\n\ndata: [DONE]\n\n";
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        sse_body.len()
                    );
                    if let Err(err) = conn.write_all(header.as_bytes()) {
                        tracing::debug!(%err, "Upstream SSE header error");
                        continue;
                    }
                    if let Err(err) = conn.write_all(sse_body.as_bytes()) {
                        tracing::debug!(%err, "Upstream SSE body error");
                    }
                } else if req_str.contains("POST /mcp/jsonrpc") {
                    let rpc_body = "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"status\":\"ok\",\"tools\":[\"read_file\",\"edit_file\"]}}\n";
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        rpc_body.len()
                    );
                    if let Err(err) = conn.write_all(header.as_bytes()) {
                        tracing::debug!(%err, "Upstream MCP header error");
                        continue;
                    }
                    if let Err(err) = conn.write_all(rpc_body.as_bytes()) {
                        tracing::debug!(%err, "Upstream MCP body error");
                    }
                }
            }
        })?;
    Ok(addr)
}

fn send_raw_http(addr: std::net::SocketAddr, request: &str) -> std::io::Result<Vec<u8>> {
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.write_all(request.as_bytes())?;
    let mut out = Vec::new();
    if let Err(err) = stream.read_to_end(&mut out) {
        tracing::debug!(%err, "Read terminated after chaos fault");
    }
    Ok(out)
}

fn split_http_body(raw: &[u8]) -> &[u8] {
    for i in 0..raw.len().saturating_sub(3) {
        if raw.get(i..i + 4) == Some(b"\r\n\r\n") {
            return raw.get(i + 4..).unwrap_or(&[]);
        }
    }
    &[]
}

#[test]
fn test_chaos_tcp_proxy_four_quadrant_matrix() -> std::io::Result<()> {
    let upstream_addr = spawn_range_and_sse_upstream()?;
    let proxy = ChaosTcpProxy::start(upstream_addr)?;
    let proxy_addr = proxy.listen_addr();

    // Quadrant 1 (Q1): HF Hub Range download interrupted mid-stream via `DropAfterBytes`,
    // then resumed with exact `Range: bytes=<offset>-` under `FragmentChunks`.
    proxy.push_rule_once(ChaosFaultRule::DropAfterBytes { max_bytes: 320 });
    let first_resp = send_raw_http(
        proxy_addr,
        "GET /hf/shard.safetensors HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-\r\n\r\n",
    )?;
    let partial_body = split_http_body(&first_resp);
    assert!(!partial_body.is_empty() && partial_body.len() < 1024);

    let mut reassembled = partial_body.to_vec();
    proxy.push_rule_once(ChaosFaultRule::FragmentChunks { fragment_size: 19 });
    let resume_req = format!(
        "GET /hf/shard.safetensors HTTP/1.1\r\nHost: localhost\r\nRange: bytes={}-\r\n\r\n",
        reassembled.len()
    );
    let second_resp = send_raw_http(proxy_addr, &resume_req)?;
    reassembled.extend_from_slice(split_http_body(&second_resp));
    let expected_payload: Vec<u8> = (0u16..1024).map(|i| (i % 251) as u8).collect();
    assert_eq!(reassembled, expected_payload);

    // Quadrant 2 (Q2): Remote Provider HTTP 429 `Retry-After` (`InjectHttpStatusOnce`)
    // followed by mid-SSE TCP RST (`DropAfterBytes`) and full retry completion.
    proxy.push_rule_once(ChaosFaultRule::InjectHttpStatusOnce {
        status_code: 429,
        retry_after_secs: Some(1),
        body: "{\"error\":\"rate_limited\"}".to_owned(),
    });
    let rate_limit_resp = send_raw_http(
        proxy_addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    let rate_limit_str = String::from_utf8_lossy(&rate_limit_resp);
    assert!(rate_limit_str.contains("429 Too Many Requests"));
    assert!(rate_limit_str.contains("Retry-After: 1"));

    proxy.push_rule_once(ChaosFaultRule::DropAfterBytes { max_bytes: 140 });
    let truncated_sse = send_raw_http(
        proxy_addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    assert!(!String::from_utf8_lossy(&truncated_sse).contains("[DONE]"));

    let full_sse = send_raw_http(
        proxy_addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    let full_sse_str = String::from_utf8_lossy(&full_sse);
    assert!(full_sse_str.contains("Hel"));
    assert!(full_sse_str.contains("lo!"));
    assert!(full_sse_str.contains("[DONE]"));

    // Quadrant 3 (Q3): Slow-consumer backpressure (`StallAfterBytes` + `BandwidthCapBytesPerSec`).
    proxy.push_rules_once([
        ChaosFaultRule::StallAfterBytes {
            after_bytes: 64,
            stall_duration: Duration::from_millis(15),
        },
        ChaosFaultRule::BandwidthCapBytesPerSec {
            bytes_per_sec: 256_000,
        },
    ]);
    let stalled_sse = send_raw_http(
        proxy_addr,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    assert!(String::from_utf8_lossy(&stalled_sse).contains("[DONE]"));

    // Quadrant 4 (Q4): MCP JSON-RPC mid-response disconnect (`DropAfterBytes`) and clean reconnect.
    proxy.push_rule_once(ChaosFaultRule::DropAfterBytes { max_bytes: 115 });
    let dropped_mcp = send_raw_http(
        proxy_addr,
        "POST /mcp/jsonrpc HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    let dropped_mcp_body = split_http_body(&dropped_mcp);
    assert!(serde_json::from_slice::<serde_json::Value>(dropped_mcp_body).is_err());

    let recovered_mcp = send_raw_http(
        proxy_addr,
        "POST /mcp/jsonrpc HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    )?;
    let recovered_json: serde_json::Value = serde_json::from_slice(split_http_body(&recovered_mcp))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    assert_eq!(recovered_json["result"]["status"], "ok");

    let telemetry = proxy.telemetry();
    assert!(telemetry.accepted_connections >= 7);
    assert_eq!(telemetry.http_status_injections, 1);
    assert!(telemetry.truncated_connections >= 3);
    assert!(telemetry.faults_injected >= 5);

    Ok(())
}
