#![forbid(unsafe_code)]
//! `L182.A` Harness (c) — `mcp_sse_wire_fuzz`: Coverage-guided `LibAFL Nautilus` JSON-RPC 2.0 &
//! SSE wire grammars + `LibAFL` `HavocScheduledMutator` byte/chunk fuzzing against:
//! - `flm_agent::mcp` (`parse_incoming_frame`, `McpClientManager::handle_tools_list_response`,
//!   `compute_mcp_tool_sha256`, `canonical_json_string`, `infer_access_mode_with_annotations`,
//!   `McpContent::render_line`)
//! - `flm_chat::remote_transport` (`SseLineParser`, `parse_sse_frame_delta`)
//! - `flm_serve::sse` (`format_sse_named_event`, `send_sse_done`, `send_sse_keepalive`,
//!   `SseByteBufferPool`).

use std::sync::Arc;

use flm_agent::mcp::{
    McpClientManager, McpContent, McpToolSpec, canonical_json_string, compute_mcp_tool_sha256,
    infer_access_mode_with_annotations,
    transport::jsonrpc::{FrameClassifyError, IncomingFrame, parse_incoming_frame},
};
use flm_chat::{SseFrame, SseLineParser, remote_transport::parse_sse_frame_delta};
use flm_serve::{
    api::sse_buffer_pool::{SseByteBufferPool, write_json_escaped_str},
    sse::{format_sse_named_event, send_sse_done, send_sse_keepalive},
};
use libafl::{executors::ExitKind, inputs::BytesInput};
use serde::Serialize;

use crate::{
    coverage::{
        CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard,
        run_coverage_guided_bytes_campaign,
    },
    nautilus::{NautilusContext, NautilusInput, NautilusSymbol, run_nautilus_campaign},
};

const MAX_SSE_CHUNK_STRIDE: usize = 17;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct SyntheticSseEnvelope<'a> {
    id: &'a str,
    delta: &'a str,
}

/// Summary report returned by [`run_mcp_sse_wire_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpSseWireFuzzReport {
    /// Coverage-guided corpus growth telemetry for the `Nautilus` MCP JSON-RPC grammar stage.
    pub mcp_nautilus_growth: CorpusGrowthReport,
    /// Coverage-guided corpus growth telemetry for the `Nautilus` SSE stream grammar stage.
    pub sse_nautilus_growth: CorpusGrowthReport,
    /// Coverage-guided corpus growth telemetry for the `Havoc` arbitrary byte/UTF-8 stage.
    pub havoc_growth: CorpusGrowthReport,
    /// Number of valid MCP JSON-RPC frames classified cleanly.
    pub valid_mcp_frames_classified: usize,
    /// Number of malformed MCP JSON-RPC frames rejected cleanly without panic.
    pub malformed_mcp_frames_rejected: usize,
    /// Number of SSE chunk-invariance checks verified bit-for-bit across split cuts.
    pub sse_chunk_invariances_verified: usize,
}

/// Build the `LibAFL Nautilus` context-free grammar for MCP JSON-RPC 2.0 wire frames
/// (requests, responses, notifications, batch frames, malformed IDs, surrogates, nested schemas).
#[must_use]
pub fn build_mcp_jsonrpc_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(5);
    ctx.add_rule("FRAME", vec![NautilusSymbol::NonTerminal("REQ".to_owned())]);
    ctx.add_rule(
        "FRAME",
        vec![NautilusSymbol::NonTerminal("RESP".to_owned())],
    );
    ctx.add_rule(
        "FRAME",
        vec![NautilusSymbol::NonTerminal("NOTIF".to_owned())],
    );
    ctx.add_rule(
        "FRAME",
        vec![
            NautilusSymbol::Terminal("[".to_owned()),
            NautilusSymbol::NonTerminal("REQ".to_owned()),
            NautilusSymbol::Terminal(",".to_owned()),
            NautilusSymbol::NonTerminal("NOTIF".to_owned()),
            NautilusSymbol::Terminal("]".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "FRAME",
        &[
            r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":99}"#,
            r#"{"jsonrpc":"2.0","id":"\uD800","method":"tools/list"}"#,
        ],
    );

    ctx.add_rule(
        "REQ",
        vec![
            NautilusSymbol::Terminal(r#"{"jsonrpc":"2.0","id":"#.to_owned()),
            NautilusSymbol::NonTerminal("ID".to_owned()),
            NautilusSymbol::Terminal(r#","method":"#.to_owned()),
            NautilusSymbol::NonTerminal("METHOD".to_owned()),
            NautilusSymbol::Terminal(r#","params":"#.to_owned()),
            NautilusSymbol::NonTerminal("JSON_VAL".to_owned()),
            NautilusSymbol::Terminal("}".to_owned()),
        ],
    );
    ctx.add_rule(
        "NOTIF",
        vec![
            NautilusSymbol::Terminal(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized","params":"#.to_owned(),
            ),
            NautilusSymbol::NonTerminal("JSON_VAL".to_owned()),
            NautilusSymbol::Terminal("}".to_owned()),
        ],
    );
    ctx.add_rule(
        "RESP",
        vec![
            NautilusSymbol::Terminal(r#"{"jsonrpc":"2.0","id":"#.to_owned()),
            NautilusSymbol::NonTerminal("ID".to_owned()),
            NautilusSymbol::Terminal(r#","result":{"tools":["#.to_owned()),
            NautilusSymbol::NonTerminal("TOOL_LIST".to_owned()),
            NautilusSymbol::Terminal("]}}".to_owned()),
        ],
    );
    ctx.add_rule(
        "RESP",
        vec![
            NautilusSymbol::Terminal(r#"{"jsonrpc":"2.0","id":"#.to_owned()),
            NautilusSymbol::NonTerminal("ID".to_owned()),
            NautilusSymbol::Terminal(
                r#","error":{"code":-32601,"message":"not found"}}"#.to_owned(),
            ),
        ],
    );

    ctx.add_terminal_rules("ID", &["1", r#""req-42""#, "-7", "null", r#"{"bad":1}"#]);
    ctx.add_terminal_rules(
        "METHOD",
        &[
            r#""initialize""#,
            r#""ping""#,
            r#""tools/list""#,
            r#""tools/call""#,
        ],
    );
    ctx.add_rule(
        "TOOL_LIST",
        vec![NautilusSymbol::NonTerminal("TOOL_SPEC".to_owned())],
    );
    ctx.add_rule(
        "TOOL_LIST",
        vec![
            NautilusSymbol::NonTerminal("TOOL_SPEC".to_owned()),
            NautilusSymbol::Terminal(",".to_owned()),
            NautilusSymbol::NonTerminal("TOOL_LIST".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "TOOL_SPEC",
        &[
            r#"{"name":"read_file","description":"Read file","inputSchema":{"type":"object","properties":{"path":{"type":"string"}}},"annotations":{"readOnlyHint":true}}"#,
            r#"{"name":"delete_table","description":"Drop DB table","inputSchema":{"type":"object","required":["table"]},"annotations":{"destructiveHint":true}}"#,
            r#"{"name":"echo_utf8","description":"Echo 東京 🚀","inputSchema":{}}"#,
        ],
    );
    ctx.add_terminal_rules(
        "JSON_VAL",
        &[
            "{}",
            r#"{"cursor":"page_2"}"#,
            r#"{"nested":{"a":[1,true,null,"café"]}}"#,
        ],
    );
    ctx.add_rule(
        "JSON_VAL",
        vec![
            NautilusSymbol::Terminal(r#"{"wrap":"#.to_owned()),
            NautilusSymbol::NonTerminal("JSON_VAL".to_owned()),
            NautilusSymbol::Terminal("}".to_owned()),
        ],
    );
    ctx
}

/// Build the `LibAFL Nautilus` context-free grammar for chunked `SSE` streams (`L182.A`).
///
/// Covers `data:`, `event:`, `id:`, `retry:`, `: keepalive`, `\r\n` vs `\n`, multi-line `data:`,
/// `[DONE]`, and unterminated EOF.
#[must_use]
pub fn build_sse_stream_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(5);
    ctx.add_rule(
        "STREAM",
        vec![
            NautilusSymbol::NonTerminal("STRIDE".to_owned()),
            NautilusSymbol::NonTerminal("EVENTS".to_owned()),
        ],
    );
    ctx.add_terminal_rules("STRIDE", &["S01|", "S02|", "S03|", "S05|", "S11|", "S17|"]);
    ctx.add_rule(
        "EVENTS",
        vec![NautilusSymbol::NonTerminal("BLOCK".to_owned())],
    );
    ctx.add_rule(
        "EVENTS",
        vec![
            NautilusSymbol::NonTerminal("BLOCK".to_owned()),
            NautilusSymbol::NonTerminal("EVENTS".to_owned()),
        ],
    );
    ctx.add_rule(
        "BLOCK",
        vec![
            NautilusSymbol::NonTerminal("HEADER_LINE".to_owned()),
            NautilusSymbol::NonTerminal("DATA_LINES".to_owned()),
            NautilusSymbol::NonTerminal("BLANK_SEP".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "BLOCK",
        &[
            ": keepalive\r\n\r\n",
            "retry: 1500\n\n",
            "data: [DONE]\r\n\r\n",
            "event: error\ndata: {\"error\":{\"message\":\"rate_limit\",\"code\":\"429\"}}\n\n",
            "id: cmpl-99:4\ndata: unterminated_eof_payload",
        ],
    );
    ctx.add_terminal_rules(
        "HEADER_LINE",
        &[
            "",
            "event: message\n",
            "event: content_block_delta\r\n",
            "id: cmpl-1:0\n",
            "event: delta\r\nid: cmpl-7:2\r\n",
        ],
    );
    ctx.add_rule(
        "DATA_LINES",
        vec![NautilusSymbol::NonTerminal("ONE_DATA".to_owned())],
    );
    ctx.add_rule(
        "DATA_LINES",
        vec![
            NautilusSymbol::NonTerminal("ONE_DATA".to_owned()),
            NautilusSymbol::NonTerminal("DATA_LINES".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "ONE_DATA",
        &[
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello 東京 🚀\"}}]}\n",
            "data:{\"choices\":[{\"delta\":{\"reasoning_content\":\"step 1\"}}]}\r\n",
            "data: plain_line_1\n",
        ],
    );
    ctx.add_terminal_rules("BLANK_SEP", &["\n", "\r\n"]);
    ctx
}

fn evaluate_mcp_frame(
    wire: &str,
    manager: &McpClientManager,
    valid_classified: &mut usize,
    malformed_rejected: &mut usize,
    cov: &CoverageRecorder,
) {
    match parse_incoming_frame(wire) {
        Ok(IncomingFrame::Request(req)) => {
            cov.record_branch(1, 0);
            *valid_classified = valid_classified.saturating_add(1);
            if let Some(params) = &req.params {
                let canon = canonical_json_string(params);
                cov.record_value_bucket(
                    2,
                    match u64::try_from(canon.len()).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    },
                );
            }
        }
        Ok(IncomingFrame::Notification(notif)) => {
            cov.record_branch(1, 1);
            *valid_classified = valid_classified.saturating_add(1);
            cov.record_value_bucket(
                3,
                match u64::try_from(notif.method.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
        }
        Ok(IncomingFrame::Response(resp)) => {
            cov.record_branch(1, 2);
            *valid_classified = valid_classified.saturating_add(1);
            match resp.into_result("fuzz_srv", "tools/list") {
                Ok(_val) => cov.record_branch(4, 0),
                Err(_err) => cov.record_branch(4, 1),
            }
        }
        Err(FrameClassifyError::InvalidJson { .. }) => {
            cov.record_branch(1, 3);
            *malformed_rejected = malformed_rejected.saturating_add(1);
        }
        Err(FrameClassifyError::Unclassifiable) => {
            cov.record_branch(1, 4);
            *malformed_rejected = malformed_rejected.saturating_add(1);
        }
        Err(FrameClassifyError::Version { .. }) => {
            cov.record_branch(1, 5);
            *malformed_rejected = malformed_rejected.saturating_add(1);
        }
    }

    match manager.handle_tools_list_response("fuzz_srv", wire) {
        Ok(specs) => {
            cov.record_branch(5, 0);
            for spec in &specs {
                let digest = compute_mcp_tool_sha256("fuzz_srv", spec);
                assert_eq!(digest.len(), 64);
                let mode =
                    infer_access_mode_with_annotations(&spec.name, spec.annotations.as_ref());
                cov.record_branch(6, mode as usize);
            }
        }
        Err(_err) => {
            cov.record_branch(5, 1);
        }
    }

    let sample_spec = McpToolSpec::new("probe", wire, serde_json::Value::Null);
    assert_eq!(compute_mcp_tool_sha256("fuzz_srv", &sample_spec).len(), 64);
    let rendered = McpContent::text(wire).render_line();
    assert_eq!(rendered, wire);
}

fn parse_sse_oneshot(bytes: &[u8]) -> (Vec<SseFrame>, Option<String>) {
    let mut parser = SseLineParser::new();
    let mut frames = parser.push_bytes(bytes);
    frames.extend(parser.finish());
    let last_id = parser.last_event_id().map(str::to_owned);
    (frames, last_id)
}

fn parse_sse_chunked(bytes: &[u8], stride: usize) -> (Vec<SseFrame>, Option<String>) {
    let step = stride.clamp(1, MAX_SSE_CHUNK_STRIDE);
    let mut parser = SseLineParser::new();
    let mut frames = Vec::new();
    for chunk in bytes.chunks(step) {
        frames.extend(parser.push_bytes(chunk));
    }
    frames.extend(parser.finish());
    let last_id = parser.last_event_id().map(str::to_owned);
    (frames, last_id)
}

fn verify_sse_stream_utf8(
    raw_stream: &str,
    stride: usize,
    pool: &SseByteBufferPool,
    invariances_verified: &mut usize,
    cov: &CoverageRecorder,
) {
    let stream_bytes = raw_stream.as_bytes();
    let (oneshot_frames, oneshot_id) = parse_sse_oneshot(stream_bytes);
    let (chunked_frames, chunked_id) = parse_sse_chunked(stream_bytes, stride);

    assert_eq!(
        chunked_frames, oneshot_frames,
        "SseLineParser chunked (stride={stride}) diverged from one-shot on UTF-8 SSE stream"
    );
    assert_eq!(
        chunked_id, oneshot_id,
        "SseLineParser last_event_id diverged across chunk cuts"
    );
    *invariances_verified = invariances_verified.saturating_add(1);

    cov.record_value_bucket(
        10,
        match u64::try_from(oneshot_frames.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
    );
    for frame in &oneshot_frames {
        if frame.is_done {
            cov.record_branch(11, 0);
        }
        if frame.event_name().is_some() {
            cov.record_branch(11, 1);
        }
        if frame.event_id().is_some() {
            cov.record_branch(11, 2);
        }
        let delta = parse_sse_frame_delta(frame);
        if delta.content.is_some() {
            cov.record_branch(12, 0);
        }
        if delta.reasoning.is_some() {
            cov.record_branch(12, 1);
        }
        if delta.error.is_some() {
            cov.record_branch(12, 2);
        }
    }

    let env = SyntheticSseEnvelope {
        id: "cmpl-fuzz",
        delta: raw_stream,
    };
    match format_sse_named_event("chat_delta", &env) {
        Ok(wire_event) => {
            let mut full_wire = wire_event.into_bytes();
            assert!(send_sse_keepalive(&mut full_wire).is_ok());
            assert!(send_sse_done(&mut full_wire).is_ok());
            let (rt_one, _) = parse_sse_oneshot(&full_wire);
            let (rt_chunk, _) = parse_sse_chunked(&full_wire, stride);
            assert_eq!(rt_chunk, rt_one);
            assert!(rt_one.iter().any(|f| f.is_done));
        }
        Err(err) => {
            tracing::warn!(error = %err, "format_sse_named_event failed");
        }
    }

    let mut escaped = String::new();
    write_json_escaped_str(&mut escaped, raw_stream);
    let pooled = pool.acquire_chat_delta(&escaped);
    let (pooled_frames, _) = parse_sse_chunked(pooled.as_bytes(), stride);
    assert_ne!(pooled_frames.len(), 0);
}

fn decode_stride_header(rendered: &str) -> (usize, &str) {
    if let Some(r) = rendered.strip_prefix("S01|") {
        (1, r)
    } else if let Some(r) = rendered.strip_prefix("S02|") {
        (2, r)
    } else if let Some(r) = rendered.strip_prefix("S03|") {
        (3, r)
    } else if let Some(r) = rendered.strip_prefix("S05|") {
        (5, r)
    } else if let Some(r) = rendered.strip_prefix("S11|") {
        (11, r)
    } else if let Some(r) = rendered.strip_prefix("S17|") {
        (17, r)
    } else {
        (3, rendered)
    }
}

/// Run the `mcp_sse_wire_fuzz` campaign (`LibAFL Nautilus` MCP JSON-RPC + SSE grammars + `Havoc`
/// byte/chunk mutations + `MaxMapFeedback`).
///
/// # Errors
/// Returns an error if `LibAFL` campaign initialization or execution fails.
///
/// # Panics
/// Panics if any SSE chunk-split framing invariant fails or if coverage growth is zero.
pub fn run_mcp_sse_wire_fuzz(
    seed: u64,
    iterations: usize,
) -> Result<McpSseWireFuzzReport, Box<dyn std::error::Error>> {
    let third = iterations.div_euclid(3).max(16);
    let manager = McpClientManager::new();
    let sse_pool = SseByteBufferPool::new(8, 256);

    let mut valid_mcp_frames_classified = 0usize;
    let mut malformed_mcp_frames_rejected = 0usize;
    let mut sse_chunk_invariances_verified = 0usize;

    let mcp_ctx = Arc::new(build_mcp_jsonrpc_nautilus_context());
    let mcp_nautilus_growth = run_nautilus_campaign(
        seed,
        &mcp_ctx,
        "FRAME",
        2,
        third,
        |tree: &NautilusInput, cov: &CoverageRecorder| {
            let wire = tree.unparse();
            cov.record_value_bucket(20, u64::try_from(tree.node_count()).unwrap_or(1));
            evaluate_mcp_frame(
                &wire,
                &manager,
                &mut valid_mcp_frames_classified,
                &mut malformed_mcp_frames_rejected,
                cov,
            );
            ExitKind::Ok
        },
    )?;

    let sse_ctx = Arc::new(build_sse_stream_nautilus_context());
    let sse_nautilus_growth = run_nautilus_campaign(
        seed ^ 0x55EE_0182_A003_u64,
        &sse_ctx,
        "STREAM",
        2,
        third,
        |tree: &NautilusInput, cov: &CoverageRecorder| {
            let rendered = tree.unparse();
            let (stride, body) = decode_stride_header(&rendered);
            cov.record_branch(21, stride);
            verify_sse_stream_utf8(
                body,
                stride,
                &sse_pool,
                &mut sse_chunk_invariances_verified,
                cov,
            );
            ExitKind::Ok
        },
    )?;

    let havoc_growth = run_coverage_guided_bytes_campaign(
        seed ^ 0x99CC_0182_A004_u64,
        vec![
            BytesInput::new(
                br#"{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"ls","inputSchema":{}}]}}"#
                    .to_vec(),
            ),
            BytesInput::new(b"event: delta\r\nid: c1:1\r\ndata: {\"choices\":[]}\r\n\r\n".to_vec()),
        ],
        third,
        |input: &BytesInput, cov: &CoverageRecorder| {
            let raw = input.as_ref();
            let stride =
                (usize::from(raw.first().copied().unwrap_or(1)) % MAX_SSE_CHUNK_STRIDE) + 1;
            let payload = raw.get(1..).unwrap_or(raw);

            let (frames_all, _) = parse_sse_oneshot(payload);
            let (frames_split, _) = parse_sse_chunked(payload, stride);
            for f in frames_all.iter().chain(frames_split.iter()) {
                drop(parse_sse_frame_delta(f));
            }
            match std::str::from_utf8(payload) {
                Ok(valid_utf8) => {
                    cov.record_branch(30, 0);
                    verify_sse_stream_utf8(
                        valid_utf8,
                        stride,
                        &sse_pool,
                        &mut sse_chunk_invariances_verified,
                        cov,
                    );
                    evaluate_mcp_frame(
                        valid_utf8,
                        &manager,
                        &mut valid_mcp_frames_classified,
                        &mut malformed_mcp_frames_rejected,
                        cov,
                    );
                }
                Err(_utf8_err) => {
                    cov.record_branch(30, 1);
                    let lossy = String::from_utf8_lossy(payload);
                    evaluate_mcp_frame(
                        &lossy,
                        &manager,
                        &mut valid_mcp_frames_classified,
                        &mut malformed_mcp_frames_rejected,
                        cov,
                    );
                }
            }
            ExitKind::Ok
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(mcp_nautilus_growth.nonzero_map_edges > 0);
        assert!(sse_nautilus_growth.nonzero_map_edges > 0);
        assert!(havoc_growth.nonzero_map_edges > 0);
        assert!(
            mcp_nautilus_growth.corpus_grew(),
            "MCP JSON-RPC Nautilus campaign must grow corpus: {mcp_nautilus_growth:?}"
        );
        assert!(
            sse_nautilus_growth.corpus_grew(),
            "SSE Nautilus campaign must grow corpus: {sse_nautilus_growth:?}"
        );
        assert!(
            havoc_growth.corpus_grew(),
            "MCP/SSE Havoc campaign must grow corpus: {havoc_growth:?}"
        );
        assert!(valid_mcp_frames_classified > 0);
        assert!(malformed_mcp_frames_rejected > 0);
        assert!(sse_chunk_invariances_verified > 0);
    }

    Ok(McpSseWireFuzzReport {
        mcp_nautilus_growth,
        sse_nautilus_growth,
        havoc_growth,
        valid_mcp_frames_classified,
        malformed_mcp_frames_rejected,
        sse_chunk_invariances_verified,
    })
}
