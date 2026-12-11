// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Integration tests for `L177.A.1` across `flm-agy-bridge` (`AgyBridge<FlmRuntime>`):
//! 1. Bidirectional `agy_bridge::{Image, Audio, Video}` <-> `flm_agent::sdk::{Image, Audio, Video}`
//!    lossless raw byte & description roundtrip (zero truncation, zero dropped base64).
//! 2. Multimodal `Image` / `Audio` / `Video` / PDF `Document` byte fidelity over loopback
//!    `OpenAI`, Gemini, and Anthropic servers via `flm_agy_bridge::flm_bridge_with_model_spec`
//!    with RFC 9112 mid-JSON chunked SSE + Anthropic `message_stop` (`< 200ms`).
//! 3. Lossless streaming backpressure (`64+` rapid chunks over `streaming_channel_buffer = Some(4)`),
//!    chronological pre-tool-call text flushing, and serialized concurrent `send()` preserving
//!    all turns in `history()`.

use std::{
    collections::VecDeque,
    error::Error as StdError,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use agy_bridge::{
    AgentConfig, Audio, CapabilitiesConfig, Content, ContentPrimitive, Document, Image, PolicyRule,
    ResponseEvent, RuntimeConfig, Video, streaming::StreamChunk as AgyStreamChunk,
};
use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, ModelSpec, NextEventFuture, RemoteModelSpec, RemoteProtocol, TokenCount,
    TokenEvent,
};
use flm_agy_bridge::{FlmRuntime, flm_bridge_with_model_spec};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
};

const BURST_CHUNK_COUNT: usize = 68;
const LOOPBACK_BIND: &str = "127.0.0.1:0";
const HTTP_HDR_END: &[u8; 4] = b"\r\n\r\n";

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let offset = match u8::try_from((i * 53) % 253).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            seed.wrapping_add(offset)
        })
        .collect()
}

fn make_chunk_frame(payload: &[u8], ext: Option<&str>) -> Vec<u8> {
    let head = match ext {
        Some(e) => format!("{:x};{e}\r\n", payload.len()),
        None => format!("{:x}\r\n", payload.len()),
    };
    let mut out = Vec::with_capacity(head.len() + payload.len() + 2);
    out.extend_from_slice(head.as_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(b"\r\n");
    out
}

fn json_str<'a>(val: &'a Value, pointer: &str) -> Result<&'a str, String> {
    val.pointer(pointer)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string at JSON pointer '{pointer}' in {val}"))
}

async fn read_request_json(stream: &mut TcpStream) -> Result<Value, String> {
    let mut buf = Vec::with_capacity(4096);
    let mut scratch = [0u8; 2048];
    let hdr_end = loop {
        let n = stream
            .read(&mut scratch)
            .await
            .map_err(|e| format!("read header err: {e}"))?;
        if n == 0 {
            return Err("EOF reading HTTP headers".to_owned());
        }
        if let Some(chunk) = scratch.get(..n) {
            buf.extend_from_slice(chunk);
        }
        if let Some(p) = buf
            .windows(HTTP_HDR_END.len())
            .position(|w| w == HTTP_HDR_END)
        {
            break p + HTTP_HDR_END.len();
        }
    };
    let header_slice = buf.get(..hdr_end).ok_or("header slice out of bounds")?;
    let hdrs = String::from_utf8_lossy(header_slice);
    let content_len_opt = hdrs
        .lines()
        .find_map(|line| {
            let (k, v) = line.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>())
        })
        .transpose()
        .map_err(|e| format!("bad content-length: {e}"))?;
    let content_len = match content_len_opt.as_ref() {
        Some(&val) => val,
        None => 0usize,
    };
    while buf.len() < hdr_end.saturating_add(content_len) {
        let n = stream
            .read(&mut scratch)
            .await
            .map_err(|e| format!("read body err: {e}"))?;
        if n == 0 {
            break;
        }
        if let Some(chunk) = scratch.get(..n) {
            buf.extend_from_slice(chunk);
        }
    }
    let body_end = hdr_end.saturating_add(content_len).min(buf.len());
    let body_slice = buf
        .get(hdr_end..body_end)
        .ok_or("body slice out of bounds")?;
    serde_json::from_slice(body_slice).map_err(|e| format!("request body JSON parse error: {e}"))
}

#[test]
fn test_agy_bridge_bidirectional_media_conversion_preserves_exact_bytes() {
    let raw_png = deterministic_bytes(0x89, 1024);
    let agy_img = Image::png(raw_png.clone()).with_description("circuit-schematic");
    let flm_img = FlmRuntime::image_to_flm(&agy_img);
    assert_eq!(flm_img.bytes(), raw_png.as_slice());
    assert_eq!(flm_img.mime_type, "image/png");
    let roundtrip_img = FlmRuntime::image_from_flm(&flm_img);
    assert_eq!(roundtrip_img, agy_img);

    let raw_wav = deterministic_bytes(0x52, 777);
    let agy_aud = Audio::wav(raw_wav.clone()).with_description("telemetry-tone");
    let flm_aud = FlmRuntime::audio_to_flm(&agy_aud);
    assert_eq!(flm_aud.bytes(), raw_wav.as_slice());
    let roundtrip_aud = FlmRuntime::audio_from_flm(&flm_aud);
    assert_eq!(roundtrip_aud, agy_aud);

    let raw_mp4 = deterministic_bytes(0x1A, 640);
    let agy_vid = Video::mp4(raw_mp4.clone());
    let flm_vid = FlmRuntime::video_to_flm(&agy_vid);
    assert_eq!(flm_vid.bytes(), raw_mp4.as_slice());
    let roundtrip_vid = FlmRuntime::video_from_flm(&flm_vid);
    assert_eq!(roundtrip_vid, agy_vid);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkTermination {
    SendTerminalZeroChunk,
    OmitTerminalZeroChunk,
}

async fn spawn_chunked_keep_alive_server(
    sse_payload: &'static str,
    termination: ChunkTermination,
) -> Result<
    (
        std::net::SocketAddr,
        oneshot::Receiver<Value>,
        tokio::task::JoinHandle<()>,
    ),
    Box<dyn StdError>,
> {
    let listener = TcpListener::bind(LOOPBACK_BIND).await?;
    let addr = listener.local_addr()?;
    let (tx, rx) = oneshot::channel::<Value>();
    let handle = tokio::spawn(async move {
        let Ok((mut stream, _)) = listener.accept().await else {
            return;
        };
        let Ok(parsed) = read_request_json(&mut stream).await else {
            return;
        };
        if tx.send(parsed).is_err() {
            return;
        }
        if stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n",
            )
            .await
            .is_err()
        {
            return;
        }
        let mid = sse_payload.len() >> 1;
        if let Some(p1) = sse_payload.as_bytes().get(..mid) {
            stream
                .write_all(&make_chunk_frame(p1, Some("part=1")))
                .await
                .expect("chunked server part 1 write must succeed");
        }
        if let Some(p2) = sse_payload.as_bytes().get(mid..) {
            stream
                .write_all(&make_chunk_frame(p2, Some("part=2")))
                .await
                .expect("chunked server part 2 write must succeed");
        }
        if termination == ChunkTermination::SendTerminalZeroChunk
            && let Err(err) = stream.write_all(b"0;ext=ok\r\n\r\n").await
        {
            assert!(
                err.kind() == std::io::ErrorKind::BrokenPipe
                    || err.kind() == std::io::ErrorKind::ConnectionReset,
                "unexpected chunked server terminal chunk write error: {err}"
            );
            return;
        }
        if let Err(err) = stream.flush().await {
            assert!(
                err.kind() == std::io::ErrorKind::BrokenPipe
                    || err.kind() == std::io::ErrorKind::ConnectionReset,
                "unexpected chunked server flush error: {err}"
            );
        }
        tokio::time::sleep(Duration::from_secs(10)).await;
        drop(stream);
    });
    Ok((addr, rx, handle))
}

#[tokio::test]
async fn test_agy_bridge_loopback_multimodal_and_chunked_sse_across_providers()
-> Result<(), Box<dyn StdError>> {
    let raw_png = deterministic_bytes(0x41, 311);
    let raw_mp3 = deterministic_bytes(0x7B, 259);
    let raw_pdf = b"%PDF-1.5\nbridge-pdf-payload\n%%EOF".to_vec();
    let expected_png_b64 = flm_agent::Image::from_bytes(&raw_png, "image/png").to_base64();
    let expected_mp3_b64 = flm_agent::sdk::Audio::from_bytes(&raw_mp3, "audio/mpeg").to_base64();
    let expected_pdf_b64 =
        flm_agent::Document::from_bytes("doc.pdf", "application/pdf", &raw_pdf).to_base64();

    // 1. OpenAI via AgyBridge<FlmRuntime>
    let (oai_addr, oai_rx, oai_srv) = spawn_chunked_keep_alive_server(
        "data: {\"choices\":[{\"delta\":{\"content\":\"agy-oai-ok\"}}]}\n\ndata: [DONE]\n\n",
        ChunkTermination::SendTerminalZeroChunk,
    )
    .await?;
    let oai_bridge = flm_bridge_with_model_spec(ModelSpec::Remote(
        RemoteModelSpec::openai_compatible(format!("http://{oai_addr}/v1"), "gpt-4o")
            .with_protocol(RemoteProtocol::OpenAiCompatible),
    ));
    let oai_agent = oai_bridge
        .agent(
            AgentConfig::builder()
                .capabilities(CapabilitiesConfig::custom_tools_only())
                .build(),
        )
        .await?;
    let oai_reply = oai_agent
        .chat_text(Content::from(vec![
            ContentPrimitive::Text {
                text: "Examine inputs".to_owned(),
            },
            ContentPrimitive::Image(Image::png(raw_png.clone()).with_description("board-photo")),
            ContentPrimitive::Audio(Audio::mp3(raw_mp3.clone())),
        ]))
        .await?;
    assert_eq!(oai_reply, "agy-oai-ok");
    let oai_json = oai_rx.await?;
    let oai_parts = oai_json
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .and_then(|m| m.get("content"))
        .and_then(Value::as_array)
        .ok_or("missing OpenAI user content array")?;
    let expected_data_url = format!("data:image/png;base64,{expected_png_b64}");
    assert!(oai_parts.iter().any(|p| {
        p.get("type").and_then(Value::as_str) == Some("image_url")
            && p.pointer("/image_url/url").and_then(Value::as_str)
                == Some(expected_data_url.as_str())
    }));
    assert!(oai_parts.iter().any(|p| {
        p.get("type").and_then(Value::as_str) == Some("input_audio")
            && p.pointer("/input_audio/format").and_then(Value::as_str) == Some("mp3")
            && p.pointer("/input_audio/data").and_then(Value::as_str)
                == Some(expected_mp3_b64.as_str())
    }));
    oai_srv.abort();

    // 2. Gemini via AgyBridge<FlmRuntime>
    let (gem_addr, gem_rx, gem_srv) = spawn_chunked_keep_alive_server(
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"agy-gem-ok\"}]}}]}\n\n",
        ChunkTermination::SendTerminalZeroChunk,
    )
    .await?;
    let gem_bridge = flm_bridge_with_model_spec(ModelSpec::Remote(
        RemoteModelSpec::new(format!("http://{gem_addr}/v1beta"), "gemini-2.5-pro")
            .with_protocol(RemoteProtocol::GeminiNative)
            .with_api_key("gem-key"),
    ));
    let gem_agent = gem_bridge
        .agent(
            AgentConfig::builder()
                .capabilities(CapabilitiesConfig::custom_tools_only())
                .build(),
        )
        .await?;
    let gem_reply = gem_agent
        .chat_text(Content::from(vec![
            ContentPrimitive::Image(Image::png(raw_png.clone())),
            ContentPrimitive::Audio(Audio::mp3(raw_mp3.clone())),
        ]))
        .await?;
    assert_eq!(gem_reply, "agy-gem-ok");
    let gem_json = gem_rx.await?;
    assert_eq!(
        json_str(&gem_json, "/contents/0/parts/0/inlineData/data")?,
        expected_png_b64
    );
    assert_eq!(
        json_str(&gem_json, "/contents/0/parts/1/inlineData/data")?,
        expected_mp3_b64
    );
    gem_srv.abort();

    // 3. Anthropic via AgyBridge<FlmRuntime> with keep-alive socket + `message_stop` (< 200ms)
    let (ant_addr, ant_rx, ant_srv) = spawn_chunked_keep_alive_server(
        concat!(
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"agy-ant-ok\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n"
        ),
        ChunkTermination::OmitTerminalZeroChunk,
    )
    .await?;
    let ant_bridge = flm_bridge_with_model_spec(ModelSpec::Remote(
        RemoteModelSpec::new(
            format!("http://{ant_addr}/v1/messages"),
            "claude-sonnet-4-6",
        )
        .with_protocol(RemoteProtocol::AnthropicMessages)
        .with_api_key("ant-key")
        .with_idle_timeout(Duration::from_secs(5)),
    ));
    let ant_agent = ant_bridge
        .agent(
            AgentConfig::builder()
                .capabilities(CapabilitiesConfig::custom_tools_only())
                .build(),
        )
        .await?;
    let t0 = Instant::now();
    let ant_reply = ant_agent
        .chat_text(Content::from(vec![
            ContentPrimitive::Image(Image::png(raw_png)),
            ContentPrimitive::Document(Document::pdf(raw_pdf)),
        ]))
        .await?;
    let ant_elapsed = t0.elapsed();
    assert_eq!(ant_reply, "agy-ant-ok");
    assert!(
        ant_elapsed < Duration::from_millis(200),
        "Anthropic message_stop via AgyBridge must complete in < 200ms, took {ant_elapsed:?}"
    );
    let ant_json = ant_rx.await?;
    assert_eq!(json_str(&ant_json, "/messages/0/content/0/type")?, "image");
    assert_eq!(
        json_str(&ant_json, "/messages/0/content/0/source/data")?,
        expected_png_b64
    );
    assert_eq!(
        json_str(&ant_json, "/messages/0/content/1/type")?,
        "document"
    );
    assert_eq!(
        json_str(&ant_json, "/messages/0/content/1/source/data")?,
        expected_pdf_b64
    );
    ant_srv.abort();
    Ok(())
}

#[derive(Debug)]
struct ScriptedBurstBackend {
    caps: BackendCaps,
    steps: Mutex<VecDeque<(Vec<TokenEvent>, Duration)>>,
}

impl ScriptedBurstBackend {
    fn new(steps: Vec<(Vec<TokenEvent>, Duration)>) -> Self {
        Self {
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(65_536),
                execution_path: ExecutionPath::Remote,
            },
            steps: Mutex::new(steps.into()),
        }
    }
}

struct ScriptedVecHandle {
    events: VecDeque<TokenEvent>,
}

impl std::fmt::Debug for ScriptedVecHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptedVecHandle")
            .field("len", &self.events.len())
            .finish()
    }
}

impl GenerationHandle for ScriptedVecHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { self.events.pop_front() })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

impl InferenceBackend for ScriptedBurstBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &'static str {
        "agy-burst-mock"
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let (events, delay) = self
            .steps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| {
                (
                    vec![TokenEvent::Content("fallback".into()), TokenEvent::Finish],
                    Duration::ZERO,
                )
            });
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let h: Box<dyn GenerationHandle> = Box::new(ScriptedVecHandle {
                events: events.into(),
            });
            Ok(h)
        })
    }
}

#[tokio::test]
async fn test_agy_bridge_small_buffer_backpressure_and_concurrent_send_serialization()
-> Result<(), Box<dyn StdError>> {
    let ws_dir = tempfile::tempdir()?;
    let target_file = ws_dir.path().join("note.txt");
    std::fs::write(&target_file, "file-body-ok")?;

    let target_file_json = serde_json::to_string(&target_file)?;
    let step0 = vec![
        TokenEvent::Reasoning("thought-0".into()),
        TokenEvent::Content(format!(
            "Preface before tool<tool_call>{{\"name\":\"read_file\",\"arguments\":{{\"path\":{target_file_json}}}}}</tool_call>",
        )),
        TokenEvent::Finish,
    ];

    let mut step1 = Vec::with_capacity(BURST_CHUNK_COUNT + 2);
    let mut expected_burst = String::new();
    for i in 0..BURST_CHUNK_COUNT {
        let tok = format!("chunk{i:03} ");
        expected_burst.push_str(&tok);
        step1.push(TokenEvent::Content(tok));
    }
    step1.push(TokenEvent::Finish);

    let backend = Arc::new(ScriptedBurstBackend::new(vec![
        (step0, Duration::ZERO),
        (step1, Duration::ZERO),
        (
            vec![
                TokenEvent::Content("send-reply-A".into()),
                TokenEvent::Finish,
            ],
            Duration::from_millis(45),
        ),
        (
            vec![
                TokenEvent::Content("send-reply-B".into()),
                TokenEvent::Finish,
            ],
            Duration::from_millis(45),
        ),
    ]));

    let rt_cfg = RuntimeConfig {
        streaming_channel_buffer: Some(4),
        ..RuntimeConfig::default()
    };
    let bridge = FlmRuntime::with_backend(backend)
        .with_runtime_config(rt_cfg)
        .into_bridge();

    let agent = bridge
        .agent(
            AgentConfig::builder()
                .workspaces([ws_dir.path().to_path_buf()])
                .policies([PolicyRule::AllowAll])
                .build(),
        )
        .await?;

    let mut resp = agent.chat("Burst stream with tool").await?;
    let mut chunk_rx = resp.take_chunk_stream().ok_or("missing chunk stream")?;
    let mut event_rx = resp.take_event_stream().ok_or("missing event stream")?;

    // Sleep BEFORE draining the capacity-4 channels so backpressure is exercised end-to-end!
    tokio::time::sleep(Duration::from_millis(75)).await;

    let chunks_collector = tokio::spawn(async move {
        let mut collected = Vec::new();
        while let Some(c) = chunk_rx.recv().await {
            collected.push(c);
        }
        collected
    });
    let events_collector = tokio::spawn(async move {
        let mut collected = Vec::new();
        while let Some(ev) = event_rx.recv().await {
            collected.push(ev);
        }
        collected
    });

    let chunks = chunks_collector.await?;
    let events = events_collector.await?;

    let mut streamed_text = String::new();
    for c in &chunks {
        if let AgyStreamChunk::Text(t) = c {
            streamed_text.push_str(t);
        }
    }
    assert_eq!(
        streamed_text,
        format!("Preface before tool{expected_burst}"),
        "all {BURST_CHUNK_COUNT}+ chunks must be delivered losslessly through buffer=4"
    );

    let first_text_pos = events
        .iter()
        .position(|e| matches!(e, ResponseEvent::TextChunk(t) if t.contains("Preface")))
        .ok_or("missing pre-tool TextChunk")?;
    let tool_call_pos = events
        .iter()
        .position(|e| matches!(e, ResponseEvent::ToolCall(_)))
        .ok_or("missing ToolCall event")?;
    let tool_res_pos = events
        .iter()
        .position(|e| matches!(e, ResponseEvent::ToolResult(_)))
        .ok_or("missing ToolResult event")?;
    assert!(
        first_text_pos < tool_call_pos && tool_call_pos < tool_res_pos,
        "pre-tool text ({first_text_pos}) must flush before ToolCall ({tool_call_pos}) and ToolResult ({tool_res_pos})"
    );

    agent.send("agy concurrent A").await?;
    agent.send("agy concurrent B").await?;
    assert!(!agent.is_idle().await?);
    agent.wait_for_idle().await?;
    assert!(agent.is_idle().await?);
    assert_eq!(agent.turn_count().await?, 3);

    let history = agent.history().await?;
    let contents: Vec<&str> = history.iter().map(|m| m.content.as_str()).collect();
    assert!(
        contents.windows(4).any(|w| {
            w == [
                "agy concurrent A",
                "send-reply-A",
                "agy concurrent B",
                "send-reply-B",
            ]
        }),
        "concurrent send() turns must be preserved in serialized order in history(): {contents:?}"
    );

    agent.shutdown().await?;
    Ok(())
}
