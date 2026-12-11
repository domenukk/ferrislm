// verification-level: V5
//! Multi-protocol concurrent load, WebSocket mid-stream `Stop` cancellation, and per-request
//! hot-swap Multi-`LoRA` KV/prefix isolation integration suite (`L185.D`).

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    time::Duration,
};

use flm_chat::{ChatEvent, FinishReason, StatsFrame, UserInput};
use flm_engine::{
    Engine,
    device::{DevicePreference, is_software_rasterizer, select_compute_device},
};
use flm_runtime::{PrefixLookup, RequestLoraAdapter, Runtime, RuntimeOptions};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    api::{
        dto::{
            ChatCompletionChunk, ChatCompletionRequest, HealthResponse, HealthStatus,
            IncomingChatMessage, StreamOptions,
        },
        lora::{LoadLoraRequest, LoadLoraResponse},
        ollama_dto::{
            OllamaChatRequest, OllamaChatResponse, OllamaGenerateRequest, OllamaGenerateResponse,
            OllamaOptions,
        },
        tool_dto::{ReadyResponse, ReadyStatus},
    },
    backend::{ArchEvidence, ChatTemplateStyle, ModelDescriptor, detect_chat_template_style},
    build_router,
    names::{HEADER_FLM_SESSION, MetricName},
};
use futures::{SinkExt, StreamExt};
use reqwest::StatusCode;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tokio::{sync::Barrier, task::JoinSet};
use tokio_tungstenite::tungstenite::Message as WsMessage;

type TestError = Box<dyn std::error::Error + Send + Sync>;
type TestResult<T = ()> = Result<T, TestError>;
type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;
type CachedModelBundle = (Arc<Engine>, ChatTemplateStyle, ModelDescriptor);

const MODEL_NAME: &str = "flm-tiny";
const ADAPTER_ALPHA: &str = "adapter_alpha";
const ADAPTER_BETA: &str = "adapter_beta";
const TINY_HIDDEN: usize = 64;
const TINY_INTERMEDIATE: usize = 128;
const TINY_VOCAB: usize = 256;
const ADAPTER_RANK: usize = 4;
const HEAD_LOGIT_DELTA: f32 = 150.0;
const HTTP_MAX_TOKENS: usize = 6;
const WS_DEFAULT_MAX_TOKENS: usize = 192;
const MAX_TOKENS_CAP: usize = 384;
const LOAD_TEST_MAX_QUEUE_DEPTH: usize = 64;
const GREEDY_TEMP: f32 = 0.0;
const DETERMINISTIC_SEED: u64 = 17;
const WAVE_CLIENT_COUNT: usize = 16;
const SAMPLER_WAVE_CLIENT_COUNT: usize = 12;
#[cfg(target_os = "linux")]
const MAX_RSS_KB: u64 = 1_048_576;

const SHARED_PROMPT: &str =
    "shared concurrent protocol prefix alpha beta gamma delta epsilon zeta eta theta iota kappa";
const EXTENDED_PROMPT: &str = "shared concurrent protocol prefix alpha beta gamma delta epsilon zeta eta theta iota kappa followup";

static SERIAL_GUARD: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static SHARED_BUNDLE: OnceLock<CachedModelBundle> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LoraScope {
    Base,
    Alpha,
    Beta,
}

impl LoraScope {
    const ALL: [Self; 3] = [Self::Base, Self::Alpha, Self::Beta];

    fn to_lora(self) -> Option<Vec<RequestLoraAdapter>> {
        match self {
            Self::Base => None,
            Self::Alpha => Some(vec![RequestLoraAdapter::by_name(ADAPTER_ALPHA, 1.0)]),
            Self::Beta => Some(vec![RequestLoraAdapter::by_name(ADAPTER_BETA, 1.0)]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum HttpSurface {
    ChatSse,
    ResponsesSse,
    ResponsesJson,
    OllamaChatNdjson,
    OllamaGenerateJson,
}

impl HttpSurface {
    const ALL: [Self; 5] = [
        Self::ChatSse,
        Self::ResponsesSse,
        Self::ResponsesJson,
        Self::OllamaChatNdjson,
        Self::OllamaGenerateJson,
    ];
}

type ReferenceMap = BTreeMap<(HttpSurface, LoraScope), String>;
type AdapterFixtureSpec = (f32, f32, f32, (usize, usize), (usize, usize));

#[derive(Serialize)]
struct SafetensorsTensorDesc {
    dtype: &'static str,
    shape: [usize; 2],
    data_offsets: [usize; 2],
}

#[derive(Serialize)]
#[serde(untagged)]
enum SafetensorsHeaderEntry {
    Metadata(BTreeMap<&'static str, String>),
    Tensor(SafetensorsTensorDesc),
}

struct SafetensorsWriter {
    header: BTreeMap<String, SafetensorsHeaderEntry>,
    payload: Vec<u8>,
}

impl SafetensorsWriter {
    fn new(r: usize, lora_alpha: f32) -> Self {
        let meta = BTreeMap::from([("r", r.to_string()), ("lora_alpha", lora_alpha.to_string())]);
        let header = BTreeMap::from([(
            "__metadata__".to_owned(),
            SafetensorsHeaderEntry::Metadata(meta),
        )]);
        Self {
            header,
            payload: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, shape: [usize; 2], data: &[f32]) {
        let start = self.payload.len();
        for &val in data {
            self.payload.extend_from_slice(&val.to_le_bytes());
        }
        let desc = SafetensorsTensorDesc {
            dtype: "F32",
            shape,
            data_offsets: [start, self.payload.len()],
        };
        self.header
            .insert(name.to_owned(), SafetensorsHeaderEntry::Tensor(desc));
    }

    fn write_to(self, path: &Path) -> TestResult {
        let header_bytes = serde_json::to_vec(&self.header)?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + self.payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&self.payload);
        std::fs::write(path, out)?;
        Ok(())
    }
}

fn build_matrix(rows: usize, cols: usize, salt: usize, sign: f32, scale: f32) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| {
            (0..cols).map(move |c| {
                if (r * 3 + c + salt).is_multiple_of(2) {
                    sign * scale
                } else {
                    -sign * scale
                }
            })
        })
        .collect()
}

fn write_rank4_lora_safetensors(
    path: &Path,
    &(alpha, sign, gain, pos, neg): &AdapterFixtureSpec,
) -> TestResult {
    let r = ADAPTER_RANK;
    let mut w = SafetensorsWriter::new(r, alpha);
    for (suffix, in_d, salt) in [
        ("self_attn.k_proj", TINY_HIDDEN, 1),
        ("self_attn.v_proj", TINY_HIDDEN, 3),
        ("mlp.down_proj", TINY_INTERMEDIATE, 5),
    ] {
        w.push(
            &format!("model.layers.0.{suffix}.lora_A.weight"),
            [r, in_d],
            &build_matrix(r, in_d, salt, 1.0, 0.35),
        );
        w.push(
            &format!("model.layers.0.{suffix}.lora_B.weight"),
            [TINY_HIDDEN, r],
            &build_matrix(TINY_HIDDEN, r, salt + 1, sign, gain),
        );
    }
    let head_in: Vec<f32> = (0..r * TINY_HIDDEN)
        .map(|i| if i % r == 0 { 0.8 } else { -0.2 })
        .collect();
    let mut head_out = vec![0.0_f32; TINY_VOCAB * r];
    let delta = sign * HEAD_LOGIT_DELTA;
    for col in 0..r {
        head_out[pos.0 * r + col] = delta * 1.25;
        head_out[pos.1 * r + col] = -delta * 1.25;
        head_out[neg.0 * r + col] = -delta;
        head_out[neg.1 * r + col] = delta;
    }
    w.push("lm_head.lora_A.weight", [r, TINY_HIDDEN], &head_in);
    w.push("lm_head.lora_B.weight", [TINY_VOCAB, r], &head_out);
    w.write_to(path)
}

fn fixture_specs() -> [AdapterFixtureSpec; 3] {
    [
        (8.0, 1.0, 0.45, (65, 66), (88, 89)),
        (8.0, -1.0, 0.45, (88, 89), (65, 66)),
        (12.0, 1.0, 0.65, (77, 78), (79, 80)),
    ]
}

fn shared_vulkan_bundle() -> TestResult<CachedModelBundle> {
    if let Some(existing) = SHARED_BUNDLE.get() {
        return Ok(existing.clone());
    }
    let model_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("missing workspace root")?
        .join("models")
        .join(MODEL_NAME);
    let vk_dev = select_compute_device(DevicePreference::Vulkan)?;
    let dev = if is_software_rasterizer(vk_dev.as_ref()) {
        vk_dev
    } else {
        drop(vk_dev);
        select_compute_device(DevicePreference::Auto)?
    };
    let engine = Arc::new(Engine::load(dev, &model_dir)?);
    assert!(!engine.force_cpu);
    assert_eq!(
        flm_runtime::backend::resolve_engine_execution_path(&engine),
        flm_agent::ExecutionPath::GpuVulkan
    );
    let arch = engine.model.spec().arch.as_str().to_owned();
    let ev = ArchEvidence {
        operator_override: None,
        loaded_arch: Some(&arch),
    };
    let style = detect_chat_template_style(&model_dir, ev)?;
    let bundle = (engine, style, ModelDescriptor::from_model_dir(&model_dir)?);
    if SHARED_BUNDLE.set(bundle.clone()).is_err() {
        tracing::trace!("SHARED_BUNDLE initialized concurrently");
    }
    Ok(bundle)
}

#[derive(Clone)]
struct ApiClient {
    http: reqwest::Client,
    addr: SocketAddr,
}

impl ApiClient {
    fn new(addr: SocketAddr) -> TestResult<Self> {
        if rustls::crypto::aws_lc_rs::default_provider()
            .install_default()
            .is_err()
        {
            tracing::trace!("rustls ring crypto provider already installed");
        }
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(30))
            .build()?;
        Ok(Self { http, addr })
    }

    async fn post_bytes<T: Serialize + Sync>(
        &self,
        path: &str,
        sid: Option<&str>,
        body: &T,
    ) -> TestResult<Vec<u8>> {
        let mut req = self
            .http
            .post(format!("http://{}{path}", self.addr))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(body)?);
        if let Some(s) = sid {
            req = req.header(HEADER_FLM_SESSION, s);
        }
        let resp = req.send().await?;
        assert_eq!(resp.status(), StatusCode::OK, "non-200 on POST {path}");
        Ok(resp.bytes().await?.to_vec())
    }

    async fn get_bytes(&self, path: &str) -> TestResult<Vec<u8>> {
        let resp = self
            .http
            .get(format!("http://{}{path}", self.addr))
            .send()
            .await?;
        assert_eq!(resp.status(), StatusCode::OK, "non-200 on GET {path}");
        Ok(resp.bytes().await?.to_vec())
    }

    async fn get_json<T: DeserializeOwned>(&self, path: &str) -> TestResult<T> {
        Ok(serde_json::from_slice(&self.get_bytes(path).await?)?)
    }

    async fn register_lora(&self, name: &str, path: &Path) -> TestResult {
        let req = LoadLoraRequest {
            name: name.to_owned(),
            path: path.to_path_buf(),
            target_layers: vec![0],
            invocation_tokens: None,
            scale: Some(0.0),
        };
        let parsed: LoadLoraResponse =
            serde_json::from_slice(&self.post_bytes("/v1/lora/load", None, &req).await?)?;
        assert!(parsed.success && parsed.adapter.rank == ADAPTER_RANK);
        Ok(())
    }
}

struct LiveServeHarness {
    api: ApiClient,
    state: Arc<AppState>,
    runtime: Arc<Runtime>,
    backend: Arc<RuntimeBackend>,
    _dir: tempfile::TempDir,
    server_task: tokio::task::JoinHandle<Result<(), std::io::Error>>,
}

impl LiveServeHarness {
    async fn start_with_lora(
        force_sampler_chain: bool,
        spec_alpha: &AdapterFixtureSpec,
        spec_beta: &AdapterFixtureSpec,
    ) -> TestResult<(Self, PathBuf)> {
        let dir = tempfile::tempdir()?;
        let (engine, style, desc) = shared_vulkan_bundle()?;
        let mut options = RuntimeOptions::concurrent();
        options.prefix_cache.lookup = PrefixLookup::ExactAndInferred;
        options.prefix_cache.min_reused_tokens = flm_agent::TokenCount::new(1);
        options.state_tiering.spill_dir = Some(dir.path().join("spill"));
        let runtime = Arc::new(Runtime::new(engine, options)?);
        let backend = Arc::new(
            RuntimeBackend::new_with_model(Arc::clone(&runtime), MODEL_NAME)
                .with_chat_template_style(style)
                .with_model_descriptor(desc)
                .with_direct_sampler_chain(force_sampler_chain)
                .with_cache_reuse_min_tokens(16)
                .with_prefix_ring_dir(dir.path().join("ring")),
        );
        let cfg = ServeConfig {
            port: 0,
            default_max_tokens: WS_DEFAULT_MAX_TOKENS,
            max_tokens_cap: MAX_TOKENS_CAP,
            max_queue_depth: LOAD_TEST_MAX_QUEUE_DEPTH,
            ..ServeConfig::default()
        };
        let backend_dyn: Arc<dyn InferenceBackend> = backend.clone();
        let state = Arc::new(
            AppState::new(backend_dyn, cfg)
                .with_lora_dir(dir.path().to_path_buf())
                .with_runtime(Arc::clone(&runtime)),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let api = ApiClient::new(listener.local_addr()?)?;
        let router = build_router(Arc::clone(&state));
        let server_task = tokio::spawn(async move { axum::serve(listener, router).await });
        let (pa, pb) = (
            dir.path().join("alpha.safetensors"),
            dir.path().join("beta.safetensors"),
        );
        write_rank4_lora_safetensors(&pa, spec_alpha)?;
        write_rank4_lora_safetensors(&pb, spec_beta)?;
        api.register_lora(ADAPTER_ALPHA, &pa).await?;
        api.register_lora(ADAPTER_BETA, &pb).await?;
        Ok((
            Self {
                api,
                state,
                runtime,
                backend,
                _dir: dir,
                server_task,
            },
            pa,
        ))
    }

    fn shutdown(self) {
        self.state.trigger_shutdown();
        self.server_task.abort();
    }
}

#[derive(Serialize)]
struct WireResponsesReq<'a> {
    model: &'a str,
    input: &'a str,
    max_output_tokens: usize,
    temperature: f32,
    seed: u64,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    lora: Option<Vec<RequestLoraAdapter>>,
}

#[derive(Deserialize)]
struct WireResponsesUsage {
    input_tokens: usize,
    output_tokens: usize,
}

#[derive(Deserialize)]
struct WireResponsesOutputItem {
    #[serde(rename = "type")]
    item_type: String,
}

#[derive(Deserialize)]
struct WireCompletedResponse {
    status: String,
    #[serde(default)]
    output: Vec<WireResponsesOutputItem>,
    #[serde(default)]
    output_text: String,
    #[serde(default)]
    usage: Option<WireResponsesUsage>,
}

#[derive(Deserialize)]
struct WireResponsesSseFrame {
    #[serde(rename = "type")]
    event_type: String,
    sequence_number: u64,
    #[serde(default)]
    delta: Option<String>,
    #[serde(default)]
    response: Option<WireCompletedResponse>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OutgoingWsFrame<'a> {
    Hello {
        protocol_version: u32,
        client: &'a str,
    },
    Send {
        conversation: &'a str,
        input: UserInput,
    },
    Stop {
        turn: &'a str,
    },
    Ping,
}

fn ollama_greedy_opts() -> OllamaOptions {
    OllamaOptions {
        temperature: Some(GREEDY_TEMP),
        seed: Some(DETERMINISTIC_SEED),
        num_predict: Some(HTTP_MAX_TOKENS),
        ..OllamaOptions::default()
    }
}

async fn call_chat_sse(
    api: &ApiClient,
    prompt: &str,
    scope: LoraScope,
    sid: Option<&str>,
) -> TestResult<String> {
    let req = ChatCompletionRequest {
        model: Some(MODEL_NAME.to_owned()),
        messages: vec![IncomingChatMessage::user(prompt)],
        max_tokens: Some(HTTP_MAX_TOKENS),
        temperature: Some(GREEDY_TEMP),
        seed: Some(DETERMINISTIC_SEED),
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: Some(true),
        }),
        lora: scope.to_lora(),
        ..ChatCompletionRequest::default()
    };
    let text = String::from_utf8(api.post_bytes("/v1/chat/completions", sid, &req).await?)?;
    assert!(!text.contains("event: error"));
    let (mut saw_done, mut chunks, mut acc) = (false, 0_usize, String::new());
    for trimmed in text
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
    {
        if trimmed == "[DONE]" {
            saw_done = true;
            break;
        }
        if !trimmed.contains("\"flm.") {
            chunks += 1;
            let parsed: ChatCompletionChunk = serde_json::from_str(trimmed)?;
            if let Some(p) = parsed
                .choices
                .first()
                .and_then(|ch| ch.delta.content.as_deref())
            {
                acc.push_str(p);
            }
        }
    }
    assert!(saw_done && chunks > 0 && !acc.is_empty());
    Ok(acc)
}

async fn call_responses(
    api: &ApiClient,
    prompt: &str,
    scope: LoraScope,
    sid: Option<&str>,
    stream: bool,
) -> TestResult<String> {
    let req = WireResponsesReq {
        model: MODEL_NAME,
        input: prompt,
        max_output_tokens: HTTP_MAX_TOKENS,
        temperature: GREEDY_TEMP,
        seed: DETERMINISTIC_SEED,
        stream,
        lora: scope.to_lora(),
    };
    let bytes = api.post_bytes("/v1/responses", sid, &req).await?;
    if !stream {
        let p: WireCompletedResponse = serde_json::from_slice(&bytes)?;
        let u = p.usage.ok_or("missing usage")?;
        assert!(
            p.status == "completed"
                && p.output.iter().any(|i| i.item_type == "message")
                && u.input_tokens > 0
                && u.output_tokens > 0
        );
        return Ok(p.output_text);
    }
    let (mut seq, mut acc, mut completed) = (0_u64, String::new(), None);
    for data in std::str::from_utf8(&bytes)?
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
    {
        let f: WireResponsesSseFrame = serde_json::from_str(data.trim())?;
        assert!(
            f.sequence_number == seq
                && f.event_type != "error"
                && f.event_type != "response.failed"
        );
        seq += 1;
        if f.event_type == "response.output_text.delta"
            && let Some(d) = f.delta
        {
            acc.push_str(&d);
        } else if f.event_type == "response.completed"
            && let Some(done) = f.response
        {
            let u = done.usage.ok_or("missing usage")?;
            assert!(
                done.status == "completed"
                    && !done.output.is_empty()
                    && u.input_tokens > 0
                    && u.output_tokens > 0
            );
            completed = Some(done.output_text);
        }
    }
    assert!(acc.trim() == completed.ok_or("missing response.completed")? && !acc.is_empty());
    Ok(acc)
}

async fn dispatch_http(
    api: &ApiClient,
    s: HttpSurface,
    p: &str,
    sc: LoraScope,
    sid: Option<&str>,
) -> TestResult<String> {
    match s {
        HttpSurface::ChatSse => call_chat_sse(api, p, sc, sid).await,
        HttpSurface::ResponsesSse => call_responses(api, p, sc, sid, true).await,
        HttpSurface::ResponsesJson => call_responses(api, p, sc, sid, false).await,
        HttpSurface::OllamaChatNdjson => {
            let req = OllamaChatRequest {
                model: Some(MODEL_NAME.to_owned()),
                messages: vec![IncomingChatMessage::user(p)],
                stream: Some(true),
                options: Some(ollama_greedy_opts()),
                lora: sc.to_lora(),
                ..OllamaChatRequest::default()
            };
            let b = api.post_bytes("/api/chat", None, &req).await?;
            let chunks: Vec<OllamaChatResponse> = std::str::from_utf8(&b)?
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| Ok(serde_json::from_str(l)?))
                .collect::<TestResult<_>>()?;
            let last = chunks.last().ok_or("empty ollama chat")?;
            assert!(
                last.done
                    && last.prompt_eval_count.unwrap_or(0) > 0
                    && last.eval_count.unwrap_or(0) > 0
                    && last.total_duration.is_some()
            );
            let acc: String = chunks
                .iter()
                .map(|ch| ch.message.content.as_str())
                .collect();
            assert_ne!(acc, "");
            Ok(acc)
        }
        HttpSurface::OllamaGenerateJson => {
            let req = OllamaGenerateRequest {
                model: Some(MODEL_NAME.to_owned()),
                prompt: p.to_owned(),
                stream: Some(false),
                options: Some(ollama_greedy_opts()),
                lora: sc.to_lora(),
                ..OllamaGenerateRequest::default()
            };
            let r: OllamaGenerateResponse =
                serde_json::from_slice(&api.post_bytes("/api/generate", None, &req).await?)?;
            assert!(
                r.done && r.prompt_eval_count.unwrap_or(0) > 0 && r.eval_count.unwrap_or(0) > 0
            );
            assert_ne!(r.response, "");
            Ok(r.response)
        }
    }
}

async fn send_ws(ws: &mut WsStream, frame: &OutgoingWsFrame<'_>) -> TestResult {
    ws.send(WsMessage::Text(serde_json::to_string(frame)?.into()))
        .await?;
    Ok(())
}

async fn run_ws_turn(
    addr: SocketAddr,
    conv: &str,
    prompt: &str,
    cancel: bool,
) -> TestResult<String> {
    let (mut ws, resp) =
        tokio_tungstenite::connect_async(format!("ws://{addr}/ws/v1/chat")).await?;
    assert_eq!(resp.status(), StatusCode::SWITCHING_PROTOCOLS);
    send_ws(
        &mut ws,
        &OutgoingWsFrame::Hello {
            protocol_version: 1,
            client: "l185d",
        },
    )
    .await?;
    send_ws(
        &mut ws,
        &OutgoingWsFrame::Send {
            conversation: conv,
            input: UserInput::text(prompt),
        },
    )
    .await?;

    let (mut turn_id, mut deltas, mut stop_sent, mut done_ok) =
        (String::new(), String::new(), false, false);
    let timeout = Duration::from_secs(15);
    while let Some(frame_res) = tokio::time::timeout(timeout, ws.next()).await? {
        let WsMessage::Text(txt) = frame_res? else {
            continue;
        };
        match ChatEvent::from_ws_json(txt.as_str())? {
            ChatEvent::TurnStarted { turn, .. } => turn_id = turn.as_str().to_owned(),
            ChatEvent::Delta { text } => {
                deltas.push_str(&text);
                if cancel && !stop_sent {
                    let t = if turn_id.is_empty() {
                        "active"
                    } else {
                        turn_id.as_str()
                    };
                    send_ws(&mut ws, &OutgoingWsFrame::Stop { turn: t }).await?;
                    stop_sent = true;
                }
            }
            ChatEvent::Done {
                reason,
                usage,
                stats,
            } => {
                if cancel {
                    assert!(
                        reason == FinishReason::Cancelled
                            && stats.tokens_generated < u32::try_from(WS_DEFAULT_MAX_TOKENS)?
                    );
                } else {
                    assert!(
                        reason == FinishReason::Stop
                            && usage.prompt_tokens > 0
                            && stats.tokens_generated > 0
                    );
                }
                done_ok = true;
                break;
            }
            ChatEvent::Error(err) => return Err(format!("WS error: {err:?}").into()),
            _ => {}
        }
    }
    assert!(done_ok && (!cancel || stop_sent) && !deltas.is_empty());
    if cancel {
        send_ws(&mut ws, &OutgoingWsFrame::Ping).await?;
        assert!(
            tokio::time::timeout(timeout, ws.next())
                .await?
                .ok_or("no Pong")??
                .to_text()?
                .contains("pong")
        );
    }
    ws.close(None).await?;
    Ok(deltas)
}

async fn measure_references(
    api: &ApiClient,
    prompt: &str,
    surfaces: &[HttpSurface],
) -> TestResult<ReferenceMap> {
    let mut map = ReferenceMap::new();
    for &surface in surfaces {
        for scope in LoraScope::ALL {
            map.insert(
                (surface, scope),
                dispatch_http(api, surface, prompt, scope, None).await?,
            );
        }
        let (b, a, be) = (
            &map[&(surface, LoraScope::Base)],
            &map[&(surface, LoraScope::Alpha)],
            &map[&(surface, LoraScope::Beta)],
        );
        assert!(
            a != be && a != b && be != b,
            "divergence failed on {surface:?}: {b:?} / {a:?} / {be:?}"
        );
    }
    Ok(map)
}

async fn run_wave(
    api: &ApiClient,
    prompt: &'static str,
    tag: &str,
    specs: &[(HttpSurface, LoraScope)],
    refs: &ReferenceMap,
    ws_ref: Option<&str>,
) -> TestResult {
    let party = specs.len() + if ws_ref.is_some() { 2 } else { 0 };
    let barrier = Arc::new(Barrier::new(party));
    let mut set: JoinSet<TestResult> = JoinSet::new();
    for (slot, &(surface, scope)) in specs.iter().enumerate() {
        let (ep, bar, expected) = (
            api.clone(),
            Arc::clone(&barrier),
            refs[&(surface, scope)].clone(),
        );
        let sid = format!("{tag}-{slot}");
        set.spawn(async move {
            let _wait = bar.wait().await;
            assert_eq!(
                dispatch_http(&ep, surface, prompt, scope, Some(&sid)).await?,
                expected,
                "mismatch for sid={sid} surface={surface:?} scope={scope:?}"
            );
            Ok(())
        });
    }
    if let Some(exp_ws_str) = ws_ref {
        let (addr, bar_full, exp_ws) = (api.addr, Arc::clone(&barrier), exp_ws_str.to_owned());
        let full_conv = format!("conv_{tag}_full");
        set.spawn(async move {
            let _wait = bar_full.wait().await;
            assert_eq!(run_ws_turn(addr, &full_conv, prompt, false).await?, exp_ws);
            Ok(())
        });
        let (bar_stop, stop_conv) = (Arc::clone(&barrier), format!("conv_{tag}_stop"));
        set.spawn(async move {
            let _wait = bar_stop.wait().await;
            let _partial = run_ws_turn(addr, &stop_conv, prompt, true).await?;
            Ok(())
        });
    }
    assert_eq!(set.len(), party);
    while let Some(joined) = set.join_next().await {
        joined??;
    }
    Ok(())
}

async fn execute_concurrent_protocol_wave(
    api: &ApiClient,
    wave_idx: usize,
    refs: &ReferenceMap,
    ws_ref: &str,
) -> TestResult {
    let specs: Vec<(HttpSurface, LoraScope)> = HttpSurface::ALL
        .into_iter()
        .flat_map(|s| LoraScope::ALL.map(|l| (s, l)))
        .filter(|&(s, l)| !(s == HttpSurface::OllamaGenerateJson && l == LoraScope::Base))
        .collect();
    assert_eq!(specs.len() + 2, WAVE_CLIENT_COUNT);
    run_wave(
        api,
        SHARED_PROMPT,
        &format!("w{wave_idx}"),
        &specs,
        refs,
        Some(ws_ref),
    )
    .await
}

fn parse_prometheus_gauge(metrics_body: &str, metric: MetricName) -> TestResult<u64> {
    let prefix = format!("{} ", metric.flm_name());
    for line in metrics_body.lines() {
        if let Some(rest) = line.strip_prefix(&prefix) {
            return Ok(rest.trim().parse::<u64>()?);
        }
    }
    Err(format!("missing Prometheus gauge {}", metric.flm_name()).into())
}

async fn assert_quiescent_health_and_metrics(h: &LiveServeHarness, min_reqs: u64) -> TestResult {
    for _ in 0..40 {
        if h.state.active_requests_count() == 0 && h.runtime.in_flight_count() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let adm = h.runtime.prefill_admission_stats();
    assert_eq!(h.state.active_requests_count() + h.state.queue_depth(), 0);
    assert_eq!(
        h.runtime.in_flight_count() + adm.active_slots + adm.queued_requests,
        0
    );

    let health: HealthResponse = h.api.get_json("/health").await?;
    assert_eq!(
        (health.status, health.model.as_str()),
        (HealthStatus::Ok, MODEL_NAME)
    );
    let ready: ReadyResponse = h.api.get_json("/readyz").await?;
    assert_eq!((ready.status, ready.slots_free), (ReadyStatus::Ready, 1));
    let stats: StatsFrame = h.api.get_json("/v1/flm/stats?stream=false").await?;
    assert_eq!(stats.active_sessions + stats.queue_depth, 0);

    let metrics = String::from_utf8(h.api.get_bytes("/metrics").await?)?;
    assert_eq!(parse_prometheus_gauge(&metrics, MetricName::Up)?, 1);
    for m in [
        MetricName::ActiveRequests,
        MetricName::DeferredRequests,
        MetricName::SessionsActive,
        MetricName::QueueDepth,
    ] {
        assert_eq!(parse_prometheus_gauge(&metrics, m)?, 0);
    }
    assert!(parse_prometheus_gauge(&metrics, MetricName::RequestsTotal)? >= min_reqs);
    assert!(parse_prometheus_gauge(&metrics, MetricName::TokensGeneratedTotal)? > 0);

    #[cfg(target_os = "linux")]
    {
        let proc_status = std::fs::read_to_string("/proc/self/status")?;
        if let Some(rest) = proc_status.lines().find_map(|l| l.strip_prefix("VmHWM:")) {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .ok_or("malformed VmHWM")?
                .parse()?;
            assert!(
                kb < MAX_RSS_KB,
                "VmHWM {kb} kB exceeds 1 GB ({MAX_RSS_KB} kB)"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l185d_concurrent_4_protocol_multilora_load_and_ws_stop() -> TestResult {
    let _guard = SERIAL_GUARD.lock().await;
    let [spec_a1, spec_b, spec_a2] = fixture_specs();
    let (h, path_alpha) = LiveServeHarness::start_with_lora(false, &spec_a1, &spec_b).await?;

    let refs_v1 = measure_references(&h.api, SHARED_PROMPT, &HttpSurface::ALL).await?;
    assert_eq!(
        refs_v1[&(HttpSurface::ResponsesSse, LoraScope::Alpha)].trim(),
        refs_v1[&(HttpSurface::ResponsesJson, LoraScope::Alpha)]
    );
    let ws_v1 = run_ws_turn(h.api.addr, "conv_ref_v1", SHARED_PROMPT, false).await?;
    execute_concurrent_protocol_wave(&h.api, 1, &refs_v1, &ws_v1).await?;
    execute_concurrent_protocol_wave(&h.api, 2, &refs_v1, &ws_v1).await?;

    write_rank4_lora_safetensors(&path_alpha, &spec_a2)?;
    h.api.register_lora(ADAPTER_ALPHA, &path_alpha).await?;
    let refs_v2 = measure_references(&h.api, SHARED_PROMPT, &HttpSurface::ALL).await?;
    assert_ne!(
        refs_v2[&(HttpSurface::ChatSse, LoraScope::Alpha)],
        refs_v1[&(HttpSurface::ChatSse, LoraScope::Alpha)]
    );
    assert_eq!(
        refs_v2[&(HttpSurface::ChatSse, LoraScope::Beta)],
        refs_v1[&(HttpSurface::ChatSse, LoraScope::Beta)]
    );
    assert_eq!(
        refs_v2[&(HttpSurface::ChatSse, LoraScope::Base)],
        refs_v1[&(HttpSurface::ChatSse, LoraScope::Base)]
    );

    execute_concurrent_protocol_wave(&h.api, 3, &refs_v2, &ws_v1).await?;
    assert_quiescent_health_and_metrics(&h, (WAVE_CLIENT_COUNT as u64) * 3).await?;
    h.shutdown();
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l185d_concurrent_multilora_radix_kv_isolation_under_sampler_chain() -> TestResult {
    let _guard = SERIAL_GUARD.lock().await;
    let [spec_alpha, spec_beta, _spec_v2] = fixture_specs();
    let surfaces = [
        HttpSurface::ChatSse,
        HttpSurface::ResponsesSse,
        HttpSurface::ResponsesJson,
        HttpSurface::OllamaChatNdjson,
    ];
    let cold_refs = {
        let (cold_h, _p) = LiveServeHarness::start_with_lora(true, &spec_alpha, &spec_beta).await?;
        let refs = measure_references(&cold_h.api, EXTENDED_PROMPT, &surfaces).await?;
        cold_h.shutdown();
        refs
    };

    let (h, _p) = LiveServeHarness::start_with_lora(true, &spec_alpha, &spec_beta).await?;
    let req_a = [RequestLoraAdapter::by_name(ADAPTER_ALPHA, 1.0)];
    let digest_alpha = h
        .state
        .lora_manager
        .compute_adapter_identity(Some(&req_a), None)?
        .digest();
    let _pb = call_chat_sse(&h.api, SHARED_PROMPT, LoraScope::Base, Some("radix-0")).await?;
    let _pa = call_chat_sse(&h.api, SHARED_PROMPT, LoraScope::Alpha, Some("radix-1")).await?;

    let wave_plan: Vec<(HttpSurface, LoraScope)> = surfaces
        .into_iter()
        .flat_map(|s| LoraScope::ALL.map(|l| (s, l)))
        .collect();
    assert_eq!(wave_plan.len(), SAMPLER_WAVE_CLIENT_COUNT);
    run_wave(
        &h.api,
        EXTENDED_PROMPT,
        "radix",
        &wave_plan,
        &cold_refs,
        None,
    )
    .await?;
    assert!(
        h.backend
            .radix_reused_page_hits_for_adapter("public", digest_alpha)
            > 0
    );
    assert!(
        h.backend
            .chunk_reused_tokens_for_adapter("public", digest_alpha)
            > 0
    );
    assert_quiescent_health_and_metrics(&h, SAMPLER_WAVE_CLIENT_COUNT as u64).await?;
    h.shutdown();
    Ok(())
}
