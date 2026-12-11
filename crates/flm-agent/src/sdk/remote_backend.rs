//! Built-in pure-Rust HTTP/TLS SSE [`SdkRemoteBackend`], multi-model [`FailoverBackend`], and
//! pluggable [`ModelBackendLoader`] registry for [`super::models::ModelSpec`].

use std::{
    collections::HashSet,
    fmt,
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, OnceLock, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::{BTreeMap, HashMap},
    io,
    task::{Context, Poll, ready},
    time::Duration,
};

#[cfg(not(target_arch = "wasm32"))]
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader, ReadBuf,
};
use tokio::sync::mpsc;

#[cfg(not(target_arch = "wasm32"))]
use super::models::RemoteProtocol;
use super::models::{ModelSpec, RemoteModelSpec};
#[cfg(not(target_arch = "wasm32"))]
use super::remote_wire::{
    AccumulatedToolCall, SdkStreamMetadataTracker, SseFrameOutcome, build_remote_request_payload,
    emit_events_from_data_line_tracked, flush_accumulated_tool_calls,
};
use crate::{
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    types::TokenCount,
};

const SSE_CHANNEL_CAPACITY: usize = 128;
/// Maximum allowed single HTTP/1.1 `Transfer-Encoding: chunked` frame payload size (`16 MiB`).
pub const MAX_HTTP_CHUNK_BYTES: usize = 16 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_HTTP_BODY_BYTES: u64 = 32 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_ERROR_BODY_BYTES: u64 = 64 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const ERROR_BODY_READ_TIMEOUT_SECS: u64 = 5;
#[cfg(not(target_arch = "wasm32"))]
const MAX_CHUNK_HEADER_LINE_BYTES: usize = 4096;
#[cfg(not(target_arch = "wasm32"))]
const CHUNK_HEX_RADIX: u32 = 16;

/// Boxed future returned by [`ModelBackendLoader::load_backend`].
pub type LoadBackendFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Arc<dyn InferenceBackend>, String>> + Send + 'a>>;

/// Trait for resolving `ModelSpec::LocalPath` and `ModelSpec::Hub` into an [`InferenceBackend`].
///
/// `flm-chat` registers its GPU/CPU local engine and Hugging Face Hub downloader implementation
/// via [`register_model_backend_loader`].
pub trait ModelBackendLoader: Send + Sync {
    /// Loads or mounts `spec` into a ready `Arc<dyn InferenceBackend>`.
    fn load_backend<'a>(&'a self, spec: &'a ModelSpec) -> LoadBackendFuture<'a>;
}

static GLOBAL_MODEL_LOADER: OnceLock<RwLock<Option<Arc<dyn ModelBackendLoader>>>> = OnceLock::new();

fn loader_slot() -> &'static RwLock<Option<Arc<dyn ModelBackendLoader>>> {
    GLOBAL_MODEL_LOADER.get_or_init(|| RwLock::new(None))
}

/// Registers a process-wide [`ModelBackendLoader`] used to resolve [`ModelSpec::LocalPath`] and [`ModelSpec::Hub`].
pub fn register_model_backend_loader(loader: Arc<dyn ModelBackendLoader>) {
    let mut guard = loader_slot()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(loader);
}

/// Returns the currently registered [`ModelBackendLoader`], if any.
#[must_use]
pub fn registered_model_backend_loader() -> Option<Arc<dyn ModelBackendLoader>> {
    loader_slot()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Resolves a single [`ModelSpec`] into an `Arc<dyn InferenceBackend>`.
///
/// # Errors
/// Returns an error string if the model specification cannot be loaded or initialized.
pub async fn resolve_single_model_spec(
    spec: &ModelSpec,
) -> Result<Arc<dyn InferenceBackend>, String> {
    match spec {
        ModelSpec::Backend(custom) => Ok(Arc::clone(&custom.backend)),
        ModelSpec::Remote(remote) => {
            if let Some(loader) = registered_model_backend_loader() {
                match loader.load_backend(spec).await {
                    Ok(backend) => return Ok(backend),
                    Err(err) => {
                        tracing::debug!(
                            error = %err,
                            "custom ModelBackendLoader declined Remote spec; using built-in SdkRemoteBackend"
                        );
                    }
                }
            }
            Ok(Arc::new(SdkRemoteBackend::new(remote.clone())))
        }
        ModelSpec::LocalPath(_) | ModelSpec::Hub(_) => {
            let loader = registered_model_backend_loader().ok_or_else(|| {
                format!(
                    "Cannot load {spec:?}: no local/Hub model loader registered. Call `flm_chat::sdk::install_default_model_loader()` or register a custom `ModelBackendLoader` via `flm_agent::sdk::register_model_backend_loader`."
                )
            })?;
            loader.load_backend(spec).await
        }
    }
}

/// Resolves a primary [`ModelSpec`] and optional fallback [`ModelSpec`]s into an `Arc<dyn InferenceBackend>`.
///
/// When `fallbacks` is non-empty, wraps the resolved backends in a [`FailoverBackend`].
///
/// # Errors
/// Returns an error string if the primary model specification fails to resolve.
pub async fn resolve_model_spec_with_fallbacks(
    primary: &ModelSpec,
    fallbacks: &[ModelSpec],
) -> Result<Arc<dyn InferenceBackend>, String> {
    let primary_backend = resolve_single_model_spec(primary).await?;
    if fallbacks.is_empty() {
        return Ok(primary_backend);
    }
    let mut fallback_backends = Vec::with_capacity(fallbacks.len());
    for fb_spec in fallbacks {
        match resolve_single_model_spec(fb_spec).await {
            Ok(b) => fallback_backends.push(b),
            Err(err) => {
                tracing::warn!(
                    model = %fb_spec.model_id(),
                    error = %err,
                    "skipping fallback model spec that failed initialization"
                );
            }
        }
    }
    if fallback_backends.is_empty() {
        return Ok(primary_backend);
    }
    Ok(Arc::new(FailoverBackend::new(
        primary_backend,
        fallback_backends,
    )))
}

/// Returns `true` if `error_text` indicates a permanent authorization (`403`) or model-not-found (`404`) failure.
#[must_use]
pub fn is_permanent_model_error(error_text: &str) -> bool {
    [
        "PERMISSION_DENIED",
        "Error 403",
        "HTTP 403",
        "code 403",
        "NOT_FOUND",
        "Error 404",
        "HTTP 404",
        "code 404",
    ]
    .iter()
    .any(|needle| error_text.contains(needle))
}

/// Multi-model failover backend.
///
/// Automatically routes turns across a primary backend and an ordered list of fallback backends
/// when transient (`429`/`502`/`503`/timeout) or permanent (`403`/`404`) errors occur.
#[derive(Clone)]
pub struct FailoverBackend {
    primary: Arc<dyn InferenceBackend>,
    fallbacks: Vec<Arc<dyn InferenceBackend>>,
    demoted_models: Arc<Mutex<HashSet<String>>>,
}

impl fmt::Debug for FailoverBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FailoverBackend")
            .field("primary", &self.primary.model_id())
            .field("fallbacks_count", &self.fallbacks.len())
            .finish_non_exhaustive()
    }
}

impl FailoverBackend {
    /// Creates a new `FailoverBackend` with `primary` and `fallbacks`.
    #[must_use]
    pub fn new(
        primary: Arc<dyn InferenceBackend>,
        fallbacks: Vec<Arc<dyn InferenceBackend>>,
    ) -> Self {
        Self {
            primary,
            fallbacks,
            demoted_models: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    /// Returns the ordered list of candidate backends with session-demoted models moved to the tail.
    #[must_use]
    pub fn ordered_candidates(&self) -> Vec<Arc<dyn InferenceBackend>> {
        let mut all = Vec::with_capacity(1 + self.fallbacks.len());
        all.push(Arc::clone(&self.primary));
        for fb in &self.fallbacks {
            all.push(Arc::clone(fb));
        }
        let demoted = self
            .demoted_models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if demoted.is_empty() || all.len() <= 1 {
            return all;
        }
        let (mut healthy, tail): (Vec<_>, Vec<_>) = all
            .into_iter()
            .partition(|b| !demoted.contains(b.model_id()));
        healthy.extend(tail);
        healthy
    }

    /// Returns the set of model IDs that have been demoted due to `403`/`404` errors in this session.
    #[must_use]
    pub fn demoted_models(&self) -> HashSet<String> {
        self.demoted_models
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

struct PrefetchedGenerationHandle {
    first_event: Option<TokenEvent>,
    inner: Box<dyn GenerationHandle>,
}

impl fmt::Debug for PrefetchedGenerationHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrefetchedGenerationHandle")
            .field("has_first_event", &self.first_event.is_some())
            .finish_non_exhaustive()
    }
}

impl GenerationHandle for PrefetchedGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if let Some(ev) = self.first_event.take() {
                return Some(ev);
            }
            self.inner.next_event().await
        })
    }

    fn abort(&mut self) {
        self.first_event = None;
        self.inner.abort();
    }
}

impl InferenceBackend for FailoverBackend {
    fn caps(&self) -> &BackendCaps {
        self.primary.caps()
    }

    fn default_thinking_enabled(&self) -> bool {
        self.primary.default_thinking_enabled()
    }

    fn parser_dialect(&self) -> crate::ParserDialect {
        self.primary.parser_dialect()
    }

    fn prompt_prefills_open_think(&self, enable_thinking: bool) -> bool {
        self.primary.prompt_prefills_open_think(enable_thinking)
    }

    fn model_id(&self) -> &str {
        self.primary.model_id()
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let candidates = self.ordered_candidates();
        let demoted_ref = Arc::clone(&self.demoted_models);
        Box::pin(async move {
            let mut last_error = String::from("no candidate models configured");
            for (idx, candidate) in candidates.iter().enumerate() {
                let cand_id = candidate.model_id().to_owned();
                match candidate.generate(req.clone()).await {
                    Ok(mut handle) => match handle.next_event().await {
                        Some(TokenEvent::Error(err_msg)) => {
                            if is_permanent_model_error(&err_msg) {
                                demoted_ref
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                                    .insert(cand_id.clone());
                            }
                            tracing::warn!(
                                model = %cand_id,
                                attempt = idx + 1,
                                total = candidates.len(),
                                error = %err_msg,
                                "candidate model failed on first stream event; failing over"
                            );
                            last_error = err_msg;
                        }
                        first_opt => {
                            let wrapped: Box<dyn GenerationHandle> =
                                Box::new(PrefetchedGenerationHandle {
                                    first_event: first_opt,
                                    inner: handle,
                                });
                            return Ok(wrapped);
                        }
                    },
                    Err(err) => {
                        if is_permanent_model_error(&err) {
                            demoted_ref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .insert(cand_id.clone());
                        }
                        tracing::warn!(
                            model = %cand_id,
                            attempt = idx + 1,
                            total = candidates.len(),
                            error = %err,
                            "candidate model failed generate() call; failing over"
                        );
                        last_error = err;
                    }
                }
            }
            Err(last_error)
        })
    }
}

/// Built-in pure-Rust HTTP/1.1 + TLS 1.3 (`tokio-rustls`) SSE [`InferenceBackend`] for [`RemoteModelSpec`].
///
/// Allows crates depending only on `flm-agent` to talk directly to OpenAI-compatible
/// (`/v1/chat/completions`), Google Gemini (`:streamGenerateContent?alt=sse`), and Anthropic
/// (`/v1/messages`) endpoints without requiring external HTTP crates.
#[derive(Debug, Clone)]
pub struct SdkRemoteBackend {
    spec: RemoteModelSpec,
    caps: BackendCaps,
}

impl SdkRemoteBackend {
    /// Creates a new `SdkRemoteBackend` from `spec`.
    #[must_use]
    pub fn new(spec: RemoteModelSpec) -> Self {
        let caps = BackendCaps {
            supports_reasoning: spec.supports_reasoning,
            supports_tools: spec.supports_tools,
            max_context_length: TokenCount::new(spec.context_length.max(1024)),
            execution_path: ExecutionPath::Remote,
        };
        Self { spec, caps }
    }

    /// Returns a reference to the underlying [`RemoteModelSpec`].
    #[must_use]
    pub const fn spec(&self) -> &RemoteModelSpec {
        &self.spec
    }
}

struct ChannelGenerationHandle {
    rx: mpsc::Receiver<TokenEvent>,
    aborted: Arc<AtomicBool>,
}

impl fmt::Debug for ChannelGenerationHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChannelGenerationHandle")
            .field("aborted", &self.aborted.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl GenerationHandle for ChannelGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move {
            if self.aborted.load(Ordering::SeqCst) {
                return None;
            }
            self.rx.recv().await
        })
    }

    fn abort(&mut self) {
        self.aborted.store(true, Ordering::SeqCst);
        self.rx.close();
    }
}

impl InferenceBackend for SdkRemoteBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.spec.model_id
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let spec = self.spec.clone();
        Box::pin(async move {
            let handoff_key = crate::types::active_or_new_step_handoff_key();
            let (tx, rx) = mpsc::channel(SSE_CHANNEL_CAPACITY);
            let aborted = Arc::new(AtomicBool::new(false));
            let aborted_task = Arc::clone(&aborted);
            #[cfg(not(target_arch = "wasm32"))]
            tokio::spawn(async move {
                if let Err(err) =
                    run_remote_sse_request(&spec, &req, &handoff_key, &tx, &aborted_task).await
                    && let Err(send_err) = tx.send(TokenEvent::Error(err)).await
                {
                    tracing::trace!(error = %send_err, "SSE receiver closed before error event");
                }
            });
            #[cfg(target_arch = "wasm32")]
            {
                let _unused = (spec, req, handoff_key, aborted_task);
                if let Err(send_err) = tx
                    .send(TokenEvent::Error(
                        "SdkRemoteBackend TCP socket requires non-wasm32 target".to_owned(),
                    ))
                    .await
                {
                    tracing::trace!(error = %send_err, "SSE receiver closed on wasm32");
                }
            }
            let handle: Box<dyn GenerationHandle> =
                Box::new(ChannelGenerationHandle { rx, aborted });
            Ok(handle)
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
type RawHttpStreamReader =
    BufReader<tokio::io::Chain<io::Cursor<Vec<u8>>, crate::tools::http::client::HttpStream>>;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkDecodeState {
    ReadSizeLine,
    ReadPayload { remaining: usize },
    ReadPayloadCrLf,
    DrainTrailers,
    Eof,
}

#[cfg(not(target_arch = "wasm32"))]
struct Rfc9112ChunkedDecoder<R> {
    inner: R,
    state: ChunkDecodeState,
    line_buf: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<R> Rfc9112ChunkedDecoder<R> {
    const fn new(inner: R) -> Self {
        Self {
            inner,
            state: ChunkDecodeState::ReadSizeLine,
            line_buf: Vec::new(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn poll_read_crlf_line<R: AsyncBufRead + Unpin>(
    inner: &mut R,
    line_buf: &mut Vec<u8>,
    cx: &mut Context<'_>,
    section_label: &'static str,
) -> Poll<io::Result<()>> {
    loop {
        let avail = ready!(Pin::new(&mut *inner).poll_fill_buf(cx))?;
        if avail.is_empty() {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("unexpected EOF while reading {section_label}"),
            )));
        }
        if let Some(nl_idx) = avail.iter().position(|&b| b == b'\n') {
            let take_len = nl_idx + 1;
            if line_buf.len().saturating_add(take_len) > MAX_CHUNK_HEADER_LINE_BYTES {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{section_label} exceeded {MAX_CHUNK_HEADER_LINE_BYTES} bytes"),
                )));
            }
            if let Some(prefix) = avail.get(..take_len) {
                line_buf.extend_from_slice(prefix);
            }
            Pin::new(&mut *inner).consume(take_len);
            if !line_buf.ends_with(b"\r\n") {
                return Poll::Ready(Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("malformed CRLF in {section_label}"),
                )));
            }
            line_buf.truncate(line_buf.len() - 2);
            return Poll::Ready(Ok(()));
        }
        let take_len = avail.len();
        if line_buf.len().saturating_add(take_len) > MAX_CHUNK_HEADER_LINE_BYTES {
            return Poll::Ready(Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{section_label} exceeded {MAX_CHUNK_HEADER_LINE_BYTES} bytes"),
            )));
        }
        line_buf.extend_from_slice(avail);
        Pin::new(&mut *inner).consume(take_len);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_rfc9112_chunk_size(raw_line: &[u8]) -> io::Result<usize> {
    let text = std::str::from_utf8(raw_line).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("non-UTF-8 HTTP chunk size header: {err}"),
        )
    })?;
    let hex_part = text.split(';').next().unwrap_or("").trim();
    if hex_part.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty HTTP chunk size header",
        ));
    }
    let chunk_len = usize::from_str_radix(hex_part, CHUNK_HEX_RADIX).map_err(|err| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid HTTP chunk size '{hex_part}': {err}"),
        )
    })?;
    if chunk_len > MAX_HTTP_CHUNK_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "HTTP chunk size {chunk_len} exceeds MAX_HTTP_CHUNK_BYTES ({MAX_HTTP_CHUNK_BYTES})"
            ),
        ));
    }
    Ok(chunk_len)
}

#[cfg(not(target_arch = "wasm32"))]
impl<R: AsyncBufRead + Unpin> AsyncRead for Rfc9112ChunkedDecoder<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = &mut *self;
        loop {
            match this.state {
                ChunkDecodeState::ReadSizeLine => {
                    ready!(poll_read_crlf_line(
                        &mut this.inner,
                        &mut this.line_buf,
                        cx,
                        "HTTP chunk size header",
                    ))?;
                    let chunk_len = parse_rfc9112_chunk_size(&this.line_buf)?;
                    this.line_buf.clear();
                    this.state = if chunk_len == 0 {
                        ChunkDecodeState::DrainTrailers
                    } else {
                        ChunkDecodeState::ReadPayload {
                            remaining: chunk_len,
                        }
                    };
                }
                ChunkDecodeState::ReadPayload { remaining } => {
                    if buf.remaining() == 0 {
                        return Poll::Ready(Ok(()));
                    }
                    let avail = ready!(Pin::new(&mut this.inner).poll_fill_buf(cx))?;
                    if avail.is_empty() {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "unexpected EOF in HTTP chunk payload",
                        )));
                    }
                    let to_copy = avail.len().min(remaining).min(buf.remaining());
                    if let Some(slice) = avail.get(..to_copy) {
                        buf.put_slice(slice);
                    }
                    Pin::new(&mut this.inner).consume(to_copy);
                    let next_rem = remaining - to_copy;
                    this.state = if next_rem == 0 {
                        ChunkDecodeState::ReadPayloadCrLf
                    } else {
                        ChunkDecodeState::ReadPayload {
                            remaining: next_rem,
                        }
                    };
                    return Poll::Ready(Ok(()));
                }
                ChunkDecodeState::ReadPayloadCrLf => {
                    ready!(poll_read_crlf_line(
                        &mut this.inner,
                        &mut this.line_buf,
                        cx,
                        "HTTP chunk trailing CRLF",
                    ))?;
                    if !this.line_buf.is_empty() {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "expected empty CRLF after HTTP chunk payload",
                        )));
                    }
                    this.state = ChunkDecodeState::ReadSizeLine;
                }
                ChunkDecodeState::DrainTrailers => {
                    ready!(poll_read_crlf_line(
                        &mut this.inner,
                        &mut this.line_buf,
                        cx,
                        "HTTP chunk trailer",
                    ))?;
                    if this.line_buf.is_empty() {
                        this.state = ChunkDecodeState::Eof;
                        return Poll::Ready(Ok(()));
                    }
                    this.line_buf.clear();
                }
                ChunkDecodeState::Eof => return Poll::Ready(Ok(())),
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum DecodedHttpBody {
    Chunked(Rfc9112ChunkedDecoder<RawHttpStreamReader>),
    FixedLength(tokio::io::Take<RawHttpStreamReader>),
    UntilEof(RawHttpStreamReader),
}

#[cfg(not(target_arch = "wasm32"))]
impl AsyncRead for DecodedHttpBody {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Chunked(dec) => Pin::new(dec).poll_read(cx, buf),
            Self::FixedLength(take) => Pin::new(take).poll_read(cx, buf),
            Self::UntilEof(raw) => Pin::new(raw).poll_read(cx, buf),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
type BoxedHttpBodyReader = BufReader<DecodedHttpBody>;

/// Minimum pre-header upload + deep-thinking TTFT timeout (`180,000 ms`).
pub const DEFAULT_BASE_UPLOAD_AND_TTFT_TIMEOUT_MS: u64 = 180_000;

/// Deep-thinking TTFT allowance (`120,000 ms`) added to payload upload budget (`body_bytes / 8`).
pub const UPLOAD_TTFT_DEEP_THINKING_ALLOWANCE_MS: u64 = 120_000;

/// Computes the pre-header upload + TTFT timeout (`max(180_000, body_bytes / 8 + 120_000)` ms)
/// so large multimodal payloads over slow cellular uplinks complete without premature self-abort.
#[must_use]
pub const fn compute_upload_and_ttft_timeout_ms(body_bytes: usize) -> u64 {
    let upload_ms = (body_bytes as u64) >> 3;
    let dynamic_ms = upload_ms.saturating_add(UPLOAD_TTFT_DEEP_THINKING_ALLOWANCE_MS);
    if dynamic_ms > DEFAULT_BASE_UPLOAD_AND_TTFT_TIMEOUT_MS {
        dynamic_ms
    } else {
        DEFAULT_BASE_UPLOAD_AND_TTFT_TIMEOUT_MS
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn send_and_read_remote_http_response(
    target_url: &str,
    headers: &BTreeMap<String, String>,
    body_json: &str,
    connect_timeout: Duration,
    idle_timeout: Duration,
) -> Result<(u16, HashMap<String, String>, BoxedHttpBodyReader), String> {
    let parsed = crate::tools::ParsedUrl::parse(target_url)
        .map_err(|e| format!("invalid remote endpoint URL '{target_url}': {e}"))?;
    let lower_host = parsed.host.trim_end_matches('.').to_ascii_lowercase();
    let is_loopback_host = lower_host == "localhost"
        || lower_host.ends_with(".localhost")
        || crate::tools::http::ssrf::parse_ip_or_numeric_host(&parsed.host)
            .is_some_and(|ip| ip.is_loopback());
    let has_credentials = headers.keys().any(|k| {
        k.eq_ignore_ascii_case("authorization")
            || k.eq_ignore_ascii_case("x-api-key")
            || k.eq_ignore_ascii_case("x-goog-api-key")
    });
    if has_credentials && parsed.scheme == "http" && !is_loopback_host {
        return Err(format!(
            "refusing to transmit API credentials over non-loopback cleartext HTTP to '{}'",
            parsed.host
        ));
    }
    if !is_loopback_host && crate::tools::http::ssrf::is_ssrf_blocked_hostname(&parsed.host) {
        return Err(format!(
            "SSRF protection blocked restricted remote endpoint hostname '{}'",
            parsed.host
        ));
    }
    if !is_loopback_host
        && let Some(ip) = crate::tools::http::ssrf::parse_ip_or_numeric_host(&parsed.host)
        && flm_config::ssrf::is_non_global_ip(&ip)
    {
        return Err(format!(
            "SSRF protection blocked non-global remote endpoint IP '{ip}'"
        ));
    }

    let is_default_port = (parsed.scheme == "http" && parsed.port == 80)
        || (parsed.scheme == "https" && parsed.port == 443);
    let host_hdr =
        crate::tools::http::format_http_host_header(&parsed.host, parsed.port, is_default_port);

    let addrs: Vec<std::net::SocketAddr> = tokio::time::timeout(
        connect_timeout,
        tokio::net::lookup_host((parsed.host.as_str(), parsed.port)),
    )
    .await
    .map_err(|elapsed| {
        format!(
            "DNS lookup timed out for '{}:{}': {elapsed}",
            parsed.host, parsed.port
        )
    })?
    .map_err(|e| {
        format!(
            "DNS resolution failed for '{}:{}': {e}",
            parsed.host, parsed.port
        )
    })?
    .collect();
    if !is_loopback_host {
        for addr in &addrs {
            if flm_config::ssrf::is_non_global_ip(&addr.ip()) {
                return Err(format!(
                    "SSRF protection blocked resolved non-global IP '{}' for '{}'",
                    addr.ip(),
                    parsed.host
                ));
            }
        }
    }
    let sock_addr = addrs.first().copied().ok_or_else(|| {
        format!(
            "DNS resolution returned no addresses for '{}:{}'",
            parsed.host, parsed.port
        )
    })?;

    let tool_name = crate::types::ToolName::new("sdk_remote_backend");
    let mut stream =
        crate::tools::http::client::connect_stream(sock_addr, &parsed, &tool_name, connect_timeout)
            .await
            .map_err(|e| format!("connection failed to '{target_url}': {e}"))?;

    let body_bytes = body_json.as_bytes();
    let mut http_req = format!(
        "POST {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: {}\r\nAccept: text/event-stream, application/json\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        parsed.path_and_query,
        host_hdr,
        crate::tools::http::client::AGENT_USER_AGENT,
        body_bytes.len()
    );
    for (k, v) in headers {
        if k.contains(['\r', '\n', ':', '\0']) || v.contains(['\r', '\n', '\0']) {
            return Err(format!(
                "invalid CR/LF/NUL character in request header '{k}'"
            ));
        }
        http_req.push_str(k);
        http_req.push_str(": ");
        http_req.push_str(v);
        http_req.push_str("\r\n");
    }
    http_req.push_str("\r\n");

    let upload_ttft_timeout =
        Duration::from_millis(compute_upload_and_ttft_timeout_ms(body_bytes.len()))
            .max(idle_timeout);
    tokio::time::timeout(upload_ttft_timeout, stream.write_all(http_req.as_bytes()))
        .await
        .map_err(|elapsed| {
            format!("timed out writing HTTP request headers to '{target_url}': {elapsed}")
        })?
        .map_err(|e| format!("failed writing HTTP request headers to '{target_url}': {e}"))?;
    tokio::time::timeout(upload_ttft_timeout, stream.write_all(body_bytes))
        .await
        .map_err(|elapsed| {
            format!("timed out writing HTTP request body to '{target_url}': {elapsed}")
        })?
        .map_err(|e| format!("failed writing HTTP request body to '{target_url}': {e}"))?;
    tokio::time::timeout(upload_ttft_timeout, stream.flush())
        .await
        .map_err(|elapsed| format!("timed out flushing HTTP request to '{target_url}': {elapsed}"))?
        .map_err(|e| format!("failed flushing HTTP request to '{target_url}': {e}"))?;

    let (status_code, _reason, resp_headers, leftover) = tokio::time::timeout(
        upload_ttft_timeout,
        crate::tools::http::client::read_headers(&mut stream),
    )
    .await
    .map_err(|elapsed| {
        format!("timed out waiting for HTTP response headers from '{target_url}': {elapsed}")
    })?
    .map_err(|e| format!("failed reading HTTP response headers from '{target_url}': {e}"))?;

    let is_chunked = resp_headers
        .get(crate::tools::http::client::HEADER_TRANSFER_ENCODING)
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let prefix_cursor = io::Cursor::new(leftover);
    let raw_reader = BufReader::new(prefix_cursor.chain(stream));
    let decoded_body = if is_chunked {
        DecodedHttpBody::Chunked(Rfc9112ChunkedDecoder::new(raw_reader))
    } else if let Some(content_len) = resp_headers
        .get(crate::tools::http::client::HEADER_CONTENT_LENGTH)
        .and_then(|v| match v.trim().parse::<u64>() {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(error = %err, "ignoring invalid Content-Length header");
                None
            }
        })
    {
        DecodedHttpBody::FixedLength(raw_reader.take(content_len))
    } else {
        DecodedHttpBody::UntilEof(raw_reader)
    };
    Ok((status_code, resp_headers, BufReader::new(decoded_body)))
}

#[cfg(not(target_arch = "wasm32"))]
async fn send_finish_event(tx: &mpsc::Sender<TokenEvent>) {
    if let Err(err) = tx.send(TokenEvent::Finish).await {
        tracing::trace!(error = %err, "SSE receiver closed before Finish");
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn run_remote_sse_request(
    spec: &RemoteModelSpec,
    req: &GenerateRequest,
    handoff_key: &str,
    tx: &mpsc::Sender<TokenEvent>,
    aborted: &AtomicBool,
) -> Result<(), String> {
    let api_key = spec.resolve_api_key();
    let effective_proto = spec
        .protocol
        .resolve(&spec.endpoint_url, api_key.as_deref());
    let (target_url, headers, body_json) =
        build_remote_request_payload(spec, effective_proto, api_key.as_deref(), req)?;
    let connect_timeout = Duration::from_millis(spec.connect_timeout_ms.max(100));
    let idle_timeout = Duration::from_millis(spec.idle_timeout_ms.max(500));

    let (status_code, resp_headers, mut buf_reader) = send_and_read_remote_http_response(
        &target_url,
        &headers,
        &body_json,
        connect_timeout,
        idle_timeout,
    )
    .await?;

    if !(200..300).contains(&status_code) {
        let mut err_buf = Vec::new();
        let mut bounded_err = (&mut buf_reader).take(MAX_ERROR_BODY_BYTES);
        match tokio::time::timeout(
            Duration::from_secs(ERROR_BODY_READ_TIMEOUT_SECS),
            bounded_err.read_to_end(&mut err_buf),
        )
        .await
        {
            Ok(Ok(_read_len)) => {}
            Ok(Err(io_err)) => {
                tracing::debug!(error = %io_err, "I/O error reading error response body");
            }
            Err(elapsed) => {
                tracing::trace!(error = %elapsed, "timed out reading error response body");
            }
        }
        let err_body = String::from_utf8_lossy(&err_buf);
        return Err(format!(
            "HTTP {status_code} from remote model endpoint '{target_url}': {}",
            err_body.trim()
        ));
    }

    let content_type = resp_headers
        .get(crate::tools::http::client::HEADER_CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(String::new);

    if content_type.contains("application/json") && !content_type.contains("event-stream") {
        let raw_bytes = read_full_http_body(&mut buf_reader, idle_timeout).await?;
        let text_body = String::from_utf8_lossy(&raw_bytes);
        let mut pending_calls = BTreeMap::new();
        let mut tracker = SdkStreamMetadataTracker::default();
        let json_outcome = emit_events_from_data_line_tracked(
            effective_proto,
            text_body.trim(),
            &mut pending_calls,
            &mut tracker,
            tx,
        )
        .await?;
        tracing::trace!(?json_outcome, "processed non-SSE JSON response body");
        crate::types::record_step_provider_meta(handoff_key, tracker.into_provider_meta());
        flush_accumulated_tool_calls(&mut pending_calls, tx).await;
        send_finish_event(tx).await;
        return Ok(());
    }

    consume_sse_event_stream(
        &mut buf_reader,
        idle_timeout,
        effective_proto,
        handoff_key,
        tx,
        aborted,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
async fn consume_sse_event_stream(
    buf_reader: &mut BoxedHttpBodyReader,
    idle_timeout: Duration,
    effective_proto: RemoteProtocol,
    handoff_key: &str,
    tx: &mpsc::Sender<TokenEvent>,
    aborted: &AtomicBool,
) -> Result<(), String> {
    let mut pending_tool_calls: BTreeMap<usize, AccumulatedToolCall> = BTreeMap::new();
    let mut tracker = SdkStreamMetadataTracker::default();
    let mut data_lines: Vec<String> = Vec::new();

    loop {
        if aborted.load(Ordering::SeqCst) {
            return Ok(());
        }
        let Some(line) = read_next_sse_line(buf_reader, idle_timeout).await? else {
            break;
        };
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if !data_lines.is_empty() {
                let joined = data_lines.join("\n");
                data_lines.clear();
                let outcome = emit_events_from_data_line_tracked(
                    effective_proto,
                    joined.trim(),
                    &mut pending_tool_calls,
                    &mut tracker,
                    tx,
                )
                .await?;
                if outcome == SseFrameOutcome::StreamFinished {
                    crate::types::record_step_provider_meta(
                        handoff_key,
                        tracker.into_provider_meta(),
                    );
                    flush_accumulated_tool_calls(&mut pending_tool_calls, tx).await;
                    send_finish_event(tx).await;
                    return Ok(());
                }
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("data:") {
            data_lines.push(rest.trim_start().to_owned());
        }
    }

    let had_unterminated_tail = !data_lines.is_empty();
    if had_unterminated_tail {
        tracing::debug!(
            discarded_lines = data_lines.len(),
            "discarding incomplete trailing SSE frame without blank-line boundary per WHATWG SSE §9.2.6"
        );
        data_lines.clear();
    }
    if !tracker.saw_completion_signal() {
        if !pending_tool_calls.is_empty() {
            pending_tool_calls.clear();
            return Err(
                "remote SSE stream terminated prematurely at EOF before completion marker ([DONE], message_stop, or finishReason); discarded incomplete buffered tool call(s)"
                    .to_owned(),
            );
        }
        if had_unterminated_tail || !tracker.saw_any_frame() {
            return Err(
                "remote SSE stream terminated prematurely at EOF before completion marker ([DONE], message_stop, or finishReason)"
                    .to_owned(),
            );
        }
    }
    crate::types::record_step_provider_meta(handoff_key, tracker.into_provider_meta());
    flush_accumulated_tool_calls(&mut pending_tool_calls, tx).await;
    send_finish_event(tx).await;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
async fn read_full_http_body<R: AsyncRead + Unpin>(
    reader: &mut R,
    idle_timeout: Duration,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut bounded = reader.take(MAX_HTTP_BODY_BYTES);
    tokio::time::timeout(idle_timeout, bounded.read_to_end(&mut out))
        .await
        .map_err(|elapsed| format!("timed out reading HTTP response body: {elapsed}"))?
        .map_err(|e| format!("failed reading HTTP response body: {e}"))?;
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
async fn read_next_sse_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    idle_timeout: Duration,
) -> Result<Option<String>, String> {
    let mut line = String::new();
    let n = tokio::time::timeout(idle_timeout, reader.read_line(&mut line))
        .await
        .map_err(|elapsed| {
            format!("SSE stream idle timeout ({idle_timeout:?}) exceeded: {elapsed}")
        })?
        .map_err(|e| format!("SSE stream read error: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    Ok(Some(line))
}
