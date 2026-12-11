//! IDE Selection & Diagnostics Bridge endpoints (`POST /v1/flm/ide/context`, `GET /v1/flm/ide/events` SSE) (`L131.B.1`).
//!
//! Synchronizes active file, cursor position, text selection range, and visible LSP diagnostics
//! from Zed, Neovim, `JetBrains`, and VS Code/Cursor extensions into the composer context and
//! broadcasts real-time SSE updates to connected CLI and Flutter sessions.

#![forbid(unsafe_code)]

use std::{
    convert::Infallible,
    fmt::Write as _,
    sync::{
        Arc, OnceLock, RwLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Router,
    extract::{Query, State},
    response::{
        IntoResponse, Json, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use futures::stream;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::api::llamacpp::infill::{
    BuiltInfillPrompt, InfillExtraChunk, InfillRequest, build_infill_prompt,
};

/// HTTP endpoint path for pushing or querying active IDE selection & diagnostics context.
pub const ROUTE_IDE_CONTEXT: &str = "/v1/flm/ide/context";
/// HTTP Server-Sent Events (SSE) endpoint path for live IDE context updates.
pub const ROUTE_IDE_EVENTS_SSE: &str = "/v1/flm/ide/events";

/// Severity of an IDE diagnostic entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IdeDiagnosticSeverity {
    /// Compiler or linter error.
    Error,
    /// Compiler or linter warning.
    Warning,
    /// Informational diagnostic.
    Information,
    /// Hint or code action suggestion.
    Hint,
}

/// Single LSP/IDE diagnostic visible in the active editor buffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeDiagnosticEntry {
    /// File path where the diagnostic is reported.
    pub file: String,
    /// 1-indexed line number.
    pub line: u32,
    /// 1-indexed column number.
    #[serde(default = "default_one")]
    pub column: u32,
    /// Diagnostic severity level.
    pub severity: IdeDiagnosticSeverity,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional diagnostic code (e.g. `"E0308"`).
    #[serde(default)]
    pub code: Option<String>,
    /// Optional diagnostic source (e.g. `"rust-analyzer"`).
    #[serde(default)]
    pub source: Option<String>,
}

const fn default_one() -> u32 {
    1
}

/// 1-indexed line and column range for an active editor selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeSelectionRange {
    /// 1-indexed starting line.
    pub start_line: u32,
    /// 1-indexed starting column.
    pub start_column: u32,
    /// 1-indexed ending line.
    pub end_line: u32,
    /// 1-indexed ending column.
    pub end_column: u32,
}

/// Payload sent to `POST /v1/flm/ide/context` by an IDE plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeContextUpdateRequest {
    /// Originating IDE name (`"zed"`, `"neovim"`, `"jetbrains"`, `"vscode"`).
    #[serde(default = "default_ide_name")]
    pub ide_name: String,
    /// Optional workspace root path.
    #[serde(default)]
    pub workspace_root: Option<String>,
    /// Active file path open in the editor.
    pub active_file: String,
    /// 1-indexed cursor line number.
    pub cursor_line: u32,
    /// Optional 1-indexed cursor column number.
    #[serde(default)]
    pub cursor_column: Option<u32>,
    /// Optional active selection range.
    #[serde(default)]
    pub selection_range: Option<IdeSelectionRange>,
    /// Optional selected text content.
    #[serde(default)]
    pub selected_text: Option<String>,
    /// Visible diagnostics in the active buffer.
    #[serde(default)]
    pub visible_diagnostics: Vec<IdeDiagnosticEntry>,
}

fn default_ide_name() -> String {
    "zed".to_owned()
}

/// Processed IDE context snapshot stored in [`IdeContextBridgeHub`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeContextSnapshot {
    /// Monotonically increasing update sequence number.
    pub seq: u64,
    /// Timestamp in milliseconds since `UNIX_EPOCH`.
    pub updated_at_epoch_ms: u64,
    /// Compact UI chip label (e.g. `"[Active IDE Selection: src/lib.rs:12-20]"`).
    pub chip_label: String,
    /// Structured `<active_ide_context>` Markdown/XML block for composer prompt injection.
    pub context_markdown: String,
    /// Original request payload.
    pub request: IdeContextUpdateRequest,
}

/// Event broadcast over `GET /v1/flm/ide/events` SSE whenever IDE context updates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeBridgeEvent {
    /// Monotonically increasing sequence number.
    pub seq: u64,
    /// Event kind (`"ide_context_updated"`).
    pub event_type: String,
    /// Originating IDE name.
    pub ide_name: String,
    /// Compact UI chip label.
    pub chip_label: String,
    /// Active editor file path.
    pub active_file: String,
    /// 1-indexed cursor line.
    pub cursor_line: u32,
    /// Number of visible diagnostics attached.
    pub diagnostics_count: usize,
    /// Structured `<active_ide_context>` prompt block.
    pub context_markdown: String,
}

/// Format the `[Active IDE Selection]` chip label for CLI and Flutter UI display.
#[must_use]
pub fn format_ide_selection_chip(req: &IdeContextUpdateRequest) -> String {
    let range_suffix = if let Some(range) = &req.selection_range {
        format!("{}:{}", range.start_line, range.end_line)
    } else {
        req.cursor_line.to_string()
    };
    if req.visible_diagnostics.is_empty() {
        format!(
            "[Active IDE Selection: {}:{}]",
            req.active_file, range_suffix
        )
    } else {
        format!(
            "[Active IDE Selection: {}:{} ({} diagnostics)]",
            req.active_file,
            range_suffix,
            req.visible_diagnostics.len()
        )
    }
}

fn escape_xml_attr(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn sanitize_ide_prompt_body(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Format the `<active_ide_context>` prompt injection block from an [`IdeContextUpdateRequest`].
#[must_use]
pub fn render_ide_context_prompt_block(req: &IdeContextUpdateRequest) -> String {
    let safe_ide = escape_xml_attr(&req.ide_name);
    let safe_file = escape_xml_attr(&req.active_file);
    let mut out = format!(
        "<active_ide_context ide=\"{safe_ide}\" file=\"{safe_file}\" cursor_line=\"{}\">\n",
        req.cursor_line
    );
    if let Some(range) = &req.selection_range {
        if let Err(err) = writeln!(
            out,
            "<selection start_line=\"{}\" start_col=\"{}\" end_line=\"{}\" end_col=\"{}\">",
            range.start_line, range.start_column, range.end_line, range.end_column
        ) {
            tracing::debug!(error = %err, "failed formatting IDE selection header");
        }
        if let Some(sel) = &req.selected_text {
            out.push_str(&sanitize_ide_prompt_body(sel.trim_end()));
            out.push('\n');
        }
        out.push_str("</selection>\n");
    } else if let Some(sel) = &req.selected_text
        && !sel.trim().is_empty()
    {
        out.push_str("<selection>\n");
        out.push_str(&sanitize_ide_prompt_body(sel.trim_end()));
        out.push_str("\n</selection>\n");
    }

    if !req.visible_diagnostics.is_empty() {
        out.push_str("<diagnostics>\n");
        for diag in &req.visible_diagnostics {
            let code_str = diag.code.as_deref().map_or_else(String::new, |c| {
                format!(" [{}]", sanitize_ide_prompt_body(c))
            });
            let safe_diag_file = sanitize_ide_prompt_body(&diag.file);
            let safe_diag_msg = sanitize_ide_prompt_body(&diag.message);
            if let Err(err) = writeln!(
                out,
                "- {:?}{code_str} at {safe_diag_file}:{}:{}: {safe_diag_msg}",
                diag.severity, diag.line, diag.column
            ) {
                tracing::debug!(error = %err, "failed formatting IDE diagnostic line");
            }
        }
        out.push_str("</diagnostics>\n");
    }
    out.push_str("</active_ide_context>");
    out
}

/// Convert an [`IdeContextUpdateRequest`] into an [`InfillExtraChunk`] for `/infill` repo context budgeting.
#[must_use]
pub fn ide_context_to_infill_extra(req: &IdeContextUpdateRequest) -> InfillExtraChunk {
    let mut text = String::new();
    if let Some(sel) = &req.selected_text
        && !sel.trim().is_empty()
    {
        text.push_str(sel.trim_end());
        text.push('\n');
    }
    for diag in &req.visible_diagnostics {
        if let Err(err) = writeln!(
            text,
            "// {:?} at line {}:{}: {}",
            diag.severity, diag.line, diag.column, diag.message
        ) {
            tracing::debug!(error = %err, "failed formatting IDE infill diagnostic");
        }
    }
    if text.is_empty() {
        text = format!("// cursor at line {}\n", req.cursor_line);
    }
    InfillExtraChunk {
        filename: req.active_file.clone(),
        text,
    }
}

/// Assemble a Fill-in-the-Middle prompt enriched with the active IDE buffer context and `FimTokens`.
#[must_use]
pub fn build_ide_fim_prompt(
    req: &IdeContextUpdateRequest,
    input_prefix: &str,
    input_suffix: &str,
    model_name: &str,
    context_budget_tokens: usize,
) -> BuiltInfillPrompt {
    let extra_chunk = ide_context_to_infill_extra(req);
    let infill_req = InfillRequest {
        input_prefix: input_prefix.to_owned(),
        input_suffix: input_suffix.to_owned(),
        input_extra: vec![extra_chunk],
        repo_name: req.workspace_root.clone(),
        model: Some(model_name.to_owned()),
        max_context_tokens: Some(context_budget_tokens),
        ..InfillRequest::default()
    };
    build_infill_prompt(&infill_req, model_name, context_budget_tokens, |segment| {
        segment.len().div_ceil(4).max(1)
    })
}

/// Shared state hub managing live IDE selection context and broadcasting SSE updates.
#[derive(Debug)]
pub struct IdeContextBridgeHub {
    seq: AtomicU64,
    latest: RwLock<Option<IdeContextSnapshot>>,
    tx: broadcast::Sender<IdeBridgeEvent>,
}

impl Default for IdeContextBridgeHub {
    fn default() -> Self {
        Self::new()
    }
}

impl IdeContextBridgeHub {
    /// Create a new [`IdeContextBridgeHub`] with a broadcast ring buffer of 64 events.
    #[must_use]
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(64);
        Self {
            seq: AtomicU64::new(0),
            latest: RwLock::new(None),
            tx,
        }
    }

    /// Update the active IDE context, store the snapshot, and broadcast an [`IdeBridgeEvent`].
    #[must_use]
    pub fn publish_context(&self, req: IdeContextUpdateRequest) -> IdeContextSnapshot {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let updated_at_epoch_ms = match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => match u64::try_from(d.as_millis()) {
                Ok(ms) => ms,
                Err(err) => {
                    tracing::warn!(error = %err, "epoch millis exceeds u64 limit");
                    0
                }
            },
            Err(err) => {
                tracing::warn!(error = %err, "system clock is before unix epoch");
                0
            }
        };
        let chip_label = format_ide_selection_chip(&req);
        let context_markdown = render_ide_context_prompt_block(&req);
        let fim_preview = build_ide_fim_prompt(&req, "", "", &req.ide_name, 512);
        tracing::debug!(
            file = %req.active_file,
            fim_pre = %fim_preview.fim_tokens.pre,
            extra_chunks = fim_preview.included_extra_chunks,
            "Prepared IDE context FIM extra chunk"
        );

        let event = IdeBridgeEvent {
            seq,
            event_type: "ide_context_updated".to_owned(),
            ide_name: req.ide_name.clone(),
            chip_label: chip_label.clone(),
            active_file: req.active_file.clone(),
            cursor_line: req.cursor_line,
            diagnostics_count: req.visible_diagnostics.len(),
            context_markdown: context_markdown.clone(),
        };

        let snapshot = IdeContextSnapshot {
            seq,
            updated_at_epoch_ms,
            chip_label,
            context_markdown,
            request: req,
        };

        match self.latest.write() {
            Ok(mut guard) => {
                *guard = Some(snapshot.clone());
            }
            Err(poisoned) => {
                tracing::warn!("IdeContextBridgeHub write lock poisoned: {poisoned}");
                let mut guard = poisoned.into_inner();
                *guard = Some(snapshot.clone());
            }
        }

        if let Err(err) = self.tx.send(event) {
            tracing::debug!("No active SSE subscribers for IdeBridgeEvent: {err}");
        }

        snapshot
    }

    /// Retrieve the most recently published [`IdeContextSnapshot`], if any.
    #[must_use]
    pub fn latest_snapshot(&self) -> Option<IdeContextSnapshot> {
        match self.latest.read() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => {
                tracing::warn!("IdeContextBridgeHub read lock poisoned: {poisoned}");
                poisoned.into_inner().clone()
            }
        }
    }

    /// Convert the latest published [`IdeContextSnapshot`] into an [`InfillExtraChunk`] if available.
    #[must_use]
    pub fn latest_infill_extra_chunk(&self) -> Option<InfillExtraChunk> {
        self.latest_snapshot()
            .map(|snap| ide_context_to_infill_extra(&snap.request))
    }

    /// Subscribe to live [`IdeBridgeEvent`] broadcasts.
    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<IdeBridgeEvent> {
        self.tx.subscribe()
    }
}

/// Global singleton [`IdeContextBridgeHub`] shared by `flm acp` and standalone single-user callers.
#[must_use]
pub fn global_ide_context_hub() -> &'static Arc<IdeContextBridgeHub> {
    static HUB: OnceLock<Arc<IdeContextBridgeHub>> = OnceLock::new();
    HUB.get_or_init(|| Arc::new(IdeContextBridgeHub::new()))
}

const DEFAULT_LOOPBACK_IDE_TENANT: &str = "__loopback__";

type ScopedIdeHubMap = std::collections::HashMap<(u64, String), Arc<IdeContextBridgeHub>>;

static SCOPED_IDE_HUBS: std::sync::LazyLock<std::sync::Mutex<ScopedIdeHubMap>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(ScopedIdeHubMap::new()));

pub(crate) fn remove_ide_hubs_for_state_id(state_id: u64) {
    SCOPED_IDE_HUBS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .retain(|(sid, _), _| *sid != state_id);
}

/// Resolve the tenant-isolated [`IdeContextBridgeHub`] for `(state, client)` (`SEC-19`).
#[must_use]
pub fn ide_context_hub_for_request(
    state: &crate::state::AppState,
    client: Option<&crate::auth_keys::AuthenticatedClient>,
) -> Arc<IdeContextBridgeHub> {
    let tenant_key = match client {
        Some(authed) => match state.key_ring() {
            Ok(ring) => ring
                .find_by_client(authed)
                .map_or_else(|| authed.name().to_owned(), |named| named.name.clone()),
            Err(err) => {
                tracing::debug!(error = %err, "key_ring lookup unavailable in ide_context_hub_for_request");
                authed.name().to_owned()
            }
        },
        None => DEFAULT_LOOPBACK_IDE_TENANT.to_owned(),
    };
    let mut guard = SCOPED_IDE_HUBS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(
        guard
            .entry((state.state_id(), tenant_key))
            .or_insert_with(|| Arc::new(IdeContextBridgeHub::new())),
    )
}

/// Query parameters for `GET /v1/flm/ide/events`.
#[derive(Debug, Default, Deserialize)]
pub struct IdeEventsQuery {
    /// Maximum number of SSE events to emit before closing the stream (useful for bounded clients/tests).
    #[serde(default)]
    pub max_events: Option<usize>,
    /// When `"false"` or `"0"`, returns a single JSON snapshot instead of SSE.
    #[serde(default)]
    pub stream: Option<String>,
}

/// Handle `POST /v1/flm/ide/context` requests.
pub async fn handle_post_ide_context(
    State(hub): State<Arc<IdeContextBridgeHub>>,
    Json(req): Json<IdeContextUpdateRequest>,
) -> Json<IdeContextSnapshot> {
    let snapshot = hub.publish_context(req);
    Json(snapshot)
}

/// Handle `GET /v1/flm/ide/context` requests.
pub async fn handle_get_ide_context(
    State(hub): State<Arc<IdeContextBridgeHub>>,
) -> Json<Option<IdeContextSnapshot>> {
    Json(hub.latest_snapshot())
}

/// Handle `GET /v1/flm/ide/events` Server-Sent Events stream requests.
pub async fn handle_get_ide_events_sse(
    State(hub): State<Arc<IdeContextBridgeHub>>,
    Query(query): Query<IdeEventsQuery>,
) -> Response {
    if query
        .stream
        .as_deref()
        .is_some_and(|s| matches!(s.trim(), "false" | "0"))
    {
        return Json(hub.latest_snapshot()).into_response();
    }

    let max_events = query.max_events;
    let initial_event = hub.latest_snapshot().map(|snap| IdeBridgeEvent {
        seq: snap.seq,
        event_type: "ide_context_snapshot".to_owned(),
        ide_name: snap.request.ide_name,
        chip_label: snap.chip_label,
        active_file: snap.request.active_file,
        cursor_line: snap.request.cursor_line,
        diagnostics_count: snap.request.visible_diagnostics.len(),
        context_markdown: snap.context_markdown,
    });
    let rx = hub.subscribe();

    let sse_stream = stream::unfold(
        (0usize, initial_event, rx),
        move |(emitted, mut pending_initial, mut receiver)| async move {
            if let Some(limit) = max_events
                && emitted >= limit
            {
                return None;
            }
            if let Some(first) = pending_initial.take() {
                let payload = serde_json::to_string(&first).unwrap_or_else(|e| {
                    tracing::warn!("Failed serializing IdeBridgeEvent: {e}");
                    "{}".to_owned()
                });
                let ev = Event::default().event("ide_context").data(payload);
                return Some((Ok::<Event, Infallible>(ev), (emitted + 1, None, receiver)));
            }
            match receiver.recv().await {
                Ok(event) => {
                    let payload = serde_json::to_string(&event).unwrap_or_else(|e| {
                        tracing::warn!("Failed serializing IdeBridgeEvent: {e}");
                        "{}".to_owned()
                    });
                    let ev = Event::default().event("ide_context").data(payload);
                    Some((Ok::<Event, Infallible>(ev), (emitted + 1, None, receiver)))
                }
                Err(broadcast::error::RecvError::Lagged(skipped)) => {
                    tracing::debug!("IDE SSE subscriber lagged by {skipped} events");
                    None
                }
                Err(broadcast::error::RecvError::Closed) => None,
            }
        },
    );

    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Build an [`axum::Router`] serving `POST /v1/flm/ide/context`, `GET /v1/flm/ide/context`,
/// and `GET /v1/flm/ide/events` (SSE) backed by `hub`.
pub fn ide_context_router_with_hub(hub: Arc<IdeContextBridgeHub>) -> Router {
    Router::new()
        .route(
            ROUTE_IDE_CONTEXT,
            post(handle_post_ide_context).get(handle_get_ide_context),
        )
        .route(ROUTE_IDE_EVENTS_SSE, get(handle_get_ide_events_sse))
        .with_state(hub)
}

/// Build an [`axum::Router`] serving the IDE context & SSE bridge endpoints backed by [`global_ide_context_hub`].
pub fn ide_context_router<S: Clone + Send + Sync + 'static>() -> Router<S> {
    Router::new()
        .route(
            ROUTE_IDE_CONTEXT,
            post(handle_post_ide_context).get(handle_get_ide_context),
        )
        .route(ROUTE_IDE_EVENTS_SSE, get(handle_get_ide_events_sse))
        .with_state(Arc::clone(global_ide_context_hub()))
}

async fn handle_post_ide_context_scoped(
    State(state): State<Arc<crate::state::AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(req): Json<IdeContextUpdateRequest>,
) -> Json<IdeContextSnapshot> {
    let hub = ide_context_hub_for_request(&state, client.as_ref().map(|axum::Extension(c)| c));
    Json(hub.publish_context(req))
}

async fn handle_get_ide_context_scoped(
    State(state): State<Arc<crate::state::AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
) -> Json<Option<IdeContextSnapshot>> {
    let hub = ide_context_hub_for_request(&state, client.as_ref().map(|axum::Extension(c)| c));
    Json(hub.latest_snapshot())
}

async fn handle_get_ide_events_sse_scoped(
    State(state): State<Arc<crate::state::AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Query(query): Query<IdeEventsQuery>,
) -> Response {
    let hub = ide_context_hub_for_request(&state, client.as_ref().map(|axum::Extension(c)| c));
    handle_get_ide_events_sse(State(hub), Query(query)).await
}

/// Build an [`axum::Router`] isolating IDE context snapshots and SSE broadcasts per `(AppState, AuthenticatedClient)` (`SEC-19`).
pub fn state_scoped_ide_context_router() -> Router<Arc<crate::state::AppState>> {
    Router::new()
        .route(
            ROUTE_IDE_CONTEXT,
            post(handle_post_ide_context_scoped).get(handle_get_ide_context_scoped),
        )
        .route(ROUTE_IDE_EVENTS_SSE, get(handle_get_ide_events_sse_scoped))
}
