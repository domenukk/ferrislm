//! Pure-Rust LSP JSON-RPC 2.0 wire types, `Content-Length` framing, and file URI helpers.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt};

/// JSON-RPC protocol version identifier (`"2.0"`).
pub const JSONRPC_VERSION: &str = "2.0";
/// Standard LSP framing header name (`"Content-Length"`).
pub const HEADER_CONTENT_LENGTH: &str = "Content-Length";
/// CRLF separator between LSP framing headers and the JSON body.
pub const HEADER_TERMINATOR: &str = "\r\n\r\n";
/// Header key/value delimiter (`':'`).
pub const HEADER_SEPARATOR: char = ':';
/// Hard maximum size in bytes for a single LSP JSON-RPC frame (`8 MiB`).
pub const MAX_LSP_FRAME_BYTES: usize = 8 * 1024 * 1024;
/// Maximum byte length of a single LSP header line (`8 KiB`).
pub const MAX_LSP_HEADER_LINE_BYTES: usize = 8 * 1024;
/// Maximum number of header lines accepted for a single LSP frame.
pub const MAX_LSP_HEADER_COUNT: usize = 32;
/// URI scheme prefix for local files (`"file://"`).
pub const FILE_URI_SCHEME: &str = "file://";
/// Client identifier reported in LSP `initialize` requests.
pub const LSP_CLIENT_NAME: &str = "ferrislm";
/// Client version reported in LSP `initialize` requests.
pub const LSP_CLIENT_VERSION: &str = env!("CARGO_PKG_VERSION");

const FILE_URI_LOCALHOST_AUTHORITY: &str = "localhost/";
const MARKUP_KIND_MARKDOWN: &str = "markdown";
const MARKUP_KIND_PLAINTEXT: &str = "plaintext";
const UPPER_HEX_BYTES: [u8; 16] = *b"0123456789ABCDEF";
const HEX_NIBBLE_MASK: u8 = 0x0F;
const HEX_HIGH_SHIFT: u8 = 4;
const HEX_LETTER_BASE: u8 = 10;
const WINDOWS_DRIVE_URI_MIN_LEN: usize = 3;
#[cfg(not(target_arch = "wasm32"))]
const INITIAL_HEADER_LINE_CAPACITY: usize = 128;

/// Error returned while encoding, reading, or parsing LSP frames.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LspFrameError {
    /// Failed to serialize an outbound JSON-RPC payload.
    #[error("failed to serialize LSP JSON-RPC frame: {0}")]
    Serialize(String),
    /// Underlying async stream I/O error.
    #[error("LSP stream I/O error: {0}")]
    Io(String),
    /// Stream reached EOF before a complete frame arrived.
    #[error("LSP stream closed (EOF)")]
    Eof,
    /// Frame header block omitted `Content-Length`.
    #[error("LSP frame header missing Content-Length")]
    MissingContentLength,
    /// Malformed or excessive framing header.
    #[error("invalid LSP frame header: {0}")]
    InvalidHeader(String),
    /// Declared or encoded frame length exceeded [`MAX_LSP_FRAME_BYTES`].
    #[error("LSP frame size {0} bytes exceeds maximum allowed {1} bytes")]
    FrameTooLarge(usize, usize),
    /// Frame JSON payload was malformed or unsupported.
    #[error("invalid LSP frame payload: {0}")]
    InvalidPayload(String),
}

/// Encodes `payload` as a `Content-Length: N\r\n\r\n<json>` LSP wire frame.
///
/// # Errors
/// Returns [`LspFrameError::Serialize`] on JSON failure or [`LspFrameError::FrameTooLarge`]
/// if the serialized body exceeds [`MAX_LSP_FRAME_BYTES`].
pub fn encode_lsp_frame<T: Serialize>(payload: &T) -> Result<Vec<u8>, LspFrameError> {
    let body = serde_json::to_vec(payload).map_err(|e| LspFrameError::Serialize(e.to_string()))?;
    if body.len() > MAX_LSP_FRAME_BYTES {
        return Err(LspFrameError::FrameTooLarge(
            body.len(),
            MAX_LSP_FRAME_BYTES,
        ));
    }
    let header = format!("{HEADER_CONTENT_LENGTH}: {}{HEADER_TERMINATOR}", body.len());
    let mut frame = Vec::with_capacity(header.len().saturating_add(body.len()));
    frame.extend_from_slice(header.as_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
}

/// Reads one `Content-Length`-framed LSP JSON body from an async buffered reader.
///
/// # Errors
/// Returns [`LspFrameError`] on EOF, I/O errors, invalid/missing headers, or oversized frames.
#[cfg(not(target_arch = "wasm32"))]
pub async fn read_lsp_frame<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Vec<u8>, LspFrameError> {
    let mut line_buf = Vec::with_capacity(INITIAL_HEADER_LINE_CAPACITY);
    let mut content_length: Option<usize> = None;
    let mut headers = 0usize;
    loop {
        line_buf.clear();
        loop {
            let avail = reader
                .fill_buf()
                .await
                .map_err(|e| LspFrameError::Io(e.to_string()))?;
            if avail.is_empty() {
                break;
            }
            let nl = avail.iter().position(|&b| b == b'\n');
            let take = nl.map_or(avail.len(), |idx| idx + 1);
            if line_buf.len().saturating_add(take) > MAX_LSP_HEADER_LINE_BYTES {
                return Err(LspFrameError::InvalidHeader(format!(
                    "header line exceeded {MAX_LSP_HEADER_LINE_BYTES} bytes"
                )));
            }
            if let Some(chunk) = avail.get(..take) {
                line_buf.extend_from_slice(chunk);
            }
            reader.consume(take);
            if nl.is_some() {
                break;
            }
        }
        if line_buf.is_empty() {
            return Err(LspFrameError::Eof);
        }
        let line = std::str::from_utf8(&line_buf)
            .map_err(|e| LspFrameError::InvalidHeader(e.to_string()))?
            .trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            break;
        }
        headers = headers.saturating_add(1);
        if headers > MAX_LSP_HEADER_COUNT {
            return Err(LspFrameError::InvalidHeader(format!(
                "exceeded {MAX_LSP_HEADER_COUNT} header lines"
            )));
        }
        let Some((name, value)) = line.split_once(HEADER_SEPARATOR) else {
            return Err(LspFrameError::InvalidHeader(format!(
                "malformed header '{line}'"
            )));
        };
        if name.trim().eq_ignore_ascii_case(HEADER_CONTENT_LENGTH) {
            content_length = Some(value.trim().parse::<usize>().map_err(|e| {
                LspFrameError::InvalidHeader(format!("invalid {HEADER_CONTENT_LENGTH}: {e}"))
            })?);
        }
    }
    let Some(length) = content_length else {
        return Err(LspFrameError::MissingContentLength);
    };
    if length > MAX_LSP_FRAME_BYTES {
        return Err(LspFrameError::FrameTooLarge(length, MAX_LSP_FRAME_BYTES));
    }
    let mut body = vec![0_u8; length];
    reader.read_exact(&mut body).await.map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            LspFrameError::Eof
        } else {
            LspFrameError::Io(e.to_string())
        }
    })?;
    Ok(body)
}

/// JSON-RPC 2.0 request identifier (integer or string).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JsonRpcId {
    /// Signed integer request identifier.
    Number(i64),
    /// String request identifier.
    Text(String),
}
/// Typed outbound JSON-RPC 2.0 request envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcRequest<P> {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// Monotonic client request identifier.
    pub id: i64,
    /// LSP RPC method name.
    pub method: String,
    /// Optional strongly-typed request parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<P>,
}
impl<P> JsonRpcRequest<P> {
    /// Builds a JSON-RPC 2.0 request for `method` with `params`.
    #[must_use]
    pub fn new(id: i64, method: impl Into<String>, params: Option<P>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            method: method.into(),
            params,
        }
    }
}
/// Typed outbound JSON-RPC 2.0 notification envelope (no `id`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcNotification<P> {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// LSP notification method name.
    pub method: String,
    /// Optional strongly-typed notification parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<P>,
}
impl<P> JsonRpcNotification<P> {
    /// Builds a JSON-RPC 2.0 notification for `method` with `params`.
    #[must_use]
    pub fn new(method: impl Into<String>, params: Option<P>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            method: method.into(),
            params,
        }
    }
}
/// JSON-RPC 2.0 error object returned in an error response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcError {
    /// Numeric JSON-RPC or LSP error code.
    pub code: i64,
    /// Human-readable error message.
    pub message: String,
    /// Optional structured error payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}
pub(crate) fn deserialize_present_value<'de, D>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    serde_json::Value::deserialize(deserializer).map(Some)
}
/// JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    /// JSON-RPC version (`"2.0"`).
    pub jsonrpc: String,
    /// Echoed request identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<JsonRpcId>,
    /// Successful JSON result (preserves `"result": null` as `Some(Value::Null)`).
    #[serde(
        default,
        deserialize_with = "deserialize_present_value",
        skip_serializing_if = "Option::is_none"
    )]
    pub result: Option<serde_json::Value>,
    /// Error object when the request failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}
/// 0-based LSP source position (`line`, `character`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LspPosition {
    /// 0-based line index.
    pub line: u32,
    /// 0-based UTF-16 code unit offset.
    pub character: u32,
}
/// Half-open LSP source range (`start..end`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LspRange {
    /// Inclusive start position.
    pub start: LspPosition,
    /// Exclusive end position.
    pub end: LspPosition,
}
/// LSP `Location` (`uri` + `range`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspLocation {
    /// Document `file://` URI.
    pub uri: String,
    /// Source range within `uri`.
    pub range: LspRange,
}
/// LSP `LocationLink` returned by `textDocument/definition`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspLocationLink {
    /// Optional origin symbol span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_selection_range: Option<LspRange>,
    /// Target document `file://` URI.
    pub target_uri: String,
    /// Full range of the target definition.
    pub target_range: LspRange,
    /// Target identifier selection range.
    pub target_selection_range: LspRange,
}
/// LSP `TextDocumentIdentifier` carrying a document URI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspTextDocumentIdentifier {
    /// Document `file://` URI.
    pub uri: String,
}
/// LSP `TextDocumentItem` sent in `textDocument/didOpen`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspVersionedTextDocumentItem {
    /// Document `file://` URI.
    pub uri: String,
    /// LSP language identifier (e.g. `"rust"`, `"python"`).
    pub language_id: String,
    /// Monotonic document version number.
    pub version: i32,
    /// Full UTF-8 text content.
    pub text: String,
}
/// Parameters for position-based requests (`definition`, `hover`, `prepareCallHierarchy`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspTextDocumentPositionParams {
    /// Target text document identifier.
    pub text_document: LspTextDocumentIdentifier,
    /// 0-based cursor position.
    pub position: LspPosition,
}
/// Context flags for `textDocument/references`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspReferenceContext {
    /// Whether the symbol declaration is included in results.
    pub include_declaration: bool,
}
/// Parameters for `textDocument/references`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspReferenceParams {
    /// Target text document identifier.
    pub text_document: LspTextDocumentIdentifier,
    /// 0-based cursor position.
    pub position: LspPosition,
    /// Reference query context.
    pub context: LspReferenceContext,
}
/// LSP `MarkupContent` (`markdown` or `plaintext`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspMarkupContent {
    /// Markup kind (`"markdown"` or `"plaintext"`).
    pub kind: String,
    /// Rendered hover body text.
    pub value: String,
}
/// Legacy LSP `MarkedString` variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LspMarkedString {
    /// Raw Markdown string.
    Plain(String),
    /// Language-fenced code block.
    LanguageString {
        /// Syntax language identifier.
        language: String,
        /// Code snippet text.
        value: String,
    },
}
/// Union of LSP `Hover.contents` payload shapes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LspHoverContents {
    /// Standard LSP 3.x `MarkupContent`.
    Markup(LspMarkupContent),
    /// Array of legacy `MarkedString` blocks.
    Array(Vec<LspMarkedString>),
    /// Single legacy `MarkedString` block.
    Scalar(LspMarkedString),
}
/// LSP `Hover` result returned by `textDocument/hover`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspHoverResult {
    /// Structured hover contents.
    pub contents: LspHoverContents,
    /// Optional highlighted source range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<LspRange>,
}
/// Hierarchical LSP `DocumentSymbol` returned by `textDocument/documentSymbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspDocumentSymbol {
    /// Symbol name.
    pub name: String,
    /// Optional signature or detail text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Numeric LSP `SymbolKind`.
    pub kind: u32,
    /// Full enclosing symbol range.
    pub range: LspRange,
    /// Identifier range inside `range`.
    pub selection_range: LspRange,
    /// Nested child symbols.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<Self>,
}
/// Flat LSP `SymbolInformation` returned by `workspace/symbol` or legacy `documentSymbol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspSymbolInformation {
    /// Symbol name.
    pub name: String,
    /// Numeric LSP `SymbolKind`.
    pub kind: u32,
    /// Location of the symbol definition.
    pub location: LspLocation,
    /// Optional enclosing container name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub container_name: Option<String>,
}
/// LSP `CallHierarchyItem` returned by `textDocument/prepareCallHierarchy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspCallHierarchyItem {
    /// Symbol name.
    pub name: String,
    /// Numeric LSP `SymbolKind`.
    pub kind: u32,
    /// Optional signature or detail text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Document `file://` URI.
    pub uri: String,
    /// Full symbol range.
    pub range: LspRange,
    /// Identifier selection range.
    pub selection_range: LspRange,
    /// Opaque server data round-tripped into incoming/outgoing call queries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}
/// Incoming caller entry returned by `callHierarchy/incomingCalls`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspCallHierarchyIncomingCall {
    /// Caller symbol item.
    pub from: LspCallHierarchyItem,
    /// Call-site ranges inside `from`.
    #[serde(default)]
    pub from_ranges: Vec<LspRange>,
}
/// Outgoing callee entry returned by `callHierarchy/outgoingCalls`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspCallHierarchyOutgoingCall {
    /// Callee symbol item.
    pub to: LspCallHierarchyItem,
    /// Call-site ranges inside the origin item.
    #[serde(default)]
    pub from_ranges: Vec<LspRange>,
}
/// Diagnostic code union (`integer | string`) per LSP 3.17.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LspDiagnosticCode {
    /// Integer diagnostic code.
    Integer(i64),
    /// String diagnostic code (e.g. `"E0308"`).
    String(String),
}
/// Single diagnostic reported by an LSP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspDiagnostic {
    /// Source range covered by the diagnostic.
    pub range: LspRange,
    /// Optional numeric severity (`1`..=`4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub severity: Option<u32>,
    /// Optional diagnostic code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<LspDiagnosticCode>,
    /// Optional analyzer source label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Human-readable diagnostic message.
    pub message: String,
}
/// Payload of a `textDocument/publishDiagnostics` server notification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspPublishDiagnosticsParams {
    /// Document `file://` URI.
    pub uri: String,
    /// Optional document version associated with the diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<i32>,
    /// Diagnostics currently active for `uri`.
    #[serde(default)]
    pub diagnostics: Vec<LspDiagnostic>,
}
/// Workspace folder descriptor sent during `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspWorkspaceFolder {
    /// Folder `file://` URI.
    pub uri: String,
    /// Human-readable folder name.
    pub name: String,
}
/// Client identification metadata sent during `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspClientInfo {
    /// Client product name.
    pub name: String,
    /// Client semantic version.
    pub version: String,
}

macro_rules! lsp_bool_cap {
    ($($name:ident => $field:ident),* $(,)?) => {
        $(
            #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct $name {
                $field: bool,
            }
        )*
    };
}
lsp_bool_cap!(
    WorkspaceCaps => workspace_folders,
    LinkCap => link_support,
    SymbolCap => hierarchical_document_symbol_support,
    DynRegCap => dynamic_registration,
    PubDiagCap => related_information,
);
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct HoverCap {
    content_format: Vec<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TextDocCaps {
    hover: HoverCap,
    definition: LinkCap,
    document_symbol: SymbolCap,
    call_hierarchy: DynRegCap,
    publish_diagnostics: PubDiagCap,
}
/// Root LSP client capabilities advertised during `initialize`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspClientCapabilities {
    workspace: WorkspaceCaps,
    text_document: TextDocCaps,
}
impl Default for LspClientCapabilities {
    fn default() -> Self {
        let formats = vec![
            MARKUP_KIND_MARKDOWN.to_owned(),
            MARKUP_KIND_PLAINTEXT.to_owned(),
        ];
        Self {
            workspace: WorkspaceCaps {
                workspace_folders: true,
            },
            text_document: TextDocCaps {
                hover: HoverCap {
                    content_format: formats,
                },
                definition: LinkCap { link_support: true },
                document_symbol: SymbolCap {
                    hierarchical_document_symbol_support: true,
                },
                call_hierarchy: DynRegCap::default(),
                publish_diagnostics: PubDiagCap::default(),
            },
        }
    }
}
/// Parameters for the LSP `initialize` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspInitializeParams {
    /// Client OS process ID.
    pub process_id: Option<u32>,
    /// Client name and version.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub client_info: Option<LspClientInfo>,
    /// Root workspace `file://` URI.
    pub root_uri: Option<String>,
    /// Advertised client capabilities.
    pub capabilities: LspClientCapabilities,
    /// Optional server-specific `initializationOptions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initialization_options: Option<serde_json::Value>,
    /// Workspace folders exposed to the language server.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub workspace_folders: Vec<LspWorkspaceFolder>,
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + HEX_LETTER_BASE),
        b'A'..=b'F' => Some(byte - b'A' + HEX_LETTER_BASE),
        _ => None,
    }
}

/// Converts a filesystem path into a percent-encoded RFC 8089 `file://` URI.
#[must_use]
pub fn path_to_file_uri(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let mut uri = String::with_capacity(FILE_URI_SCHEME.len().saturating_add(raw.len()));
    uri.push_str(FILE_URI_SCHEME);
    if !raw.starts_with('/') {
        uri.push('/');
    }
    for &b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/' | b':') {
            uri.push(char::from(b));
        } else {
            uri.push('%');
            let hi = usize::from((b >> HEX_HIGH_SHIFT) & HEX_NIBBLE_MASK);
            let lo = usize::from(b & HEX_NIBBLE_MASK);
            if let (Some(&h), Some(&l)) = (UPPER_HEX_BYTES.get(hi), UPPER_HEX_BYTES.get(lo)) {
                uri.push(char::from(h));
                uri.push(char::from(l));
            }
        }
    }
    uri
}

/// Converts a `file://` URI into a forward-slash workspace-relative path when inside `workspace_root`.
#[must_use]
pub fn file_uri_to_relative_path(uri: &str, workspace_root: &Path) -> String {
    let stripped = match uri.get(..FILE_URI_SCHEME.len()) {
        Some(p) if p.eq_ignore_ascii_case(FILE_URI_SCHEME) => {
            match uri.get(FILE_URI_SCHEME.len()..) {
                Some(rest) => rest,
                None => uri,
            }
        }
        _ => uri,
    };
    let raw = stripped
        .strip_prefix(FILE_URI_LOCALHOST_AUTHORITY)
        .map_or_else(|| stripped.to_owned(), |r| format!("/{r}"));
    let mut out = Vec::with_capacity(raw.len());
    let mut bytes = raw.as_bytes();
    while let Some((&b, rest)) = bytes.split_first() {
        if b == b'%'
            && let (Some(&h1), Some(&h2)) = (rest.first(), rest.get(1))
            && let (Some(hi), Some(lo)) = (hex_nibble(h1), hex_nibble(h2))
        {
            out.push((hi << HEX_HIGH_SHIFT) | lo);
            match rest.get(2..) {
                Some(tail) => bytes = tail,
                None => break,
            }
            continue;
        }
        out.push(b);
        bytes = rest;
    }
    let mut decoded = String::from_utf8_lossy(&out).into_owned();
    let db = decoded.as_bytes();
    if db.len() >= WINDOWS_DRIVE_URI_MIN_LEN
        && db.first() == Some(&b'/')
        && db.get(1).is_some_and(u8::is_ascii_alphabetic)
        && db.get(2) == Some(&b':')
        && let Some(trimmed) = decoded.get(1..)
    {
        decoded = trimmed.to_owned();
    }
    let path = PathBuf::from(&decoded);
    let strip = |root: &Path| match path.strip_prefix(root) {
        Ok(rel) => Some(rel.to_string_lossy().replace('\\', "/")),
        Err(err) => {
            tracing::trace!(error = %err, "URI path outside root prefix");
            None
        }
    };
    if let Some(rel) = strip(workspace_root) {
        return rel;
    }
    match flm_config::security::canonicalize_clean(workspace_root) {
        Ok(canon) => {
            if let Some(rel) = strip(&canon) {
                return rel;
            }
        }
        Err(err) => tracing::trace!(error = %err, "workspace_root canonicalization unavailable"),
    }
    decoded.replace('\\', "/")
}
