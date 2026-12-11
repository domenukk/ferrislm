//! Strongly typed JSON-RPC 2.0 envelopes and MCP payloads spoken by the client transports.
//!
//! Only the opaque `arguments`, `inputSchema`, and `structuredContent` payloads remain untyped
//! [`serde_json::Value`]s; everything else is a named struct or enum.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::mcp::error::McpError;

/// JSON-RPC protocol version string.
pub const JSONRPC_VERSION: &str = "2.0";

/// MCP protocol version this client requests in `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";

/// MCP protocol versions this client accepts in the server's `initialize` reply.
pub const MCP_ACCEPTED_PROTOCOL_VERSIONS: [&str; 3] = ["2025-06-18", "2025-03-26", "2024-11-05"];

/// `clientInfo.name` sent during the handshake.
pub const MCP_CLIENT_NAME: &str = "ferrislm";

/// `clientInfo.version` sent during the handshake.
pub const MCP_CLIENT_VERSION: &str = env!("CARGO_PKG_VERSION");

/// JSON-RPC method `initialize`.
pub const METHOD_INITIALIZE: &str = "initialize";
/// JSON-RPC notification `notifications/initialized`.
pub const METHOD_INITIALIZED: &str = "notifications/initialized";
/// JSON-RPC method `ping`.
pub const METHOD_PING: &str = "ping";
/// JSON-RPC method `tools/list`.
pub const METHOD_TOOLS_LIST: &str = "tools/list";
/// JSON-RPC method `tools/call`.
pub const METHOD_TOOLS_CALL: &str = "tools/call";

/// JSON-RPC error code: invalid JSON was received.
pub const JSONRPC_PARSE_ERROR: i64 = -32700;
/// JSON-RPC error code: the JSON is not a valid request object.
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
/// JSON-RPC error code: the method does not exist.
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
/// JSON-RPC error code: invalid method parameters.
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;
/// JSON-RPC error code: internal JSON-RPC error.
pub const JSONRPC_INTERNAL_ERROR: i64 = -32603;

/// MCP content `type` discriminators.
const CONTENT_TYPE_TEXT: &str = "text";
const CONTENT_TYPE_IMAGE: &str = "image";
const CONTENT_TYPE_AUDIO: &str = "audio";
const CONTENT_TYPE_RESOURCE: &str = "resource";
const CONTENT_TYPE_RESOURCE_LINK: &str = "resource_link";

/// Placeholder MIME type rendered when the server omitted one.
const UNKNOWN_MIME_TYPE: &str = "application/octet-stream";

/// Bytes per KiB, used only for human-readable size placeholders.
const KIB_SHIFT: u32 = 10;

/// JSON-RPC request identifier (number or string).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum JsonRpcId {
    /// Numeric identifier.
    Number(i64),
    /// String identifier.
    Text(String),
}

impl fmt::Display for JsonRpcId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(n) => write!(f, "{n}"),
            Self::Text(s) => f.write_str(s),
        }
    }
}

/// JSON-RPC 2.0 request (has an `id`, expects a response).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Request identifier echoed back by the response.
    pub id: JsonRpcId,
    /// Method name.
    pub method: String,
    /// Method parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
}

impl JsonRpcRequest {
    /// Builds a request for `method` with `params`.
    #[must_use]
    pub fn new(id: JsonRpcId, method: &str, params: Option<serde_json::Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            method: method.to_owned(),
            params,
        }
    }
}

/// Borrowed JSON-RPC 2.0 request envelope avoiding `method` / `params` heap clones (`L176.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct JsonRpcRequestRef<'a, P = serde_json::Value> {
    /// Always `"2.0"`.
    pub jsonrpc: &'static str,
    /// Borrowed request identifier echoed back by the response.
    pub id: &'a JsonRpcId,
    /// Borrowed method name.
    pub method: &'a str,
    /// Borrowed method parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<&'a P>,
}

impl<'a, P: Serialize> JsonRpcRequestRef<'a, P> {
    /// Builds a borrowed JSON-RPC 2.0 request envelope.
    #[must_use]
    pub const fn new(id: &'a JsonRpcId, method: &'a str, params: Option<&'a P>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            id,
            method,
            params,
        }
    }
}

/// JSON-RPC 2.0 notification (no `id`, no response).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcNotification {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Method name.
    pub method: String,
    /// Notification parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
}

impl JsonRpcNotification {
    /// Builds a notification for `method` with `params`.
    #[must_use]
    pub fn new(method: &str, params: Option<serde_json::Value>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            method: method.to_owned(),
            params,
        }
    }
}

/// Borrowed JSON-RPC 2.0 notification envelope avoiding `method` / `params` heap clones (`L176.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct JsonRpcNotificationRef<'a, P = serde_json::Value> {
    /// Always `"2.0"`.
    pub jsonrpc: &'static str,
    /// Borrowed method name.
    pub method: &'a str,
    /// Borrowed notification parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<&'a P>,
}

impl<'a, P: Serialize> JsonRpcNotificationRef<'a, P> {
    /// Builds a borrowed JSON-RPC 2.0 notification envelope.
    #[must_use]
    pub const fn new(method: &'a str, params: Option<&'a P>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            method,
            params,
        }
    }
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcError {
    /// Error code.
    pub code: i64,
    /// Human-readable message.
    pub message: String,
    /// Optional structured error data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
}

impl JsonRpcError {
    /// Builds an error object without `data`.
    #[must_use]
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }
}

/// JSON-RPC 2.0 response (exactly one of `result` / `error` is present).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    /// Always `"2.0"`.
    pub jsonrpc: String,
    /// Identifier of the request being answered (`None` for parse-error responses).
    #[serde(default)]
    pub id: Option<JsonRpcId>,
    /// Successful result payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<serde_json::Value>,
    /// Error payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    /// Builds a success response.
    #[must_use]
    pub fn success(id: Option<JsonRpcId>, result: serde_json::Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Builds an error response.
    #[must_use]
    pub fn failure(id: Option<JsonRpcId>, error: JsonRpcError) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            result: None,
            error: Some(error),
        }
    }

    /// Unwraps the response into its result, converting a JSON-RPC error object into
    /// [`McpError::Rpc`] and a response carrying neither field into [`McpError::ProtocolError`].
    ///
    /// # Errors
    /// Returns [`McpError::Rpc`] or [`McpError::ProtocolError`] as described above.
    pub fn into_result(self, server_id: &str, method: &str) -> Result<serde_json::Value, McpError> {
        match (self.result, self.error) {
            (_, Some(err)) => Err(McpError::Rpc {
                server_id: server_id.to_owned(),
                method: method.to_owned(),
                code: err.code,
                message: err.message,
            }),
            (Some(result), None) => Ok(result),
            (None, None) => Err(McpError::ProtocolError {
                server_id: server_id.to_owned(),
                reason: format!("response to '{method}' carries neither result nor error"),
            }),
        }
    }
}

/// Any JSON-RPC frame the server can send to the client, classified deterministically.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IncomingFrame {
    /// Response to one of our requests.
    Response(JsonRpcResponse),
    /// Server-initiated request (e.g. `ping`) that expects a reply.
    Request(JsonRpcRequest),
    /// Server-initiated notification.
    Notification(JsonRpcNotification),
}

/// Raw superset of all frame shapes; classified by which fields are present.
#[derive(Debug, Deserialize)]
struct RawIncomingFrame {
    #[serde(default)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<JsonRpcId>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    params: Option<serde_json::Value>,
    #[serde(default)]
    result: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<JsonRpcError>,
}

/// Reason an incoming frame could not be classified.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FrameClassifyError {
    /// The text is not valid JSON.
    #[error("frame is not valid JSON: {reason}")]
    InvalidJson {
        /// Parser error text.
        reason: String,
    },
    /// The frame has neither `method` nor `result`/`error`.
    #[error("frame has neither a method nor a result/error field")]
    Unclassifiable,
    /// The `jsonrpc` field is present but not `"2.0"`.
    #[error("unsupported jsonrpc version '{version}'")]
    Version {
        /// Version string received.
        version: String,
    },
}

/// Parses one NDJSON line into an [`IncomingFrame`].
///
/// # Errors
/// Returns [`FrameClassifyError`] for invalid JSON, a foreign `jsonrpc` version, or a frame that
/// is neither a request, a notification, nor a response.
pub fn parse_incoming_frame(line: &str) -> Result<IncomingFrame, FrameClassifyError> {
    let raw: RawIncomingFrame =
        serde_json::from_str(line).map_err(|err| FrameClassifyError::InvalidJson {
            reason: err.to_string(),
        })?;
    if let Some(version) = raw.jsonrpc.as_deref()
        && version != JSONRPC_VERSION
    {
        return Err(FrameClassifyError::Version {
            version: version.to_owned(),
        });
    }
    match (raw.method, raw.id) {
        (Some(method), Some(id)) => Ok(IncomingFrame::Request(JsonRpcRequest {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            id,
            method,
            params: raw.params,
        })),
        (Some(method), None) => Ok(IncomingFrame::Notification(JsonRpcNotification {
            jsonrpc: JSONRPC_VERSION.to_owned(),
            method,
            params: raw.params,
        })),
        (None, id) if raw.result.is_some() || raw.error.is_some() => {
            Ok(IncomingFrame::Response(JsonRpcResponse {
                jsonrpc: JSONRPC_VERSION.to_owned(),
                id,
                result: raw.result,
                error: raw.error,
            }))
        }
        (None, _) => Err(FrameClassifyError::Unclassifiable),
    }
}

/// `clientInfo` / `serverInfo` implementation descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Implementation {
    /// Implementation name.
    pub name: String,
    /// Implementation version.
    #[serde(default)]
    pub version: String,
}

impl Implementation {
    /// The `ferrislm` client descriptor.
    #[must_use]
    pub fn ferrislm_client() -> Self {
        Self {
            name: MCP_CLIENT_NAME.to_owned(),
            version: MCP_CLIENT_VERSION.to_owned(),
        }
    }
}

/// Client capabilities advertised in `initialize` (this client advertises none).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientCapabilities {}

/// `initialize` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitializeParams {
    /// Requested protocol version.
    #[serde(rename = "protocolVersion")]
    pub protocol_version: String,
    /// Client capabilities.
    pub capabilities: ClientCapabilities,
    /// Client implementation descriptor.
    #[serde(rename = "clientInfo")]
    pub client_info: Implementation,
}

impl Default for InitializeParams {
    fn default() -> Self {
        Self {
            protocol_version: MCP_PROTOCOL_VERSION.to_owned(),
            capabilities: ClientCapabilities::default(),
            client_info: Implementation::ferrislm_client(),
        }
    }
}

/// Server `tools` capability block.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolsCapability {
    /// Whether the server emits `notifications/tools/list_changed`.
    #[serde(rename = "listChanged", default)]
    pub list_changed: bool,
}

/// Server capabilities returned by `initialize` (unknown blocks are ignored).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerCapabilities {
    /// Tools capability, when the server exposes tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<ToolsCapability>,
}

/// `initialize` result payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitializeResult {
    /// Protocol version the server selected.
    #[serde(rename = "protocolVersion")]
    pub protocol_version: String,
    /// Server capabilities.
    #[serde(default)]
    pub capabilities: ServerCapabilities,
    /// Server implementation descriptor.
    #[serde(rename = "serverInfo")]
    pub server_info: Implementation,
    /// Optional free-form usage instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

impl InitializeResult {
    /// Returns `true` when `protocol_version` is one this client speaks.
    #[must_use]
    pub fn is_protocol_version_accepted(&self) -> bool {
        MCP_ACCEPTED_PROTOCOL_VERSIONS.contains(&self.protocol_version.as_str())
    }
}

/// MCP 2025-03-26 / 2025-06-18 tool capability annotations (`Track L139.D.1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolAnnotations {
    /// Hint indicating the tool does not modify its environment (`readOnlyHint`).
    #[serde(
        rename = "readOnlyHint",
        alias = "read_only_hint",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub read_only_hint: Option<bool>,
    /// Hint indicating the tool may perform destructive updates (`destructiveHint`).
    #[serde(
        rename = "destructiveHint",
        alias = "destructive_hint",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub destructive_hint: Option<bool>,
}

/// Strongly-typed tool specification exposed over Model Context Protocol (MCP).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpToolSpec {
    /// Tool identifier name (or namespaced `<server_id>__<tool_name>` when discovered by client).
    pub name: String,
    /// Human-readable description of the tool.
    #[serde(default)]
    pub description: String,
    /// JSON Schema describing input parameters.
    #[serde(rename = "inputSchema", default)]
    pub input_schema: serde_json::Value,
    /// Optional MCP tool annotations (`readOnlyHint`, `destructiveHint`, `L139.D.1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<McpToolAnnotations>,
}

impl McpToolSpec {
    /// Creates a new [`McpToolSpec`] with `annotations` initialized to `None`.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            annotations: None,
        }
    }

    /// Attaches [`McpToolAnnotations`] to this tool specification.
    #[must_use]
    pub fn with_annotations(mut self, annotations: impl Into<Option<McpToolAnnotations>>) -> Self {
        self.annotations = annotations.into();
        self
    }
}

/// `tools/list` request parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolsListParams {
    /// Pagination cursor returned by the previous page.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cursor: Option<String>,
}

/// JSON-RPC 2.0 `tools/list` result payload (one page).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolsListResult {
    /// List of tools advertised by the MCP server on this page.
    pub tools: Vec<McpToolSpec>,
    /// Cursor of the next page; absent on the last page.
    #[serde(
        rename = "nextCursor",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub next_cursor: Option<String>,
}

/// Legacy alias kept for `crate::mcp::McpToolsListResult` callers.
pub type McpToolsListResult = ToolsListResult;

/// Legacy JSON-RPC 2.0 response envelope for `tools/list` accepted by
/// [`crate::mcp::McpClientManager::handle_tools_list_response`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpJsonRpcToolsResponse {
    /// JSON-RPC protocol version (`"2.0"`).
    pub jsonrpc: String,
    /// Request identifier.
    #[serde(default)]
    pub id: Option<serde_json::Value>,
    /// Result payload containing discovered tools.
    pub result: McpToolsListResult,
}

/// `tools/call` request parameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolsCallParams {
    /// Raw tool name on the server.
    pub name: String,
    /// Tool arguments (opaque JSON object).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<serde_json::Value>,
}

/// Borrowed `tools/call` request parameters avoiding per-call `name` and `arguments` clones (`L176.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ToolsCallParamsRef<'a> {
    /// Borrowed raw tool name on the server.
    pub name: &'a str,
    /// Borrowed tool arguments JSON payload.
    pub arguments: &'a serde_json::Value,
}

impl<'a> ToolsCallParamsRef<'a> {
    /// Constructs borrowed `tools/call` parameters from `name` and `arguments`.
    #[must_use]
    pub const fn new(name: &'a str, arguments: &'a serde_json::Value) -> Self {
        Self { name, arguments }
    }
}

/// Embedded resource payload of [`McpContent::Resource`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
struct RawEmbeddedResource {
    #[serde(default)]
    uri: String,
    #[serde(rename = "mimeType", default, skip_serializing_if = "Option::is_none")]
    mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    blob: Option<String>,
}

impl RawEmbeddedResource {
    /// `true` when no field is set (used to omit the block when serializing non-resource content).
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Wire superset used to (de)serialize [`McpContent`] without dropping unknown types.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct RawMcpContent {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    text: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    data: String,
    #[serde(rename = "mimeType", default, skip_serializing_if = "Option::is_none")]
    mime_type: Option<String>,
    #[serde(default, skip_serializing_if = "RawEmbeddedResource::is_empty")]
    resource: RawEmbeddedResource,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    uri: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
}

/// One content block of a `tools/call` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "RawMcpContent", into = "RawMcpContent")]
pub enum McpContent {
    /// Plain text.
    Text {
        /// Text payload.
        text: String,
    },
    /// Base64-encoded image.
    Image {
        /// Base64 payload.
        data: String,
        /// MIME type (e.g. `image/png`).
        mime_type: String,
    },
    /// Base64-encoded audio.
    Audio {
        /// Base64 payload.
        data: String,
        /// MIME type (e.g. `audio/wav`).
        mime_type: String,
    },
    /// Embedded resource contents.
    Resource {
        /// Resource URI.
        uri: String,
        /// MIME type, when known.
        mime_type: Option<String>,
        /// Text contents, for text resources.
        text: Option<String>,
        /// Base64 contents, for binary resources.
        blob: Option<String>,
    },
    /// Link to a resource the client may fetch separately.
    ResourceLink {
        /// Resource URI.
        uri: String,
        /// Resource name.
        name: String,
        /// MIME type, when known.
        mime_type: Option<String>,
        /// Description, when provided.
        description: Option<String>,
    },
    /// A content type this client does not know; rendered visibly, never dropped.
    Unknown {
        /// The `type` discriminator received.
        kind: String,
    },
}

impl From<RawMcpContent> for McpContent {
    fn from(raw: RawMcpContent) -> Self {
        let mime = |m: Option<String>| m.unwrap_or_else(|| UNKNOWN_MIME_TYPE.to_owned());
        match raw.kind.as_str() {
            CONTENT_TYPE_TEXT => Self::Text { text: raw.text },
            CONTENT_TYPE_IMAGE => Self::Image {
                data: raw.data,
                mime_type: mime(raw.mime_type),
            },
            CONTENT_TYPE_AUDIO => Self::Audio {
                data: raw.data,
                mime_type: mime(raw.mime_type),
            },
            CONTENT_TYPE_RESOURCE => Self::Resource {
                uri: raw.resource.uri,
                mime_type: raw.resource.mime_type,
                text: raw.resource.text,
                blob: raw.resource.blob,
            },
            CONTENT_TYPE_RESOURCE_LINK => Self::ResourceLink {
                uri: raw.uri,
                name: raw.name,
                mime_type: raw.mime_type,
                description: raw.description,
            },
            _ => Self::Unknown { kind: raw.kind },
        }
    }
}

impl From<McpContent> for RawMcpContent {
    fn from(content: McpContent) -> Self {
        match content {
            McpContent::Text { text } => Self {
                kind: CONTENT_TYPE_TEXT.to_owned(),
                text,
                ..Self::default()
            },
            McpContent::Image { data, mime_type } => Self {
                kind: CONTENT_TYPE_IMAGE.to_owned(),
                data,
                mime_type: Some(mime_type),
                ..Self::default()
            },
            McpContent::Audio { data, mime_type } => Self {
                kind: CONTENT_TYPE_AUDIO.to_owned(),
                data,
                mime_type: Some(mime_type),
                ..Self::default()
            },
            McpContent::Resource {
                uri,
                mime_type,
                text,
                blob,
            } => Self {
                kind: CONTENT_TYPE_RESOURCE.to_owned(),
                resource: RawEmbeddedResource {
                    uri,
                    mime_type,
                    text,
                    blob,
                },
                ..Self::default()
            },
            McpContent::ResourceLink {
                uri,
                name,
                mime_type,
                description,
            } => Self {
                kind: CONTENT_TYPE_RESOURCE_LINK.to_owned(),
                uri,
                name,
                mime_type,
                description,
                ..Self::default()
            },
            McpContent::Unknown { kind } => Self {
                kind,
                ..Self::default()
            },
        }
    }
}

impl McpContent {
    /// Text content constructor.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Renders this block for the model: text verbatim, everything else as a one-line typed
    /// placeholder such as `[image image/png 12 KiB]`.
    #[must_use]
    pub fn render_line(&self) -> String {
        match self {
            Self::Text { text } => text.clone(),
            Self::Image { data, mime_type } => {
                format!(
                    "[{CONTENT_TYPE_IMAGE} {mime_type} {}]",
                    format_base64_size(data.len())
                )
            }
            Self::Audio { data, mime_type } => {
                format!(
                    "[{CONTENT_TYPE_AUDIO} {mime_type} {}]",
                    format_base64_size(data.len())
                )
            }
            Self::Resource {
                uri,
                mime_type,
                text,
                blob,
            } => match (text, blob) {
                (Some(body), _) => format!("[{CONTENT_TYPE_RESOURCE} {uri}]\n{body}"),
                (None, Some(b)) => format!(
                    "[{CONTENT_TYPE_RESOURCE} {uri} {} {}]",
                    mime_type.as_deref().unwrap_or(UNKNOWN_MIME_TYPE),
                    format_base64_size(b.len())
                ),
                (None, None) => format!("[{CONTENT_TYPE_RESOURCE} {uri}]"),
            },
            Self::ResourceLink {
                uri,
                name,
                mime_type,
                description,
            } => {
                let mime = mime_type.as_deref().unwrap_or(UNKNOWN_MIME_TYPE);
                match description {
                    Some(d) => format!("[{CONTENT_TYPE_RESOURCE_LINK} {name} {uri} {mime}] {d}"),
                    None => format!("[{CONTENT_TYPE_RESOURCE_LINK} {name} {uri} {mime}]"),
                }
            }
            Self::Unknown { kind } => format!("[unsupported content type '{kind}']"),
        }
    }
}

/// Human-readable decoded size of a base64 payload of `encoded_len` characters.
fn format_base64_size(encoded_len: usize) -> String {
    // base64 expands 3 bytes into 4 characters.
    let decoded = encoded_len.saturating_mul(3) >> 2;
    let kib = decoded >> KIB_SHIFT;
    if kib == 0 {
        format!("{decoded} B")
    } else {
        format!("{kib} KiB")
    }
}

/// `tools/call` result payload.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolsCallResult {
    /// Content blocks returned by the tool.
    #[serde(default)]
    pub content: Vec<McpContent>,
    /// Whether the tool reported a failure.
    #[serde(rename = "isError", default)]
    pub is_error: bool,
    /// Optional structured JSON result (MCP 2025-06-18).
    #[serde(
        rename = "structuredContent",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub structured_content: Option<serde_json::Value>,
}

impl ToolsCallResult {
    /// Builds a successful text-only result.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            content: vec![McpContent::text(text)],
            is_error: false,
            structured_content: None,
        }
    }

    /// Builds a failed text-only result (`isError: true`).
    #[must_use]
    pub fn error_text(text: impl Into<String>) -> Self {
        Self {
            content: vec![McpContent::text(text)],
            is_error: true,
            structured_content: None,
        }
    }

    /// Renders all content blocks joined by newlines (see [`McpContent::render_line`]).
    #[must_use]
    pub fn rendered_text(&self) -> String {
        self.content
            .iter()
            .map(McpContent::render_line)
            .collect::<Vec<String>>()
            .join("\n")
    }
}

/// Empty JSON object result (`ping`, `notifications/initialized` acknowledgements).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmptyResult {}
