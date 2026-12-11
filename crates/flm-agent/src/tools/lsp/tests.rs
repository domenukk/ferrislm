use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    pin::Pin,
    sync::{Arc, Mutex, RwLock},
    task::{Context, Poll},
    time::Duration,
};

use flm_config::{LspConfig, LspServerConfig};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncRead, AsyncWriteExt, BufReader, ReadBuf},
    task::JoinHandle,
};

use super::{wire::METHOD_CLIENT_REGISTER_CAPABILITY, *};
use crate::{
    permission::Permission,
    post_edit_hook::DiagnosticSeverity,
    tool::{Tool, ToolError},
    tools::fs::FsSandbox,
};

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const TEST_DUPLEX_BYTES: usize = 64 * 1024;
const KIND_STRUCT: u32 = 23;
const KIND_METHOD: u32 = 6;
const KIND_FUNCTION: u32 = 12;

struct OneByteReader {
    data: Vec<u8>,
    pos: usize,
}
impl AsyncRead for OneByteReader {
    fn poll_read(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        if self.pos < self.data.len()
            && buf.remaining() > 0
            && let Some(&byte) = self.data.get(self.pos)
        {
            buf.put_slice(&[byte]);
            self.pos += 1;
        }
        Poll::Ready(Ok(()))
    }
}

#[derive(Debug, Default)]
struct FakeServerLog {
    methods: Vec<String>,
    did_open_versions: Vec<i32>,
    did_change_versions: Vec<i32>,
    definition_positions: Vec<LspPosition>,
    reference_include_decl: Vec<bool>,
    workspace_queries: Vec<String>,
    server_request_acked: bool,
}

#[derive(Serialize)]
struct RpcOk<R> {
    jsonrpc: &'static str,
    id: JsonRpcId,
    result: R,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct EmptyObj {}
#[derive(Serialize)]
struct InitRes {
    capabilities: EmptyObj,
}
#[derive(Serialize)]
struct RegCapReq {
    jsonrpc: &'static str,
    id: &'static str,
    method: &'static str,
    params: EmptyObj,
}
#[derive(serde::Deserialize)]
struct RawClientFrame {
    #[serde(default)]
    id: Option<JsonRpcId>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    params: Option<serde_json::Value>,
    #[serde(default)]
    result: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<serde_json::Value>,
}
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocVerNotice {
    text_document: DocVer,
}
#[derive(serde::Deserialize)]
struct DocVer {
    uri: String,
    version: i32,
}
#[derive(serde::Deserialize)]
struct WsQueryNotice {
    query: String,
}

const fn rng(sl: u32, sc: u32, el: u32, ec: u32) -> LspRange {
    LspRange {
        start: LspPosition {
            line: sl,
            character: sc,
        },
        end: LspPosition {
            line: el,
            character: ec,
        },
    }
}
fn loc(uri: &str, sl: u32, sc: u32, el: u32, ec: u32) -> LspLocation {
    LspLocation {
        uri: uri.to_owned(),
        range: rng(sl, sc, el, ec),
    }
}
fn call_item(name: &str, uri: &str, line: u32) -> LspCallHierarchyItem {
    LspCallHierarchyItem {
        name: name.to_owned(),
        kind: KIND_FUNCTION,
        detail: Some("crate".to_owned()),
        uri: uri.to_owned(),
        range: rng(line, 0, line + 2, 1),
        selection_range: rng(line, 3, line, 10),
        data: None,
    }
}
fn tool_args(
    operation: LspOperation,
    path: Option<&str>,
    line: Option<u32>,
    character: Option<u32>,
) -> serde_json::Value {
    serde_json::to_value(LspToolArgs {
        operation,
        path: path.map(ToOwned::to_owned),
        line,
        character,
        query: None,
        include_declaration: None,
        max_results: None,
    })
    .expect("serialize LspToolArgs")
}
async fn write_frame<W: AsyncWriteExt + Unpin + Send, T: Serialize + Sync>(w: &mut W, payload: &T) {
    let encoded = encode_lsp_frame(payload).expect("encode frame");
    w.write_all(&encoded).await.expect("write frame");
    w.flush().await.expect("flush frame");
}
async fn send_ok<W: AsyncWriteExt + Unpin + Send, R: Serialize + Sync>(
    w: &mut W,
    id: JsonRpcId,
    result: R,
) {
    write_frame(
        w,
        &RpcOk {
            jsonrpc: JSONRPC_VERSION,
            id,
            result,
        },
    )
    .await;
}

async fn send_diag<W: AsyncWriteExt + Unpin + Send>(
    w: &mut W,
    uri: String,
    version: i32,
    diagnostics: Vec<LspDiagnostic>,
) {
    let p = LspPublishDiagnosticsParams {
        uri,
        version: Some(version),
        diagnostics,
    };
    write_frame(
        w,
        &JsonRpcNotification::new(METHOD_PUBLISH_DIAGNOSTICS, Some(p)),
    )
    .await;
}

fn spawn_fake_lsp_server(
    server_rx: tokio::io::DuplexStream,
    mut server_tx: tokio::io::DuplexStream,
    file_uri: String,
    log: Arc<Mutex<FakeServerLog>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut reader = BufReader::new(server_rx);
        loop {
            let bytes = match read_lsp_frame(&mut reader).await {
                Ok(b) => b,
                Err(LspFrameError::Eof) => break,
                Err(err) => panic!("fake LSP read error: {err}"),
            };
            let f: RawClientFrame = serde_json::from_slice(&bytes).expect("decode client frame");
            let Some(method) = f.method else {
                if f.id == Some(JsonRpcId::Text("srv-cap-1".to_owned()))
                    && f.result.is_none()
                    && f.error.is_none()
                {
                    log.lock().expect("lock").server_request_acked = true;
                }
                continue;
            };
            log.lock().expect("lock").methods.push(method.clone());
            match method.as_str() {
                METHOD_INITIALIZE => {
                    let res = InitRes {
                        capabilities: EmptyObj {},
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), res).await;
                    let req = RegCapReq {
                        jsonrpc: JSONRPC_VERSION,
                        id: "srv-cap-1",
                        method: METHOD_CLIENT_REGISTER_CAPABILITY,
                        params: EmptyObj {},
                    };
                    write_frame(&mut server_tx, &req).await;
                }
                METHOD_INITIALIZED => {}
                METHOD_DID_OPEN | METHOD_DID_CHANGE => {
                    let p: DocVerNotice = serde_json::from_value(f.params.expect("p")).expect("p");
                    let v = p.text_document.version;
                    let diags = if method == METHOD_DID_OPEN {
                        log.lock().expect("lock").did_open_versions.push(v);
                        vec![LspDiagnostic {
                            range: rng(2, 4, 2, 9),
                            severity: Some(LSP_SEVERITY_ERROR),
                            code: Some(LspDiagnosticCode::String("E0308".to_owned())),
                            source: Some("rustc".to_owned()),
                            message: "mismatched types".to_owned(),
                        }]
                    } else {
                        log.lock().expect("lock").did_change_versions.push(v);
                        Vec::new()
                    };
                    send_diag(&mut server_tx, p.text_document.uri, v, diags).await;
                }
                METHOD_DEFINITION => {
                    let p: LspTextDocumentPositionParams =
                        serde_json::from_value(f.params.expect("p")).expect("p");
                    log.lock()
                        .expect("lock")
                        .definition_positions
                        .push(p.position);
                    let link = LspLocationLink {
                        origin_selection_range: None,
                        target_uri: file_uri.clone(),
                        target_range: rng(0, 0, 3, 1),
                        target_selection_range: rng(0, 7, 0, 15),
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), vec![link]).await;
                }
                METHOD_REFERENCES => {
                    let p: LspReferenceParams =
                        serde_json::from_value(f.params.expect("p")).expect("p");
                    let incl = p.context.include_declaration;
                    log.lock().expect("lock").reference_include_decl.push(incl);
                    let locs = vec![loc(&file_uri, 4, 2, 4, 10), loc(&file_uri, 8, 4, 8, 12)];
                    send_ok(&mut server_tx, f.id.expect("id"), locs).await;
                }
                METHOD_HOVER => {
                    let content = LspMarkupContent {
                        kind: "markdown".to_owned(),
                        value: "```rust\npub fn compute() -> u32\n```".to_owned(),
                    };
                    let res = LspHoverResult {
                        contents: LspHoverContents::Markup(content),
                        range: None,
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), res).await;
                }
                METHOD_DOCUMENT_SYMBOL => {
                    let child = LspDocumentSymbol {
                        name: "step".to_owned(),
                        detail: Some("fn(&self)".to_owned()),
                        kind: KIND_METHOD,
                        range: rng(2, 4, 4, 5),
                        selection_range: rng(2, 7, 2, 11),
                        children: Vec::new(),
                    };
                    let parent = LspDocumentSymbol {
                        name: "Engine".to_owned(),
                        detail: Some("struct Engine".to_owned()),
                        kind: KIND_STRUCT,
                        range: rng(0, 0, 10, 1),
                        selection_range: rng(0, 11, 0, 17),
                        children: vec![child],
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), vec![parent]).await;
                }
                METHOD_WORKSPACE_SYMBOL => {
                    let p: WsQueryNotice = serde_json::from_value(f.params.expect("p")).expect("p");
                    log.lock().expect("lock").workspace_queries.push(p.query);
                    let sym = LspSymbolInformation {
                        name: "compute".to_owned(),
                        kind: KIND_FUNCTION,
                        location: loc(&file_uri, 1, 0, 1, 20),
                        container_name: Some("crate".to_owned()),
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), vec![sym]).await;
                }
                METHOD_PREPARE_CALL_HIERARCHY => {
                    let item = call_item("compute", &file_uri, 1);
                    send_ok(&mut server_tx, f.id.expect("id"), vec![item]).await;
                }
                METHOD_INCOMING_CALLS => {
                    let call = LspCallHierarchyIncomingCall {
                        from: call_item("main", &file_uri, 5),
                        from_ranges: vec![rng(6, 4, 6, 11)],
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), vec![call]).await;
                }
                METHOD_OUTGOING_CALLS => {
                    let call = LspCallHierarchyOutgoingCall {
                        to: call_item("helper", &file_uri, 11),
                        from_ranges: vec![rng(2, 4, 2, 10)],
                    };
                    send_ok(&mut server_tx, f.id.expect("id"), vec![call]).await;
                }
                METHOD_SHUTDOWN => {
                    send_ok(&mut server_tx, f.id.expect("id"), Option::<()>::None).await;
                }
                METHOD_EXIT => break,
                other => panic!("unexpected LSP method: {other}"),
            }
        }
    })
}

async fn setup_duplex_lsp(
    root: &Path,
    file: &Path,
) -> (
    Arc<RwLock<LspConfig>>,
    Arc<LspClientManager>,
    Arc<LspSession>,
    Arc<Mutex<FakeServerLog>>,
    JoinHandle<()>,
) {
    let (client_tx, server_rx) = tokio::io::duplex(TEST_DUPLEX_BYTES);
    let (server_tx, client_rx) = tokio::io::duplex(TEST_DUPLEX_BYTES);
    let log = Arc::new(Mutex::new(FakeServerLog::default()));
    let srv = spawn_fake_lsp_server(
        server_rx,
        server_tx,
        path_to_file_uri(file),
        Arc::clone(&log),
    );
    let cfg = Arc::new(RwLock::new(LspConfig::default()));
    let manager = Arc::new(LspClientManager::new(Arc::clone(&cfg)));
    let session = Arc::new(
        LspSession::connect_duplex(
            "rust-analyzer",
            root,
            client_rx,
            client_tx,
            None,
            TEST_TIMEOUT,
        )
        .await
        .expect("connect duplex LSP"),
    );
    manager
        .register_session(root.to_path_buf(), "rust-analyzer", Arc::clone(&session))
        .await;
    (cfg, manager, session, log, srv)
}

#[tokio::test]
async fn framing_roundtrip_fragmented_reads_and_oversized_rejection() {
    let req1 = JsonRpcRequest::new(
        1,
        METHOD_HOVER,
        Some(LspTextDocumentPositionParams {
            text_document: LspTextDocumentIdentifier {
                uri: concat!("file:", "///tmp/h%C3%A9llo%20%F0%9F%9A%80.rs").to_owned(),
            },
            position: LspPosition {
                line: 3,
                character: 7,
            },
        }),
    );
    let req2 = JsonRpcRequest::new(2, METHOD_SHUTDOWN, Option::<EmptyObj>::None);
    let mut wire = encode_lsp_frame(&req1).expect("encode 1");
    wire.extend_from_slice(&encode_lsp_frame(&req2).expect("encode 2"));

    let mut fragmented = BufReader::new(OneByteReader { data: wire, pos: 0 });
    let b1 = read_lsp_frame(&mut fragmented).await.expect("read 1");
    let b2 = read_lsp_frame(&mut fragmented).await.expect("read 2");
    assert_eq!(
        serde_json::from_slice::<JsonRpcRequest<LspTextDocumentPositionParams>>(&b1).expect("d1"),
        req1
    );
    assert_eq!(
        serde_json::from_slice::<JsonRpcRequest<EmptyObj>>(&b2).expect("d2"),
        req2
    );

    let big = MAX_LSP_FRAME_BYTES + 1;
    let oversized = format!("Content-Length: {big}\r\n\r\n");
    let err = read_lsp_frame(&mut BufReader::new(oversized.as_bytes()))
        .await
        .expect_err("oversized must fail");
    assert_eq!(err, LspFrameError::FrameTooLarge(big, MAX_LSP_FRAME_BYTES));

    let missing_cl = b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n{}";
    let missing_err = read_lsp_frame(&mut BufReader::new(&missing_cl[..]))
        .await
        .expect_err("missing CL must fail");
    assert_eq!(missing_err, LspFrameError::MissingContentLength);

    let dir = tempfile::tempdir().expect("tempdir");
    let uri = path_to_file_uri(&dir.path().join("my dir").join("a b.rs"));
    assert!(uri.starts_with("file://") && uri.contains("%20"));
    assert_eq!(file_uri_to_relative_path(&uri, dir.path()), "my dir/a b.rs");
}

async fn q_file(
    m: &LspClientManager,
    op: LspOperation,
    root: &Path,
    file: &Path,
    pos: Option<(u32, u32)>,
) -> LspToolOutput {
    let (l, c) = pos.map_or((None, None), |(line, col)| (Some(line), Some(col)));
    m.query(op, root, Some(file), l, c, None)
        .await
        .expect("LSP query failed")
}

#[tokio::test]
async fn duplex_fake_lsp_full_protocol_lifecycle_and_all_operations() {
    use LspOperation::{
        DocumentSymbols, FindReferences, GoToDefinition, Hover, IncomingCalls, OutgoingCalls,
        WorkspaceSymbols,
    };

    let dir = tempfile::tempdir().expect("tempdir");
    let src_dir = dir.path().join("src");
    fs::create_dir_all(&src_dir).expect("create src");
    let file = src_dir.join("lib.rs");
    fs::write(&file, "pub fn compute() -> u32 { 42 }\n").expect("write lib.rs");

    let (_cfg, mgr, session, log, srv) = setup_duplex_lsp(dir.path(), &file).await;
    let r = dir.path();

    let def = q_file(&mgr, GoToDefinition, r, &file, Some((2, 5))).await;
    assert_eq!(def.locations.len(), 1);
    assert_eq!(def.locations[0].path, "src/lib.rs");
    assert_eq!((def.locations[0].line, def.locations[0].character), (1, 8));

    let ref_req = LspQueryRequest {
        operation: FindReferences,
        workspace_root: r,
        path: Some(&file),
        line_1based: Some(1),
        col_1based: Some(8),
        query: None,
        include_declaration: false,
        max_results: 10,
    };
    let refs = mgr.query_with_options(ref_req).await.expect("references");
    assert_eq!((refs.locations.len(), refs.locations[0].line), (2, 5));

    let hover = q_file(&mgr, Hover, r, &file, Some((1, 8))).await;
    let md = hover.hover_markdown.as_deref().expect("hover markdown");
    assert!(md.contains("pub fn compute() -> u32"));

    let ds = q_file(&mgr, DocumentSymbols, r, &file, None).await;
    assert_eq!(ds.symbols.len(), 2);
    assert_eq!(ds.symbols[0].name, "Engine");
    assert_eq!(ds.symbols[0].kind, "struct");
    assert_eq!(ds.symbols[1].container_name.as_deref(), Some("Engine"));

    let ws = mgr
        .query(WorkspaceSymbols, r, None, None, None, Some("compute"))
        .await
        .expect("workspace_symbols");
    assert_eq!(ws.symbols.len(), 1);
    assert_eq!(ws.symbols[0].name, "compute");

    let inc = q_file(&mgr, IncomingCalls, r, &file, Some((2, 8))).await;
    assert_eq!(inc.calls[0].name, "main");
    assert_eq!(inc.calls[0].call_site_lines, vec![7]);

    let out = q_file(&mgr, OutgoingCalls, r, &file, Some((2, 8))).await;
    assert_eq!(out.calls[0].name, "helper");
    assert_eq!(out.calls[0].call_site_lines, vec![3]);

    let diags = mgr
        .collect_server_diagnostics(r, &file)
        .await
        .expect("diags");
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].file, "src/lib.rs");
    assert_eq!((diags[0].line, diags[0].column), (3, 5));
    assert_eq!(diags[0].severity, DiagnosticSeverity::Error);
    assert_eq!(diags[0].code.as_deref(), Some("E0308"));

    fs::write(&file, "pub fn compute() -> u32 { 99 }\n").expect("modify lib.rs");
    let after = mgr.collect_server_diagnostics(r, &file).await.expect("re");
    assert_eq!(after.len(), 0);

    mgr.shutdown_all().await;
    assert!(session.is_closed());
    srv.await.expect("fake server stopped cleanly");

    let rec = log.lock().expect("lock");
    assert_eq!(rec.did_open_versions, vec![1]);
    assert_eq!(rec.did_change_versions, vec![2]);
    assert_eq!(rec.reference_include_decl, vec![false]);
    assert_eq!(rec.workspace_queries, vec!["compute".to_owned()]);
    assert!(rec.server_request_acked);
    assert!(rec.methods.iter().any(|m| m == METHOD_SHUTDOWN));
    assert!(rec.methods.iter().any(|m| m == METHOD_EXIT));
    drop(rec);
}

#[tokio::test]
async fn lsp_tool_enforces_sandbox_containment_and_1based_to_0based_conversion() {
    use LspOperation::{DocumentSymbols, GoToDefinition};

    let dir = tempfile::tempdir().expect("tempdir");
    let src_dir = dir.path().join("src");
    fs::create_dir_all(&src_dir).expect("create src");
    fs::write(src_dir.join("lib.rs"), "pub fn target() {}\n").expect("write lib.rs");
    fs::write(dir.path().join(".env"), "API_KEY=secret\n").expect("write .env");

    let sandbox = FsSandbox::new(dir.path()).expect("sandbox");
    let canon_root = sandbox.root().to_path_buf();
    let canon_file = sandbox
        .resolve_read_path(&crate::types::ToolName::new(TOOL_NAME_LSP), "src/lib.rs")
        .expect("resolve lib.rs");
    let (cfg, mgr, session, log, srv) = setup_duplex_lsp(&canon_root, &canon_file).await;
    assert!(!session.is_closed());

    let tool = LspTool::with_manager_and_config(sandbox, Arc::clone(&mgr), cfg);
    assert_eq!(tool.name().as_str(), TOOL_NAME_LSP);
    assert_eq!(tool.permission(), Permission::ReadLocal);
    assert!(tool.is_idempotent());

    let trav_args = tool_args(GoToDefinition, Some("../outside.rs"), Some(1), Some(1));
    let trav = tool
        .execute(&trav_args)
        .await
        .expect_err("traversal denied");
    assert!(matches!(trav, ToolError::PermissionDenied { .. }) && trav.is_sandbox_violation());

    let sec_args = tool_args(DocumentSymbols, Some(".env"), None, None);
    let secret = tool.execute(&sec_args).await.expect_err("secret denied");
    assert!(matches!(secret, ToolError::PermissionDenied { .. }));

    let zero_args = tool_args(GoToDefinition, Some("src/lib.rs"), Some(0), Some(1));
    let zero = tool
        .execute(&zero_args)
        .await
        .expect_err("0-based line fails");
    assert!(matches!(zero, ToolError::InvalidArgs { .. }));

    let ok_args = tool_args(GoToDefinition, Some("src/lib.rs"), Some(10), Some(5));
    let raw = tool.execute(&ok_args).await.expect("execute lsp tool");
    let out: LspToolOutput = serde_json::from_value(raw).expect("decode");
    assert_eq!(out.operation, GoToDefinition);
    assert_eq!(out.server_name, "rust-analyzer");
    assert_eq!((out.locations[0].line, out.locations[0].character), (1, 8));
    let expected = vec![LspPosition {
        line: 9,
        character: 4,
    }];
    assert_eq!(log.lock().expect("lock").definition_positions, expected);

    mgr.shutdown_all().await;
    srv.await.expect("fake server stopped cleanly");
}

#[tokio::test]
async fn spawned_subprocess_stdio_lsp_smoke_test() {
    const FAKE_LSP_PY: &str = r#"import json, sys
def read_msg():
    h = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line: return None
        s = line.decode("utf-8").strip()
        if not s: break
        k, v = s.split(":", 1)
        h[k.strip().lower()] = v.strip()
    return json.loads(sys.stdin.buffer.read(int(h["content-length"])).decode("utf-8"))
def send_msg(obj):
    b = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(b)}\r\n\r\n".encode("ascii") + b)
    sys.stdout.buffer.flush()
while True:
    msg = read_msg()
    if msg is None: break
    m = msg.get("method")
    if m == "initialize":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}})
    elif m == "textDocument/didOpen":
        uri = msg["params"]["textDocument"]["uri"]
        send_msg({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {
            "uri": uri, "diagnostics": [{
                "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 3}},
                "severity": 2, "code": "W001", "source": "mock-py-lsp", "message": "subprocess warning"
            }]
        }})
    elif m == "textDocument/hover":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "contents": {"kind": "markdown", "value": "subprocess hover ok"}
        }})
    elif m == "shutdown":
        send_msg({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif m == "exit":
        break
"#;

    let dir = tempfile::tempdir().expect("tempdir");
    let script = dir.path().join("fake_lsp.py");
    fs::write(&script, FAKE_LSP_PY).expect("write fake_lsp.py");
    let src_file = dir.path().join("sample.rs");
    fs::write(&src_file, "fn main() {}\n").expect("write sample.rs");

    let mut servers = BTreeMap::new();
    let srv_cfg = LspServerConfig {
        command: "python3".to_owned(),
        args: vec!["-u".to_owned(), script.to_string_lossy().into_owned()],
        extensions: vec!["rs".to_owned()],
        env: BTreeMap::new(),
        initialization_options: None,
        disabled: false,
    };
    assert!(servers.insert("mock-py-lsp".to_owned(), srv_cfg).is_none());

    let cfg = LspConfig {
        enabled: true,
        timeout_ms: 5_000,
        servers,
    };
    let mgr = LspClientManager::new(Arc::new(RwLock::new(cfg)));
    let hover = q_file(
        &mgr,
        LspOperation::Hover,
        dir.path(),
        &src_file,
        Some((1, 4)),
    )
    .await;
    assert_eq!(hover.server_name, "mock-py-lsp");
    assert_eq!(hover.hover_markdown.as_deref(), Some("subprocess hover ok"));

    let diags = mgr
        .collect_server_diagnostics(dir.path(), &src_file)
        .await
        .expect("subprocess diagnostics");
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0].file, "sample.rs");
    assert_eq!((diags[0].line, diags[0].column), (1, 1));
    assert_eq!(diags[0].severity, DiagnosticSeverity::Warning);
    assert_eq!(diags[0].code.as_deref(), Some("W001"));
    assert_eq!(diags[0].message, "subprocess warning");
    mgr.shutdown_all().await;
}
