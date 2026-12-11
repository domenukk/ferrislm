//! Browser (`flm-web` / `WebWasm`) terminal & SSOT RPC session (`L92.E.1`, `Wave 3D`).
//!
//! Re-exports [`flm_agent::terminal::sandboxed_session`] (`FlmBox`, `MontyRepl`, and 45+ built-in
//! workspace/agent tools) and layers the 3 UI/Worker SSOT RPC handlers (`"parse_deeplink"`,
//! `"parse_turn_routing_directive"`, and `"slash_command"`) onto [`try_dispatch_web_terminal_rpc`]
//! and [`dispatch_web_terminal_rpc`].

mod web_rpc;

pub use flm_agent::terminal::sandboxed_session::{
    DEFAULT_WEB_WORKSPACE_CWD, OPFS_WORKSPACE_URI_PREFIX, SandboxedCommandBlockResult,
    SandboxedToolSession, SandboxedVfsDirEntry, WEB_RPC_RUN_SCRIPT, WEB_RPC_TERMINAL_EXEC,
    WEB_RPC_TOOL_CALL, WEB_RPC_TOOL_CALL_RESULT, WEB_RPC_WORKSPACE_LIST_DIR,
    WEB_RPC_WORKSPACE_READ_FILE, WEB_RPC_WORKSPACE_ROOTS, WEB_RPC_WORKSPACE_WRITE_FILE,
    WebTerminalSession, available_web_terminal_engines, default_web_terminal_engine,
    format_block_tool_result_typed,
};
pub use web_rpc::{
    AppSsotRpcRequest, WEB_RPC_PARSE_DEEPLINK, WEB_RPC_PARSE_TURN_ROUTING_DIRECTIVE,
    WEB_RPC_SLASH_COMMAND, WebFitnessCandidateInput, execute_app_ssot_rpc,
};

/// Attempts to dispatch a browser terminal, tool-call, Python script, VFS, deep-link,
/// turn-routing, or slash-command JSON RPC message.
#[must_use]
pub fn try_dispatch_web_terminal_rpc(request_json: &str) -> Option<String> {
    if let Some(ssot_resp) = web_rpc::try_dispatch_app_ssot_rpc(request_json) {
        return Some(ssot_resp);
    }
    flm_agent::terminal::sandboxed_session::try_dispatch_web_terminal_rpc(request_json)
}

/// Synchronously dispatches a browser terminal, tool-call, Python script, VFS, deep-link,
/// turn-routing, or slash-command JSON RPC message, returning a structured error envelope if unrecognized.
#[must_use]
pub fn dispatch_web_terminal_rpc(request_json: &str) -> String {
    if let Some(ssot_resp) = web_rpc::try_dispatch_app_ssot_rpc(request_json) {
        return ssot_resp;
    }
    flm_agent::terminal::sandboxed_session::dispatch_web_terminal_rpc(request_json)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use flm_agent::terminal::TerminalEngineKind;
    use serde_json::{Value, json};

    use super::*;

    #[test]
    fn test_web_terminal_reexport_and_typed_dir_entries() {
        let mut session = WebTerminalSession::new();
        assert_eq!(session.engine_kind(), TerminalEngineKind::FlmBox);
        assert_eq!(session.cwd(), Path::new(DEFAULT_WEB_WORKSPACE_CWD));

        let bytes = session
            .write_file_utf8("sub/check.txt", "hello")
            .expect("write_file_utf8");
        assert_eq!(bytes, 5);

        let entries = session
            .list_dir_entries_typed("/workspace/sub")
            .expect("list_dir_entries_typed");
        assert_eq!(
            entries,
            vec![SandboxedVfsDirEntry {
                name: "check.txt".to_owned(),
                path: "sub/check.txt".to_owned(),
                vfs_path: "/workspace/sub/check.txt".to_owned(),
                is_dir: false,
                size_bytes: 5,
            }]
        );

        let rpc_req = json!({
            "type": "tool_call",
            "request_id": 1,
            "tool_name": "calculator",
            "params": { "expression": "21 * 2" }
        })
        .to_string();
        let rpc_resp: Value = serde_json::from_str(
            &try_dispatch_web_terminal_rpc(&rpc_req).expect("tool_call handled"),
        )
        .expect("valid json");
        assert_eq!(rpc_resp["status"], "ok");
        assert_eq!(rpc_resp["result"]["result"], 42.0);
    }
}
