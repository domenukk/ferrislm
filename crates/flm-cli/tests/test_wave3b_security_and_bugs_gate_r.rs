#![forbid(unsafe_code)]
#![cfg(test)]
//! Wave 3B Gate R (Red-Before-Green) security and wiring regression suite for `flm-cli`.
//!
//! Covers:
//! - `SEC-04`: `execute_pair_command` never writes raw bearer tokens into git-tracked `agent.toml`,
//!   writes secrets to `.flm/agent.local.toml` / `agent.local.toml` with `0600` Unix permissions,
//!   and `build_serve_pairing_uri` mints >= 256-bit OS CSPRNG tokens.
//! - `SEC-20`: `flm mcp exposure` persists `server_exposure_scope` and `server_auth_token` to disk.
//! - `DEF-03`: `probe_models_status` never fabricates `"edge0-35b"` when `installed_models` is empty.
//! - `WIRE`: `execute_pr_checkout` refuses to fabricate `"deadbeef"` offline PR metadata when GitHub API is absent.

use flm_cli::cmd::{
    McpSubcommand,
    chat::pr_github::{PrCliArgs, execute_pr_checkout},
    cluster::{PairCliArgs, build_serve_pairing_uri, execute_pair_command},
    probe_models_status, run_mcp_command,
};
use flm_config::{FlmConfig, set_cli_store_dir_override};

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const RAW_PAIR_TOKEN: &str = "flm_pair_cli_super_secret_token_991122";

#[test]
fn gate_r_sec04_cluster_pair_csprng_tracked_toml_clean_and_0600_secret_file() -> TestResult {
    let uri_a = build_serve_pairing_uri("127.0.0.1", 8080, "node-a", None, None)?;
    let uri_b = build_serve_pairing_uri("127.0.0.1", 8080, "node-a", None, None)?;
    assert_ne!(
        uri_a.token, uri_b.token,
        "SEC-04: build_serve_pairing_uri MUST generate distinct CSPRNG tokens"
    );
    assert!(
        uri_a.token.len() >= 64,
        "SEC-04: generated pair token must contain >= 256 bits (64 hex chars), got len={}",
        uri_a.token.len()
    );

    let ws = tempfile::tempdir()?;
    let pair_uri = format!(
        "flm-node://pair?url=http://192.0.2.55:8080/mcp&token={RAW_PAIR_TOKEN}&name=worker1"
    );
    let report = execute_pair_command(&PairCliArgs {
        uri: pair_uri,
        roles: None,
        workdir: Some(ws.path().to_path_buf()),
    })?;

    let tracked_toml = std::fs::read_to_string(&report.config_path)?;
    assert!(
        !tracked_toml.contains(RAW_PAIR_TOKEN),
        "SEC-04: git-tracked agent.toml MUST NOT contain raw pair token, got:\n{tracked_toml}"
    );

    let dot_flm_local = ws.path().join(".flm").join("agent.local.toml");
    let root_local = ws.path().join("agent.local.toml");
    let secret_file = if dot_flm_local.is_file() {
        dot_flm_local
    } else {
        root_local
    };
    assert!(
        secret_file.is_file(),
        "SEC-04: cluster pair must persist secret into agent.local.toml"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&secret_file)?.permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "SEC-04: agent.local.toml MUST be written with 0600 permissions, got {mode:04o}"
        );
    }

    Ok(())
}

#[test]
fn gate_r_sec20_mcp_exposure_persists_scope_and_auth_token_to_disk() -> TestResult {
    let store = tempfile::tempdir()?;
    set_cli_store_dir_override(Some(store.path().to_path_buf()));

    let res = run_mcp_command(&McpSubcommand::Exposure {
        scope: Some("unix_socket_only".to_owned()),
        auth_token: Some("mcp_cli_persisted_secret_777".to_owned()),
        clear_auth_token: false,
    });
    set_cli_store_dir_override(None);
    res?;

    let saved_toml_path = store.path().join("agent.toml");
    assert!(
        saved_toml_path.is_file(),
        "SEC-20: `flm mcp exposure` MUST persist updated scope to disk (`{}` missing)",
        saved_toml_path.display()
    );
    let raw_toml = std::fs::read_to_string(&saved_toml_path)?;
    let parsed = FlmConfig::from_toml(&raw_toml)?;
    assert_eq!(
        parsed.mcp.server_exposure_scope,
        flm_config::mcp::McpServerExposureScope::UnixSocketOnly,
        "SEC-20: persisted server_exposure_scope must equal unix_socket_only"
    );
    assert!(
        !raw_toml.contains("mcp_cli_persisted_secret_777"),
        "SEC-20: raw MCP auth_token MUST NOT be written in plaintext into tracked agent.toml"
    );

    Ok(())
}

#[test]
fn gate_r_def03_status_empty_models_dir_never_fabricates_edge0_35b() -> TestResult {
    let empty_models = tempfile::tempdir()?;
    let cfg_dir = tempfile::tempdir()?;
    let status = probe_models_status(empty_models.path(), &cfg_dir.path().join("agent.toml"));
    assert_eq!(status.installed_count, 0);
    assert_ne!(
        status.default_model, "edge0-35b",
        "DEF-03: probe_models_status MUST NOT fabricate default_model = 'edge0-35b' when 0 models are installed"
    );
    Ok(())
}

#[tokio::test]
async fn gate_r_wire_pr_checkout_rejects_unconfigured_offline_deadbeef_stub() -> TestResult {
    let ws = tempfile::tempdir()?;
    let res = execute_pr_checkout(&PrCliArgs {
        subcommand: None,
        number: Some(42),
        repo: "ferrisLM-AI/ferrisLM".to_owned(),
        worktree_dir: Some(ws.path().join("pr42")),
        api_base: None,
        source_repo: Some(ws.path().to_path_buf()),
        allow_custom_api_token: false,
    })
    .await;
    assert!(
        res.is_err(),
        "WIRE: execute_pr_checkout MUST fail loudly instead of fabricating 'deadbeef' SHA when API is unconfigured, got: {res:?}"
    );
    Ok(())
}

#[test]
fn gate_r_wire_acp_executes_real_chat_app_turn_and_fails_loud_when_unconfigured() -> TestResult {
    use std::{io::Cursor, sync::Arc};

    use flm_cli::cmd::chat::acp::{
        AcpCliArgs, JSONRPC_ERR_BACKEND_EXECUTION, run_acp_jsonrpc_stream,
        run_acp_jsonrpc_stream_with_backend,
    };

    let empty_ws = tempfile::tempdir()?;
    let acp_args = AcpCliArgs {
        workdir: Some(empty_ws.path().to_path_buf()),
        model: Some(empty_ws.path().join("nonexistent_model_dir")),
        agent: "build".to_owned(),
        ide: "zed".to_owned(),
    };
    let req_line = r#"{"jsonrpc":"2.0","id":1,"method":"session/prompt","params":{"sessionId":"s1","prompt":"Explain main.rs"}}"#;

    // 1. Unconfigured backend MUST return JSON-RPC error instead of fake "Processed prompt (...)" echo!
    let mut unconf_out = Vec::new();
    let count = run_acp_jsonrpc_stream(
        Cursor::new(format!("{req_line}\n").into_bytes()),
        &mut unconf_out,
        &acp_args,
    )?;
    assert_eq!(count, 1);
    let unconf_json: serde_json::Value = serde_json::from_slice(&unconf_out)?;
    assert_eq!(
        unconf_json["error"]["code"],
        serde_json::Value::from(JSONRPC_ERR_BACKEND_EXECUTION),
        "WIRE: unconfigured `flm acp` MUST return JSON-RPC error instead of fake echo: {unconf_json}"
    );

    // 2. Attached backend MUST execute real ChatApp turn and stream real assistant response!
    let mock: Arc<dyn flm_chat::InferenceBackend> = Arc::new(flm_chat::MockBackend::new(
        vec!["Real ChatApp ACP answer".to_owned()],
        4096,
    ));
    let mut conf_out = Vec::new();
    let count_ok = run_acp_jsonrpc_stream_with_backend(
        Cursor::new(format!("{req_line}\n").into_bytes()),
        &mut conf_out,
        &acp_args,
        Some(mock),
    )?;
    assert_eq!(count_ok, 1);
    let out_str = String::from_utf8(conf_out)?;
    assert!(
        out_str.contains("Real ChatApp ACP answer") && !out_str.contains("Processed prompt ("),
        "WIRE: `flm acp` MUST stream real ChatApp output, got:\n{out_str}"
    );

    Ok(())
}
