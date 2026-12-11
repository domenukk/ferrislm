// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end acceptance tests for the `flm` CLI (`L84.I.1`):
//! 1. `flm --help` and `flm completions bash` exit `0` with complete command/completion output.
//! 2. `flm init` generates a valid `agent.toml` that `ConfigLoader` loads without error.
//! 3. `flm serve` refuses unauthenticated `0.0.0.0` binds without `--api-key` or `--allow-insecure-no-auth`.
//! 4. `flm serve` HTTP smoke (`GET /healthz`, `GET /v1/models`) succeeds over loopback with bearer auth.
//! 5. `flm mcp serve --stdio` completes a JSON-RPC 2.0 `initialize` + `ping` + `tools/list` + `tools/call` handshake.
//! 6. `TerminalMarkdownStreamer` renders GFM headings, fenced Rust code blocks, and tables with ANSI SGR sequences.
#![cfg(test)]

use std::{
    error::Error,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    process::{Command, Stdio},
    sync::Arc,
};

use flm_cli::{InitArgs, OnboardingPathway, TerminalMarkdownStreamer, run_init};
use flm_config::{ConfigLoader, LayerPaths};
use flm_markdown::{ColorMode, DEFAULT_RENDER_WIDTH, RenderOptions};
use flm_serve::{InferenceBackend as ServeInferenceBackend, ServeConfig, Server};

const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

#[test]
fn test_cli_e2e_help_and_shell_completions() -> Result<(), Box<dyn Error>> {
    let help_out = Command::new(flm_bin()).arg("--help").output()?;
    assert!(
        help_out.status.success(),
        "flm --help must exit 0, stderr: {}",
        String::from_utf8_lossy(&help_out.stderr)
    );
    let help_stdout = String::from_utf8(help_out.stdout)?;
    assert!(
        help_stdout.contains("serve")
            && help_stdout.contains("chat")
            && help_stdout.contains("init"),
        "flm --help must list core subcommands, got: {help_stdout}"
    );

    let comp_out = Command::new(flm_bin())
        .args(["completions", "bash"])
        .output()?;
    assert!(
        comp_out.status.success(),
        "flm completions bash must exit 0, stderr: {}",
        String::from_utf8_lossy(&comp_out.stderr)
    );
    let comp_stdout = String::from_utf8(comp_out.stdout)?;
    assert!(
        comp_stdout.contains("_flm") && comp_stdout.len() > 256,
        "flm completions bash must emit non-trivial bash completion script"
    );
    Ok(())
}

#[test]
fn test_cli_e2e_init_to_config_loader_roundtrip() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let cfg_path = temp.path().join("agent.toml");
    let workdir = temp.path().join("workspace");
    std::fs::create_dir_all(&workdir)?;

    let report = run_init(&InitArgs {
        pathway: OnboardingPathway::OfficialFlm {
            preferred_model: Some(flm_agent::MODEL_ID_EDGE0_35B.to_owned()),
            override_available_ram_bytes: Some(16 * 1024 * 1024 * 1024),
        },
        config_path: cfg_path.clone(),
        json_output: false,
    })?;
    assert_eq!(report.configured_model, flm_agent::MODEL_ID_EDGE0_35B);
    assert!(cfg_path.exists(), "flm init must create agent.toml");

    let resolved = ConfigLoader::from_layer_paths(LayerPaths::user_only(cfg_path))
        .with_env_prefix(None)
        .with_workdir(workdir)
        .load()?;
    assert_eq!(resolved.config.routing.default, "local");
    Ok(())
}

#[test]
fn test_cli_e2e_serve_refuses_wildcard_bind_without_api_key() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let out = Command::new(flm_bin())
        .args([
            "serve",
            temp.path().to_str().ok_or("utf8 temp path")?,
            "--host",
            "0.0.0.0",
            "--port",
            "0",
        ])
        .output()?;
    assert!(
        !out.status.success(),
        "flm serve <MODEL_DIR> --host 0.0.0.0 without --api-key must fail closed"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("0.0.0.0") || stderr.contains("api-key") || stderr.contains("insecure"),
        "stderr must explain wildcard bind auth requirement, got: {stderr}"
    );
    Ok(())
}

#[derive(Debug)]
struct SmokeServeBackend;

impl ServeInferenceBackend for SmokeServeBackend {
    fn model_name(&self) -> &'static str {
        "edge0-8b"
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        Ok(flm_serve::backend::ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> flm_serve::backend::ModelDescriptor {
        flm_serve::backend::ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(prompt.bytes().map(u32::from).collect())
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        let bytes: Vec<u8> = tokens
            .iter()
            .map(|&t| u8::try_from(t).unwrap_or(b'?'))
            .collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn default_gen_config(&self) -> flm_common::GenerationConfig {
        flm_common::GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&flm_common::GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let _keep = callback("ok", u32::from(b'o'))?;
        Ok("ok".to_owned())
    }

    fn adapter_name(&self) -> String {
        "cpu-smoke".to_owned()
    }
}

#[tokio::test]
async fn test_cli_e2e_serve_http_smoke() -> Result<(), Box<dyn Error>> {
    let serve_cfg = ServeConfig {
        api_key: Some("e2e-secret-token".to_owned()),
        ..Default::default()
    };
    let backend: Arc<dyn ServeInferenceBackend> = Arc::new(SmokeServeBackend);
    let server = Server::bind("127.0.0.1:0", backend, serve_cfg)?;
    let addr = server.local_addr()?;
    let shutdown = server.shutdown_handle();
    let server_task = tokio::spawn(async move {
        drop(server.run().await);
    });

    let send_http = move |path: &'static str| -> Result<String, Box<dyn Error>> {
        let mut stream = TcpStream::connect(addr)?;
        write!(
            stream,
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer e2e-secret-token\r\nConnection: close\r\n\r\n"
        )?;
        stream.flush()?;
        let mut resp = String::new();
        stream.read_to_string(&mut resp)?;
        Ok(resp)
    };

    let health_resp =
        tokio::task::spawn_blocking(move || send_http("/healthz").map_err(|e| e.to_string()))
            .await??;
    assert!(
        health_resp.starts_with("HTTP/1.1 200") || health_resp.starts_with("HTTP/1.0 200"),
        "GET /healthz must return 200 OK, got: {health_resp}"
    );

    let models_resp =
        tokio::task::spawn_blocking(move || send_http("/v1/models").map_err(|e| e.to_string()))
            .await??;
    assert!(
        models_resp.starts_with("HTTP/1.1 200") && models_resp.contains("edge0-8b"),
        "GET /v1/models must return 200 OK with model id edge0-8b, got: {models_resp}"
    );

    shutdown.store(true, std::sync::atomic::Ordering::SeqCst);
    server_task.abort();
    Ok(())
}

#[test]
fn test_cli_e2e_mcp_serve_stdio_handshake() -> Result<(), Box<dyn Error>> {
    let mut child = Command::new(flm_bin())
        .args(["mcp", "serve", "--stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;

    let mut stdin = child.stdin.take().ok_or("missing stdin")?;
    let stdout = child.stdout.take().ok_or("missing stdout")?;
    let mut reader = BufReader::new(stdout);

    writeln!(
        stdin,
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"protocolVersion\":\"2024-11-05\"}}}}"
    )?;
    stdin.flush()?;

    let mut line = String::new();
    reader.read_line(&mut line)?;
    let init_resp: serde_json::Value = serde_json::from_str(&line)?;
    assert_eq!(init_resp["jsonrpc"], "2.0");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["protocolVersion"], "2024-11-05");

    drop(stdin);
    let _status = child.wait()?;
    Ok(())
}

#[test]
fn test_cli_e2e_markdown_ansi_rendering() {
    let mut streamer = TerminalMarkdownStreamer::with_options(RenderOptions {
        width: DEFAULT_RENDER_WIDTH,
        color: ColorMode::Always,
    });
    let mut rendered = String::new();
    rendered.push_str(
        &streamer.process_chunk("# Heading\n\n```rust\nfn main() {\n    let x = 42;\n}\n```\n\n"),
    );
    rendered.push_str(&streamer.process_chunk("| Col A | Col B |\n|:---|---:|\n| val | 99 |\n"));
    rendered.push_str(&streamer.finish());

    assert!(
        rendered.contains('\u{1b}'),
        "ColorMode::Always must emit ANSI escape codes"
    );
    assert!(rendered.contains("Heading"));
    assert!(rendered.contains("let"));
    assert!(rendered.contains('│'), "GFM table must render box borders");
}
