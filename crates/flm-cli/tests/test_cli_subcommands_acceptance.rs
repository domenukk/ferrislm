// verification-level: V5
//! End-to-end acceptance suite for all 8 `flm` CLI subcommands (`L40.2`):
//! `inspect`, `run`, `verify`, `bench`, `download` (`get`), `chat`, `agent`, and `serve`.
//!
//! Every test invokes the compiled `flm` binary (`env!("CARGO_BIN_EXE_flm")`) against a
//! self-contained synthetic checkpoint or local HTTP server and asserts concrete output
//! invariants on stdout, stderr, disk artifacts, and HTTP responses (never just exit code).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use flm_cli::cmd::BenchmarkReport;
use flm_get::{
    LfsPointer, RepoTreeEntry, TreeEntryType, VerifiedManifest, constants::FILE_VERIFIED_MANIFEST,
};
use flm_serve::{
    ChatCompletionRequest, ChatCompletionResponse, IncomingChatMessage, ModelListResponse, Role,
};
use tempfile::TempDir;

/// Minimal expert slot count to keep test RSS well under the 1 GB limit (AGENTS.md §10).
const TEST_SLOTS_STR: &str = "16";
/// Timeout for subcommands running full prompt prefill across all tools on CPU in unoptimized debug builds.
const ACCEPTANCE_TIMEOUT: Duration = Duration::from_mins(2);

/// Path to the compiled `flm` binary under test.
const fn flm_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flm")
}

/// Creates a tiny 2-layer Bailing MoE checkpoint with tokenizer in a temporary directory.
fn setup_synthetic_checkpoint(prefix: &str) -> Result<TempDir, Box<dyn Error>> {
    let temp_dir = tempfile::Builder::new().prefix(prefix).tempdir()?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 2,
        ..Default::default()
    };
    let created = spec.create_in_dir(temp_dir.path())?;
    if created != temp_dir.path() {
        return Err("created checkpoint path mismatch".into());
    }
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size)?;
    Ok(temp_dir)
}

/// RAII wrapper around a spawned child process that guarantees termination and reaping on drop.
struct ChildProcessGuard {
    child: Child,
    reaped: bool,
}

impl ChildProcessGuard {
    const fn new(child: Child) -> Self {
        Self {
            child,
            reaped: false,
        }
    }

    fn terminate_and_wait(&mut self) {
        if self.reaped {
            return;
        }
        if let Err(err) = self.child.kill() {
            tracing::debug!("ChildProcessGuard kill notice: {err}");
        }
        match self.child.wait() {
            Ok(status) => {
                tracing::debug!("ChildProcessGuard reaped child with status: {status}");
            }
            Err(err) => {
                tracing::debug!("ChildProcessGuard wait error: {err}");
            }
        }
        self.reaped = true;
    }
}

impl Drop for ChildProcessGuard {
    fn drop(&mut self) {
        self.terminate_and_wait();
    }
}

/// Compute deterministic SHA-256 hex digest using the workspace `sha2` crate.
fn sha256_hex(data: &[u8]) -> Result<String, Box<dyn Error>> {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(data);
    let mut hex_out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        write!(hex_out, "{byte:02x}")?;
    }
    Ok(hex_out)
}

/// Builds a 4096-aligned safetensors byte vector so `flm download` writes it with zero extra padding.
fn build_4096_aligned_safetensors_shard() -> Vec<u8> {
    let header_prefix = br#"{"weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}}"#;
    let target_header_len = 4088usize;

    let mut header_bytes = Vec::with_capacity(target_header_len);
    header_bytes.extend_from_slice(header_prefix);
    header_bytes.resize(target_header_len, b' ');

    let mut shard = Vec::with_capacity(8 + target_header_len + 64);
    shard.extend_from_slice(&(target_header_len as u64).to_le_bytes());
    shard.extend_from_slice(&header_bytes);
    for i in 0..16u16 {
        shard.extend_from_slice(&f32::from(i).to_le_bytes());
    }
    shard
}

/// Subcommand 1 (`flm inspect <checkpoint>`):
/// Asserts exit code 0 and verifies stdout reports model architecture metadata, layer count,
/// tensor shapes / execution plans, safetensors inventory, and memory budget breakdown.
#[test]
fn test_subcommand_1_inspect_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_inspect_")?;
    let output = Command::new(flm_bin())
        .arg("inspect")
        .arg(checkpoint.path())
        .arg("--explain-arch")
        .output()?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "flm inspect failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );

    assert!(
        stdout.contains("Architecture Detection Explanation"),
        "stdout missing architecture detection explanation header:\n{stdout}"
    );
    assert!(
        stdout.contains("[Claimed]"),
        "stdout missing [Claimed] adapter line:\n{stdout}"
    );
    assert!(
        stdout.contains("Flm Model Inspection:"),
        "stdout missing inspection title:\n{stdout}"
    );
    assert!(
        stdout.contains("architecture") && stdout.contains("bailing_moe"),
        "stdout missing bailing_moe architecture metadata:\n{stdout}"
    );
    assert!(
        stdout.contains("Dimensions & Topology:"),
        "stdout missing Dimensions & Topology section:\n{stdout}"
    );
    assert!(
        stdout.contains("Layers:       2"),
        "stdout missing expected layer count (2):\n{stdout}"
    );
    assert!(
        stdout.contains("Vocab Size:   1024"),
        "stdout missing expected vocab size (1024):\n{stdout}"
    );
    assert!(
        stdout.contains("Layer Execution Plans (2 total):"),
        "stdout missing layer execution plans header:\n{stdout}"
    );
    assert!(
        stdout.contains("Layer 00:") && stdout.contains("Layer 01:"),
        "stdout missing individual layer plan rows:\n{stdout}"
    );
    assert!(
        stdout.contains("Safetensors Inventory:") && stdout.contains("Tensors:"),
        "stdout missing Safetensors Inventory tensor count:\n{stdout}"
    );
    assert!(
        stdout.contains("File Size:") && stdout.contains("GB"),
        "stdout missing File Size in GB:\n{stdout}"
    );
    assert!(
        stdout.contains("Memory Budget Breakdown:"),
        "stdout missing Memory Budget Breakdown section:\n{stdout}"
    );
    Ok(())
}

/// Subcommand 2 (`flm run <checkpoint> --prompt "..." --max-tokens N`):
/// Asserts exit code 0 and verifies stdout contains startup banner details (`ExecutionPlan`)
/// and generated token output.
#[test]
fn test_subcommand_2_run_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_run_")?;
    let output = Command::new(flm_bin())
        .arg("--backend")
        .arg("cpu")
        .arg("--no-prerouter")
        .arg("run")
        .arg(checkpoint.path())
        .arg("--prompt")
        .arg("Hello ferrisLM")
        .arg("--max-tokens")
        .arg("4")
        .arg("--slots")
        .arg(TEST_SLOTS_STR)
        .arg("--greedy")
        .output()?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "flm run failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );

    assert!(
        !stdout.contains("ExecutionPlan:") && !stdout.contains("FitPlan:"),
        "non-verbose flm run stdout must be pure model output without debug banners:\n{stdout}"
    );
    assert!(
        !stdout.trim().is_empty(),
        "generated token output should not be empty:\n{stdout}"
    );

    let verbose_output = Command::new(flm_bin())
        .arg("-v")
        .arg("run")
        .arg(checkpoint.path())
        .arg("--prompt")
        .arg("Hello ferrisLM")
        .arg("--max-tokens")
        .arg("2")
        .arg("--slots")
        .arg(TEST_SLOTS_STR)
        .arg("--greedy")
        .output()?;
    assert!(verbose_output.status.success());
    let verbose_stderr = String::from_utf8_lossy(&verbose_output.stderr);
    assert!(
        verbose_stderr.contains("ExecutionPlan: class="),
        "verbose stderr missing ExecutionPlan debug banner:\n{verbose_stderr}"
    );
    assert!(
        verbose_stderr.contains(&format!("slot_pool_size={TEST_SLOTS_STR}")),
        "verbose stderr missing overridden slot_pool_size:\n{verbose_stderr}"
    );
    assert!(
        verbose_stderr.contains("kv_budget_bytes="),
        "verbose stderr missing kv_budget_bytes:\n{verbose_stderr}"
    );
    Ok(())
}

/// Subcommand 3 (`flm verify <checkpoint>`):
/// Asserts exit code 0 and verifies stdout reports layer parity verification metrics
/// (`InputNorm Rel-L2`, `Residual Rel-L2`, `GPU Rel-L2`, `MATCH`, and `Parity Verification Result: PASS`).
#[test]
fn test_subcommand_3_verify_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_verify_")?;
    let output = Command::new(flm_bin())
        .arg("verify")
        .arg(checkpoint.path())
        .output()?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "flm verify failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );

    assert!(
        stdout.contains("Layer")
            && stdout.contains("InputNorm Rel-L2")
            && stdout.contains("Residual Rel-L2")
            && stdout.contains("GPU Rel-L2"),
        "stdout missing layer parity table headers:\n{stdout}"
    );
    assert!(
        stdout.contains("00") && stdout.contains("01") && stdout.contains("MATCH"),
        "stdout missing per-layer parity rows:\n{stdout}"
    );
    assert!(
        stdout.contains("Parity Verification Result: PASS"),
        "stdout missing PASS verification summary:\n{stdout}"
    );
    assert!(
        stdout.contains("all 2 layers within tolerance"),
        "stdout missing verified layer count confirmation:\n{stdout}"
    );
    Ok(())
}

/// Subcommand 4 (`flm bench <checkpoint> --prompt ... --tokens 4`):
/// Asserts exit code 0 and verifies both human-readable table output and `--json` output contain
/// measured throughput (`tok/s`), prefill latency (`ms`), peak RSS (`MB`), and expert cache hit rate.
#[test]
fn test_subcommand_4_bench_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_bench_")?;
    let prompt_8_tokens = "One two three four five six seven eight";

    // Part A: Human-readable tabular benchmark output
    let table_out = Command::new(flm_bin())
        .arg("--backend")
        .arg("cpu")
        .arg("--no-prerouter")
        .arg("bench")
        .arg(checkpoint.path())
        .arg("--prompt")
        .arg(prompt_8_tokens)
        .arg("--tokens")
        .arg("4")
        .arg("--slots")
        .arg(TEST_SLOTS_STR)
        .output()?;

    let table_stdout = String::from_utf8_lossy(&table_out.stdout);
    let table_stderr = String::from_utf8_lossy(&table_out.stderr);
    assert!(
        table_out.status.success(),
        "flm bench (table) failed with status {:?}\nstdout:\n{table_stdout}\nstderr:\n{table_stderr}",
        table_out.status.code()
    );

    assert!(
        table_stdout.contains("Flm Inference Benchmark:"),
        "bench stdout missing benchmark header:\n{table_stdout}"
    );
    assert!(
        table_stdout.contains("Prefill Throughput:")
            && table_stdout.contains("tok/s")
            && table_stdout.contains("ms"),
        "bench stdout missing prefill throughput (tok/s) and latency (ms):\n{table_stdout}"
    );
    assert!(
        table_stdout.contains("Decode Throughput:") && table_stdout.contains("tok/s"),
        "bench stdout missing decode throughput (tok/s):\n{table_stdout}"
    );
    assert!(
        table_stdout.contains("Peak Host RSS:") && table_stdout.contains("MB"),
        "bench stdout missing Peak Host RSS (MB):\n{table_stdout}"
    );
    assert!(
        table_stdout.contains("Expert LRU Hit Rate:") && table_stdout.contains('%'),
        "bench stdout missing Expert LRU Hit Rate (%):\n{table_stdout}"
    );

    // Part B: Structured JSON benchmark output
    let json_out = Command::new(flm_bin())
        .arg("--json")
        .arg("--backend")
        .arg("cpu")
        .arg("--no-prerouter")
        .arg("bench")
        .arg(checkpoint.path())
        .arg("--prompt")
        .arg(prompt_8_tokens)
        .arg("--tokens")
        .arg("4")
        .arg("--slots")
        .arg(TEST_SLOTS_STR)
        .output()?;

    let json_stdout = String::from_utf8_lossy(&json_out.stdout);
    let json_stderr = String::from_utf8_lossy(&json_out.stderr);
    assert!(
        json_out.status.success(),
        "flm bench (json) failed with status {:?}\nstdout:\n{json_stdout}\nstderr:\n{json_stderr}",
        json_out.status.code()
    );

    let report: BenchmarkReport = serde_json::from_str(&json_stdout)?;
    assert!(
        report.prefill_tok_per_sec > 0.0,
        "expected positive prefill_tok_per_sec, got {}",
        report.prefill_tok_per_sec
    );
    assert!(
        report.prefill_latency_ms >= 0.0,
        "expected non-negative prefill_latency_ms, got {}",
        report.prefill_latency_ms
    );
    assert!(
        report.decode_tok_per_sec > 0.0,
        "expected positive decode_tok_per_sec, got {}",
        report.decode_tok_per_sec
    );
    assert!(
        report.peak_host_rss_bytes > 0,
        "expected positive peak_host_rss_bytes, got {}",
        report.peak_host_rss_bytes
    );
    assert!(
        (0.0..=1.0).contains(&report.expert_cache_hit_rate),
        "expected expert_cache_hit_rate in 0.0..=1.0, got {}",
        report.expert_cache_hit_rate
    );
    assert!(
        report.provenance.is_populated(),
        "expected populated provenance metadata in BenchmarkReport"
    );
    Ok(())
}

/// Lightweight HTTP server handler for testing `flm download` (`flm-get`).
fn serve_mock_hf_hub(
    listener: &TcpListener,
    stop_flag: &AtomicBool,
    tree_json: &str,
    config_bytes: &[u8],
    shard_bytes: &[u8],
) {
    while !stop_flag.load(Ordering::Relaxed) {
        let accept_res = listener.accept();
        let (mut stream, peer_addr) = match accept_res {
            Ok(pair) => pair,
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            Err(err) => {
                if !stop_flag.load(Ordering::Relaxed) {
                    tracing::debug!("Mock HF server accept error: {err}");
                }
                break;
            }
        };
        if peer_addr.ip().is_unspecified() {
            tracing::debug!("Received connection from unspecified peer address");
        }

        if let Err(err) = stream.set_nonblocking(false) {
            tracing::debug!("Failed setting stream blocking mode: {err}");
            continue;
        }
        if let Err(err) = stream.set_read_timeout(Some(Duration::from_secs(2))) {
            tracing::debug!("Failed setting stream timeout: {err}");
            continue;
        }

        let mut reader = BufReader::new(&stream);
        let mut request_line = String::new();
        let read_res = reader.read_line(&mut request_line);
        if read_res.is_err() || request_line.is_empty() {
            continue;
        }

        // Drain remaining HTTP headers
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                Err(err) => {
                    tracing::debug!("header read_line error: {err}");
                    break;
                }
            }
        }

        let parts: Vec<&str> = request_line.split_whitespace().collect();
        let path = parts.get(1).copied().unwrap_or("");

        let (status_line, content_type, body): (&str, &str, &[u8]) =
            if path.starts_with("/api/models/") {
                ("HTTP/1.1 200 OK", "application/json", tree_json.as_bytes())
            } else if path.ends_with("/config.json") {
                ("HTTP/1.1 200 OK", "application/octet-stream", config_bytes)
            } else if path.ends_with("/model.safetensors") {
                ("HTTP/1.1 200 OK", "application/octet-stream", shard_bytes)
            } else {
                ("HTTP/1.1 404 Not Found", "text/plain", b"not found")
            };

        let header = format!(
            "{status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        if let Err(err) = stream.write_all(header.as_bytes()) {
            tracing::debug!("Mock server header write error: {err}");
            continue;
        }
        if let Err(err) = stream.write_all(body) {
            tracing::debug!("Mock server body write error: {err}");
            continue;
        }
        if let Err(err) = stream.flush() {
            tracing::debug!("Mock server flush error: {err}");
        }
    }
}

/// Subcommand 5 (`flm get` / `flm download`):
/// Starts a local HTTP server (`std::net::TcpListener` on `127.0.0.1:0`) serving a mock Hugging Face
/// repo manifest and LFS shard. Asserts exit code 0, stdout download completion and SHA-256
/// verification messages, and verifies downloaded files exist on disk with exact content.
#[test]
fn test_subcommand_5_get_download_acceptance() -> Result<(), Box<dyn Error>> {
    let config_bytes = br#"{"architectures":["BailingMoeForCausalLM"],"model_type":"bailing_moe","hidden_size":64,"num_hidden_layers":2,"vocab_size":1024}"#.to_vec();
    let shard_bytes = build_4096_aligned_safetensors_shard();
    let shard_sha256 = sha256_hex(&shard_bytes)?;

    let config_oid = flm_get::compute_git_blob_sha1_hex(&config_bytes);
    let shard_oid = flm_get::compute_git_blob_sha1_hex(&shard_bytes);

    let entries = vec![
        RepoTreeEntry {
            entry_type: TreeEntryType::File,
            oid: config_oid,
            size: config_bytes.len() as u64,
            path: "config.json".to_owned(),
            lfs: None,
        },
        RepoTreeEntry {
            entry_type: TreeEntryType::File,
            oid: shard_oid,
            size: shard_bytes.len() as u64,
            path: "model.safetensors".to_owned(),
            lfs: Some(LfsPointer {
                oid: shard_sha256.clone(),
                size: shard_bytes.len() as u64,
                pointer_size: Some(130),
            }),
        },
    ];
    let tree_json = serde_json::to_string(&entries)?;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let port = listener.local_addr()?.port();

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    let config_clone = config_bytes.clone();
    let shard_clone = shard_bytes.clone();
    let server_thread = std::thread::spawn(move || {
        serve_mock_hf_hub(
            &listener,
            &stop_clone,
            &tree_json,
            &config_clone,
            &shard_clone,
        );
    });

    let models_dir = tempfile::Builder::new()
        .prefix("flm_acc_get_models_")
        .tempdir()?;

    let repo_url = format!("http://127.0.0.1:{port}/testowner/testrepo/tree/main");

    // First run: full repository download + streaming SHA-256 verification
    let output = Command::new(flm_bin())
        .arg("download")
        .arg(&repo_url)
        .arg("--models-dir")
        .arg(models_dir.path())
        .output()?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "flm download failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status.code()
    );

    assert!(
        stdout.contains("Downloading testowner/testrepo (revision: main)"),
        "stdout missing downloading banner:\n{stdout}"
    );
    assert!(
        stdout.contains("Fetching repository manifest for testowner/testrepo"),
        "stdout missing manifest fetch line:\n{stdout}"
    );
    assert!(
        stdout.contains("Download complete: 2 files"),
        "stdout missing download completion summary:\n{stdout}"
    );

    // Verify downloaded files on disk match exact bytes served
    let repo_dir = models_dir.path().join("testrepo");
    let disk_config = std::fs::read(repo_dir.join("config.json"))?;
    let disk_shard = std::fs::read(repo_dir.join("model.safetensors"))?;
    assert_eq!(
        disk_config, config_bytes,
        "downloaded config.json content mismatch"
    );
    assert_eq!(
        disk_shard, shard_bytes,
        "downloaded model.safetensors content mismatch"
    );

    // Verify sidecar manifest recorded verified SHA-256 digest
    let manifest_path = repo_dir.join(FILE_VERIFIED_MANIFEST);
    let manifest_bytes = std::fs::read(&manifest_path)?;
    let verified: VerifiedManifest = serde_json::from_slice(&manifest_bytes)?;
    let shard_rec = verified
        .files
        .get("model.safetensors")
        .ok_or("manifest entry for model.safetensors missing")?;
    assert_eq!(
        shard_rec.sha256.as_deref(),
        Some(shard_sha256.as_str()),
        "verified manifest SHA-256 mismatch"
    );

    // Remove sidecar manifest and re-run to exercise on-disk SHA-256 verification reporting
    std::fs::remove_file(&manifest_path)?;
    let verify_output = Command::new(flm_bin())
        .arg("download")
        .arg(&repo_url)
        .arg("--models-dir")
        .arg(models_dir.path())
        .output()?;

    let verify_stdout = String::from_utf8_lossy(&verify_output.stdout);
    assert!(
        verify_output.status.success(),
        "second flm download failed:\n{verify_stdout}"
    );
    assert!(
        verify_stdout.contains("Verifying SHA-256 for model.safetensors: 100.0%"),
        "stdout missing explicit SHA-256 verification progress line:\n{verify_stdout}"
    );
    assert!(
        verify_stdout.contains("Download complete: 2 files"),
        "stdout missing download completion on verify pass:\n{verify_stdout}"
    );

    stop_flag.store(true, Ordering::Relaxed);
    if let Err(err) = server_thread.join() {
        return Err(format!("mock server thread panicked: {err:?}").into());
    }
    Ok(())
}

fn wait_with_output_timeout(
    mut child: Child,
    timeout: Duration,
) -> Result<(std::process::ExitStatus, String, String), Box<dyn Error>> {
    drop(child.stdin.take());
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stdout_pipe.take()
            && let Err(e) = p.read_to_end(&mut buf)
        {
            tracing::debug!("stdout read error: {e}");
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let stderr_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut p) = stderr_pipe.take()
            && let Err(e) = p.read_to_end(&mut buf)
        {
            tracing::debug!("stderr read error: {e}");
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if start.elapsed() >= timeout {
            if let Err(e) = child.kill() {
                tracing::debug!("kill timed-out child error: {e}");
            }
            let s = child.wait()?;
            let out = stdout_thread
                .join()
                .map_err(|e| format!("stdout thread panicked: {e:?}"))?;
            let err = stderr_thread
                .join()
                .map_err(|e| format!("stderr thread panicked: {e:?}"))?;
            return Err(format!(
                "child timed out after {:?} (status {:?})\nstdout:\n{out}\nstderr:\n{err}",
                timeout,
                s.code()
            )
            .into());
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    let out = stdout_thread
        .join()
        .map_err(|e| format!("stdout thread panicked: {e:?}"))?;
    let err = stderr_thread
        .join()
        .map_err(|e| format!("stderr thread panicked: {e:?}"))?;
    Ok((status, out, err))
}

/// Subcommand 6 (`flm chat`):
/// Runs `flm chat` in single-turn piped stdin mode against the synthetic checkpoint.
/// Asserts exit code 0 and verifies stdout contains the assistant response turn and clean exit.
#[test]
fn test_subcommand_6_chat_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_chat_")?;
    let mut child = Command::new(flm_bin())
        .current_dir(checkpoint.path())
        .arg("--backend")
        .arg("cpu")
        .arg("--no-prerouter")
        .arg("chat")
        .arg(checkpoint.path())
        .arg("--ephemeral")
        .arg("--max-tokens")
        .arg("4")
        .arg("--slots")
        .arg(TEST_SLOTS_STR)
        .arg("--greedy")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    if let Some(stdin) = child.stdin.as_mut() {
        stdin.write_all(b"Hello assistant\nexit\n")?;
        stdin.flush()?;
    }

    let (status, stdout, stderr) = wait_with_output_timeout(child, ACCEPTANCE_TIMEOUT)?;
    assert!(
        status.success(),
        "flm chat failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status.code()
    );

    assert!(
        stdout.contains("Flm Chat Session"),
        "chat stdout missing session header:\n{stdout}"
    );
    assert!(
        stdout.contains("Mode: Ephemeral"),
        "chat stdout missing ephemeral mode notice:\n{stdout}"
    );
    assert!(
        stdout.contains("Ready!"),
        "chat stdout missing Ready! confirmation:\n{stdout}"
    );
    assert!(
        stdout.contains("Assistant: "),
        "chat stdout missing Assistant response turn prefix:\n{stdout}"
    );
    assert!(
        stdout.contains("Goodbye!"),
        "chat stdout missing Goodbye! clean exit confirmation:\n{stdout}"
    );
    Ok(())
}

/// Subcommand 7 (`flm agent`):
/// Runs `flm agent` in single-turn piped stdin mode with a sandboxed working directory.
/// Asserts exit code 0 and verifies stdout contains structured agent session banners,
/// sandbox directory path, agent response turn, and clean termination.
#[test]
fn test_subcommand_7_agent_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_agent_")?;
    let sandbox_dir = tempfile::Builder::new()
        .prefix("flm_acc_agent_sandbox_")
        .tempdir()?;

    let mut child = Command::new(flm_bin())
        .current_dir(sandbox_dir.path())
        .arg("--backend")
        .arg("cpu")
        .arg("--no-prerouter")
        .arg("agent")
        .arg(checkpoint.path())
        .arg("--workdir")
        .arg(sandbox_dir.path())
        .arg("--ephemeral")
        .arg("--max-tokens")
        .arg("4")
        .arg("--greedy")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    if let Some(stdin) = child.stdin.as_mut() {
        stdin.write_all(b"Inspect workspace status\nexit\n")?;
        stdin.flush()?;
    }

    let (status, stdout, stderr) = wait_with_output_timeout(child, ACCEPTANCE_TIMEOUT)?;
    assert!(
        status.success(),
        "flm agent failed with status {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status.code()
    );

    assert!(
        stdout.contains("Flm Agent Session"),
        "agent stdout missing session header:\n{stdout}"
    );
    assert!(
        stdout.contains("Sandbox:") && stdout.contains(&sandbox_dir.path().display().to_string()),
        "agent stdout missing Sandbox directory header:\n{stdout}"
    );
    assert!(
        stdout.contains("Mode: Ephemeral"),
        "agent stdout missing ephemeral mode notice:\n{stdout}"
    );
    assert!(
        stdout.contains("Agent:"),
        "agent stdout missing structured Agent response header:\n{stdout}"
    );
    assert!(
        stdout.contains("Goodbye!"),
        "agent stdout missing Goodbye! clean exit confirmation:\n{stdout}"
    );
    Ok(())
}

/// Sends a raw HTTP/1.1 request over `TcpStream` and returns `(status_line, response_body)`.
fn try_send_http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> std::io::Result<(String, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_mins(1)))?;

    let payload = body.unwrap_or("");
    let request = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };

    stream.write_all(request.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let status_bytes = reader.read_line(&mut status_line)?;
    if status_bytes == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "empty HTTP status line",
        ));
    }

    // Drain response headers
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }

    let mut resp_body = String::new();
    let body_bytes = reader.read_to_string(&mut resp_body)?;
    if body_bytes != resp_body.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "body byte length mismatch",
        ));
    }
    Ok((status_line, resp_body))
}

/// Waits until `flm serve` is listening on `port` and responds with HTTP 200 to `GET /v1/models`.
fn wait_for_server_ready(
    port: u16,
    timeout: Duration,
) -> Result<ModelListResponse, Box<dyn Error>> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        match try_send_http_request(port, "GET", "/v1/models", None) {
            Ok((status, body)) if status.contains("200 OK") => {
                match serde_json::from_str::<ModelListResponse>(&body) {
                    Ok(models) => return Ok(models),
                    Err(err) => tracing::debug!("models json parse pending: {err}"),
                }
            }
            Ok((status, _)) => tracing::debug!("server responded with non-200 status: {status}"),
            Err(err) => tracing::debug!("server not ready yet: {err}"),
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err(format!("flm serve on port {port} did not become ready within {timeout:?}").into())
}

/// Helper to extract expected model name from checkpoint directory path.
fn expected_model_id(checkpoint_path: &Path) -> String {
    checkpoint_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("edge0-8b")
        .to_owned()
}

/// Subcommand 8 (`flm serve`):
/// Spawns `flm serve --port <ephemeral_port>` in the background on the synthetic checkpoint.
/// Polls `GET /v1/models` and `POST /v1/chat/completions`, asserts HTTP 200 and valid typed JSON
/// response bodies containing the model ID and generated completion text, and cleanly terminates
/// the child process.
#[test]
fn test_subcommand_8_serve_acceptance() -> Result<(), Box<dyn Error>> {
    let checkpoint = setup_synthetic_checkpoint("flm_acc_serve_")?;
    let expected_id = expected_model_id(checkpoint.path());

    // Reserve an available ephemeral port
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        listener.local_addr()?.port()
    };

    let child = Command::new(flm_bin())
        .env("XDG_CONFIG_HOME", checkpoint.path())
        .env("FLM_CONFIG_DIR", checkpoint.path())
        .arg("--backend")
        .arg("cpu")
        .arg("--no-prerouter")
        .arg("serve")
        .arg(checkpoint.path())
        .arg("--port")
        .arg(port.to_string())
        .arg("--slots")
        .arg(TEST_SLOTS_STR)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;

    let mut guard = ChildProcessGuard::new(child);

    // 1. Poll GET /v1/models until ready and verify model list payload
    let models = wait_for_server_ready(port, Duration::from_secs(20))?;
    assert_eq!(models.object, "list");
    assert!(!models.data.is_empty());
    let served_model = models
        .data
        .iter()
        .find(|m| m.id == expected_id)
        .ok_or("missing expected served model entry")?;
    assert_eq!(served_model.object, "model");

    // 2. POST /v1/chat/completions and verify completion response
    let chat_req = ChatCompletionRequest {
        model: Some(expected_id.clone()),
        messages: vec![IncomingChatMessage::user("Hello server")],
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        max_tokens: Some(4),
        max_completion_tokens: None,
        stream: Some(false),
        n: None,
        logit_bias: None,
        seed: Some(42),
        greedy: Some(true),
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        response_format: None,
        enable_thinking: Some(false),
        ..Default::default()
    };
    let req_json = serde_json::to_string(&chat_req)?;
    let (status_line, resp_body) =
        try_send_http_request(port, "POST", "/v1/chat/completions", Some(&req_json))?;

    assert!(
        status_line.contains("200 OK"),
        "POST /v1/chat/completions failed: {status_line}\nbody:\n{resp_body}"
    );

    let completion: ChatCompletionResponse = serde_json::from_str(&resp_body)?;
    assert_eq!(completion.object, "chat.completion");
    assert_eq!(completion.model, expected_id);
    assert_eq!(completion.choices.len(), 1);
    let choice = completion.choices.first().ok_or("missing choice")?;
    assert_eq!(choice.message.role, Role::Assistant);
    let content = choice
        .message
        .content
        .as_deref()
        .ok_or("assistant completion message content should be present")?;
    assert!(
        !content.is_empty(),
        "assistant completion message content should not be empty"
    );
    assert!(
        completion.usage.completion_tokens > 0,
        "expected positive completion token count in usage info"
    );

    // Cleanly terminate child server process
    guard.terminate_and_wait();
    Ok(())
}
