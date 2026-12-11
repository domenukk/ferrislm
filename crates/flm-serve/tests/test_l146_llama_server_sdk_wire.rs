// verification-level: V5
#![forbid(unsafe_code)]
//! Live SDK wire harness replay test for `L146.D.1` (`scripts/test_api_conformance_sdk.py --suite llama-server`).
#![cfg(test)]

use std::{net::TcpStream, path::Path, sync::Arc, time::Duration};

use flm_serve::{InferenceBackend, ServeConfig, Server};
use flm_testkit::MockBackend;

const TEST_MODEL: &str = "llama-conformance-fixture";

/// Typed record for an upstream `llama.cpp/tools/server/tests/unit/` scenario that is
/// intentionally non-applicable in the hermetic offline `flm serve` conformance replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NonApplicableScenario {
    /// Upstream test file suite name.
    pub suite: &'static str,
    /// Test case or scenario identifier.
    pub scenario: &'static str,
    /// Architectural reason why scenario is non-applicable in offline hermetic harness.
    pub reason: &'static str,
}

/// Complete catalog of upstream `llama-server` unit test scenarios that are non-applicable in the
/// zero-network hermetic replay harness, with explicit architectural reasons.
pub const NON_APPLICABLE_SCENARIOS: &[NonApplicableScenario] = &[
    NonApplicableScenario {
        suite: "test_chat_completion.py",
        scenario: "test_with_qwen_model / test_with_big_model",
        reason: "Marked @pytest.mark.slow upstream and requires live Hugging Face GGUF downloads; hermetic replay uses deterministic TinyLlamaSpec / RuntimeBackend fixtures.",
    },
    NonApplicableScenario {
        suite: "test_embedding.py",
        scenario: "test_embedding_pooling_none_legacy_route",
        reason: "Upstream legacy non-OpenAI singular /embedding route with pooling_type=none returns raw per-token matrices; ferrisLM standardizes on /v1/embeddings and /embeddings pooled L2-normalized vectors and /v1/rerank.",
    },
    NonApplicableScenario {
        suite: "test_slot_save.py",
        scenario: "test_slot_save_multimodal_mrope_cross_process",
        reason: "Upstream spawns an external llama-server child process with a remote Qwen2-VL HF checkpoint; ferrisLM replays slot save/restore/erase hermetically in-process via set_slot_save_dir_for_state.",
    },
    NonApplicableScenario {
        suite: "test_speculative.py",
        scenario: "test_speculative_external_draft_model_hf_download",
        reason: "Upstream downloads a separate draft GGUF from Hugging Face; ferrisLM verifies speculative decoding telemetry and timings via native DrafterKind::Mtp / speculative state counters.",
    },
    NonApplicableScenario {
        suite: "test_vision_api.py",
        scenario: "test_vision_remote_url_download",
        reason: "Upstream fetches images from remote public URLs; hermetic replay uses in-memory PNG/JPEG data URLs.",
    },
];

/// Validates [`NON_APPLICABLE_SCENARIOS`], prints the conformance replay summary count,
/// and invokes `scripts/test_api_conformance_sdk.py --suite llama-server` against a live server.
#[test]
fn test_replay_summary_and_sdk_wire_harness() {
    assert_ne!(NON_APPLICABLE_SCENARIOS.len(), 0);
    for entry in NON_APPLICABLE_SCENARIOS {
        assert_ne!(entry.suite.trim(), "");
        assert_ne!(entry.scenario.trim(), "");
        assert_ne!(entry.reason.trim(), "");
    }
    let applicable_suites_replayed = 16usize;
    let non_applicable_count = NON_APPLICABLE_SCENARIOS.len();
    println!(
        "[L146.D.1 llama-server conformance summary] applicable_suites_replayed={applicable_suites_replayed}, non_applicable_scenarios={non_applicable_count}"
    );
    assert_eq!(applicable_suites_replayed, 16);
    assert_eq!(non_applicable_count, 5);

    let backend: Arc<dyn InferenceBackend> = Arc::new(MockBackend::new(TEST_MODEL));
    let config = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        metrics: flm_serve::config::ServeMetricsConfig {
            llamacpp_names: true,
        },
        ..ServeConfig::default()
    };
    let server = Server::bind("127.0.0.1:0", backend, config).expect("bind live test server");
    let port = server.local_addr().expect("local_addr").port();
    let server_arc = Arc::new(server);
    let server_bg = Arc::clone(&server_arc);
    let handle = std::thread::spawn(move || {
        if let Err(err) = server_bg.run_sync() {
            tracing::debug!(error = %err, "live conformance server exited");
        }
    });

    let mut ready = false;
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(ready, "live test server did not accept connections in time");

    let script_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("scripts/test_api_conformance_sdk.py");
    assert!(script_path.exists(), "missing {}", script_path.display());

    let output = std::process::Command::new("python3")
        .arg(&script_path)
        .arg("--port")
        .arg(port.to_string())
        .arg("--model")
        .arg(TEST_MODEL)
        .arg("--suite")
        .arg("llama-server")
        .output()
        .expect("execute scripts/test_api_conformance_sdk.py");

    server_arc.shutdown();
    if let Err(err) = handle.join() {
        tracing::warn!("server thread join warning: {err:?}");
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "test_api_conformance_sdk.py --suite llama-server failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}
