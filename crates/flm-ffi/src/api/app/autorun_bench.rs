#![forbid(unsafe_code)]
//! Optional on-device benchmark autorun harness triggered when `Documents/autorun_bench.json` is present (`L165.E.2`, `L165.G.1`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use flm_chat::{ChatApp, ChatEvent, PresetId, UserInput};
use flm_runtime::{ModelBenchmarkConfig, ModelBenchmarkEvent, ModelBenchmarkReport};

use crate::{
    api::{
        benchmark::{BenchmarkStreamSink, run_model_benchmark_native},
        deeplink::parse_deeplink_json,
    },
    names::{
        APPLE_DOCUMENTS_SUBDIR, AUTORUN_BENCH_FILE_NAME, BENCHMARK_PROGRESS_FILE_NAME,
        BENCHMARK_RECEIPTS_FILE_NAME, DEFAULT_BENCHMARK_DECODE_TOKENS,
        DEFAULT_BENCHMARK_PRESET_NAME, DEFAULT_BENCHMARK_PROMPT_TOKENS,
        DEFAULT_BENCHMARK_WARMUP_TOKENS, DIR_MODELS, ENV_HOME, MS_PER_SEC, TARGET_FLM_FFI,
    },
};

/// Lifecycle phase of an on-device autorun benchmark suite (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutorunSuiteStatus {
    /// Suite initialized and preparing model queue.
    Starting,
    /// Mounting the active model into the local engine.
    Mounting,
    /// Executing the prefill/decode benchmark pass on the active model.
    Benchmarking,
    /// Running the live chat verification prompt on the active model.
    VerifyingChat,
    /// All models and deeplink checks finished and receipts written to disk.
    Completed,
}

/// Input manifest read from `autorun_bench.json` (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutorunBenchmarkManifest {
    /// Ordered list of model IDs to mount, benchmark, verify, and tear down sequentially.
    pub models: Vec<String>,
    /// Optional override for benchmark prefill token count.
    #[serde(default)]
    pub prompt_tokens: Option<u32>,
    /// Optional override for benchmark decode token count.
    #[serde(default)]
    pub decode_tokens: Option<u32>,
    /// Optional override for benchmark warmup token count.
    #[serde(default)]
    pub warmup_tokens: Option<u32>,
    /// Optional chat prompt executed after the benchmark to verify live assistant generation.
    #[serde(default)]
    pub verify_prompt: Option<String>,
    /// Optional list of `flm://` deep-link URIs validated via [`parse_deeplink_json`] during the suite.
    #[serde(default)]
    pub deeplink_uris: Vec<String>,
}

/// Per-model mount, benchmark, and chat verification receipt (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutorunModelBenchmarkReceipt {
    /// Catalogued model identifier.
    pub model_id: String,
    /// Wall-clock duration spent mounting the model in milliseconds.
    pub mount_ms: f64,
    /// Error message if mounting failed.
    pub mount_error: Option<String>,
    /// Chat verification prompt if configured.
    pub verify_prompt: Option<String>,
    /// Concatenated assistant response from the chat verification turn.
    pub verify_output: Option<String>,
    /// Error message if the chat verification turn failed.
    pub verify_error: Option<String>,
    /// Complete [`ModelBenchmarkReport`] from [`run_model_benchmark_native`].
    pub benchmark_report: Option<ModelBenchmarkReport>,
    /// Concatenated token text emitted during benchmark decode steps.
    pub benchmark_decoded_text: Option<String>,
    /// Error message if the benchmark pass failed.
    pub benchmark_error: Option<String>,
}

/// Complete suite progress and final receipt persisted to `benchmark_progress.json` and `benchmark_receipts.json` (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutorunBenchmarkReceiptSuite {
    /// Current lifecycle status of the suite.
    pub status: AutorunSuiteStatus,
    /// Model currently being mounted/benchmarked (`None` once [`AutorunSuiteStatus::Completed`]).
    pub active_model: Option<String>,
    /// Per-model receipts in execution order.
    pub results: Vec<AutorunModelBenchmarkReceipt>,
    /// Validated `flm://` deep-link receipts produced by [`parse_deeplink_json`].
    #[serde(default)]
    pub deeplink_receipts: Vec<serde_json::Value>,
}

fn find_autorun_manifest_path(app: &ChatApp) -> Option<PathBuf> {
    let store_candidate = app.store_dir().join(AUTORUN_BENCH_FILE_NAME);
    if store_candidate.is_file() {
        return Some(store_candidate);
    }
    if let Some(home) = std::env::var_os(ENV_HOME) {
        let docs_candidate = PathBuf::from(home)
            .join(APPLE_DOCUMENTS_SUBDIR)
            .join(AUTORUN_BENCH_FILE_NAME);
        if docs_candidate.is_file() {
            return Some(docs_candidate);
        }
    }
    None
}

fn write_suite_json(dir: &Path, file_name: &str, suite: &AutorunBenchmarkReceiptSuite) {
    let path = dir.join(file_name);
    match serde_json::to_string_pretty(suite) {
        Ok(json) => {
            if let Err(err) = std::fs::write(&path, json) {
                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    path = %path.display(),
                    error = %err,
                    "failed writing autorun benchmark suite JSON"
                );
            }
        }
        Err(err) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                error = %err,
                "failed serializing autorun benchmark suite JSON"
            );
        }
    }
}

/// Writes the completed [`AutorunBenchmarkReceiptSuite`] to `benchmark_receipts.json` in `dir` (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
pub fn write_benchmark_receipts_json(dir: &Path, suite: &AutorunBenchmarkReceiptSuite) {
    write_suite_json(dir, BENCHMARK_RECEIPTS_FILE_NAME, suite);
}

fn evaluate_deeplink_uris(uris: &[String]) -> Vec<serde_json::Value> {
    let mut receipts = Vec::with_capacity(uris.len());
    for uri in uris {
        let raw_json = parse_deeplink_json(uri);
        match serde_json::from_str::<serde_json::Value>(&raw_json) {
            Ok(mut parsed) => {
                if let Some(obj) = parsed.as_object_mut() {
                    obj.insert("uri".to_owned(), serde_json::Value::String(uri.clone()));
                }
                receipts.push(parsed);
            }
            Err(err) => {
                #[derive(serde::Serialize)]
                struct DeeplinkEvalParseErrorWire<'a> {
                    uri: &'a str,
                    ok: bool,
                    error: String,
                }

                tracing::warn!(
                    target: TARGET_FLM_FFI,
                    uri = %uri,
                    error = %err,
                    "failed parsing JSON returned by parse_deeplink_json"
                );
                let err_wire = DeeplinkEvalParseErrorWire {
                    uri,
                    ok: false,
                    error: err.to_string(),
                };
                match serde_json::to_value(&err_wire) {
                    Ok(val) => receipts.push(val),
                    Err(ser_err) => {
                        tracing::error!(
                            target: TARGET_FLM_FFI,
                            error = %ser_err,
                            "failed serializing DeeplinkEvalParseErrorWire"
                        );
                    }
                }
            }
        }
    }
    receipts
}

async fn resolve_model_dir_for_autorun(app: &Arc<ChatApp>, model_id: &str) -> Option<PathBuf> {
    {
        let mut cat = app.catalogue().write().await;
        if let Err(err) = cat.scan_if_stale().await {
            tracing::debug!(
                target: TARGET_FLM_FFI,
                error = %err,
                "catalogue scan_if_stale note during autorun"
            );
        }
    }
    {
        let cat = app.catalogue().read().await;
        if let Some(entry) = cat.get_model(model_id)
            && entry.path.is_dir()
        {
            return Some(entry.path.clone());
        }
    }
    let candidate = app.store_dir().join(DIR_MODELS).join(model_id);
    if candidate.is_dir() {
        return Some(candidate);
    }
    if let Some(home) = std::env::var_os(ENV_HOME) {
        let docs_cand = PathBuf::from(home)
            .join(APPLE_DOCUMENTS_SUBDIR)
            .join(DIR_MODELS)
            .join(model_id);
        if docs_cand.is_dir() {
            return Some(docs_cand);
        }
    }
    None
}

async fn run_chat_verification_prompt(
    app: &Arc<ChatApp>,
    model_id: &str,
    prompt: &str,
) -> Result<String, String> {
    let conv_id = app
        .create(PresetId::assistant())
        .await
        .map_err(|err| format!("create conversation failed: {err}"))?;
    let input = UserInput::text(prompt.to_owned()).with_model_override(model_id.to_owned());
    crate::mount::ensure_target_model_mounted(app, Some(&conv_id), Some(&input)).await;
    let mut stream = app
        .send(conv_id, input)
        .await
        .map_err(|err| format!("send verification prompt failed: {err}"))?;
    let mut output = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text } => {
                output.push_str(&text);
            }
            ChatEvent::Error(err) => {
                return Err(format!("chat turn error: {err}"));
            }
            ChatEvent::Done { .. } => {
                break;
            }
            _ => {}
        }
    }
    Ok(output)
}

/// Executes the sequential multi-model benchmark, chat verification, deeplink validation,
/// and clean teardown suite, writing `benchmark_progress.json` and `benchmark_receipts.json` (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
pub async fn execute_autorun_suite(
    app: Arc<ChatApp>,
    output_dir: PathBuf,
    manifest: AutorunBenchmarkManifest,
) -> AutorunBenchmarkReceiptSuite {
    let deeplink_receipts = evaluate_deeplink_uris(&manifest.deeplink_uris);
    let mut suite = AutorunBenchmarkReceiptSuite {
        status: AutorunSuiteStatus::Starting,
        active_model: None,
        results: Vec::with_capacity(manifest.models.len()),
        deeplink_receipts,
    };
    write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);

    let prompt_tokens = match manifest.prompt_tokens {
        Some(v) => v,
        None => DEFAULT_BENCHMARK_PROMPT_TOKENS,
    };
    let decode_tokens = match manifest.decode_tokens {
        Some(v) => v,
        None => DEFAULT_BENCHMARK_DECODE_TOKENS,
    };
    let warmup_tokens = match manifest.warmup_tokens {
        Some(v) => v,
        None => DEFAULT_BENCHMARK_WARMUP_TOKENS,
    };

    for model_id in manifest.models {
        crate::mount::teardown_mounted_local_backend(&app).await;
        suite.status = AutorunSuiteStatus::Mounting;
        suite.active_model = Some(model_id.clone());
        write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);

        let mount_start = Instant::now();
        let mount_res = match resolve_model_dir_for_autorun(&app, &model_id).await {
            Some(model_dir) => Box::pin(crate::mount::mount_local_model_dir(&app, model_dir))
                .await
                .map_err(|err| err.to_string()),
            None => Err(format!("model directory not found for '{model_id}'")),
        };
        let mount_ms = mount_start.elapsed().as_secs_f64() * MS_PER_SEC;

        if let Err(mount_err) = mount_res {
            tracing::error!(
                target: TARGET_FLM_FFI,
                model_id = %model_id,
                error = %mount_err,
                "autorun benchmark failed mounting model"
            );
            suite.results.push(AutorunModelBenchmarkReceipt {
                model_id,
                mount_ms,
                mount_error: Some(mount_err),
                verify_prompt: manifest.verify_prompt.clone(),
                verify_output: None,
                verify_error: None,
                benchmark_report: None,
                benchmark_decoded_text: None,
                benchmark_error: None,
            });
            write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);
            crate::mount::teardown_mounted_local_backend(&app).await;
            continue;
        }

        suite.status = AutorunSuiteStatus::Benchmarking;
        write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);

        let bench_cfg = ModelBenchmarkConfig {
            model_id: model_id.clone(),
            preset_name: DEFAULT_BENCHMARK_PRESET_NAME.to_owned(),
            prompt_tokens,
            decode_tokens,
            warmup_tokens,
            prompt_text: None,
        };
        let (sink, mut rx) = BenchmarkStreamSink::channel();
        let bench_res = Box::pin(run_model_benchmark_native(bench_cfg, sink)).await;
        let mut decoded_text = String::new();
        loop {
            match rx.try_recv() {
                Ok(ModelBenchmarkEvent::DecodeToken { token_text, .. }) => {
                    decoded_text.push_str(&token_text);
                }
                Ok(_) => {}
                Err(
                    tokio::sync::mpsc::error::TryRecvError::Empty
                    | tokio::sync::mpsc::error::TryRecvError::Disconnected,
                ) => break,
            }
        }
        let (benchmark_report, benchmark_error) = match bench_res {
            Ok(rep) => (Some(rep), None),
            Err(err) => (None, Some(err.to_string())),
        };

        let (verify_output, verify_error) = match &manifest.verify_prompt {
            Some(prompt) => {
                suite.status = AutorunSuiteStatus::VerifyingChat;
                write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);
                match Box::pin(run_chat_verification_prompt(&app, &model_id, prompt)).await {
                    Ok(text) => (Some(text), None),
                    Err(err) => (None, Some(err)),
                }
            }
            None => (None, None),
        };

        suite.results.push(AutorunModelBenchmarkReceipt {
            model_id,
            mount_ms,
            mount_error: None,
            verify_prompt: manifest.verify_prompt.clone(),
            verify_output,
            verify_error,
            benchmark_report,
            benchmark_decoded_text: Some(decoded_text),
            benchmark_error,
        });
        write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);
        crate::mount::teardown_mounted_local_backend(&app).await;
    }

    suite.status = AutorunSuiteStatus::Completed;
    suite.active_model = None;
    write_suite_json(&output_dir, BENCHMARK_PROGRESS_FILE_NAME, &suite);
    write_benchmark_receipts_json(&output_dir, &suite);
    tracing::info!(
        target: TARGET_FLM_FFI,
        count = suite.results.len(),
        deeplinks = suite.deeplink_receipts.len(),
        "completed on-device autorun benchmark suite"
    );
    suite
}

/// Checks if `autorun_bench.json` is present in `Documents/` or `store_dir`, and if so spawns
/// the sequential on-device benchmark suite and returns `true` (`L165.G.1`).
#[flutter_rust_bridge::frb(ignore)]
pub fn maybe_spawn_autorun_bench(app: &Arc<ChatApp>) -> bool {
    let Some(manifest_path) = find_autorun_manifest_path(app) else {
        return false;
    };
    let raw = match std::fs::read_to_string(&manifest_path) {
        Ok(content) => content,
        Err(err) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                path = %manifest_path.display(),
                error = %err,
                "failed reading autorun_bench.json"
            );
            return false;
        }
    };
    let manifest: AutorunBenchmarkManifest = match serde_json::from_str(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            tracing::warn!(
                target: TARGET_FLM_FFI,
                path = %manifest_path.display(),
                error = %err,
                "failed parsing autorun_bench.json"
            );
            return false;
        }
    };
    if manifest.models.is_empty() && manifest.deeplink_uris.is_empty() {
        if let Err(err) = std::fs::remove_file(&manifest_path) {
            tracing::debug!(
                path = %manifest_path.display(),
                error = %err,
                "failed removing empty autorun manifest"
            );
        }
        return false;
    }
    let output_dir = manifest_path
        .parent()
        .map_or_else(|| app.store_dir().to_path_buf(), Path::to_path_buf);
    if let Err(err) = std::fs::remove_file(&manifest_path) {
        tracing::debug!(
            path = %manifest_path.display(),
            error = %err,
            "failed removing processed autorun manifest"
        );
    }
    let app_clone = Arc::clone(app);
    tokio::spawn(async move {
        Box::pin(execute_autorun_suite(app_clone, output_dir, manifest)).await;
    });
    true
}

/// Internal boot hook invoked by [`crate::api::app::init_app`] (`L165.G.1`).
pub(crate) fn spawn_autorun_benchmark_if_configured(app: &Arc<ChatApp>) -> bool {
    maybe_spawn_autorun_bench(app)
}
