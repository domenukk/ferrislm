#![forbid(unsafe_code)]
//! In-app model benchmarking FFI streaming API (`L115.B.1`).
//!
//! Exposes [`run_model_benchmark_stream`] and [`cancel_model_benchmark`] over the shared
//! [`flm_runtime::benchmark`] state machine (`Warmup -> Prefill -> DecodeToken -> Completed`)
//! with zero duplicated math.

use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

use flm_chat::ChatError;
pub use flm_runtime::{
    ModelBenchmarkConfig, ModelBenchmarkEvent, ModelBenchmarkPhaseProgress, ModelBenchmarkPreset,
    ModelBenchmarkReport, PhaseBreakdownEntry, ResidencyAndMemoryReceipt,
};
use tokio::sync::mpsc;

use crate::{
    frb_generated::StreamSink,
    state::{get_app, run_boundary_async, run_boundary_sync},
};

static BENCHMARK_CANCEL_FLAG: OnceLock<AtomicBool> = OnceLock::new();

fn global_cancel_flag() -> &'static AtomicBool {
    BENCHMARK_CANCEL_FLAG.get_or_init(|| AtomicBool::new(false))
}

/// Native in-process test sink for [`ModelBenchmarkEvent`] (`L115.B.1`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone)]
pub struct BenchmarkStreamSink {
    sender: mpsc::UnboundedSender<ModelBenchmarkEvent>,
}

impl BenchmarkStreamSink {
    /// Creates a connected `(BenchmarkStreamSink, mpsc::UnboundedReceiver<ModelBenchmarkEvent>)` pair.
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn channel() -> (Self, mpsc::UnboundedReceiver<ModelBenchmarkEvent>) {
        let (sender, rx) = mpsc::unbounded_channel();
        (Self { sender }, rx)
    }

    /// Appends an item to the test sink.
    #[flutter_rust_bridge::frb(ignore)]
    pub fn add(&self, value: ModelBenchmarkEvent) -> Result<(), String> {
        self.sender
            .send(value)
            .map_err(|err| format!("model benchmark stream sink closed: {err}"))
    }
}

async fn resolve_benchmark_backend_and_engine(
    config: &ModelBenchmarkConfig,
) -> (
    Option<std::sync::Arc<dyn flm_agent::InferenceBackend>>,
    Option<std::sync::Arc<flm_engine::Engine>>,
) {
    let active_backend = match get_app() {
        Ok(app) => {
            let trimmed_model = config.model_id.trim();
            let has_ready_catalogue_model = app
                .catalogue()
                .read()
                .await
                .get_model(trimmed_model)
                .is_some_and(|e| e.status.is_ready() && e.path.exists());
            let should_auto_mount = !trimmed_model.is_empty()
                && app.backend().caps().execution_path != flm_chat::ExecutionPath::Mock
                && (crate::state::get_local_backend().is_some() || has_ready_catalogue_model);
            if should_auto_mount {
                let probe_input = flm_chat::UserInput::text(String::new())
                    .with_model_override(trimmed_model.to_owned());
                crate::mount::ensure_target_model_mounted(&app, None, Some(&probe_input)).await;
            }
            Some(app.backend().clone())
        }
        Err(err) => {
            tracing::debug!("running model benchmark without mounted ChatApp backend: {err}");
            None
        }
    };
    let active_engine = crate::state::get_local_backend().map(|lb| lb.engine());
    (active_backend, active_engine)
}

/// Executes the unified model benchmark state machine (`Warmup -> Prefill -> DecodeToken -> Completed`)
/// and streams live [`ModelBenchmarkEvent`] frames to `sink` (`L115.B.1`).
///
/// # Errors
/// Returns [`ChatError`] if the benchmark fails or is cancelled.
pub async fn run_model_benchmark_stream(
    config: ModelBenchmarkConfig,
    sink: StreamSink<ModelBenchmarkEvent>,
) -> Result<(), ChatError> {
    run_boundary_async(|| async move {
        let cancel_flag = global_cancel_flag();
        cancel_flag.store(false, Ordering::Release);
        let (active_backend, active_engine) = resolve_benchmark_backend_and_engine(&config).await;
        let _report = flm_runtime::run_model_benchmark_with_engine(
            active_backend.as_ref(),
            active_engine.as_ref(),
            &config,
            cancel_flag,
            |event| match sink.add(event) {
                Ok(()) => true,
                Err(err) => {
                    tracing::debug!("benchmark event stream closed or failed: {err}");
                    false
                }
            },
        )
        .await
        .map_err(|err| ChatError::Internal {
            details: format!("model benchmark error: {err}"),
        })?;
        Ok(())
    })
    .await
}

/// Executes the benchmark and streams events to a native in-process channel (`L115.B.1`).
#[flutter_rust_bridge::frb(ignore)]
pub async fn run_model_benchmark_native(
    config: ModelBenchmarkConfig,
    sink: BenchmarkStreamSink,
) -> Result<ModelBenchmarkReport, ChatError> {
    run_boundary_async(|| async move {
        let cancel_flag = global_cancel_flag();
        cancel_flag.store(false, Ordering::Release);
        let (active_backend, active_engine) = resolve_benchmark_backend_and_engine(&config).await;
        let res = flm_runtime::run_model_benchmark_with_engine(
            active_backend.as_ref(),
            active_engine.as_ref(),
            &config,
            cancel_flag,
            |event| match sink.add(event) {
                Ok(()) => true,
                Err(err) => {
                    tracing::debug!("native benchmark event stream closed or failed: {err}");
                    false
                }
            },
        )
        .await
        .map_err(|err| ChatError::Internal {
            details: format!("model benchmark error: {err}"),
        });
        drop(active_engine);
        drop(active_backend);
        res
    })
    .await
}

/// Cancels any active in-app model benchmark run (`L115.B.1`).
///
/// # Errors
/// Returns [`ChatError`] only if a panic occurs across the FFI boundary.
pub fn cancel_model_benchmark() -> Result<bool, ChatError> {
    run_boundary_sync(|| {
        let flag = global_cancel_flag();
        let was_already_cancelled = flag.swap(true, Ordering::AcqRel);
        Ok(!was_already_cancelled)
    })
}

#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, serde::Deserialize)]
struct BenchmarkRunRpcPayload {
    model_id: String,
    preset_name: Option<String>,
    preset: Option<String>,
    prompt_tokens: Option<u32>,
    decode_tokens: Option<u32>,
    warmup_tokens: Option<u32>,
    warmup_runs: Option<u32>,
    prompt_text: Option<String>,
}

/// Executes a model benchmark from a JSON-encoded [`ModelBenchmarkConfig`] and returns the JSON array of [`ModelBenchmarkEvent`]s (`L168.A.2`).
///
/// # Errors
/// Returns an error string if the JSON payload is invalid or benchmark execution fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_benchmark_run_rpc_json(payload: &str) -> Result<String, String> {
    let parsed: BenchmarkRunRpcPayload = serde_json::from_str(payload)
        .map_err(|e| format!("Invalid benchmark run JSON payload: {e}"))?;
    let preset_name = match parsed.preset_name.or(parsed.preset) {
        Some(name) => name,
        None => crate::names::DEFAULT_BENCHMARK_PRESET_NAME.to_owned(),
    };
    let prompt_tokens = match parsed.prompt_tokens {
        Some(tokens) => tokens,
        None => crate::names::DEFAULT_BENCHMARK_PROMPT_TOKENS,
    };
    let decode_tokens = match parsed.decode_tokens {
        Some(tokens) => tokens,
        None => crate::names::DEFAULT_BENCHMARK_DECODE_TOKENS,
    };
    let warmup_tokens = match parsed.warmup_tokens.or(parsed.warmup_runs) {
        Some(tokens) => tokens,
        None => crate::names::DEFAULT_BENCHMARK_WARMUP_TOKENS,
    };
    let config = ModelBenchmarkConfig {
        model_id: parsed.model_id,
        preset_name,
        prompt_tokens,
        decode_tokens,
        warmup_tokens,
        prompt_text: parsed.prompt_text,
    };
    crate::domain_ffi::run_domain_rpc_async(async move {
        let (sink, mut rx) = BenchmarkStreamSink::channel();
        let _report = run_model_benchmark_native(config, sink)
            .await
            .map_err(|e| e.to_string())?;
        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        serde_json::to_string(&events).map_err(|e| e.to_string())
    })
}

/// Cancels any active model benchmark run and returns the JSON receipt (`L168.A.2`).
///
/// # Errors
/// Returns an error string if cancellation or JSON serialization fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn handle_benchmark_cancel_rpc_json() -> Result<String, String> {
    #[derive(serde::Serialize)]
    struct BenchmarkCancelReceiptWire {
        cancelled: bool,
        was_active: bool,
    }

    cancel_model_benchmark()
        .map_err(|e| e.to_string())
        .and_then(|was_active| {
            serde_json::to_string(&BenchmarkCancelReceiptWire {
                cancelled: true,
                was_active,
            })
            .map_err(|e| e.to_string())
        })
}
