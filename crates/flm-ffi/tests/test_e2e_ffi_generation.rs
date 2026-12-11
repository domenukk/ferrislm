// verification-level: V5
#![forbid(unsafe_code)]
//! `L149.E.1`: the app FFI answers a known fact on every local checkpoint.
//!
//! Each row mounts the checkpoint with `flm_ffi::mount::mount_local_model_dir`, the path the app
//! takes, and asks the question in two fresh conversations. The streamed answer must name the
//! fact, leak no template, role, tool or think tags, end with a `ChatEvent::Done` whose reason is
//! `Stop`, and repeat exactly. The FFI picks its own device (`backend_order_for_target`: Vulkan
//! first on native targets) and has no CPU selector, so its rows run on Vulkan; on a software
//! Vulkan device it decodes models deeper than eight layers on the CPU (`mount.rs`).
//! Checkpoints are discovered by `flm_testkit::e2e_models`; set `FLM_E2E_REQUIRE_MODELS=1` to
//! fail when none is present. Real checkpoints need an optimised build:
//! `cargo test --release -p flm-ffi --test test_e2e_ffi_generation`.
#![cfg(test)]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use flm_chat::{ChatApp, ChatEvent, FinishReason, PresetId, ThinkingMode, UserInput};
use flm_ffi::{
    api::{AppConfig, init_app},
    mount::{
        ensure_target_model_mounted, mount_local_model_dir, shared_compute_device,
        teardown_mounted_local_backend,
    },
    state::get_app,
};
use flm_testkit::e2e_models::{
    E2eBackend, E2eMatrix, E2eModel, ENV_E2E_MODELS, ENV_E2E_MODELS_DIR, FACT_ANSWER,
    FACT_MAX_TOKENS, FACT_PROMPT, check_repeatable,
};
use serde::Deserialize;

const ENTRY_POINT: &str = "flm-ffi (app)";
const FIXTURE_MANIFEST_FILE: &str = "fixture_manifest.json";
const DEFAULT_COMPACT_CHECKPOINT_REL: &str = "../../models/qwen3.5-0.8b";
const TOKENIZER_FILE: &str = "tokenizer.json";
const SAFETENSORS_EXT: &str = "safetensors";
const MAX_CPU_REF_WEIGHT_BYTES: u64 = 256 * 1024 * 1024;
const RAW_PIECE_MARKERS: [char; 3] = ['\u{FFFD}', '\u{0120}', '\u{2581}'];
const SOFTWARE_VULKAN_MARKERS: [&str; 3] = ["llvmpipe", "lavapipe", "swiftshader"];
/// Stack for the test thread and runtime workers; model loading recurses deeply.
const THREAD_STACK_BYTES: usize = 32 * 1024 * 1024;
const RUNTIME_WORKER_THREADS: usize = 2;

const fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct TokenizerAddedTokens {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    #[serde(default = "default_true")]
    special: bool,
}

/// Sends the question in a fresh conversation and returns the streamed answer.
async fn ask(app: &Arc<ChatApp>) -> Result<String, String> {
    let conversation = app
        .create(PresetId::assistant())
        .await
        .map_err(|err| format!("create a conversation: {err}"))?;
    let mut input = UserInput::text(FACT_PROMPT);
    input.enable_thinking = Some(false);
    ensure_target_model_mounted(app, Some(&conversation), Some(&input)).await;
    let mut stream = app
        .send(conversation, input)
        .await
        .map_err(|err| format!("send the question: {err}"))?;
    let mut answer = String::new();
    while let Some(event) = stream.next().await {
        match event {
            ChatEvent::Delta { text } => answer.push_str(&text),
            ChatEvent::Error(err) => return Err(format!("turn failed after {answer:?}: {err}")),
            ChatEvent::Done {
                reason: FinishReason::Stop,
                ..
            } => return Ok(answer),
            ChatEvent::Done { reason, .. } => {
                return Err(format!(
                    "turn finished with {:?} instead of stopping: {answer:?}",
                    reason.as_str()
                ));
            }
            _ => {}
        }
    }
    Err(format!("the event stream ended without Done: {answer:?}"))
}

async fn run_row(app: &Arc<ChatApp>, model: &E2eModel) -> Result<String, String> {
    Box::pin(mount_local_model_dir(app, model.dir().to_path_buf()))
        .await
        .map_err(|err| format!("mount {}: {err}", model.dir().display()))?;
    let answer = ask(app).await?;
    model.check_answer(&answer)?;
    check_repeatable(&answer, &ask(app).await?)?;
    teardown_mounted_local_backend(app).await;
    Ok(answer)
}

fn probe_vulkan() -> Result<bool, String> {
    let device = shared_compute_device().map_err(|err| err.to_string())?;
    match device.backend_kind() {
        gpu_compute::BackendKind::Vulkan => {
            let dev_debug = format!("{device:?}").to_ascii_lowercase();
            let is_software = SOFTWARE_VULKAN_MARKERS
                .iter()
                .any(|marker| dev_debug.contains(marker));
            Ok(is_software)
        }
        other @ gpu_compute::BackendKind::Wgpu => {
            Err(format!("the FFI selected {other:?} instead of Vulkan"))
        }
    }
}

fn checkpoint_weight_bytes(dir: &Path) -> u64 {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            eprintln!(
                "skipping unreadable checkpoint dir {}: {err}",
                dir.display()
            );
            return 0;
        }
    };
    let mut total = 0_u64;
    for entry_res in entries {
        let entry = match entry_res {
            Ok(entry) => entry,
            Err(err) => {
                eprintln!("skipping unreadable dir entry in {}: {err}", dir.display());
                continue;
            }
        };
        if entry
            .path()
            .extension()
            .is_some_and(|ext| ext == SAFETENSORS_EXT)
        {
            match entry.metadata() {
                Ok(meta) => total = total.saturating_add(meta.len()),
                Err(err) => {
                    eprintln!("skipping unreadable metadata in {}: {err}", dir.display());
                }
            }
        }
    }
    total
}

fn check_answer_for_dir(model_dir: &Path, answer: &str) -> Result<(), String> {
    let tok_path = model_dir.join(TOKENIZER_FILE);
    let raw = fs::read(&tok_path).map_err(|err| format!("read {}: {err}", tok_path.display()))?;
    let parsed: TokenizerAddedTokens = serde_json::from_slice(&raw)
        .map_err(|err| format!("parse {}: {err}", tok_path.display()))?;
    for tok in parsed.added_tokens {
        if tok.special && !tok.content.trim().is_empty() && answer.contains(tok.content.as_str()) {
            return Err(format!("leaked {:?} into {answer:?}", tok.content));
        }
    }
    if let Some(raw_piece) = RAW_PIECE_MARKERS.iter().find(|c| answer.contains(**c)) {
        return Err(format!("raw tokenizer piece {raw_piece:?} in {answer:?}"));
    }
    if !answer.to_lowercase().contains(&FACT_ANSWER.to_lowercase()) {
        return Err(format!("{answer:?} does not name {FACT_ANSWER:?}"));
    }
    Ok(())
}

fn default_compact_checkpoint_dir() -> Option<PathBuf> {
    if std::env::var_os(ENV_E2E_MODELS_DIR).is_some() || std::env::var_os(ENV_E2E_MODELS).is_some()
    {
        return None;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_COMPACT_CHECKPOINT_REL);
    (dir.join(TOKENIZER_FILE).is_file() && checkpoint_weight_bytes(&dir) > 0).then_some(dir)
}

async fn init_greedy_app(store_dir: &Path) -> Result<Arc<ChatApp>, String> {
    let empty_models = store_dir.join("isolated_models");
    fs::create_dir_all(&empty_models)
        .map_err(|err| format!("create isolated models dir: {err}"))?;
    Box::pin(init_app(AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: Some("isolated_models".to_owned()),
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(FACT_MAX_TOKENS),
        max_attachment_bytes: None,
        auto_title: Some(false),
    }))
    .await
    .map_err(|err| format!("initialise the app: {err}"))?;
    let app = get_app().map_err(|err| format!("get the app: {err}"))?;
    if let Some(preset) = app.presets().write().await.get_mut(&PresetId::assistant()) {
        preset.temperature = 0.0;
        preset.thinking_enabled = false;
        preset.thinking_mode = ThinkingMode::Off;
    }
    Ok(app)
}

async fn run_matrix(store_dir: &Path) -> Result<String, String> {
    let mut matrix = E2eMatrix::new(ENTRY_POINT);
    let models: Vec<E2eModel> = matrix
        .models()
        .map_err(|err| err.to_string())?
        .into_iter()
        .filter(|m| !m.dir().join(FIXTURE_MANIFEST_FILE).is_file())
        .collect();
    let probe = probe_vulkan();
    let is_software_vulkan = matches!(probe, Ok(true));
    let vulkan = matrix
        .vulkan_available(probe.map(|_is_sw| ()))
        .map_err(|err| err.to_string())?;
    let compact_fallback = if models.is_empty() && vulkan && !is_software_vulkan {
        default_compact_checkpoint_dir()
    } else {
        None
    };

    if vulkan && (!models.is_empty() || compact_fallback.is_some()) {
        let app = Box::pin(init_greedy_app(store_dir)).await?;
        for model in &models {
            if is_software_vulkan && checkpoint_weight_bytes(model.dir()) > MAX_CPU_REF_WEIGHT_BYTES
            {
                continue;
            }
            let started = Instant::now();
            let outcome = Box::pin(run_row(&app, model)).await;
            matrix.record(model, E2eBackend::Vulkan, started, outcome);
        }
        if let Some(compact_dir) = compact_fallback {
            Box::pin(mount_local_model_dir(&app, compact_dir.clone()))
                .await
                .map_err(|err| format!("compact Vulkan mount {}: {err}", compact_dir.display()))?;
            let first = ask(&app).await?;
            check_answer_for_dir(&compact_dir, &first)?;
            let second = ask(&app).await?;
            check_repeatable(&first, &second)?;
        }
        teardown_mounted_local_backend(&app).await;
    }
    matrix.finish().map_err(|err| err.to_string())
}

#[test]
fn ffi_answers_on_every_local_checkpoint() {
    let store = tempfile::tempdir().expect("create the app store");
    let store_dir = store.path().to_path_buf();
    let report = std::thread::Builder::new()
        .name("e2e-ffi-generation".to_owned())
        .stack_size(THREAD_STACK_BYTES)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(RUNTIME_WORKER_THREADS)
                .thread_stack_size(THREAD_STACK_BYTES)
                .enable_all()
                .build()
                .expect("build the tokio runtime")
                .block_on(Box::pin(run_matrix(&store_dir)))
        })
        .expect("spawn the test thread")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        .unwrap_or_else(|err| panic!("{err}"));
    println!("{report}");
}
