// verification-level: V5
#![forbid(unsafe_code)]
//! Regression for the iOS `wgpu`/Metal multi-turn failure seen on a physical iPhone 16 Pro:
//! through the app FFI (`init_app` + `mount_local_model_dir` + `ChatApp::send`), turn 1 completes
//! and every later turn fails with invalid device buffers starting in `SessionState::fork_cow`.
//!
//! Forces the FFI onto `wgpu` via `FLM_FFI_GPU_BACKEND=wgpu` so a macOS host exercises the same
//! backend as iOS. Uses `models/Qwen3.5-0.8B-MLX-4bit` when present, else `models/flm-tiny`.
//! Skips with a typed reason when no `wgpu` adapter is available.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_chat::{ChatApp, ChatEvent, PresetId, UserInput};
use flm_ffi::{
    api::{AppConfig, init_app},
    mount::mount_local_model_dir,
    names::{ENV_FLM_FFI_GPU_BACKEND, GPU_BACKEND_NAME_WGPU},
    state::get_app,
};

const QWEN35_08B_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Qwen3.5-0.8B-MLX-4bit"
);
const FLM_TINY_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flm-tiny");
const WEIGHTS_FILE: &str = "model.safetensors";
const PROMPT: &str = "What is the capital of France?";
const MAX_TURN_TOKENS: u32 = 16;
const THREAD_STACK_BYTES: usize = 32 * 1024 * 1024;
const RUNTIME_WORKER_THREADS: usize = 2;

async fn turn(app: &Arc<ChatApp>, label: &str) -> Result<String, String> {
    let conv = app
        .create(PresetId::assistant())
        .await
        .map_err(|e| format!("{label}: create: {e}"))?;
    let mut stream = app
        .send(conv, UserInput::text(PROMPT))
        .await
        .map_err(|e| format!("{label}: send: {e}"))?;
    let mut text = String::new();
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text: t } => text.push_str(&t),
            ChatEvent::Error(err) => return Err(format!("{label}: turn failed: {err}")),
            ChatEvent::Done { reason, .. } => {
                if reason == flm_chat::FinishReason::Error {
                    return Err(format!("{label}: turn finished with error status"));
                }
                return Ok(text);
            }
            ChatEvent::EventLoss { dropped, since_seq } => {
                return Err(format!(
                    "{label}: stream event loss: {dropped} events dropped since {since_seq}"
                ));
            }
            _ => {}
        }
    }
    Err(format!("{label}: stream ended without Done"))
}

async fn run(store_dir: &Path, model_dir: &Path, auto_title: bool) -> Result<Vec<String>, String> {
    Box::pin(init_app(AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(MAX_TURN_TOKENS),
        max_attachment_bytes: None,
        auto_title: Some(auto_title),
    }))
    .await
    .map_err(|e| format!("init_app: {e}"))?;
    let app = get_app().map_err(|e| format!("get_app: {e}"))?;
    Box::pin(mount_local_model_dir(&app, model_dir.to_path_buf()))
        .await
        .map_err(|e| format!("mount: {e}"))?;
    let mut answers = Vec::new();
    for label in ["turn 1", "turn 2", "turn 3"] {
        answers.push(turn(&app, label).await?);
    }
    flm_ffi::api::shutdown_app()
        .await
        .map_err(|e| format!("shutdown_app: {e}"))?;
    Ok(answers)
}

#[test]
fn ffi_wgpu_second_and_third_turns_succeed_after_first_turn() {
    // Run with `FLM_FFI_GPU_BACKEND=wgpu` to pin the FFI onto the iOS backend on a desktop host.
    if !std::env::var(ENV_FLM_FFI_GPU_BACKEND)
        .is_ok_and(|v| v.eq_ignore_ascii_case(GPU_BACKEND_NAME_WGPU))
    {
        eprintln!("skipping: set {ENV_FLM_FFI_GPU_BACKEND}={GPU_BACKEND_NAME_WGPU} to run");
        return;
    }
    if let Err(err) = gpu_compute::wgpu::WgpuDevice::new() {
        eprintln!("skipping: no wgpu adapter on this host: {err}");
        return;
    }
    let Some(model_dir) = [QWEN35_08B_DIR, FLM_TINY_DIR]
        .into_iter()
        .map(Path::new)
        .find(|d| d.join(WEIGHTS_FILE).is_file())
        .map(Path::to_path_buf)
    else {
        eprintln!("skipping: no test checkpoint present");
        return;
    };
    let store = tempfile::tempdir().expect("create the app store");
    let store_dir = store.path().to_path_buf();
    let auto_title = true;
    let answers = std::thread::Builder::new()
        .name("ffi-wgpu-multi-turn".to_owned())
        .stack_size(THREAD_STACK_BYTES)
        .spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(RUNTIME_WORKER_THREADS)
                .thread_stack_size(THREAD_STACK_BYTES)
                .enable_all()
                .build()
                .expect("build the tokio runtime")
                .block_on(Box::pin(run(&store_dir, &model_dir, auto_title)))
        })
        .expect("spawn the test thread")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(answers.len(), 3, "expected 3 turn answers");
    for (idx, ans) in answers.iter().enumerate() {
        assert!(!ans.trim().is_empty(), "turn {idx} returned empty answer");
    }
    println!("answers={answers:?}");
}
