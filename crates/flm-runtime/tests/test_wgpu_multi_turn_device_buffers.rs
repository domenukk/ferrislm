// verification-level: V5
#![forbid(unsafe_code)]
//! Regression: on the `wgpu` backend (Metal on iOS/macOS) a second generation turn after a
//! completed first turn must not hit invalid device buffers.
//!
//! Observed on a physical iPhone 16 Pro (A18 Pro, Metal via `wgpu`): turn 1 completes, then every
//! later turn fails with `Buffer with 'wgpu_staging_readback' label is invalid` /
//! `Buffer with 'u32' label is invalid` and `Tried to wait using a submission index ... that has
//! not been returned by a successful submission`, starting in `SessionState::fork_cow`.
//!
//! Uses the in-repo `models/flm-tiny` checkpoint; skips with a typed reason when no `wgpu`
//! adapter is available on the host.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_engine::Engine;
use flm_runtime::{GenerateRequest, LocalBackend, RuntimeOptions, SessionId, TokenEvent};
use gpu_compute::ComputeDevice;

const FLM_TINY_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flm-tiny");
/// Compact real checkpoint; preferred when present.
const QWEN35_08B_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../models/Qwen3.5-0.8B-MLX-4bit"
);
/// Weights file whose presence selects a checkpoint directory.
const WEIGHTS_FILE: &str = "model.safetensors";
const TURN_MAX_TOKENS: usize = 4;
const TURN_PROMPT: &str = "What is the capital of France?";

async fn run_turn(
    backend: &LocalBackend,
    session: &str,
) -> Result<Vec<TokenEvent>, Box<dyn std::error::Error>> {
    let req = GenerateRequest {
        messages: vec![flm_agent::Message::user(TURN_PROMPT)],
        max_tokens: Some(TURN_MAX_TOKENS),
        greedy: true,
        session_id: Some(SessionId::new(session)),
        ..GenerateRequest::default()
    };
    let mut handle = backend.submit(req)?;
    let mut events = Vec::new();
    while let Some(ev) = handle.recv().await {
        let done = matches!(ev, TokenEvent::Done { .. } | TokenEvent::Failed(_));
        events.push(ev);
        if done {
            break;
        }
    }
    Ok(events)
}

fn assert_turn_ok(label: &str, events: &[TokenEvent]) {
    let errors: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, TokenEvent::Failed(_)))
        .collect();
    assert!(errors.is_empty(), "{label} failed on wgpu: {errors:?}");
    assert!(
        events.iter().any(|e| matches!(e, TokenEvent::Delta { .. })),
        "{label} produced no tokens: {events:?}"
    );
}

#[tokio::test]
async fn wgpu_second_turn_after_first_turn_keeps_device_buffers_valid()
-> Result<(), Box<dyn std::error::Error>> {
    let device: Arc<dyn ComputeDevice> = match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            eprintln!("skipping: no wgpu adapter on this host: {err}");
            return Ok(());
        }
    };
    let model_dir = [QWEN35_08B_DIR, FLM_TINY_DIR]
        .into_iter()
        .map(Path::new)
        .find(|d| d.join(WEIGHTS_FILE).is_file())
        .ok_or("no test checkpoint present")?;
    eprintln!("model_dir={}", model_dir.display());
    let engine = Arc::new(Engine::load(device, model_dir)?);
    // Mirror `flm_ffi::mount::warmup_and_sync_mounted_engine`: warm, then reclaim transient caches.
    flm_engine::warmup::warmup_engine(&engine)?;
    engine.model.context.reclaim_transient_caches();
    let shape =
        flm_common::SessionShape::from_memory_config(&flm_common::policy::MemoryConfig::default());
    let plan = engine.derive_execution_plan(&shape)?;
    let backend = LocalBackend::from_engine(engine, RuntimeOptions::from_plan(&plan))?;

    let first = run_turn(&backend, "wgpu_turn_a").await?;
    assert_turn_ok("turn 1 (session A)", &first);

    let second = run_turn(&backend, "wgpu_turn_b").await?;
    assert_turn_ok("turn 2 (session B)", &second);

    let third = run_turn(&backend, "wgpu_turn_a").await?;
    assert_turn_ok("turn 3 (session A again)", &third);
    Ok(())
}
