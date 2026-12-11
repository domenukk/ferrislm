// verification-level: V5
//! Integration test for `L149.A.2`:
//! Verifies that rolling `.flmprefix.slot{0,1}` and compressed-prefill checkpoints store real,
//! model-shaped MLA/KDA state derived from [`flm_common::ModelSpec`] and [`flm_engine::SessionState`]
//! rather than hardcoded `edge0-8b` constants or zero placeholders:
//! 1. Two turns on `flm-tiny` with a spill directory write `.flmprefix.slot0` and `.flmprefix.slot1`
//!    whose safetensors header layout matches `flm-tiny` (`1` KDA layer `[2, 32, 32]`, `1` MLA layer `64/16`).
//! 2. Restored MLA (`MlaSplitKvMultiLayerCache` / `MlaKvCache`) and KDA (`KdaFp8AnchorCheckpoint` /
//!    `KdaRecurrentState`) states equal the live session state bit-for-bit and contain non-zero weights.
//! 3. Opening the checkpoint with a different model fails with a typed
//!    [`flm_runtime::prefix_cache::PrefixCheckpointLayoutError::LayoutMismatch`].
//! 4. Calling `write_session_rolling_checkpoint` without a live session or runtime returns a typed
//!    error and writes no placeholder file.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    body::Body,
    http::{Error as HttpError, Request, StatusCode},
};
use flm_engine::{
    Engine, LayerState, SessionState,
    device::{DevicePreference, select_compute_device},
    prefill::chunked::extract_compressed_prefill_state,
};
use flm_runtime::{
    Runtime, RuntimeOptions,
    prefix_cache::{
        io::{PrefixCheckpointLayout, PrefixCheckpointLayoutError},
        rolling::{PREFIX_SLOT_0, PREFIX_SLOT_1, RollingPrefixRing},
    },
};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    backend::{ArchEvidence, ModelDescriptor, detect_chat_template_style},
    build_router,
    names::HEADER_FLM_SESSION,
    server::HEADER_TENANT_ID,
};
use flm_testkit::tiny_model::TinyModelSpec;
use tower::ServiceExt;

const MODEL_NAME: &str = "flm-tiny";
const MODELS_DIR_FROM_MANIFEST: &str = "../../models";
const CHAT_COMPLETIONS_URI: &str = "/v1/chat/completions";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_READ_BYTES: usize = 65_536;
const SESSION_ID: &str = "sess-l149-real-state";
const TENANT_ID: &str = "tenant-l149-real-state";

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> std::io::Result<Self> {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{seq}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path) {
            tracing::debug!(
                error = %err,
                path = %self.path.display(),
                "Failed to remove TempTestDir"
            );
        }
    }
}

const FIXTURE_MANIFEST_FILE: &str = "fixture_manifest.json";

fn stage_flm_tiny_with_nonzero_kda_mla_weights(
    dst_dir: &Path,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_FROM_MANIFEST)
        .join(MODEL_NAME);
    std::fs::create_dir_all(dst_dir)?;
    let st_bytes = if src_dir.join(FIXTURE_MANIFEST_FILE).is_file() {
        let generated =
            flm_testkit::smoke_matrix::SmokeArchFamily::Bailing.generate_checkpoint(dst_dir)?;
        assert_eq!(generated, dst_dir);
        let tok_src = src_dir.join("tokenizer.json");
        if tok_src.is_file() {
            let copied = std::fs::copy(&tok_src, dst_dir.join("tokenizer.json"))?;
            assert!(copied > 0);
        }
        std::fs::read(dst_dir.join("model.safetensors"))?
    } else {
        for file_name in [
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ] {
            let src_file = src_dir.join(file_name);
            if src_file.exists() {
                let copied = std::fs::copy(&src_file, dst_dir.join(file_name))?;
                assert!(copied > 0);
            }
        }
        std::fs::read(src_dir.join("model.safetensors"))?
    };
    let header_slice = st_bytes
        .get(0..8)
        .ok_or_else(|| std::io::Error::other("short safetensors header"))?;
    let header_len = usize::try_from(u64::from_le_bytes(header_slice.try_into()?))?;
    let payload_start = 8usize.saturating_add(header_len);
    let raw_header: std::collections::BTreeMap<String, serde_json::Value> = serde_json::from_slice(
        st_bytes
            .get(8..payload_start)
            .ok_or_else(|| std::io::Error::other("header slice out of bounds"))?,
    )?;
    let mut out_bytes = st_bytes.clone();

    let patch_tensors = [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.attention.q_proj.biases",
        "model.layers.0.attention.k_proj.biases",
        "model.layers.0.attention.v_proj.biases",
        "model.layers.0.attention.q_conv1d.weight",
        "model.layers.0.attention.k_conv1d.weight",
        "model.layers.0.attention.v_conv1d.weight",
        "model.layers.1.input_layernorm.weight",
        "model.layers.1.attention.kv_a_layernorm.weight",
        "model.layers.1.attention.kv_a_proj_with_mqa.biases",
    ];
    for (tensor_idx, name) in patch_tensors.iter().enumerate() {
        let Some(entry) = raw_header.get(*name) else {
            continue;
        };
        let Some(offsets) = entry
            .get("data_offsets")
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        let (Some(start), Some(end)) = (
            offsets.first().and_then(serde_json::Value::as_u64),
            offsets.get(1).and_then(serde_json::Value::as_u64),
        ) else {
            continue;
        };
        let start_abs = payload_start.saturating_add(usize::try_from(start)?);
        let end_abs = payload_start.saturating_add(usize::try_from(end)?);
        if let Some(slice) = out_bytes.get_mut(start_abs..end_abs) {
            for (elem_idx, word) in slice.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let base =
                    0.25_f32 + f32::from(u8::try_from((elem_idx + tensor_idx) % 7)?) * 0.0625_f32;
                let signed = if (elem_idx + tensor_idx) % 3 == 0 {
                    -base
                } else {
                    base
                };
                word.copy_from_slice(&flm_engine::bf16::from_f32(signed).to_le_bytes());
            }
        }
    }

    std::fs::write(dst_dir.join("model.safetensors"), &out_bytes)?;
    Ok(dst_dir.to_path_buf())
}

type FlmTinyHarness = (Arc<Engine>, Arc<RuntimeBackend>, axum::Router);

fn build_flm_tiny_backend_and_router(
    spill_dir: &Path,
) -> Result<FlmTinyHarness, Box<dyn std::error::Error>> {
    let staged_model_dir =
        stage_flm_tiny_with_nonzero_kda_mla_weights(&spill_dir.join(MODEL_NAME))?;
    let device = select_compute_device(DevicePreference::Cpu)?;
    let engine = Arc::new(Engine::load(device, &staged_model_dir)?);
    let loaded_arch = engine.model.spec().arch.as_str().to_owned();
    let style = detect_chat_template_style(
        &staged_model_dir,
        ArchEvidence {
            operator_override: None,
            loaded_arch: Some(&loaded_arch),
        },
    )?;
    let descriptor = ModelDescriptor::from_model_dir(&staged_model_dir)?;

    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), options)?);
    let runtime_backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), MODEL_NAME)
            .with_chat_template_style(style)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    );
    let backend_dyn: Arc<dyn InferenceBackend> = runtime_backend.clone();
    let state = AppState::new(backend_dyn, ServeConfig::default()).with_runtime(runtime);
    let router = build_router(Arc::new(state));
    Ok((engine, runtime_backend, router))
}

fn build_different_model_backend(
    spill_dir: &Path,
) -> Result<Arc<RuntimeBackend>, Box<dyn std::error::Error>> {
    let mut options = RuntimeOptions::concurrent();
    options.state_tiering.spill_dir = Some(spill_dir.to_path_buf());

    let other_spec = TinyModelSpec {
        num_layers: 4,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 512,
    };
    let runtime = Runtime::with_dummy_engine(&other_spec.config_json_string(), options)
        .ok_or_else(|| {
            std::io::Error::other("failed to construct dummy runtime for 4-layer spec")
        })?;
    Ok(Arc::new(
        RuntimeBackend::new_with_model(runtime, MODEL_NAME)
            .with_prefix_ring_dir(spill_dir.to_path_buf()),
    ))
}

fn make_chat_request(user_text: &str) -> Result<Request<Body>, HttpError> {
    let payload = serde_json::json!({
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": "You are a concise assistant verifying model-shaped MLA and KDA rolling checkpoints."
            },
            {
                "role": "user",
                "content": user_text
            }
        ],
        "max_tokens": 2,
        "temperature": 0.0
    });
    Request::builder()
        .method("POST")
        .uri(CHAT_COMPLETIONS_URI)
        .header("content-type", CONTENT_TYPE_JSON)
        .header(HEADER_FLM_SESSION, SESSION_ID)
        .header(HEADER_TENANT_ID, TENANT_ID)
        .body(Body::from(payload.to_string()))
}

fn assert_restored_equals_live_session_state(
    engine: &Engine,
    live_state: &SessionState,
    ckpt: &flm_runtime::prefix_cache::RollingPrefixCheckpoint,
) {
    assert_eq!(
        ckpt.committed_seq_len, live_state.step,
        "checkpoint committed_seq_len must match live SessionState step"
    );

    let (live_mla_split, live_kda_anchor) =
        extract_compressed_prefill_state(live_state, live_state.step);
    assert_eq!(
        ckpt.kda_checkpoint, live_kda_anchor,
        "restored KdaFp8AnchorCheckpoint must equal live extracted KDA anchor bit-for-bit"
    );
    assert_eq!(
        ckpt.mla_cache, live_mla_split,
        "restored MlaSplitKvMultiLayerCache must equal live extracted MLA split cache bit-for-bit"
    );
    assert!(
        ckpt.kda_checkpoint.fp8_data.iter().any(|&b| b != 0),
        "serialized KDA FP8 anchor must contain real non-zero recurrent state"
    );
    assert!(
        ckpt.mla_cache
            .layers
            .iter()
            .flat_map(|l| l.iter())
            .any(|entry| entry.c_kv_fp8.iter().any(|&b| b != 0)),
        "serialized MLA split cache must contain real non-zero latent KV entries"
    );

    let mut restored_state = SessionState::for_model(&engine.model);
    ckpt.restore_into_session_state(&mut restored_state);
    assert_eq!(restored_state.step, live_state.step);
    assert_eq!(
        live_state.model_state.layers.len(),
        restored_state.model_state.layers.len()
    );

    let mut kda_layers_checked = 0usize;
    let mut mla_layers_checked = 0usize;
    for (live_layer, rest_layer) in live_state
        .model_state
        .layers
        .iter()
        .zip(restored_state.model_state.layers.iter())
    {
        match (live_layer, rest_layer) {
            (LayerState::Kda { ssm: live_ssm, .. }, LayerState::Kda { ssm: rest_ssm, .. }) => {
                kda_layers_checked = kda_layers_checked.saturating_add(1);
                assert_eq!(live_ssm.state.len(), rest_ssm.state.len());
                let live_bits: Vec<u32> =
                    live_ssm.state.iter().copied().map(f32::to_bits).collect();
                let rest_bits: Vec<u32> =
                    rest_ssm.state.iter().copied().map(f32::to_bits).collect();
                assert_eq!(
                    rest_bits, live_bits,
                    "restored KDA recurrent state f32 bits must equal live SessionState bit-for-bit"
                );
            }
            (LayerState::Mla(live_cache), LayerState::Mla(rest_cache)) => {
                mla_layers_checked = mla_layers_checked.saturating_add(1);
                assert_eq!(live_cache.len(), rest_cache.len());
                assert_eq!(live_cache.token_dims(), rest_cache.token_dims());
                assert_eq!(live_cache.prefix_pages.len(), rest_cache.prefix_pages.len());
                assert_eq!(live_cache.tail_entries.len(), rest_cache.tail_entries.len());
                let dims = live_cache.token_dims();
                let mut live_scratch = Vec::new();
                let mut rest_scratch = Vec::new();
                let live_views = live_cache
                    .token_views(dims, &mut live_scratch)
                    .unwrap_or_else(|err| panic!("live_cache.token_views failed: {err}"));
                let rest_views = rest_cache
                    .token_views(dims, &mut rest_scratch)
                    .unwrap_or_else(|err| panic!("rest_cache.token_views failed: {err}"));
                assert_eq!(live_views.len(), rest_views.len());
                assert!(!live_views.is_empty(), "MLA token_views must not be empty");
                for (live_view, rest_view) in live_views.iter().zip(rest_views.iter()) {
                    let live_lat_bits: Vec<u32> =
                        live_view.latent.iter().copied().map(f32::to_bits).collect();
                    let rest_lat_bits: Vec<u32> =
                        rest_view.latent.iter().copied().map(f32::to_bits).collect();
                    assert_eq!(
                        rest_lat_bits, live_lat_bits,
                        "restored MLA latent entry bits must equal live SessionState bit-for-bit"
                    );
                    let live_rope_bits: Vec<u32> =
                        live_view.k_pe.iter().copied().map(f32::to_bits).collect();
                    let rest_rope_bits: Vec<u32> =
                        rest_view.k_pe.iter().copied().map(f32::to_bits).collect();
                    assert_eq!(
                        rest_rope_bits, live_rope_bits,
                        "restored MLA k_pe entry bits must equal live SessionState bit-for-bit"
                    );
                }
            }
            _ => panic!("mismatched LayerState variants between live and restored state"),
        }
    }
    assert!(
        kda_layers_checked > 0,
        "flm-tiny must have KDA state layers"
    );
    assert!(
        mla_layers_checked > 0,
        "flm-tiny must have MLA KV cache layers"
    );
}

#[tokio::test]
async fn test_l149_rolling_checkpoint_real_state_two_turns_and_layout_mismatch()
-> Result<(), Box<dyn std::error::Error>> {
    let temp_dir = TempTestDir::new("flm_l149_rolling_ckpt_real_state")?;
    let (engine, runtime_backend, app) = build_flm_tiny_backend_and_router(temp_dir.path())?;

    let expected_layout = PrefixCheckpointLayout::from_model_spec(engine.model.spec());
    assert_eq!(expected_layout.kda_num_layers, 1);
    assert_eq!(
        expected_layout.kda_num_heads,
        engine.model.config.num_attention_heads
    );
    assert_eq!(expected_layout.kda_head_dim, engine.model.config.head_dim);
    assert_eq!(expected_layout.mla_num_layers, 1);
    assert_eq!(expected_layout.mla_latent_dim, 64);
    assert_eq!(expected_layout.mla_rope_dim, 16);
    assert_ne!(
        expected_layout,
        PrefixCheckpointLayout::edge0_8b(),
        "flm-tiny layout must be model-derived, not hardcoded edge0-8b"
    );

    // Verify that attempting to write a checkpoint for a non-existent session fails with a typed
    // error and writes no placeholder file.
    let missing_session_res =
        runtime_backend.write_session_rolling_checkpoint("nonexistent-session", 0, 16);
    assert!(
        missing_session_res.is_err(),
        "write_session_rolling_checkpoint without session state must return Err, not write placeholder"
    );
    assert!(
        runtime_backend
            .latest_rolling_checkpoint_path("nonexistent-session")
            .is_none(),
        "no checkpoint path may be recorded when write_session_rolling_checkpoint fails"
    );

    // Turn 1 on flm-tiny with spill_dir -> writes slot 0.
    let req_turn1 = make_chat_request("Turn one prompt for real MLA and KDA state.")?;
    let resp_turn1 = app.clone().oneshot(req_turn1).await?;
    assert_eq!(resp_turn1.status(), StatusCode::OK);
    let body_turn1 = axum::body::to_bytes(resp_turn1.into_body(), MAX_BODY_READ_BYTES).await?;
    assert!(!body_turn1.is_empty());

    let ckpt_turn1 = runtime_backend
        .open_session_rolling_checkpoint_validated(SESSION_ID)?
        .ok_or("expected valid RollingPrefixCheckpoint after Turn 1")?;
    assert_eq!(ckpt_turn1.slot_idx, PREFIX_SLOT_0);
    assert_eq!(ckpt_turn1.layout, expected_layout);
    assert_eq!(
        ckpt_turn1.entry.metadata().checkpoint_layout,
        Some(expected_layout)
    );
    let live_turn1 = runtime_backend
        .session_state(SESSION_ID)
        .ok_or("expected live SessionState for SESSION_ID after Turn 1")?;
    assert_restored_equals_live_session_state(&engine, &live_turn1, &ckpt_turn1);

    // Turn 2 on flm-tiny with spill_dir -> rotates to slot 1 and updates real state.
    let req_turn2 = make_chat_request(
        "Turn one prompt for real MLA and KDA state. Turn two extends the conversation.",
    )?;
    let resp_turn2 = app.oneshot(req_turn2).await?;
    assert_eq!(resp_turn2.status(), StatusCode::OK);
    let body_turn2 = axum::body::to_bytes(resp_turn2.into_body(), MAX_BODY_READ_BYTES).await?;
    assert!(!body_turn2.is_empty());

    let ckpt_turn2 = runtime_backend
        .open_session_rolling_checkpoint_validated(SESSION_ID)?
        .ok_or("expected valid RollingPrefixCheckpoint after Turn 2")?;
    assert_eq!(ckpt_turn2.slot_idx, PREFIX_SLOT_1);
    assert_eq!(ckpt_turn2.layout, expected_layout);
    assert!(
        ckpt_turn2.committed_seq_len > ckpt_turn1.committed_seq_len,
        "Turn 2 committed_seq_len ({}) must exceed Turn 1 ({})",
        ckpt_turn2.committed_seq_len,
        ckpt_turn1.committed_seq_len
    );
    let live_turn2 = runtime_backend
        .session_state(SESSION_ID)
        .ok_or("expected live SessionState for SESSION_ID after Turn 2")?;
    assert_restored_equals_live_session_state(&engine, &live_turn2, &ckpt_turn2);

    // Opening the flm-tiny checkpoint with a different model must fail with a typed LayoutMismatch error.
    let other_backend = build_different_model_backend(temp_dir.path())?;
    let mismatch_res = other_backend.open_session_rolling_checkpoint_validated(SESSION_ID);
    match mismatch_res {
        Err(PrefixCheckpointLayoutError::LayoutMismatch { expected, actual }) => {
            assert_eq!(actual, expected_layout);
            assert_ne!(expected, actual);
        }
        other => {
            return Err(format!(
                "Expected PrefixCheckpointLayoutError::LayoutMismatch when opening with different model, got {other:?}"
            )
            .into());
        }
    }

    // Also verify direct RollingPrefixRing::open_latest_valid_for_layout against edge0-8b layout fails with LayoutMismatch.
    let edge0_ring = RollingPrefixRing::new(
        temp_dir.path(),
        SESSION_ID,
        runtime_backend.prefix_compatibility_key(),
    );
    let edge0_mismatch =
        edge0_ring.open_latest_valid_for_layout(Some(&PrefixCheckpointLayout::edge0_8b()));
    assert!(matches!(
        edge0_mismatch,
        Err(PrefixCheckpointLayoutError::LayoutMismatch { .. })
    ));

    Ok(())
}
