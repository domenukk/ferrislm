// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end integration test verifying local model switching across `flm-ffi` and `flm-chat`:
//! 1. Switching between two distinct model directories that share the same leaf directory name
//!    (`dir_a/flm-tiny` emitting `"Paris."` vs `dir_b/flm-tiny` emitting `"Rome."`) via
//!    [`flm_ffi::mount::mount_local_model_dir`].
//! 2. Switching between two catalogued local models (`model-paris` and `model-rome`) inside a
//!    multi-turn conversation via:
//!    - per-turn `UserInput::with_model_override("model-rome")` (`@model-rome`),
//!    - `/model model-paris` slash command,
//!    - `ChatApp::set_default_preset_model("model-rome")`.
//!
//!    Verifies that [`flm_ffi::api::chat::send`] automatically mounts the target model, emits the
//!    target model's English tokens (`"Paris."` vs `"Rome."`), stamps the assistant message with
//!    the active model ID, isolates `ConfigFingerprint` / `SessionId` per model, and preserves
//!    exact multi-turn message ordering.
#![cfg(test)]

use std::{
    collections::HashMap,
    error::Error,
    path::{Path, PathBuf},
    sync::Mutex,
};

use flm_chat::{ChatEvent, ConversationId, PresetId, Role, UserInput};
use flm_ffi::{
    api::{AppConfig, init_app},
    mount::{ensure_target_model_mounted, mount_local_model_dir},
    state::{get_app, get_mounted_model_dir},
};
use serde::Deserialize;
use tempfile::tempdir;

const MODEL_ID_PARIS: &str = "model-paris";
const MODEL_ID_SEOUL: &str = "model-seoul";
const SAME_LEAF_DIR_NAME: &str = "flm-tiny";
const EXPECTED_PARIS: &str = "Paris.";
const EXPECTED_SEOUL: &str = "Seoul.";

// Disjoint ByteLevel BPE token swaps mapping "Paris" ('P'=47, 'a'=64, 'r'=81, 'i'=72, 's'=82)
// to "Seoul" ('S'=50, 'e'=68, 'o'=78, 'u'=84, 'l'=75).
const PARIS_TO_SEOUL_SWAPS: [(usize, usize); 5] =
    [(47, 50), (64, 68), (81, 78), (72, 84), (82, 75)];

const VOCAB_TENSORS: [&str; 6] = [
    "model.word_embeddings.weight",
    "model.word_embeddings.scales",
    "model.word_embeddings.biases",
    "lm_head.weight",
    "lm_head.scales",
    "lm_head.biases",
];

#[derive(Deserialize)]
struct SafetensorEntry {
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn resolve_bailing_flm_tiny_dir() -> Result<PathBuf, Box<dyn Error>> {
    static BAILING_TINY_TMP: Mutex<Option<tempfile::TempDir>> = Mutex::new(None);
    let on_disk = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    if std::fs::read_to_string(on_disk.join("config.json"))
        .is_ok_and(|s| s.contains("FlmForCausalLM"))
    {
        return Ok(on_disk.to_path_buf());
    }
    let mut slot = match BAILING_TINY_TMP.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(ref td) = *slot {
        return Ok(td.path().join("flm-tiny"));
    }
    let td = tempdir()?;
    let out_dir = td.path().join("flm-tiny");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gen_tiny_hf_fixture.py");
    let status = std::process::Command::new("python3")
        .arg(&script)
        .arg(&out_dir)
        .status()?;
    if !status.success() {
        return Err(format!("gen_tiny_hf_fixture.py exited with {status}").into());
    }
    let resolved = td.path().join("flm-tiny");
    *slot = Some(td);
    drop(slot);
    Ok(resolved)
}

/// Copies the `FlmForCausalLM` `flm-tiny` fixture into `dst_dir` and optionally swaps the
/// vocabulary rows in `model.safetensors` so greedy decoding emits `"Seoul."` instead of `"Paris."`.
fn create_tiny_model_variant(dst_dir: &Path, emit_seoul: bool) -> Result<(), Box<dyn Error>> {
    let src_dir = resolve_bailing_flm_tiny_dir()?;
    std::fs::create_dir_all(dst_dir)?;
    for file_name in [
        "generation_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
    ] {
        let src_file = src_dir.join(file_name);
        if src_file.exists() {
            std::fs::copy(&src_file, dst_dir.join(file_name))?;
        }
    }

    let cfg_str = std::fs::read_to_string(src_dir.join("config.json"))?;
    let mut cfg_val: serde_json::Value = serde_json::from_str(&cfg_str)?;
    if let Some(map) = cfg_val.as_object_mut() {
        map.insert(
            "max_position_embeddings".to_owned(),
            serde_json::Value::from(2048),
        );
    }
    std::fs::write(
        dst_dir.join("config.json"),
        serde_json::to_string(&cfg_val)?,
    )?;

    let st_bytes = std::fs::read(src_dir.join("model.safetensors"))?;
    if !emit_seoul {
        std::fs::write(dst_dir.join("model.safetensors"), &st_bytes)?;
        return Ok(());
    }

    let header_len = usize::try_from(u64::from_le_bytes(
        st_bytes[0..8]
            .try_into()
            .map_err(|err| format!("short header: {err}"))?,
    ))?;
    let payload_start = 8 + header_len;
    let raw_header: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&st_bytes[8..payload_start])?;
    let mut payload = st_bytes[payload_start..].to_vec();

    for tensor_name in VOCAB_TENSORS {
        let val = raw_header
            .get(tensor_name)
            .ok_or_else(|| format!("missing tensor {tensor_name}"))?;
        let entry: SafetensorEntry = serde_json::from_value(val.clone())?;
        let vocab_rows = *entry
            .shape
            .first()
            .ok_or_else(|| format!("empty shape for {tensor_name}"))?;
        let byte_len = entry.data_offsets[1]
            .checked_sub(entry.data_offsets[0])
            .ok_or_else(|| format!("invalid offsets for {tensor_name}"))?;
        let row_bytes = byte_len
            .checked_div(vocab_rows)
            .ok_or_else(|| format!("zero vocab_rows for {tensor_name}"))?;
        let base = entry.data_offsets[0];

        for (tok_a, tok_b) in PARIS_TO_SEOUL_SWAPS {
            let off_a = base + tok_a * row_bytes;
            let off_b = base + tok_b * row_bytes;
            let row_a = payload[off_a..off_a + row_bytes].to_vec();
            let row_b = payload[off_b..off_b + row_bytes].to_vec();
            payload[off_a..off_a + row_bytes].copy_from_slice(&row_b);
            payload[off_b..off_b + row_bytes].copy_from_slice(&row_a);
        }
    }

    let mut out_bytes = Vec::with_capacity(st_bytes.len());
    out_bytes.extend_from_slice(&st_bytes[0..payload_start]);
    out_bytes.extend_from_slice(&payload);
    std::fs::write(dst_dir.join("model.safetensors"), &out_bytes)?;
    Ok(())
}

async fn send_and_collect_text(
    conv_id: &ConversationId,
    input: UserInput,
) -> Result<String, Box<dyn Error>> {
    let cid = conv_id.clone();
    Box::pin(async move {
        let app = get_app()?;
        ensure_target_model_mounted(&app, Some(&cid), Some(&input)).await;
        let mut stream = app.send(cid, input).await?;
        let mut text = String::new();
        while let Some(ev) = stream.next().await {
            match ev {
                ChatEvent::Delta { text: tok } => {
                    text.push_str(&tok);
                }
                ChatEvent::Error(err) => {
                    return Err(format!("turn failed: {err}").into());
                }
                ChatEvent::Done { .. } => {
                    break;
                }
                _ => {}
            }
        }
        Ok(text)
    })
    .await
}

#[test]
fn test_model_switching_across_same_leaf_dirs_and_multi_turn_conversation()
-> Result<(), Box<dyn Error>> {
    let handle = std::thread::Builder::new()
        .name("test-model-switching-e2e".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(|| -> Result<(), String> {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_stack_size(32 * 1024 * 1024)
                .enable_all()
                .build()
                .map_err(|err| format!("tokio runtime build failed: {err}"))?;
            rt.block_on(Box::pin(run_model_switching_scenario()))
                .map_err(|err| err.to_string())
        })?;
    match handle.join() {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(err.into()),
        Err(panic_payload) => Err(format!("test thread panicked: {panic_payload:?}").into()),
    }
}

async fn run_model_switching_scenario() -> Result<(), Box<dyn Error>> {
    let temp = tempdir()?;
    let temp_path = temp.path().canonicalize()?;
    let store_dir = temp_path.join("store");
    let models_dir = store_dir.join("models");
    std::fs::create_dir_all(&models_dir)?;

    // Create two catalogued models (`model-paris` and `model-seoul`)
    let paris_dir = models_dir.join(MODEL_ID_PARIS);
    let seoul_dir = models_dir.join(MODEL_ID_SEOUL);
    create_tiny_model_variant(&paris_dir, false)?;
    create_tiny_model_variant(&seoul_dir, true)?;

    // Also create two external directories sharing the exact same leaf folder name (`flm-tiny`)
    let ext_first_dir: PathBuf = temp_path.join("ext_a").join(SAME_LEAF_DIR_NAME);
    let ext_second_dir: PathBuf = temp_path.join("ext_b").join(SAME_LEAF_DIR_NAME);
    create_tiny_model_variant(&ext_first_dir, false)?;
    create_tiny_model_variant(&ext_second_dir, true)?;

    Box::pin(init_app(AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: Some(8),
        max_attachment_bytes: None,
        auto_title: Some(false),
    }))
    .await?;

    let app = get_app()?;
    let scanned = app.scan_catalogue().await?;
    assert!(
        scanned
            .iter()
            .any(|e| e.id == MODEL_ID_PARIS && e.status.is_ready()),
        "model-paris must be Ready in catalogue"
    );
    assert!(
        scanned
            .iter()
            .any(|e| e.id == MODEL_ID_SEOUL && e.status.is_ready()),
        "model-seoul must be Ready in catalogue"
    );

    // Part 1: Verify Preset::fingerprint differentiates preset.model
    let mut p_paris = flm_chat::Preset::default_assistant();
    p_paris.model = Some(MODEL_ID_PARIS.to_owned());
    let mut p_seoul = flm_chat::Preset::default_assistant();
    p_seoul.model = Some(MODEL_ID_SEOUL.to_owned());
    assert_ne!(
        p_paris.fingerprint("cpu_reference"),
        p_seoul.fingerprint("cpu_reference"),
        "Preset::fingerprint must produce distinct fingerprints when preset.model changes"
    );

    // Part 2: Verify mount_local_model_dir switches between two directories with the SAME leaf name
    Box::pin(mount_local_model_dir(&app, ext_first_dir.clone())).await?;
    assert_eq!(get_mounted_model_dir().as_ref(), Some(&ext_first_dir));
    let conv_leaf = app.create(PresetId::assistant()).await?;
    let leaf_out_first =
        send_and_collect_text(&conv_leaf, UserInput::text("Capital of France?")).await?;
    assert_eq!(leaf_out_first, EXPECTED_PARIS);

    Box::pin(mount_local_model_dir(&app, ext_second_dir.clone())).await?;
    assert_eq!(
        get_mounted_model_dir().as_ref(),
        Some(&ext_second_dir),
        "mount_local_model_dir must switch to ext_b/flm-tiny even though leaf name matches ext_a/flm-tiny"
    );
    let leaf_out_second =
        send_and_collect_text(&conv_leaf, UserInput::text("Capital of Korea?")).await?;
    assert_eq!(leaf_out_second, EXPECTED_SEOUL);

    // Part 3: Multi-turn conversation switching between catalogued models (`model-paris` <-> `model-seoul`)
    Box::pin(mount_local_model_dir(&app, paris_dir.clone())).await?;
    let conv_id = app.create(PresetId::assistant()).await?;

    let clean_dir = |p: &Path| -> PathBuf {
        flm_config::security::canonicalize_clean(p).unwrap_or_else(|err| {
            tracing::debug!("failed canonicalize_clean: {err}");
            p.to_path_buf()
        })
    };

    // Turn 1: Default mounted model (`model-paris`) -> "Paris."
    let out_turn1 =
        send_and_collect_text(&conv_id, UserInput::text("Turn 1: France capital?")).await?;
    assert_eq!(out_turn1, EXPECTED_PARIS);

    // Turn 2: Per-turn model_override (`model-seoul`) -> auto-mounts `model-seoul` and emits "Seoul."
    let out_turn2 = send_and_collect_text(
        &conv_id,
        UserInput::text("Turn 2: Korea capital?").with_model_override(MODEL_ID_SEOUL),
    )
    .await?;
    assert_eq!(out_turn2, EXPECTED_SEOUL);
    assert_eq!(
        get_mounted_model_dir().as_deref().map(&clean_dir),
        Some(clean_dir(&seoul_dir))
    );

    // Turn 3: Slash command `/model model-paris` -> switches preset to `model-paris`
    let slash_out = send_and_collect_text(
        &conv_id,
        UserInput::text(format!("/model {MODEL_ID_PARIS}")),
    )
    .await?;
    assert!(
        slash_out.contains(MODEL_ID_PARIS),
        "expected /model output to confirm {MODEL_ID_PARIS}, got {slash_out:?}"
    );

    // Turn 4: Subsequent turn uses `model-paris` -> emits "Paris."
    let out_turn4 =
        send_and_collect_text(&conv_id, UserInput::text("Turn 4: Back to France?")).await?;
    assert_eq!(out_turn4, EXPECTED_PARIS);
    assert_eq!(
        get_mounted_model_dir().as_deref().map(&clean_dir),
        Some(clean_dir(&paris_dir))
    );

    // Turn 5: Switch via `set_default_preset_model("model-seoul")` -> auto-mounts `model-seoul` and emits "Seoul."
    app.set_default_preset_model(MODEL_ID_SEOUL).await;
    let out_turn5 =
        send_and_collect_text(&conv_id, UserInput::text("Turn 5: Back to Korea?")).await?;
    assert_eq!(out_turn5, EXPECTED_SEOUL);
    assert_eq!(
        get_mounted_model_dir().as_deref().map(&clean_dir),
        Some(clean_dir(&seoul_dir))
    );

    // Verify conversation tree preserves exact turn order and model metadata stamps
    let tree = app.get_conversation(&conv_id).await?;
    let active_msgs = tree.active_messages();
    let non_system: Vec<_> = active_msgs
        .iter()
        .filter(|m| m.role != Role::System)
        .collect();
    // 4 inference turns (2 msgs each) + 1 slash command turn (2 msgs) = 10 messages
    assert_eq!(non_system.len(), 10);
    assert_eq!(non_system[1].meta.model.as_deref(), Some(MODEL_ID_PARIS));
    assert_eq!(non_system[3].meta.model.as_deref(), Some(MODEL_ID_SEOUL));
    assert_eq!(non_system[7].meta.model.as_deref(), Some(MODEL_ID_PARIS));
    assert_eq!(non_system[9].meta.model.as_deref(), Some(MODEL_ID_SEOUL));

    assert_eq!(tree.preset, PresetId::assistant());
    assert_eq!(tree.conversation_id, conv_id);

    if let Some(old_local) = flm_ffi::state::get_local_backend() {
        flm_ffi::state::set_local_backend(None);
        flm_ffi::state::set_mounted_model_dir(None);
        old_local.shutdown();
    }

    Ok(())
}
