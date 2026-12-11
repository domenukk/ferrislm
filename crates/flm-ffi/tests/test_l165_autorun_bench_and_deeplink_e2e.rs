// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive end-to-end verification suite for `L165.G.1`:
//! 1. `flm://` deep-link FFI validation (`parse_deeplink_json`) for `open`, `chat`, `preset`, and
//!    path-traversal / allowlist rejection.
//! 2. Multi-model `autorun_bench` (`execute_autorun_suite`, `write_benchmark_receipts_json`,
//!    `maybe_spawn_autorun_bench`) across two distinct real local models (`model-paris` and
//!    `model-seoul` derived from `models/flm-tiny`), verifying live `"Test"` chat generation
//!    (`"Paris."` vs `"Seoul."`), `ModelBenchmarkReport` metrics, `benchmark_receipts.json`
//!    serialization, and clean `teardown_mounted_local_backend` after the suite completes.
#![cfg(test)]

use std::{
    collections::HashMap,
    error::Error,
    path::{Path, PathBuf},
    sync::Mutex,
};

use flm_ffi::{
    api::{
        app::{
            autorun_bench::{
                AutorunBenchmarkManifest, AutorunBenchmarkReceiptSuite, AutorunSuiteStatus,
                execute_autorun_suite, maybe_spawn_autorun_bench, write_benchmark_receipts_json,
            },
            init_app,
        },
        deeplink::parse_deeplink_json,
        dto::AppConfig,
    },
    get_app, reset_app,
    state::{get_local_backend, get_mounted_model_dir},
};
use serde::Deserialize;
use tempfile::tempdir;

const MODEL_ID_PARIS: &str = "model-paris";
const MODEL_ID_SEOUL: &str = "model-seoul";
const EXPECTED_PARIS: &str = "Paris.";
const EXPECTED_SEOUL: &str = "Seoul.";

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

#[test]
fn test_deeplink_json_routes_and_security_bounds() -> Result<(), Box<dyn Error>> {
    let open_ok: serde_json::Value = serde_json::from_str(&parse_deeplink_json(
        "flm://open?file=/workspace/src/main.rs&line=42",
    ))?;
    assert_eq!(
        open_ok.get("ok").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        open_ok
            .pointer("/deeplink/kind")
            .and_then(serde_json::Value::as_str),
        Some("open")
    );
    assert_eq!(
        open_ok
            .pointer("/deeplink/line")
            .and_then(serde_json::Value::as_u64),
        Some(42)
    );

    let chat_ok: serde_json::Value = serde_json::from_str(&parse_deeplink_json(
        "flm://chat?prompt=Test&preset=assistant",
    ))?;
    assert_eq!(
        chat_ok.get("ok").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        chat_ok
            .pointer("/deeplink/kind")
            .and_then(serde_json::Value::as_str),
        Some("chat")
    );

    let preset_ok: serde_json::Value =
        serde_json::from_str(&parse_deeplink_json("flm://preset?id=assistant"))?;
    assert_eq!(
        preset_ok.get("ok").and_then(serde_json::Value::as_bool),
        Some(true)
    );

    let traversal_rejected: serde_json::Value = serde_json::from_str(&parse_deeplink_json(
        "flm://open?file=/workspace/../etc/passwd",
    ))?;
    assert_eq!(
        traversal_rejected
            .get("ok")
            .and_then(serde_json::Value::as_bool),
        Some(false)
    );

    let preset_rejected: serde_json::Value = serde_json::from_str(&parse_deeplink_json(
        "flm://preset?id=untrusted;rm%20-rf%20/",
    ))?;
    assert_eq!(
        preset_rejected
            .get("ok")
            .and_then(serde_json::Value::as_bool),
        Some(false)
    );

    Ok(())
}

#[tokio::test]
async fn test_autorun_bench_multi_model_suite_receipts_and_teardown() -> Result<(), Box<dyn Error>>
{
    reset_app();
    let dir = tempdir()?;
    let store_dir = dir.path().join("store");
    let models_dir = store_dir.join("models");
    std::fs::create_dir_all(&models_dir)?;

    let paris_dir = models_dir.join(MODEL_ID_PARIS);
    let seoul_dir = models_dir.join(MODEL_ID_SEOUL);
    create_tiny_model_variant(&paris_dir, false)?;
    create_tiny_model_variant(&seoul_dir, true)?;

    let cfg = AppConfig {
        store_dir: store_dir.to_string_lossy().into_owned(),
        models_dir: Some(models_dir.to_string_lossy().into_owned()),
        max_conversations: Some(16),
        snapshot_interval_turns: Some(5),
        default_preset: None,
        max_turn_tokens: Some(128),
        max_attachment_bytes: Some(1024 * 1024),
        auto_title: Some(false),
    };
    Box::pin(init_app(cfg)).await?;
    let app = get_app()?;

    assert!(
        !maybe_spawn_autorun_bench(&app),
        "maybe_spawn_autorun_bench must return false when no manifest exists"
    );

    let manifest = AutorunBenchmarkManifest {
        models: vec![MODEL_ID_PARIS.to_owned(), MODEL_ID_SEOUL.to_owned()],
        prompt_tokens: Some(8),
        decode_tokens: Some(4),
        warmup_tokens: Some(2),
        verify_prompt: Some("Test".to_owned()),
        deeplink_uris: vec![
            "flm://open?file=/workspace/src/lib.rs&line=10".to_owned(),
            "flm://chat?prompt=Verify&preset=assistant".to_owned(),
            "flm://preset?id=assistant".to_owned(),
            "flm://open?file=/workspace/../etc/shadow".to_owned(),
        ],
    };

    let output_dir = dir.path().join("bench_out");
    std::fs::create_dir_all(&output_dir)?;

    let suite = Box::pin(execute_autorun_suite(
        std::sync::Arc::clone(&app),
        output_dir.clone(),
        manifest,
    ))
    .await;

    assert_eq!(suite.status, AutorunSuiteStatus::Completed);
    assert!(suite.active_model.is_none());
    assert_eq!(suite.results.len(), 2);
    assert_eq!(suite.deeplink_receipts.len(), 4);

    assert_eq!(
        suite.deeplink_receipts[0]
            .get("ok")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        suite.deeplink_receipts[1]
            .get("ok")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        suite.deeplink_receipts[2]
            .get("ok")
            .and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(
        suite.deeplink_receipts[3]
            .get("ok")
            .and_then(serde_json::Value::as_bool),
        Some(false)
    );

    let paris_receipt = &suite.results[0];
    assert_eq!(paris_receipt.model_id, MODEL_ID_PARIS);
    assert!(
        paris_receipt.mount_error.is_none(),
        "unexpected mount error for {MODEL_ID_PARIS}: {:?}",
        paris_receipt.mount_error
    );
    assert!(paris_receipt.mount_ms > 0.0);
    assert_eq!(paris_receipt.verify_output.as_deref(), Some(EXPECTED_PARIS));
    assert!(paris_receipt.verify_error.is_none());
    let paris_rep = paris_receipt
        .benchmark_report
        .as_ref()
        .expect("benchmark_report must be present for model-paris");
    assert!(paris_rep.prefill_tok_per_s > 0.0);
    assert!(paris_rep.decode_tok_per_s > 0.0);
    assert!(
        paris_receipt
            .benchmark_decoded_text
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    );

    let seoul_receipt = &suite.results[1];
    assert_eq!(seoul_receipt.model_id, MODEL_ID_SEOUL);
    assert!(
        seoul_receipt.mount_error.is_none(),
        "unexpected mount error for {MODEL_ID_SEOUL}: {:?}",
        seoul_receipt.mount_error
    );
    assert!(seoul_receipt.mount_ms > 0.0);
    assert_eq!(seoul_receipt.verify_output.as_deref(), Some(EXPECTED_SEOUL));
    assert!(seoul_receipt.verify_error.is_none());
    let seoul_rep = seoul_receipt
        .benchmark_report
        .as_ref()
        .expect("benchmark_report must be present for model-seoul");
    assert!(seoul_rep.prefill_tok_per_s > 0.0);
    assert!(seoul_rep.decode_tok_per_s > 0.0);

    // Verify clean teardown after multi-model suite finishes
    assert!(
        get_local_backend().is_none(),
        "local backend must be torn down after execute_autorun_suite completes"
    );
    assert!(
        get_mounted_model_dir().is_none(),
        "mounted model dir must be cleared after execute_autorun_suite completes"
    );

    // Verify benchmark_receipts.json on disk
    let receipts_path = output_dir.join("benchmark_receipts.json");
    write_benchmark_receipts_json(&output_dir, &suite);
    assert!(
        receipts_path.is_file(),
        "benchmark_receipts.json must exist on disk"
    );
    let raw_receipts = std::fs::read_to_string(&receipts_path)?;
    let parsed_suite: AutorunBenchmarkReceiptSuite = serde_json::from_str(&raw_receipts)?;
    assert_eq!(parsed_suite.status, AutorunSuiteStatus::Completed);
    assert_eq!(parsed_suite.results.len(), 2);
    assert_eq!(
        parsed_suite.results[0].verify_output.as_deref(),
        Some(EXPECTED_PARIS)
    );
    assert_eq!(
        parsed_suite.results[1].verify_output.as_deref(),
        Some(EXPECTED_SEOUL)
    );

    reset_app();
    Ok(())
}
