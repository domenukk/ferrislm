// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance tests for `L80.H.7`: `OperationProgress` streaming across `ModelMount`,
//! `Download`, `Quantize`, `Prefill`, `Compaction`, and `cancel_download`.
#![cfg(test)]

use std::error::Error;

use flm_chat::{ChatEvent, OperationKind, OperationProgress, OperationStage};
use flm_ffi::api::{
    AppConfig, FfiBackendConfig, cancel_download, configure_backend,
    drain_operation_progress_events, init_app, on_android_trim_memory_report,
    subscribe_operation_progress_events,
};
use tempfile::tempdir;

const TEST_CORRUPT_MODEL_ID: &str = "corrupt-model-fixture";
const TEST_DOWNLOAD_MODEL_ID: &str = "edge0-8b";
const ANDROID_TRIM_COMPLETE_LEVEL: i32 = 80;
const MIN_EXPECTED_MOUNT_STAGES: usize = 3;

#[tokio::test]
async fn test_corrupt_model_dir_emits_at_least_three_mount_stages_and_failed_stage()
-> Result<(), Box<dyn Error>> {
    let temp = tempdir()?;
    let store_dir = temp.path().join("store");
    let corrupt_model_dir = temp.path().join(TEST_CORRUPT_MODEL_ID);
    tokio::fs::create_dir_all(&corrupt_model_dir).await?;

    // Write a corrupt checkpoint directory (invalid config.json and truncated safetensors)
    tokio::fs::write(
        corrupt_model_dir.join("config.json"),
        b"{corrupt_json: true",
    )
    .await?;
    tokio::fs::write(
        corrupt_model_dir.join("model.safetensors"),
        b"not-a-valid-safetensors-header",
    )
    .await?;

    init_app(AppConfig {
        store_dir: store_dir.display().to_string(),
        models_dir: None,
        max_conversations: None,
        snapshot_interval_turns: None,
        default_preset: None,
        max_turn_tokens: None,
        max_attachment_bytes: None,
        auto_title: Some(false),
    })
    .await?;

    let initial_drained = drain_operation_progress_events();
    assert!(initial_drained.len() <= 256);
    let mut progress_rx = subscribe_operation_progress_events();

    let mount_res = configure_backend(FfiBackendConfig::Local {
        model_dir: corrupt_model_dir.display().to_string(),
    })
    .await;
    assert!(
        mount_res.is_err(),
        "mounting a corrupt model directory must return an error"
    );

    let mut streamed_mount_events: Vec<OperationProgress> = Vec::new();
    while let Ok(progress) = progress_rx.try_recv() {
        if progress.op == OperationKind::ModelMount {
            streamed_mount_events.push(progress);
        }
    }

    assert!(
        streamed_mount_events.len() >= MIN_EXPECTED_MOUNT_STAGES,
        "expected >= {MIN_EXPECTED_MOUNT_STAGES} ModelMount stages on corrupt model dir, got {}: {:?}",
        streamed_mount_events.len(),
        streamed_mount_events
    );

    let non_failed_stages: Vec<&OperationProgress> = streamed_mount_events
        .iter()
        .filter(|ev| !ev.stage.is_failed())
        .collect();
    assert!(
        non_failed_stages.len() >= MIN_EXPECTED_MOUNT_STAGES,
        "expected >= {MIN_EXPECTED_MOUNT_STAGES} pre-failure mount stages (Validating, InitializingDevice, LoadingWeights), got {}: {:?}",
        non_failed_stages.len(),
        non_failed_stages
    );

    let failed_event = streamed_mount_events
        .iter()
        .find(|ev| ev.stage.is_failed())
        .ok_or("expected a Failed stage on a corrupt model dir")?;
    assert_eq!(failed_event.stage.as_str(), "Failed");
    assert!(
        failed_event
            .stage
            .failure_reason()
            .is_some_and(|r| !r.is_empty()),
        "Failed stage must carry a non-empty diagnostic failure reason"
    );

    Ok(())
}

#[tokio::test]
async fn test_cancel_download_signals_watcher_and_emits_cancelled_progress()
-> Result<(), Box<dyn Error>> {
    let watch_rx = flm_chat::models::register_download_cancellation(TEST_DOWNLOAD_MODEL_ID);
    assert!(
        !*watch_rx.borrow(),
        "newly registered download cancellation token must start uncancelled"
    );

    let mut progress_rx = subscribe_operation_progress_events();
    let cancelled = cancel_download(TEST_DOWNLOAD_MODEL_ID.to_owned()).await?;
    assert!(
        cancelled,
        "cancel_download must return true for a registered active download"
    );
    assert!(
        *watch_rx.borrow(),
        "cancel_download must notify the active download watch receiver"
    );

    let mut saw_cancelled_stage = false;
    while let Ok(progress) = progress_rx.try_recv() {
        if progress.op == OperationKind::Download && progress.stage == OperationStage::Cancelled {
            saw_cancelled_stage = true;
            break;
        }
    }
    assert!(
        saw_cancelled_stage,
        "cancel_download must emit OperationProgress {{ op: Download, stage: Cancelled }}"
    );

    Ok(())
}

#[test]
fn test_operation_progress_variants_and_trim_memory_event() -> Result<(), Box<dyn Error>> {
    let all_ops = [
        OperationKind::ModelMount,
        OperationKind::Download,
        OperationKind::Quantize,
        OperationKind::Prefill,
        OperationKind::Compaction,
    ];
    for op in all_ops {
        let progress = OperationProgress::new(op, 2, 4, OperationStage::Transferring);
        let chat_ev = ChatEvent::from(progress.clone());
        assert_eq!(chat_ev.event_type(), "operation_progress");
        assert_eq!(chat_ev.as_operation_progress(), Some(progress));
    }

    let mut progress_rx = subscribe_operation_progress_events();
    let report = on_android_trim_memory_report(ANDROID_TRIM_COMPLETE_LEVEL)?;
    assert!(report.active_generation_preserved);
    let mut saw_trim = false;
    while let Ok(progress) = progress_rx.try_recv() {
        if matches!(progress.stage, OperationStage::MemoryTrimmed { .. }) {
            saw_trim = true;
            break;
        }
    }
    assert!(
        saw_trim,
        "on_android_trim_memory_report must surface OperationStage::MemoryTrimmed event"
    );

    Ok(())
}
