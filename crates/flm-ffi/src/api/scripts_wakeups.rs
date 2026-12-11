//! OS wake-up planning and direct headless/JNI execution for due scheduled scripts and durable timers (`L109.B.1`, `L109.C.1`).
//!
//! The in-process ticker in [`super::scripts`] only runs while the app is alive. Platform
//! shells (Android `AlarmManager` + `WorkManager`, iOS `BGTaskScheduler`, Desktop `flm serve`)
//! ask for the next due instant through [`scheduled_script_wakeup_plan`], arm an OS timer for
//! `min(ScriptScheduler::next_due_at_ms(), DurableOrchestrator::next_due_at_ms())`, and when
//! woken call [`fire_due_scheduled_tasks`] or [`fire_due_scheduled_tasks_headless_sync`].

use flm_chat::{ChatError, scripts::now_unix_ms};

pub use crate::state::get_or_init_headless_app;
use crate::{
    api::scripts::{scheduler_for, scheduler_without_ticker},
    names::TARGET_FLM_FFI,
    state::{block_on_bg_runtime, get_app, run_boundary_async, run_boundary_sync},
};

/// Snapshot of what an OS-level wake-up must be armed against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledScriptWakeupPlan {
    /// Store directory of the active app; the headless wake-up re-initialises against it.
    pub store_dir: String,
    /// Earliest armed fire time in Unix milliseconds across `ScriptScheduler` and `DurableOrchestrator`, `None` when nothing is armed.
    pub next_due_at_ms: Option<u64>,
    /// Total number of armed tasks and durable timers in the ledger.
    pub armed_count: u32,
    /// Wall-clock reference used to derive relative delays on the Dart side.
    pub now_ms: u64,
}

/// Returns the next due instant (`min(ScriptScheduler, DurableOrchestrator)`) and store directory for arming an OS wake-up (`L109.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized, the ledger cannot be opened, or the
/// store directory is not valid UTF-8.
pub async fn scheduled_script_wakeup_plan() -> Result<ScheduledScriptWakeupPlan, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let scheduler = scheduler_for(&app)?;
        let store_dir = app
            .store_dir()
            .to_str()
            .ok_or_else(|| ChatError::Internal {
                details: format!(
                    "store dir is not valid UTF-8: {}",
                    app.store_dir().display()
                ),
            })?
            .to_owned();
        let (next_due_at_ms, armed_count) = app.unified_next_due_at_ms(&scheduler)?;
        Ok(ScheduledScriptWakeupPlan {
            store_dir,
            next_due_at_ms,
            armed_count,
            now_ms: now_unix_ms(),
        })
    })
    .await
}

/// Fires every due task across both `ScriptScheduler` and `DurableOrchestrator` (`L109.B.1`, `L109.C.1`).
///
/// Runs due scripts and headless prompts to completion, calls `release_post_batch_resources()`,
/// and returns the fired IDs.
///
/// # Errors
/// Returns [`ChatError`] if the app is uninitialized or the ledger cannot be written.
pub async fn fire_due_scheduled_tasks() -> Result<Vec<String>, ChatError> {
    run_boundary_async(|| async move {
        let app = get_app()?;
        let scheduler = scheduler_for(&app)?;
        let fired = app
            .tick_unified_scheduled_tasks(&scheduler, now_unix_ms())
            .await?;
        tracing::info!(
            target: TARGET_FLM_FFI,
            ?fired,
            "wake-up fired due scheduled scripts and durable timers"
        );
        Ok(fired)
    })
    .await
}

/// Initialises (or reuses) the chat application runtime in headless background worker mode
/// with [`flm_chat::background_service_budget::LazyHeadlessServiceBackend`] (`L73.C.2`, `L109.B.1`, `L109.C.1`).
///
/// Starts in Tier 0 (`RamBudgetClass::BackgroundService`) with `0` model weights mapped
/// (`model_weights_mapped_bytes() == 0`) and `0` `SlotPool` buffers allocated, lazily promotes
/// to Tier 1 if a due task requires LLM inference, and reuses `APP_STATE` (`GLOBAL_APP`) if
/// already initialized for `store_dir`.
///
/// # Errors
/// Returns [`ChatError`] if storage validation fails.
pub async fn init_app_headless(store_dir: String) -> Result<(), ChatError> {
    if get_app().is_ok() {
        return Ok(());
    }
    Box::pin(run_boundary_async(|| async move {
        let app = Box::pin(get_or_init_headless_app(&store_dir)).await?;
        tracing::debug!(
            target: TARGET_FLM_FFI,
            store_dir = %app.store_dir().display(),
            "headless app initialized or reused"
        );
        Ok(())
    }))
    .await
}

/// Synchronously initializes or reuses `APP_STATE` for `store_dir`, fires all due tasks across
/// `ScriptScheduler` and `DurableOrchestrator`, shrinks Tier 1 resources back to `0`, and returns
/// `(fired_ids, updated_wakeup_plan)` (`L109.C.1`).
///
/// # Errors
/// Returns [`ChatError`] if initialization or ticking fails.
#[flutter_rust_bridge::frb(ignore)]
pub fn fire_due_scheduled_tasks_headless_sync(
    store_dir: &str,
) -> Result<(Vec<String>, ScheduledScriptWakeupPlan), ChatError> {
    let owned_dir = store_dir.to_owned();
    run_boundary_sync(move || {
        block_on_bg_runtime(Box::pin(async move {
            let app = Box::pin(get_or_init_headless_app(&owned_dir)).await?;
            let scheduler = scheduler_without_ticker(&app).map_err(|err| ChatError::Internal {
                details: err.to_string(),
            })?;
            let fired = app
                .tick_unified_scheduled_tasks(&scheduler, now_unix_ms())
                .await?;
            let (next_due_at_ms, armed_count) = app.unified_next_due_at_ms(&scheduler)?;
            let plan = ScheduledScriptWakeupPlan {
                store_dir: owned_dir,
                next_due_at_ms,
                armed_count,
                now_ms: now_unix_ms(),
            };
            Ok((fired, plan))
        }))
    })
}

/// Checks whether any background or scheduled Python script queued host OS side effects.
///
/// Returns `true` when created calendar events, external intents, Android intents, broadcast
/// subscriptions, AI intent replies, iOS Shortcuts, or Live Activities await `MethodChannel` flush.
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn has_pending_host_device_side_effects() -> bool {
    flm_agent::SystemHostDeviceBridge::shared().has_pending_side_effects()
        || flm_agent::tools::MobileIntentRuntimeHandle::shared().has_pending_outbound()
}

/// Direct JNI wake-up entrypoint (`L109.C.1`) enabling `FerrislmScheduledScriptWorker` to execute due
/// tasks in Rust (`get_or_init_headless_app`) without cold-booting a second `FlutterEngine` / Dart VM.
#[flutter_rust_bridge::frb(ignore)]
pub use crate::jni_wakeup_bridge::{
    Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeFireDueScheduledTasks,
    Java_com_ferrislm_app_service_FerrislmScheduledScriptWorker_nativeHasPendingDeviceSideEffects,
};
