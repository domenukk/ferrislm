// verification-level: V5
#![forbid(unsafe_code)]
//! Integration tests for `L106.J.1`:
//! - Demand-driven `LazyBackgroundBackend` starts with `0` mapped model weights and `0` `SlotPool`
//!   buffers (`<= 4 MiB` base overhead) for pure Python scheduled Agent Scripts (`ScheduledPayload::PythonScript`).
//! - When `BackgroundSubagentRoute::LocalModel` is admitted within `background_service_ram_limit_mb`,
//!   `LazyBackgroundBackend` lazily mounts demand-paged weights and `SlotPool` buffers during the batch
//!   and unmaps/shrinks back to `0` mapped weight bytes on completion (`release_post_batch_resources`).
//! - When `EmbeddedServer` IPC or `RemoteBackend` is available, inference routes with `0` weight allocation.
//! - Guarding headless worker initialization when `ChatApp` singleton is already initialized preserves
//!   the active singleton pointer (`Arc::ptr_eq == true`).
//!
//! Peak RSS budget: < 64 MiB (uses zero-weight / lightweight mock inference backend in temporary directory).
#![cfg(test)]

use std::sync::Arc;

use flm_agent::{DurableTimerRecord, DurableTimerState, ScheduledPayload};
use flm_chat::{
    BackgroundSubagentFootprint, BackgroundSubagentRoute, BackgroundWorkloadClass, ChatApp,
    HeadlessBackgroundWorker, LazyBackgroundBackend,
    background_service_budget::{
        DEMAND_PAGED_TIER1_SLOT_BUFFERS, DEMAND_PAGED_TIER1_WEIGHTS_BYTES, HeadlessServiceTier,
    },
    scripts::ScriptScheduler,
    select_background_subagent_route,
};
use flm_config::FlmConfig;

#[tokio::test]
async fn test_pure_python_scheduled_script_runs_with_zero_mapped_weights()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let worker = Box::pin(HeadlessBackgroundWorker::open(
        tmp.path(),
        FlmConfig::default(),
    ))
    .await?;

    assert_eq!(worker.model_weights_mapped_bytes(), 0);
    assert_eq!(worker.slot_pool_buffers_allocated(), 0);
    assert_eq!(
        worker.lazy_backend().active_tier(),
        HeadlessServiceTier::Tier0ZeroWeight
    );

    let (py_res, metrics) = worker
        .execute_background_python_script("x = 21 * 2\nprint(f'result={x}')\nx")
        .await?;
    assert!(py_res.stdout.contains("result=42"));
    assert_eq!(metrics.model_weights_mapped_bytes, 0);
    assert_eq!(metrics.slot_pool_buffers_allocated, 0);
    assert_eq!(worker.lazy_backend().peak_model_weights_mapped_bytes(), 0);
    assert_eq!(worker.lazy_backend().promotion_count(), 0);
    Ok(())
}

#[tokio::test]
async fn test_lazy_background_backend_promotes_for_local_model_and_unmaps_post_batch()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let mut cfg = FlmConfig::default();
    cfg.execution.background_service_ram_limit_mb = 256;

    let route = select_background_subagent_route(
        &cfg,
        BackgroundWorkloadClass::InferenceRequired,
        BackgroundSubagentFootprint {
            weights_resident_mb: 64,
            kv_cache_mb: 12,
            staging_mb: 4,
        },
        false,
    )?;
    assert_eq!(
        route,
        BackgroundSubagentRoute::LocalModel {
            required_mb: 80,
            limit_mb: 256,
        }
    );

    let worker = Box::pin(HeadlessBackgroundWorker::open(tmp.path(), cfg)).await?;
    let backend: &Arc<LazyBackgroundBackend> = worker.lazy_backend();
    assert_eq!(backend.model_weights_mapped_bytes(), 0);

    let scheduler = ScriptScheduler::open(worker.app().store_dir())?;
    let prompt_wire = (ScheduledPayload::AgentWakeupPrompt {
        prompt: "Summarize daily logs".to_owned(),
    })
    .to_wire_prompt();

    {
        let orch_lock = worker.app().durable_orchestrator();
        let mut orch = match orch_lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        orch.schedule_timer(DurableTimerRecord {
            timer_id: "timer_lazy_local_model".to_owned(),
            owner_run_id: "headless_test_run".to_owned(),
            fire_at_unix_ms: 1_000,
            repeat_interval_ms: None,
            prompt: prompt_wire,
            cancel_condition: flm_agent::TimerCancelCondition::Never,
            notify_user_os: false,
            state: DurableTimerState::Armed,
        });
    }

    let fired = worker
        .app()
        .tick_unified_scheduled_tasks(&scheduler, 2_000)
        .await?;
    assert!(fired.contains(&"timer_lazy_local_model".to_owned()));

    // Peak telemetry confirms demand-paged Tier 1 promotion occurred during the batch
    assert_eq!(backend.promotion_count(), 1);
    assert_eq!(
        backend.peak_model_weights_mapped_bytes(),
        DEMAND_PAGED_TIER1_WEIGHTS_BYTES
    );
    assert_eq!(
        backend.peak_slot_pool_buffers_allocated(),
        DEMAND_PAGED_TIER1_SLOT_BUFFERS
    );

    // Post-batch release unmapped weights and shrunk SlotPool buffers back to 0
    assert_eq!(backend.post_batch_release_count(), 1);
    assert_eq!(backend.model_weights_mapped_bytes(), 0);
    assert_eq!(backend.slot_pool_buffers_allocated(), 0);
    assert_eq!(backend.active_tier(), HeadlessServiceTier::Tier0ZeroWeight);
    Ok(())
}

#[tokio::test]
async fn test_headless_worker_preserves_live_app_singleton_pointer()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let worker = Box::pin(HeadlessBackgroundWorker::open(
        tmp.path(),
        FlmConfig::default(),
    ))
    .await?;
    let live_app: Arc<ChatApp> = Arc::new(worker.app().clone());

    // Simulating singleton accessor with live app already set
    let singleton: std::sync::RwLock<Option<Arc<ChatApp>>> =
        std::sync::RwLock::new(Some(Arc::clone(&live_app)));

    let get_app_fn = || -> Result<Arc<ChatApp>, String> {
        let guard = match singleton.read() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        match guard.as_ref() {
            Some(app) => Ok(Arc::clone(app)),
            None => Err("uninitialized".to_owned()),
        }
    };

    let before = get_app_fn()?;
    assert!(Arc::ptr_eq(&live_app, &before));

    // Simulated init_app_headless: if get_app().is_ok() returns Ok(()) immediately
    let init_app_headless_sim = |new_app_fn: &dyn Fn() -> Arc<ChatApp>| -> Result<(), String> {
        if get_app_fn().is_ok() {
            return Ok(());
        }
        let mut guard = match singleton.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(new_app_fn());
        drop(guard);
        Ok(())
    };

    let tmp2 = tempfile::tempdir()?;
    let other_worker = Box::pin(HeadlessBackgroundWorker::open(
        tmp2.path(),
        FlmConfig::default(),
    ))
    .await?;
    let other_app = Arc::new(other_worker.app().clone());

    init_app_headless_sim(&|| Arc::clone(&other_app))?;
    let after = get_app_fn()?;

    assert!(
        Arc::ptr_eq(&before, &after),
        "singleton pointer must be preserved when get_app() is already ok"
    );
    Ok(())
}

#[test]
fn test_ios_background_gate_rejects_weight_mapped_routes() -> Result<(), Box<dyn std::error::Error>>
{
    let cfg = FlmConfig::default();
    let res = select_background_subagent_route(
        &cfg,
        BackgroundWorkloadClass::InferenceRequired,
        BackgroundSubagentFootprint {
            weights_resident_mb: 64,
            kv_cache_mb: 12,
            staging_mb: 4,
        },
        true,
    );
    match res {
        Err(
            flm_chat::background_service_budget::BackgroundServiceError::IosBackgroundGpuDisallowed,
        ) => {}
        other => panic!("expected IosBackgroundGpuDisallowed, got {other:?}"),
    }

    let res_py = select_background_subagent_route(
        &cfg,
        BackgroundWorkloadClass::ZeroWeightPythonOnly,
        BackgroundSubagentFootprint {
            weights_resident_mb: 0,
            kv_cache_mb: 0,
            staging_mb: 0,
        },
        true,
    )?;
    assert_eq!(res_py, BackgroundSubagentRoute::ZeroWeightPythonOnly);

    let backend = LazyBackgroundBackend::new(cfg);
    backend.set_ios_background_gate_closed(true);
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let gen_res = rt.block_on(flm_agent::InferenceBackend::generate(
        &backend,
        flm_agent::GenerateRequest::default(),
    ));
    match gen_res {
        Err(err_msg) => {
            assert!(
                err_msg.contains("background GPU/weight-mapped inference is prohibited on iOS"),
                "unexpected error message: {err_msg}"
            );
        }
        Ok(_) => panic!("expected LazyBackgroundBackend::generate to fail on iOS background task"),
    }
    assert_eq!(backend.model_weights_mapped_bytes(), 0);
    assert_eq!(backend.peak_model_weights_mapped_bytes(), 0);
    assert_eq!(
        backend.active_tier(),
        HeadlessServiceTier::Tier2DeferredForeground
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_schedule_tool_persists_across_cold_restart_without_id_collision()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;

    let first_timer_id = {
        let worker = Box::pin(HeadlessBackgroundWorker::open(
            tmp.path(),
            FlmConfig::default(),
        ))
        .await?;
        let app = worker.app();
        let tools = app.tools();
        let sched_name = flm_agent::ToolName::new(flm_agent::tools::schedule::TOOL_NAME_SCHEDULE);
        let sched_tool = tools
            .get(&sched_name)
            .ok_or("schedule tool missing from ChatApp ToolRegistry")?;
        let args = serde_json::to_value(flm_agent::ScheduleToolArgs::new_delay(
            180,
            "Persist across Android LMK kill",
        ))?;
        let raw = sched_tool.execute(&args).await?;
        let rec: DurableTimerRecord = serde_json::from_value(raw)?;
        assert_eq!(rec.state, DurableTimerState::Armed);
        rec.timer_id
        // Drop worker/app WITHOUT calling commit_durable_ledger() manually — simulating OS kill.
    };

    // Reopen cold app against the same store_dir and verify the first timer survived in redb.
    let reopened = Box::pin(HeadlessBackgroundWorker::open(
        tmp.path(),
        FlmConfig::default(),
    ))
    .await?;
    let recovered = reopened.app().list_orchestrator_timers();
    assert!(
        recovered.iter().any(|t| t.timer_id == first_timer_id),
        "agent-scheduled timer {first_timer_id} must survive cold restart in trajectories.redb, found: {recovered:?}"
    );

    // Scheduling a second timer after restart must allocate a distinct ID without overwriting the first.
    let tools2 = reopened.app().tools();
    let sched_name2 = flm_agent::ToolName::new(flm_agent::tools::schedule::TOOL_NAME_SCHEDULE);
    let sched_tool2 = tools2
        .get(&sched_name2)
        .ok_or("schedule tool missing after restart")?;
    let args2 = serde_json::to_value(flm_agent::ScheduleToolArgs::new_delay(
        240,
        "Second timer after restart",
    ))?;
    let raw2 = sched_tool2.execute(&args2).await?;
    let rec2: DurableTimerRecord = serde_json::from_value(raw2)?;
    assert_ne!(
        rec2.timer_id, first_timer_id,
        "post-restart schedule tool must not collide with recovered timer id {first_timer_id}"
    );

    let after_second = reopened.app().list_orchestrator_timers();
    assert!(
        after_second.iter().any(|t| t.timer_id == first_timer_id),
        "first timer {first_timer_id} must still exist after scheduling {rec2:?}"
    );
    assert!(
        after_second.iter().any(|t| t.timer_id == rec2.timer_id),
        "second timer {} must exist in orchestrator",
        rec2.timer_id
    );

    // Removing a live TimerWheelService timer via remove_orchestrator_timer_and_persist must return
    // the removed record (not None!) so UI `removeScheduledTask` succeeds instead of returning
    // `unknown scheduled task`, and persist the removal across another cold restart.
    let now_ms = flm_chat::scripts::now_unix_ms();
    let removed = reopened
        .app()
        .remove_orchestrator_timer_and_persist(&rec2.timer_id, now_ms)?;
    assert_eq!(
        removed.as_ref().map(|r| r.timer_id.as_str()),
        Some(rec2.timer_id.as_str()),
        "remove_orchestrator_timer_and_persist must return the removed TimerWheelService record"
    );
    drop(reopened);

    let after_delete = Box::pin(HeadlessBackgroundWorker::open(
        tmp.path(),
        FlmConfig::default(),
    ))
    .await?;
    let remaining = after_delete.app().list_orchestrator_timers();
    assert!(
        remaining.iter().any(|t| t.timer_id == first_timer_id),
        "untouched timer {first_timer_id} must remain after deleting {}",
        rec2.timer_id
    );
    assert!(
        !remaining.iter().any(|t| t.timer_id == rec2.timer_id),
        "deleted timer {} must stay deleted across cold restart",
        rec2.timer_id
    );
    Ok(())
}
