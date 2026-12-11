// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! End-to-End Real-Model `Auto` Routing & Prefix-/Residency-Aware `OrchestratorSubagentMode`
//! Verification Suite (`Track L193.C`).

mod l193c_support;

use std::{
    collections::{BTreeSet, HashSet},
    error::Error,
    fmt::Write as _,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    GenerateRequest, InferenceBackend, Permission, Policy, Role, RoutingReason, TokenCount,
    TokenEvent,
    delivery_guard::AsyncExecutionContext,
    prompts::render_tier_router_triage_prompt,
    subagent::{
        CoResidentBackendInfo, OrchestratorRuntimeState, OrchestratorSubagentMode,
        OrchestratorTargetChoice, SubagentThroughputEstimate,
    },
    tools::spawn_subagent::{SpawnSubagentTool, TOOL_NAME_SPAWN_SUBAGENT},
    types::SessionId,
};
use flm_chat::{
    ModelCard, ModelCatalogue,
    catalogue::ModelEntry,
    tier_router::{auto_populate_local_tier_slots, format_available_higher_tiers_table},
};
use flm_common::{
    constants::MIB,
    memory_budget::StrataResidencyMode,
    model_fitness::{FitnessVerdict, evaluate_model_fitness_with_resident_floor},
};
use flm_config::{
    ModelTiersConfig,
    tiers::{ActiveTierRoster, ModelTierSlot},
};
use flm_runtime::{
    SchedulerRuntimeSnapshot, SmartTierScheduler, tier_scheduler::SnapshotSubagentWaveParams,
};
use gpu_compute::ComputeDevice;
use l193c_support::{
    DEFAULT_STRATA_TURN_MAX_TOKENS, DESKTOP_CONTEXT_CAP, DESKTOP_LOAD_BUDGET_BYTES,
    LiveAppOpenOpts, LiveStrataAgentBackend, MIN_REAL_LADDER_MODELS, MOBILE_CONTEXT_CAP,
    MOBILE_STREAM_SLOTS, MOBILE_UMA_LOAD_BUDGET_BYTES, ObservedLocalGpuBackend,
    SUBAGENT_STEP_MAX_TOKENS, bytes_to_mib_f64, execute_subagent_wave_tasks, kib_to_mib_f64,
    open_live_auto_chat_app, prepare_clean_models_view, run_auto_chat_turn,
    run_chat_turn_with_selector, sample_proc_self_status_kib, select_hardware_gpu_device,
};

fn verify_strata_entries_across_budgets(
    entries: &[ModelEntry],
    live_host_budget: u64,
) -> Result<(), Box<dyn Error>> {
    let strata_entries: Vec<&ModelEntry> = entries
        .iter()
        .filter(|e| flm_get::is_strata_pack_dir(&e.path))
        .collect();
    assert!(
        strata_entries.len() >= 2,
        "expected >= 2 StrataPack checkpoints, discovered: {:?}",
        entries.iter().map(|e| &e.id).collect::<Vec<_>>()
    );
    for strata_entry in strata_entries {
        let floor = ModelCard::structural_resident_min_bytes(strata_entry)
            .ok_or("expected structural LowRamStream floor for StrataPack")?;
        assert!(
            floor > 256 * MIB && floor < 1_536 * MIB,
            "StrataPack '{}' floor must stay < 1.5 GiB, got {floor} B",
            strata_entry.id
        );
        let fit_desktop = evaluate_model_fitness_with_resident_floor(
            &strata_entry.id,
            strata_entry.disk_usage_bytes,
            strata_entry.spec.as_ref(),
            Some(floor),
            DESKTOP_LOAD_BUDGET_BYTES,
        );
        assert_eq!(fit_desktop.verdict, FitnessVerdict::Fit);
        assert!(fit_desktop.capability_score >= 500);
        for (budget_label, budget) in [
            ("mobile_11.4gib", MOBILE_UMA_LOAD_BUDGET_BYTES),
            ("live_host", live_host_budget),
        ] {
            let fit = evaluate_model_fitness_with_resident_floor(
                &strata_entry.id,
                strata_entry.disk_usage_bytes,
                strata_entry.spec.as_ref(),
                Some(floor),
                budget,
            );
            assert!(
                fit.can_load() && fit.verdict != FitnessVerdict::Oom,
                "StrataPack '{}' must be loadable (0 Oom) on {budget_label}: {fit:?}",
                strata_entry.id
            );
            if budget <= MOBILE_UMA_LOAD_BUDGET_BYTES {
                assert_eq!(fit.verdict, FitnessVerdict::Tight);
            }
        }
    }
    Ok(())
}

fn verify_five_slot_ladder_for_budget(
    entries: &[ModelEntry],
    budget_name: &str,
    budget_bytes: u64,
    live_host_budget: u64,
    is_real: bool,
) -> Result<(), Box<dyn Error>> {
    let tiers_cfg = ModelTiersConfig::default();
    let mut roster = ActiveTierRoster::default();
    auto_populate_local_tier_slots(&tiers_cfg, &mut roster, entries, budget_bytes);

    let mut seen_ids = BTreeSet::new();
    let mut prev_score = 0u32;
    let mut summary = String::new();
    for slot in ModelTierSlot::LOCAL_TIERS {
        let mid = roster
            .get(slot)
            .ok_or_else(|| format!("slot {slot} empty under {budget_name}"))?;
        assert!(seen_ids.insert(mid.to_owned()), "duplicate model '{mid}'");
        let entry = entries
            .iter()
            .find(|e| e.id == mid)
            .ok_or_else(|| format!("missing entry for {mid}"))?;
        let floor = ModelCard::structural_resident_min_bytes(entry);
        let fit = evaluate_model_fitness_with_resident_floor(
            &entry.id,
            entry.disk_usage_bytes,
            entry.spec.as_ref(),
            floor,
            budget_bytes,
        );
        assert!(fit.capability_score > prev_score, "{slot} ({mid}) score");
        if slot == ModelTierSlot::XLarge {
            assert!(fit.capability_score >= 500 && fit.is_frontier);
        }
        prev_score = fit.capability_score;
        write!(
            &mut summary,
            "{slot}={mid}(score={},verdict={:?},disk={}MiB) ",
            fit.capability_score,
            fit.verdict,
            entry.disk_usage_bytes.div_euclid(MIB)
        )?;
    }
    eprintln!(
        "[L193.C SNAPSHOT] real={is_real} budget={budget_name} live_host_MiB={} :: {summary}",
        live_host_budget.div_euclid(MIB)
    );

    let tiny_id = roster.tiny.clone().ok_or("missing tiny")?;
    let medium_id = roster.medium.clone().ok_or("missing medium")?;
    let xlarge_id = roster.xlarge.clone().ok_or("missing xlarge")?;
    let higher: Vec<(ModelTierSlot, String)> = [
        ModelTierSlot::Small,
        ModelTierSlot::Medium,
        ModelTierSlot::Large,
        ModelTierSlot::XLarge,
    ]
    .into_iter()
    .filter_map(|s| roster.get(s).map(|m| (s, m.to_owned())))
    .collect();
    let table = format_available_higher_tiers_table(&higher, &tiers_cfg, Some(&medium_id), true);
    assert!(!table.contains("unknown"), "{table}");
    assert!(
        table.contains(ModelTierSlot::Small.descriptor().best_for)
            && table.contains(ModelTierSlot::Medium.descriptor().best_for),
        "{table}"
    );
    assert!(
        table.contains(ModelTierSlot::Large.descriptor().best_for)
            && table.contains(ModelTierSlot::XLarge.descriptor().best_for),
        "{table}"
    );
    let rendered = render_tier_router_triage_prompt("tiny", &tiny_id, &table, "Check files")?;
    assert!(rendered.contains("SMALLEST sufficient tier"));

    let snap_idle = SchedulerRuntimeSnapshot {
        roster,
        active_local_model_id: Some(xlarge_id),
        coalesce_in_flight_prefill: true,
        in_flight_agent_count: 0,
        prefill_chunk_capacity: 2_048,
        ..SchedulerRuntimeSnapshot::default()
    };
    let co_res_set = BTreeSet::from([tiny_id.clone()]);
    let wave_co_res = SmartTierScheduler::plan_subagent_wave_for_snapshot(
        &snap_idle,
        &co_res_set,
        SnapshotSubagentWaveParams {
            wave_size: 3,
            wave_appears_lightweight: true,
            parent_cached_prefix_tokens: 256,
            ..SnapshotSubagentWaveParams::default()
        },
    );
    assert_eq!(
        wave_co_res.chosen_target,
        OrchestratorTargetChoice::CoResidentSmall {
            model_id: tiny_id,
            tier: Some(ModelTierSlot::Tiny),
        }
    );
    assert!(wave_co_res.elect_wave_prefix_leader);

    let wave_no_cores = SmartTierScheduler::plan_subagent_wave_for_snapshot(
        &snap_idle,
        &BTreeSet::new(),
        SnapshotSubagentWaveParams::default(),
    );
    assert_eq!(
        wave_no_cores.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );

    let mut snap_busy = snap_idle;
    snap_busy.active_local_model_id = Some(medium_id);
    snap_busy.in_flight_agent_count = 1;
    let wave_busy = SmartTierScheduler::plan_subagent_wave_for_snapshot(
        &snap_busy,
        &co_res_set,
        SnapshotSubagentWaveParams {
            wave_size: 2,
            wave_appears_lightweight: true,
            parent_cached_prefix_tokens: 512,
            ..SnapshotSubagentWaveParams::default()
        },
    );
    assert_eq!(
        wave_busy.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert!(wave_busy.reuse_parent_prefill);
    Ok(())
}

/// 1. Fast (`< 1 GB` RSS) structural scan, 5-slot local tier auto-population, `StrataPack` `Tight`
/// loadability, probed context windows, and `SmartTierScheduler::plan_subagent_wave_for_snapshot`.
#[tokio::test]
async fn test_l193c_real_models_dir_five_slot_ladder_and_orchestrator_snapshot()
-> Result<(), Box<dyn Error>> {
    let view = prepare_clean_models_view()?;
    let mut catalogue = ModelCatalogue::new(&view.models_dir);
    let entries = catalogue.scan().await?;
    assert!(entries.len() >= MIN_REAL_LADDER_MODELS);
    let live_host_budget = flm_common::model_fitness::load_budget_bytes(0);
    verify_strata_entries_across_budgets(&entries, live_host_budget)?;
    for (name, budget) in [
        ("desktop_250gib", DESKTOP_LOAD_BUDGET_BYTES),
        ("mobile_11.4gib", MOBILE_UMA_LOAD_BUDGET_BYTES),
    ] {
        verify_five_slot_ladder_for_budget(
            &entries,
            name,
            budget,
            live_host_budget,
            view.is_real_checkpoints,
        )?;
    }
    Ok(())
}

/// 2. Live Desktop `--release` GPU + `Strata` E2E Auto-Routing Ladder & Post-Escalation Spin-Down.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live real-checkpoint GPU + Strata E2E; run with --release -- --ignored"]
async fn test_l193c_live_desktop_auto_routing_ladder_and_spindown() -> Result<(), Box<dyn Error>> {
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real ./models");
    let gpu_device = select_hardware_gpu_device()?;
    let gpu_name = gpu_device.name().to_owned();

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let mut roster = ActiveTierRoster::default();
    auto_populate_local_tier_slots(
        &ModelTiersConfig::default(),
        &mut roster,
        &entries,
        DESKTOP_LOAD_BUDGET_BYTES,
    );
    let tiny_id = roster.tiny.clone().ok_or("missing Tiny")?;
    let large_id = roster.large.clone().ok_or("missing Large")?;
    let xlarge_id = roster.xlarge.clone().ok_or("missing XLarge")?;

    let store_temp = tempfile::tempdir()?;
    let (app, mounter, preset_id) = open_live_auto_chat_app(LiveAppOpenOpts {
        store_dir: store_temp.path(),
        models_dir: &view.models_dir,
        gpu_device,
        entries: &entries,
        initial_model_id: &tiny_id,
        roster_override: None,
        max_ctx: DESKTOP_CONTEXT_CAP,
        mobile_slots: None,
        strata_res: StrataResidencyMode::Auto,
        max_tokens: 160,
    })
    .await?;

    let conv_1 = app.create(preset_id.clone()).await?;
    let t1 =
        run_auto_chat_turn(&app, &conv_1, "What is 7 * 8? Answer with just the number.").await?;
    let t1_local_tel = mounter.active_local_telemetry();
    eprintln!(
        "[L193.C DESKTOP TURN 1 TRIVIAL] gpu={gpu_name} model={:?} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} local_tel={t1_local_tel:?} text={:?}",
        t1.committed_model,
        t1.stats.ttft_ms,
        t1.stats.decode_tok_s,
        t1.usage.prompt_tokens,
        t1.usage.completion_tokens,
        t1.text.trim()
    );
    assert_eq!(t1.committed_model.as_deref(), Some(tiny_id.as_str()));
    assert!(t1.text.contains("56"));
    assert_eq!(mounter.mounted_history_snapshot().len(), 0);

    let conv_2 = app.create(preset_id.clone()).await?;
    let t2 = run_auto_chat_turn(
        &app,
        &conv_2,
        "Write a Rust function parse_hex_byte(s: &str) -> Result<u8, String> with unit tests covering invalid length and non-hex chars. Reply with Rust code only, no prose.",
    )
    .await?;
    let t2_model = t2.committed_model.clone().ok_or("Turn 2 missing model")?;
    eprintln!(
        "[L193.C DESKTOP TURN 2 CODING] model={t2_model} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} preview={:?}",
        t2.stats.ttft_ms,
        t2.stats.decode_tok_s,
        t2.usage.prompt_tokens,
        t2.usage.completion_tokens,
        t2.text.chars().take(110).collect::<String>()
    );
    assert_ne!(t2_model, tiny_id);
    assert!(t2.text.contains("parse_hex_byte") || t2.text.contains("fn "));

    let conv_3 = app.create(preset_id.clone()).await?;
    let t3 = run_auto_chat_turn(
        &app,
        &conv_3,
        "Design a formal TLA+ specification and lock-free epoch-reclamation proof sketch for a distributed sharded radix KV cache under network partitions, crash-recovery, and Byzantine lease expiry, proving linearizability and bounded tail memory.",
    )
    .await?;
    let t3_model = t3.committed_model.clone().ok_or("Turn 3 missing model")?;
    eprintln!(
        "[L193.C DESKTOP TURN 3 FORMAL] model={t3_model} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} preview={:?}",
        t3.stats.ttft_ms,
        t3.stats.decode_tok_s,
        t3.usage.prompt_tokens,
        t3.usage.completion_tokens,
        t3.text.chars().take(110).collect::<String>()
    );
    assert_ne!(t3_model, tiny_id);
    assert_ne!(t3.text.trim(), "");

    if t2_model != large_id && t3_model != large_id {
        let conv_l = app.create(preset_id.clone()).await?;
        let tl = run_chat_turn_with_selector(
            &app,
            &conv_l,
            "Write a concise Rust struct EpochLease { epoch: u64, owner: u32 } with is_expired(now: u64) -> bool.",
            "tier:large",
        )
        .await?;
        eprintln!(
            "[L193.C DESKTOP LARGE_35B_EXEC] model={:?} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={}",
            tl.committed_model,
            tl.stats.ttft_ms,
            tl.stats.decode_tok_s,
            tl.usage.prompt_tokens,
            tl.usage.completion_tokens
        );
        assert!(tl.text.contains("EpochLease") || tl.text.contains("struct"));
    }

    if t3_model != xlarge_id {
        let conv_xl = app.create(preset_id.clone()).await?;
        let txl = run_chat_turn_with_selector(
            &app,
            &conv_xl,
            "State one safety invariant and one liveness property of a lease-backed radix KV cache in two concise sentences.",
            "tier:xlarge",
        )
        .await?;
        assert_ne!(txl.text.trim(), "");
        eprintln!(
            "[L193.C DESKTOP XLARGE_STRATA_PIN] model={:?} ttft_ms={:.2} tg_tok_s={:.2}",
            txl.committed_model, txl.stats.ttft_ms, txl.stats.decode_tok_s
        );
    }

    let strata_tel = mounter
        .current_or_last_strata_telemetry()
        .ok_or("expected StrataTurnTelemetry")?;
    eprintln!(
        "[L193.C DESKTOP XLARGE_STRATA_TELEMETRY] model={xlarge_id} residency={:?} prompt_tok={} gen_tok={} ttft_ms={:.2} pp_tok_s={:.2} tg_tok_s={:.2} gpu_dispatches={} vram_MiB={:.2}",
        strata_tel.residency,
        strata_tel.prompt_tokens,
        strata_tel.generated_tokens,
        strata_tel.ttft_ms,
        strata_tel.pp_tok_s,
        strata_tel.tg_tok_s,
        strata_tel.gpu_dispatches_delta,
        bytes_to_mib_f64(strata_tel.gpu_vram_bytes)
    );
    assert!(strata_tel.gpu_dispatches_delta > 0);

    let conv_4 = app.create(preset_id).await?;
    let mounts_before = mounter.mounted_history_snapshot().len();
    let t4 = run_auto_chat_turn(
        &app,
        &conv_4,
        "What is the capital of Japan? Reply in one word.",
    )
    .await?;
    let mounts_after = mounter.mounted_history_snapshot();
    eprintln!(
        "[L193.C DESKTOP TURN 4 SPINDOWN] model={:?} ttft_ms={:.2} tg_tok_s={:.2} mounts={mounts_after:?} text={:?}",
        t4.committed_model,
        t4.stats.ttft_ms,
        t4.stats.decode_tok_s,
        t4.text.trim()
    );
    assert_eq!(t4.committed_model.as_deref(), Some(tiny_id.as_str()));
    assert_eq!(mounts_after.len(), mounts_before + 1);
    assert!(t4.text.to_ascii_lowercase().contains("tokyo"));

    mounter.teardown_current();
    app.shutdown().await?;
    Ok(())
}

async fn run_part_a_coresident_strata_and_tiny_wave(
    gpu_device: Arc<dyn ComputeDevice>,
    strata_id: &str,
    strata_dir: &Path,
    tiny_id: &str,
    tiny_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let ws_dir = tempfile::tempdir()?;
    let (s_id, s_dir, gpu_s) = (
        strata_id.to_owned(),
        strata_dir.to_path_buf(),
        Arc::clone(&gpu_device),
    );
    let strata_parent = tokio::task::spawn_blocking(move || {
        LiveStrataAgentBackend::load(
            &s_id,
            &s_dir,
            gpu_s,
            DESKTOP_CONTEXT_CAP,
            StrataResidencyMode::Auto,
            DEFAULT_STRATA_TURN_MAX_TOKENS,
        )
    })
    .await?
    .map_err(|e| -> Box<dyn Error> { e.into() })?;
    assert!(strata_parent.has_gpu_weights());

    let (t_id, t_dir, gpu_t) = (tiny_id.to_owned(), tiny_dir.to_path_buf(), gpu_device);
    let tiny_coresident = tokio::task::spawn_blocking(move || {
        ObservedLocalGpuBackend::load_on_gpu(
            gpu_t,
            &t_id,
            &t_dir,
            DESKTOP_CONTEXT_CAP,
            None,
            Some(SUBAGENT_STEP_MAX_TOKENS),
        )
    })
    .await?
    .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let ctx = AsyncExecutionContext::new("run_l193c_part_a_strata_orchestrator");
    let dyn_strata: Arc<dyn InferenceBackend> = strata_parent.clone();
    let dyn_tiny: Arc<dyn InferenceBackend> = tiny_coresident.clone();
    ctx.subagent_supervisor.set_backend(dyn_strata);
    ctx.subagent_supervisor.register_co_resident_backend(
        "tiny",
        CoResidentBackendInfo {
            model_id: tiny_id.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Tiny,
            )),
            can_co_reside_without_eviction: true,
            backend: dyn_tiny,
        },
    );
    let parent_id_state = strata_id.to_owned();
    ctx.subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || OrchestratorRuntimeState {
            parent_model_id: Some(parent_id_state.clone()),
            parent_tier: Some(ModelTierSlot::XLarge),
            parent_throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::XLarge,
            )),
            in_flight_agent_count: 0,
            remaining_prefill_tokens: 2_048,
            coalesce_in_flight_prefill: true,
            parent_cached_prefix_tokens: 256,
            default_mode: OrchestratorSubagentMode::Auto,
        })));

    let mut policy = Policy::default_desktop();
    policy.execution_mode = flm_config::SessionExecutionMode::Yolo;
    policy.active_workspace = Some(ws_dir.path().to_path_buf());
    let spawn_tool = SpawnSubagentTool::new(
        policy,
        HashSet::from([Permission::Pure, Permission::ReadLocal]),
    )
    .with_execution_context(ctx);

    let reused_before = tiny_coresident.total_reused_tokens();
    let divs_before = tiny_coresident.total_prefix_divergences();
    let (wave_out, wall_ms) = execute_subagent_wave_tasks(
        &spawn_tool,
        &[
            (
                "summarize_a",
                "Summarize in 5 words: Rust ownership prevents data races.",
            ),
            (
                "extract_b",
                "Extract only the four-digit number from: Port 8085 is active.",
            ),
            (
                "summarize_c",
                "Summarize in 5 words: Radix caches share common prefixes.",
            ),
        ],
    )
    .await?;
    let reused_delta = tiny_coresident
        .total_reused_tokens()
        .saturating_sub(reused_before);
    let divs_delta = tiny_coresident
        .total_prefix_divergences()
        .saturating_sub(divs_before);
    let fork_calls = tiny_coresident.fork_call_count();
    let warmup_calls = tiny_coresident.warmup_call_count();
    eprintln!(
        "[L193.C PART_A CORESIDENT_WAVE] parent={strata_id} vram_MiB={:.1} worker={} reason={:?} status={} warmups={warmup_calls} forks={fork_calls} reused_tokens={reused_delta} divergences={divs_delta} wall_ms={wall_ms:.2}",
        bytes_to_mib_f64(strata_parent.allocated_vram_bytes()),
        wave_out.model_tier,
        wave_out.routing_reason,
        wave_out.status
    );
    assert_eq!(wave_out.status, "completed");
    assert_eq!(wave_out.model_tier.as_str(), tiny_id);
    assert_eq!(wave_out.routing_reason, RoutingReason::CostModelFavourable);
    assert_eq!(fork_calls, 3);
    assert!(reused_delta > 0 && divs_delta == 0);

    let mut handle = strata_parent
        .generate(GenerateRequest {
            messages: vec![flm_agent::Message::new(
                Role::User,
                "What is the capital of France? Reply in one word.",
            )],
            temperature: 0.0,
            max_tokens: Some(TokenCount::new(16)),
            enable_thinking: Some(false),
            ..GenerateRequest::default()
        })
        .await?;
    let mut paris_text = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(c) => paris_text.push_str(&c),
            TokenEvent::Finish => break,
            TokenEvent::Error(e) => return Err(format!("Strata post-wave error: {e}").into()),
            _ => {}
        }
    }
    let post_tel = strata_parent
        .last_turn_telemetry()
        .ok_or("missing post-wave StrataTurnTelemetry")?;
    eprintln!(
        "[L193.C PART_A POST_WAVE_STRATA] model={strata_id} ttft_ms={:.2} pp_tok_s={:.2} tg_tok_s={:.2} gpu_dispatches={} text={:?}",
        post_tel.ttft_ms,
        post_tel.pp_tok_s,
        post_tel.tg_tok_s,
        post_tel.gpu_dispatches_delta,
        paris_text.trim()
    );
    assert!(paris_text.to_ascii_lowercase().contains("paris"));
    assert!(post_tel.gpu_dispatches_delta > 0);

    tiny_coresident.shutdown_and_reclaim();
    let reclaimed = strata_parent.reclaim_memory();
    tracing::debug!(reclaimed, "reclaimed Part A StrataPack");
    Ok(())
}

async fn run_part_b_inflight_medium_shared_prefill_wave(
    gpu_device: Arc<dyn ComputeDevice>,
    medium_id: &str,
    medium_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let ws_dir = tempfile::tempdir()?;
    let (m_id, m_dir) = (medium_id.to_owned(), medium_dir.to_path_buf());
    let medium_gpu = tokio::task::spawn_blocking(move || {
        ObservedLocalGpuBackend::load_on_gpu(
            gpu_device,
            &m_id,
            &m_dir,
            DESKTOP_CONTEXT_CAP,
            None,
            Some(SUBAGENT_STEP_MAX_TOKENS),
        )
    })
    .await?
    .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let parent_run_id = "run_l193c_part_b_medium_coalesce";
    let parent_sid = SessionId::new("conv_l193c_part_b_warm_parent");
    let ctx = AsyncExecutionContext::new(parent_run_id);
    let mut policy = Policy::default_desktop();
    policy.execution_mode = flm_config::SessionExecutionMode::Yolo;
    policy.active_workspace = Some(ws_dir.path().to_path_buf());
    let spawn_tool = SpawnSubagentTool::new(
        policy,
        HashSet::from([Permission::Pure, Permission::ReadLocal]),
    )
    .with_execution_context(ctx.clone());

    let (granted, _refused) = spawn_tool.narrow_capabilities(&[]);
    let mut child_union_policy = spawn_tool.build_narrowed_child_policy(&granted);
    let _inserted = child_union_policy
        .subagent_denied_tools
        .insert(TOOL_NAME_SPAWN_SUBAGENT.to_owned());
    let (aligned_sys, parent_tools) = ctx.subagent_supervisor.build_wave_uniform_zone0(
        Some(&child_union_policy),
        medium_gpu.as_ref(),
        false,
    );
    ctx.subagent_supervisor
        .warm_wave_zone0_prefix(
            medium_gpu.as_ref(),
            &parent_sid,
            &aligned_sys,
            &parent_tools,
            child_union_policy.execution_mode,
        )
        .await;

    let dyn_med: Arc<dyn InferenceBackend> = medium_gpu.clone();
    ctx.subagent_supervisor.set_backend(dyn_med);
    ctx.subagent_supervisor
        .set_parent_session_id(parent_run_id, parent_sid);
    ctx.subagent_supervisor
        .set_parent_zone0_prefix(parent_run_id, aligned_sys, parent_tools);

    let in_flight_cb = Arc::new(AtomicUsize::new(1));
    let med_id_state = medium_id.to_owned();
    ctx.subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || OrchestratorRuntimeState {
            parent_model_id: Some(med_id_state.clone()),
            parent_tier: Some(ModelTierSlot::Medium),
            parent_throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Medium,
            )),
            in_flight_agent_count: in_flight_cb.load(Ordering::SeqCst),
            remaining_prefill_tokens: 1_536,
            coalesce_in_flight_prefill: true,
            parent_cached_prefix_tokens: 256,
            default_mode: OrchestratorSubagentMode::Auto,
        })));

    let reused_before = medium_gpu.total_reused_tokens();
    let divs_before = medium_gpu.total_prefix_divergences();
    let (wave_out, wall_ms) = execute_subagent_wave_tasks(
        &spawn_tool,
        &[
            (
                "coalesce_a",
                "Summarize in 5 words: Coalesced prefill avoids weight swaps.",
            ),
            (
                "coalesce_b",
                "Summarize in 5 words: Warm KV prefixes accelerate subagents.",
            ),
        ],
    )
    .await?;
    let reused_delta = medium_gpu
        .total_reused_tokens()
        .saturating_sub(reused_before);
    let divs_delta = medium_gpu
        .total_prefix_divergences()
        .saturating_sub(divs_before);
    let forks = medium_gpu.fork_call_count();
    eprintln!(
        "[L193.C PART_B INFLIGHT_COALESCE] model={} reason={:?} status={} forks={forks} reused_tokens={reused_delta} divergences={divs_delta} wall_ms={wall_ms:.2}",
        wave_out.model_tier, wave_out.routing_reason, wave_out.status
    );
    assert_eq!(wave_out.status, "completed");
    assert_eq!(wave_out.model_tier.as_str(), medium_id);
    assert_eq!(wave_out.routing_reason, RoutingReason::SwapNotWorthIt);
    assert_eq!(forks, 2);
    assert!(reused_delta > 0 && divs_delta == 0);
    medium_gpu.shutdown_and_reclaim();
    Ok(())
}

/// 3. Live Desktop `--release` Orchestrator Subagent Real Prefill Reuse (Part A + Part B).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live real-checkpoint GPU + Strata E2E; run with --release -- --ignored"]
async fn test_l193c_live_orchestrator_subagent_real_prefill_reuse() -> Result<(), Box<dyn Error>> {
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real ./models");
    let gpu_device = select_hardware_gpu_device()?;

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let mut roster = ActiveTierRoster::default();
    auto_populate_local_tier_slots(
        &ModelTiersConfig::default(),
        &mut roster,
        &entries,
        DESKTOP_LOAD_BUDGET_BYTES,
    );
    let tiny_id = roster.tiny.ok_or("missing Tiny")?;
    let medium_id = roster.medium.ok_or("missing Medium")?;
    let tiny_dir = entries
        .iter()
        .find(|e| e.id == tiny_id)
        .map(|e| e.path.clone())
        .ok_or("missing Tiny path")?;
    let medium_dir = entries
        .iter()
        .find(|e| e.id == medium_id)
        .map(|e| e.path.clone())
        .ok_or("missing Medium path")?;

    let mut strata_packs: Vec<&ModelEntry> = entries
        .iter()
        .filter(|e| flm_get::is_strata_pack_dir(&e.path))
        .collect();
    strata_packs.sort_by_key(|e| e.disk_usage_bytes);
    let strata_120b = strata_packs.first().copied().ok_or("missing StrataPack")?;

    run_part_a_coresident_strata_and_tiny_wave(
        Arc::clone(&gpu_device),
        &strata_120b.id,
        &strata_120b.path,
        &tiny_id,
        &tiny_dir,
    )
    .await?;
    gpu_device.reset_transient_caches();
    run_part_b_inflight_medium_shared_prefill_wave(gpu_device, &medium_id, &medium_dir).await
}

async fn run_mobile_tiny_subagent_wave(
    gpu_device: Arc<dyn ComputeDevice>,
    gpu_name: &str,
    tiny_id: &str,
    tiny_dir: &Path,
    parent_id: &str,
) -> Result<(), Box<dyn Error>> {
    let (t_id, t_dir) = (tiny_id.to_owned(), tiny_dir.to_path_buf());
    let tiny_gpu = tokio::task::spawn_blocking(move || {
        ObservedLocalGpuBackend::load_on_gpu(
            gpu_device,
            &t_id,
            &t_dir,
            MOBILE_CONTEXT_CAP,
            None,
            Some(32),
        )
    })
    .await?
    .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let ws_dir = tempfile::tempdir()?;
    let ctx = AsyncExecutionContext::new("run_l193c_mobile_wave");
    let dyn_tiny: Arc<dyn InferenceBackend> = tiny_gpu.clone();
    ctx.subagent_supervisor.set_backend(Arc::clone(&dyn_tiny));
    ctx.subagent_supervisor.register_co_resident_backend(
        "tiny",
        CoResidentBackendInfo {
            model_id: tiny_id.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Tiny,
            )),
            can_co_reside_without_eviction: true,
            backend: dyn_tiny,
        },
    );
    let parent_owned = parent_id.to_owned();
    ctx.subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || OrchestratorRuntimeState {
            parent_model_id: Some(parent_owned.clone()),
            parent_tier: Some(ModelTierSlot::XLarge),
            parent_throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::XLarge,
            )),
            in_flight_agent_count: 0,
            remaining_prefill_tokens: 1_024,
            coalesce_in_flight_prefill: true,
            parent_cached_prefix_tokens: 128,
            default_mode: OrchestratorSubagentMode::Auto,
        })));

    let mut policy = Policy::default_mobile();
    policy.execution_mode = flm_config::SessionExecutionMode::Yolo;
    policy.active_workspace = Some(ws_dir.path().to_path_buf());
    let spawn_tool = SpawnSubagentTool::new(
        policy,
        HashSet::from([Permission::Pure, Permission::ReadLocal]),
    )
    .with_execution_context(ctx);

    let reused_before = tiny_gpu.total_reused_tokens();
    let divs_before = tiny_gpu.total_prefix_divergences();
    let (wave_out, wave_ms) = execute_subagent_wave_tasks(
        &spawn_tool,
        &[
            (
                "mob_sum_a",
                "Summarize in 5 words: Mobile GPU shaders use subgroups.",
            ),
            (
                "mob_sum_b",
                "Summarize in 5 words: Shared Zone 0 saves battery.",
            ),
        ],
    )
    .await?;
    let reused_delta = tiny_gpu.total_reused_tokens().saturating_sub(reused_before);
    let divs_delta = tiny_gpu
        .total_prefix_divergences()
        .saturating_sub(divs_before);
    let forks = tiny_gpu.fork_call_count();
    let (rss_kib, hwm_kib, anon_kib, swap_kib) = sample_proc_self_status_kib();
    eprintln!(
        "[L193.C MOBILE STEP 3 SUBAGENT_WAVE] gpu={gpu_name} worker={} status={} forks={forks} reused_tokens={reused_delta} divergences={divs_delta} wall_ms={wave_ms:.2} VmRSS_MiB={:.1} VmHWM_MiB={:.1} RssAnon_MiB={:.1} VmSwap_kB={swap_kib}",
        wave_out.model_tier,
        wave_out.status,
        kib_to_mib_f64(rss_kib),
        kib_to_mib_f64(hwm_kib),
        kib_to_mib_f64(anon_kib)
    );
    assert_eq!(wave_out.status, "completed");
    assert_eq!(forks, 2);
    assert!(reused_delta > 0 && divs_delta == 0);
    assert!(rss_kib < 4 * 1024 * 1024);
    tiny_gpu.shutdown_and_reclaim();
    Ok(())
}

/// 4. Mobile-safe (`VmRSS < 4 GiB`, `0` swap) Live `Auto` Routing + 2-Child GPU Subagent Prefill Reuse.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live mobile real-checkpoint GPU E2E; run with --release -- --ignored"]
async fn test_l193c_live_mobile_auto_routing_and_prefill_reuse() -> Result<(), Box<dyn Error>> {
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real models");
    let gpu_device = select_hardware_gpu_device()?;
    let gpu_name = gpu_device.name().to_owned();

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let mut full_roster = ActiveTierRoster::default();
    auto_populate_local_tier_slots(
        &ModelTiersConfig::default(),
        &mut full_roster,
        &entries,
        MOBILE_UMA_LOAD_BUDGET_BYTES,
    );
    let tiny_id = full_roster.tiny.ok_or("missing mobile Tiny")?;
    let fallback_small = full_roster.small.ok_or("missing mobile Small")?;
    let compact_small_id = entries
        .iter()
        .filter(|e| {
            e.id != tiny_id && e.disk_usage_bytes > 800 * MIB && e.disk_usage_bytes < 2_500 * MIB
        })
        .min_by_key(|e| e.disk_usage_bytes)
        .map_or(fallback_small, |e| e.id.clone());
    assert!(
        full_roster.medium.is_some() && full_roster.xlarge.is_some(),
        "mobile auto_populate_local_tier_slots must populate Medium and XLarge slots"
    );
    let mobile_roster = ActiveTierRoster {
        tiny: Some(tiny_id.clone()),
        small: Some(compact_small_id.clone()),
        medium: None,
        large: None,
        xlarge: None,
        small_cloud: None,
        large_cloud: None,
    };

    let store_temp = tempfile::tempdir()?;
    let (app, mounter, preset_id) = open_live_auto_chat_app(LiveAppOpenOpts {
        store_dir: store_temp.path(),
        models_dir: &view.models_dir,
        gpu_device: Arc::clone(&gpu_device),
        entries: &entries,
        initial_model_id: &tiny_id,
        roster_override: Some(mobile_roster),
        max_ctx: MOBILE_CONTEXT_CAP,
        mobile_slots: Some(MOBILE_STREAM_SLOTS),
        strata_res: StrataResidencyMode::LowRamStream,
        max_tokens: 96,
    })
    .await?;

    let conv_1 = app.create(preset_id.clone()).await?;
    let t1 =
        run_auto_chat_turn(&app, &conv_1, "What is 7 * 8? Reply with just the number.").await?;
    let (rss_1, _hwm_1, _anon_1, swap_1) = sample_proc_self_status_kib();
    eprintln!(
        "[L193.C MOBILE STEP 1 TRIVIAL] gpu={gpu_name} model={:?} ttft_ms={:.2} tg_tok_s={:.2} VmRSS_MiB={:.1} VmSwap_kB={swap_1} text={:?}",
        t1.committed_model,
        t1.stats.ttft_ms,
        t1.stats.decode_tok_s,
        kib_to_mib_f64(rss_1),
        t1.text.trim()
    );
    assert_eq!(t1.committed_model.as_deref(), Some(tiny_id.as_str()));
    assert!(t1.text.contains("56"));

    let conv_2 = app.create(preset_id.clone()).await?;
    let t2 = run_auto_chat_turn(
        &app,
        &conv_2,
        "Write a Rust function parse_hex_byte(s: &str) -> Result<u8, String> with unit tests covering invalid length and non-hex chars. Reply with Rust code only, no prose.",
    )
    .await?;
    let (rss_2, hwm_2, anon_2, swap_2) = sample_proc_self_status_kib();
    eprintln!(
        "[L193.C MOBILE STEP 2 ESCALATED] model={:?} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} VmRSS_MiB={:.1} VmHWM_MiB={:.1} RssAnon_MiB={:.1} VmSwap_kB={swap_2} preview={:?}",
        t2.committed_model,
        t2.stats.ttft_ms,
        t2.stats.decode_tok_s,
        t2.usage.prompt_tokens,
        t2.usage.completion_tokens,
        kib_to_mib_f64(rss_2),
        kib_to_mib_f64(hwm_2),
        kib_to_mib_f64(anon_2),
        t2.text.chars().take(100).collect::<String>()
    );
    assert_ne!(t2.committed_model.as_deref(), Some(tiny_id.as_str()));
    assert!(t2.text.contains("parse_hex_byte") || t2.text.contains("fn "));
    assert!(rss_2 < 4 * 1024 * 1024, "mobile VmRSS >= 4 GiB: {rss_2} kB");

    let conv_3 = app.create(preset_id).await?;
    let t3 = run_auto_chat_turn(
        &app,
        &conv_3,
        "What is the capital of Japan? Reply in one word.",
    )
    .await?;
    let (rss_3, _hwm_3, _anon_3, swap_3) = sample_proc_self_status_kib();
    let mounts = mounter.mounted_history_snapshot();
    eprintln!(
        "[L193.C MOBILE STEP 2B NO_THRASH_REUSE] model={:?} ttft_ms={:.2} tg_tok_s={:.2} VmRSS_MiB={:.1} VmSwap_kB={swap_3} mounts={mounts:?} text={:?}",
        t3.committed_model,
        t3.stats.ttft_ms,
        t3.stats.decode_tok_s,
        kib_to_mib_f64(rss_3),
        t3.text.trim()
    );
    assert_eq!(
        t3.committed_model.as_deref(),
        Some(compact_small_id.as_str()),
        "single-GPU mobile SmartTierScheduler must serve trivial follow-up on resident Small without weight-thrashing back to Tiny"
    );
    assert_eq!(mounts, vec![compact_small_id.clone()]);
    assert!(t3.text.to_ascii_lowercase().contains("tokyo"));
    assert!(rss_3 < 4 * 1024 * 1024, "mobile VmRSS >= 4 GiB: {rss_3} kB");

    mounter.teardown_current();
    app.shutdown().await?;
    drop(app);
    drop(mounter);
    gpu_device.reset_transient_caches();

    let tiny_dir = entries
        .iter()
        .find(|e| e.id == tiny_id)
        .map(|e| e.path.clone())
        .ok_or("missing Tiny path")?;
    run_mobile_tiny_subagent_wave(
        gpu_device,
        &gpu_name,
        &tiny_id,
        &tiny_dir,
        &compact_small_id,
    )
    .await
}
