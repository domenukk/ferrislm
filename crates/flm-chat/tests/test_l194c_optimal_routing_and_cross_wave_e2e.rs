// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Paired Real-Hardware Verification Suite for `Track L194.C`:
//! - Structural cached-Zone-0 triage, complexity calibration, & cross-wave planner smoke (`< 1 GB` RSS)
//! - `Large`-tier (`E = 256, k = 8`) streamed-MoE prefill diagnostic (`Auto` vs `OnDemand` vs `WholeLayer`)
//! - Live Desktop GPU (`W6400`) cold vs warm cached-Zone-0 triage & unpinned 5-tier `Auto` routing
//! - Live Desktop GPU (`W6400`) Wave 1 -> Wave 2 -> Wave 3 (`K == 1`) persistent Zone-0 reuse & live throughput
//! - Live Physical Android (`Mali-G710`) cold vs warm triage, escalated coding, & Wave 1 vs Wave 2 reuse (`< 4 GiB` RSS, `0` swap)

mod l193c_support;

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    error::Error,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::Instant,
};

use flm_agent::{
    GenerateRequest, InferenceBackend, Permission, Policy, Role, RoutingReason, SubagentModelTier,
    TokenCount, TokenEvent,
    delivery_guard::AsyncExecutionContext,
    subagent::{
        CoResidentBackendInfo, OrchestratorRuntimeState, OrchestratorSubagentMode,
        OrchestratorSubagentPlanner, OrchestratorSubagentWaveInput, OrchestratorTargetChoice,
        ResolvedModelId, SubagentThroughputEstimate,
    },
    tools::{
        spawn_subagent::{SpawnSubagentTool, SubagentWaveOutput},
        spawn_subagent_params::ResolvedWaveChildSpec,
    },
};
use flm_chat::{
    ChatApp, ModelCatalogue, PresetId,
    catalogue::ModelEntry,
    tier_router::{
        MAX_TRIAGE_CALIBRATION_EXAMPLES, auto_populate_local_tier_slots,
        build_cached_triage_messages, format_triage_calibration_examples,
        global_triage_prefix_cache, triage_zone0_hash16, triage_zone0_session_id,
    },
};
use flm_common::{constants::MIB, memory_budget::StrataResidencyMode};
use flm_config::{
    ModelTiersConfig, OrchestratorSubagentMode as ConfigOrchestratorMode,
    tiers::{
        ActiveTierRoster, ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision,
        TurnCloudPolicy, TurnRoutingDirective,
    },
};
use flm_engine::{
    Engine, SamplingOptions, StreamedPrefillMode, compute_session_resident_ratio,
    decode_step_native, prefill_with_streamed_mode, reset_streamed_prefill_counters, sample_greedy,
    should_use_ondemand_streamed_prefill, streamed_prefill_expert_uploads_total,
    streamed_prefill_ondemand_layers_total, streamed_prefill_whole_layer_layers_total,
};
use flm_model::model::MlpModule;
use flm_runtime::{SchedulerRuntimeSnapshot, SmartTierScheduler};
use l193c_support::{
    DEFAULT_STRATA_TURN_MAX_TOKENS, DESKTOP_CONTEXT_CAP, DESKTOP_LOAD_BUDGET_BYTES,
    LiveAppOpenOpts, LiveOnDemandLocalMounter, LiveStrataAgentBackend, MIN_REAL_LADDER_MODELS,
    MOBILE_CONTEXT_CAP, MOBILE_STREAM_SLOTS, MOBILE_UMA_LOAD_BUDGET_BYTES, ObservedLocalGpuBackend,
    SUBAGENT_STEP_MAX_TOKENS, bytes_to_mib_f64, execute_subagent_wave_tasks, kib_to_mib_f64,
    open_live_auto_chat_app, prepare_clean_models_view, run_auto_chat_turn,
    run_chat_turn_with_selector, sample_proc_self_status_kib, select_hardware_gpu_device,
};

const PROMPT_ARITH_COLD: &str = "What is 7 * 8? Answer with just the number.";
const PROMPT_ARITH_WARM: &str = "What is 9 * 6? Answer with just the number.";
const PROMPT_CODING: &str = "Write a Rust function parse_hex_byte(s: &str) -> Result<u8, String> with unit tests covering invalid length and non-hex chars. Reply with Rust code only, no prose.";
const PROMPT_FORMAL: &str = "Design a formal TLA+ specification and lock-free epoch-reclamation proof sketch for a distributed sharded radix KV cache under network partitions, crash-recovery, and Byzantine lease expiry, proving linearizability and bounded tail memory.";
const PROMPT_SPINDOWN: &str = "What is the capital of Japan? Reply in one word.";
const PROMPT_EPOCH_LEASE: &str = "Write a concise Rust struct EpochLease { epoch: u64, owner: u32 } with is_expired(now: u64) -> bool.";
const MOBILE_RSS_LIMIT_KIB: u64 = 4 * 1024 * 1024;
const DIAG_DECODE_STEPS: usize = 8;

fn usize_to_f64_exact(val: usize) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = (val as u64).to_le_bytes();
    f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
}

fn find_entry_path(entries: &[ModelEntry], model_id: &str) -> Result<PathBuf, Box<dyn Error>> {
    entries
        .iter()
        .find(|e| e.id == model_id)
        .map(|e| e.path.clone())
        .ok_or_else(|| format!("missing catalogue entry for '{model_id}'").into())
}

fn populate_roster(entries: &[ModelEntry], budget_bytes: u64) -> ActiveTierRoster {
    let mut roster = ActiveTierRoster::default();
    auto_populate_local_tier_slots(
        &ModelTiersConfig::default(),
        &mut roster,
        entries,
        budget_bytes,
    );
    roster
}

fn build_probe_wave_children() -> Vec<ResolvedWaveChildSpec> {
    [
        ("probe_a", "Summarize Rust ownership in 5 words."),
        ("probe_b", "Summarize radix KV caches in 5 words."),
    ]
    .into_iter()
    .map(|(role, prompt)| ResolvedWaveChildSpec {
        prompt: prompt.to_owned(),
        role: role.to_owned(),
        max_steps: 1,
        allowed_tools: Vec::new(),
        denied_tools: Vec::new(),
    })
    .collect()
}

fn build_exact_len_prompt(engine: &Engine, seed_text: &str, target_len: usize) -> Vec<u32> {
    let base = match engine.tokenizer.encode(seed_text, false) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_empty) => vec![1, 2, 3, 4, 5, 6, 7, 8],
        Err(err) => {
            tracing::debug!(error = %err, "seed encode fallback");
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        }
    };
    base.iter().copied().cycle().take(target_len).collect()
}

async fn run_cold_and_warm_triage_pair(
    app: &ChatApp,
    mounter: &LiveOnDemandLocalMounter,
    preset_id: &PresetId,
    (tag, gpu_name, tiny_id, enforce_mobile_rss): (&str, &str, &str, bool),
) -> Result<(), Box<dyn Error>> {
    let conv_cold = app.create(preset_id.clone()).await?;
    let cold_timer = Instant::now();
    let cold_turn = run_auto_chat_turn(app, &conv_cold, PROMPT_ARITH_COLD).await?;
    let cold_wall_ms = cold_timer.elapsed().as_secs_f64() * 1_000.0;
    let (cold_reused, cold_divs, cold_forks, cold_warmups) = mounter
        .active_local_telemetry()
        .ok_or("missing local telemetry after Turn 1")?;
    let (cold_rss, cold_hwm, _, cold_swap) = sample_proc_self_status_kib();
    eprintln!(
        "[L194.C {tag} TURN 1 COLD_TRIAGE] gpu={gpu_name} model={:?} wall_ms={cold_wall_ms:.2} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} warmups={cold_warmups} forks={cold_forks} reused_tokens={cold_reused} divs={cold_divs} VmRSS_MiB={:.1} VmHWM_MiB={:.1} VmSwap_kB={cold_swap} text={:?}",
        cold_turn.committed_model,
        cold_turn.stats.ttft_ms,
        cold_turn.stats.decode_tok_s,
        cold_turn.usage.prompt_tokens,
        cold_turn.usage.completion_tokens,
        kib_to_mib_f64(cold_rss),
        kib_to_mib_f64(cold_hwm),
        cold_turn.text.trim()
    );
    assert_eq!(cold_turn.committed_model.as_deref(), Some(tiny_id));
    assert!(cold_turn.text.contains("56"), "got {:?}", cold_turn.text);
    assert_eq!(mounter.mounted_history_snapshot().len(), 0);
    assert_eq!(cold_warmups, 1);
    assert!(cold_forks >= 1 && cold_reused > 0 && cold_divs == 0);
    if enforce_mobile_rss {
        assert!(cold_rss < MOBILE_RSS_LIMIT_KIB && cold_swap == 0);
    }

    let conv_warm = app.create(preset_id.clone()).await?;
    let warm_timer = Instant::now();
    let warm_turn = run_auto_chat_turn(app, &conv_warm, PROMPT_ARITH_WARM).await?;
    let warm_wall_ms = warm_timer.elapsed().as_secs_f64() * 1_000.0;
    let (w_reused_tot, w_divs_tot, w_forks_tot, w_warmups_tot) =
        mounter
            .active_local_telemetry()
            .ok_or("missing local telemetry after Turn 1B")?;
    let (warm_reused, warm_divs, warm_forks, warm_warmups) = (
        w_reused_tot.saturating_sub(cold_reused),
        w_divs_tot.saturating_sub(cold_divs),
        w_forks_tot.saturating_sub(cold_forks),
        w_warmups_tot.saturating_sub(cold_warmups),
    );
    let (warm_rss, warm_hwm, _, warm_swap) = sample_proc_self_status_kib();
    eprintln!(
        "[L194.C {tag} TURN 1B WARM_TRIAGE] model={:?} wall_ms={warm_wall_ms:.2} (vs cold {cold_wall_ms:.2}) ttft_ms={:.2} (vs cold {:.2}) tg_tok_s={:.2} prompt_tok={} gen_tok={} warmup_delta={warm_warmups} fork_delta={warm_forks} reused_delta={warm_reused} divs_delta={warm_divs} VmRSS_MiB={:.1} VmHWM_MiB={:.1} VmSwap_kB={warm_swap} text={:?}",
        warm_turn.committed_model,
        warm_turn.stats.ttft_ms,
        cold_turn.stats.ttft_ms,
        warm_turn.stats.decode_tok_s,
        warm_turn.usage.prompt_tokens,
        warm_turn.usage.completion_tokens,
        kib_to_mib_f64(warm_rss),
        kib_to_mib_f64(warm_hwm),
        warm_turn.text.trim()
    );
    assert_eq!(warm_turn.committed_model.as_deref(), Some(tiny_id));
    assert!(warm_turn.text.contains("54"), "got {:?}", warm_turn.text);
    assert_eq!(mounter.mounted_history_snapshot().len(), 0);
    assert_eq!(warm_warmups, 0, "Turn 1B must run 0 redundant warmups");
    assert!(warm_forks >= 1 && warm_reused > 0 && warm_divs == 0);
    if enforce_mobile_rss {
        assert!(warm_rss < MOBILE_RSS_LIMIT_KIB && warm_swap == 0);
    }
    Ok(())
}

struct CoResidentToolOpts<'a> {
    run_id: &'a str,
    ws_path: &'a Path,
    parent_backend: Arc<dyn InferenceBackend>,
    parent_model_id: &'a str,
    tiny_backend: Arc<dyn InferenceBackend>,
    tiny_model_id: &'a str,
    is_mobile: bool,
    remaining_prefill_tokens: usize,
    parent_cached_prefix_tokens: usize,
}

fn build_coresident_spawn_tool(
    opts: CoResidentToolOpts<'_>,
) -> (AsyncExecutionContext, SpawnSubagentTool) {
    let ctx = AsyncExecutionContext::new(opts.run_id);
    ctx.subagent_supervisor
        .set_backend(Arc::clone(&opts.parent_backend));
    let co_res = BTreeMap::from([(
        "tiny".to_owned(),
        CoResidentBackendInfo {
            model_id: opts.tiny_model_id.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Tiny,
            )),
            can_co_reside_without_eviction: true,
            backend: opts.tiny_backend,
        },
    )]);
    ctx.subagent_supervisor
        .sync_co_resident_backends(co_res, BTreeSet::new());

    let (parent_id, parent_ref) = (opts.parent_model_id.to_owned(), opts.parent_backend);
    let (rem_prefill, parent_cached) = (
        opts.remaining_prefill_tokens,
        opts.parent_cached_prefix_tokens,
    );
    ctx.subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || {
            let parent_tp = parent_ref.measured_throughput().map_or_else(
                || SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::XLarge),
                |(pp, tg)| SubagentThroughputEstimate::new(pp, tg),
            );
            OrchestratorRuntimeState {
                parent_model_id: Some(parent_id.clone()),
                parent_tier: Some(ModelTierSlot::XLarge),
                parent_throughput: Some(parent_tp),
                in_flight_agent_count: 0,
                remaining_prefill_tokens: rem_prefill,
                coalesce_in_flight_prefill: true,
                parent_cached_prefix_tokens: parent_cached,
                default_mode: OrchestratorSubagentMode::Auto,
            }
        })));

    let mut policy = if opts.is_mobile {
        Policy::default_mobile()
    } else {
        Policy::default_desktop()
    };
    policy.execution_mode = flm_config::SessionExecutionMode::Yolo;
    policy.active_workspace = Some(opts.ws_path.to_path_buf());
    let tool = SpawnSubagentTool::new(
        policy,
        HashSet::from([Permission::Pure, Permission::ReadLocal]),
    )
    .with_execution_context(ctx.clone());
    (ctx, tool)
}

async fn run_checked_wave_step(
    spawn_tool: &SpawnSubagentTool,
    worker: &ObservedLocalGpuBackend,
    tasks: &[(&str, &str)],
    (tag, worker_id, expected_warmups_total, expected_forks_delta, enforce_mobile_rss): (
        &str,
        &str,
        usize,
        usize,
        bool,
    ),
) -> Result<(SubagentWaveOutput, f64, u64), Box<dyn Error>> {
    let (w0, f0, r0, d0) = (
        worker.warmup_call_count(),
        worker.fork_call_count(),
        worker.total_reused_tokens(),
        worker.total_prefix_divergences(),
    );
    let (out, wall_ms) = execute_subagent_wave_tasks(spawn_tool, tasks).await?;
    let warmups_after = worker.warmup_call_count();
    let forks_delta = worker.fork_call_count().saturating_sub(f0);
    let reused_delta = worker.total_reused_tokens().saturating_sub(r0);
    let divs_delta = worker.total_prefix_divergences().saturating_sub(d0);
    let (rss, hwm, anon, swap) = sample_proc_self_status_kib();
    eprintln!(
        "[L194.C {tag}] worker={} reason={:?} status={} wave_size={} warmups_total={warmups_after} (delta={}) forks_delta={forks_delta} reused_delta={reused_delta} divs={divs_delta} wall_ms={wall_ms:.2} VmRSS_MiB={:.1} VmHWM_MiB={:.1} RssAnon_MiB={:.1} VmSwap_kB={swap}",
        out.model_tier,
        out.routing_reason,
        out.status,
        out.wave_size,
        warmups_after.saturating_sub(w0),
        kib_to_mib_f64(rss),
        kib_to_mib_f64(hwm),
        kib_to_mib_f64(anon)
    );
    assert_eq!(out.status, "completed");
    assert_eq!(out.model_tier.as_str(), worker_id);
    assert_eq!(warmups_after, expected_warmups_total);
    assert_eq!(forks_delta, expected_forks_delta);
    assert!(reused_delta > 0 && divs_delta == 0);
    if enforce_mobile_rss {
        assert!(rss < MOBILE_RSS_LIMIT_KIB && swap == 0);
    }
    Ok((out, wall_ms, reused_delta))
}

async fn run_post_wave_strata_paris_turn(
    strata_parent: &LiveStrataAgentBackend,
    strata_id: &str,
) -> Result<(), Box<dyn Error>> {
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
    let strata_live_tp = strata_parent.measured_throughput();
    eprintln!(
        "[L194.C DESKTOP POST_WAVE_STRATA] model={strata_id} ttft_ms={:.2} pp_tok_s={:.2} tg_tok_s={:.2} gpu_dispatches={} strata_live_tp={strata_live_tp:?} text={:?}",
        post_tel.ttft_ms,
        post_tel.pp_tok_s,
        post_tel.tg_tok_s,
        post_tel.gpu_dispatches_delta,
        paris_text.trim()
    );
    assert!(paris_text.to_ascii_lowercase().contains("paris"));
    assert!(post_tel.gpu_dispatches_delta > 0 && strata_live_tp.is_some());
    Ok(())
}

/// 1. Fast (`< 1 GB` RSS in `dev`) structural smoke covering 5-slot discovery, cached Zone-0
/// triage alignment + calibration, complexity floor promotion, and cross-wave planner discount.
#[tokio::test]
async fn test_l194c_structural_cached_triage_and_cross_wave_smoke() -> Result<(), Box<dyn Error>> {
    let view = prepare_clean_models_view()?;
    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    assert!(entries.len() >= MIN_REAL_LADDER_MODELS);

    let tiers_cfg = ModelTiersConfig::default();
    let roster = populate_roster(&entries, DESKTOP_LOAD_BUDGET_BYTES);
    let tiny_id = roster.tiny.clone().ok_or("missing Tiny")?;
    let small_id = roster.small.clone().ok_or("missing Small")?;
    let medium_id = roster.medium.clone().ok_or("missing Medium")?;
    let large_id = roster.large.clone().ok_or("missing Large")?;
    let xlarge_id = roster.xlarge.clone().ok_or("missing XLarge")?;

    let higher = vec![
        (ModelTierSlot::Small, small_id),
        (ModelTierSlot::Medium, medium_id.clone()),
        (ModelTierSlot::Large, large_id.clone()),
        (ModelTierSlot::XLarge, xlarge_id.clone()),
    ];
    let (sys_a, user_a) = build_cached_triage_messages(
        ModelTierSlot::Tiny,
        &tiny_id,
        &higher,
        &tiers_cfg,
        Some(&tiny_id),
        true,
        PROMPT_ARITH_COLD,
    );
    let (sys_b, user_b) = build_cached_triage_messages(
        ModelTierSlot::Tiny,
        &tiny_id,
        &higher,
        &tiers_cfg,
        Some(&tiny_id),
        true,
        PROMPT_ARITH_WARM,
    );
    assert_eq!(sys_a, sys_b);
    assert!(!sys_a.trim().is_empty() && !sys_a.ends_with("  "));
    assert_ne!(user_a, user_b);
    let hash16 = triage_zone0_hash16(&sys_a);
    assert!(
        triage_zone0_session_id(&hash16)
            .as_str()
            .contains(&format!("tz0_{hash16}"))
    );

    let examples = format_triage_calibration_examples(&higher);
    assert!(examples.lines().count() <= MAX_TRIAGE_CALIBRATION_EXAMPLES);
    assert!(!examples.contains("small_cloud") && !examples.contains("large_cloud"));

    let snap = SchedulerRuntimeSnapshot {
        roster,
        active_local_model_id: Some(tiny_id.clone()),
        coalesce_in_flight_prefill: true,
        prefill_chunk_capacity: 2_048,
        ..SchedulerRuntimeSnapshot::default()
    };
    let admission = SmartTierScheduler::plan_initial_admission(
        &snap,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::DisableCloud,
        },
        64,
    )
    .map_err(|e| format!("initial admission failed: {e}"))?;
    assert!(admission.needs_pre_agent_triage);

    for (complexity, thinking, expected_id) in [
        (
            TaskComplexity::Moderate,
            RecommendedThinkingMode::Normal,
            &medium_id,
        ),
        (
            TaskComplexity::High,
            RecommendedThinkingMode::Deep,
            &large_id,
        ),
        (
            TaskComplexity::Frontier,
            RecommendedThinkingMode::Deep,
            &xlarge_id,
        ),
    ] {
        let plan = SmartTierScheduler::finalize_execution_plan(
            &snap,
            &admission,
            Some(TriageDecision::RouteToTier {
                complexity,
                target_tier: ModelTierSlot::Small,
                thinking_mode: thinking,
                reason: "structural calibration check".to_owned(),
            }),
            1,
            64,
        );
        assert_eq!(&plan.final_model_id, expected_id);
    }

    assert_eq!(
        ConfigOrchestratorMode::from_str("auto")?,
        ConfigOrchestratorMode::Auto
    );
    let base_input = OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::Auto,
        wave_size: 2,
        wave_appears_lightweight: true,
        zone0_prefix_tokens: 512,
        small_zone0_prefix_tokens: 512,
        parent_cached_prefix_tokens: 256,
        small_cached_prefix_tokens: 0,
        parent_throughput: SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::XLarge),
        small_model_id: Some(tiny_id),
        small_tier: Some(ModelTierSlot::Tiny),
        small_throughput: Some(SubagentThroughputEstimate::for_tier_slot(
            ModelTierSlot::Tiny,
        )),
        small_can_co_reside_without_eviction: true,
        ..OrchestratorSubagentWaveInput::default()
    };
    let cold_wave = OrchestratorSubagentPlanner::plan_wave(&base_input);
    let mut warm_input = base_input;
    warm_input.small_cached_prefix_tokens = 448;
    let warm_wave = OrchestratorSubagentPlanner::plan_wave(&warm_input);
    assert!(matches!(
        warm_wave.chosen_target,
        OrchestratorTargetChoice::CoResidentSmall { .. }
    ));
    assert!(warm_wave.estimated_small_ms < cold_wave.estimated_small_ms);
    eprintln!(
        "[L194.C SMOKE] real={} zone0_bytes={} hash={hash16} cold_small_ms={:.2} warm_small_ms={:.2}",
        view.is_real_checkpoints,
        sys_a.len(),
        cold_wave.estimated_small_ms,
        warm_wave.estimated_small_ms
    );
    Ok(())
}

/// 2. Live Desktop `--release` Diagnostic: compare `Auto`, `OnDemand`, and `WholeLayer` on the
/// discovered `Large`-tier streamed-MoE checkpoint (`E = 256, k = 8`) at `M = 16`, `M = 68`, and
/// `M = 256` (cold & warm) on `W6400`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live Large-tier streamed-MoE diagnostic; run with --release -- --ignored"]
async fn test_l194c_diagnose_edge0_35b_streamed_prefill_modes() -> Result<(), Box<dyn Error>> {
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real ./models");
    let gpu_device = select_hardware_gpu_device()?;
    let gpu_name = gpu_device.name().to_owned();

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let large_id = populate_roster(&entries, DESKTOP_LOAD_BUDGET_BYTES)
        .large
        .ok_or("missing Large tier")?;
    let large_dir = find_entry_path(&entries, &large_id)?;

    let engine = tokio::task::spawn_blocking(move || Engine::load(gpu_device, &large_dir))
        .await?
        .map_err(|e| format!("Engine::load failed: {e}"))?;
    let mut state = engine.create_session()?;
    state.set_sampling_options(SamplingOptions::greedy());
    state.set_cpu_logits_required(true);
    let r = compute_session_resident_ratio(&engine.model, &state);
    let slots = state.slot_pool().map_or(0, |p| p.num_slots());
    let (n_exp, top_k) = engine
        .model
        .layers
        .iter()
        .find_map(|l| match &l.mlp {
            MlpModule::Moe(m) => Some((m.num_experts, m.top_k)),
            MlpModule::Dense(_) => None,
        })
        .ok_or("expected MoE layers in Large tier checkpoint")?;
    eprintln!(
        "[L194.C 35B_DIAG HEADER] gpu={gpu_name} model={large_id} layers={} n_experts={n_exp} top_k={top_k} slots={slots} resident_ratio={r:.4} auto_m16_od={} auto_m68_od={} auto_m256_od={}",
        engine.model.layers.len(),
        should_use_ondemand_streamed_prefill(StreamedPrefillMode::Auto, 16, n_exp, top_k, r),
        should_use_ondemand_streamed_prefill(StreamedPrefillMode::Auto, 68, n_exp, top_k, r),
        should_use_ondemand_streamed_prefill(StreamedPrefillMode::Auto, 256, n_exp, top_k, r),
    );

    let prompt_m16 = build_exact_len_prompt(&engine, PROMPT_EPOCH_LEASE, 16);
    let prompt_m68 = build_exact_len_prompt(&engine, PROMPT_EPOCH_LEASE, 68);
    let prompt_m256 = build_exact_len_prompt(&engine, PROMPT_FORMAL, 256);
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];

    reset_streamed_prefill_counters();
    let c0 = engine.model.context.compile_count();
    let cold_timer = Instant::now();
    prefill_with_streamed_mode(
        &engine.model,
        &prompt_m68,
        &mut state,
        None,
        StreamedPrefillMode::Auto,
        &mut logits,
    )?;
    let cold_ttft_ms = cold_timer.elapsed().as_secs_f64() * 1_000.0;
    eprintln!(
        "[L194.C 35B_DIAG COLD] mode=auto m=68 ttft_ms={cold_ttft_ms:.2} pp_tok_s={:.2} compiles={} ondemand_layers={} whole_layers={} uploads={}",
        68_000.0 / cold_ttft_ms.max(0.001),
        engine.model.context.compile_count().saturating_sub(c0),
        streamed_prefill_ondemand_layers_total(),
        streamed_prefill_whole_layer_layers_total(),
        streamed_prefill_expert_uploads_total(),
    );

    for warm_mode in [
        StreamedPrefillMode::OnDemand,
        StreamedPrefillMode::WholeLayer,
    ] {
        let _restored = engine.reset_session_and_residency_to_template(&mut state)?;
        prefill_with_streamed_mode(
            &engine.model,
            &prompt_m16,
            &mut state,
            None,
            warm_mode,
            &mut logits,
        )?;
    }

    for (label, prompt) in [
        ("m16", &prompt_m16),
        ("m68", &prompt_m68),
        ("m256", &prompt_m256),
    ] {
        let mut first_tokens = Vec::new();
        for mode in [
            StreamedPrefillMode::Auto,
            StreamedPrefillMode::OnDemand,
            StreamedPrefillMode::WholeLayer,
        ] {
            let _restored = engine.reset_session_and_residency_to_template(&mut state)?;
            reset_streamed_prefill_counters();
            let cb = engine.model.context.compile_count();
            let timer = Instant::now();
            prefill_with_streamed_mode(&engine.model, prompt, &mut state, None, mode, &mut logits)?;
            let ttft_ms = timer.elapsed().as_secs_f64() * 1_000.0;
            let mut gen_ids = Vec::with_capacity(DIAG_DECODE_STEPS);
            let mut next_tok = sample_greedy(&logits)?;
            gen_ids.push(next_tok);
            let dec_timer = Instant::now();
            for _ in 1..DIAG_DECODE_STEPS {
                decode_step_native(&engine.model, next_tok, &mut state, &mut logits)?;
                next_tok = sample_greedy(&logits)?;
                gen_ids.push(next_tok);
            }
            let tg_tok_s = usize_to_f64_exact(DIAG_DECODE_STEPS - 1)
                / dec_timer.elapsed().as_secs_f64().max(1e-6);
            let pp_tok_s = (usize_to_f64_exact(prompt.len()) * 1_000.0) / ttft_ms.max(0.001);
            eprintln!(
                "[L194.C 35B_DIAG WARM] case={label} mode={mode} ttft_ms={ttft_ms:.2} pp_tok_s={pp_tok_s:.2} tg_tok_s={tg_tok_s:.2} compiles={} ondemand_layers={} whole_layers={} uploads={} gen_ids={gen_ids:?}",
                engine.model.context.compile_count().saturating_sub(cb),
                streamed_prefill_ondemand_layers_total(),
                streamed_prefill_whole_layer_layers_total(),
                streamed_prefill_expert_uploads_total(),
            );
            first_tokens.push(gen_ids.first().copied());
        }
        assert_eq!(
            first_tokens.first(),
            first_tokens.get(1),
            "{label} Auto vs OnDemand"
        );
        assert_eq!(
            first_tokens.get(1),
            first_tokens.get(2),
            "{label} OnDemand vs WholeLayer"
        );
    }
    Ok(())
}

/// 3. Live Desktop `--release` on `W6400`: Cached-Zone-0 Triage Speedup (Cold Turn 1 vs Warm Turn 1B),
/// 100% Unpinned 5-Tier `Auto` Routing (`Tiny` -> `Medium`/`Large` -> `Large`/`XLarge`), and Spin-Down.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live real-checkpoint GPU + Strata E2E; run with --release -- --ignored"]
async fn test_l194c_live_desktop_cached_triage_and_unpinned_five_tier_auto()
-> Result<(), Box<dyn Error>> {
    global_triage_prefix_cache().clear();
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real ./models");
    let gpu_device = select_hardware_gpu_device()?;
    let gpu_name = gpu_device.name().to_owned();

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let roster = populate_roster(&entries, DESKTOP_LOAD_BUDGET_BYTES);
    let tiny_id = roster.tiny.ok_or("missing Tiny")?;
    let small_id = roster.small.ok_or("missing Small")?;
    let medium_id = roster.medium.ok_or("missing Medium")?;
    let large_id = roster.large.ok_or("missing Large")?;
    let xlarge_id = roster.xlarge.ok_or("missing XLarge")?;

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

    run_cold_and_warm_triage_pair(
        &app,
        &mounter,
        &preset_id,
        ("DESKTOP", &gpu_name, &tiny_id, false),
    )
    .await?;

    let conv_coding = app.create(preset_id.clone()).await?;
    let coding_timer = Instant::now();
    let coding_turn = run_auto_chat_turn(&app, &conv_coding, PROMPT_CODING).await?;
    let coding_model = coding_turn
        .committed_model
        .clone()
        .ok_or("Turn 2 missing model")?;
    eprintln!(
        "[L194.C DESKTOP TURN 2 UNPINNED_CODING] model={coding_model} wall_ms={:.2} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} preview={:?}",
        coding_timer.elapsed().as_secs_f64() * 1_000.0,
        coding_turn.stats.ttft_ms,
        coding_turn.stats.decode_tok_s,
        coding_turn.usage.prompt_tokens,
        coding_turn.usage.completion_tokens,
        coding_turn.text.chars().take(120).collect::<String>()
    );
    assert_ne!(coding_model, tiny_id);
    assert_ne!(coding_model, small_id);
    assert!(
        coding_model == medium_id || coding_model == large_id,
        "got {coding_model}"
    );
    assert!(coding_turn.text.contains("parse_hex_byte") || coding_turn.text.contains("fn "));

    let conv_formal = app.create(preset_id.clone()).await?;
    let formal_timer = Instant::now();
    let formal_turn = run_auto_chat_turn(&app, &conv_formal, PROMPT_FORMAL).await?;
    let formal_model = formal_turn
        .committed_model
        .clone()
        .ok_or("Turn 3 missing model")?;
    eprintln!(
        "[L194.C DESKTOP TURN 3 UNPINNED_FORMAL] model={formal_model} wall_ms={:.2} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} preview={:?}",
        formal_timer.elapsed().as_secs_f64() * 1_000.0,
        formal_turn.stats.ttft_ms,
        formal_turn.stats.decode_tok_s,
        formal_turn.usage.prompt_tokens,
        formal_turn.usage.completion_tokens,
        formal_turn.text.chars().take(120).collect::<String>()
    );
    assert_ne!(formal_model, tiny_id);
    assert_ne!(formal_model, small_id);
    assert_ne!(formal_model, medium_id);
    assert!(
        formal_model == large_id || formal_model == xlarge_id,
        "got {formal_model}"
    );
    assert_ne!(formal_turn.text.trim(), "");

    if formal_model != xlarge_id {
        let conv_xl = app.create(preset_id.clone()).await?;
        let txl = run_chat_turn_with_selector(
            &app, &conv_xl,
            "State one safety invariant and one liveness property of a lease-backed radix KV cache in two concise sentences.",
            "tier:xlarge",
        )
        .await?;
        assert_ne!(txl.text.trim(), "");
        eprintln!(
            "[L194.C DESKTOP XLARGE_VERIFY] model={:?} ttft_ms={:.2} tg_tok_s={:.2}",
            txl.committed_model, txl.stats.ttft_ms, txl.stats.decode_tok_s
        );
    }

    let strata_tel = mounter
        .current_or_last_strata_telemetry()
        .ok_or("expected StrataTurnTelemetry")?;
    eprintln!(
        "[L194.C DESKTOP XLARGE_TELEMETRY] model={xlarge_id} residency={:?} prompt_tok={} gen_tok={} ttft_ms={:.2} pp_tok_s={:.2} tg_tok_s={:.2} gpu_dispatches={} vram_MiB={:.2}",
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

    let conv_spin = app.create(preset_id).await?;
    let mounts_before = mounter.mounted_history_snapshot().len();
    let spin_timer = Instant::now();
    let spin_turn = run_auto_chat_turn(&app, &conv_spin, PROMPT_SPINDOWN).await?;
    let mounts_after = mounter.mounted_history_snapshot();
    let (spin_reused, spin_divs, spin_forks, spin_warmups) = mounter
        .active_local_telemetry()
        .ok_or("expected local telemetry after Turn 4")?;
    eprintln!(
        "[L194.C DESKTOP TURN 4 SPINDOWN] model={:?} wall_ms={:.2} ttft_ms={:.2} tg_tok_s={:.2} warmups={spin_warmups} forks={spin_forks} reused_tokens={spin_reused} divs={spin_divs} mounts={mounts_after:?} text={:?}",
        spin_turn.committed_model,
        spin_timer.elapsed().as_secs_f64() * 1_000.0,
        spin_turn.stats.ttft_ms,
        spin_turn.stats.decode_tok_s,
        spin_turn.text.trim()
    );
    assert_eq!(spin_turn.committed_model.as_deref(), Some(tiny_id.as_str()));
    assert_eq!(mounts_after.len(), mounts_before + 1);
    assert!(spin_turn.text.to_ascii_lowercase().contains("tokyo"));
    assert!(spin_reused > 0 && spin_forks >= 1 && spin_divs == 0);

    mounter.teardown_current();
    app.shutdown().await?;
    Ok(())
}

/// 4. Live Desktop `--release` on `W6400`: Cross-Wave Persistent Zone 0 Caching (Wave 1 -> Wave 2
/// -> Wave 3 `K == 1`) with `0` Redundant Warmups & Live Zero-Sync `measured_throughput()` Feedback.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live real-checkpoint GPU + Strata cross-wave E2E; run with --release -- --ignored"]
async fn test_l194c_live_desktop_cross_wave_zone0_and_live_throughput() -> Result<(), Box<dyn Error>>
{
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real ./models");
    let gpu_device = select_hardware_gpu_device()?;
    let gpu_name = gpu_device.name().to_owned();

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let tiny_id = populate_roster(&entries, DESKTOP_LOAD_BUDGET_BYTES)
        .tiny
        .ok_or("missing Tiny")?;
    let tiny_dir = find_entry_path(&entries, &tiny_id)?;

    let mut strata_packs: Vec<&ModelEntry> = entries
        .iter()
        .filter(|e| flm_get::is_strata_pack_dir(&e.path))
        .collect();
    strata_packs.sort_by_key(|e| e.disk_usage_bytes);
    let strata_entry = strata_packs.first().copied().ok_or("missing StrataPack")?;
    let (strata_id, strata_dir) = (strata_entry.id.clone(), strata_entry.path.clone());

    let (s_id, s_dir, gpu_s) = (strata_id.clone(), strata_dir, Arc::clone(&gpu_device));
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

    let (t_id, t_dir) = (tiny_id.clone(), tiny_dir);
    let tiny_coresident = tokio::task::spawn_blocking(move || {
        ObservedLocalGpuBackend::load_on_gpu(
            gpu_device,
            &t_id,
            &t_dir,
            DESKTOP_CONTEXT_CAP,
            None,
            Some(SUBAGENT_STEP_MAX_TOKENS),
        )
    })
    .await?
    .map_err(|e| -> Box<dyn Error> { e.into() })?;

    let ws_dir = tempfile::tempdir()?;
    let parent_run_id = "run_l194c_desktop_cross_wave";
    let (ctx, spawn_tool) = build_coresident_spawn_tool(CoResidentToolOpts {
        run_id: parent_run_id,
        ws_path: ws_dir.path(),
        parent_backend: strata_parent.clone(),
        parent_model_id: &strata_id,
        tiny_backend: tiny_coresident.clone(),
        tiny_model_id: &tiny_id,
        is_mobile: false,
        remaining_prefill_tokens: 2_048,
        parent_cached_prefix_tokens: 256,
    });

    let probe_children = build_probe_wave_children();
    let cold_plan = ctx.subagent_supervisor.plan_subagent_wave(
        parent_run_id,
        None,
        &SubagentModelTier::Default,
        &ResolvedModelId::new("flm-subagent"),
        false,
        &probe_children,
    );
    assert_eq!(cold_plan.small_cached_prefix_tokens, 0);

    let (w1_out, w1_wall_ms, w1_reused) = run_checked_wave_step(
        &spawn_tool,
        &tiny_coresident,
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
        ("DESKTOP WAVE 1", &tiny_id, 1, 3, false),
    )
    .await?;
    assert_eq!(w1_out.routing_reason, RoutingReason::CostModelFavourable);
    let cached_z0_toks = ctx
        .subagent_supervisor
        .cached_zone0_tokens_for_model(&tiny_id);
    let tiny_live_tp = tiny_coresident.measured_throughput();
    assert!(cached_z0_toks > 0 && tiny_live_tp.is_some());

    let warm_plan = ctx.subagent_supervisor.plan_subagent_wave(
        parent_run_id,
        None,
        &SubagentModelTier::Default,
        &ResolvedModelId::new("flm-subagent"),
        false,
        &probe_children,
    );
    assert!(
        warm_plan.small_cached_prefix_tokens > 0
            && warm_plan.decision.chosen_target.is_co_resident_small()
    );
    eprintln!(
        "[L194.C DESKTOP WAVE 1_SUMMARY] gpu={gpu_name} parent={strata_id} vram_MiB={:.1} cached_z0_tok={cached_z0_toks} small_cached_prefix_tok={} tiny_live_tp={tiny_live_tp:?} w1_reused={w1_reused} w1_wall_ms={w1_wall_ms:.2}",
        bytes_to_mib_f64(strata_parent.allocated_vram_bytes()),
        warm_plan.small_cached_prefix_tokens
    );

    let (_w2_out, w2_wall_ms, _w2_reused) = run_checked_wave_step(
        &spawn_tool,
        &tiny_coresident,
        &[
            (
                "summarize_d",
                "Summarize in 5 words: Persistent Zone 0 eliminates warmup.",
            ),
            (
                "extract_e",
                "Extract only the four-digit number from: Release 2048 is active.",
            ),
        ],
        ("DESKTOP WAVE 2", &tiny_id, 1, 2, false),
    )
    .await?;
    eprintln!(
        "[L194.C DESKTOP WAVE 2_VS_1] w2_wall_ms={w2_wall_ms:.2} w1_wall_ms={w1_wall_ms:.2} small_cached_prefix_tok={}",
        warm_plan.small_cached_prefix_tokens
    );

    let (w3_out, _, _) = run_checked_wave_step(
        &spawn_tool,
        &tiny_coresident,
        &[(
            "single_f",
            "Summarize in 5 words: Single follow-up child reuses KV.",
        )],
        ("DESKTOP WAVE 3 SINGLE_K1", &tiny_id, 1, 1, false),
    )
    .await?;
    assert_eq!(w3_out.wave_size, 1);

    run_post_wave_strata_paris_turn(&strata_parent, &strata_id).await?;
    tiny_coresident.shutdown_and_reclaim();
    let reclaimed = strata_parent.reclaim_memory();
    tracing::debug!(reclaimed, "reclaimed Desktop L194.C StrataPack");
    Ok(())
}

/// 5. Physical Android (`12 GB` `Google Pixel Fold`, `Mali-G710`, `< 4 GiB` RSS, `0` swap):
/// Cold vs Warm Cached-Zone-0 Triage, Escalated Coding, & Wave 1 vs Wave 2 Subagent Reuse.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live mobile real-checkpoint GPU E2E; run with --release -- --ignored"]
async fn test_l194c_live_mobile_cached_triage_and_cross_wave_reuse() -> Result<(), Box<dyn Error>> {
    global_triage_prefix_cache().clear();
    let view = prepare_clean_models_view()?;
    assert!(view.is_real_checkpoints, "requires real models");
    let gpu_device = select_hardware_gpu_device()?;
    let gpu_name = gpu_device.name().to_owned();

    let entries = ModelCatalogue::new(&view.models_dir).scan().await?;
    let full_roster = populate_roster(&entries, MOBILE_UMA_LOAD_BUDGET_BYTES);
    let tiny_id = full_roster.tiny.ok_or("missing mobile Tiny")?;
    let fallback_small = full_roster.small.ok_or("missing mobile Small")?;
    let compact_small_id = entries
        .iter()
        .filter(|e| {
            e.id != tiny_id && e.disk_usage_bytes > 800 * MIB && e.disk_usage_bytes < 2_500 * MIB
        })
        .min_by_key(|e| e.disk_usage_bytes)
        .map_or(fallback_small, |e| e.id.clone());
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

    run_cold_and_warm_triage_pair(
        &app,
        &mounter,
        &preset_id,
        ("MOBILE", &gpu_name, &tiny_id, true),
    )
    .await?;

    let conv_coding = app.create(preset_id).await?;
    let coding_timer = Instant::now();
    let coding_turn = run_auto_chat_turn(&app, &conv_coding, PROMPT_CODING).await?;
    let (rss_c, hwm_c, anon_c, swap_c) = sample_proc_self_status_kib();
    eprintln!(
        "[L194.C MOBILE TURN 2 ESCALATED] model={:?} wall_ms={:.2} ttft_ms={:.2} tg_tok_s={:.2} prompt_tok={} gen_tok={} VmRSS_MiB={:.1} VmHWM_MiB={:.1} RssAnon_MiB={:.1} VmSwap_kB={swap_c} preview={:?}",
        coding_turn.committed_model,
        coding_timer.elapsed().as_secs_f64() * 1_000.0,
        coding_turn.stats.ttft_ms,
        coding_turn.stats.decode_tok_s,
        coding_turn.usage.prompt_tokens,
        coding_turn.usage.completion_tokens,
        kib_to_mib_f64(rss_c),
        kib_to_mib_f64(hwm_c),
        kib_to_mib_f64(anon_c),
        coding_turn.text.chars().take(100).collect::<String>()
    );
    assert_eq!(
        coding_turn.committed_model.as_deref(),
        Some(compact_small_id.as_str())
    );
    assert!(coding_turn.text.contains("parse_hex_byte") || coding_turn.text.contains("fn "));
    assert!(rss_c < MOBILE_RSS_LIMIT_KIB && swap_c == 0);

    mounter.teardown_current();
    app.shutdown().await?;
    drop(app);
    drop(mounter);
    gpu_device.reset_transient_caches();

    let (t_id, t_dir) = (tiny_id.clone(), find_entry_path(&entries, &tiny_id)?);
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
    let dyn_tiny: Arc<dyn InferenceBackend> = tiny_gpu.clone();
    let (ctx, spawn_tool) = build_coresident_spawn_tool(CoResidentToolOpts {
        run_id: "run_l194c_mobile_waves",
        ws_path: ws_dir.path(),
        parent_backend: Arc::clone(&dyn_tiny),
        parent_model_id: &tiny_id,
        tiny_backend: dyn_tiny,
        tiny_model_id: &tiny_id,
        is_mobile: true,
        remaining_prefill_tokens: 1_024,
        parent_cached_prefix_tokens: 128,
    });

    let (_, w1_ms, _) = run_checked_wave_step(
        &spawn_tool,
        &tiny_gpu,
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
        ("MOBILE WAVE 1", &tiny_id, 1, 2, true),
    )
    .await?;
    let mob_z0_toks = ctx
        .subagent_supervisor
        .cached_zone0_tokens_for_model(&tiny_id);
    assert!(mob_z0_toks > 0);

    let (_, w2_ms, _) = run_checked_wave_step(
        &spawn_tool,
        &tiny_gpu,
        &[
            (
                "mob_sum_c",
                "Summarize in 5 words: Wave two skips cold warmup.",
            ),
            (
                "mob_sum_d",
                "Summarize in 5 words: Radix pages stay hot locally.",
            ),
        ],
        ("MOBILE WAVE 2", &tiny_id, 1, 2, true),
    )
    .await?;
    eprintln!(
        "[L194.C MOBILE WAVE 2_VS_1] gpu={gpu_name} cached_z0_tok={mob_z0_toks} w2_ms={w2_ms:.2} w1_ms={w1_ms:.2}"
    );
    tiny_gpu.shutdown_and_reclaim();
    Ok(())
}
