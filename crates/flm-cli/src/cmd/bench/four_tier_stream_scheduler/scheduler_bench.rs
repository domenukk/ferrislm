//! `SmartTierScheduler` (`flm bench scheduler`, `B.60`) mixed-workload & prefix-reuse benchmark (`L160.B.2`, `L179.E`).

use std::{path::PathBuf, sync::Arc, time::Instant};

use clap::Args;
use flm_common::{Error, GenerationConfig, Result};
use flm_config::tiers::{
    ActiveTierRoster, ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision,
    TurnCloudPolicy, TurnRoutingDirective,
};
use flm_engine::{Engine, state_machine::drivers::build_seeded_random_model};
use flm_ops::CpuDevice;
use flm_runtime::{
    GenerateRequest, Runtime, SchedulerRuntimeSnapshot, SessionId, SmartTierScheduler, TokenEvent,
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::ComputeDevice;
use serde::{Deserialize, Serialize};

use super::{SYNTH_MODEL_DIR_LABEL, sorted_median_and_p99};
use crate::{
    backend::BackendKind,
    cmd::bench::{
        MeasurementProvenanceRecord,
        four_tier_suite::{
            DEFAULT_FOUR_TIERS_CSV, MILLIS_PER_SEC, SuiteMprContext, build_suite_mpr,
            build_tier_synth_config, encode_prompt_to_length, require_real_checkpoint_dir,
            resolve_bench_backend, write_json_if_requested,
        },
    },
};

const SAMPLE_UNIT_SCHEDULER_TURN: &str = "scheduler-turn";
const DEFAULT_SCHEDULER_TOTAL_PROMPTS: usize = 12;
const DEFAULT_SCHEDULER_TURN_TOKENS: usize = 16;
/// Default shared-prefix token count evaluated across multi-agent turns (`128` tokens).
pub const DEFAULT_SCHEDULER_SHARED_PREFIX_TOKENS: usize = 128;
const SCHEDULER_BRANCH_SUFFIX_TOKENS: usize = 12;
const SCHEDULER_PREFILL_CHUNK_CAP: usize = 2048;

/// CLI arguments for `flm bench scheduler` (`B.60` / `L160.B.2` / `L179.E`).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct BenchSchedulerArgs {
    /// Comma-separated 4-tier roster (`qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b`).
    #[arg(long, default_value = DEFAULT_FOUR_TIERS_CSV)]
    pub roster: String,
    /// Optional output path for the Measurement Provenance Record JSON (`benches/mpr/smart_tier_scheduler_e2e_mpr.json`).
    #[arg(long = "out-json", visible_alias = "out-mpr", value_name = "PATH")]
    pub out_json: Option<PathBuf>,
    /// Explicitly allow synthetic tiny tier configurations when model directories or GPU are absent (for tests).
    #[arg(long = "allow-synthetic", default_value_t = false)]
    pub allow_synthetic: bool,
}

/// Complete report emitted by `flm bench scheduler` (`B.60`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartTierSchedulerBenchReport {
    /// Complete Measurement Provenance Record (`§9.11.2`).
    pub mpr: MeasurementProvenanceRecord,
    /// Active tier roster (`[qwen3.5-0.8b, qwen3.5-4b, edge0-8b, edge0-35b]`).
    pub roster: Vec<String>,
    /// Total prompts evaluated in the mixed workload.
    pub total_prompts: usize,
    /// Median `DirectReply` single-pass completion `TTFT` on `Tiny` (`qwen3.5-0.8b`) in `ms`.
    pub direct_reply_ttft_ms: f64,
    /// Median 2-pass triage + target-tier escalation `TTFT` (`Small` / `Medium` / `Large`) in `ms`.
    pub escalated_ttft_ms: f64,
    /// Number of turns dynamically upgraded for free (`Small -> Large`) when `Large` was already active on GPU with free prefill capacity.
    pub dynamic_free_prefill_upgrades: usize,
    /// Total shared-prefix tokens reused via runtime prefix cache / `SmartTierScheduler` coalescing.
    pub saved_prefix_tokens: usize,
    /// Number of concurrent agent turns coalesced onto the already-active model with `0 ms` weight swap.
    pub zero_weight_swap_coalesced_turns: usize,
}

struct RuntimeTurnOutcome {
    ttft_ms: f64,
    first_token_id: Option<u32>,
}

fn submit_and_drain_runtime_turn(
    runtime: &Runtime,
    session_id: SessionId,
    tokens: Vec<u32>,
    max_tokens: usize,
) -> Result<RuntimeTurnOutcome> {
    let mut req = GenerateRequest::from_tokens(tokens).with_session_id(session_id);
    req.greedy = true;
    req.temperature = 0.0;
    req.max_tokens = Some(max_tokens.max(1));
    req.enable_thinking = Some(false);

    let t0 = Instant::now();
    let mut handle = runtime
        .submit(req)
        .map_err(|e| Error::Compute(format!("runtime submit failed: {e}")))?;

    let mut measured_ttft_ms: Option<f64> = None;
    let mut first_token_id: Option<u32> = None;
    while let Some(ev) = handle.blocking_recv() {
        match ev {
            TokenEvent::Prefilled { ttft, .. } if measured_ttft_ms.is_none() => {
                measured_ttft_ms = Some(ttft.as_secs_f64() * MILLIS_PER_SEC);
            }
            TokenEvent::Delta { token, .. } => {
                if measured_ttft_ms.is_none() {
                    measured_ttft_ms = Some(t0.elapsed().as_secs_f64() * MILLIS_PER_SEC);
                }
                if first_token_id.is_none() {
                    first_token_id = Some(token.get());
                }
            }
            TokenEvent::Failed(err) => {
                return Err(Error::Compute(format!("runtime turn failed: {err}")));
            }
            _ => {}
        }
    }
    let ttft_ms = match measured_ttft_ms {
        Some(ms) => ms,
        None => t0.elapsed().as_secs_f64() * MILLIS_PER_SEC,
    };
    Ok(RuntimeTurnOutcome {
        ttft_ms,
        first_token_id,
    })
}

fn measure_runtime_prefix_reuse_tokens(
    runtime: &Runtime,
    engine: &Engine,
    shared_prefix_len: usize,
) -> Result<usize> {
    let max_ctx = engine.model.config.max_position_embeddings;
    let clamped_prefix = shared_prefix_len.min(max_ctx.div_euclid(2).max(4)).max(2);
    let base_prompt_len = clamped_prefix;
    let total_needed = base_prompt_len.saturating_add(SCHEDULER_BRANCH_SUFFIX_TOKENS * 2 + 4);
    let vocab_u32 = u32::try_from(engine.model.config.vocab_size.max(3))
        .map_err(|e| Error::InvalidShape(format!("vocab_size overflowed u32: {e}")))?;
    let full_seq = encode_prompt_to_length(engine, total_needed)?;
    let mut base_prefix = full_seq
        .get(..base_prompt_len)
        .ok_or_else(|| Error::InvalidShape("base_prefix slice out of bounds".to_owned()))?
        .to_vec();
    if let Some(first_tok) = base_prefix.first_mut() {
        *first_tok = first_tok.wrapping_add(1) % vocab_u32;
    }

    let base_out = submit_and_drain_runtime_turn(
        runtime,
        SessionId::new("sched-prefix-base"),
        base_prefix.clone(),
        1,
    )?;
    let committed_tok = base_out
        .first_token_id
        .ok_or_else(|| Error::Compute("prefix base turn produced no token".to_owned()))?;

    let first_suffix_start = base_prompt_len;
    let first_suffix_end = first_suffix_start.saturating_add(SCHEDULER_BRANCH_SUFFIX_TOKENS);
    let second_suffix_end = first_suffix_end.saturating_add(SCHEDULER_BRANCH_SUFFIX_TOKENS);

    let mut first_branch = base_prefix.clone();
    first_branch.push(committed_tok.wrapping_add(1) % vocab_u32);
    if let Some(first_suf) = full_seq.get(first_suffix_start..first_suffix_end) {
        first_branch.extend_from_slice(first_suf);
    }

    let mut second_branch = base_prefix;
    second_branch.push(committed_tok.wrapping_add(2) % vocab_u32);
    if let Some(second_suf) = full_seq.get(first_suffix_end..second_suffix_end) {
        second_branch.extend_from_slice(second_suf);
    }

    let reused_before = runtime.stats_collector().total_reused_tokens();
    let first_branch_out = submit_and_drain_runtime_turn(
        runtime,
        SessionId::new("sched-prefix-branch-1"),
        first_branch,
        1,
    )?;
    let second_branch_out = submit_and_drain_runtime_turn(
        runtime,
        SessionId::new("sched-prefix-branch-2"),
        second_branch,
        1,
    )?;
    tracing::debug!(
        first_ttft_ms = first_branch_out.ttft_ms,
        second_ttft_ms = second_branch_out.ttft_ms,
        "completed shared-prefix scheduler branch turns"
    );

    let reused_delta = runtime
        .stats_collector()
        .total_reused_tokens()
        .saturating_sub(reused_before);
    usize::try_from(reused_delta)
        .map_err(|e| Error::Compute(format!("reused_tokens overflowed usize: {e}")))
}

struct SchedulerPromptStats {
    direct_latencies: Vec<f64>,
    escalated_latencies: Vec<f64>,
    dynamic_upgrades: usize,
    zero_swap_coalesced: usize,
}

fn evaluate_scheduler_workload(
    tiny_runtime: &Runtime,
    large_runtime: &Runtime,
    (tiny_prompt, large_prompt): (&[u32], &[u32]),
    roster: &ActiveTierRoster,
    (tiny_id, large_id): (&str, &str),
    total_prompts: usize,
) -> Result<SchedulerPromptStats> {
    let mut direct_latencies = Vec::new();
    let mut escalated_latencies = Vec::new();
    let mut dynamic_upgrades = 0usize;
    let mut zero_swap_coalesced = 0usize;

    for idx in 0..total_prompts {
        let is_large_active = idx % 3 == 1;
        let spawn_concurrent = idx % 4 == 3;

        let mut bg_handle = if spawn_concurrent {
            let mut bg_req = GenerateRequest::from_tokens(large_prompt.to_vec())
                .with_session_id(SessionId::new(format!("sched-bg-{idx}")));
            bg_req.greedy = true;
            bg_req.temperature = 0.0;
            bg_req.max_tokens = Some(2);
            bg_req.enable_thinking = Some(false);
            Some(
                large_runtime
                    .submit(bg_req)
                    .map_err(|e| Error::Compute(format!("background submit failed: {e}")))?,
            )
        } else {
            None
        };

        let live_in_flight = large_runtime.in_flight_count();
        let in_flight = if spawn_concurrent {
            live_in_flight.max(1)
        } else {
            live_in_flight
        };

        let snapshot = SchedulerRuntimeSnapshot {
            roster: roster.clone(),
            reuse_resident_model: false,
            active_local_model_id: if is_large_active || in_flight > 0 {
                Some(large_id.to_owned())
            } else {
                Some(tiny_id.to_owned())
            },
            in_flight_agent_count: in_flight,
            in_flight_prefill_tokens: large_prompt.len(),
            prefill_chunk_capacity: SCHEDULER_PREFILL_CHUNK_CAP,
            ..Default::default()
        };

        let admission = SmartTierScheduler::plan_initial_admission(
            &snapshot,
            TurnRoutingDirective::SmartSchedule {
                cloud_policy: TurnCloudPolicy::Auto,
            },
            tiny_prompt.len(),
        )
        .map_err(Error::Config)?;
        if in_flight > 0
            && (admission.coalesced_into_active_prefill || admission.initial_model_id == large_id)
        {
            zero_swap_coalesced += 1;
        }

        let decision = if idx % 2 == 0 {
            TriageDecision::DirectReply {
                complexity: TaskComplexity::Trivial,
                response: "Direct response from Tiny tier.".to_owned(),
                reason: "trivial greeting".to_owned(),
            }
        } else {
            TriageDecision::RouteToTier {
                complexity: TaskComplexity::Moderate,
                target_tier: ModelTierSlot::Small,
                thinking_mode: RecommendedThinkingMode::Deep,
                reason: "escalate to higher tier".to_owned(),
            }
        };

        let final_plan = SmartTierScheduler::finalize_execution_plan(
            &snapshot,
            &admission,
            Some(decision.clone()),
            1,
            large_prompt.len(),
        );
        if final_plan.trace.dynamically_upgraded_from_tier.is_some() {
            dynamic_upgrades += 1;
        }

        if matches!(decision, TriageDecision::DirectReply { .. }) {
            let out = submit_and_drain_runtime_turn(
                tiny_runtime,
                SessionId::new(format!("sched-direct-{idx}")),
                tiny_prompt.to_vec(),
                1,
            )?;
            direct_latencies.push(out.ttft_ms);
        } else {
            let triage_out = submit_and_drain_runtime_turn(
                tiny_runtime,
                SessionId::new(format!("sched-triage-{idx}")),
                tiny_prompt.to_vec(),
                1,
            )?;
            let target_out = submit_and_drain_runtime_turn(
                large_runtime,
                SessionId::new(format!("sched-escalated-{idx}")),
                large_prompt.to_vec(),
                2,
            )?;
            escalated_latencies.push(triage_out.ttft_ms + target_out.ttft_ms);
        }

        if let Some(ref mut bg) = bg_handle {
            while let Some(ev) = bg.blocking_recv() {
                if let TokenEvent::Failed(err) = ev {
                    return Err(Error::Compute(format!(
                        "background coalesced turn failed: {err}"
                    )));
                }
            }
        }
    }

    Ok(SchedulerPromptStats {
        direct_latencies,
        escalated_latencies,
        dynamic_upgrades,
        zero_swap_coalesced,
    })
}

fn load_scheduler_engines(
    roster_items: &[String],
    resolved_backend: BackendKind,
    allow_synthetic: bool,
) -> Result<(Arc<Engine>, Arc<Engine>, PathBuf, BackendKind)> {
    let mut use_real = !allow_synthetic;
    if !use_real {
        let mut all_real = !roster_items.is_empty();
        for item in roster_items {
            let direct = std::path::Path::new(item.trim());
            let is_real_non_synth = if super::has_real_checkpoint(direct) {
                true
            } else {
                match build_tier_synth_config(item) {
                    Ok(_) => false,
                    Err(synth_err) => {
                        tracing::trace!(
                            item = %item,
                            error = %synth_err,
                            "roster item is not a synthetic tier alias; probing real checkpoint"
                        );
                        let resolved = crate::backend::resolve_model_dir(direct);
                        super::has_real_checkpoint(&resolved)
                    }
                }
            };
            if !is_real_non_synth {
                all_real = false;
                break;
            }
        }
        use_real = all_real;
    }

    if use_real {
        let mut resolved_dirs = Vec::with_capacity(roster_items.len());
        for item in roster_items {
            resolved_dirs.push(require_real_checkpoint_dir(item)?);
        }
        let tiny_dir = resolved_dirs
            .first()
            .ok_or_else(|| Error::Config("missing resolved tiny checkpoint dir".to_owned()))?
            .clone();
        let large_dir = match resolved_dirs.last() {
            Some(d) => d.clone(),
            None => tiny_dir.clone(),
        };
        let tiny_engine = Arc::new(crate::backend::load_engine_with_slots(
            &tiny_dir,
            None,
            resolved_backend,
            false,
            None,
        )?);
        if !allow_synthetic
            && resolved_backend != BackendKind::Cpu
            && flm_engine::device::is_software_rasterizer(tiny_engine.model.context.as_ref())
        {
            return Err(Error::Compute(format!(
                "physical hardware GPU required for `flm bench scheduler`, got software rasterizer '{}'",
                tiny_engine.model.context.name()
            )));
        }
        let large_engine = if large_dir == tiny_dir {
            Arc::clone(&tiny_engine)
        } else {
            Arc::new(crate::backend::load_engine_with_slots(
                &large_dir,
                None,
                resolved_backend,
                false,
                None,
            )?)
        };
        return Ok((tiny_engine, large_engine, tiny_dir, resolved_backend));
    }

    for item in roster_items {
        let (_, _) = build_tier_synth_config(item)?;
    }
    let first_alias = roster_items
        .first()
        .ok_or_else(|| Error::Config("missing synthetic tiny alias".to_owned()))?;
    let (tiny_cfg, tiny_seed) = build_tier_synth_config(first_alias)?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let tiny_model =
        build_seeded_random_model(cpu_dev, &tiny_cfg, tiny_seed).with_spec(tiny_cfg.to_spec());
    let engine = Arc::new(
        Engine::new(
            Arc::new(tiny_model),
            Arc::new(BpeTokenizer::dummy()),
            GenerationConfig::default(),
        )?
        .with_force_cpu(true),
    );
    let cloned = Arc::clone(&engine);
    Ok((
        engine,
        cloned,
        PathBuf::from(SYNTH_MODEL_DIR_LABEL),
        BackendKind::Cpu,
    ))
}

/// Execute `flm bench scheduler` with an explicit shared-prefix token count (`L179.E`).
///
/// # Errors
/// Returns [`Error`] if checkpoints or requested GPU hardware are unavailable (unless `--allow-synthetic` is passed), or if `Runtime` / `SmartTierScheduler` execution fails.
pub fn run_bench_scheduler_with_prefix_len(
    args: &BenchSchedulerArgs,
    backend: BackendKind,
    shared_prefix_len: usize,
    json: bool,
) -> Result<SmartTierSchedulerBenchReport> {
    let roster_items: Vec<String> = args
        .roster
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    if roster_items.is_empty() {
        return Err(Error::Config(
            "roster must be non-empty for `flm bench scheduler`".to_owned(),
        ));
    }

    let resolved_backend = resolve_bench_backend(backend, args.allow_synthetic)?;
    let tiny_id = roster_items
        .first()
        .cloned()
        .ok_or_else(|| Error::Config("missing tiny roster slot".to_owned()))?;
    let small_id = match roster_items.get(1) {
        Some(id) if id != &tiny_id => id.clone(),
        _ => format!("{tiny_id}#small"),
    };
    let large_id = match roster_items.last() {
        Some(id) if id != &tiny_id && id != &small_id => id.clone(),
        _ => format!("{tiny_id}#large"),
    };

    let roster = ActiveTierRoster {
        tiny: Some(tiny_id.clone()),
        small: Some(small_id),
        medium: None,
        large: Some(large_id.clone()),
        xlarge: None,
        small_cloud: None,
        large_cloud: None,
    };

    let (tiny_engine, large_engine, mpr_dir, mpr_backend) =
        load_scheduler_engines(&roster_items, resolved_backend, args.allow_synthetic)?;

    let tiny_runtime = Arc::new(
        Runtime::from_engine(Arc::clone(&tiny_engine))
            .map_err(|e| Error::Compute(format!("tiny Runtime init failed: {e}")))?,
    );
    let large_runtime = if Arc::ptr_eq(&tiny_engine, &large_engine) {
        Arc::clone(&tiny_runtime)
    } else {
        Arc::new(
            Runtime::from_engine(Arc::clone(&large_engine))
                .map_err(|e| Error::Compute(format!("large Runtime init failed: {e}")))?,
        )
    };

    let total_prompts = DEFAULT_SCHEDULER_TOTAL_PROMPTS;
    let tiny_prompt = encode_prompt_to_length(&tiny_engine, DEFAULT_SCHEDULER_TURN_TOKENS)?;
    let large_prompt = encode_prompt_to_length(&large_engine, DEFAULT_SCHEDULER_TURN_TOKENS)?;
    let mut stats = evaluate_scheduler_workload(
        &tiny_runtime,
        &large_runtime,
        (&tiny_prompt, &large_prompt),
        &roster,
        (&tiny_id, &large_id),
        total_prompts,
    )?;
    let saved_prefix_tokens =
        measure_runtime_prefix_reuse_tokens(&large_runtime, &large_engine, shared_prefix_len)?;

    let (direct_reply_ttft_ms, _) = sorted_median_and_p99(&mut stats.direct_latencies)?;
    let (escalated_ttft_ms, _) = sorted_median_and_p99(&mut stats.escalated_latencies)?;

    let sample_count = u32::try_from(total_prompts)
        .map_err(|e| Error::Config(format!("total_prompts overflowed u32: {e}")))?;
    let deltas = vec![(0_u64, 0_u64); total_prompts];
    let mpr = build_suite_mpr(
        &tiny_engine,
        mpr_backend,
        &SuiteMprContext {
            model_dir: &mpr_dir,
            token_deltas: &deltas,
            resident_or_dense: true,
            sample_count,
            sample_unit: SAMPLE_UNIT_SCHEDULER_TURN,
        },
    )?;
    let report = SmartTierSchedulerBenchReport {
        mpr,
        roster: roster_items,
        total_prompts,
        direct_reply_ttft_ms,
        escalated_ttft_ms,
        dynamic_free_prefill_upgrades: stats.dynamic_upgrades,
        saved_prefix_tokens,
        zero_weight_swap_coalesced_turns: stats.zero_swap_coalesced,
    };
    write_json_if_requested(&report, args.out_json.as_deref(), json)?;
    Ok(report)
}

/// Execute `flm bench scheduler` (`B.60` / `L160.B.2` / `L179.E`).
///
/// # Errors
/// Returns [`Error`] if checkpoints or requested GPU hardware are unavailable (unless `--allow-synthetic` is passed), or if `Runtime` / `SmartTierScheduler` routing fails.
pub fn run_bench_scheduler(
    args: &BenchSchedulerArgs,
    backend: BackendKind,
    json: bool,
) -> Result<SmartTierSchedulerBenchReport> {
    run_bench_scheduler_with_prefix_len(args, backend, DEFAULT_SCHEDULER_SHARED_PREFIX_TOKENS, json)
}
