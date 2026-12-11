// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance & regression suite for `L193.B`:
//! - Prefix- & residency-aware `OrchestratorSubagentMode` & `OrchestratorSubagentPlanner`
//! - Wave-uniform `RADIX_PAGE_BYTE_ALIGNMENT` Zone 0 across mixed sibling prompts
//! - Wave-0 `max_tokens = 0` Prefix-Warming Leader (`1` Zone 0 prefill across `K` children, `0` `Divergent` evictions)
//! - Live switching between co-resident fast compact backend when idle vs coalescing onto warm parent prefix when `in_flight_agent_count > 0`
#![cfg(test)]

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    ContentPart, Permission, Policy, Role, RoutingReason, SubagentModelTier, Tool, ToolSpec,
    agent_loop::{RADIX_PAGE_BYTE_ALIGNMENT, align_system_prompt_to_radix_page},
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    delivery_guard::AsyncExecutionContext,
    subagent::{
        CoResidentBackendInfo, OrchestratorRuntimeState, OrchestratorSubagentMode,
        OrchestratorSubagentPlanner, OrchestratorSubagentWaveInput, OrchestratorTargetChoice,
        SubagentThroughputEstimate,
    },
    tools::spawn_subagent::SpawnSubagentTool,
    types::{SessionId, TokenCount},
};
use flm_common::tiers::ModelTierSlot;

#[derive(Debug)]
struct StaticEventHandle {
    events: Vec<TokenEvent>,
    cursor: usize,
}

impl GenerationHandle for StaticEventHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = if let Some(ev) = self.events.get(self.cursor) {
            let cloned = ev.clone();
            self.cursor += 1;
            Some(cloned)
        } else {
            None
        };
        Box::pin(std::future::ready(next))
    }

    fn abort(&mut self) {
        self.cursor = self.events.len();
    }
}

#[derive(Debug, Clone)]
struct CachedSessionRecord {
    zone0_tokens: Vec<u32>,
    zone0_aligned_bytes: usize,
    tool_names: Vec<String>,
}

#[derive(Debug, Default)]
struct PrefixBackendState {
    sessions: BTreeMap<String, CachedSessionRecord>,
    successful_forks: Vec<(String, String)>,
    failed_forks: usize,
    divergent_evictions: usize,
    zone0_prefill_count: usize,
    reused_zone0_hits: usize,
    child_generate_calls: usize,
    warmup_generate_calls: usize,
    observed_child_zone0: Vec<Vec<u32>>,
    observed_child_tool_names: Vec<Vec<String>>,
    observed_child_zone0_bytes: Vec<usize>,
}

/// Stateful local `InferenceBackend` modeling `SessionRegistry` + `ShardedRadixKvCache` Zone 0 prefix
/// matching, `fork_session_prefix` `CoW` cloning, and `Divergent` session eviction (`L193.B`).
#[derive(Debug)]
struct PrefixTrackingLocalBackend {
    model_name: String,
    caps: BackendCaps,
    state: Mutex<PrefixBackendState>,
}

impl PrefixTrackingLocalBackend {
    fn new(model_name: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            model_name: model_name.into(),
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::GpuVulkan,
            },
            state: Mutex::new(PrefixBackendState::default()),
        })
    }

    fn compute_zone0_representation(
        sys_prompt: &str,
        tools: &[ToolSpec],
    ) -> (Vec<u32>, usize, Vec<String>) {
        let tools_bytes: usize = tools
            .iter()
            .map(|t| t.name.len() + t.description.len() + t.parameters_json_arc().len())
            .sum();
        let aligned_bytes = sys_prompt.len().saturating_add(tools_bytes);
        let mut canonical = String::with_capacity(aligned_bytes.saturating_add(64));
        canonical.push_str(sys_prompt);
        canonical.push('\n');
        let mut names = Vec::with_capacity(tools.len());
        for spec in tools {
            names.push(spec.name.as_str().to_owned());
            canonical.push_str(spec.name.as_str());
            canonical.push(':');
            canonical.push_str(&spec.parameters.to_string());
            canonical.push('\n');
        }
        let tokens: Vec<u32> = canonical
            .as_bytes()
            .chunks(4)
            .map(|chunk| {
                let mut acc = 0_u32;
                for &b in chunk {
                    acc = acc.wrapping_mul(131).wrapping_add(u32::from(b));
                }
                (acc % 64_000).saturating_add(16)
            })
            .collect();
        (tokens, aligned_bytes, names)
    }

    fn seed_warm_parent_session(
        &self,
        session_id: &SessionId,
        sys_prompt: &str,
        raw_tools: &[ToolSpec],
    ) {
        let mut sorted = raw_tools.to_vec();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        flm_agent::compact_tool_specs_for_local(&mut sorted);
        let target = flm_agent::agent_loop::ProviderSchemaTarget::from_model_id(&self.model_name);
        for spec in &mut sorted {
            let clean =
                flm_agent::agent_loop::sanitize_schema_for_provider(&spec.parameters, target);
            *spec = ToolSpec::new(spec.name.clone(), spec.description.clone(), clean)
                .with_idempotent(spec.idempotent);
        }
        let (zone0_tokens, zone0_aligned_bytes, tool_names) =
            Self::compute_zone0_representation(sys_prompt, &sorted);
        let mut guard = self.state.lock().expect("lock prefix state");
        guard.sessions.insert(
            session_id.as_str().to_owned(),
            CachedSessionRecord {
                zone0_tokens,
                zone0_aligned_bytes,
                tool_names,
            },
        );
    }

    fn snapshot_metrics(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let g = self.state.lock().expect("lock prefix state");
        (
            g.zone0_prefill_count,
            g.reused_zone0_hits,
            g.successful_forks.len(),
            g.failed_forks,
            g.divergent_evictions,
            g.child_generate_calls,
            g.warmup_generate_calls,
        )
    }
}

impl InferenceBackend for PrefixTrackingLocalBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_name
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        let mut guard = self.state.lock().expect("lock prefix state");
        if let Some(existing) = guard.sessions.get(parent.as_str()).cloned() {
            guard.sessions.insert(child.as_str().to_owned(), existing);
            guard
                .successful_forks
                .push((parent.as_str().to_owned(), child.as_str().to_owned()));
            true
        } else {
            guard.failed_forks += 1;
            false
        }
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let sys_text = req
            .messages
            .first()
            .filter(|m| m.role == Role::System)
            .map_or_else(String::new, |m| {
                m.content
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text(t) => Some(t.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            });

        let (zone0_tokens, aligned_bytes, tool_names) =
            Self::compute_zone0_representation(&sys_text, &req.tools);
        let is_zero_token_warmup = req.max_tokens.is_some_and(|t| t.get() == 0);
        let sid_key = req
            .session_id
            .as_ref()
            .map_or_else(|| "ephemeral".to_owned(), |s| s.as_str().to_owned());

        let call_idx = {
            let mut guard = self.state.lock().expect("lock prefix state");
            if let Some(cached) = guard.sessions.get(&sid_key) {
                if cached.zone0_tokens == zone0_tokens
                    && cached.zone0_aligned_bytes == aligned_bytes
                    && cached.tool_names == tool_names
                {
                    guard.reused_zone0_hits += 1;
                } else {
                    guard.divergent_evictions += 1;
                    guard.zone0_prefill_count += 1;
                    guard.sessions.insert(
                        sid_key,
                        CachedSessionRecord {
                            zone0_tokens: zone0_tokens.clone(),
                            zone0_aligned_bytes: aligned_bytes,
                            tool_names: tool_names.clone(),
                        },
                    );
                }
            } else {
                guard.zone0_prefill_count += 1;
                guard.sessions.insert(
                    sid_key,
                    CachedSessionRecord {
                        zone0_tokens: zone0_tokens.clone(),
                        zone0_aligned_bytes: aligned_bytes,
                        tool_names: tool_names.clone(),
                    },
                );
            }

            if is_zero_token_warmup {
                guard.warmup_generate_calls += 1;
                guard.warmup_generate_calls
            } else {
                guard.child_generate_calls += 1;
                guard.observed_child_zone0.push(zone0_tokens);
                guard.observed_child_tool_names.push(tool_names);
                guard.observed_child_zone0_bytes.push(aligned_bytes);
                guard.child_generate_calls
            }
        };

        let model_tag = self.model_name.clone();
        let events = if is_zero_token_warmup {
            vec![
                TokenEvent::Prefill {
                    cached_tokens: 0,
                    processed_tokens: 64,
                    total_tokens: 64,
                },
                TokenEvent::Finish,
            ]
        } else {
            let reply = format!(
                r#"<tool_call>{{"name":"report_to_parent","arguments":{{"status":"completed","summary":"completed by {model_tag} (#{call_idx})","key_findings":["zone0_reused"]}}}}</tool_call>"#
            );
            vec![TokenEvent::Content(reply), TokenEvent::Finish]
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> =
                Box::new(StaticEventHandle { events, cursor: 0 });
            Ok(handle)
        })
    }
}

/// Test 1: `OrchestratorSubagentPlanner` Roofline cost, residency, coalescing, and warm-prefix unit matrix.
#[test]
fn test_l193b_orchestrator_planner_unit_matrix() {
    // 1(a). Co-resident Small (149 tg tok/s) vs slow XLarge (9 tg tok/s) on 3 explore subagents:
    //       T_small_wave << T_parent_reuse -> chooses Small + elect_wave_prefix_leader!
    let base_wave = OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::Auto,
        requested_tier: SubagentModelTier::Compact,
        wave_size: 3,
        wave_appears_lightweight: true,
        parent_cached_prefix_tokens: 512,
        suffix_tokens_per_child: 96,
        expected_decode_tokens_per_child: 192,
        parent_throughput: SubagentThroughputEstimate::new(30.0, 9.0),
        small_model_id: Some("fast-compact-model".to_owned()),
        small_tier: Some(ModelTierSlot::Small),
        small_throughput: Some(SubagentThroughputEstimate::new(500.0, 149.0)),
        small_can_co_reside_without_eviction: true,
        in_flight_agent_count: 0,
        remaining_prefill_tokens: 2048,
        coalesce_in_flight_prefill: true,
        ..OrchestratorSubagentWaveInput::default()
    };

    let dec_co_resident = OrchestratorSubagentPlanner::plan_wave(&base_wave);
    assert_eq!(
        dec_co_resident.chosen_target,
        OrchestratorTargetChoice::CoResidentSmall {
            model_id: "fast-compact-model".to_owned(),
            tier: Some(ModelTierSlot::Small),
        }
    );
    assert_eq!(dec_co_resident.reason, RoutingReason::CostModelFavourable);
    assert!(!dec_co_resident.reuse_parent_prefill);
    assert!(dec_co_resident.elect_wave_prefix_leader);
    assert!(dec_co_resident.estimated_small_ms * 4 < dec_co_resident.estimated_parent_ms);

    // 1(b). Single-GPU !can_co_reside_without_eviction -> keeps active parent model (SwapNotWorthIt)!
    let dec_eviction_blocked =
        OrchestratorSubagentPlanner::plan_wave(&OrchestratorSubagentWaveInput {
            small_can_co_reside_without_eviction: false,
            ..base_wave.clone()
        });
    assert_eq!(
        dec_eviction_blocked.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(dec_eviction_blocked.reason, RoutingReason::SwapNotWorthIt);
    assert!(dec_eviction_blocked.reuse_parent_prefill);
    assert!(!dec_eviction_blocked.elect_wave_prefix_leader);

    // 1(c). Concurrent in_flight_agent_count = 2 with coalesce_in_flight_prefill = true ->
    //       coalesces onto active model even when a co-resident small model exists!
    let dec_coalesced = OrchestratorSubagentPlanner::plan_wave(&OrchestratorSubagentWaveInput {
        in_flight_agent_count: 2,
        coalesce_in_flight_prefill: true,
        remaining_prefill_tokens: 1536,
        ..base_wave
    });
    assert_eq!(
        dec_coalesced.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(dec_coalesced.reason, RoutingReason::SwapNotWorthIt);
    assert!(dec_coalesced.reuse_parent_prefill);
    assert!(!dec_coalesced.elect_wave_prefix_leader);

    // 1(d). Large warm parent prefix (parent_cached_prefix_tokens = 3,000, short 24-token generation) ->
    //       keeps parent model because T_parent_reuse < T_small_wave!
    let dec_warm_parent = OrchestratorSubagentPlanner::plan_wave(&OrchestratorSubagentWaveInput {
        mode: OrchestratorSubagentMode::Auto,
        requested_tier: SubagentModelTier::Compact,
        wave_size: 1,
        wave_appears_lightweight: true,
        parent_cached_prefix_tokens: 3_000,
        suffix_tokens_per_child: 48,
        expected_decode_tokens_per_child: 24,
        parent_throughput: SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::Large),
        small_model_id: Some("cold-small-model".to_owned()),
        small_tier: Some(ModelTierSlot::Small),
        small_throughput: Some(SubagentThroughputEstimate::for_tier_slot(
            ModelTierSlot::Small,
        )),
        small_can_co_reside_without_eviction: true,
        in_flight_agent_count: 0,
        remaining_prefill_tokens: 2048,
        coalesce_in_flight_prefill: true,
        ..OrchestratorSubagentWaveInput::default()
    });
    assert_eq!(
        dec_warm_parent.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(dec_warm_parent.reason, RoutingReason::SwapNotWorthIt);
    assert!(dec_warm_parent.reuse_parent_prefill);
    assert!(
        dec_warm_parent.estimated_parent_ms < dec_warm_parent.estimated_small_ms,
        "warm parent ({}) must beat cold small ({})",
        dec_warm_parent.estimated_parent_ms,
        dec_warm_parent.estimated_small_ms
    );
}

/// Test 2: Live `SpawnSubagentTool` 3-child mixed wave (`["Summarize docs", "Grep crates/ for router", "Read Cargo.toml"]`)
/// proving wave-uniform Radix-aligned Zone 0, `fork_session_prefix` hits across all 3 children,
/// `0` `Divergent` evictions, and total Zone 0 prefill count == `1` (not `3`!).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l193b_three_child_mixed_wave_shares_uniform_zone0_with_single_prefill() {
    let ws_dir = tempfile::tempdir().expect("create workspace tempdir");
    let ctx = AsyncExecutionContext::new("run_parent_wave_zone0");
    let local_backend = PrefixTrackingLocalBackend::new("local-unified-worker");
    let dyn_backend: Arc<dyn InferenceBackend> = local_backend.clone();
    ctx.subagent_supervisor.set_backend(dyn_backend);

    let mut parent_policy = Policy::default_desktop();
    parent_policy.active_workspace = Some(ws_dir.path().to_path_buf());
    let allowed = HashSet::from([Permission::Pure, Permission::ReadLocal]);
    let spawn_tool = SpawnSubagentTool::new(parent_policy, allowed).with_execution_context(ctx);

    let wave_args = serde_json::json!({
        "wait": true,
        "timeout_ms": 5000,
        "tasks": [
            { "prompt": "Summarize docs", "role": "summarizer", "max_steps": 2 },
            { "prompt": "Grep crates/ for router", "role": "searcher", "max_steps": 2 },
            { "prompt": "Read Cargo.toml", "role": "reader", "max_steps": 2 }
        ]
    });

    let out = spawn_tool
        .execute(&wave_args)
        .await
        .expect("3-child mixed wave should succeed");
    assert_eq!(out["status"], "completed");
    assert_eq!(out["wave_size"], 3);

    let (
        zone0_prefills,
        reused_hits,
        fork_hits,
        failed_forks,
        divergent_evictions,
        child_calls,
        warmup_calls,
    ) = local_backend.snapshot_metrics();

    assert_eq!(
        warmup_calls, 1,
        "WavePrefixLeader must run exactly 1 max_tokens=0 warmup"
    );
    assert_eq!(
        child_calls, 3,
        "All 3 children must execute their task suffix"
    );
    assert_eq!(
        fork_hits, 3,
        "All 3 children must fork from the warm wave Zone-0 session"
    );
    assert_eq!(failed_forks, 0, "Zero failed session prefix forks");
    assert_eq!(
        divergent_evictions, 0,
        "Zero Divergent session evictions across mixed non-workspace + workspace tasks"
    );
    assert_eq!(
        zone0_prefills, 1,
        "Total Zone 0 prefill count across the 3-child wave MUST be 1 (not 3!)"
    );
    assert_eq!(
        reused_hits, 3,
        "All 3 children must achieve 100% Zone 0 prefix cache reuse"
    );

    let guard = local_backend.state.lock().expect("lock prefix state");
    assert_eq!(guard.observed_child_zone0.len(), 3);
    assert_eq!(
        guard.observed_child_zone0[0], guard.observed_child_zone0[1],
        "Child 0 ('Summarize docs') and Child 1 ('Grep crates/ for router') must have identical Zone 0 tokens"
    );
    assert_eq!(
        guard.observed_child_zone0[1], guard.observed_child_zone0[2],
        "Child 1 and Child 2 ('Read Cargo.toml') must have identical Zone 0 tokens"
    );
    for (idx, &aligned_bytes) in guard.observed_child_zone0_bytes.iter().enumerate() {
        assert_eq!(
            aligned_bytes % RADIX_PAGE_BYTE_ALIGNMENT,
            0,
            "Child #{idx} local Zone 0 ({aligned_bytes} B) must be aligned to RADIX_PAGE_BYTE_ALIGNMENT ({RADIX_PAGE_BYTE_ALIGNMENT} B)"
        );
    }
    for (idx, names) in guard.observed_child_tool_names.iter().enumerate() {
        assert!(
            names.iter().any(|n| n == "grep") && names.iter().any(|n| n == "read_file"),
            "Child #{idx} must include workspace core tools for wave uniformity: {names:?}"
        );
    }
}

/// Test 3: Live `SpawnSubagentTool` switching between a co-resident fast compact backend when idle
/// vs coalescing onto the active parent backend + reusing `parent_zone0` (`0` Zone 0 prefills!)
/// when `in_flight_agent_count > 0` (and when single-GPU fallback alias blocks eviction).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l193b_live_spawn_switches_between_coresident_compact_and_inflight_parent_coalescing()
{
    let ws_dir = tempfile::tempdir().expect("create workspace tempdir");
    let parent_run_id = "run_parent_orchestrator_l193b";
    let parent_sid = SessionId::new("conv_parent_warm_session");
    let ctx = AsyncExecutionContext::new(parent_run_id);

    let parent_backend = PrefixTrackingLocalBackend::new("heavy-orchestrator-tier");
    let compact_backend = PrefixTrackingLocalBackend::new("fast-compact-tier");

    let mut parent_policy = Policy::default_desktop();
    parent_policy.active_workspace = Some(ws_dir.path().to_path_buf());
    let allowed = HashSet::from([Permission::Pure, Permission::ReadLocal]);

    // Build and seed warm parent Zone 0 on `parent_backend` (`parent_sid`) so parent prefix reuse is 100% warm.
    let (aligned_parent_sys, parent_tools) = ctx.subagent_supervisor.build_wave_uniform_zone0(
        Some(&parent_policy),
        parent_backend.as_ref(),
        true,
    );
    assert_eq!(
        aligned_parent_sys,
        align_system_prompt_to_radix_page(&aligned_parent_sys, &parent_tools)
    );
    parent_backend.seed_warm_parent_session(&parent_sid, &aligned_parent_sys, &parent_tools);

    let dyn_parent: Arc<dyn InferenceBackend> = parent_backend.clone();
    let dyn_compact: Arc<dyn InferenceBackend> = compact_backend.clone();
    ctx.subagent_supervisor.set_backend(dyn_parent);
    ctx.subagent_supervisor
        .set_parent_session_id(parent_run_id, parent_sid.clone());
    ctx.subagent_supervisor.set_parent_zone0_prefix(
        parent_run_id,
        aligned_parent_sys,
        parent_tools,
    );
    ctx.subagent_supervisor.register_co_resident_backend(
        "compact",
        CoResidentBackendInfo {
            model_id: "fast-compact-tier".to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::new(500.0, 149.0)),
            can_co_reside_without_eviction: true,
            backend: dyn_compact,
        },
    );

    let in_flight_counter = Arc::new(AtomicUsize::new(0));
    let counter_for_cb = Arc::clone(&in_flight_counter);
    ctx.subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || OrchestratorRuntimeState {
            parent_model_id: Some("heavy-orchestrator-tier".to_owned()),
            parent_tier: Some(ModelTierSlot::XLarge),
            parent_throughput: Some(SubagentThroughputEstimate::new(30.0, 9.2)),
            in_flight_agent_count: counter_for_cb.load(Ordering::SeqCst),
            remaining_prefill_tokens: 1_536,
            coalesce_in_flight_prefill: true,
            parent_cached_prefix_tokens: 512,
            default_mode: OrchestratorSubagentMode::Auto,
        })));

    let spawn_tool =
        SpawnSubagentTool::new(parent_policy, allowed).with_execution_context(ctx.clone());

    // Phase A: Idle (`in_flight_agent_count == 0`) -> 3 lightweight `Default` tasks route to `fast-compact-tier`
    //          with 1 wave Zone-0 warmup + 3 forks, and ZERO calls or cross-model forks on `parent_backend`!
    let idle_wave = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Summarize architecture notes", "role": "explore_a", "max_steps": 2 },
                { "prompt": "Search crates for scheduler", "role": "explore_b", "max_steps": 2 },
                { "prompt": "Read workspace manifest", "role": "explore_c", "max_steps": 2 }
            ]
        }))
        .await
        .expect("idle wave should route to co-resident compact backend");

    assert_eq!(idle_wave["status"], "completed");
    assert_eq!(idle_wave["model_tier"], "fast-compact-tier");
    assert_eq!(idle_wave["routing_reason"], "cost_model_favourable");

    let (
        compact_z0_prefills,
        compact_reused,
        compact_forks,
        compact_failed_forks,
        compact_divergent,
        compact_child_calls,
        compact_warmups,
    ) = compact_backend.snapshot_metrics();
    assert_eq!(compact_warmups, 1);
    assert_eq!(compact_child_calls, 3);
    assert_eq!(
        compact_z0_prefills, 1,
        "compact backend must prefill Zone 0 only once"
    );
    assert_eq!(compact_reused, 3);
    assert_eq!(compact_forks, 3);
    assert_eq!(compact_failed_forks, 0);
    assert_eq!(compact_divergent, 0);

    let (parent_z0_a, _, parent_forks_a, parent_failed_forks_a, _, parent_calls_a, _) =
        parent_backend.snapshot_metrics();
    assert_eq!(
        parent_calls_a, 0,
        "parent backend must not run when wave routes to co-resident compact backend"
    );
    assert_eq!(
        parent_forks_a + parent_failed_forks_a,
        0,
        "cross-model fork_session_prefix on parent_sid must NEVER happen"
    );
    assert_eq!(parent_z0_a, 0);

    // Phase B: Concurrent agents in flight (`in_flight_agent_count = 2`) -> coalesces onto `heavy-orchestrator-tier`
    //          and reuses `parent_sid`'s already-warm `parent_zone0` with 0 new Zone 0 prefills!
    in_flight_counter.store(2, Ordering::SeqCst);
    let busy_wave = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Grep crates for prefix", "role": "explore_1", "max_steps": 2 },
                { "prompt": "Read Cargo.toml dependencies", "role": "explore_2", "max_steps": 2 }
            ]
        }))
        .await
        .expect("busy wave should coalesce onto active parent backend");

    assert_eq!(busy_wave["status"], "completed");
    assert_eq!(busy_wave["model_tier"], "heavy-orchestrator-tier");
    assert_eq!(busy_wave["routing_reason"], "swap_not_worth_it");

    let (
        parent_z0_b,
        parent_reused_b,
        parent_forks_b,
        parent_failed_forks_b,
        parent_divergent_b,
        parent_calls_b,
        parent_warmups_b,
    ) = parent_backend.snapshot_metrics();
    assert_eq!(
        parent_calls_b, 2,
        "both children must execute on parent backend"
    );
    assert_eq!(
        parent_warmups_b, 0,
        "warm parent_zone0 needs 0 extra warmup calls"
    );
    assert_eq!(
        parent_forks_b, 2,
        "both children must fork directly from warm parent_sid"
    );
    assert_eq!(parent_failed_forks_b, 0);
    assert_eq!(
        parent_divergent_b, 0,
        "zero Divergent evictions on parent_sid fork"
    );
    assert_eq!(
        parent_z0_b, 0,
        "100% of parent_zone0 must be reused from warm parent_sid with 0 new Zone 0 prefills"
    );
    assert_eq!(parent_reused_b, 2);

    // Verify compact_backend received 0 additional calls during Phase B.
    let (_, _, _, _, _, compact_child_calls_after_b, _) = compact_backend.snapshot_metrics();
    assert_eq!(compact_child_calls_after_b, 3);

    // Phase C: Idle again (`in_flight_agent_count == 0`), but `"compact"` is synced ONLY as a fallback
    //          alias to `parent_backend` (simulating `tier_sync.rs` on a single-GPU host with no distinct compact model mounted).
    in_flight_counter.store(0, Ordering::SeqCst);
    let _removed = ctx.subagent_supervisor.unregister_model_backend("compact");
    let _removed_fast = ctx
        .subagent_supervisor
        .unregister_model_backend("fast-compact-tier");
    let mut synced_models: BTreeMap<String, Arc<dyn InferenceBackend>> = BTreeMap::new();
    let dyn_parent_alias: Arc<dyn InferenceBackend> = parent_backend.clone();
    synced_models.insert("compact".to_owned(), dyn_parent_alias);
    ctx.subagent_supervisor
        .sync_configured_backends(synced_models, BTreeMap::new());
    ctx.subagent_supervisor
        .sync_co_resident_backends(BTreeMap::new(), BTreeSet::from(["compact".to_owned()]));

    let alias_wave = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "model_tier": "compact",
            "tasks": [
                { "prompt": "Inspect workspace layout", "role": "explore_alias", "max_steps": 2 }
            ]
        }))
        .await
        .expect("fallback alias wave should stay on parent cleanly");

    assert_eq!(alias_wave["status"], "completed");
    assert_eq!(alias_wave["model_tier"], "heavy-orchestrator-tier");
    assert_eq!(alias_wave["routing_reason"], "swap_not_worth_it");
    let (parent_z0_c, parent_reused_c, parent_forks_c, _, parent_divergent_c, parent_calls_c, _) =
        parent_backend.snapshot_metrics();
    assert_eq!(parent_calls_c, 3);
    assert_eq!(parent_forks_c, 3);
    assert_eq!(parent_z0_c, 0);
    assert_eq!(parent_reused_c, 3);
    assert_eq!(parent_divergent_c, 0);
}
