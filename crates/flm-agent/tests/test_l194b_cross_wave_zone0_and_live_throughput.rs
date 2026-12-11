// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance & regression suite for `L194.B`:
//! - Persistent content-addressed cross-wave `RadixKvCache` Zone 0 caching (`wave_zone0_<hash16>`)
//!   skipping redundant warmups on Wave 2 and single-child follow-up Wave 3 (`K == 1`)
//! - Accurate `small_cached_prefix_tokens` feedback into `OrchestratorSubagentPlanner`
//! - Automatic invalidation on backend swap/eviction (`sync_configured_backends` / `sync_co_resident_backends`)
//! - Zero-sync live `measured_throughput()` overriding static tier throughput estimates
//! - Canonical `OrchestratorSubagentMode` SSOT in `flm-config` (TOML, `ConfigPatch`, `FromStr`, `JsonSchema`)
#![cfg(test)]

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    str::FromStr,
    sync::{Arc, Mutex},
};

use flm_agent::{
    ContentPart, Permission, Policy, Role, RoutingReason, SubagentModelTier, Tool, ToolSpec,
    backend::{
        BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
        InferenceBackend, NextEventFuture, TokenEvent,
    },
    delivery_guard::AsyncExecutionContext,
    subagent::{
        CoResidentBackendInfo, OrchestratorRuntimeState, OrchestratorSubagentMode,
        OrchestratorTargetChoice, ResolvedModelId, SUBAGENT_ZONE0_CONVERSATION_ID,
        SubagentThroughputEstimate, WAVE_ZONE0_BRANCH_PREFIX, compute_wave_zone0_cache_key,
    },
    tools::{spawn_subagent::SpawnSubagentTool, spawn_subagent_params::ResolvedWaveChildSpec},
    types::{SessionId, TokenCount},
};
use flm_common::tiers::ModelTierSlot;
use flm_config::{
    ConfigPatch, FlmConfig, MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY, ModelTiersConfig,
    OrchestratorSubagentMode as ConfigOrchestratorSubagentMode, SessionExecutionMode,
    patch::decode_config_patch_json_value,
};

const MEASURED_WARMUP_PREFILL_TOKENS: u32 = 448;
const TEST_PARENT_MODEL_ID: &str = "heavy-orchestrator-tier";
const TEST_SMALL_MODEL_ID: &str = "fast-compact-tier";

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
struct CachedZone0Entry {
    zone0_signature: String,
    tool_names: Vec<String>,
}

#[derive(Debug, Default)]
struct TrackingState {
    sessions: BTreeMap<String, CachedZone0Entry>,
    warmup_session_ids: Vec<String>,
    fork_pairs: Vec<(String, String)>,
    failed_forks: usize,
    divergent_evictions: usize,
    zone0_prefill_count: usize,
    reused_zone0_hits: usize,
    warmup_calls: usize,
    child_calls: usize,
}

/// Stateful local `InferenceBackend` tracking cross-wave `wave_zone0_<hash16>` warmups,
/// `fork_session_prefix` hits, `Divergent` evictions, and dynamic live `measured_throughput()`.
#[derive(Debug)]
struct CrossWaveTrackingBackend {
    model_name: String,
    caps: BackendCaps,
    emit_prefill_tokens: Option<u32>,
    measured_tp: Mutex<Option<(f32, f32)>>,
    state: Mutex<TrackingState>,
}

impl CrossWaveTrackingBackend {
    fn new(model_name: impl Into<String>, emit_prefill_tokens: Option<u32>) -> Arc<Self> {
        Arc::new(Self {
            model_name: model_name.into(),
            caps: BackendCaps {
                supports_reasoning: false,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::GpuVulkan,
            },
            emit_prefill_tokens,
            measured_tp: Mutex::new(None),
            state: Mutex::new(TrackingState::default()),
        })
    }

    fn set_measured_throughput(&self, throughput: Option<(f32, f32)>) {
        let mut guard = self.measured_tp.lock().expect("lock measured throughput");
        *guard = throughput;
    }

    fn zone0_signature(sys_prompt: &str, tools: &[ToolSpec]) -> (String, Vec<String>) {
        let mut sig = String::with_capacity(sys_prompt.len().saturating_add(128));
        sig.push_str(sys_prompt);
        sig.push('\n');
        let mut names = Vec::with_capacity(tools.len());
        for spec in tools {
            names.push(spec.name.as_str().to_owned());
            sig.push_str(spec.name.as_str());
            sig.push(':');
            sig.push_str(spec.parameters_json_arc().as_ref());
            sig.push('\n');
        }
        (sig, names)
    }

    fn seed_warm_session(&self, session_id: &SessionId, sys_prompt: &str, raw_tools: &[ToolSpec]) {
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
        let (zone0_signature, tool_names) = Self::zone0_signature(sys_prompt, &sorted);
        let prev = self
            .state
            .lock()
            .expect("lock tracking state")
            .sessions
            .insert(
                session_id.as_str().to_owned(),
                CachedZone0Entry {
                    zone0_signature,
                    tool_names,
                },
            );
        assert!(prev.is_none(), "warm session should be seeded fresh");
    }

    fn snapshot_metrics(&self) -> (usize, usize, usize, usize, usize, usize, usize) {
        let g = self.state.lock().expect("lock tracking state");
        (
            g.warmup_calls,
            g.child_calls,
            g.zone0_prefill_count,
            g.reused_zone0_hits,
            g.fork_pairs.len(),
            g.failed_forks,
            g.divergent_evictions,
        )
    }

    fn warmup_session_ids(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("lock tracking state")
            .warmup_session_ids
            .clone()
    }

    fn fork_sources(&self) -> Vec<String> {
        self.state
            .lock()
            .expect("lock tracking state")
            .fork_pairs
            .iter()
            .map(|(src, _)| src.clone())
            .collect()
    }
}

impl InferenceBackend for CrossWaveTrackingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_name
    }

    fn measured_throughput(&self) -> Option<(f32, f32)> {
        *self.measured_tp.lock().expect("lock measured throughput")
    }

    fn fork_session_prefix(&self, parent: &SessionId, child: &SessionId) -> bool {
        let mut guard = self.state.lock().expect("lock tracking state");
        if let Some(existing) = guard.sessions.get(parent.as_str()).cloned() {
            let replaced = guard.sessions.insert(child.as_str().to_owned(), existing);
            assert!(
                replaced.is_none(),
                "fresh child session ID should not collide on fork"
            );
            guard
                .fork_pairs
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
        let (zone0_signature, tool_names) = Self::zone0_signature(&sys_text, &req.tools);
        let is_zero_token_warmup = req.max_tokens.is_some_and(|t| t.get() == 0);
        let sid_key = req
            .session_id
            .as_ref()
            .map_or_else(|| "ephemeral".to_owned(), |s| s.as_str().to_owned());

        let call_idx = {
            let mut guard = self.state.lock().expect("lock tracking state");
            if let Some(cached) = guard.sessions.get(&sid_key) {
                if cached.zone0_signature == zone0_signature && cached.tool_names == tool_names {
                    guard.reused_zone0_hits += 1;
                } else {
                    guard.divergent_evictions += 1;
                    guard.zone0_prefill_count += 1;
                    let prev = guard.sessions.insert(
                        sid_key.clone(),
                        CachedZone0Entry {
                            zone0_signature,
                            tool_names,
                        },
                    );
                    assert!(prev.is_some());
                }
            } else {
                guard.zone0_prefill_count += 1;
                let prev = guard.sessions.insert(
                    sid_key.clone(),
                    CachedZone0Entry {
                        zone0_signature,
                        tool_names,
                    },
                );
                assert!(prev.is_none());
            }
            if is_zero_token_warmup {
                guard.warmup_calls += 1;
                guard.warmup_session_ids.push(sid_key);
                guard.warmup_calls
            } else {
                guard.child_calls += 1;
                guard.child_calls
            }
        };

        let model_tag = self.model_name.clone();
        let events = if is_zero_token_warmup {
            let mut out = Vec::new();
            if let Some(total_tokens) = self.emit_prefill_tokens {
                out.push(TokenEvent::Prefill {
                    cached_tokens: 0,
                    processed_tokens: total_tokens,
                    total_tokens,
                });
            }
            out.push(TokenEvent::Finish);
            out
        } else {
            let reply = format!(
                r#"<tool_call>{{"name":"report_to_parent","arguments":{{"status":"completed","summary":"done by {model_tag} (#{call_idx})","key_findings":["l194b_ok"]}}}}</tool_call>"#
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

fn setup_parent_and_compact_spawn_tool(
    ws_path: &std::path::Path,
    parent_run_id: &str,
    parent_backend: &Arc<CrossWaveTrackingBackend>,
    compact_backend: &Arc<CrossWaveTrackingBackend>,
    default_mode: OrchestratorSubagentMode,
) -> (AsyncExecutionContext, SpawnSubagentTool) {
    let ctx = AsyncExecutionContext::new(parent_run_id);
    let mut parent_policy = Policy::default_desktop();
    parent_policy.active_workspace = Some(ws_path.to_path_buf());
    let allowed = HashSet::from([Permission::Pure, Permission::ReadLocal]);

    let parent_sid = SessionId::new("conv_l194b_parent_warm");
    let (aligned_parent_sys, parent_tools) = ctx.subagent_supervisor.build_wave_uniform_zone0(
        Some(&parent_policy),
        parent_backend.as_ref(),
        true,
    );
    parent_backend.seed_warm_session(&parent_sid, &aligned_parent_sys, &parent_tools);

    let dyn_parent: Arc<dyn InferenceBackend> = parent_backend.clone();
    let dyn_compact: Arc<dyn InferenceBackend> = compact_backend.clone();
    ctx.subagent_supervisor.set_backend(dyn_parent);
    ctx.subagent_supervisor
        .set_parent_session_id(parent_run_id, parent_sid);
    ctx.subagent_supervisor.set_parent_zone0_prefix(
        parent_run_id,
        aligned_parent_sys,
        parent_tools,
    );

    let mut synced_models: BTreeMap<String, Arc<dyn InferenceBackend>> = BTreeMap::new();
    synced_models.insert(TEST_SMALL_MODEL_ID.to_owned(), Arc::clone(&dyn_compact));
    synced_models.insert("tiny".to_owned(), Arc::clone(&dyn_compact));
    ctx.subagent_supervisor
        .sync_configured_backends(synced_models, BTreeMap::new());

    let mut co_res: BTreeMap<String, CoResidentBackendInfo> = BTreeMap::new();
    co_res.insert(
        "compact".to_owned(),
        CoResidentBackendInfo {
            model_id: TEST_SMALL_MODEL_ID.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Tiny,
            )),
            can_co_reside_without_eviction: true,
            backend: dyn_compact,
        },
    );
    ctx.subagent_supervisor
        .sync_co_resident_backends(co_res, BTreeSet::new());

    let parent_ref = Arc::clone(parent_backend);
    ctx.subagent_supervisor
        .set_live_orchestrator_state_fn(Some(Arc::new(move || {
            let parent_tp = parent_ref.measured_throughput().map_or_else(
                || SubagentThroughputEstimate::for_tier_slot(ModelTierSlot::Large),
                |(pp, tg)| SubagentThroughputEstimate::new(pp, tg),
            );
            OrchestratorRuntimeState {
                parent_model_id: Some(TEST_PARENT_MODEL_ID.to_owned()),
                parent_tier: Some(ModelTierSlot::Large),
                parent_throughput: Some(parent_tp),
                in_flight_agent_count: 0,
                remaining_prefill_tokens: 2_048,
                coalesce_in_flight_prefill: true,
                parent_cached_prefix_tokens: 512,
                default_mode,
            }
        })));

    let spawn_tool =
        SpawnSubagentTool::new(parent_policy, allowed).with_execution_context(ctx.clone());
    (ctx, spawn_tool)
}

/// Test 1: Wave 1 warms `wave_zone0_<hash16>` ONCE (`warmup_calls == 1`), Wave 2 (multi-child) and
/// Wave 3 (`K == 1` single follow-up child!) skip `warm_wave_zone0_prefix` completely (`warmup_calls`
/// stays `1`), fork the persistent content-addressed session ID, and report real
/// `small_cached_prefix_tokens > 0` to `OrchestratorSubagentPlanner`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l194b_cross_wave_zone0_skips_redundant_warmups_including_single_child_followup() {
    let ws_dir = tempfile::tempdir().expect("create workspace tempdir");
    let parent_run_id = "run_l194b_cross_wave";
    let parent_backend = CrossWaveTrackingBackend::new(TEST_PARENT_MODEL_ID, Some(512));
    let compact_backend =
        CrossWaveTrackingBackend::new(TEST_SMALL_MODEL_ID, Some(MEASURED_WARMUP_PREFILL_TOKENS));

    let (ctx, spawn_tool) = setup_parent_and_compact_spawn_tool(
        ws_dir.path(),
        parent_run_id,
        &parent_backend,
        &compact_backend,
        OrchestratorSubagentMode::Auto,
    );

    let probe_children = vec![
        ResolvedWaveChildSpec {
            prompt: "Search crates for scheduler".to_owned(),
            role: "explorer_a".to_owned(),
            max_steps: 2,
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
        },
        ResolvedWaveChildSpec {
            prompt: "Read Cargo.toml manifest".to_owned(),
            role: "explorer_b".to_owned(),
            max_steps: 2,
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
        },
    ];
    let cold_plan = ctx.subagent_supervisor.plan_subagent_wave(
        parent_run_id,
        None,
        &SubagentModelTier::Default,
        &ResolvedModelId::new("flm-subagent"),
        false,
        &probe_children,
    );
    assert_eq!(cold_plan.small_cached_prefix_tokens, 0);
    assert!(cold_plan.decision.chosen_target.is_co_resident_small());

    // Wave 1 (K = 3): warms content-addressed `wave_zone0_<hash16>` ONCE.
    let wave1 = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Search crates for tier router", "role": "explore_1", "max_steps": 2 },
                { "prompt": "Read Cargo.toml dependencies", "role": "explore_2", "max_steps": 2 },
                { "prompt": "List workspace files", "role": "explore_3", "max_steps": 2 }
            ]
        }))
        .await
        .expect("wave 1 succeeds");
    assert_eq!(wave1["status"], "completed");
    assert_eq!(wave1["model_tier"], TEST_SMALL_MODEL_ID);

    let (w1_warmups, w1_children, w1_prefills, w1_reused, w1_forks, w1_failed, w1_div) =
        compact_backend.snapshot_metrics();
    assert_eq!(w1_warmups, 1, "Wave 1 must run exactly 1 warmup");
    assert_eq!(w1_children, 3);
    assert_eq!(w1_prefills, 1);
    assert_eq!(w1_reused, 3);
    assert_eq!(w1_forks, 3);
    assert_eq!(w1_failed, 0);
    assert_eq!(w1_div, 0);

    let warm_sids = compact_backend.warmup_session_ids();
    assert_eq!(warm_sids.len(), 1);
    let persistent_sid = &warm_sids[0];
    assert!(
        persistent_sid.contains(SUBAGENT_ZONE0_CONVERSATION_ID)
            && persistent_sid.contains(WAVE_ZONE0_BRANCH_PREFIX),
        "persistent Zone 0 session ID must use canonical content-addressed format, got: {persistent_sid}"
    );
    assert_eq!(
        ctx.subagent_supervisor
            .cached_zone0_tokens_for_model(TEST_SMALL_MODEL_ID),
        MEASURED_WARMUP_PREFILL_TOKENS as usize
    );

    // Planner now observes real `small_cached_prefix_tokens > 0` and lowers estimated small latency!
    let warm_plan = ctx.subagent_supervisor.plan_subagent_wave(
        parent_run_id,
        None,
        &SubagentModelTier::Default,
        &ResolvedModelId::new("flm-subagent"),
        false,
        &probe_children,
    );
    assert_eq!(
        warm_plan.small_cached_prefix_tokens,
        MEASURED_WARMUP_PREFILL_TOKENS as usize
    );
    assert!(
        warm_plan.decision.estimated_small_ms < cold_plan.decision.estimated_small_ms,
        "warm small estimate ({}) must be strictly lower than cold small estimate ({})",
        warm_plan.decision.estimated_small_ms,
        cold_plan.decision.estimated_small_ms
    );

    // Wave 2 (K = 2): matching Zone 0 -> SKIPS warmup completely (`warmup_calls` remains 1!).
    let wave2 = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Grep crates for orchestrator", "role": "explore_4", "max_steps": 2 },
                { "prompt": "Read README.md", "role": "explore_5", "max_steps": 2 }
            ]
        }))
        .await
        .expect("wave 2 succeeds");
    assert_eq!(wave2["status"], "completed");
    assert_eq!(wave2["model_tier"], TEST_SMALL_MODEL_ID);

    let (w2_warmups, w2_children, w2_prefills, w2_reused, w2_forks, w2_failed, w2_div) =
        compact_backend.snapshot_metrics();
    assert_eq!(
        w2_warmups, 1,
        "Wave 2 MUST skip warm_wave_zone0_prefix completely"
    );
    assert_eq!(w2_children, 5);
    assert_eq!(
        w2_prefills, 1,
        "Wave 2 MUST perform 0 additional Zone 0 prefills"
    );
    assert_eq!(w2_reused, 5);
    assert_eq!(w2_forks, 5);
    assert_eq!(w2_failed, 0);
    assert_eq!(w2_div, 0);

    // Wave 3 (K = 1 single follow-up child!): ALSO forks persistent `wave_zone0_<hash16>` with 0 warmups!
    let wave3 = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "task_description": "Inspect Cargo.toml workspace members",
            "role": "explorer_single",
            "max_steps": 2
        }))
        .await
        .expect("single-child wave 3 succeeds");
    assert_eq!(wave3["status"], "completed");
    assert_eq!(wave3["wave_size"], 1);
    assert_eq!(wave3["model_tier"], TEST_SMALL_MODEL_ID);

    let (w3_warmups, w3_children, w3_prefills, w3_reused, w3_forks, w3_failed, w3_div) =
        compact_backend.snapshot_metrics();
    assert_eq!(
        w3_warmups, 1,
        "Single-child follow-up Wave 3 must keep warmup_calls == 1"
    );
    assert_eq!(w3_children, 6);
    assert_eq!(
        w3_prefills, 1,
        "Single-child follow-up Wave 3 must achieve 100% Zone 0 prefix reuse"
    );
    assert_eq!(w3_reused, 6);
    assert_eq!(w3_forks, 6);
    assert_eq!(w3_failed, 0);
    assert_eq!(w3_div, 0);
    assert!(
        compact_backend
            .fork_sources()
            .iter()
            .all(|src| src == persistent_sid),
        "all 6 children across Waves 1..=3 must fork the same persistent wave_zone0_<hash16> session"
    );

    // Verify content-addressed cache key determinism and sensitivity.
    let (k_a, sid_a) = compute_wave_zone0_cache_key(
        TEST_SMALL_MODEL_ID,
        SessionExecutionMode::Standard,
        "sys prompt",
        &[],
    );
    let (k_b, sid_b) = compute_wave_zone0_cache_key(
        "FAST-COMPACT-TIER",
        SessionExecutionMode::Standard,
        "sys prompt",
        &[],
    );
    let (k_mode_diff, sid_mode_diff) = compute_wave_zone0_cache_key(
        TEST_SMALL_MODEL_ID,
        SessionExecutionMode::Yolo,
        "sys prompt",
        &[],
    );
    let (k_prompt_diff, _) = compute_wave_zone0_cache_key(
        TEST_SMALL_MODEL_ID,
        SessionExecutionMode::Standard,
        "different prompt",
        &[],
    );
    assert_eq!(k_a, k_b);
    assert_eq!(sid_a, sid_b);
    assert_ne!(k_a, k_mode_diff);
    assert_ne!(sid_a, sid_mode_diff);
    assert_ne!(k_a, k_prompt_diff);
}

/// Test 2: Backend sync/eviction invalidates `warmed_wave_zone0` cleanly so Wave 4 re-warms once on
/// the fresh backend, while an idempotent no-op sync preserves warm entries. Also verifies fallback
/// token counting when a backend emits no `TokenEvent::Prefill` event.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l194b_backend_sync_eviction_invalidates_zone0_and_rewarms_once() {
    let ws_dir = tempfile::tempdir().expect("create workspace tempdir");
    let parent_run_id = "run_l194b_invalidation";
    let parent_backend = CrossWaveTrackingBackend::new(TEST_PARENT_MODEL_ID, Some(512));
    // Emit `None` for Prefill events to also exercise the `zone0_prompt.len().div_euclid(4)` fallback!
    let compact_v1 = CrossWaveTrackingBackend::new(TEST_SMALL_MODEL_ID, None);

    let (ctx, spawn_tool) = setup_parent_and_compact_spawn_tool(
        ws_dir.path(),
        parent_run_id,
        &parent_backend,
        &compact_v1,
        OrchestratorSubagentMode::Auto,
    );

    // Wave 1 warms `compact_v1` once and records fallback token count (> 0).
    let wave1 = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Read Cargo.toml", "role": "explore_a", "max_steps": 2 },
                { "prompt": "Search crates/", "role": "explore_b", "max_steps": 2 }
            ]
        }))
        .await
        .expect("wave 1 succeeds");
    assert_eq!(wave1["status"], "completed");
    assert_eq!(compact_v1.snapshot_metrics().0, 1);
    assert!(
        ctx.subagent_supervisor
            .cached_zone0_tokens_for_model(TEST_SMALL_MODEL_ID)
            > 0,
        "fallback byte-based token estimate must be recorded when no Prefill event is emitted"
    );

    // Idempotent re-sync with the exact same Arc backend must preserve warmed Zone 0!
    let dyn_v1: Arc<dyn InferenceBackend> = compact_v1.clone();
    let mut same_co_res = BTreeMap::new();
    same_co_res.insert(
        "compact".to_owned(),
        CoResidentBackendInfo {
            model_id: TEST_SMALL_MODEL_ID.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Tiny,
            )),
            can_co_reside_without_eviction: true,
            backend: Arc::clone(&dyn_v1),
        },
    );
    ctx.subagent_supervisor
        .sync_co_resident_backends(same_co_res, BTreeSet::new());
    assert_eq!(
        ctx.subagent_supervisor.warmed_wave_zone0_count(),
        1,
        "no-op backend sync must NOT invalidate warm Zone 0 entries"
    );

    // Evict & replace with a fresh backend instance (`compact_v2`) -> MUST clear `warmed_wave_zone0`!
    let compact_v2 =
        CrossWaveTrackingBackend::new(TEST_SMALL_MODEL_ID, Some(MEASURED_WARMUP_PREFILL_TOKENS));
    let dyn_v2: Arc<dyn InferenceBackend> = compact_v2.clone();
    let mut fresh_co_res = BTreeMap::new();
    fresh_co_res.insert(
        "compact".to_owned(),
        CoResidentBackendInfo {
            model_id: TEST_SMALL_MODEL_ID.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
            throughput: Some(SubagentThroughputEstimate::for_tier_slot(
                ModelTierSlot::Tiny,
            )),
            can_co_reside_without_eviction: true,
            backend: Arc::clone(&dyn_v2),
        },
    );
    ctx.subagent_supervisor
        .sync_co_resident_backends(fresh_co_res, BTreeSet::new());
    assert_eq!(
        ctx.subagent_supervisor.warmed_wave_zone0_count(),
        0,
        "backend replacement in sync_co_resident_backends must clear warmed_wave_zone0"
    );
    assert_eq!(
        ctx.subagent_supervisor
            .cached_zone0_tokens_for_model(TEST_SMALL_MODEL_ID),
        0
    );

    // Wave 4 executes on `compact_v2`, re-warming ONCE and achieving 0 failed forks / 0 evictions.
    let wave4 = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Read Cargo.toml", "role": "explore_c", "max_steps": 2 },
                { "prompt": "List workspace files", "role": "explore_d", "max_steps": 2 }
            ]
        }))
        .await
        .expect("wave 4 on fresh backend succeeds");
    assert_eq!(wave4["status"], "completed");
    assert_eq!(wave4["model_tier"], TEST_SMALL_MODEL_ID);

    let (w4_warmups, w4_children, w4_prefills, w4_reused, w4_forks, w4_failed, w4_div) =
        compact_v2.snapshot_metrics();
    assert_eq!(w4_warmups, 1, "Wave 4 must re-warm once on fresh backend");
    assert_eq!(w4_children, 2);
    assert_eq!(w4_prefills, 1);
    assert_eq!(w4_reused, 2);
    assert_eq!(w4_forks, 2);
    assert_eq!(w4_failed, 0);
    assert_eq!(w4_div, 0);

    // Also verify `sync_configured_backends` invalidation when a synced model backend is evicted.
    assert_eq!(ctx.subagent_supervisor.warmed_wave_zone0_count(), 1);
    ctx.subagent_supervisor
        .sync_configured_backends(BTreeMap::new(), BTreeMap::new());
    assert_eq!(
        ctx.subagent_supervisor.warmed_wave_zone0_count(),
        0,
        "evicting synced model backend in sync_configured_backends must clear warmed_wave_zone0"
    );
}

/// Test 3: Live `measured_throughput()` overrides static tier estimates dynamically in
/// `OrchestratorSubagentPlanner`, flipping wave routing between `CoResidentSmall` and
/// `ReuseParentActive` as live measurements change.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l194b_live_measured_throughput_overrides_static_estimates_and_flips_routing() {
    let ws_dir = tempfile::tempdir().expect("create workspace tempdir");
    let parent_run_id = "run_l194b_live_tp";
    let parent_backend = CrossWaveTrackingBackend::new(TEST_PARENT_MODEL_ID, Some(512));
    let compact_backend =
        CrossWaveTrackingBackend::new(TEST_SMALL_MODEL_ID, Some(MEASURED_WARMUP_PREFILL_TOKENS));

    // Parent measures reasonably fast (260 pp / 42 tg).
    parent_backend.set_measured_throughput(Some((260.0, 42.0)));

    let (ctx, spawn_tool) = setup_parent_and_compact_spawn_tool(
        ws_dir.path(),
        parent_run_id,
        &parent_backend,
        &compact_backend,
        OrchestratorSubagentMode::Auto,
    );

    let wave_tasks = vec![
        ResolvedWaveChildSpec {
            prompt: "Summarize module exports".to_owned(),
            role: "explorer_a".to_owned(),
            max_steps: 2,
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
        },
        ResolvedWaveChildSpec {
            prompt: "Search codebase for stats".to_owned(),
            role: "explorer_b".to_owned(),
            max_steps: 2,
            allowed_tools: Vec::new(),
            denied_tools: Vec::new(),
        },
    ];

    // Phase A: Live compact backend is FAST (`700 pp / 145 tg`) -> picks CoResidentSmall.
    compact_backend.set_measured_throughput(Some((700.0, 145.0)));
    let plan_fast = ctx.subagent_supervisor.plan_subagent_wave(
        parent_run_id,
        None,
        &SubagentModelTier::Default,
        &ResolvedModelId::new("flm-subagent"),
        false,
        &wave_tasks,
    );
    assert_eq!(
        plan_fast.decision.chosen_target,
        OrchestratorTargetChoice::CoResidentSmall {
            model_id: TEST_SMALL_MODEL_ID.to_owned(),
            tier: Some(ModelTierSlot::Tiny),
        }
    );
    assert_eq!(plan_fast.routing_reason, RoutingReason::CostModelFavourable);
    assert!(plan_fast.decision.estimated_small_ms < plan_fast.decision.estimated_parent_ms);

    // Phase B: Thermal throttle / slow CPU fallback drops live compact throughput to `12 pp / 4 tg`
    // while static Tiny tier default would still claim `800 pp / 120 tg`!
    // Planner MUST honor live `measured_throughput()` and flip to `ReuseParentActive`!
    compact_backend.set_measured_throughput(Some((12.0, 4.0)));
    let plan_throttled = ctx.subagent_supervisor.plan_subagent_wave(
        parent_run_id,
        None,
        &SubagentModelTier::Default,
        &ResolvedModelId::new("flm-subagent"),
        false,
        &wave_tasks,
    );
    assert_eq!(
        plan_throttled.decision.chosen_target,
        OrchestratorTargetChoice::ReuseParentActive
    );
    assert_eq!(plan_throttled.routing_reason, RoutingReason::SwapNotWorthIt);
    assert!(
        plan_throttled.decision.estimated_small_ms > plan_throttled.decision.estimated_parent_ms,
        "throttled small estimate ({}) must exceed parent estimate ({})",
        plan_throttled.decision.estimated_small_ms,
        plan_throttled.decision.estimated_parent_ms
    );

    // Execute via SpawnSubagentTool while throttled -> actually executes on `parent_backend`!
    let out_throttled = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Search crates for stats", "role": "explore_throttled_a", "max_steps": 2 },
                { "prompt": "Read Cargo.toml", "role": "explore_throttled_b", "max_steps": 2 }
            ]
        }))
        .await
        .expect("throttled wave falls back to parent");
    assert_eq!(out_throttled["status"], "completed");
    assert_eq!(out_throttled["model_tier"], TEST_PARENT_MODEL_ID);
    assert_eq!(out_throttled["routing_reason"], "swap_not_worth_it");
    assert_eq!(parent_backend.snapshot_metrics().1, 2);
    assert_eq!(compact_backend.snapshot_metrics().1, 0);

    // Phase C: Live compact throughput recovers (`720 pp / 155 tg`) -> flips right back to CoResidentSmall!
    compact_backend.set_measured_throughput(Some((720.0, 155.0)));
    let out_recovered = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Search crates for stats", "role": "explore_fast_a", "max_steps": 2 },
                { "prompt": "Read Cargo.toml", "role": "explore_fast_b", "max_steps": 2 }
            ]
        }))
        .await
        .expect("recovered wave routes back to compact backend");
    assert_eq!(out_recovered["status"], "completed");
    assert_eq!(out_recovered["model_tier"], TEST_SMALL_MODEL_ID);
    assert_eq!(out_recovered["routing_reason"], "cost_model_favourable");
    assert_eq!(compact_backend.snapshot_metrics().1, 2);
}

/// Test 4: Canonical `OrchestratorSubagentMode` SSOT (`flm-config`), TOML round-trip, `ConfigPatch`,
/// `JsonSchema`, `FromStr`, and runtime default-mode enforcement (`ForceSharedPrefill` vs `Auto`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_l194b_orchestrator_subagent_mode_ssot_toml_patch_and_enforcement() {
    // 1. Canonical SSOT type equality between flm-config and flm-agent re-exports + JsonSchema.
    let mode_from_config: ConfigOrchestratorSubagentMode =
        OrchestratorSubagentMode::PreferSmallSubagents;
    assert_eq!(mode_from_config.as_str(), "prefer_small_subagents");
    assert_eq!(
        OrchestratorSubagentMode::from_str("prefer-small-subagents").expect("kebab parse"),
        OrchestratorSubagentMode::PreferSmallSubagents
    );
    assert_eq!(
        OrchestratorSubagentMode::from_str("force-shared-prefill").expect("kebab parse"),
        OrchestratorSubagentMode::ForceSharedPrefill
    );
    assert_eq!(
        OrchestratorSubagentMode::from_str("disabled").expect("disabled parse"),
        OrchestratorSubagentMode::Disabled
    );
    assert_eq!(
        OrchestratorSubagentMode::from_str("auto").expect("auto parse"),
        OrchestratorSubagentMode::Auto
    );
    assert!(OrchestratorSubagentMode::from_str("unsupported").is_err());

    let schema = schemars::schema_for!(OrchestratorSubagentMode);
    let schema_json = serde_json::to_string(&schema).expect("serialize JsonSchema");
    for variant in OrchestratorSubagentMode::ALL {
        assert!(
            schema_json.contains(variant.as_str()),
            "JsonSchema must advertise variant '{}': {schema_json}",
            variant.as_str()
        );
    }

    // 2. TOML round-trip + ConfigPatch (`from_key_value` + `decode_config_patch_json_value`).
    let mut cfg = FlmConfig::default();
    assert_eq!(
        cfg.model_tiers,
        ModelTiersConfig {
            orchestrator_subagent_mode: OrchestratorSubagentMode::Auto,
            ..ModelTiersConfig::default()
        }
    );

    let patch = ConfigPatch::from_key_value(
        MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY,
        serde_json::Value::String("force-shared-prefill".to_owned()),
    )
    .expect("from_key_value patch");
    patch.apply_to(&mut cfg).expect("apply patch");
    assert_eq!(
        cfg.model_tiers.orchestrator_subagent_mode,
        OrchestratorSubagentMode::ForceSharedPrefill
    );

    let toml_out = ConfigPatch::apply_patches_to_user_toml(
        Some("schema_version = 1\n"),
        std::slice::from_ref(&patch),
        &cfg,
    )
    .expect("write user toml");
    let reparsed = FlmConfig::from_toml(&toml_out).expect("parse written toml");
    assert_eq!(
        reparsed.model_tiers.orchestrator_subagent_mode,
        OrchestratorSubagentMode::ForceSharedPrefill
    );

    let json_patch = decode_config_patch_json_value(
        serde_json::from_str(r#"{"kind":"orchestrator_subagent_mode","value":"disabled"}"#)
            .expect("json"),
    )
    .expect("decode json patch");
    assert_eq!(
        json_patch,
        ConfigPatch::OrchestratorSubagentMode(OrchestratorSubagentMode::Disabled)
    );

    // 3. Enforce `ForceSharedPrefill` from runtime default_mode (keeps wave on parent even when compact is fast).
    let ws_dir = tempfile::tempdir().expect("create workspace tempdir");
    let parent_backend = CrossWaveTrackingBackend::new(TEST_PARENT_MODEL_ID, Some(512));
    let compact_backend =
        CrossWaveTrackingBackend::new(TEST_SMALL_MODEL_ID, Some(MEASURED_WARMUP_PREFILL_TOKENS));
    compact_backend.set_measured_throughput(Some((900.0, 180.0)));
    let (_ctx, spawn_tool) = setup_parent_and_compact_spawn_tool(
        ws_dir.path(),
        "run_l194b_force_shared",
        &parent_backend,
        &compact_backend,
        reparsed.model_tiers.orchestrator_subagent_mode,
    );

    let forced_out = spawn_tool
        .execute(&serde_json::json!({
            "wait": true,
            "timeout_ms": 5000,
            "tasks": [
                { "prompt": "Search crates for tiers", "role": "explore_a", "max_steps": 2 },
                { "prompt": "Read Cargo.toml", "role": "explore_b", "max_steps": 2 }
            ]
        }))
        .await
        .expect("force_shared_prefill wave succeeds");
    assert_eq!(forced_out["status"], "completed");
    assert_eq!(forced_out["model_tier"], TEST_PARENT_MODEL_ID);
    assert_eq!(forced_out["routing_reason"], "swap_not_worth_it");
    assert_eq!(parent_backend.snapshot_metrics().1, 2);
    assert_eq!(compact_backend.snapshot_metrics().1, 0);
}
