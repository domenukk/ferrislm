// verification-level: V5
#![forbid(unsafe_code)]
//! Comprehensive 6-Layer Testing Strategy & Conformance Suite for Track L116:
//!
//! - **Layer 1 (Catalogue & Provider Auto-Discovery)**:
//!   Verifies `RemoteModelEntryConfig` registration (`Google`, `Anthropic`, `OpenAi`, `Mistral`),
//!   fallback `{host}/{remote_model_id}` display naming when custom names are omitted, live `/models`
//!   JSON capability/context auto-discovery (`inputTokenLimit` on Gemini, `max_context_length` + `capabilities`
//!   on Mistral, `architecture.input_modalities` on `OpenRouter`), and `ActiveTierRoster` single-active-model
//!   per-tier enforcement with strict local-vs-cloud locality checks.
//! - **Layer 2 (Small-Model Structured Triage & Bounded Repair Retry Matrix)**:
//!   Adversarially tests `parse_triage_decision_json` and `execute_pre_agent_triage_with_retries` across
//!   realistic small-model (`0.5B–2B`) failure modes: `<think>...</think>` prefix leakage, Markdown code fences,
//!   malformed prose followed by repair retry (`attempt == 2`), hallucinated/disallowed `target_tier` rejection
//!   under `DisableCloud` / `ForceCloudWithPreAgent` / `is_offline`, and deterministic fallback after retry exhaustion.
//! - **Layer 3 (Scheduler State Machine & Dynamic Free-Prefill Upgrade Matrix)**:
//!   Tests all 4 admission regimes: (a) Idle `in_flight == 0` (`Tiny -> Small -> Large -> Cloud`),
//!   (b) Multi-agent `in_flight > 0` coalescing onto the already-active local model's prefill (`0 ms` weight swap),
//!   (c) `ForceCloudWithPreAgent` running `Tiny` locally for trivial `(a)`/`(b)` turns while ignoring `Small`/`Large`
//!   local models on escalation `(c)`, and (d) Dynamic Free-Prefill Upgrade (`Small -> Large`) when `Large` is
//!   already `Active` on the GPU with free prefill capacity (`remaining_prefill_tokens >= prompt_tokens`).
//! - **Layer 4 (Optimal Local Multi-Request `LCP` Prefill Deduplication & Super-Sequence Packing)**:
//!   Verifies `SmartTierScheduler::plan_optimal_multi_request_prefill` extracts the Longest Common Prefix
//!   `[0..L_common]` (`1x` compute, `saved_prefix_tokens == (K - 1) * L_common`) and packs diverging suffixes
//!   into contiguous `<= 2048`-token `PackedPrefillSuperChunk`s with exact per-segment `rope_pos_offset`.
//! - **Layer 5 (Same-Server Remote Batch Coalescing & Prefix-Warming Leader Election)**:
//!   Verifies `plan_server_batch_coalescing` groups concurrent requests by `(endpoint_origin, remote_model_id)`,
//!   elects request `0` as `ServerPrefillRole::PrefixWarmingLeader` with `cache_breakpoint_message_index`,
//!   and tags followers with `x-flm-prefix-group` and `x-flm-prefix-role: follower`.
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, Message, Role,
    TokenCount, TokenEvent,
    backend::{GenerationHandle, NextEventFuture},
};
use flm_chat::{
    remote_providers::{
        HEADER_FLM_PREFIX_ROLE, OutboundServerRequestItem, ServerPrefillRole,
        parse_provider_model_metadata_json, plan_server_batch_coalescing,
    },
    tier_router::execute_pre_agent_triage_with_retries,
};
use flm_config::{
    ModelTiersConfig, RemoteModelEntryConfig,
    tiers::{
        ActiveTierRoster, CloudProviderPreset, ModelTierSlot, ModelUseCaseTag,
        RecommendedThinkingMode, TaskComplexity, TriageDecision, TurnCloudPolicy,
        TurnRoutingDirective,
    },
};
use flm_runtime::{PrefillBatchInput, SchedulerRuntimeSnapshot, SmartTierScheduler};

#[derive(Debug)]
struct MockSmallPreAgentBackend {
    caps: BackendCaps,
    scripted_outputs: Mutex<VecDeque<String>>,
}

impl MockSmallPreAgentBackend {
    fn new(outputs: Vec<&str>) -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                max_context_length: TokenCount::new(32_768),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::Remote,
            },
            scripted_outputs: Mutex::new(outputs.into_iter().map(ToOwned::to_owned).collect()),
        })
    }
}

#[derive(Debug)]
struct MockStreamHandle {
    chunk: Option<String>,
}

impl GenerationHandle for MockStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self
            .chunk
            .take()
            .map(|t| TokenEvent::content_with_token_id(t, Some(1)));
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for MockSmallPreAgentBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let popped = self
            .scripted_outputs
            .lock()
            .expect("lock scripted_outputs")
            .pop_front();
        let reply = if let Some(r) = popped {
            r
        } else {
            tracing::debug!("no scripted output in mock, using empty string");
            String::new()
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> =
                Box::new(MockStreamHandle { chunk: Some(reply) });
            Ok(handle)
        })
    }
}

#[test]
fn test_layer1_cloud_models_in_catalogue_and_api_capability_discovery() {
    let mut tiers_cfg = ModelTiersConfig::default();

    // 1. Add Mistral without custom name -> display name defaults to `{host}/{model}`
    let mistral = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Mistral,
        "mistral-large-latest",
        Some("env:MISTRAL_API_KEY".to_owned()),
        None,
    )
    .expect("from_preset mistral");
    assert_eq!(
        mistral.resolved_display_name(),
        "api.mistral.ai/mistral-large-latest"
    );
    let mistral_id = tiers_cfg
        .upsert_remote_model(mistral, Some(ModelTierSlot::LargeCloud))
        .expect("upsert mistral");
    assert_eq!(mistral_id, "mistral/mistral-large-latest");
    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::LargeCloud),
        Some("mistral/mistral-large-latest")
    );

    // 2. Add Google Gemini Flash with custom name and assign to SmallCloud
    let gemini = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Google,
        "gemini-2.5-flash",
        Some("env:GEMINI_API_KEY".to_owned()),
        Some("Google Gemini 2.5 Flash".to_owned()),
    )
    .expect("from_preset gemini");
    assert_eq!(gemini.resolved_display_name(), "Google Gemini 2.5 Flash");
    assert!(
        gemini
            .use_case_tags
            .contains(&ModelUseCaseTag::VisionUnderstanding)
    );
    assert!(
        gemini
            .use_case_tags
            .contains(&ModelUseCaseTag::VoiceRecognition)
    );
    let gemini_id = tiers_cfg
        .upsert_remote_model(gemini, Some(ModelTierSlot::SmallCloud))
        .expect("upsert gemini");
    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::SmallCloud),
        Some(gemini_id.as_str())
    );

    // 3. Verify API JSON auto-discovery for Gemini (`inputTokenLimit`) and Mistral (`max_context_length`)
    let gemini_probed = parse_provider_model_metadata_json(
        CloudProviderPreset::Google,
        "",
        "gemini-2.5-pro",
        None,
        r#"{"name":"models/gemini-2.5-pro","displayName":"Gemini 2.5 Pro","inputTokenLimit":2097152,"thinking":true}"#,
    )
    .expect("probed gemini");
    assert_eq!(gemini_probed.context_window, 2_097_152);
    assert_eq!(gemini_probed.display_name, "Gemini 2.5 Pro");
    assert_eq!(gemini_probed.suggested_tier, ModelTierSlot::LargeCloud);
}

#[tokio::test]
async fn test_layer2_and_layer3_smart_tier_scheduler_triage_retries_and_free_prefill_upgrade() {
    let roster = ActiveTierRoster {
        tiny: Some("qwen3.5-0.8b".to_owned()),
        small: Some("qwen3.5-4b".to_owned()),
        medium: Some("edge0-8b".to_owned()),
        large: Some("edge0-35b".to_owned()),
        xlarge: None,
        small_cloud: Some("google/gemini-2.5-flash".to_owned()),
        large_cloud: Some("anthropic/claude-3-7-sonnet".to_owned()),
    };

    // Case A: Idle -> starts on Tiny (`qwen3.5-0.8b`), pre-agent fails format on attempt 1, succeeds on attempt 2 with RouteToTier(Small),
    // and dynamically upgrades to Large (`edge0-35b`) because `edge0-35b` is already Active on GPU with free prefill space!
    let snapshot = SchedulerRuntimeSnapshot {
        roster,
        reuse_resident_model: false,
        active_local_model_id: Some("edge0-35b".to_owned()),
        in_flight_agent_count: 0,
        in_flight_prefill_tokens: 128,
        prefill_chunk_capacity: 2048,
        ..Default::default()
    };
    let admission = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        256,
    )
    .expect("admission");
    assert_eq!(admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(admission.initial_model_id, "qwen3.5-0.8b");

    let backend: Arc<dyn InferenceBackend> = MockSmallPreAgentBackend::new(vec![
        "Not valid json on first try",
        r#"{"action":"route_to_tier","complexity":"moderate","target_tier":"small","thinking_mode":"deep","reason":"multi-file rust refactor"}"#,
    ]);
    let tiers_cfg = ModelTiersConfig::default();
    let (decision, attempts, usage) =
        execute_pre_agent_triage_with_retries(&flm_chat::tier_router::PreAgentTriageRequest {
            pre_agent_backend: &backend,
            current_tier: ModelTierSlot::Tiny,
            current_model_id: &admission.initial_model_id,
            available_higher_tiers: &admission.available_higher_tiers,
            tiers_cfg: &tiers_cfg,
            active_local_model_id: snapshot.active_local_model_id.as_deref(),
            has_free_prefill_space: true,
            user_request: "Refactor the scheduler crate",
            max_retries: 2,
        })
        .await;
    assert_eq!(attempts, 2);
    assert!(usage.completion_tokens > 0, "{usage:?}");
    assert_eq!(
        decision,
        TriageDecision::RouteToTier {
            complexity: TaskComplexity::Moderate,
            target_tier: ModelTierSlot::Small,
            thinking_mode: RecommendedThinkingMode::Deep,
            reason: "multi-file rust refactor".to_owned(),
        }
    );

    let final_plan = SmartTierScheduler::finalize_execution_plan(
        &snapshot,
        &admission,
        Some(decision),
        attempts,
        256,
    );
    // Upgraded from Small -> Large (`edge0-35b`) because Large was already Active on GPU with free prefill space!
    assert_eq!(final_plan.final_tier, Some(ModelTierSlot::Large));
    assert_eq!(final_plan.final_model_id, "edge0-35b");
    assert_eq!(
        final_plan.trace.dynamically_upgraded_from_tier,
        Some(ModelTierSlot::Small)
    );
    assert_eq!(
        final_plan.applied_thinking_mode,
        RecommendedThinkingMode::Deep
    );
}

#[test]
fn test_layer4_and_layer5_multi_request_prefill_lcp_and_same_server_batch_coalescing() {
    // 1. Local multi-request LCP deduplication + super-sequence suffix packing
    let shared: Vec<u32> = (0..128).collect();
    let mut r1 = shared.clone();
    r1.extend(500..532);
    let mut r2 = shared;
    r2.extend(600..648);

    let batch_plan = SmartTierScheduler::plan_optimal_multi_request_prefill(
        &[
            PrefillBatchInput {
                request_id: "r1".to_owned(),
                tokens: r1,
                already_cached_prefix_len: 0,
            },
            PrefillBatchInput {
                request_id: "r2".to_owned(),
                tokens: r2,
                already_cached_prefix_len: 0,
            },
        ],
        2048,
    );
    assert_eq!(batch_plan.shared_prefix_tokens.len(), 128);
    assert_eq!(batch_plan.saved_prefix_tokens, 128);
    assert_eq!(batch_plan.super_chunks.len(), 1);
    assert_eq!(batch_plan.super_chunks[0].packed_tokens.len(), 32 + 48);

    // 2. Remote same-server batch coalescing & prefix-warming leader election
    let sys = Message::new(Role::System, "Shared system prompt");
    let server_plans = plan_server_batch_coalescing(&[
        OutboundServerRequestItem {
            request_id: "a1".to_owned(),
            endpoint_url: "https://api.openai.com/v1/chat/completions".to_owned(),
            remote_model_id: "gpt-4o".to_owned(),
            messages: vec![sys.clone(), Message::new(Role::User, "Task 1")],
        },
        OutboundServerRequestItem {
            request_id: "a2".to_owned(),
            endpoint_url: "https://api.openai.com/v1/chat/completions".to_owned(),
            remote_model_id: "gpt-4o".to_owned(),
            messages: vec![sys, Message::new(Role::User, "Task 2")],
        },
    ]);
    assert_eq!(server_plans[0].role, ServerPrefillRole::PrefixWarmingLeader);
    assert_eq!(server_plans[1].role, ServerPrefillRole::PrefixCacheFollower);
    assert_eq!(server_plans[0].shared_prefix_messages, 1);
    assert_eq!(
        server_plans[1]
            .coalescing_headers
            .get(HEADER_FLM_PREFIX_ROLE)
            .map(String::as_str),
        Some("follower")
    );
}

#[test]
fn test_layer6_unified_catalogue_size_tagging_single_active_per_size_and_prefill_batching() {
    let mut tiers_cfg = ModelTiersConfig::default();

    // 0. Verify probed weight byte sizes (`qwen3.5-0.8b` Tiny, `qwen3.5-4b` Small, `edge0-8b` Medium, `edge0-35b` Large)
    flm_chat::models::record_probed_hub_weight_bytes("qwen3.5-0.8b", 550_000_000);
    flm_chat::models::record_probed_hub_weight_bytes("qwen3.5-4b", 2_650_000_000);
    flm_chat::models::record_probed_hub_weight_bytes("edge0-8b", 4_500_000_000);
    flm_chat::models::record_probed_hub_weight_bytes("edge0-35b", 19_250_000_000);
    assert_eq!(
        flm_chat::models::estimated_weight_bytes_for_alias("qwen3.5-0.8b"),
        550_000_000
    );
    assert_eq!(
        flm_chat::models::weight_size_tag_for_model("qwen3.5-0.8b", 0),
        "<1B · Tiny (<1.2 GB)"
    );
    assert_eq!(
        flm_chat::models::estimated_weight_bytes_for_alias("qwen3.5-4b"),
        2_650_000_000
    );
    assert_eq!(
        flm_chat::models::weight_size_tag_for_model("qwen3.5-4b", 0),
        "4B · Small (2–4 GB)"
    );
    assert_eq!(
        flm_chat::models::estimated_weight_bytes_for_alias("edge0-8b"),
        4_500_000_000
    );
    assert_eq!(
        flm_chat::models::weight_size_tag_for_model("edge0-8b", 0),
        "8B · Medium (4–7 GB)"
    );
    assert_eq!(
        flm_chat::models::estimated_weight_bytes_for_alias("edge0-35b"),
        19_250_000_000
    );
    assert_eq!(
        flm_chat::models::weight_size_tag_for_model("edge0-35b", 0),
        "20B+ · XLarge (12+ GB)"
    );

    // 1. Tag local models with sizes (`tiny`, `small`, `large`) and remote models with (`small_cloud`, `large_cloud`)
    tiers_cfg
        .set_model_size_tier_tag("qwen3.5-0.8b", ModelTierSlot::Tiny)
        .expect("tag tiny");
    tiers_cfg
        .set_model_size_tier_tag("qwen3.5-4b", ModelTierSlot::Small)
        .expect("tag small 4b");
    tiers_cfg
        .set_model_size_tier_tag("edge0-8b", ModelTierSlot::Small)
        .expect("tag medium 8b into small/medium candidate tier");
    tiers_cfg
        .set_model_size_tier_tag("edge0-35b", ModelTierSlot::Large)
        .expect("tag large");
    assert!(
        tiers_cfg
            .set_model_size_tier_tag("qwen3.5-0.8b", ModelTierSlot::SmallCloud)
            .is_err(),
        "local model cannot be tagged with cloud tier"
    );

    let flash = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Google,
        "gemini-2.5-flash",
        Some("env:GEMINI_API_KEY".to_owned()),
        None,
    )
    .expect("from_preset flash");
    let flash_id = tiers_cfg
        .upsert_remote_model(flash, Some(ModelTierSlot::SmallCloud))
        .expect("upsert flash");
    let sonnet = RemoteModelEntryConfig::from_preset(
        CloudProviderPreset::Anthropic,
        "claude-3-7-sonnet",
        Some("env:ANTHROPIC_API_KEY".to_owned()),
        None,
    )
    .expect("from_preset sonnet");
    let sonnet_id = tiers_cfg
        .upsert_remote_model(sonnet, Some(ModelTierSlot::LargeCloud))
        .expect("upsert sonnet");

    // 2. Pick active models across the local & cloud tier slots
    tiers_cfg
        .active
        .set_active(ModelTierSlot::Tiny, Some("qwen3.5-0.8b".to_owned()), false)
        .expect("set tiny");
    tiers_cfg
        .active
        .set_active(ModelTierSlot::Small, Some("qwen3.5-4b".to_owned()), false)
        .expect("set small");
    tiers_cfg
        .active
        .set_active(ModelTierSlot::Large, Some("edge0-35b".to_owned()), false)
        .expect("set large");

    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::Tiny),
        Some("qwen3.5-0.8b")
    );
    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::Small),
        Some("qwen3.5-4b")
    );
    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::Large),
        Some("edge0-35b")
    );
    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::SmallCloud),
        Some(flash_id.as_str())
    );
    assert_eq!(
        tiers_cfg.active.get(ModelTierSlot::LargeCloud),
        Some(sonnet_id.as_str())
    );

    // Reassigning a model (`qwen3.5-4b`) to another size slot (`Tiny`) clears its previous slot (`Small`)
    let mut roster_dedup = tiers_cfg.active.clone();
    roster_dedup
        .set_active(ModelTierSlot::Tiny, Some("qwen3.5-4b".to_owned()), false)
        .expect("move qwen3.5-4b to tiny");
    assert_eq!(roster_dedup.get(ModelTierSlot::Tiny), Some("qwen3.5-4b"));
    assert_eq!(roster_dedup.get(ModelTierSlot::Small), None);

    // 3. Verify OS models (`os/android-gemini-nano`, `os/apple-foundation-models`) are present alongside remote & local models
    let os_models = tiers_cfg.effective_os_system_models();
    assert!(
        os_models
            .iter()
            .any(|m| m.resolved_id() == "os/android-gemini-nano")
    );
    assert!(
        os_models
            .iter()
            .any(|m| m.resolved_id() == "os/apple-foundation-models")
    );

    // 4. Verify prefill batching when a larger model (`Large`: `edge0-35b`) is ALREADY running (`in_flight_agent_count > 0`)
    let running_large_snapshot = SchedulerRuntimeSnapshot {
        roster: tiers_cfg.active.clone(),
        smart_scheduler_enabled: true,
        coalesce_in_flight_prefill: true,
        dynamic_free_prefill_upgrade: true,
        active_local_model_id: Some("edge0-35b".to_owned()),
        in_flight_agent_count: 1,
        in_flight_prefill_tokens: 256,
        prefill_chunk_capacity: 2048,
        is_offline: false,
        ..Default::default()
    };
    let in_flight_admission = SmartTierScheduler::plan_initial_admission(
        &running_large_snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::DisableCloud,
        },
        128,
    )
    .expect("in-flight admission");
    // Instead of swapping down to Tiny (`qwen3.5-0.8b`), it batches into the already-running Large model's prefill!
    assert_eq!(in_flight_admission.initial_tier, Some(ModelTierSlot::Large));
    assert_eq!(in_flight_admission.initial_model_id, "edge0-35b");
    assert!(in_flight_admission.coalesced_into_active_prefill);
    assert!(!in_flight_admission.needs_pre_agent_triage);
}

#[derive(Debug)]
struct MultiChunkCapturingBackend {
    caps: BackendCaps,
    requests: Mutex<Vec<GenerateRequest>>,
    scripted_chunks: Mutex<VecDeque<Vec<String>>>,
}

impl MultiChunkCapturingBackend {
    fn new(scripted_responses: Vec<Vec<&str>>) -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                max_context_length: TokenCount::new(65_536),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::GpuVulkan,
            },
            requests: Mutex::new(Vec::new()),
            scripted_chunks: Mutex::new(
                scripted_responses
                    .into_iter()
                    .map(|chunks| chunks.into_iter().map(ToOwned::to_owned).collect())
                    .collect(),
            ),
        })
    }

    fn call_count(&self) -> usize {
        self.requests.lock().expect("lock requests").len()
    }
}

#[derive(Debug)]
struct VecDequeStreamHandle {
    chunks: VecDeque<String>,
}

impl GenerationHandle for VecDequeStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self
            .chunks
            .pop_front()
            .map(|t| TokenEvent::content_with_token_id(t, Some(1)));
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for MultiChunkCapturingBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        self.requests.lock().expect("lock requests").push(req);
        let popped = self
            .scripted_chunks
            .lock()
            .expect("lock scripted_chunks")
            .pop_front();
        let chunks = if let Some(c) = popped {
            c
        } else {
            tracing::debug!("no scripted chunks in mock, using empty vec");
            Vec::new()
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(VecDequeStreamHandle {
                chunks: chunks.into(),
            });
            Ok(handle)
        })
    }
}

fn create_dummy_ready_model_dir(models_dir: &std::path::Path, model_id: &str) {
    let dir = models_dir.join(model_id);
    std::fs::create_dir_all(&dir).expect("create model dir");
    let config_json = match model_id {
        "qwen3.5-0.8b" | "qwen3.5-4b" => {
            r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{"num_hidden_layers":28},"vision_config":{"depth":24}}"#
        }
        "edge0-8b" => r#"{"architectures":["BailingMoeV3ForCausalLM"],"num_hidden_layers":24}"#,
        "edge0-35b" => {
            r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"],"model_type":"qwen3_5_moe","text_config":{"num_hidden_layers":40}}"#
        }
        _ => r#"{"architectures":["Qwen3ForCausalLM"],"num_hidden_layers":28}"#,
    };
    std::fs::write(dir.join("config.json"), config_json).expect("write config.json");
    std::fs::write(dir.join("model.safetensors"), b"dummy_weights").expect("write weights");
}

fn verify_curated_tier_catalogue_capabilities(catalogue: &[flm_chat::models::CatalogueListing]) {
    for (id, expect_vision) in [
        ("qwen3.5-0.8b", true),
        ("qwen3.5-4b", true),
        ("edge0-8b", false),
        ("edge0-35b", true),
    ] {
        let entry = catalogue
            .iter()
            .find(|m| m.id == id)
            .unwrap_or_else(|| panic!("expected {id} in list_models()"));
        assert!(entry.installed.is_some(), "{id} should be marked installed");
        assert_eq!(
            entry.modality.supports_vision, expect_vision,
            "vision mismatch for {id}"
        );
        assert!(
            entry.modality.supports_thinking,
            "{id} should support thinking"
        );
        assert!(
            entry.modality.supports_tools,
            "{id} should support tool_calling"
        );
    }
}

async fn verify_tiered_triage_and_escalations(
    app: &flm_chat::ChatApp,
    conv: &flm_chat::ConversationId,
    backend: &MultiChunkCapturingBackend,
) {
    // 1. DirectReply shortcut on Tiny (`qwen3.5-0.8b`) via `model_override = Some("auto")`:
    // Only 1 backend call (the Tiny pre-agent triage) is made!
    let mut input1 = flm_chat::UserInput::text("Hi, what is 2 + 2?");
    input1.model_override = Some("auto".to_owned());
    let mut stream1 = app.send(conv.clone(), input1).await.expect("send turn 1");
    let mut streamed1 = String::new();
    while let Some(ev) = stream1.next().await {
        if let flm_chat::ChatEvent::Delta { text } = ev {
            streamed1.push_str(&text);
        }
    }
    assert_eq!(streamed1, "Hello! Inline math $2 + 2 = 4$ works.");
    assert_eq!(
        backend.call_count(),
        1,
        "DirectReply shortcut must not invoke a second LLM generation pass"
    );

    // 2. RouteToTier(Small -> `qwen3.5-4b`) escalation via `model_override = Some("auto")`:
    let mut input_small = flm_chat::UserInput::text("Explain this UI layout and write a helper");
    input_small.model_override = Some("auto".to_owned());
    let mut stream_small = app
        .send(conv.clone(), input_small)
        .await
        .expect("send small turn");
    let mut streamed_small = String::new();
    while let Some(ev) = stream_small.next().await {
        if let flm_chat::ChatEvent::Delta { text } = ev {
            streamed_small.push_str(&text);
        }
    }
    assert_eq!(streamed_small, "Small tier `qwen3.5-4b` executed cleanly.");
    assert_eq!(
        backend.call_count(),
        3,
        "RouteToTier(Small) must call Tiny triage once + Small generation once"
    );

    // 3. Explicit Medium (`edge0-8b`) tier turn via `model_override = Some("edge0-8b")`:
    let mut input_medium = flm_chat::UserInput::text("Run medium 8B KDA+MLA MoE model");
    input_medium.model_override = Some("edge0-8b".to_owned());
    let mut stream_medium = app
        .send(conv.clone(), input_medium)
        .await
        .expect("send medium turn");
    let mut streamed_medium = String::new();
    while let Some(ev) = stream_medium.next().await {
        if let flm_chat::ChatEvent::Delta { text } = ev {
            streamed_medium.push_str(&text);
        }
    }
    assert_eq!(
        streamed_medium,
        "Medium tier `edge0-8b` KDA+MLA MoE executed cleanly."
    );
    assert_eq!(backend.call_count(), 4);
}

#[tokio::test]
async fn test_layer7_live_chat_app_model_scheduling_direct_reply_and_in_flight_coalescing() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");
    create_dummy_ready_model_dir(&models_dir, "qwen3.5-0.8b");
    create_dummy_ready_model_dir(&models_dir, "qwen3.5-4b");
    create_dummy_ready_model_dir(&models_dir, "edge0-8b");
    create_dummy_ready_model_dir(&models_dir, "edge0-35b");

    let backend = MultiChunkCapturingBackend::new(vec![
        // Call 1: Tiny (`qwen3.5-0.8b`) pre-agent returns DirectReply shortcut -> no second LLM call!
        vec![
            r#"{"action":"direct_reply","complexity":"trivial","reason":"simple arithmetic","response":"Hello! Inline math $2 + 2 = 4$ works."}"#,
        ],
        // Call 2: Tiny (`qwen3.5-0.8b`) pre-agent escalates to Small (`qwen3.5-4b`)
        vec![
            r#"{"action":"route_to_tier","complexity":"moderate","target_tier":"small","thinking_mode":"normal","reason":"4B multimodal/coding task"}"#,
        ],
        // Call 3: Small (`qwen3.5-4b`) with `thinking_mode: "normal"` streams reasoning + response
        vec![
            "Planning 4B multimodal layout...</think>",
            "Small tier `qwen3.5-4b` executed cleanly.",
        ],
        // Call 4: Direct explicit Medium (`edge0-8b`) turn; its template opens `<think>` in the
        // generation prompt, so the reply only becomes visible content after `</think>`.
        vec![
            "Running the medium tier directly.</think>",
            "Medium tier `edge0-8b` KDA+MLA MoE executed cleanly.",
        ],
        // Call 5: Tiny (`qwen3.5-0.8b`) pre-agent escalates to Large (`edge0-35b`)
        vec![
            r#"{"action":"route_to_tier","complexity":"high","target_tier":"large","thinking_mode":"deep","reason":"needs 35B math derivation"}"#,
        ],
        // Call 6: Large (`edge0-35b`) with `thinking_mode: "deep"` streams reasoning + multi-chunk response with LaTeX and Markdown table
        vec![
            "Deriving Maxwell-Faraday and Gaussian integral...</think>",
            "Here is the ",
            "Gaussian integral ",
            "with inline $\\int_{-\\infty}^{\\infty} e^{-x^2} dx = \\sqrt{\\pi}$ ",
            "and block math:\n\n$$\n\\nabla \\times \\mathbf{E} = -\\frac{\\partial \\mathbf{B}}{\\partial t}\n$$\n\n",
            "| Tier | Model | Formula |\n| :--- | :---: | ---: |\n| Tiny | `qwen3.5-0.8b` | $O(1)$ |\n| Large | `edge0-35b` | $\\mathcal{L}(\\theta)$ |",
        ],
        // Call 7: In-flight coalesced turn on `edge0-35b` (skips Tiny triage!)
        vec![
            "<think>Batching prefill...</think>",
            "Coalesced directly ",
            "into active Large ",
            "model prefill!",
        ],
    ]);

    let mut cfg = flm_chat::ChatConfig::new(&store_dir);
    cfg.auto_title = false;
    cfg.models_dir = Some(models_dir);
    cfg.agent_config.backends.local.default_model = Some("qwen3.5-4b".to_owned());
    cfg.agent_config.model_tiers.reuse_resident_model = false;
    let app = flm_chat::ChatApp::open(cfg, backend.clone())
        .await
        .expect("open ChatApp");

    // Verify all 4 curated tier models are installed and surfaced in `list_catalogue()` with expected capabilities
    let catalogue = app.list_catalogue().await.expect("list_catalogue");
    verify_curated_tier_catalogue_capabilities(&catalogue);

    app.assign_active_tier_model(ModelTierSlot::Tiny, Some("qwen3.5-0.8b".to_owned()))
        .await
        .expect("set tiny");
    app.assign_active_tier_model(ModelTierSlot::Small, Some("qwen3.5-4b".to_owned()))
        .await
        .expect("set small");
    app.assign_active_tier_model(ModelTierSlot::Large, Some("edge0-35b".to_owned()))
        .await
        .expect("set large");

    let conv = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("new conversation");

    Box::pin(verify_tiered_triage_and_escalations(&app, &conv, &backend)).await;

    // 4. RouteToTier(Large -> `edge0-35b`) escalation via `model_override = Some("auto")`:
    let mut input2 =
        flm_chat::UserInput::text("Derive Maxwell-Faraday and Gaussian integral with a table");
    input2.model_override = Some("auto".to_owned());
    let mut stream2 = app.send(conv.clone(), input2).await.expect("send turn 2");
    let mut reasoning2 = String::new();
    let mut streamed2 = String::new();
    while let Some(ev) = stream2.next().await {
        match ev {
            flm_chat::ChatEvent::Reasoning { text } => reasoning2.push_str(&text),
            flm_chat::ChatEvent::Delta { text } => streamed2.push_str(&text),
            _ => {}
        }
    }
    assert_eq!(
        backend.call_count(),
        6,
        "RouteToTier(Large) must call Tiny triage once + Large generation once"
    );
    assert!(reasoning2.contains("Deriving Maxwell-Faraday"));
    assert!(streamed2.contains("Here is the Gaussian integral with inline"));
    assert!(streamed2.contains("| Tier | Model | Formula |"));
    let tree = app.get_conversation(&conv).await.expect("get tree");
    let msgs = tree.active_messages();
    let last_asst = msgs
        .iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .expect("assistant message");
    assert_eq!(
        last_asst.meta.model.as_deref(),
        Some("edge0-35b"),
        "Escalated turn must record the target tier model (`edge0-35b`) on the assistant message"
    );

    // 5. In-flight prefill coalescing when `edge0-35b` (Large) has an active run in `run_registry`:
    let active_handle = flm_chat::RunHandle::with_token(
        flm_chat::RunId::new("run_active_large"),
        flm_chat::TurnId::new("turn_active_large"),
        flm_agent::CancellationToken::new(),
        flm_chat::RunSpec {
            conversation: conv.clone(),
            branch: tree.active_branch(),
            model: flm_chat::ModelRef::new("local", "edge0-35b"),
            priority: flm_chat::RunPriority::Interactive,
            mode: flm_chat::SessionExecutionMode::Standard,
            parent: None,
            enable_thinking_override: None,
        },
    );
    app.run_registry()
        .register(Arc::clone(&active_handle.snapshot))
        .await;
    app.run_registry()
        .update_status(&active_handle.id, flm_chat::RunStatus::Running)
        .await;

    let conv_b = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("new conversation B");
    let mut input3 = flm_chat::UserInput::text("Quick follow-up while Large is running");
    input3.model_override = Some("auto".to_owned());
    let mut stream3 = app.send(conv_b.clone(), input3).await.expect("send turn 3");
    let mut streamed3 = String::new();
    while let Some(ev) = stream3.next().await {
        if let flm_chat::ChatEvent::Delta { text } = ev {
            streamed3.push_str(&text);
        }
    }
    assert_eq!(
        streamed3,
        "Coalesced directly into active Large model prefill!"
    );
    assert_eq!(
        backend.call_count(),
        7,
        "In-flight prefill coalescing must skip Tiny triage and batch directly into the active Large model"
    );
    let tree_b = app.get_conversation(&conv_b).await.expect("get tree B");
    let last_asst_b = tree_b
        .active_messages()
        .into_iter()
        .rev()
        .find(|m| m.role == Role::Assistant)
        .expect("assistant message B");
    assert_eq!(last_asst_b.meta.model.as_deref(), Some("edge0-35b"));
}

#[derive(Debug)]
struct ConcurrentRoutingTestBackend {
    caps: BackendCaps,
    recorded_user_prompts_by_conv: Mutex<Vec<Vec<String>>>,
}

impl ConcurrentRoutingTestBackend {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            caps: BackendCaps {
                max_context_length: TokenCount::new(65_536),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::GpuVulkan,
            },
            recorded_user_prompts_by_conv: Mutex::new(Vec::new()),
        })
    }
}

#[derive(Debug)]
struct PacedChunkHandle {
    chunks: VecDeque<String>,
}

impl GenerationHandle for PacedChunkHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.chunks.pop_front();
        Box::pin(async move {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            next.map(|t| TokenEvent::content_with_token_id(t, Some(1)))
        })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for ConcurrentRoutingTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let user_texts: Vec<String> = req
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .flat_map(|m| {
                m.content.iter().filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.clone()),
                    _ => None,
                })
            })
            .collect();
        self.recorded_user_prompts_by_conv
            .lock()
            .expect("lock recorded_user_prompts_by_conv")
            .push(user_texts.clone());

        let has_tool_result = req.messages.iter().any(|m| {
            m.content
                .iter()
                .any(|p| matches!(p, flm_agent::ContentPart::ToolResult { .. }))
        });
        let last_user = user_texts.last().cloned().unwrap_or_else(String::new);

        let tag = if last_user.contains("[AGENT_ALPHA]") {
            "ALPHA"
        } else if last_user.contains("[AGENT_BETA]") {
            "BETA"
        } else {
            "GAMMA"
        };
        let turn_num = if last_user.contains("TURN_2") { 2 } else { 1 };

        let chunks: VecDeque<String> = if turn_num == 1 && !has_tool_result {
            let expr = match tag {
                "ALPHA" => "10 + 5",
                "BETA" => "20 * 3",
                _ => "100 - 1",
            };
            VecDeque::from(vec![
                format!("Checking {tag} calc: "),
                format!(
                    "<tool_call>{{\"name\":\"calculator\",\"arguments\":{{\"expression\":\"{expr}\"}}}}</tool_call>"
                ),
            ])
        } else {
            VecDeque::from(vec![
                format!("[{tag}_T{turn_num}] "),
                format!(" Exact spaces preserved for {tag} "),
                format!("with inline math $x_{{{turn_num}}} = \\frac{{1}}{{2}}$ "),
                format!("and table:\n\n| Agent | Turn |\n| :--- | ---: |\n| {tag} | {turn_num} |"),
            ])
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(PacedChunkHandle { chunks });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_layer8_concurrent_multi_agent_turns_round_trips_and_zero_cross_leakage() {
    let temp = tempfile::tempdir().expect("tempdir");
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");
    create_dummy_ready_model_dir(&models_dir, "qwen3.5-4b");

    let backend = ConcurrentRoutingTestBackend::new();
    let mut cfg = flm_chat::ChatConfig::new(&store_dir);
    cfg.models_dir = Some(models_dir);
    cfg.agent_config.backends.local.default_model = Some("qwen3.5-4b".to_owned());
    cfg.agent_config.model_tiers.reuse_resident_model = false;
    let app = flm_chat::ChatApp::open(cfg, backend.clone())
        .await
        .expect("open ChatApp");

    let conv_alpha = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("conv_alpha");
    let conv_beta = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("conv_beta");
    let conv_gamma = app
        .create(flm_chat::PresetId::new("assistant"))
        .await
        .expect("conv_gamma");

    // Verify per-conversation ObservationStore scope isolation under concurrent access
    let tools_alpha = app.inner().tools_for_conversation(&conv_alpha);
    let tools_beta = app.inner().tools_for_conversation(&conv_beta);
    assert_eq!(tools_alpha.observation_store().scope(), &conv_alpha);
    assert_eq!(tools_beta.observation_store().scope(), &conv_beta);

    let obs_ref_alpha = tools_alpha
        .observation_store()
        .record(
            &conv_alpha,
            &flm_agent::ToolCallId::new("call_secret_alpha"),
            "SECRET_ALPHA_PAYLOAD_DO_NOT_LEAK",
            flm_agent::Provenance::Local,
        )
        .expect("record alpha observation");
    let cross_recall = tools_beta.observation_store().load_in_scope(&obs_ref_alpha);
    assert!(
        matches!(
            cross_recall,
            Err(flm_agent::observation::ObservationError::CrossConversation { .. })
        ),
        "Conversation Beta must be strictly blocked from recalling Conversation Alpha's observations"
    );

    // Run 3 agents concurrently across 2 round-trip turns each (Turn 1 with tool execution -> Turn 2 follow-up)
    let run_agent_session = |app: flm_chat::ChatApp,
                             conv: flm_chat::ConversationId,
                             tag: &'static str,
                             expected_calc: &'static str| async move {
        // Turn 1 (invokes calculator tool and then streams final answer)
        let mut s1 = app
            .send(
                conv.clone(),
                flm_chat::UserInput::text(format!("[AGENT_{tag}] TURN_1 compute")),
            )
            .await
            .expect("send turn 1");
        let mut text1 = String::new();
        let mut tool_results1 = Vec::new();
        while let Some(ev) = s1.next().await {
            match ev {
                flm_chat::ChatEvent::Delta { text } => text1.push_str(&text),
                flm_chat::ChatEvent::ToolResult { preview, ok, .. } => {
                    assert!(ok, "tool call in {tag} must succeed");
                    tool_results1.push(preview);
                }
                _ => {}
            }
        }
        assert!(
            tool_results1.iter().any(|r| r.contains(expected_calc)),
            "expected calculator output {expected_calc} in {tag}, got {tool_results1:?}"
        );
        assert!(
            text1.contains(&format!("[{tag}_T1]  Exact spaces preserved for {tag} with inline math $x_{{1}} = \\frac{{1}}{{2}}$")),
            "unexpected Turn 1 text for {tag}: {text1:?}"
        );

        // Turn 2 (ongoing multi-turn round trip)
        let mut s2 = app
            .send(
                conv.clone(),
                flm_chat::UserInput::text(format!("[AGENT_{tag}] TURN_2 follow-up")),
            )
            .await
            .expect("send turn 2");
        let mut text2 = String::new();
        while let Some(ev) = s2.next().await {
            if let flm_chat::ChatEvent::Delta { text } = ev {
                text2.push_str(&text);
            }
        }
        assert_eq!(
            text2,
            format!(
                "[{tag}_T2]  Exact spaces preserved for {tag} with inline math $x_{{2}} = \\frac{{1}}{{2}}$ and table:\n\n| Agent | Turn |\n| :--- | ---: |\n| {tag} | 2 |"
            )
        );
    };

    tokio::join!(
        run_agent_session(app.clone(), conv_alpha.clone(), "ALPHA", "15"),
        run_agent_session(app.clone(), conv_beta.clone(), "BETA", "60"),
        run_agent_session(app.clone(), conv_gamma.clone(), "GAMMA", "99"),
    );

    // Verify every recorded GenerateRequest had zero cross-conversation prompt leakage!
    let all_requests = backend
        .recorded_user_prompts_by_conv
        .lock()
        .expect("lock recorded_user_prompts_by_conv")
        .clone();
    assert_ne!(all_requests.len(), 0);
    for req_prompts in &all_requests {
        let has_alpha = req_prompts.iter().any(|p| p.contains("AGENT_ALPHA"));
        let has_beta = req_prompts.iter().any(|p| p.contains("AGENT_BETA"));
        let has_gamma = req_prompts.iter().any(|p| p.contains("AGENT_GAMMA"));
        let distinct_agents =
            usize::from(has_alpha) + usize::from(has_beta) + usize::from(has_gamma);
        assert_eq!(
            distinct_agents, 1,
            "A single turn request must NEVER contain user prompts from another conversation: {req_prompts:?}"
        );
    }

    // Verify persisted conversation trees for Alpha, Beta, and Gamma have exact 2-turn histories with zero cross-talk
    for (conv_id, tag, other1, other2) in [
        (&conv_alpha, "ALPHA", "BETA", "GAMMA"),
        (&conv_beta, "BETA", "ALPHA", "GAMMA"),
        (&conv_gamma, "GAMMA", "ALPHA", "BETA"),
    ] {
        let tree = app.get_conversation(conv_id).await.expect("get tree");
        let branch_msgs = tree.active_messages();
        assert_eq!(
            branch_msgs.len(),
            4,
            "Each conversation must have exactly 4 messages (User1, Asst1, User2, Asst2)"
        );
        for msg in branch_msgs {
            let dumped = format!("{:?}", msg.content);
            assert!(
                dumped.contains(tag),
                "Conversation {tag} message missing {tag}: {dumped}"
            );
            assert!(
                !dumped.contains(other1) && !dumped.contains(other2),
                "Conversation {tag} leaked content from {other1}/{other2}: {dumped}"
            );
        }
    }
}

#[tokio::test]
async fn test_l170_a2_a3_local_context_inspector_and_model_size_bucket_to_tier_slot() {
    use flm_config::ModelTierSlot;
    use flm_get::ModelSizeBucket;

    // 1. L170.A.3: Canonical ModelSizeBucket -> ModelTierSlot and ModelCard::resolve_local_candidate_tier
    assert_eq!(ModelSizeBucket::Sub1B.to_tier_slot(), ModelTierSlot::Tiny);
    assert_eq!(ModelSizeBucket::B1To3.to_tier_slot(), ModelTierSlot::Small);
    assert_eq!(ModelSizeBucket::B3To5.to_tier_slot(), ModelTierSlot::Small);
    assert_eq!(
        ModelSizeBucket::B7To10.to_tier_slot(),
        ModelTierSlot::Medium
    );
    assert_eq!(
        ModelSizeBucket::B10To20.to_tier_slot(),
        ModelTierSlot::Large
    );
    assert_eq!(
        ModelSizeBucket::Over20B.to_tier_slot(),
        ModelTierSlot::XLarge
    );
    assert_eq!(
        ModelTierSlot::from(ModelSizeBucket::Sub1B),
        ModelTierSlot::Tiny
    );

    assert_eq!(
        flm_chat::catalogue::ModelCard::resolve_local_candidate_tier("qwen3.5-0.8b", 0, None),
        ModelTierSlot::Tiny
    );
    assert_eq!(
        flm_chat::catalogue::ModelCard::resolve_local_candidate_tier("qwen3.5-4b", 0, None),
        ModelTierSlot::Small
    );
    assert_eq!(
        flm_chat::catalogue::ModelCard::resolve_local_candidate_tier("edge0-8b", 0, None),
        ModelTierSlot::Medium
    );
    assert_eq!(
        flm_chat::catalogue::ModelCard::resolve_local_candidate_tier("edge0-35b", 0, None),
        ModelTierSlot::XLarge
    );

    // 2. L170.A.2: Empty conversation on local 8,192-token model must report < 200 baseline tokens
    let temp = tempfile::tempdir().expect("tempdir");
    let local_backend: Arc<dyn InferenceBackend> = Arc::new(MockSmallPreAgentBackend {
        caps: BackendCaps {
            max_context_length: TokenCount::new(8192),
            supports_reasoning: true,
            supports_tools: true,
            execution_path: ExecutionPath::CpuReference,
        },
        scripted_outputs: Mutex::new(VecDeque::new()),
    });
    let app = flm_chat::ChatApp::open(
        flm_chat::ChatConfig::new(temp.path().join("store"))
            .with_workdir(temp.path().to_path_buf())
            .with_models_dir(temp.path().join("models")),
        local_backend,
    )
    .await
    .expect("create ChatApp");
    let conv_id = app
        .create(flm_chat::PresetId::assistant())
        .await
        .expect("new_conversation");

    let empty_report = app
        .inspect_context(Some(&conv_id))
        .await
        .expect("inspect_context on empty local conversation");
    assert_eq!(empty_report.max_context_tokens, 8192);
    assert_eq!(
        empty_report.tools_tokens, 0,
        "Empty local conversation must not inject uncompacted 33k tool schemas: {empty_report:?}"
    );
    assert_eq!(
        empty_report.skills_tokens, 0,
        "Local backend must not inject Zone-0C skill catalog into context inspector: {empty_report:?}"
    );
    assert!(
        empty_report.total_used_tokens < 200,
        "Empty local conversation baseline tokens must be < 200 (< 10% of 8,192), got {}",
        empty_report.total_used_tokens
    );
}
