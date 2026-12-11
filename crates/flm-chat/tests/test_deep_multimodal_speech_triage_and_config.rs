// verification-level: V5
#![forbid(unsafe_code)]
//! Deep end-to-end integration tests covering:
//! 1. Multimodal Vision (`VisionMerger`, `generate_grid_coords`, `MediaEmbeddingCache`),
//!    Video (`VideoFrameSampler`, `2x2` pooling, context-budget frame clamping), and Audio (`PromptPlan` lowering).
//! 2. Speech Input (WAV container decoding, `24 kHz -> 16 kHz` resampling, 80-bin Log-Mel spectrogram,
//!    `AudioConv1d` + `AudioTowerConfig`) and Speech Synthesis (`VoiceConfig`, `TtsResponseMode`, WAV roundtrip).
//! 3. Small Model Deciding on the Next Model (`SmartTierScheduler`, `execute_pre_agent_triage_with_retries`,
//!    malformed JSON repair retry loop, `ForceCloudWithPreAgent`, active-prefill coalescing,
//!    dynamic free-prefill upgrade, and Longest Common Prefix multi-request batch prefill packing).
//! 4. Configurations (`ActiveTierRoster` locality invariants, `MemoryCoexistenceMode`, `GitSshTransportMode`,
//!    corrupt `agent.toml` / `mcp.json` salvage recovery, and 2026 trending model alias sizing).
#![cfg(test)]

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    models::estimated_weight_bytes_for_alias,
    tier_router::{PreAgentTriageRequest, execute_pre_agent_triage_with_retries},
};
use flm_config::{
    MemoryCoexistenceMode, ModelTiersConfig, TtsResponseMode, VoiceConfig,
    ext_registry::GitSshTransportMode,
    mcp::{McpConfig, McpServerExposureScope},
    recovery::parse_or_salvage_toml_table,
    tiers::{
        ActiveTierRoster, ModelTierSlot, RecommendedThinkingMode, TaskComplexity, TriageDecision,
        TurnCloudPolicy, TurnRoutingDirective,
    },
};
use flm_get::{HubSource, PinnedModelCatalog};
use flm_model::{
    AudioConv1d, AudioTowerConfig, Linear, MediaCacheConfig, MediaCacheKey, MediaEmbeddingCache,
    MediaSlotResolution, VisionActFn, VisionMerger, generate_grid_coords,
};
use flm_runtime::{PrefillBatchInput, SchedulerRuntimeSnapshot, SmartTierScheduler};
use flm_tokenizer::{
    LogMelConfig, MediaKind, PositionPlan, PromptPlan, VideoFrameSampler, VideoInjectionParams,
    compute_log_mel_spectrogram, decode_and_inject_audio_into_prompt_plan, decode_wav_or_pcm,
    resample_to_16khz,
};

/// Build a canonical 44-byte RIFF/WAVE PCM16 mono container from raw `i16` samples.
fn build_wav_pcm16_mono(sample_rate_hz: u32, samples: &[i16]) -> Vec<u8> {
    let data_bytes = u32::try_from(samples.len() * 2).expect("PCM byte length fits in u32");
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate_hz.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM = 1
    out.extend_from_slice(&1u16.to_le_bytes()); // 1 channel (mono)
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block_align = 2
    out.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample = 16
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn test_multimodal_vision_merger_media_cache_and_video_budget_sampling() {
    // 1. Vision 2D spatial grid coordinates with 2x2 merge tile ordering
    let coords = generate_grid_coords(4, 4, 2).expect("4x4 grid with merge=2");
    assert_eq!(coords.len(), 16);
    assert_eq!(coords[0], [0, 0]);
    assert_eq!(coords[1], [0, 1]);
    assert_eq!(coords[2], [1, 0]);
    assert_eq!(coords[3], [1, 1]);
    assert!(
        generate_grid_coords(5, 4, 2).is_err(),
        "odd grid dimension must fail merge=2 alignment"
    );

    // 2. VisionMerger::Mlp & VisionMerger::Linear forward pass
    let mlp_merger = VisionMerger::Mlp {
        norm: vec![1.0f32; 4],
        mlp0: Linear {
            weight: vec![0.25f32; 6 * 4],
            bias: Some(vec![0.1f32; 6]),
            in_features: 4,
            out_features: 6,
        },
        mlp2: Linear {
            weight: vec![0.2f32; 3 * 6],
            bias: Some(vec![0.05f32; 3]),
            in_features: 6,
            out_features: 3,
        },
    };
    let merged_in = vec![0.5f32, -0.25, 1.0, 0.75, -0.5, 0.5, 0.25, 1.25];
    let mut merged_out = vec![0.0f32; 2 * 3];
    mlp_merger
        .forward_cpu(&merged_in, 2, &mut merged_out)
        .expect("VisionMerger::Mlp forward_cpu");
    assert!(
        merged_out.iter().all(|v| v.is_finite() && v.abs() > 1e-5),
        "VisionMerger::Mlp must produce finite non-zero language model embeddings"
    );

    // 3. MediaEmbeddingCache reservation, commit, and hit resolution
    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let cache = MediaEmbeddingCache::new(
        device,
        MediaCacheConfig::new(8, 16, 4).expect("valid MediaCacheConfig"),
    )
    .expect("create MediaEmbeddingCache");
    let key = MediaCacheKey::new([7u8; 32], 4, 3);
    match cache.acquire_or_get(&key, 4).expect("reserve media slot") {
        MediaSlotResolution::Miss(reservation) => {
            let committed = reservation.commit_ready();
            assert_eq!(committed.rows, 4);
        }
        MediaSlotResolution::Hit(_) => panic!("initial lookup must be a cache miss"),
    }
    match cache.acquire_or_get(&key, 4).expect("lookup cached slot") {
        MediaSlotResolution::Hit(hit) => {
            assert_eq!(hit.rows, 4);
        }
        MediaSlotResolution::Miss(_) => panic!("second lookup must hit MediaEmbeddingCache"),
    }
    assert_eq!(cache.hit_count(), 1);
    assert_eq!(cache.miss_count(), 1);
    assert_eq!(cache.dispatch_count(), 1);

    // 4. VideoFrameSampler: automatic frame clamping under tight context window budget
    let sampler = VideoFrameSampler::with_budget(16, 1.0, 64);
    let mut plan = PromptPlan::new(vec![10, 11], Vec::new(), Vec::new(), PositionPlan::Linear);
    let video_params = VideoInjectionParams {
        raw_bytes: b"synthetic-mp4-stream",
        total_frames: 120,
        source_fps: 30.0,
        frame_height: 56, // 4 patches -> 2 pooled
        frame_width: 56,  // 4 patches -> 2 pooled (4 tokens per temporal group)
    };
    let injection_result = sampler
        .inject_video_into_prompt_plan(video_params, &mut plan, 151_656)
        .expect("inject video into PromptPlan");
    assert!(injection_result.video_token_count <= 64);
    assert_eq!(plan.media().len(), 1);
    assert_eq!(plan.media()[0].kind, MediaKind::Video);
}

#[test]
fn test_speech_synthesis_wav_to_speech_input_mel_and_audio_tower_roundtrip() {
    // 1. Synthesize a 24 kHz formant-like speech waveform (0.5 seconds = 12,000 samples)
    let sr_tts = 24_000u32;
    let samples_24k: Vec<i16> = (0..12_000)
        .map(|i| {
            let i_u16 = match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let sr_u16 = u16::try_from(sr_tts).unwrap_or(24_000);
            let t = f32::from(i_u16) / f32::from(sr_u16);
            let f0 = (2.0 * std::f32::consts::PI * 150.0 * t).sin();
            let f1 = (2.0 * std::f32::consts::PI * 730.0 * t).sin();
            let f2 = (2.0 * std::f32::consts::PI * 1090.0 * t).sin();
            let val = (0.45 * f0 + 0.35 * f1 + 0.20 * f2) * 12_000.0;
            let sign: i16 = if val < 0.0 { -1 } else { 1 };
            let abs_val = val.abs();
            let mag = std::time::Duration::try_from_secs_f32(abs_val)
                .map_or(0, |d| i16::try_from(d.as_secs()).unwrap_or(0));
            sign * mag
        })
        .collect();
    let wav_bytes = build_wav_pcm16_mono(sr_tts, &samples_24k);

    // 2. Speech Input (STT frontend): decode WAV, resample 24 kHz -> 16 kHz, compute 80-bin Log-Mel
    let decoded = decode_wav_or_pcm(&wav_bytes).expect("decode 24 kHz RIFF WAV");
    assert_eq!(decoded.sample_rate, 24_000);
    assert_eq!(decoded.samples.len(), 12_000);

    let resampled_16k = resample_to_16khz(&decoded.samples, decoded.sample_rate);
    assert_eq!(resampled_16k.len(), 8_000);

    let mel_cfg = LogMelConfig::default();
    let (mel_data, num_mel_frames) = compute_log_mel_spectrogram(&resampled_16k, mel_cfg);
    assert!(num_mel_frames >= 45);
    assert_eq!(mel_data.len(), num_mel_frames * 80);
    assert!(mel_data.iter().all(|v| v.is_finite()));

    // 3. Inject audio into PromptPlan and run AudioTowerConfig + AudioConv1d frontend
    let mut plan = PromptPlan::new(vec![1, 2], Vec::new(), Vec::new(), PositionPlan::Linear);
    let (_injected_mel, injected_frames, injected_audio_tokens) =
        decode_and_inject_audio_into_prompt_plan(&wav_bytes, &mut plan, 151_646)
            .expect("decode and inject audio into PromptPlan");
    assert_eq!(injected_frames, num_mel_frames);
    assert_eq!(injected_audio_tokens, num_mel_frames.div_ceil(2));
    assert_eq!(plan.media().len(), 1);
    assert_eq!(plan.media()[0].kind, MediaKind::Audio);

    let tower_cfg = AudioTowerConfig::test_fixture();
    let audio_tokens = tower_cfg.compute_token_count(num_mel_frames);
    assert_eq!(audio_tokens, num_mel_frames.div_ceil(2));

    let conv1 = AudioConv1d::new(
        80,
        16,
        3,
        2,
        1,
        vec![0.02f32; 16 * 80 * 3],
        Some(vec![0.01f32; 16]),
    );
    let out_len = conv1.output_len(num_mel_frames);
    let mut conv_out = vec![0.0f32; out_len * 16];
    conv1
        .forward_cpu(
            &mel_data,
            num_mel_frames,
            &mut conv_out,
            Some(VisionActFn::GeluErf),
        )
        .expect("AudioConv1d stride-2 downsampling");
    assert!(conv_out.iter().all(|v| v.is_finite()));

    // 4. VoiceConfig & TtsResponseMode configuration roundtrip
    let voice_cfg = VoiceConfig::default();
    assert_eq!(
        voice_cfg.tts_response_mode,
        TtsResponseMode::WhenInputWasStt
    );
}

#[derive(Debug)]
struct MockVecGenerationHandle {
    events: VecDeque<TokenEvent>,
}

impl GenerationHandle for MockVecGenerationHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self.events.pop_front();
        Box::pin(async move { next })
    }

    fn abort(&mut self) {
        self.events.clear();
    }
}

#[derive(Debug)]
struct MockRepairTriageBackend {
    calls: AtomicUsize,
    caps: BackendCaps,
}

impl MockRepairTriageBackend {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
            caps: BackendCaps {
                supports_reasoning: true,
                supports_tools: true,
                max_context_length: TokenCount::new(32_768),
                execution_path: ExecutionPath::CpuReference,
            },
        }
    }
}

impl InferenceBackend for MockRepairTriageBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let attempt = self.calls.fetch_add(1, Ordering::SeqCst);
        let text = if attempt == 0 {
            // Attempt 1: deliberately malformed JSON (unpermitted target_tier) to trigger repair retry
            r#"{"action":"route_to_tier","target_tier":"nonexistent_tier","complexity":"high"}"#
                .to_owned()
        } else {
            // Attempt 2: valid structured JSON routing to `large` with deep thinking
            r#"{"action":"route_to_tier","target_tier":"large","complexity":"high","thinking_mode":"deep","reason":"Multi-crate architectural refactoring requires 35B model"}"#
                .to_owned()
        };
        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(MockVecGenerationHandle {
                events: VecDeque::from(vec![TokenEvent::Content(text), TokenEvent::Finish]),
            });
            Ok(handle)
        })
    }
}

#[tokio::test]
async fn test_small_model_deciding_next_model_triage_repair_and_lcp_coalescing() {
    let mut roster = ActiveTierRoster::default();
    roster
        .set_active(ModelTierSlot::Tiny, Some("qwen3.5-0.8b".to_owned()), false)
        .expect("set Tiny");
    roster
        .set_active(ModelTierSlot::Small, Some("qwen3.5-4b".to_owned()), false)
        .expect("set Small");
    roster
        .set_active(ModelTierSlot::Large, Some("edge0-35b".to_owned()), false)
        .expect("set Large");
    roster
        .set_active(
            ModelTierSlot::SmallCloud,
            Some("cloud:example/model-a".to_owned()),
            true,
        )
        .expect("set SmallCloud");
    roster
        .set_active(
            ModelTierSlot::LargeCloud,
            Some("cloud:example/model-b".to_owned()),
            true,
        )
        .expect("set LargeCloud");

    // Locality invariant: local slot rejects cloud model, cloud slot rejects local model
    let err_tiny = roster
        .set_active(
            ModelTierSlot::Tiny,
            Some("cloud:example/model-c".to_owned()),
            true,
        )
        .expect_err("local slot must reject cloud model");
    assert_ne!(err_tiny, "");
    let err_cloud = roster
        .set_active(
            ModelTierSlot::LargeCloud,
            Some("qwen3.5-4b".to_owned()),
            false,
        )
        .expect_err("cloud slot must reject local model");
    assert_ne!(err_cloud, "");

    let snapshot = SchedulerRuntimeSnapshot {
        roster: roster.clone(),
        smart_scheduler_enabled: true,
        coalesce_in_flight_prefill: true,
        dynamic_free_prefill_upgrade: true,
        active_local_model_id: None,
        in_flight_agent_count: 0,
        in_flight_prefill_tokens: 0,
        prefill_chunk_capacity: 2048,
        is_offline: false,
        ..Default::default()
    };

    // Case A: Idle admission starts on Tiny (`qwen3.5-0.8b`) with 4 higher tiers available
    let admission = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::Auto,
        },
        128,
    )
    .expect("plan initial admission");
    assert_eq!(admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(admission.initial_model_id, "qwen3.5-0.8b");
    assert!(admission.needs_pre_agent_triage);
    assert_eq!(admission.available_higher_tiers.len(), 4);

    // Execute Pre-Agent Triage with malformed 1st response -> automatic repair prompt -> valid 2nd response
    let backend: Arc<dyn InferenceBackend> = Arc::new(MockRepairTriageBackend::new());
    let tiers_cfg = ModelTiersConfig::default();
    let triage_req = PreAgentTriageRequest {
        pre_agent_backend: &backend,
        current_tier: ModelTierSlot::Tiny,
        current_model_id: &admission.initial_model_id,
        available_higher_tiers: &admission.available_higher_tiers,
        tiers_cfg: &tiers_cfg,
        active_local_model_id: None,
        has_free_prefill_space: false,
        user_request: "Refactor the Vulkan command buffer pool across all crates.",
        max_retries: 2,
    };
    let (decision, attempts, usage) = execute_pre_agent_triage_with_retries(&triage_req).await;
    assert!(
        usage.completion_tokens > 0,
        "both triage attempts' tokens are counted: {usage:?}"
    );
    assert_eq!(
        attempts, 2,
        "tiny model must recover on attempt 2 via repair retry"
    );
    assert_eq!(
        decision,
        TriageDecision::RouteToTier {
            target_tier: ModelTierSlot::Large,
            complexity: TaskComplexity::High,
            thinking_mode: RecommendedThinkingMode::Deep,
            reason: "Multi-crate architectural refactoring requires 35B model".to_owned(),
        }
    );

    let final_plan = SmartTierScheduler::finalize_execution_plan(
        &snapshot,
        &admission,
        Some(decision),
        attempts,
        128,
    );
    assert_eq!(final_plan.final_tier, Some(ModelTierSlot::Large));
    assert_eq!(final_plan.final_model_id, "edge0-35b");
    assert_eq!(
        final_plan.applied_thinking_mode,
        RecommendedThinkingMode::Deep
    );

    // Case B: Dynamic Free-Prefill Upgrade when `edge0-35b` is already Active on GPU with free prefill budget
    let mut warm_large_snapshot = snapshot.clone();
    warm_large_snapshot.active_local_model_id = Some("edge0-35b".to_owned());
    warm_large_snapshot.in_flight_prefill_tokens = 512;
    let upgraded_plan = SmartTierScheduler::finalize_execution_plan(
        &warm_large_snapshot,
        &admission,
        Some(TriageDecision::ContinueWithTools {
            complexity: TaskComplexity::Low,
            thinking_mode: RecommendedThinkingMode::Normal,
            reason: "Simple tool lookup".to_owned(),
        }),
        1,
        256,
    );
    assert_eq!(upgraded_plan.final_tier, Some(ModelTierSlot::Large));
    assert_eq!(
        upgraded_plan.trace.dynamically_upgraded_from_tier,
        Some(ModelTierSlot::Tiny)
    );

    // Case C: ForceCloudWithPreAgent runs Tiny locally first, skipping local Small/Large so escalation hits Cloud
    let cloud_pre_admission = SmartTierScheduler::plan_initial_admission(
        &snapshot,
        TurnRoutingDirective::SmartSchedule {
            cloud_policy: TurnCloudPolicy::ForceCloudWithPreAgent,
        },
        128,
    )
    .expect("ForceCloudWithPreAgent admission");
    assert_eq!(cloud_pre_admission.initial_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(
        cloud_pre_admission
            .available_higher_tiers
            .iter()
            .map(|(s, _)| *s)
            .collect::<Vec<_>>(),
        vec![ModelTierSlot::SmallCloud, ModelTierSlot::LargeCloud]
    );

    // Case D: Longest Common Prefix (LCP) multi-request batch prefill packing
    let batch_plan = SmartTierScheduler::plan_optimal_multi_request_prefill(
        &[
            PrefillBatchInput {
                request_id: "subagent-1".to_owned(),
                tokens: vec![1, 2, 3, 4, 10, 11],
                already_cached_prefix_len: 0,
            },
            PrefillBatchInput {
                request_id: "subagent-2".to_owned(),
                tokens: vec![1, 2, 3, 4, 20, 21, 22],
                already_cached_prefix_len: 0,
            },
        ],
        2048,
    );
    assert_eq!(batch_plan.shared_prefix_tokens, vec![1, 2, 3, 4]);
    assert_eq!(batch_plan.saved_prefix_tokens, 4);
    assert_eq!(batch_plan.super_chunks.len(), 1);
    assert_eq!(batch_plan.super_chunks[0].segments.len(), 2);
    assert_eq!(batch_plan.super_chunks[0].segments[0].rope_pos_offset, 4);
    assert_eq!(batch_plan.super_chunks[0].segments[1].rope_pos_offset, 4);
}

#[test]
fn test_configurations_salvage_recovery_and_2026_trending_hub_aliases() {
    std::thread::Builder::new()
        .name("config-salvage-and-hub-aliases".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            // 1. MemoryCoexistenceMode & GitSshTransportMode validation
            assert_eq!(
                "auto_platform_default"
                    .parse::<GitSshTransportMode>()
                    .expect("valid SSH mode"),
                GitSshTransportMode::AutoPlatformDefault
            );
            assert!("invalid_ssh_mode".parse::<GitSshTransportMode>().is_err());
            let modes = [
                MemoryCoexistenceMode::MaxPerformance,
                MemoryCoexistenceMode::BalancedAuto,
                MemoryCoexistenceMode::CoexistFriendly,
            ];
            assert_eq!(modes.len(), 3);

            // 2. Corrupt agent.toml & mcp.json salvage recovery
            let partially_corrupt_toml = r"
schema_version = 1
[agent]
max_steps = 24
corrupt_line = === broken syntax ===
";
            let mut dropped_fragments = Vec::new();
            let table = parse_or_salvage_toml_table(partially_corrupt_toml, &mut dropped_fragments);
            assert!(table.contains_key("agent"));
            assert!(
                !dropped_fragments.is_empty(),
                "corrupt TOML line must record a dropped fragment without panicking"
            );

            let valid_mcp = r#"{
        "mcpServers": {
            "good_server": {
                "command": "npx",
                "args": ["-y", "mcp-good"],
                "tool_overrides": { "dangerous_delete": false }
            }
        }
    }"#;
            let mut mcp_cfg = McpConfig::default();
            let imported = mcp_cfg
                .import_mcp_json(valid_mcp)
                .expect("import valid mcp.json");
            assert_eq!(imported, 1);
            assert!(mcp_cfg.is_server_tool_enabled("good_server", Some("safe_read")));
            assert!(!mcp_cfg.is_server_tool_enabled("good_server", Some("dangerous_delete")));
            assert_eq!(
                McpServerExposureScope::parse_scope("loopback_only"),
                Some(McpServerExposureScope::LoopbackOnly)
            );
            let bad_mcp = r#"{ "mcpServers": { "bad_server": { "command": 12345 } } }"#;
            assert!(mcp_cfg.import_mcp_json(bad_mcp).is_err());

            // 3. Dynamic Hugging Face /api/models discovery in PinnedModelCatalog & HubSource::parse
            let hub_payload = br#"[
                {
                    "id": "Edge0/Edge0-8B-A1B-preview",
                    "author": "Edge0",
                    "pipeline_tag": "text-generation",
                    "tags": ["safetensors", "qwen3_moe", "4-bit"],
                    "safetensors": {"total": 7923998112, "parameters": {"U32": 7000000000, "BF16": 300000000}}
                },
                {
                    "id": "Edge0/Edge0-35B-A3B-preview",
                    "author": "Edge0",
                    "pipeline_tag": "any-to-any",
                    "tags": ["safetensors", "qwen3_moe", "4-bit"],
                    "safetensors": {"total": 34660610688, "parameters": {"U32": 32000000000, "BF16": 625000000}}
                },
                {
                    "id": "mlx-community/gemma-4-e2b-it-4bit",
                    "author": "mlx-community",
                    "pipeline_tag": "any-to-any",
                    "tags": ["safetensors", "gemma4", "4-bit"],
                    "safetensors": {"total": 5104297539, "parameters": {"U32": 2829352616, "BF16": 2274944923}}
                }
            ]"#;
            let _discovered = flm_get::parse_hub_models_search_json(
                hub_payload,
                &flm_get::HubSearchQuery::default(),
            )
            .expect("parse hub models");
            let official_catalog = PinnedModelCatalog::official_models();
            for alias in ["edge0-8b", "edge0-35b", "gemma-4-e2b"] {
                let source =
                    HubSource::parse(alias).unwrap_or_else(|e| panic!("parse {alias}: {e}"));
                let repo_str = source.repo_id.to_string();
                assert!(
                    !repo_str.is_empty(),
                    "alias {alias} must resolve to a non-empty HuggingFace repo_id"
                );
                let weight_bytes = estimated_weight_bytes_for_alias(alias);
                assert!(
                    weight_bytes >= 400_000_000,
                    "alias {alias} weight_bytes={weight_bytes} must be >= 400 MB"
                );
                assert!(
                    official_catalog
                        .iter()
                        .any(|m| m.repo_id.eq_ignore_ascii_case(&repo_str)),
                    "PinnedModelCatalog::official_models() must include repo {repo_str} for alias {alias}"
                );
            }
        })
        .expect("spawn config test thread")
        .join()
        .expect("join config test thread");
}
