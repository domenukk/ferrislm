use std::sync::Arc;

use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExecutionClass,
    ExecutionPlan, ExpertCount, ExpertLayout, GenerationConfig, GqaSpec, HeadCount, HostTier,
    LayerIdx, LayerPlan, MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme,
    ResidencyPolicy, RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec,
    SoftmaxTopKSpec,
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;

use super::*;

fn make_deterministic_quant(in_f: usize, out_f: usize, seed: u64) -> QuantLinear {
    let words = out_f.saturating_mul(in_f.div_euclid(8));
    let mut w_q = Vec::with_capacity(words);
    for idx in 0..words {
        let v = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(idx as u64 + 1);
        w_q.push((v >> 32) as u32);
    }
    let groups = out_f.saturating_mul(in_f.div_euclid(64));
    let scale_val = bytemuck::cast(0x3ca3u16);
    let bias_val = bytemuck::cast(0x0000u16);
    let scales = vec![scale_val; groups];
    let biases = vec![bias_val; groups];
    QuantLinear::new(in_f, out_f, 64, w_q, scales, biases)
}

fn build_tiny_moe_layer(l: usize) -> (LayerPlan, DecoderLayer) {
    const HIDDEN: usize = 64;
    const INTER: usize = 128;
    const HEADS: usize = 1;
    const KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 64;
    const EXPERTS: usize = 8;
    const TOP_K: usize = 2;

    let plan = LayerPlan::new(
        LayerIdx::new(l),
        AttentionKind::Gqa,
        CfgIdx::new(0),
        MlpKind::Moe,
        CfgIdx::new(0),
    );
    let sb = 1000 + (l as u64) * 100;
    let gqa = GqaAttention::new(
        GqaConfig {
            num_heads: HEADS,
            num_kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: 10000.0,
            rope_style: RopeStyle::Neox,
            attn_output_gate: false,
            partial_rotary_factor: 1.0,
        },
        GqaProjections {
            q_proj: make_deterministic_quant(HIDDEN, HEADS * HEAD_DIM, sb + 1),
            k_proj: make_deterministic_quant(HIDDEN, KV_HEADS * HEAD_DIM, sb + 2),
            v_proj: make_deterministic_quant(HIDDEN, KV_HEADS * HEAD_DIM, sb + 3),
            o_proj: make_deterministic_quant(HEADS * HEAD_DIM, HIDDEN, sb + 4),
            q_norm: None,
            k_norm: None,
        },
    );
    let experts: Vec<_> = (0..EXPERTS)
        .map(|e| {
            let es = sb + 10 + (e as u64) * 3;
            ExpertBundle::new(
                e,
                make_deterministic_quant(HIDDEN, INTER, es),
                make_deterministic_quant(HIDDEN, INTER, es + 1),
                make_deterministic_quant(INTER, HIDDEN, es + 2),
            )
        })
        .collect();
    let gate_weight: Vec<f32> = (0..(EXPERTS * HIDDEN))
        .map(|idx| {
            let rem = match u16::try_from((l * 37 + idx * 13) % 100).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 50.0) * 0.01
        })
        .collect();
    let expert_bias: Vec<f32> = (0..EXPERTS)
        .map(|e| {
            let rem = match u16::try_from((e * 7 + l * 3) % 11).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            f32::from(rem) * 0.1
        })
        .collect();
    let mut moe_block = MoeBlock::new(
        gate_weight,
        expert_bias,
        make_deterministic_quant(HIDDEN, INTER, sb + 80),
        make_deterministic_quant(HIDDEN, INTER, sb + 81),
        make_deterministic_quant(INTER, HIDDEN, sb + 82),
        experts,
    )
    .expect("synthetic test MoeBlock dimensions are valid");
    moe_block.top_k = TOP_K;
    moe_block.is_softmax_routing = true;
    (
        plan,
        DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(HIDDEN),
            attention: AttentionModule::Gqa(gqa),
            post_self_attn_layernorm: None,
            post_attention_layernorm: RmsNorm::unity(HIDDEN),
            mlp: MlpModule::Moe(moe_block),
            post_feedforward_layernorm: None,
            prerouter: None,
        },
    )
}

fn build_tiny_moe_model_with_spec(ctx: Arc<dyn gpu_compute::ComputeDevice>) -> Model {
    const HIDDEN: usize = 64;
    const INTER: usize = 128;
    const HEADS: usize = 1;
    const KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 64;
    const VOCAB: usize = 128;
    const LAYERS: usize = 2;
    const EXPERTS: usize = 8;
    const TOP_K: usize = 2;

    let mut plans = Vec::with_capacity(LAYERS);
    let mut layers = Vec::with_capacity(LAYERS);

    for l in 0..LAYERS {
        let (plan, layer) = build_tiny_moe_layer(l);
        plans.push(plan);
        layers.push(layer);
    }
    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: VOCAB,
            hidden_size: HIDDEN,
            num_hidden_layers: LAYERS,
            max_position_embeddings: 8192,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(HEADS),
            kv_heads: HeadCount::new(KV_HEADS),
            head_dim: HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(EXPERTS),
            top_k: ExpertCount::new(TOP_K),
            intermediate: INTER,
            shared: Some(SharedExpertSpec {
                intermediate: INTER,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers: plans.clone(),
        rope: RopeSpec {
            theta: 10000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };
    Model::new(
        ctx,
        ModelConfig::from_spec(&spec),
        plans,
        make_deterministic_quant(HIDDEN, VOCAB, 9001),
        layers,
        RmsNorm::unity(HIDDEN),
        make_deterministic_quant(HIDDEN, VOCAB, 9002),
    )
    .with_spec(spec)
}

fn build_tiny_moe_engine(ctx: Arc<Context>) -> Engine {
    let model = build_tiny_moe_model_with_spec(ctx);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    Engine::new(Arc::new(model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed")
        .with_force_cpu(true)
}

#[test]
fn test_bench_report_execution_plan_and_hit_rate_l39_1_l41_4() {
    let Ok(ctx_raw) = Context::new() else {
        return;
    };
    let engine = build_tiny_moe_engine(Arc::new(ctx_raw));
    let spec = engine.model.config.to_spec();
    let shape = SessionShape::from_memory_config(&flm_config::MemoryConfig::default());
    let base_caps = flm_common::host_capabilities(engine.model.context.as_ref());

    // 1. Class R (ResidentMoe on T3): all 16 experts resident -> hit rate 1.0, 0 misses, 0 streamed bytes
    let plan_r = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T3)
        .expect("derive Class R plan");
    assert_eq!(
        (plan_r.class, plan_r.tier, plan_r.slot_pool_size),
        (ExecutionClass::ResidentMoe, HostTier::T3, 16)
    );

    let prompt = [1u32, 5, 9];
    let metrics_r = run_inference_bench(&engine, &plan_r, &prompt, 4).expect("run Class R bench");
    assert_eq!(
        (
            metrics_r.cache_misses,
            metrics_r.cache_evictions,
            metrics_r.bytes_streamed
        ),
        (0, 0, 0)
    );
    assert!((metrics_r.expert_cache_hit_rate - 1.0).abs() < 1e-9);
    assert!((metrics_r.prerouter_hit_rate - 0.0).abs() < 1e-9);

    let trace_r = metrics_r
        .coactivation_trace
        .expect("coactivation trace (L39.2)");
    assert_eq!(
        (
            trace_r.summary.moe_layers,
            trace_r.summary.top_k,
            trace_r.summary.recorded_tokens
        ),
        (2, 2, 4)
    );
    assert!(trace_r.summary.total_pairs_evaluated > 0);

    // 2. Class S (StreamedMoe on T0): bounded slot pool (4 slots < 16 total experts) -> exercises LRU hits & misses
    let plan_s = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, HostTier::T0)
        .expect("derive Class S plan")
        .with_slot_pool_override(4);
    assert_eq!(
        (plan_s.class, plan_s.tier, plan_s.slot_pool_size),
        (ExecutionClass::StreamedMoe, HostTier::T0, 4)
    );

    let metrics_s = run_inference_bench(&engine, &plan_s, &prompt, 4).expect("run Class S bench");
    assert!(metrics_s.cache_hits + metrics_s.cache_misses > 0);
    let hits_f64 = f64::from(match u32::try_from(metrics_s.cache_hits).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    });
    let total_f64 = f64::from(
        match u32::try_from(metrics_s.cache_hits + metrics_s.cache_misses).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        },
    );
    let expected_h = hits_f64 / total_f64;
    assert!((metrics_s.expert_cache_hit_rate - expected_h).abs() < 1e-9);
}

#[test]
fn test_coactivation_tracker_pairwise_counts_and_adjacency_rate_l39_2() {
    let Ok(ctx_raw) = Context::new() else {
        return;
    };
    let engine = build_tiny_moe_engine(Arc::new(ctx_raw));
    let mut tracker = CoActivationTracker::new(&engine.model);
    tracker.record_layer_routing(0, 0, &[3, 2]);
    tracker.record_layer_routing(0, 1, &[2, 5]);
    tracker.record_layer_routing(1, 0, &[0, 1]);
    tracker.record_layer_routing(1, 1, &[1, 0]);

    let trace = tracker.finalize().expect("finalize coactivation trace");
    assert_eq!(
        (trace.summary.moe_layers, trace.summary.recorded_tokens),
        (2, 2)
    );
    assert_eq!(
        (
            trace.summary.total_pairs_evaluated,
            trace.summary.total_contiguous_pairs
        ),
        (4, 3)
    );
    assert!((trace.summary.mean_contiguous_pair_adjacency_rate - 0.75).abs() < 1e-9);

    let l1_pairs = trace.pairwise_counts.get(&1).expect("layer 1 pairs");
    assert_eq!(l1_pairs.len(), 1);
    let first_pair = l1_pairs.first().expect("first pair");
    assert_eq!(
        (
            first_pair.expert_a,
            first_pair.expert_b,
            first_pair.count,
            first_pair.is_contiguous
        ),
        (0, 1, 2, true)
    );
}

fn write_tiny_moe_expert_store(dir: &Path, model: &Model) -> Arc<flm_stream::ExpertStore> {
    const NIBBLES_PER_WORD: usize = 8;
    const STORE_FILENAME: &str = "l188a_tiny_moe_experts.safetensors";

    let path = dir.join(STORE_FILENAME);
    let config = &model.config;
    let group_size = model.lm_head.group_size.max(1);
    let words_per_row = config.hidden_size.div_euclid(NIBBLES_PER_WORD);
    let groups_per_row = config.hidden_size.div_euclid(group_size);
    let down_words = config.moe_intermediate_size.div_euclid(NIBBLES_PER_WORD);
    let down_groups = config.moe_intermediate_size.div_euclid(group_size);

    let mut declared = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, w_cols, g_cols) in [
            (
                "gate_proj",
                config.moe_intermediate_size,
                words_per_row,
                groups_per_row,
            ),
            (
                "up_proj",
                config.moe_intermediate_size,
                words_per_row,
                groups_per_row,
            ),
            ("down_proj", config.hidden_size, down_words, down_groups),
        ] {
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj}");
            declared.push(
                flm_safetensors::DeclaredTensor::new(
                    format!("{stem}.weight"),
                    flm_common::DType::U32,
                    flm_common::Shape::from([config.num_experts, rows, w_cols]),
                )
                .expect("declare weight"),
            );
            declared.push(
                flm_safetensors::DeclaredTensor::new(
                    format!("{stem}.scales"),
                    flm_common::DType::BF16,
                    flm_common::Shape::from([config.num_experts, rows, g_cols]),
                )
                .expect("declare scales"),
            );
            declared.push(
                flm_safetensors::DeclaredTensor::new(
                    format!("{stem}.biases"),
                    flm_common::DType::BF16,
                    flm_common::Shape::from([config.num_experts, rows, g_cols]),
                )
                .expect("declare biases"),
            );
        }
    }

    let mut writer = flm_safetensors::AtomicFileSafeTensorsWriter::create(
        &path,
        declared,
        std::collections::BTreeMap::new(),
    )
    .expect("create safetensors writer");
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (proj_idx, proj_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let mut w_all = Vec::new();
            let mut s_all = Vec::new();
            let mut b_all = Vec::new();
            for expert in &moe.experts {
                let p = match proj_idx {
                    0 => &expert.gate_proj,
                    1 => &expert.up_proj,
                    _ => &expert.down_proj,
                };
                w_all.extend_from_slice(bytemuck::cast_slice(p.w_q.as_slice()));
                s_all.extend_from_slice(bytemuck::cast_slice(p.scales.as_slice()));
                b_all.extend_from_slice(bytemuck::cast_slice(p.biases.as_slice()));
            }
            let stem = format!("model.layers.{layer_idx}.mlp.experts.{proj_name}");
            writer
                .write_tensor(&format!("{stem}.weight"), &w_all)
                .expect("write weight");
            writer
                .write_tensor(&format!("{stem}.scales"), &s_all)
                .expect("write scales");
            writer
                .write_tensor(&format!("{stem}.biases"), &b_all)
                .expect("write biases");
        }
    }
    writer.finish().expect("finish safetensors");
    Arc::new(flm_stream::ExpertStore::open(&path).expect("open ExpertStore"))
}

fn build_l188a_streamed_engine(
    device: Arc<dyn gpu_compute::ComputeDevice>,
    dir: &Path,
    verify_mode: bool,
) -> (Engine, ExecutionPlan) {
    const STREAMED_SLOTS: usize = 9;
    const NUM_LAYERS: usize = 3;
    const TOP_K: usize = 2;
    const TEST_SEED: u64 = 0x188A_5EED;

    let mut config = build_tiny_moe_model_with_spec(Arc::clone(&device)).config;
    config.num_hidden_layers = NUM_LAYERS;
    config.first_k_dense_replace = 1;
    config.num_experts = 8;
    config.num_experts_per_tok = TOP_K;
    let mut model =
        flm_engine::state_machine::drivers::build_seeded_random_model(device, &config, TEST_SEED);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = 8;
            moe.top_k = TOP_K;
        }
    }
    let store = write_tiny_moe_expert_store(dir, &model);
    model.expert_store = Some(store);

    let mut stream_opts = flm_stream::StreamOptions {
        mode: if verify_mode {
            flm_stream::StreamMode::Verify
        } else {
            flm_stream::StreamMode::Replace
        },
        prefetch_depth: 0,
        io_threads: 1,
        ..flm_stream::StreamOptions::default()
    };
    stream_opts.set_explicit_slots(STREAMED_SLOTS);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::with_stream_options(
        Arc::new(model),
        tokenizer,
        GenerationConfig::default(),
        stream_opts,
    )
    .expect("construct streamed GPU engine");

    let spec = engine.model.config.to_spec();
    let shape = SessionShape::from_memory_config(&flm_config::MemoryConfig::default());
    let caps = flm_common::host_capabilities(engine.model.context.as_ref());
    let plan = ExecutionPlan::derive_for_tier_override(&spec, &caps, &shape, HostTier::T0)
        .expect("derive streamed plan")
        .with_slot_pool_override(STREAMED_SLOTS);
    (engine, plan)
}

fn assert_l188a_exact_lookups_for_device(
    device: Arc<dyn gpu_compute::ComputeDevice>,
    expect_timeline_gate: bool,
    backend_label: &str,
) {
    const STREAMED_SLOTS: usize = 9;
    const DECODE_TOKENS: usize = 5;
    const TOP_K: usize = 2;
    const SHADOW_SENTINEL_HITS: u64 = 777;
    const SHADOW_SENTINEL_MISSES: u64 = 333;
    const SHADOW_SENTINEL_BYTES: u64 = 999_999;
    const PROMPT_TOKENS: [u32; 3] = [1, 5, 9];

    let tmp = tempfile::tempdir().expect("tempdir");
    let (engine, plan) = build_l188a_streamed_engine(device, tmp.path(), true);

    // 1. End-to-end `run_inference_bench`: exact `hits + misses == decode_tokens * moe_layers * top_k`.
    let metrics =
        run_inference_bench(&engine, &plan, &PROMPT_TOKENS, DECODE_TOKENS).expect("run bench");
    let moe_layers = engine
        .model
        .layers
        .iter()
        .filter(|l| matches!(l.mlp, MlpModule::Moe(_)))
        .count();
    let expected_lookups = (DECODE_TOKENS * moe_layers * TOP_K) as u64;
    assert_eq!(
        metrics.cache_hits + metrics.cache_misses,
        expected_lookups,
        "{backend_label}: expected exact {expected_lookups} residency lookups (no 2x inflation), got hits={} misses={}",
        metrics.cache_hits,
        metrics.cache_misses,
    );

    // 2. Direct GPU session + populated shadow `session.residency`: verify timeline_gate expectation,
    //    zero hot-path `clone_from` overwrite, and zero double-counting in both bench aggregators.
    let mut session = engine.create_session().expect("create session");
    let has_timeline_gate = session
        .io_pool
        .as_ref()
        .and_then(|io| io.upload_gate())
        .is_some();
    assert_eq!(
        has_timeline_gate, expect_timeline_gate,
        "{backend_label}: UploadTimelineGate expectation mismatch",
    );
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    let mut tracker = CoActivationTracker::new(&engine.model);
    let mut fallback = flm_stream::ResidencyManager::new(STREAMED_SLOTS);
    flm_engine::prefill(
        &engine.model,
        &PROMPT_TOKENS,
        &mut session,
        None,
        &mut logits,
    )
    .expect("prefill");
    assert!(
        session.coordinator.is_some(),
        "{backend_label}: coordinator must be active"
    );

    let mut shadow = flm_stream::ResidencyManager::new(STREAMED_SLOTS);
    shadow.metrics_mut().cache_hits = SHADOW_SENTINEL_HITS;
    shadow.metrics_mut().cache_misses = SHADOW_SENTINEL_MISSES;
    shadow.metrics_mut().bytes_loaded = SHADOW_SENTINEL_BYTES;
    session.residency = Some(shadow);
    if let Some(coord) = session.coordinator.as_mut() {
        coord.residency_mut().reset_metrics();
    }

    let mut cur_tok = sample_greedy(&logits).expect("greedy sample");
    let mut prev_h = 0u64;
    let mut prev_m = 0u64;
    let mut sum_step_lookups = 0u64;
    for step_idx in 0..DECODE_TOKENS {
        execute_decode_step_with_tracking(
            &engine.model,
            cur_tok,
            &mut session,
            &mut logits,
            step_idx,
            &mut tracker,
            &mut fallback,
        )
        .expect("decode step");
        let (h, m) = sample_step_hits_misses(&plan, &session, &fallback);
        let step_total = h.saturating_sub(prev_h) + m.saturating_sub(prev_m);
        assert_eq!(
            step_total,
            (moe_layers * TOP_K) as u64,
            "{backend_label} step {step_idx}: step hits+misses must equal moe_layers*top_k",
        );
        sum_step_lookups += step_total;
        prev_h = h;
        prev_m = m;
        cur_tok = session
            .last_sampled_token
            .unwrap_or_else(|| sample_greedy(&logits).expect("sample"));
    }
    assert_eq!(sum_step_lookups, expected_lookups);

    let agg = aggregate_residency_stats(&engine, &plan, &session, &fallback);
    assert_eq!(
        agg.hits + agg.misses,
        expected_lookups,
        "{backend_label}: aggregate hits+misses must exclude shadow residency",
    );
    let slot_bytes = session
        .coordinator
        .as_ref()
        .expect("coord")
        .slot_pool()
        .slot_bytes() as u64;
    assert_eq!(
        agg.bytes_streamed,
        agg.misses * slot_bytes,
        "{backend_label}: aggregate bytes_streamed must equal misses * slot_bytes (no 2x inflation)",
    );
    let shadow_after = session
        .residency
        .as_ref()
        .expect("shadow residency retained")
        .metrics();
    assert_eq!(
        (
            shadow_after.cache_hits,
            shadow_after.cache_misses,
            shadow_after.bytes_loaded,
        ),
        (
            SHADOW_SENTINEL_HITS,
            SHADOW_SENTINEL_MISSES,
            SHADOW_SENTINEL_BYTES,
        ),
        "{backend_label}: hot-path decode must never clone_from(coord.residency()) into session.residency",
    );
}

#[test]
fn test_l188a_streamed_residency_exact_lookup_count_vulkan_and_wgpu() {
    let mut tested_backends = 0usize;
    match Context::new() {
        Ok(vk_ctx) => {
            assert_l188a_exact_lookups_for_device(Arc::new(vk_ctx), true, "vulkan");
            tested_backends += 1;
        }
        Err(err) => tracing::warn!(error = %err, "Vulkan unavailable in L188.A bench test"),
    }
    match flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Wgpu) {
        Ok(wgpu_dev) => {
            assert_l188a_exact_lookups_for_device(wgpu_dev, false, "wgpu");
            tested_backends += 1;
        }
        Err(err) => tracing::warn!(error = %err, "wgpu unavailable in L188.A bench test"),
    }
    assert!(
        tested_backends > 0,
        "expected at least one GPU backend (vulkan or wgpu) for L188.A verification",
    );
}

#[test]
fn test_l192c_prefill_warmup_precompiles_multitoken_and_tracks_honest_counts() {
    const LONG_SAMPLE_LEN: usize = 96;
    const SMALL_VOCAB: usize = 128;
    const MULTI_PROMPT: [u32; 6] = [5, 11, 17, 23, 29, 37];
    const SINGLE_PROMPT: [u32; 1] = [9];
    const MEASURED_DECODE_TOKENS: usize = 3;

    // 1. Deterministic warmup planner contracts across resident, streamed, and cold-cache modes.
    let long_prompt: Vec<u32> = (0..LONG_SAMPLE_LEN)
        .map(|i| u32::try_from((i + 2) % SMALL_VOCAB).expect("tok u32"))
        .collect();
    let res_warm =
        prefill_warmup::plan_prefill_warmup_tokens(&long_prompt, SMALL_VOCAB, false, false);
    assert_eq!(res_warm.len(), prefill_warmup::RESIDENT_PREFILL_WARMUP_CAP);
    assert_eq!(res_warm.as_slice(), &long_prompt[..res_warm.len()]);

    let stream_warm =
        prefill_warmup::plan_prefill_warmup_tokens(&long_prompt, SMALL_VOCAB, true, false);
    assert_eq!(
        stream_warm.len(),
        prefill_warmup::STREAMED_PREFILL_WARMUP_CAP
    );
    assert!(stream_warm.iter().all(|&t| t == 1));

    let stream_cold =
        prefill_warmup::plan_prefill_warmup_tokens(&long_prompt, SMALL_VOCAB, true, true);
    assert!(
        stream_cold.is_empty(),
        "--cold-cache streamed bench must skip expert-touching warmup"
    );
    assert_eq!(
        prefill_warmup::plan_prefill_warmup_tokens(&SINGLE_PROMPT, SMALL_VOCAB, false, false),
        SINGLE_PROMPT
    );
    assert_eq!(
        prefill_warmup::plan_prefill_warmup_tokens(&[], SMALL_VOCAB, false, false),
        Vec::<u32>::new()
    );

    let synth_telemetry = prefill_warmup::build_pipeline_compile_telemetry(42, 43, 45, 47, 14);
    assert_eq!(synth_telemetry.cold_pipeline_compiles, 42);
    assert_eq!(synth_telemetry.warm_prefill_compiles, 1);
    assert_eq!(synth_telemetry.warm_decode_compiles, 2);
    assert_eq!(synth_telemetry.warm_pipeline_compiles, 3);
    assert_eq!(synth_telemetry.prefill_warmup_tokens, 14);

    // 2. End-to-end GPU streamed MoE `run_inference_bench_with_cold_cache`: warms M >= 2 prefill
    //    pipelines + 1 decode warmup token, reports cold_pipeline_compiles > 0, and records 0
    //    warm pipeline compiles across BOTH timed prefill and measured decode.
    let vk_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan unavailable in L192.C bench warmup test");
            return;
        }
    };
    let tmp = tempfile::tempdir().expect("tempdir");
    let (engine, plan) = build_l188a_streamed_engine(Arc::new(vk_ctx), tmp.path(), true);
    let phases = DecodePhasePlan {
        warmup: 1,
        measured: MEASURED_DECODE_TOKENS,
        profiled: 0,
    };
    let metrics = run_inference_bench_with_cold_cache(&engine, &plan, &MULTI_PROMPT, phases, false)
        .expect("run streamed bench with multi-token prefill warmup");
    let pc = metrics.decode_insights.pipeline_compiles;
    assert_eq!(pc.prefill_warmup_tokens, MULTI_PROMPT.len());
    assert!(
        pc.cold_pipeline_compiles > 0,
        "GPU bench must report non-zero cold pipeline compiles"
    );
    assert_eq!(
        pc.warm_prefill_compiles, 0,
        "multi-token prefill warmup must leave 0 warm prefill pipeline compiles (got {pc:?})"
    );
    assert_eq!(
        pc.warm_decode_compiles, 0,
        "decode warmup must leave 0 warm decode pipeline compiles (got {pc:?})"
    );
    assert_eq!(
        pc.warm_pipeline_compiles, 0,
        "timed prefill + decode must record 0 warm pipeline compiles (got {pc:?})"
    );
}
