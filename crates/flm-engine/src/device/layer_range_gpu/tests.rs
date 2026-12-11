use std::sync::Arc;

use flm_common::{GenerationConfig, Result};
use flm_model::{
    ModelConfig,
    model::DecoderLayer,
    modules::{linear::QuantLinear, norm::RmsNorm},
};

use super::*;
use crate::{
    Engine,
    device::{
        DevicePlacementPlan, DevicePreference, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, SplitMode, select_compute_device,
    },
    state_machine::drivers::build_seeded_random_model,
};

const TEST_NUM_LAYERS: usize = 4;
const TEST_SPLIT_LAYER: usize = 2;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_SEED: u64 = 0x162F_0001;
const GPU_CPU_PARITY_MAX_ABS_DIFF: f32 = 0.15;

#[test]
fn test_round_clamped_f32_to_i8_exhaustive() -> Result<()> {
    for q in -127_i8..=127_i8 {
        let v = f32::from(q);
        assert_eq!(
            round_clamped_f32_to_i8(v),
            q,
            "exact integer {q} failed round_clamped_f32_to_i8"
        );
    }
    assert_eq!(round_clamped_f32_to_i8(0.0), 0);
    assert_eq!(round_clamped_f32_to_i8(-0.0), 0);
    assert_eq!(round_clamped_f32_to_i8(0.49), 0);
    assert_eq!(round_clamped_f32_to_i8(-0.49), 0);
    assert_eq!(round_clamped_f32_to_i8(0.5), 1);
    assert_eq!(round_clamped_f32_to_i8(-0.5), -1);
    assert_eq!(round_clamped_f32_to_i8(126.6), 127);
    assert_eq!(round_clamped_f32_to_i8(-126.6), -127);
    assert_eq!(round_clamped_f32_to_i8(128.0), 127);
    assert_eq!(round_clamped_f32_to_i8(1.0e6), 127);
    assert_eq!(round_clamped_f32_to_i8(-128.0), -127);
    assert_eq!(round_clamped_f32_to_i8(-1.0e6), -127);
    assert_eq!(round_clamped_f32_to_i8(f32::NAN), 0);
    assert_eq!(round_clamped_f32_to_i8(f32::INFINITY), 0);
    assert_eq!(round_clamped_f32_to_i8(f32::NEG_INFINITY), 0);

    for len in [32_usize, 33, 64, 95] {
        let src: Vec<f32> = (0..len)
            .map(|i| {
                let s = f32::from(u8::try_from(i % 127).unwrap_or(0));
                if i % 2 == 0 { s * 0.05 } else { -s * 0.05 }
            })
            .collect();
        let mut wire = Vec::new();
        ActivationDType::Q8_0.encode(&src, &mut wire);
        assert_eq!(wire.len(), ActivationDType::Q8_0.wire_byte_len(len));
        let mut decoded = vec![0.0_f32; len];
        ActivationDType::Q8_0.decode(&wire, &mut decoded)?;
        for (orig, dec) in src.iter().zip(decoded.iter()) {
            assert!(
                (orig - dec).abs() <= 0.08,
                "Q8_0 roundtrip diff too large: orig={orig}, dec={dec}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_gpu_layer_range_executor_sparse_weights_and_numerical_parity() -> Result<()> {
    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    assert!(
        !gpu_dev.as_any().is::<flm_ops::CpuDevice>(),
        "Vulkan/WebGPU device must be available on test host"
    );

    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = TEST_NUM_LAYERS;
    cfg.layer_group_size = 1;
    cfg.hidden_size = TEST_HIDDEN_SIZE;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.vocab_size = TEST_VOCAB_SIZE;
    cfg.max_position_embeddings = 128;

    let full_gpu_model = Arc::new(build_seeded_random_model(
        Arc::clone(&gpu_dev),
        &cfg,
        TEST_SEED,
    ));
    let full_gpu_weights = full_gpu_model.ensure_graph_weights()?;
    let full_layer_gpu_bytes = full_gpu_weights.active_layer_device_bytes();
    assert!(full_layer_gpu_bytes > 0);

    // Build a sparse worker model for layers 2..4 (layers 0..2 inactive + norm/lm_head masked out)
    let mut sparse_raw = build_seeded_random_model(Arc::clone(&gpu_dev), &cfg, TEST_SEED);
    let plans = sparse_raw.spec().layers.clone();
    for idx in 0..TEST_SPLIT_LAYER {
        if let (Some(slot), Some(plan)) = (sparse_raw.layers.get_mut(idx), plans.get(idx)) {
            *slot = DecoderLayer::inactive_placeholder(plan, &cfg);
        }
    }
    sparse_raw.norm = RmsNorm::empty_placeholder(flm_model::constants::RMS_NORM_EPS_DEFAULT);
    sparse_raw.lm_head =
        QuantLinear::zeros_with_group_size(0, 0, flm_model::constants::QUANT_GROUP_SIZE);
    let sparse_gpu_model = Arc::new(sparse_raw);

    let range0 = LayerRange {
        start: 0,
        end: TEST_SPLIT_LAYER,
        device: 0,
    };
    let range1 = LayerRange {
        start: TEST_SPLIT_LAYER,
        end: TEST_NUM_LAYERS,
        device: 1,
    };
    let dummy_tok: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&full_gpu_model),
        dummy_tok,
        GenerationConfig::default(),
    )?;
    let mut policy = engine.policy;
    policy.quant.kv = flm_common::KvPrecision::F32;

    let gpu_exec0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_gpu_model),
        range0,
        policy.clone(),
    )?);
    let gpu_exec1 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&sparse_gpu_model),
        range1,
        policy.clone(),
    )?);
    assert!(gpu_exec0.is_gpu_enabled());
    assert!(gpu_exec1.is_gpu_enabled());

    let sparse_layer_gpu_bytes = gpu_exec1.active_layer_device_bytes();
    assert!(
        sparse_layer_gpu_bytes > 0 && sparse_layer_gpu_bytes * 100 < full_layer_gpu_bytes * 65,
        "sparse worker GPU layer bytes ({sparse_layer_gpu_bytes}) must be strictly smaller than full model GPU layer bytes ({full_layer_gpu_bytes})"
    );

    let cpu_exec0: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&full_gpu_model), range0, policy.clone())?
            .with_cpu_only(),
    );
    let cpu_exec1: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&sparse_gpu_model), range1, policy)?
            .with_cpu_only(),
    );

    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range0, range1],
        embed_device: 0,
        head_device: 0,
    };
    let gpu_dyn0: Arc<dyn LayerRangeExecutor> = gpu_exec0.clone();
    let gpu_dyn1: Arc<dyn LayerRangeExecutor> = gpu_exec1.clone();
    let mut gpu_pipeline = LayerRangePipeline::new(
        Arc::clone(&full_gpu_model),
        plan.clone(),
        vec![gpu_dyn0, gpu_dyn1],
    )?;
    let full_range = LayerRange {
        start: 0,
        end: TEST_NUM_LAYERS,
        device: 0,
    };
    let gpu_full_exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_gpu_model),
        full_range,
        engine_policy_clone(&gpu_exec0),
    )?);
    let mut gpu_ref_pipeline = LayerRangePipeline::new(
        Arc::clone(&full_gpu_model),
        DevicePlacementPlan {
            split_mode: SplitMode::Layer,
            ranges: vec![full_range],
            embed_device: 0,
            head_device: 0,
        },
        vec![gpu_full_exec],
    )?;
    let mut cpu_pipeline = LayerRangePipeline::new(
        Arc::clone(&full_gpu_model),
        plan,
        vec![cpu_exec0, cpu_exec1],
    )?;

    // 1. Multi-token prefill (batch_tokens = 3)
    let mut gpu_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let mut gpu_ref_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let mut cpu_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    gpu_pipeline.forward(&[2, 5, 9], &mut gpu_logits)?;
    gpu_ref_pipeline.forward(&[2, 5, 9], &mut gpu_ref_logits)?;
    cpu_pipeline.forward(&[2, 5, 9], &mut cpu_logits)?;
    assert_eq!(gpu_exec0.gpu_forwards_total(), 1);
    assert_eq!(gpu_exec1.gpu_forwards_total(), 1);
    for (g, r) in gpu_logits.iter().zip(gpu_ref_logits.iter()) {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "2-stage sparse GPU vs 1-stage GPU prefill must be bit-identical"
        );
    }
    for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(
            (g - c).abs() <= GPU_CPU_PARITY_MAX_ABS_DIFF,
            "GPU vs CPU prefill logit diff {} > {GPU_CPU_PARITY_MAX_ABS_DIFF}",
            (g - c).abs()
        );
    }

    // 2. Single-token decode step (seq_pos = 3)
    gpu_pipeline.forward(&[11], &mut gpu_logits)?;
    gpu_ref_pipeline.forward(&[11], &mut gpu_ref_logits)?;
    cpu_pipeline.forward(&[11], &mut cpu_logits)?;
    assert_eq!(gpu_exec0.gpu_forwards_total(), 2);
    assert_eq!(gpu_exec1.gpu_forwards_total(), 2);
    for (g, r) in gpu_logits.iter().zip(gpu_ref_logits.iter()) {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "2-stage sparse GPU vs 1-stage GPU decode must be bit-identical"
        );
    }
    for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(
            (g - c).abs() <= GPU_CPU_PARITY_MAX_ABS_DIFF,
            "GPU vs CPU decode logit diff {} > {GPU_CPU_PARITY_MAX_ABS_DIFF}",
            (g - c).abs()
        );
    }

    // 3. Speculative batch forward + rollback to seq_pos = 4 + subsequent decode step:
    //    gpu_pipeline runs speculative batch [13, 17, 19] then rolls back to seq_pos = 4,
    //    while gpu_ref_pipeline never runs [13, 17, 19] at all — proving GPU KV rollback
    //    leaves 0-ULP bit-identical state to a pipeline that never speculated!
    let mut gpu_multi = vec![0.0_f32; 3 * TEST_VOCAB_SIZE];
    let mut cpu_multi = vec![0.0_f32; 3 * TEST_VOCAB_SIZE];
    gpu_pipeline.forward_multi_step_logits(&[13, 17, 19], &mut gpu_multi)?;
    cpu_pipeline.forward_multi_step_logits(&[13, 17, 19], &mut cpu_multi)?;
    gpu_pipeline.rollback_to(4)?;
    cpu_pipeline.rollback_to(4)?;
    gpu_pipeline.forward(&[7], &mut gpu_logits)?;
    gpu_ref_pipeline.forward(&[7], &mut gpu_ref_logits)?;
    cpu_pipeline.forward(&[7], &mut cpu_logits)?;
    assert_eq!(gpu_exec0.gpu_forwards_total(), 4);
    assert_eq!(gpu_exec1.gpu_forwards_total(), 4);
    for (g, r) in gpu_logits.iter().zip(gpu_ref_logits.iter()) {
        assert_eq!(
            g.to_bits(),
            r.to_bits(),
            "2-stage sparse GPU vs 1-stage GPU post-rollback must be bit-identical"
        );
    }
    for (g, c) in gpu_logits.iter().zip(cpu_logits.iter()) {
        assert!(
            (g - c).abs() <= GPU_CPU_PARITY_MAX_ABS_DIFF,
            "GPU vs CPU post-rollback logit diff {} > {GPU_CPU_PARITY_MAX_ABS_DIFF}",
            (g - c).abs()
        );
    }

    Ok(())
}

fn engine_policy_clone(exec: &LocalLayerRangeExecutor) -> flm_common::policy::ExecutionPolicy {
    exec.policy().clone()
}

fn hybrid_test_model_config() -> Result<ModelConfig> {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = TEST_NUM_LAYERS;
    cfg.layer_group_size = 2;
    cfg.first_k_dense_replace = 1;
    cfg.hidden_size = TEST_HIDDEN_SIZE;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.vocab_size = TEST_VOCAB_SIZE;
    cfg.max_position_embeddings = 128;
    Ok(cfg)
}

fn f32_kv_policy_for_model(model: &Arc<Model>) -> Result<flm_common::policy::ExecutionPolicy> {
    let dummy_tok: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let engine = Engine::new(Arc::clone(model), dummy_tok, GenerationConfig::default())?;
    let mut policy = engine.policy;
    policy.quant.kv = flm_common::KvPrecision::F32;
    Ok(policy)
}

#[test]
fn test_gpu_and_cpu_hybrid_kda_mla_moe_speculative_rollback_and_prefix_reuse() -> Result<()> {
    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    assert!(
        !gpu_dev.as_any().is::<flm_ops::CpuDevice>(),
        "Vulkan/WebGPU device must be available on test host"
    );
    let cfg = hybrid_test_model_config()?;
    let full_gpu_model = Arc::new(build_seeded_random_model(
        Arc::clone(&gpu_dev),
        &cfg,
        TEST_SEED ^ 0xA5A5,
    ));
    assert!(matches!(
        full_gpu_model.layers.first().map(|l| &l.attention),
        Some(AttentionModule::Kda(_))
    ));
    assert!(matches!(
        full_gpu_model.layers.get(1).map(|l| &l.attention),
        Some(AttentionModule::Mla(_))
    ));

    let mut sparse_raw = build_seeded_random_model(Arc::clone(&gpu_dev), &cfg, TEST_SEED ^ 0xA5A5);
    let plans = sparse_raw.spec().layers.clone();
    for idx in 0..TEST_SPLIT_LAYER {
        if let (Some(slot), Some(plan)) = (sparse_raw.layers.get_mut(idx), plans.get(idx)) {
            *slot = DecoderLayer::inactive_placeholder(plan, &cfg);
        }
    }
    let sparse_gpu_model = Arc::new(sparse_raw);

    let range0 = LayerRange {
        start: 0,
        end: TEST_SPLIT_LAYER,
        device: 0,
    };
    let range1 = LayerRange {
        start: TEST_SPLIT_LAYER,
        end: TEST_NUM_LAYERS,
        device: 1,
    };
    let full_range = LayerRange {
        start: 0,
        end: TEST_NUM_LAYERS,
        device: 0,
    };
    let policy = f32_kv_policy_for_model(&full_gpu_model)?;

    let gpu_exec0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_gpu_model),
        range0,
        policy.clone(),
    )?);
    let gpu_exec1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&sparse_gpu_model),
        range1,
        policy.clone(),
    )?);
    let gpu_ref_exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_gpu_model),
        full_range,
        policy.clone(),
    )?);

    let cpu_exec0: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&full_gpu_model), range0, policy.clone())?
            .with_cpu_only(),
    );
    let cpu_exec1: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&sparse_gpu_model), range1, policy.clone())?
            .with_cpu_only(),
    );
    let cpu_ref_exec: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&full_gpu_model), full_range, policy)?
            .with_cpu_only(),
    );

    let split_plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range0, range1],
        embed_device: 0,
        head_device: 0,
    };
    let single_plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![full_range],
        embed_device: 0,
        head_device: 0,
    };

    let mut gpu_pipe = LayerRangePipeline::new(
        Arc::clone(&full_gpu_model),
        split_plan.clone(),
        vec![gpu_exec0, gpu_exec1],
    )?;
    let mut gpu_ref_pipe = LayerRangePipeline::new(
        Arc::clone(&full_gpu_model),
        single_plan.clone(),
        vec![gpu_ref_exec],
    )?;
    let mut cpu_pipe = LayerRangePipeline::new(
        Arc::clone(&full_gpu_model),
        split_plan,
        vec![cpu_exec0, cpu_exec1],
    )?;
    let mut cpu_ref_pipe =
        LayerRangePipeline::new(Arc::clone(&full_gpu_model), single_plan, vec![cpu_ref_exec])?;

    assert_hybrid_speculative_rollback_and_prefix_reuse(&mut gpu_pipe, &mut gpu_ref_pipe, true)?;
    assert_hybrid_speculative_rollback_and_prefix_reuse(&mut cpu_pipe, &mut cpu_ref_pipe, false)?;
    Ok(())
}

fn assert_hybrid_speculative_rollback_and_prefix_reuse(
    pipe: &mut LayerRangePipeline,
    ref_pipe: &mut LayerRangePipeline,
    is_gpu: bool,
) -> Result<()> {
    let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let mut ref_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    pipe.forward(&[3, 7, 11], &mut logits)?;
    ref_pipe.forward(&[3, 7, 11], &mut ref_logits)?;
    for (a, b) in logits.iter().zip(ref_logits.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "hybrid 2-stage vs 1-stage prefill mismatch"
        );
    }

    // Speculative draft verification with M = 3 (< MLA_CROSSOVER_QUERY_COUNT = 4) and mid-batch rejection:
    let mut step13_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    ref_pipe.forward(&[13], &mut step13_logits)?;
    let greedy_t0 = crate::sampling::sample_greedy(&step13_logits)?;
    let wrong_t1 = (greedy_t0 + 1) % u32::try_from(TEST_VOCAB_SIZE).expect("vocab fits u32");
    let mut spec_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    let spec = pipe.verify_speculative_draft_batch(13, &[greedy_t0, wrong_t1], &mut spec_logits)?;
    assert_eq!(spec.draft_accepted_count, 1);
    assert_eq!(spec.accepted_tokens.len(), 2);
    assert_eq!(spec.committed_seq_pos, 5);
    let committed_bonus = spec.accepted_tokens[1];

    if is_gpu {
        ref_pipe.forward(&[greedy_t0], &mut ref_logits)?;
    } else {
        ref_pipe.rollback_to(3)?;
        ref_pipe.forward(&[13, greedy_t0], &mut ref_logits)?;
    }
    for (a, b) in spec_logits.iter().zip(ref_logits.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "speculative target_logits_out mismatch"
        );
    }
    pipe.forward(&[committed_bonus], &mut logits)?;
    ref_pipe.forward(&[committed_bonus], &mut ref_logits)?;
    for (a, b) in logits.iter().zip(ref_logits.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "post-speculative-rollback decode mismatch"
        );
    }

    // Exercise M = 4 (>= MLA_CROSSOVER_QUERY_COUNT = 4, Expanded MLA path on CPU) with rollback:
    let spec4 = pipe.verify_speculative_draft_batch(17, &[wrong_t1, 23, 29], &mut spec_logits)?;
    assert_eq!(spec4.draft_accepted_count, 0);
    assert_eq!(spec4.committed_seq_pos, 7);
    ref_pipe.forward(&[17], &mut ref_logits)?;
    if is_gpu {
        for (a, b) in spec_logits.iter().zip(ref_logits.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    } else {
        for (a, b) in spec_logits.iter().zip(ref_logits.iter()) {
            assert!(
                (a - b).abs() <= 5e-4,
                "Expanded vs Absorbed MLA diff {}",
                (a - b).abs()
            );
        }
        pipe.rollback_to(6)?;
        ref_pipe.rollback_to(6)?;
        pipe.forward(&[31], &mut logits)?;
        ref_pipe.forward(&[31], &mut ref_logits)?;
        for (a, b) in logits.iter().zip(ref_logits.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "CPU post-M=4-rollback decode mismatch"
            );
        }
    }

    // Prefix reuse (`forward_reusing_prefix`):
    // - On GPU, ordinary prefill `[3, 7, 11]` captures zero per-token KDA snapshots (avoiding
    //   the per-token GPU fence + KDA download storm), so rolling back to unsnapshotted mid-prefill
    //   `seq_pos = 2` fails loudly while rolling back from `seq_pos = 7` to the speculative boundary
    //   `seq_pos = 3` (`[3, 7, 11, 19, 23]`) succeeds 0-ULP bit-identically.
    // - On CPU, per-token KDA snapshots retain `seq_pos = 2` directly.
    if is_gpu {
        let mid_prefill_err = pipe
            .forward_reusing_prefix(&[3, 7, 19, 23], &mut logits)
            .expect_err("GPU ordinary prefill must not capture mid-prefill KDA snapshots at pos 2");
        assert!(
            mid_prefill_err
                .to_string()
                .contains("KDA recurrent layer state cannot truncate_to position 2"),
            "unexpected GPU mid-prefill KDA rollback error: {mid_prefill_err}"
        );
        let (reused, _) = pipe.forward_reusing_prefix(&[3, 7, 11, 19, 23], &mut logits)?;
        assert_eq!(reused, 3);
        ref_pipe.begin_sequence();
        ref_pipe.forward(&[3, 7, 11, 19, 23], &mut ref_logits)?;
        for (a, b) in logits.iter().zip(ref_logits.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "hybrid KDA+MLA GPU prefix-reuse rollback to seq_pos=3 must be 0-ULP bit-identical to fresh prefill"
            );
        }
    } else {
        let (reused, _) = pipe.forward_reusing_prefix(&[3, 7, 19, 23], &mut logits)?;
        assert_eq!(reused, 2);
        ref_pipe.begin_sequence();
        ref_pipe.forward(&[3, 7, 19, 23], &mut ref_logits)?;
        for (a, b) in logits.iter().zip(ref_logits.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "hybrid KDA+MLA CPU prefix-reuse rollback to seq_pos=2 must be 0-ULP bit-identical to fresh prefill"
            );
        }
    }
    Ok(())
}

struct SessionWorkload {
    sess_id: &'static str,
    prompt: [u32; 3],
    spec_draft: [u32; 3],
    reuse_prompt: [u32; 5],
}

#[test]
fn test_gpu_layer_range_executor_concurrent_multi_session_isolation() -> Result<()> {
    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    assert!(
        !gpu_dev.as_any().is::<flm_ops::CpuDevice>(),
        "Vulkan/WebGPU device must be available on test host"
    );

    let cfg = hybrid_test_model_config()?;
    let full_gpu_model = Arc::new(build_seeded_random_model(
        Arc::clone(&gpu_dev),
        &cfg,
        TEST_SEED ^ 0x7777,
    ));
    let range0 = LayerRange {
        start: 0,
        end: TEST_SPLIT_LAYER,
        device: 0,
    };
    let range1 = LayerRange {
        start: TEST_SPLIT_LAYER,
        end: TEST_NUM_LAYERS,
        device: 1,
    };
    let policy = f32_kv_policy_for_model(&full_gpu_model)?;

    // Shared GPU executors accessed concurrently by 4 OS threads
    let shared_exec0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_gpu_model),
        range0,
        policy.clone(),
    )?);
    let shared_exec1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_gpu_model),
        range1,
        policy.clone(),
    )?);

    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range0, range1],
        embed_device: 0,
        head_device: 0,
    };

    let session_workloads = [
        SessionWorkload {
            sess_id: "gpu-sess-0",
            prompt: [2, 4, 6],
            spec_draft: [8, 10, 12],
            reuse_prompt: [2, 4, 6, 14, 16],
        },
        SessionWorkload {
            sess_id: "gpu-sess-1",
            prompt: [3, 9, 15],
            spec_draft: [21, 27, 33],
            reuse_prompt: [3, 9, 15, 39, 45],
        },
        SessionWorkload {
            sess_id: "gpu-sess-2",
            prompt: [5, 11, 17],
            spec_draft: [23, 29, 35],
            reuse_prompt: [5, 11, 17, 41, 47],
        },
        SessionWorkload {
            sess_id: "gpu-sess-3",
            prompt: [7, 13, 19],
            spec_draft: [25, 31, 37],
            reuse_prompt: [7, 13, 19, 43, 49],
        },
    ];

    // Compute single-threaded reference outputs per session first
    let mut expected_outputs = Vec::with_capacity(session_workloads.len());
    for w in &session_workloads {
        let ref_e0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&full_gpu_model),
            range0,
            policy.clone(),
        )?);
        let ref_e1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&full_gpu_model),
            range1,
            policy.clone(),
        )?);
        let mut ref_pipe = LayerRangePipeline::new(
            Arc::clone(&full_gpu_model),
            plan.clone(),
            vec![ref_e0, ref_e1],
        )?
        .with_session_id(w.sess_id);
        let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];
        ref_pipe.forward(&w.prompt, &mut logits)?;
        let mut multi = vec![0.0_f32; 3 * TEST_VOCAB_SIZE];
        ref_pipe.forward_multi_step_logits(&w.spec_draft, &mut multi)?;
        ref_pipe.rollback_to(4)?;
        let (reused, _) = ref_pipe.forward_reusing_prefix(&w.reuse_prompt, &mut logits)?;
        assert_eq!(reused, 3);
        expected_outputs.push(logits);
    }

    // Now run all 4 sessions concurrently across 4 OS threads sharing `shared_exec0` and `shared_exec1`
    let barrier = Arc::new(std::sync::Barrier::new(session_workloads.len()));
    let mut handles = Vec::with_capacity(session_workloads.len());
    for w in session_workloads {
        let model_c = Arc::clone(&full_gpu_model);
        let plan_c = plan.clone();
        let e0 = Arc::clone(&shared_exec0);
        let e1 = Arc::clone(&shared_exec1);
        let bar = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || -> Result<Vec<f32>> {
            let mut pipe =
                LayerRangePipeline::new(model_c, plan_c, vec![e0, e1])?.with_session_id(w.sess_id);
            let mut logits = vec![0.0_f32; TEST_VOCAB_SIZE];
            bar.wait();
            pipe.forward(&w.prompt, &mut logits)?;
            let mut multi = vec![0.0_f32; 3 * TEST_VOCAB_SIZE];
            pipe.forward_multi_step_logits(&w.spec_draft, &mut multi)?;
            pipe.rollback_to(4)?;
            let (reused, _) = pipe.forward_reusing_prefix(&w.reuse_prompt, &mut logits)?;
            assert_eq!(reused, 3);
            Ok(logits)
        }));
    }

    for (idx, handle) in handles.into_iter().enumerate() {
        let actual = handle
            .join()
            .map_err(|_panic| Error::Compute(format!("session thread {idx} panicked")))??;
        let expected = expected_outputs
            .get(idx)
            .ok_or_else(|| Error::Config(format!("missing expected output {idx}")))?;
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "concurrent GPU session {idx} output diverged from isolated reference"
            );
        }
    }

    Ok(())
}

#[test]
fn test_required_arena_words_scales_for_mla_splitk_and_wide_dense_layers() -> Result<()> {
    let cpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut wide_cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    wide_cfg.num_hidden_layers = 1;
    wide_cfg.first_k_dense_replace = 1;
    wide_cfg.layer_group_size = 1;
    wide_cfg.hidden_size = 1024;
    wide_cfg.num_attention_heads = 16;
    wide_cfg.num_key_value_heads = 16;
    wide_cfg.head_dim = 64;
    wide_cfg.intermediate_size = 18_432;
    wide_cfg.vocab_size = 64;
    let wide_mla_model = flm_model::loader::make_dummy_model(cpu_dev, &wide_cfg);
    let range = LayerRange {
        start: 0,
        end: 1,
        device: 0,
    };
    let required = GpuLayerRangeResources::required_arena_words(&wide_mla_model, range);
    let model_min =
        crate::gpu_decode_state::GpuDecodeState::required_arena_words_for_model(&wide_mla_model);
    assert!(required >= model_min);
    assert!(
        required > crate::gpu_decode_state::GpuDecodeState::DEFAULT_ARENA_WORDS,
        "MLA + wide intermediate_size=18432 arena ({required}) must exceed default 256K words"
    );
    let ds_128h = crate::gpu_decode_state::GpuDecodeState::required_arena_words_for_mla_heads(128);
    let ds_dense_peak = 4_usize * 7168
        + (1536 + 576 + 1536 + 128 * (192 + 128 + 1))
        + (16 * 128 * 514 + 128 * 576)
        + 3 * 18_432
        + RANGE_ARENA_ALIGNMENT_SLACK_WORDS;
    assert!(
        ds_128h >= ds_dense_peak,
        "128-head MLA arena ({ds_128h}) must cover full DeepSeek-V3 7168x18432 dense + Split-K peak ({ds_dense_peak})"
    );
    Ok(())
}

#[test]
fn test_gpu_layer_range_resources_slot_pool_wiring_and_validation() -> Result<()> {
    const SHARD_TEST_SLOTS: usize = 6;
    const MULTI_CHUNK_SLOTS_PER_CHUNK: usize = 3;
    const MULTI_CHUNK_TEST_SLOTS: usize = 6;
    const UNDERSIZED_DELTA_BYTES: usize = 64;

    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = 2;
    cfg.layer_group_size = 1;
    cfg.hidden_size = TEST_HIDDEN_SIZE;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.vocab_size = TEST_VOCAB_SIZE;
    cfg.max_position_embeddings = 128;

    let model = Arc::new(build_seeded_random_model(
        Arc::clone(&gpu_dev),
        &cfg,
        TEST_SEED,
    ));
    let range = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };

    // 1. Default fully-resident resources expose no slot pool.
    let resident = GpuLayerRangeResources::try_new(&model, range)?
        .ok_or_else(|| Error::Compute("expected GPU GpuLayerRangeResources".to_owned()))?;
    assert!(resident.slot_pool().is_none());
    assert_eq!(resident.slot_pool_capacity(), None);

    // 2. Single-chunk device slot pool attaches cleanly and resolves a valid SlotPoolBinding.
    let bundle = model
        .spec()
        .expert_bundle_layout()?
        .ok_or_else(|| Error::Config("tiny MoE model must expose ExpertBundleLayout".to_owned()))?;
    let slot_bytes = usize::try_from(bundle.total_bytes)
        .map_err(|err| Error::Config(format!("bundle.total_bytes exceeds usize: {err}")))?;
    let pool: Arc<dyn SlotPool> = Arc::new(
        flm_stream::WebGpuSlotPool::from_device(gpu_dev.as_ref(), SHARD_TEST_SLOTS, slot_bytes)
            .map_err(|err| Error::Compute(err.to_string()))?,
    );
    let attached = resident.with_slot_pool(&model, Arc::clone(&pool))?;
    assert_eq!(attached.slot_pool_capacity(), Some(SHARD_TEST_SLOTS));
    let shard_sp = attached
        .slot_pool()
        .ok_or_else(|| Error::Config("expected attached ShardSlotPool".to_owned()))?;
    assert_eq!(shard_sp.num_slots(), SHARD_TEST_SLOTS);
    assert_eq!(shard_sp.total_slots(), pool.total_slots());
    assert_eq!(shard_sp.bundle_layout(), bundle);
    assert_eq!(
        shard_sp.indirection_len(),
        cfg.num_hidden_layers * cfg.num_experts
    );

    shard_sp.write_indirection_entries(0, &[0, 1, 2, 3])?;
    assert!(
        shard_sp
            .write_indirection_entries(shard_sp.indirection_len(), &[0])
            .is_err()
    );

    let slices = shard_sp.prepare_slices()?;
    let mut chunk_storage = shard_sp.empty_chunk_bindings();
    let binding = slices.resolve_binding(shard_sp, &mut chunk_storage)?;
    assert_eq!(
        usize::try_from(binding.total_slots).map_err(|err| Error::Config(err.to_string()))?,
        pool.total_slots()
    );
    assert_eq!(
        usize::try_from(binding.slot_stride_words).map_err(|err| Error::Config(err.to_string()))?
            * 4,
        pool.stride_bytes()
    );
    assert_eq!(binding.window_base_slot, 0);
    assert_eq!(
        usize::try_from(binding.window_slot_count).map_err(|err| Error::Config(err.to_string()))?,
        SHARD_TEST_SLOTS
    );
    assert!(binding.chunks.is_empty());

    // 3. Undersized slot_bytes is rejected loudly.
    let small_bytes = slot_bytes.saturating_sub(UNDERSIZED_DELTA_BYTES).max(1);
    let undersized_pool: Arc<dyn SlotPool> = Arc::new(
        flm_stream::WebGpuSlotPool::from_device(gpu_dev.as_ref(), SHARD_TEST_SLOTS, small_bytes)
            .map_err(|err| Error::Compute(err.to_string()))?,
    );
    assert!(
        GpuLayerRangeResources::try_new_with_slot_pool(&model, range, Some(undersized_pool))
            .is_err()
    );

    // 4. Multi-chunk device slot pool resolves contiguous chunk descriptors spanning total_slots.
    let stride = pool.stride_bytes();
    let max_chunk_bytes = stride.saturating_mul(MULTI_CHUNK_SLOTS_PER_CHUNK);
    let multi_pool: Arc<dyn SlotPool> = Arc::new(
        flm_stream::WebGpuSlotPool::new_device(
            gpu_dev.as_ref(),
            MULTI_CHUNK_TEST_SLOTS,
            slot_bytes,
            max_chunk_bytes,
        )
        .map_err(|err| Error::Compute(err.to_string()))?,
    );
    let multi_res = GpuLayerRangeResources::try_new_with_slot_pool(
        &model,
        range,
        Some(Arc::clone(&multi_pool)),
    )?
    .ok_or_else(|| Error::Compute("expected GPU resources with multi-chunk pool".to_owned()))?;
    assert_eq!(multi_res.slot_pool_capacity(), Some(MULTI_CHUNK_TEST_SLOTS));
    let multi_sp = multi_res
        .slot_pool()
        .ok_or_else(|| Error::Config("expected multi-chunk ShardSlotPool".to_owned()))?;
    assert!(multi_sp.num_chunks() >= 2);
    let multi_slices = multi_sp.prepare_slices()?;
    let mut multi_storage = multi_sp.empty_chunk_bindings();
    let multi_binding = multi_slices.resolve_binding(multi_sp, &mut multi_storage)?;
    assert_eq!(multi_binding.chunks.len(), multi_sp.num_chunks());
    let covered: u32 = multi_binding
        .chunks
        .iter()
        .map(|c| c.window_slot_count)
        .sum();
    assert_eq!(
        usize::try_from(covered).map_err(|err| Error::Config(err.to_string()))?,
        MULTI_CHUNK_TEST_SLOTS
    );
    Ok(())
}

fn build_test_expert_store(model: &Model) -> Result<Arc<flm_stream::ExpertStore>> {
    use flm_common::{DType, Shape};
    use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};

    struct RawEntry<'a> {
        name: String,
        dtype: DType,
        rows: usize,
        bytes: &'a [u8],
    }

    let mut entries = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let b = expert.as_bundle_ref();
            let pfx = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");
            for (proj, w, s, bi) in [
                ("gate_proj", b.gate_w, b.gate_s, b.gate_b),
                ("up_proj", b.up_w, b.up_s, b.up_b),
                ("down_proj", b.down_w, b.down_s, b.down_b),
            ] {
                entries.push(RawEntry {
                    name: format!("{pfx}.{proj}.weight"),
                    dtype: DType::U32,
                    rows: w.len().div_euclid(4),
                    bytes: w,
                });
                entries.push(RawEntry {
                    name: format!("{pfx}.{proj}.scales"),
                    dtype: DType::BF16,
                    rows: s.len().div_euclid(2),
                    bytes: s,
                });
                entries.push(RawEntry {
                    name: format!("{pfx}.{proj}.biases"),
                    dtype: DType::BF16,
                    rows: bi.len().div_euclid(2),
                    bytes: bi,
                });
            }
        }
    }
    let mut decls = Vec::with_capacity(entries.len());
    for entry in &entries {
        decls.push(DeclaredTensor::new(
            &entry.name,
            entry.dtype,
            Shape::new(&[entry.rows, 1])?,
        )?);
    }
    let mut cursor = std::io::Cursor::new(Vec::new());
    let mut writer = SafeTensorsWriter::new(&mut cursor, decls, std::collections::BTreeMap::new())?;
    for entry in &entries {
        writer.write_tensor(&entry.name, entry.bytes)?;
    }
    let _receipt = writer.finish()?;
    let st = SafeTensors::from_bytes(cursor.into_inner())?;
    Ok(Arc::new(flm_stream::ExpertStore::with_naming(
        Arc::new(st),
        flm_stream::NamingScheme::PerExpertLayers,
    )))
}

#[test]
fn test_gpu_layer_range_shard_demand_pager_evicts_repairs_and_matches_resident() -> Result<()> {
    const PAGER_SLOTS: usize = 4;
    const PARITY_TOL: f32 = 1.0e-4;

    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    assert!(!gpu_dev.as_any().is::<flm_ops::CpuDevice>());

    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = TEST_NUM_LAYERS;
    cfg.first_k_dense_replace = 1;
    cfg.layer_group_size = 1;
    cfg.hidden_size = TEST_HIDDEN_SIZE;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.vocab_size = TEST_VOCAB_SIZE;
    cfg.max_position_embeddings = 128;

    let resident_model = Arc::new(build_seeded_random_model(
        Arc::clone(&gpu_dev),
        &cfg,
        TEST_SEED,
    ));
    let expert_store = build_test_expert_store(&resident_model)?;
    let mut streamed_raw = build_seeded_random_model(Arc::clone(&gpu_dev), &cfg, TEST_SEED);
    streamed_raw.expert_store = Some(Arc::clone(&expert_store));
    streamed_raw.ensure_graph_weights_with_residency(
        flm_model::model::graph_weights::ExpertResidency::Streaming,
    )?;
    let streamed_model = Arc::new(streamed_raw);

    // Range 1..4 has 3 MoE layers * 4 experts = 12 experts, far exceeding PAGER_SLOTS = 4.
    let range = LayerRange {
        start: 1,
        end: TEST_NUM_LAYERS,
        device: 0,
    };
    let dummy_tok: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let mut policy = Engine::new(
        Arc::clone(&resident_model),
        dummy_tok,
        GenerationConfig::default(),
    )?
    .policy;
    policy.quant.kv = flm_common::KvPrecision::F32;
    let slot_bytes = streamed_model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(
        flm_stream::WebGpuSlotPool::from_device(gpu_dev.as_ref(), PAGER_SLOTS, slot_bytes)
            .map_err(|err| Error::Compute(err.to_string()))?,
    );
    let layer_counts = crate::stream_init::model_layer_expert_counts(&streamed_model);
    let empty_residency =
        flm_stream::ResidencyManager::new_with_topology(PAGER_SLOTS, &layer_counts);

    // 1. Fail-loud guard: unmapped StreamedMoe experts without IoPool must return Error::Config.
    let no_io_res = LocalLayerRangeExecutor::new_with_slot_pool(
        Arc::clone(&streamed_model),
        range,
        policy.clone(),
        Some(Arc::clone(&pool)),
        Some(empty_residency.device_lut()),
    );
    assert!(
        matches!(no_io_res, Err(Error::Config(_))),
        "expected Error::Config when StreamedMoe shard lacks IoPool"
    );

    // 2. With IoPool + ResidencyManager attached, demand pager repairs misses & evicts cleanly.
    let io_pool = Arc::new(flm_stream::IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        1,
    ));
    let resident_exec =
        LocalLayerRangeExecutor::new(Arc::clone(&resident_model), range, policy.clone())?;
    let paged_exec = LocalLayerRangeExecutor::new_with_streaming(
        Arc::clone(&streamed_model),
        range,
        policy,
        Some(Arc::clone(&pool)),
        Some(empty_residency),
        Some(io_pool),
    )?;

    for step in 0..2_usize {
        let hidden: Vec<f32> = (0..TEST_HIDDEN_SIZE)
            .map(|i| {
                let s = f32::from(
                    u8::try_from((i * 7 + step * 13) % 29)
                        .map_err(|err| Error::InvalidShape(err.to_string()))?,
                );
                Ok((s - 14.0_f32) * 0.05_f32)
            })
            .collect::<Result<Vec<f32>>>()?;
        let req = RemoteLayerRangeRequest {
            start_layer: range.start,
            end_layer: range.end,
            seq_pos: step,
            batch_tokens: 1,
            hidden_size: TEST_HIDDEN_SIZE,
            hidden_state: hidden,
            session_id: Some("l199d-pager-parity".to_owned()),
            tokens: None,
            capture_speculative_snapshots: false,
        };
        let ref_resp = resident_exec.forward_layer_range(&req)?;
        let paged_resp = paged_exec.forward_layer_range(&req)?;
        let max_diff = ref_resp
            .hidden_state
            .iter()
            .zip(&paged_resp.hidden_state)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < PARITY_TOL,
            "step={step}: paged GPU shard diverged from resident GPU shard: max_diff={max_diff:.6e}"
        );
    }

    let gpu_res = paged_exec
        .gpu
        .as_ref()
        .ok_or_else(|| Error::Compute("expected GPU resources on paged_exec".to_owned()))?;
    let pager = gpu_res
        .demand_pager()
        .ok_or_else(|| Error::Compute("expected attached ShardDemandPager".to_owned()))?;
    assert!(
        pager.demand_misses_repaired() >= 6,
        "expected >= 6 on-demand expert repairs across 3 MoE layers (top_k=2), got {}",
        pager.demand_misses_repaired()
    );
    Ok(())
}
