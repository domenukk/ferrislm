// verification-level: V5
//! Gate R verification for Worker B:
//! 1. Discrete-GPU `PCIe` `GTT` command-buffer slicing policy (`MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES`)
//!    and live Vulkan multi-submit slicing vs resident single-submit logit parity (dense & MoE).
//! 2. Head local `LocalLayerRangeExecutor::new` automatic `ShardSlotPool` (+ `ShardDemandPager`)
//!    attachment when `GraphWeights` hold streamed MoE experts with dummy static buffers.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{
    DType, Error, GenerationConfig, Result, Shape,
    policy::{ExecutionPolicy, SlotCapacity},
};
use flm_engine::{
    DecodeStateMachine, DecodeStep, Engine, SessionState,
    device::{
        DevicePlacementPlan, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, SplitMode,
    },
    state::{
        MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES,
        compute_discrete_gtt_max_layer_steps_for_sequential_stream,
        compute_discrete_gtt_max_layers_per_submit, is_discrete_non_unified_gpu,
        prefill_weight_passes_for_chunk,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model, graph_weights::ExpertResidency},
};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use flm_stream::{ExpertStore, NamingScheme};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, serial_guard, warn_gpu_skip},
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{
    ComputeDevice, DeviceCaps, DeviceKindHint, MailboxSupport, SubgroupSupport, UploadStrategy,
    caps::{GpuArchitecture, MAX_EMULATED_PUSH_CONSTANT_SIZE},
    vulkan::Context,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
const SEED_DENSE_GTT: u64 = 0xB00B_6770_0001;
const SEED_MOE_GTT: u64 = 0xB00B_6770_0002;
const SEED_HEAD_SHARD: u64 = 0xB00B_5A4D_0003;
const TEST_HIDDEN: usize = 64;
const TEST_VOCAB: usize = 128;
const TEST_TOKEN: u32 = 7;
const LOGIT_PARITY_TOL: f32 = 1.0e-4;

fn make_caps(
    kind_hint: DeviceKindHint,
    upload_strategy: UploadStrategy,
    architecture: GpuArchitecture,
) -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size: 32,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 128 * MIB,
        max_buffer_size: 128 * MIB,
        min_storage_buffer_offset_alignment: 256,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: MAX_EMULATED_PUSH_CONSTANT_SIZE,
        supports_f16: true,
        supports_timestamps: false,
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: true,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy,
        kind_hint,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture,
        kernel_tuning: architecture.kernel_tuning(),
    }
}

fn drive_sm_to_completion(sm: &mut DecodeStateMachine<'_>) -> Result<()> {
    while !sm.is_done() {
        match sm.step() {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken => sm.wait_token_sync()?,
            DecodeStep::Done(_) => break,
        }
    }
    Ok(())
}

fn build_expert_store_from_model(model: &Model) -> Result<Arc<ExpertStore>> {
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
            let bundle = expert.as_bundle_ref();
            let pfx = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");
            for (proj, w, s, bi) in [
                ("gate_proj", bundle.gate_w, bundle.gate_s, bundle.gate_b),
                ("up_proj", bundle.up_w, bundle.up_s, bundle.up_b),
                ("down_proj", bundle.down_w, bundle.down_s, bundle.down_b),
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
    let mut writer = SafeTensorsWriter::new(&mut cursor, decls, BTreeMap::new())?;
    for entry in &entries {
        writer.write_tensor(&entry.name, entry.bytes)?;
    }
    let receipt = writer.finish()?;
    assert!(receipt.total_bytes > 0);
    let st = SafeTensors::from_bytes(cursor.into_inner())?;
    Ok(Arc::new(ExpertStore::with_naming(
        Arc::new(st),
        NamingScheme::PerExpertLayers,
    )))
}

#[test]
fn test_discrete_gtt_slice_policy_calculation() {
    assert_eq!(MAX_DISCRETE_GTT_SUBMIT_SLICE_BYTES, 1_280 * MIB);

    let mali_caps = make_caps(
        DeviceKindHint::IntegratedGpu,
        UploadStrategy::DirectUnified,
        GpuArchitecture::Mali,
    );
    let apple_caps = make_caps(
        DeviceKindHint::IntegratedGpu,
        UploadStrategy::DirectUnified,
        GpuArchitecture::AppleM,
    );
    let cpu_caps = make_caps(
        DeviceKindHint::Cpu,
        UploadStrategy::DirectUnified,
        GpuArchitecture::Generic,
    );
    let discrete_caps = make_caps(
        DeviceKindHint::DiscreteGpu,
        UploadStrategy::StagingBufferCopy,
        GpuArchitecture::AmdRdna2,
    );
    let discrete_wgpu_caps = make_caps(
        DeviceKindHint::DiscreteGpu,
        UploadStrategy::DirectUnified,
        GpuArchitecture::AmdRdna2,
    );

    assert!(!is_discrete_non_unified_gpu(&mali_caps));
    assert!(!is_discrete_non_unified_gpu(&apple_caps));
    assert!(!is_discrete_non_unified_gpu(&cpu_caps));
    assert!(is_discrete_non_unified_gpu(&discrete_caps));
    assert!(is_discrete_non_unified_gpu(&discrete_wgpu_caps));

    // Unified memory devices never slice even when model exceeds 4 GiB.
    assert_eq!(
        compute_discrete_gtt_max_layers_per_submit(
            &mali_caps,
            Some(4 * GIB),
            21 * GIB,
            20 * GIB,
            64,
            1
        ),
        None
    );
    assert_eq!(
        compute_discrete_gtt_max_layers_per_submit(
            &apple_caps,
            Some(4 * GIB),
            21 * GIB,
            20 * GIB,
            64,
            2
        ),
        None
    );

    // Resident model fitting in 4 GiB VRAM on discrete GPU stays single-submit (zero overhead).
    assert_eq!(
        compute_discrete_gtt_max_layers_per_submit(
            &discrete_caps,
            Some(4 * GIB),
            3 * GIB,
            2 * GIB + 512 * MIB,
            32,
            1
        ),
        None
    );

    // qwen3.8-27b (64 dense layers, 21 GiB Q6_K on 4 GiB W6400):
    // Decode (batch_tokens=1 -> 1 pass): ~320 MiB/layer -> 4 layers/submit (<= 1.25 GiB).
    let qwen_decode = compute_discrete_gtt_max_layers_per_submit(
        &discrete_caps,
        Some(4 * GIB),
        21 * GIB,
        20 * GIB,
        64,
        prefill_weight_passes_for_chunk(1),
    );
    assert_eq!(qwen_decode, Some(4));

    // Prefill (batch_tokens=64 -> 2 M-tile passes): ~640 MiB/layer -> 2 layers/submit.
    let qwen_prefill64 = compute_discrete_gtt_max_layers_per_submit(
        &discrete_caps,
        Some(4 * GIB),
        21 * GIB,
        20 * GIB,
        64,
        prefill_weight_passes_for_chunk(64),
    );
    assert_eq!(qwen_prefill64, Some(2));

    // gigachat4-37b (48 layers, 24 GiB on 4 GiB W6400): ~512 MiB/layer -> 2 layers/submit.
    let giga_decode = compute_discrete_gtt_max_layers_per_submit(
        &discrete_caps,
        Some(4 * GIB),
        24 * GIB,
        23 * GIB,
        48,
        1,
    );
    assert_eq!(giga_decode, Some(2));

    // Small spillover (4.5 GiB on 4 GiB -> 512 MiB <= 1.25 GiB) stays single-submit on decode,
    // but slices when 128-token prefill amplifies GTT traffic to 4 * 512 MiB = 2 GiB > 1.25 GiB.
    assert_eq!(
        compute_discrete_gtt_max_layers_per_submit(
            &discrete_caps,
            Some(4 * GIB),
            4 * GIB + 512 * MIB,
            4 * GIB + 256 * MIB,
            24,
            prefill_weight_passes_for_chunk(1),
        ),
        None
    );
    let large_m_slice = compute_discrete_gtt_max_layers_per_submit(
        &discrete_caps,
        Some(4 * GIB),
        4 * GIB + 512 * MIB,
        4 * GIB + 256 * MIB,
        24,
        prefill_weight_passes_for_chunk(128),
    );
    assert!(
        large_m_slice.is_some_and(|cap| (1..24).contains(&cap)),
        "expected slicing for large-M prefill on spilled discrete GPU, got {large_m_slice:?}"
    );

    // Sequential layer-range batch stream: 64 tokens across 16 layers on spilled discrete GPU slices.
    let seq_slice = compute_discrete_gtt_max_layer_steps_for_sequential_stream(
        &discrete_caps,
        Some(4 * GIB),
        10 * GIB,
        9 * GIB,
        16,
        64,
    );
    assert_eq!(seq_slice, Some(2));
    assert_eq!(
        compute_discrete_gtt_max_layer_steps_for_sequential_stream(
            &mali_caps,
            Some(4 * GIB),
            10 * GIB,
            9 * GIB,
            16,
            64,
        ),
        None
    );
}

#[test]
fn test_decode_state_machine_gtt_multi_submit_slicing_matches_resident_single_submit() -> Result<()>
{
    let _guard = serial_guard();
    let vk_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            if require_gpu_env() {
                return Err(Error::Compute(format!("Vulkan context required: {err}")));
            }
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            return Ok(());
        }
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);

    for (label, first_k_dense_replace, seed) in [
        ("dense_6layer", 6usize, SEED_DENSE_GTT),
        ("moe_6layer", 1usize, SEED_MOE_GTT),
    ] {
        let mut cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
        cfg.num_hidden_layers = 6;
        cfg.first_k_dense_replace = first_k_dense_replace;
        cfg.layer_group_size = 1;
        cfg.hidden_size = TEST_HIDDEN;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 4;
        cfg.head_dim = 16;
        cfg.intermediate_size = 128;
        cfg.moe_intermediate_size = 64;
        cfg.moe_shared_expert_intermediate_size = 64;
        cfg.num_experts = 4;
        cfg.num_experts_per_tok = 2;
        cfg.vocab_size = TEST_VOCAB;
        cfg.max_position_embeddings = 128;

        let model = build_seeded_random_model(Arc::clone(&dev), &cfg, seed);

        // 1. Resident single-submit baseline (`gtt_max_layers_per_submit = None`).
        let mut state_single = SessionState::for_model(&model);
        state_single.set_cpu_logits_required(true);
        state_single.ensure_gpu_capacity(&model, 32)?;
        let mut logits_single = vec![0.0_f32; TEST_VOCAB];
        let mut sm_single =
            DecodeStateMachine::new(&model, TEST_TOKEN, &mut state_single, &mut logits_single)?
                .with_gtt_max_layers_per_submit(None)?;
        drive_sm_to_completion(&mut sm_single)?;
        assert_eq!(
            sm_single.submissions, 1,
            "{label}: resident single-submit must execute in 1 submission"
        );
        drop(sm_single);

        // 2. Discrete GTT sliced (`max_layers = Some(2)` across 6 layers -> 3 submissions).
        let mut state_sliced = SessionState::for_model(&model);
        state_sliced.set_cpu_logits_required(true);
        state_sliced.ensure_gpu_capacity(&model, 32)?;
        let mut logits_sliced = vec![0.0_f32; TEST_VOCAB];
        let mut sm_sliced =
            DecodeStateMachine::new(&model, TEST_TOKEN, &mut state_sliced, &mut logits_sliced)?
                .with_gtt_max_layers_per_submit(Some(2))?;
        if let Some(ref gpu) = sm_sliced.gpu {
            assert!(
                !sm_sliced.can_prerecord_full_gpu(gpu),
                "{label}: GTT slicing must disable full-GPU prerecord"
            );
        }
        drive_sm_to_completion(&mut sm_sliced)?;
        assert_eq!(
            sm_sliced.submissions, 3,
            "{label}: 6 layers sliced at max_layers=2 must issue 3 GPU submissions"
        );
        drop(sm_sliced);

        let max_diff = logits_single
            .iter()
            .zip(&logits_sliced)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < LOGIT_PARITY_TOL,
            "{label}: GTT multi-submit logits diverged from resident single-submit: max_diff={max_diff:.6e}"
        );
    }

    Ok(())
}

#[test]
fn test_head_local_layer_range_auto_attaches_shard_slot_pool_on_streamed_moe() -> Result<()> {
    let _guard = serial_guard();
    let vk_ctx = match Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            if require_gpu_env() {
                return Err(Error::Compute(format!("Vulkan context required: {err}")));
            }
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            return Ok(());
        }
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);

    let mut cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = 4;
    cfg.first_k_dense_replace = 0;
    cfg.layer_group_size = 1;
    cfg.hidden_size = TEST_HIDDEN;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 6;
    cfg.num_experts_per_tok = 2;
    cfg.vocab_size = TEST_VOCAB;
    cfg.max_position_embeddings = 128;

    let resident_model = Arc::new(build_seeded_random_model(
        Arc::clone(&dev),
        &cfg,
        SEED_HEAD_SHARD,
    ));
    let expert_store = build_expert_store_from_model(&resident_model)?;

    let dummy_tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut base_policy: ExecutionPolicy = Engine::new(
        Arc::clone(&resident_model),
        Arc::clone(&dummy_tok),
        GenerationConfig::default(),
    )?
    .policy;
    base_policy.quant.kv = flm_common::KvPrecision::F32;

    // Case A: Standalone head LocalLayerRangeExecutor::new on a streamed-MoE Model (no Engine).
    let mut streamed_head_raw = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_HEAD_SHARD);
    streamed_head_raw.expert_store = Some(Arc::clone(&expert_store));
    streamed_head_raw.ensure_graph_weights_with_residency(ExpertResidency::Streaming)?;
    let streamed_head_model = Arc::new(streamed_head_raw);

    let head_range = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    let tail_range = LayerRange {
        start: 2,
        end: 4,
        device: 1,
    };
    let streamed_head_exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&streamed_head_model),
        head_range,
        base_policy.clone(),
    )?);
    assert!(streamed_head_exec.is_gpu_enabled());
    assert!(
        streamed_head_exec.slot_pool_capacity().is_some(),
        "head LocalLayerRangeExecutor::new must auto-attach ShardSlotPool on streamed MoE layers"
    );

    let resident_head_exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&resident_model),
        head_range,
        base_policy.clone(),
    )?);
    let resident_tail_exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&resident_model),
        tail_range,
        base_policy.clone(),
    )?);
    let streamed_tail_exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&streamed_head_model),
        tail_range,
        base_policy.clone(),
    )?);
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![head_range, tail_range],
        embed_device: 0,
        head_device: 1,
    };

    let res_head_dyn: Arc<dyn LayerRangeExecutor> = resident_head_exec;
    let res_tail_dyn: Arc<dyn LayerRangeExecutor> = resident_tail_exec;
    let str_head_dyn: Arc<dyn LayerRangeExecutor> = streamed_head_exec;
    let str_tail_dyn: Arc<dyn LayerRangeExecutor> = streamed_tail_exec;
    let resident_execs = vec![res_head_dyn, res_tail_dyn];
    let streamed_execs = vec![str_head_dyn, str_tail_dyn];
    let mut resident_pipe =
        LayerRangePipeline::new(Arc::clone(&resident_model), plan.clone(), resident_execs)?;
    let mut streamed_pipe =
        LayerRangePipeline::new(Arc::clone(&streamed_head_model), plan, streamed_execs)?;

    let mut ref_logits = vec![0.0_f32; TEST_VOCAB];
    let mut got_logits = vec![0.0_f32; TEST_VOCAB];
    let ref_stages = resident_pipe.forward(&[TEST_TOKEN], &mut ref_logits)?;
    let got_stages = streamed_pipe.forward(&[TEST_TOKEN], &mut got_logits)?;
    assert_eq!(ref_stages.len(), got_stages.len());
    let pipe_diff = ref_logits
        .iter()
        .zip(&got_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        pipe_diff < LOGIT_PARITY_TOL,
        "head auto-attached ShardSlotPool pipeline diverged from resident pipeline: max_diff={pipe_diff:.6e}"
    );

    // Case B: Tight-slot head (`MIN_SLOTS = 16` slots < 24 routed experts across layers 0..4,
    // mimicking 2-phone `edge0-35b`) must auto-attach both `ShardSlotPool` and `ShardDemandPager`
    // and match resident GPU output.
    let mut tight_raw = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_HEAD_SHARD);
    tight_raw.expert_store = Some(Arc::clone(&expert_store));
    tight_raw.ensure_graph_weights_with_residency(ExpertResidency::Streaming)?;
    let tight_model = Arc::new(tight_raw);
    let mut tight_policy = base_policy;
    let tight_slots = std::num::NonZeroUsize::new(flm_common::MIN_SLOTS)
        .ok_or_else(|| Error::InvalidShape("non-zero tight slot count".to_owned()))?;
    tight_policy.slots = SlotCapacity::Explicit(tight_slots);

    let full_range = LayerRange {
        start: 0,
        end: 4,
        device: 0,
    };
    let tight_exec =
        LocalLayerRangeExecutor::new(Arc::clone(&tight_model), full_range, tight_policy.clone())?;
    assert_eq!(tight_exec.slot_pool_capacity(), Some(flm_common::MIN_SLOTS));
    assert!(
        tight_exec.has_demand_pager(),
        "partially resident head shard must auto-attach ShardDemandPager"
    );

    let resident_full_exec =
        LocalLayerRangeExecutor::new(Arc::clone(&resident_model), full_range, tight_policy)?;
    let hidden: Vec<f32> = (0..TEST_HIDDEN)
        .map(|i| {
            let v = u8::try_from(i % 19).map_err(|e| Error::InvalidShape(e.to_string()))?;
            Ok((f32::from(v) - 9.0) * 0.05)
        })
        .collect::<Result<Vec<f32>>>()?;
    let req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 4,
        seq_pos: 0,
        batch_tokens: 1,
        hidden_size: TEST_HIDDEN,
        hidden_state: hidden,
        session_id: Some("worker-b-head-tight-slot".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let ref_resp = resident_full_exec.forward_layer_range(&req)?;
    let got_resp = tight_exec.forward_layer_range(&req)?;
    let tight_diff = ref_resp
        .hidden_state
        .iter()
        .zip(&got_resp.hidden_state)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        tight_diff < LOGIT_PARITY_TOL,
        "tight-slot head demand-paged executor diverged from resident executor: max_diff={tight_diff:.6e}"
    );

    Ok(())
}
