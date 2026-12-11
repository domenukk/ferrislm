// verification-level: V5
//! Gate R Telemetry Test (`L148.D.1`): Per-layer dispatch count budget.
//!
//! Validates that one dense decode layer and one MoE decode layer record
//! exactly the dispatch counts listed in the fusion catalogue (§2.5 of
//! `docs/design/llama_cpp_parity.md`), verifying that `fused_add_rms_norm`
//! replaces the unfused add + rmsnorm pair.
//!
//! Gate R: If `fused_add_rms_norm` is disabled / unfused (recording separate
//! `add` and `rms_norm` dispatches), the dispatch count budget test fails.
#![cfg(test)]

use std::sync::Arc;

use flm_common::LayerIdx;
use flm_model::{
    ModelConfig,
    loader::make_dummy_model,
    model::{
        ModelState,
        graph_weights::GraphWeights,
        profile::{
            ATTN_SUBSPAN_KEYS, DecodeProfiler, KEY_ATTENTION, KEY_ATTN_CORE, KEY_ATTN_O_PROJ,
            KEY_ATTN_QKV_PROJ, KEY_ATTN_ROPE_KV,
        },
        record::params::ForwardParams,
        tap::TensorTapRegistry,
    },
};
use flm_ops::{kernels::kv_precision::ID_KV_CACHE_WRITE_F32, registry::KernelRegistry};
use flm_testkit::tiny::{TinyBailingSpec, TinyDeepSeekSpec};
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer, vulkan::Context};

/// Fixture model configuration constants.
const FIXTURE_NUM_LAYERS: usize = 2;
const FIXTURE_VOCAB_SIZE: usize = 256;
const FIXTURE_INTERMEDIATE_SIZE: usize = 128;
const FIXTURE_ARENA_U32_COUNT: usize = 1024 * 1024 * 10;
const DENSE_LAYER_INDEX: usize = 0;
const MOE_LAYER_INDEX: usize = 1;
const DECODE_TOKEN_COUNT: usize = 1;
const INITIAL_CLIP_COUNTER: u32 = 0;
const INITIAL_ACTIVATION_VALUE: f32 = 1.0;

/// Kernel IDs from the fusion catalogue (§2.5).
const KERNEL_FUSED_ADD_RMS_NORM: &str = "fused_add_rms_norm";
const KERNEL_RMSNORM_QMV: &str = "rmsnorm_qmv";
const KERNEL_DENSE_DOWN_INPLACE: &str = "swiglu_down_proj_dense_inplace";
const KERNEL_MOE_COMBINE_RESIDUAL: &str = "moe_combine_residual";
const KERNEL_ADD: &str = "add";
const KERNEL_RMSNORM: &str = "rmsnorm";
const KERNEL_RMSNORM_INPLACE: &str = "rmsnorm_inplace";

fn rmsnorm_dispatch_count(cmd: &CommandStream) -> usize {
    cmd.dispatch_count_for(KERNEL_RMSNORM) + cmd.dispatch_count_for(KERNEL_RMSNORM_INPLACE)
}

/// Expected budget named constants for one in-place fused KDA + Dense decode layer (§2.5).
const EXPECTED_DENSE_FUSED_ADD_RMS_NORM_COUNT: usize = 0;
const EXPECTED_DENSE_RMSNORM_QMV_COUNT: usize = 2;
const EXPECTED_DENSE_DOWN_INPLACE_COUNT: usize = 1;
const EXPECTED_DENSE_ADD_COUNT: usize = 0;
const EXPECTED_DENSE_RMSNORM_COUNT: usize = 0;
const EXPECTED_DENSE_TOTAL_DISPATCHES: usize = 5;

/// Expected budget named constants for one in-place fused MoE decode layer (§2.5, +1 for `kv_cache_write_f32` `L169.C.2`).
const EXPECTED_MOE_RMSNORM_QMV_COUNT: usize = 2;
const EXPECTED_MOE_COMBINE_RESIDUAL_COUNT: usize = 1;
const EXPECTED_MOE_ADD_COUNT: usize = 0;
const EXPECTED_MOE_RMSNORM_COUNT: usize = 2;
const EXPECTED_MOE_KV_CACHE_WRITE_COUNT: usize = 1;
const EXPECTED_MOE_TOTAL_DISPATCHES: usize = 17;

/// Expected `fused_add_rms_norm` count when `LoRA` disables in-place attention fusion (`taps: None`).
const EXPECTED_LORA_FUSED_ADD_RMS_NORM_COUNT: usize = 1;

/// Gate R unfused dispatch counts (taps disable in-place norm, residual add, and clip fusion).
const EXPECTED_UNFUSED_FUSED_ADD_RMS_NORM_COUNT: usize = 0;
const EXPECTED_UNFUSED_ADD_COUNT: usize = 2;
const EXPECTED_UNFUSED_DENSE_RMSNORM_QMV_COUNT: usize = 0;
const EXPECTED_UNFUSED_DENSE_RMSNORM_COUNT: usize = 2;
const EXPECTED_UNFUSED_DENSE_TOTAL_DISPATCHES: usize = 10;
const EXPECTED_UNFUSED_DENSE_REGRESSION_DELTA: usize = 5;
const EXPECTED_UNFUSED_MOE_RMSNORM_QMV_COUNT: usize = 1;
const EXPECTED_UNFUSED_MOE_RMSNORM_COUNT: usize = 3;
const EXPECTED_UNFUSED_MOE_TOTAL_DISPATCHES: usize = 21;
const EXPECTED_UNFUSED_MOE_REGRESSION_DELTA: usize = 4;

#[test]
fn test_layer_dispatch_count_budget() {
    let Ok(c) = Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan context creation failed while {} is set",
            flm_testkit::gpu::ENV_REQUIRE_GPU
        );
        flm_testkit::gpu::warn_no_gpu();
        return;
    };
    let ctx: Arc<dyn ComputeDevice> = Arc::new(c);

    let spec = TinyBailingSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: FIXTURE_NUM_LAYERS,
        intermediate_size: FIXTURE_INTERMEDIATE_SIZE,
        ..Default::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyBailingSpec config parses");

    let model = make_dummy_model(Arc::clone(&ctx), &config);
    let kernels = KernelRegistry::new(Arc::clone(&ctx)).expect("KernelRegistry initialized");
    let mut state = ModelState::for_model(&model);
    state
        .allocate_device(ctx.as_ref(), DECODE_TOKEN_COUNT)
        .expect("Allocate state");

    let hidden_size = config.hidden_size;
    let vocab_size = config.vocab_size;

    let h_vec = vec![INITIAL_ACTIVATION_VALUE; hidden_size];
    let h_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &h_vec).expect("allocate h_buf");
    let arena =
        TypedBuffer::<u32>::storage(ctx.as_ref(), FIXTURE_ARENA_U32_COUNT).expect("allocate arena");
    let out_logits =
        TypedBuffer::<f32>::storage(ctx.as_ref(), vocab_size).expect("allocate out_logits");
    let clip_counter = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[INITIAL_CLIP_COUNTER])
        .expect("allocate clip_counter");

    let weights = GraphWeights::upload(&model).expect("Upload dummy weights");

    let params = ForwardParams {
        kernels: &kernels,
        weights: &weights,
        state: &state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: None,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&clip_counter),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };

    // 1. Record KDA + Dense decode layer (layer 0): in-place super-fusion (`rmsnorm_qmv` + `swiglu_down_proj_dense_inplace`)
    let mut dense_cmd =
        CommandStream::recording(Arc::clone(&ctx)).expect("dense command stream recording");
    model
        .record_layer(&mut dense_cmd, &params, LayerIdx::new(DENSE_LAYER_INDEX))
        .expect("record dense layer");

    assert_eq!(
        dense_cmd.dispatch_count_for(KERNEL_FUSED_ADD_RMS_NORM),
        EXPECTED_DENSE_FUSED_ADD_RMS_NORM_COUNT,
        "in-place fused KDA+Dense decode layer fuses residual+norm into rmsnorm_qmv ({:?})",
        dense_cmd.shader_histogram()
    );
    assert_eq!(
        dense_cmd.dispatch_count_for(KERNEL_RMSNORM_QMV),
        EXPECTED_DENSE_RMSNORM_QMV_COUNT,
        "dense decode layer must dispatch rmsnorm_qmv exactly {EXPECTED_DENSE_RMSNORM_QMV_COUNT} time(s) ({:?})",
        dense_cmd.shader_histogram()
    );
    assert_eq!(
        dense_cmd.dispatch_count_for(KERNEL_DENSE_DOWN_INPLACE),
        EXPECTED_DENSE_DOWN_INPLACE_COUNT,
        "dense decode layer must dispatch swiglu_down_proj_dense_inplace exactly {EXPECTED_DENSE_DOWN_INPLACE_COUNT} time(s) ({:?})",
        dense_cmd.shader_histogram()
    );
    assert_eq!(
        dense_cmd.dispatch_count_for(KERNEL_ADD),
        EXPECTED_DENSE_ADD_COUNT,
        "dense decode layer must dispatch separate residual add {EXPECTED_DENSE_ADD_COUNT} time(s) ({:?})",
        dense_cmd.shader_histogram()
    );
    assert_eq!(
        rmsnorm_dispatch_count(&dense_cmd),
        EXPECTED_DENSE_RMSNORM_COUNT,
        "dense decode layer must dispatch standalone rmsnorm {EXPECTED_DENSE_RMSNORM_COUNT} time(s) ({:?})",
        dense_cmd.shader_histogram()
    );
    let dense_total: usize = dense_cmd.shader_histogram().values().sum();
    assert_eq!(
        dense_total,
        EXPECTED_DENSE_TOTAL_DISPATCHES,
        "dense decode layer total dispatches must match budget {EXPECTED_DENSE_TOTAL_DISPATCHES} ({:?})",
        dense_cmd.shader_histogram()
    );

    // 2. Record MoE decode layer (layer 1)
    let mut moe_cmd =
        CommandStream::recording(Arc::clone(&ctx)).expect("moe command stream recording");
    model
        .record_layer(&mut moe_cmd, &params, LayerIdx::new(MOE_LAYER_INDEX))
        .expect("record moe layer");

    assert_eq!(
        moe_cmd.dispatch_count_for(KERNEL_RMSNORM_QMV),
        EXPECTED_MOE_RMSNORM_QMV_COUNT,
        "moe decode layer must dispatch rmsnorm_qmv exactly {EXPECTED_MOE_RMSNORM_QMV_COUNT} time(s)"
    );
    assert_eq!(
        moe_cmd.dispatch_count_for(KERNEL_MOE_COMBINE_RESIDUAL),
        EXPECTED_MOE_COMBINE_RESIDUAL_COUNT,
        "moe decode layer must dispatch moe_combine_residual exactly {EXPECTED_MOE_COMBINE_RESIDUAL_COUNT} time(s)"
    );
    assert_eq!(
        moe_cmd.dispatch_count_for(KERNEL_ADD),
        EXPECTED_MOE_ADD_COUNT,
        "moe decode layer must dispatch separate residual add {EXPECTED_MOE_ADD_COUNT} time(s)"
    );
    assert_eq!(
        rmsnorm_dispatch_count(&moe_cmd),
        EXPECTED_MOE_RMSNORM_COUNT,
        "moe decode layer must dispatch standalone rmsnorm {EXPECTED_MOE_RMSNORM_COUNT} time(s)"
    );
    let moe_total: usize = moe_cmd.shader_histogram().values().sum();
    assert_eq!(
        moe_total, EXPECTED_MOE_TOTAL_DISPATCHES,
        "moe decode layer total dispatches must match budget {EXPECTED_MOE_TOTAL_DISPATCHES}"
    );

    // 3. When LoRA disables in-place attention fusion (without taps), `fused_add_rms_norm` runs.
    let mut lora_model = make_dummy_model(Arc::clone(&ctx), &config);
    if let Some(layer0) = lora_model.layers.get_mut(DENSE_LAYER_INDEX)
        && let flm_model::AttentionModule::Kda(ref mut kda) = layer0.attention
    {
        let rank = 4usize;
        kda.q_lora = Some(
            flm_model::modules::lora::LoraDelta::new(
                "layers.0.self_attn.q_proj",
                kda.q_proj.in_features,
                kda.q_proj.out_features,
                vec![0.01_f32; rank * kda.q_proj.in_features],
                vec![0.01_f32; kda.q_proj.out_features * rank],
            )
            .expect("construct test q_lora delta"),
        );
    }
    let lora_weights = GraphWeights::upload(&lora_model).expect("upload LoRA weights");
    let lora_params = ForwardParams {
        weights: &lora_weights,
        ..params
    };
    let mut lora_cmd =
        CommandStream::recording(Arc::clone(&ctx)).expect("lora dense command stream");
    lora_model
        .record_layer(
            &mut lora_cmd,
            &lora_params,
            LayerIdx::new(DENSE_LAYER_INDEX),
        )
        .expect("record LoRA dense layer");
    assert_eq!(
        lora_cmd.dispatch_count_for(KERNEL_FUSED_ADD_RMS_NORM),
        EXPECTED_LORA_FUSED_ADD_RMS_NORM_COUNT,
        "LoRA dense decode layer must dispatch fused_add_rms_norm exactly once"
    );
}

#[test]
fn test_unfused_add_rmsnorm_regresses_dispatch_count_budget() {
    let Ok(c) = Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan context creation failed while {} is set",
            flm_testkit::gpu::ENV_REQUIRE_GPU
        );
        flm_testkit::gpu::warn_no_gpu();
        return;
    };
    let ctx: Arc<dyn ComputeDevice> = Arc::new(c);

    let spec = TinyBailingSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: FIXTURE_NUM_LAYERS,
        intermediate_size: FIXTURE_INTERMEDIATE_SIZE,
        ..Default::default()
    };
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyBailingSpec config parses");

    let model = make_dummy_model(Arc::clone(&ctx), &config);
    let kernels = KernelRegistry::new(Arc::clone(&ctx)).expect("KernelRegistry initialized");
    let mut state = ModelState::for_model(&model);
    state
        .allocate_device(ctx.as_ref(), DECODE_TOKEN_COUNT)
        .expect("Allocate state");

    let hidden_size = config.hidden_size;
    let vocab_size = config.vocab_size;

    let h_vec = vec![INITIAL_ACTIVATION_VALUE; hidden_size];
    let h_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &h_vec).expect("allocate h_buf");
    let arena =
        TypedBuffer::<u32>::storage(ctx.as_ref(), FIXTURE_ARENA_U32_COUNT).expect("allocate arena");
    let out_logits =
        TypedBuffer::<f32>::storage(ctx.as_ref(), vocab_size).expect("allocate out_logits");
    let clip_counter = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[INITIAL_CLIP_COUNTER])
        .expect("allocate clip_counter");

    let weights = GraphWeights::upload(&model).expect("Upload dummy weights");

    // Gate R mutation: unfused recording via active taps
    let tap_registry = TensorTapRegistry::new(Arc::clone(&ctx));
    let unfused_params = ForwardParams {
        kernels: &kernels,
        weights: &weights,
        state: &state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: None,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&clip_counter),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: Some(&tap_registry),
    };

    // 1. Unfused Dense decode layer records separate add and rms_norm, missing fused_add_rms_norm
    let mut unfused_dense_cmd =
        CommandStream::recording(Arc::clone(&ctx)).expect("unfused dense recording stream");
    model
        .record_layer(
            &mut unfused_dense_cmd,
            &unfused_params,
            LayerIdx::new(DENSE_LAYER_INDEX),
        )
        .expect("record unfused dense layer");

    assert_eq!(
        unfused_dense_cmd.dispatch_count_for(KERNEL_FUSED_ADD_RMS_NORM),
        EXPECTED_UNFUSED_FUSED_ADD_RMS_NORM_COUNT,
        "unfused recording must not dispatch fused_add_rms_norm"
    );
    assert_eq!(
        unfused_dense_cmd.dispatch_count_for(KERNEL_RMSNORM_QMV),
        EXPECTED_UNFUSED_DENSE_RMSNORM_QMV_COUNT,
        "unfused dense recording must not fuse rmsnorm_qmv"
    );
    assert_eq!(
        unfused_dense_cmd.dispatch_count_for(KERNEL_ADD),
        EXPECTED_UNFUSED_ADD_COUNT,
        "unfused recording must dispatch two separate add kernels"
    );
    assert_eq!(
        rmsnorm_dispatch_count(&unfused_dense_cmd),
        EXPECTED_UNFUSED_DENSE_RMSNORM_COUNT,
        "unfused recording must dispatch two separate rmsnorm kernels"
    );
    let unfused_dense_total: usize = unfused_dense_cmd.shader_histogram().values().sum();
    assert_eq!(
        unfused_dense_total, EXPECTED_UNFUSED_DENSE_TOTAL_DISPATCHES,
        "unfused dense total dispatches must match expected unfused count"
    );
    assert_eq!(
        unfused_dense_total - EXPECTED_DENSE_TOTAL_DISPATCHES,
        EXPECTED_UNFUSED_DENSE_REGRESSION_DELTA,
        "unfused dense recording regresses total dispatch budget by {EXPECTED_UNFUSED_DENSE_REGRESSION_DELTA}"
    );

    // 2. Unfused MoE decode layer records separate add and rms_norm, missing moe_combine_residual
    let mut unfused_moe_cmd =
        CommandStream::recording(Arc::clone(&ctx)).expect("unfused moe recording stream");
    model
        .record_layer(
            &mut unfused_moe_cmd,
            &unfused_params,
            LayerIdx::new(MOE_LAYER_INDEX),
        )
        .expect("record unfused moe layer");

    assert_eq!(
        unfused_moe_cmd.dispatch_count_for(KERNEL_FUSED_ADD_RMS_NORM),
        EXPECTED_UNFUSED_FUSED_ADD_RMS_NORM_COUNT,
        "unfused recording must not dispatch fused_add_rms_norm"
    );
    assert_eq!(
        unfused_moe_cmd.dispatch_count_for(KERNEL_RMSNORM_QMV),
        EXPECTED_UNFUSED_MOE_RMSNORM_QMV_COUNT,
        "unfused moe recording must only retain internal MLA rmsnorm_qmv"
    );
    assert_eq!(
        unfused_moe_cmd.dispatch_count_for(KERNEL_MOE_COMBINE_RESIDUAL),
        0,
        "unfused moe recording must not fuse moe_combine_residual"
    );
    assert_eq!(
        unfused_moe_cmd.dispatch_count_for(KERNEL_ADD),
        EXPECTED_UNFUSED_ADD_COUNT,
        "unfused recording must dispatch two separate add kernels"
    );
    assert_eq!(
        rmsnorm_dispatch_count(&unfused_moe_cmd),
        EXPECTED_UNFUSED_MOE_RMSNORM_COUNT,
        "unfused recording must dispatch three separate rmsnorm kernels"
    );
    let unfused_moe_total: usize = unfused_moe_cmd.shader_histogram().values().sum();
    assert_eq!(
        unfused_moe_total, EXPECTED_UNFUSED_MOE_TOTAL_DISPATCHES,
        "unfused moe total dispatches must match expected unfused count"
    );
    assert_eq!(
        unfused_moe_total - EXPECTED_MOE_TOTAL_DISPATCHES,
        EXPECTED_UNFUSED_MOE_REGRESSION_DELTA,
        "unfused moe recording regresses total dispatch budget by {EXPECTED_UNFUSED_MOE_REGRESSION_DELTA}"
    );
}

fn assert_attention_subspans_recorded(profiler: &DecodeProfiler) {
    let synthetic_results: Vec<(String, f64)> =
        (0..16).map(|i| (format!("q{i}"), f64::from(i))).collect();
    let summary = profiler.summarize(&synthetic_results);
    for key in ATTN_SUBSPAN_KEYS {
        assert!(
            summary.get(key).copied().expect("subspan key") >= 1.0,
            "expected positive duration for attention sub-span {key}"
        );
    }
    let subspan_sum = summary[KEY_ATTN_QKV_PROJ]
        + summary[KEY_ATTN_ROPE_KV]
        + summary[KEY_ATTN_CORE]
        + summary[KEY_ATTN_O_PROJ];
    assert!(
        (subspan_sum - summary[KEY_ATTENTION]).abs() <= 1e-9,
        "attention sub-spans must sum to total attention"
    );
}

fn verify_layer_zero_transfer_and_subspans(
    ctx: &Arc<dyn ComputeDevice>,
    kernels: &KernelRegistry,
    config_json: &str,
    layer_idx: usize,
    label: &str,
) {
    let cfg = ModelConfig::from_json_str(config_json).expect("model config parses");
    let model = make_dummy_model(Arc::clone(ctx), &cfg);
    let mut state = ModelState::for_model(&model);
    state
        .allocate_device(ctx.as_ref(), DECODE_TOKEN_COUNT)
        .expect("allocate device state");
    let weights = GraphWeights::upload(&model).expect("upload dummy weights");

    let h_buf = TypedBuffer::<f32>::storage_from(
        ctx.as_ref(),
        &vec![INITIAL_ACTIVATION_VALUE; cfg.hidden_size],
    )
    .expect("allocate h_buf");
    let arena =
        TypedBuffer::<u32>::storage(ctx.as_ref(), FIXTURE_ARENA_U32_COUNT).expect("allocate arena");
    let out_logits =
        TypedBuffer::<f32>::storage(ctx.as_ref(), cfg.vocab_size).expect("allocate out_logits");
    let clip_counter = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[INITIAL_CLIP_COUNTER])
        .expect("allocate clip_counter");
    let profiler = DecodeProfiler::new();

    let params = ForwardParams {
        kernels,
        weights: &weights,
        state: &state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: None,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&clip_counter),
        out_token_id: None,
        slot_pool: None,
        profiler: Some(&profiler),
        taps: None,
    };

    let mut cmd = CommandStream::recording(Arc::clone(ctx)).expect("command stream");
    model
        .record_layer(&mut cmd, &params, LayerIdx::new(layer_idx))
        .expect("record decode layer");

    assert_eq!(
        cmd.dispatch_count_for(ID_KV_CACHE_WRITE_F32.as_str()),
        EXPECTED_MOE_KV_CACHE_WRITE_COUNT,
        "{label} single-token decode must dispatch kv_cache_write_f32 instead of copy_buffer_offsets"
    );
    let copy_count = cmd
        .dispatch_access_log()
        .iter()
        .filter(|rec| rec.kernel_id.as_str() == "copy_buffer")
        .count();
    assert_eq!(
        copy_count, 0,
        "{label} single-token decode must record zero copy_buffer / Transfer operations"
    );
    assert_attention_subspans_recorded(&profiler);
}

#[test]
fn test_zero_transfer_barriers_in_decode() {
    let Ok(c) = Context::new() else {
        assert!(
            !flm_testkit::gpu::require_gpu_env(),
            "Vulkan context creation failed while {} is set",
            flm_testkit::gpu::ENV_REQUIRE_GPU
        );
        flm_testkit::gpu::warn_no_gpu();
        return;
    };
    let ctx: Arc<dyn ComputeDevice> = Arc::new(c);
    let kernels = KernelRegistry::new(Arc::clone(&ctx)).expect("KernelRegistry initialized");

    let bailing_spec = TinyBailingSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: FIXTURE_NUM_LAYERS,
        intermediate_size: FIXTURE_INTERMEDIATE_SIZE,
        ..Default::default()
    };
    verify_layer_zero_transfer_and_subspans(
        &ctx,
        &kernels,
        &bailing_spec.config_json_string(),
        MOE_LAYER_INDEX,
        "GQA",
    );

    let mla_spec = TinyDeepSeekSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: 1,
        ..Default::default()
    };
    verify_layer_zero_transfer_and_subspans(
        &ctx,
        &kernels,
        &mla_spec.config_json_string(),
        0,
        "MLA",
    );
}
