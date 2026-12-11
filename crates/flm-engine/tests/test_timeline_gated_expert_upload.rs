// verification-level: V5
//! Acceptance test for `L100.C.4`: Timeline-semaphore gated expert uploads (Vulkan).
//!
//! Verifies that on the Vulkan decode path with a miss on every MoE layer:
//! 1. The missing-half routed dispatch is queued with a wait on a `TimelineSemaphore` value
//!    that the `IoPool` worker signals from the host (`vkSignalSemaphore`) when the bundle
//!    `memcpy` lands in `VulkanSlotPool`.
//! 2. The driver thread no longer blocks in `complete_layer_residency_repairs` inside the
//!    layer loop and records the following layers immediately (`0` fences during the layer loop).
//! 3. Host blocking waits per token == `1` (`fences_per_token == 1`, `per_layer_waits == 0`,
//!    `wait_tickets` calls == `0`).
//! 4. Output logits are identical (`max_diff <= 1e-4`) against the fully-resident reference path,
//!    even when the target slot in `VulkanSlotPool` is zeroed out prior to the `IoPool` transfer.
//! 5. No `wait_tickets` call occurs between `record_moe_router` and the token-end wait (`IoPool::call_log`).
//!
//! Peak RSS budget: < 64 MiB (tiny 3-layer synthetic model with `hidden_size = 64`, `num_experts = 4`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_engine::{
    DecodeStageProfile, SamplingOptions, SessionState, decode_step_native,
    decode_step_with_stage_profile,
    state_machine::{DecodeStateMachine, DecodeStep},
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
};
use flm_safetensors::SafeTensors;
use flm_stream::{
    ExpertBundleRef, ExpertStore, IoPool, IoPoolCall, NamingScheme, PrefetchCoordinator,
    ResidencyManager, SlotPool, StreamOptions, UploadTimelineGate, VulkanSlotPool,
};
use flm_testkit::TinyModelSpec;
use gpu_compute::{ComputeDevice, MailboxSupport, vulkan::Context};
use serde_json::json;

const TEST_SEED_C4: u64 = 0x5EED_C400_1004;
const TEST_NUM_LAYERS: usize = 3;
const NUM_EXPERTS_PER_LAYER: usize = 4;
const TOP_K: usize = 2;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_INTERMEDIATE_SIZE: usize = 128;
const TEST_GROUP_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 256;
const TEST_TOKEN_ID: u32 = 23;
const TOTAL_SLOTS: usize = 16;
const IO_WORKER_THREADS: usize = 2;
const GREEDY_TEMPERATURE: f32 = 0.0;
const LOGIT_MAX_DIFF_TOLERANCE: f32 = 1e-4;
const EXPECTED_MOE_MISS_LAYERS: usize = 2;
const EXPECTED_HOST_BLOCKING_WAITS_PER_TOKEN: usize = 1;

/// Build an in-memory `ExpertStore` containing the exact per-expert quantized weight/scale/bias
/// tensors (`PerExpertLayers` naming) extracted from `model.layers`.
fn build_expert_store_from_model(model: &Model) -> Arc<ExpertStore> {
    let mut header_map = serde_json::Map::new();
    let mut data_buf = Vec::new();

    let mut append_tensor = |name: String, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
        let start = data_buf.len();
        data_buf.extend_from_slice(bytes);
        let end = data_buf.len();
        let _prev = header_map.insert(
            name,
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    };

    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let bundle = expert.as_bundle_ref();
            let prefix = format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}");

            append_tensor(
                format!("{prefix}.gate_proj.weight"),
                "U32",
                vec![bundle.gate_w.len().div_euclid(4), 1],
                bundle.gate_w,
            );
            append_tensor(
                format!("{prefix}.gate_proj.scales"),
                "BF16",
                vec![bundle.gate_s.len().div_euclid(2), 1],
                bundle.gate_s,
            );
            append_tensor(
                format!("{prefix}.gate_proj.biases"),
                "BF16",
                vec![bundle.gate_b.len().div_euclid(2), 1],
                bundle.gate_b,
            );

            append_tensor(
                format!("{prefix}.up_proj.weight"),
                "U32",
                vec![bundle.up_w.len().div_euclid(4), 1],
                bundle.up_w,
            );
            append_tensor(
                format!("{prefix}.up_proj.scales"),
                "BF16",
                vec![bundle.up_s.len().div_euclid(2), 1],
                bundle.up_s,
            );
            append_tensor(
                format!("{prefix}.up_proj.biases"),
                "BF16",
                vec![bundle.up_b.len().div_euclid(2), 1],
                bundle.up_b,
            );

            append_tensor(
                format!("{prefix}.down_proj.weight"),
                "U32",
                vec![bundle.down_w.len().div_euclid(4), 1],
                bundle.down_w,
            );
            append_tensor(
                format!("{prefix}.down_proj.scales"),
                "BF16",
                vec![bundle.down_s.len().div_euclid(2), 1],
                bundle.down_s,
            );
            append_tensor(
                format!("{prefix}.down_proj.biases"),
                "BF16",
                vec![bundle.down_b.len().div_euclid(2), 1],
                bundle.down_b,
            );
        }
    }

    let header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header_map)).expect("serialize header");
    let header_len = header_bytes.len() as u64;
    let mut raw = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
    raw.extend_from_slice(&header_len.to_le_bytes());
    raw.extend_from_slice(&header_bytes);
    raw.extend_from_slice(&data_buf);

    let st = SafeTensors::from_bytes(raw).expect("SafeTensors::from_bytes must parse");
    Arc::new(ExpertStore::with_naming(
        Arc::new(st),
        NamingScheme::PerExpertLayers,
    ))
}

fn create_streaming_model_and_context() -> (
    Arc<Context>,
    Arc<dyn ComputeDevice>,
    ModelConfig,
    Model,
    Arc<ExpertStore>,
) {
    let vk_ctx = Arc::new(Context::new().expect("Vulkan Context::new must succeed"));
    let vk_ctx_for_dev: Arc<Context> = Arc::clone(&vk_ctx);
    let ctx: Arc<dyn ComputeDevice> = vk_ctx_for_dev;
    assert_eq!(
        ctx.caps().mailbox_support,
        MailboxSupport::PersistentlyMapped,
        "Vulkan context must support PersistentlyMapped mailbox"
    );

    let spec = TinyModelSpec {
        num_layers: TEST_NUM_LAYERS,
        num_experts: NUM_EXPERTS_PER_LAYER,
        hidden_size: TEST_HIDDEN_SIZE,
        intermediate_size: TEST_INTERMEDIATE_SIZE,
        group_size: TEST_GROUP_SIZE,
        vocab_size: TEST_VOCAB_SIZE,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts = NUM_EXPERTS_PER_LAYER;
    config.num_experts_per_tok = TOP_K;

    let mut model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&ctx),
        &config,
        TEST_SEED_C4,
    );
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS_PER_LAYER;
            moe.top_k = TOP_K;
        }
    }
    let expert_store = build_expert_store_from_model(&model);

    (vk_ctx, ctx, config, model, expert_store)
}

fn populate_all_slots(model: &Model, pool: &Arc<dyn SlotPool>) -> ResidencyManager {
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    residency
        .set_layer_partitions(pool.max_window_slots())
        .expect("set_layer_partitions must succeed");
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(moe) = &layer.mlp {
            let l_idx = LayerIdx::new(layer_idx);
            let partition_base = residency
                .layer_partition(l_idx)
                .map_or(0, |p| p.base().get());
            for (expert_idx, expert) in moe.experts.iter().enumerate() {
                let slot_id = SlotId::new(partition_base + expert_idx);
                let written = pool
                    .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                    .expect("write_slot_bundle must succeed");
                assert!(written > 0);
                residency.mark_resident(l_idx, ExpertId::new(expert_idx), slot_id);
            }
        }
    }
    residency
}

fn overwrite_slot_with_zeros(model: &Model, pool: &Arc<dyn SlotPool>, slot_id: SlotId) {
    for layer in &model.layers {
        if let MlpModule::Moe(moe) = &layer.mlp
            && let Some(first_expert) = moe.experts.first()
        {
            let template = first_expert.as_bundle_ref();
            let zero_gate_w = vec![0u8; template.gate_w.len()];
            let zero_gate_s = vec![0u8; template.gate_s.len()];
            let zero_gate_b = vec![0u8; template.gate_b.len()];
            let zero_up_w = vec![0u8; template.up_w.len()];
            let zero_up_s = vec![0u8; template.up_s.len()];
            let zero_up_b = vec![0u8; template.up_b.len()];
            let zero_down_w = vec![0u8; template.down_w.len()];
            let zero_down_s = vec![0u8; template.down_s.len()];
            let zero_down_b = vec![0u8; template.down_b.len()];
            let zero_bundle = ExpertBundleRef {
                gate_w: &zero_gate_w,
                gate_s: &zero_gate_s,
                gate_b: &zero_gate_b,
                up_w: &zero_up_w,
                up_s: &zero_up_s,
                up_b: &zero_up_b,
                down_w: &zero_down_w,
                down_s: &zero_down_s,
                down_b: &zero_down_b,
                bit_width: template.bit_width,
            };
            let written = pool
                .write_slot_bundle(slot_id, &zero_bundle)
                .expect("zero slot write must succeed");
            assert!(written > 0);
            return;
        }
    }
}

#[test]
fn test_timeline_gated_expert_upload_miss_every_moe_layer() -> Result<(), Box<dyn std::error::Error>>
{
    let _guard = flm_testkit::gpu::serial_guard();
    let (vk_ctx, ctx, config, model, expert_store) = create_streaming_model_and_context();

    let stream_options = StreamOptions {
        slots: TOTAL_SLOTS,
        ..Default::default()
    };
    let slot_bytes = model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options_with_slot_size(ctx.as_ref(), &stream_options, slot_bytes)
            .expect("VulkanSlotPool allocation must succeed"),
    );

    // 1. Run reference decode step with 100% residency to capture ground-truth logits and routed experts
    let mut ref_residency = populate_all_slots(&model, &pool);
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(_) = &layer.mlp {
            let _evicted = ref_residency.evict_expert(LayerIdx::new(layer_idx), ExpertId::new(0));
        }
    }
    let mut ref_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(ref_residency);
    ref_state
        .ensure_gpu_state(&model)
        .expect("ensure_gpu_state on ref_state");
    let mut ref_logits = vec![0.0f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_ID, &mut ref_state, &mut ref_logits)?;
    let mut model = model;
    model.expert_store = Some(Arc::clone(&expert_store));

    // 2. Evict a routed expert on EVERY MoE layer (Layer 1 and Layer 2) and zero out its VRAM slot
    let mut test_residency = populate_all_slots(&model, &pool);
    let mut moe_layer_indices = Vec::new();
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(_) = &layer.mlp {
            moe_layer_indices.push(layer_idx);
            let routed = ref_state
                .model_state
                .prev_topk
                .get(layer_idx)
                .and_then(|opt| opt.as_deref())
                .expect("MoE layer must record topk");
            let evicted_expert = ExpertId::new(routed[0]);
            let l_idx = LayerIdx::new(layer_idx);
            let old_slot = test_residency
                .get_resident_slot(l_idx, evicted_expert)
                .expect("routed expert must initially have a resident slot");
            assert!(
                test_residency.evict_expert(l_idx, evicted_expert),
                "Evicting routed expert {} on layer {layer_idx} must succeed",
                routed[0]
            );
            overwrite_slot_with_zeros(&model, &pool, old_slot);
        }
    }
    assert_eq!(
        moe_layer_indices.len(),
        EXPECTED_MOE_MISS_LAYERS,
        "Model must have {EXPECTED_MOE_MISS_LAYERS} MoE layers"
    );

    // 3. Attach UploadTimelineGate and IoPool to PrefetchCoordinator
    let timeline_sem = Arc::new(
        vk_ctx
            .timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)
            .expect("Vulkan timeline semaphore creation must succeed"),
    );
    let gate = Arc::new(UploadTimelineGate::new(Arc::clone(&timeline_sem)));
    let io_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        IO_WORKER_THREADS,
    ));
    io_pool.attach_upload_gate(Arc::clone(&gate));
    io_pool.clear_call_log();

    let mut coordinator = PrefetchCoordinator::new(
        test_residency,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_options,
    );
    coordinator
        .set_routing_top_k(TOP_K)
        .expect("set_routing_top_k");

    let mut test_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&io_pool))
        .with_coordinator(coordinator);
    test_state
        .ensure_gpu_state(&model)
        .expect("ensure_gpu_state on test_state");
    test_state.set_sampling_options(SamplingOptions {
        temperature: GREEDY_TEMPERATURE,
        top_k: Some(1),
        top_p: None,
        repetition_penalty: None,
        seed: None,
        greedy: true,
        ..Default::default()
    });

    // 4. Execute decode step with a miss on every MoE layer
    let mut test_logits = vec![0.0f32; config.vocab_size];
    let profile: DecodeStageProfile =
        decode_step_with_stage_profile(&model, TEST_TOKEN_ID, &mut test_state, &mut test_logits)?;

    // Assertion 1: Host blocking waits per token == 1 on the Vulkan path with a miss on every MoE layer
    let fences_per_token = profile.fences_per_token();
    let call_log = io_pool.call_log();
    let wait_tickets_calls = call_log
        .iter()
        .filter(|c| {
            matches!(
                c,
                IoPoolCall::WaitTickets { .. } | IoPoolCall::WaitTicketsAsync { .. }
            )
        })
        .count();
    let submit_batch_calls = call_log
        .iter()
        .filter(|c| matches!(c, IoPoolCall::SubmitBatch { .. }))
        .count();
    let host_blocking_waits = fences_per_token + wait_tickets_calls;

    assert_eq!(
        fences_per_token, EXPECTED_HOST_BLOCKING_WAITS_PER_TOKEN,
        "Fences per token with timeline-gated expert uploads must be {EXPECTED_HOST_BLOCKING_WAITS_PER_TOKEN}, got {fences_per_token}"
    );
    assert_eq!(
        wait_tickets_calls, 0,
        "IoPool::wait_tickets must never be called when UploadTimelineGate is active, call_log={call_log:?}"
    );
    assert_eq!(
        host_blocking_waits, EXPECTED_HOST_BLOCKING_WAITS_PER_TOKEN,
        "Total host blocking waits per token must be {EXPECTED_HOST_BLOCKING_WAITS_PER_TOKEN}, got {host_blocking_waits}"
    );
    assert_eq!(
        submit_batch_calls, EXPECTED_MOE_MISS_LAYERS,
        "IoPool::submit_batch must be called once per MoE miss layer ({EXPECTED_MOE_MISS_LAYERS}), got {submit_batch_calls}"
    );
    assert_eq!(
        timeline_sem.host_signal_count(),
        EXPECTED_MOE_MISS_LAYERS as u64,
        "TimelineSemaphore must be signaled from host by IoPool workers once per MoE miss layer"
    );
    assert_eq!(
        gate.current_value(),
        EXPECTED_MOE_MISS_LAYERS as u64,
        "UploadTimelineGate counter must reach {EXPECTED_MOE_MISS_LAYERS}"
    );

    // Assertion 2: Identical output logits versus full residency
    let mut max_diff = 0.0f32;
    for (a, b) in test_logits.iter().zip(ref_logits.iter()) {
        assert!(a.is_finite(), "Output logit must be finite");
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= LOGIT_MAX_DIFF_TOLERANCE,
        "Timeline-gated MoE upload logits must match reference within {LOGIT_MAX_DIFF_TOLERANCE}, got max_diff={max_diff}"
    );

    Ok(())
}

#[test]
fn test_no_wait_tickets_between_record_moe_router_and_token_end_wait()
-> Result<(), Box<dyn std::error::Error>> {
    let _guard = flm_testkit::gpu::serial_guard();
    let (vk_ctx, ctx, config, model, expert_store) = create_streaming_model_and_context();

    let stream_options = StreamOptions {
        slots: TOTAL_SLOTS,
        ..Default::default()
    };
    let slot_bytes = model.expert_bundle_bytes();
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options_with_slot_size(ctx.as_ref(), &stream_options, slot_bytes)
            .expect("VulkanSlotPool allocation must succeed"),
    );

    // Run reference decode step to find routed experts on every MoE layer
    let mut ref_residency = populate_all_slots(&model, &pool);
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(_) = &layer.mlp {
            let _evicted = ref_residency.evict_expert(LayerIdx::new(layer_idx), ExpertId::new(0));
        }
    }
    let mut ref_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_residency(ref_residency);
    ref_state.ensure_gpu_state(&model)?;
    let mut ref_logits = vec![0.0f32; config.vocab_size];
    decode_step_native(&model, TEST_TOKEN_ID, &mut ref_state, &mut ref_logits)?;
    let mut model = model;
    model.expert_store = Some(Arc::clone(&expert_store));

    // Evict a routed expert on every MoE layer
    let mut test_residency = populate_all_slots(&model, &pool);
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if let MlpModule::Moe(_) = &layer.mlp {
            let routed = ref_state.model_state.prev_topk[layer_idx]
                .as_deref()
                .expect("topk recorded");
            let evicted_expert = ExpertId::new(routed[0]);
            let l_idx = LayerIdx::new(layer_idx);
            let old_slot = test_residency
                .get_resident_slot(l_idx, evicted_expert)
                .expect("slot");
            assert!(test_residency.evict_expert(l_idx, evicted_expert));
            overwrite_slot_with_zeros(&model, &pool, old_slot);
        }
    }

    let timeline_sem = Arc::new(vk_ctx.timeline_semaphore(UploadTimelineGate::INITIAL_VALUE)?);
    let gate = Arc::new(UploadTimelineGate::new(Arc::clone(&timeline_sem)));
    let io_pool = Arc::new(IoPool::new(
        Arc::clone(&expert_store),
        Arc::clone(&pool),
        IO_WORKER_THREADS,
    ));
    io_pool.attach_upload_gate(Arc::clone(&gate));
    io_pool.clear_call_log();

    let mut coordinator = PrefetchCoordinator::new(
        test_residency,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_options,
    );
    coordinator.set_routing_top_k(TOP_K)?;

    let mut test_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_io_pool(Arc::clone(&io_pool))
        .with_coordinator(coordinator);
    test_state.ensure_gpu_state(&model)?;
    test_state.set_sampling_options(SamplingOptions {
        temperature: GREEDY_TEMPERATURE,
        top_k: Some(1),
        top_p: None,
        repetition_penalty: None,
        seed: None,
        greedy: true,
        ..Default::default()
    });

    let mut test_logits = vec![0.0f32; config.vocab_size];
    let mut sm = DecodeStateMachine::new(&model, TEST_TOKEN_ID, &mut test_state, &mut test_logits)?;

    // Step through the entire layer loop (all Record(l) and AwaitRouting(l) steps) stopping right before AwaitToken!
    while !matches!(sm.step, DecodeStep::AwaitToken | DecodeStep::Done(_)) {
        match sm.step {
            DecodeStep::Record(_) => sm.advance_record()?,
            DecodeStep::AwaitRouting(layer) => sm.wait_routing_sync(layer)?,
            DecodeStep::AwaitToken | DecodeStep::Done(_) => break,
        }
    }

    // Verify state right before the token-end wait (`AwaitToken`):
    assert_eq!(
        sm.step,
        DecodeStep::AwaitToken,
        "Driver must reach DecodeStep::AwaitToken after recording all layers"
    );
    assert_eq!(
        sm.stage_profile().fences_per_token(),
        0,
        "Zero host fences may occur during the layer loop before AwaitToken"
    );

    let pre_token_wait_log = io_pool.call_log();
    let pre_token_wait_tickets = pre_token_wait_log
        .iter()
        .filter(|c| {
            matches!(
                c,
                IoPoolCall::WaitTickets { .. } | IoPoolCall::WaitTicketsAsync { .. }
            )
        })
        .count();
    let pre_token_submits = pre_token_wait_log
        .iter()
        .filter(|c| matches!(c, IoPoolCall::SubmitBatch { .. }))
        .count();

    assert_eq!(
        pre_token_wait_tickets, 0,
        "No wait_tickets call may occur between record_moe_router and the token-end wait: {pre_token_wait_log:?}"
    );
    assert_eq!(
        pre_token_submits, EXPECTED_MOE_MISS_LAYERS,
        "All {EXPECTED_MOE_MISS_LAYERS} MoE layer repair batches must be submitted before AwaitToken"
    );

    // Now execute the single token-end wait (`wait_token_sync`)
    sm.wait_token_sync()?;
    let final_profile = sm.stage_profile();
    drop(sm);

    assert_eq!(
        final_profile.fences_per_token(),
        EXPECTED_HOST_BLOCKING_WAITS_PER_TOKEN,
        "Exactly 1 host fence wait must occur at token end"
    );

    let mut max_diff = 0.0f32;
    for (a, b) in test_logits.iter().zip(ref_logits.iter()) {
        let diff = (a - b).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= LOGIT_MAX_DIFF_TOLERANCE,
        "Logits must match reference within tolerance, got max_diff={max_diff}"
    );

    Ok(())
}

const REAL_WEIGHTS_ENV_VAR: &str = "FLM_TEST_REAL_WEIGHTS";
const REAL_MOE_MODEL_DIR_ENV_VAR: &str = "FLM_REAL_MOE_MODEL_DIR";
const REAL_WEIGHTS_RESIDENT_SLOTS: usize = 2944;
const REAL_WEIGHTS_STREAMED_SLOTS_SMALL: usize = 300;
const REAL_WEIGHTS_STREAMED_SLOTS_MEDIUM: usize = 544;
const REAL_WEIGHTS_MAX_TOKENS: usize = 32;
const REAL_WEIGHTS_SEED: u64 = 42;
const REAL_WEIGHTS_PROMPT: &str = "What is the capital of France? Answer in one short sentence.";

fn resolve_real_moe_model_dir() -> std::path::PathBuf {
    if let Some(dir) = std::env::var_os(REAL_MOE_MODEL_DIR_ENV_VAR) {
        return std::path::PathBuf::from(dir);
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b")
}

fn run_real_weights_vulkan_greedy(
    model_dir: &std::path::Path,
    slots: usize,
    expect_resident: bool,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let vk_ctx: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let stream_options = StreamOptions {
        slots,
        slot_sizing: flm_stream::SlotSizingPolicy::Explicit,
        warm_on_start: false,
        ..Default::default()
    };
    let engine =
        flm_engine::Engine::load_with_arch_and_options(vk_ctx, model_dir, None, stream_options)?;
    assert_eq!(
        engine.is_fully_resident(),
        expect_resident,
        "Engine::is_fully_resident mismatch for slots={slots}"
    );
    if !expect_resident {
        let io_pool = engine
            .io_pool
            .as_ref()
            .expect("Streamed Vulkan engine must allocate an IoPool");
        assert!(
            io_pool.upload_gate().is_some(),
            "Streamed Vulkan engine must attach UploadTimelineGate (slots={slots})"
        );
    }

    let prompt_tokens = engine.tokenizer.encode(REAL_WEIGHTS_PROMPT, true)?;
    let gen_cfg = flm_common::GenerationConfig {
        temperature: 0.0,
        ..flm_common::GenerationConfig::default()
    };
    let generator = engine.generator(
        &prompt_tokens,
        Some(&gen_cfg),
        Some(REAL_WEIGHTS_MAX_TOKENS),
        Some(REAL_WEIGHTS_SEED),
        true,
    )?;
    let mut generated = Vec::with_capacity(REAL_WEIGHTS_MAX_TOKENS);
    for token_res in generator {
        generated.push(token_res?);
    }

    if !expect_resident
        && let Some(io_pool) = &engine.io_pool
        && let Some(gate) = io_pool.upload_gate()
    {
        assert!(
            gate.current_value() > 0,
            "UploadTimelineGate must signal at least one streamed batch for slots={slots}"
        );
    }
    Ok(generated)
}

#[test]
fn test_real_weights_vulkan_gated_matches_resident_across_slot_counts()
-> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os(REAL_WEIGHTS_ENV_VAR).is_none_or(|v| v != "1") {
        return Ok(());
    }
    let _guard = flm_testkit::gpu::serial_guard();
    let model_dir = resolve_real_moe_model_dir();
    assert!(
        model_dir.join("config.json").is_file(),
        "FLM_TEST_REAL_WEIGHTS=1 requires an MoE checkpoint at {}",
        model_dir.display()
    );

    let resident_tokens =
        run_real_weights_vulkan_greedy(&model_dir, REAL_WEIGHTS_RESIDENT_SLOTS, true)?;
    assert!(
        !resident_tokens.is_empty(),
        "Resident reference run must emit tokens"
    );

    for &slots in &[
        REAL_WEIGHTS_STREAMED_SLOTS_SMALL,
        REAL_WEIGHTS_STREAMED_SLOTS_MEDIUM,
    ] {
        let gated_tokens = run_real_weights_vulkan_greedy(&model_dir, slots, false)?;
        assert_eq!(
            gated_tokens, resident_tokens,
            "Vulkan timeline-gated greedy output at slots={slots} diverged from resident ({REAL_WEIGHTS_RESIDENT_SLOTS} slots)"
        );
    }
    Ok(())
}
