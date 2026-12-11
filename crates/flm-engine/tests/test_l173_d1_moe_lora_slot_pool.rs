// verification-level: V5
//! V5 integration suite for `L173.D.1` (Part 1):
//! `SlotPool`-streamed `MoeBlock` GPU `LoRA` canonical `ExpertId` indexing across
//! `DecodeStateMachine` (`miss_mask != 0` ordered & non-ordered miss repair, `miss_mask == 0`
//! hit, and `DecodeReplayCache` secondary command-buffer replay hit) when `SlotId != ExpertId`
//! and `SlotId >= num_experts`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, Error, ExpertId, LayerIdx, Result, Shape, SlotId};
use flm_engine::{
    SessionState,
    decode::{
        decode_step, decode_step_native,
        replay::{
            dispatches_recorded_last_step, reset_decode_replay_cache, set_decode_replay_enabled,
        },
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    KdaAttention, ModelConfig, QuantLinear, RmsNorm,
    constants::KDA_CONV_KERNEL_SIZE,
    model::{
        AttentionModule, ForwardParams, MlpModule, Model,
        graph_weights::{ExpertResidency, GraphWeights},
        record::MissingRoutedMoeArgs,
    },
    modules::{
        kda::{KdaCpuWeights, KdaProjections},
        lora::{LoraDelta, PagedExpertLoraBank},
    },
};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use flm_stream::{
    ExpertBundleRef, ExpertStore, IoPool, NamingScheme, PrefetchCoordinator, Residency,
    ResidencyManager, SlotPool, StreamOptions, VulkanSlotPool,
};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

const MOE_HIDDEN_SIZE: usize = 256;
const MOE_TOP_K: usize = 2;
const MOE_VOCAB_SIZE: usize = 128;
const HIGH_SLOT_POOL_SLOTS: usize = 56;
const HIGH_SLOT_BASE_OFFSET: usize = 0;
const LORA_RANK: usize = 4;
const LORA_SCALE: f32 = 3.5;
const TEST_TOKEN_A: u32 = 17;
const TEST_TOKEN_B: u32 = 41;
const MIN_LORA_LOGIT_SHIFT: f32 = 0.05;
const GPU_CPU_LOGIT_REL_L2_TOL: f64 = flm_testkit::TOL_MLX_FORWARD_LOGITS;
const STATIC_VS_SLOTPOOL_EXACT_TOL: f32 = 1e-5;
const REPLAY_EXACT_TOL: f32 = 1e-6;

const MOE_TEST_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeForCausalLM"],
  "model_type": "bailing_moe",
  "eos_token_id": 2,
  "hidden_act": "silu",
  "hidden_size": 256,
  "intermediate_size": 128,
  "moe_intermediate_size": 128,
  "moe_shared_expert_intermediate_size": 128,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "head_dim": 64,
  "vocab_size": 128,
  "max_position_embeddings": 128,
  "num_experts": 16,
  "num_experts_per_tok": 2,
  "n_group": 8,
  "topk_group": 4,
  "topk_method": "noaux_tc",
  "score_function": "sigmoid",
  "routed_scaling_factor": 2.5,
  "norm_topk_prob": true,
  "first_k_dense_replace": 1,
  "layer_group_size": 4,
  "q_lora_rank": 64,
  "kv_lora_rank": 64,
  "qk_head_dim": 128,
  "qk_nope_head_dim": 64,
  "qk_rope_head_dim": 64,
  "rotary_dim": 64,
  "v_head_dim": 64,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0
}"#;

fn compute_err(err: impl std::fmt::Display) -> Error {
    Error::Compute(err.to_string())
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

fn attach_distinct_routed_expert_loras(model: &mut Model) -> Result<()> {
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let MlpModule::Moe(ref mut moe) = layer.mlp else {
            continue;
        };
        let hidden = moe.hidden_size;
        let num_experts = moe.num_experts;
        let router_gate_lora = LoraDelta::new_router_gate(
            format!("model.layers.{layer_idx}.mlp.gate.weight"),
            hidden,
            num_experts,
            0.0,
            vec![0.0_f32; LORA_RANK * hidden],
            vec![0.0_f32; num_experts * LORA_RANK],
        )?;
        let mut expert_adapters = Vec::with_capacity(num_experts);
        for exp_idx in 0..num_experts {
            let sign = if (exp_idx + layer_idx).is_multiple_of(2) {
                1.0_f32
            } else {
                -1.0_f32
            };
            let mag = 0.18_f32 + f32::from(u8::try_from(exp_idx).map_err(compute_err)?) * 0.09_f32;
            let mut lora_a = vec![0.0_f32; LORA_RANK * hidden];
            let mut lora_b = vec![0.0_f32; hidden * LORA_RANK];
            for (i, slot) in lora_a.iter_mut().enumerate() {
                let phase = f32::from(u16::try_from((i + exp_idx * 13) % 29).map_err(compute_err)?);
                *slot = sign * mag * ((phase - 14.0) * 0.11).sin();
            }
            for (i, slot) in lora_b.iter_mut().enumerate() {
                let phase = f32::from(
                    u16::try_from((i + exp_idx * 19 + layer_idx * 7) % 31).map_err(compute_err)?,
                );
                *slot = mag * ((phase - 15.0) * 0.13).cos();
            }
            expert_adapters.push(LoraDelta::new_paged_expert(
                format!("model.layers.{layer_idx}.mlp.experts.{exp_idx}.down_proj"),
                exp_idx,
                hidden,
                hidden,
                LORA_SCALE,
                lora_a,
                lora_b,
            )?);
        }
        moe.set_paged_lora_bank(Some(PagedExpertLoraBank {
            layer_idx,
            hidden_size: hidden,
            num_experts,
            top_k: moe.top_k,
            router_gate_lora,
            expert_adapters,
        }));
    }
    Ok(())
}

fn build_expert_store_safetensors(model: &Model) -> Result<Arc<ExpertStore>> {
    struct RawEntry<'a> {
        name: String,
        dtype: DType,
        rows: usize,
        bytes: &'a [u8],
    }

    let mut entries: Vec<RawEntry<'_>> = Vec::new();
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
    let mut writer = SafeTensorsWriter::new(&mut cursor, decls, BTreeMap::new())?;
    for entry in &entries {
        writer.write_tensor(&entry.name, entry.bytes)?;
    }
    let receipt = writer.finish()?;
    assert_eq!(receipt.tensor_offsets.len(), entries.len());
    let st = SafeTensors::from_bytes(cursor.into_inner())?;
    Ok(Arc::new(ExpertStore::with_naming(
        Arc::new(st),
        NamingScheme::PerExpertLayers,
    )))
}

/// Place Layer 1's experts at identity low `SlotId == ExpertId` (`0..num_experts`) as the exact
/// GPU reference where `SlotId` and `ExpertId` coincide.
fn populate_identity_low_slots(
    model: &Model,
    pool: &Arc<dyn SlotPool>,
) -> Result<ResidencyManager> {
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        let l_idx = LayerIdx::new(layer_idx);
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let slot_id = SlotId::new(exp_idx);
            let written = pool
                .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                .map_err(compute_err)?;
            assert!(written > 0);
            residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot_id);
        }
    }
    Ok(residency)
}

/// Place every MoE layer's experts at reversed, high `SlotId`s (`>= num_experts`) so `SlotId != ExpertId`
/// and every assigned `SlotId` is strictly `>= MOE_NUM_EXPERTS`.
fn populate_permuted_high_slots(
    model: &Model,
    pool: &Arc<dyn SlotPool>,
) -> Result<ResidencyManager> {
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(model);
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        let l_idx = LayerIdx::new(layer_idx);
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let reversed = moe.num_experts.saturating_sub(1).saturating_sub(exp_idx);
            let high_slot =
                HIGH_SLOT_BASE_OFFSET + layer_idx.saturating_mul(moe.num_experts) + reversed;
            assert!(
                high_slot >= moe.num_experts,
                "Assigned slot {high_slot} must be >= num_experts ({}) to catch SlotId-indexed LoRA bugs",
                moe.num_experts
            );
            let slot_id = SlotId::new(high_slot);
            let written = pool
                .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                .map_err(compute_err)?;
            assert!(written > 0);
            residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot_id);
        }
    }
    Ok(residency)
}

fn zero_slot(model: &Model, pool: &Arc<dyn SlotPool>, slot_id: SlotId) -> Result<()> {
    for layer in &model.layers {
        if let MlpModule::Moe(ref moe) = layer.mlp
            && let Some(first_expert) = moe.experts.first()
        {
            let tpl = first_expert.as_bundle_ref();
            let zg = vec![0_u8; tpl.gate_w.len()];
            let zgs = vec![0_u8; tpl.gate_s.len()];
            let zgb = vec![0_u8; tpl.gate_b.len()];
            let zu = vec![0_u8; tpl.up_w.len()];
            let zus = vec![0_u8; tpl.up_s.len()];
            let zub = vec![0_u8; tpl.up_b.len()];
            let zd = vec![0_u8; tpl.down_w.len()];
            let zds = vec![0_u8; tpl.down_s.len()];
            let zdb = vec![0_u8; tpl.down_b.len()];
            let zero_bundle = ExpertBundleRef {
                gate_w: &zg,
                gate_s: &zgs,
                gate_b: &zgb,
                up_w: &zu,
                up_s: &zus,
                up_b: &zub,
                down_w: &zd,
                down_s: &zds,
                down_b: &zdb,
                bit_width: tpl.bit_width,
            };
            let written = pool
                .write_slot_bundle(slot_id, &zero_bundle)
                .map_err(compute_err)?;
            assert!(written > 0);
            return Ok(());
        }
    }
    Ok(())
}

fn build_base_kda_moe_model(ctx: &Arc<dyn ComputeDevice>, config: &ModelConfig) -> Model {
    let mut m = build_seeded_random_model(Arc::clone(ctx), config, 0x5EED_173D_0001);
    for layer in &mut m.layers {
        layer.attention = AttentionModule::Kda(KdaAttention::new(
            KdaProjections {
                q_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, MOE_HIDDEN_SIZE),
                k_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, MOE_HIDDEN_SIZE),
                v_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, MOE_HIDDEN_SIZE),
                f_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, MOE_HIDDEN_SIZE),
                b_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, 4),
                g_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, MOE_HIDDEN_SIZE),
                o_proj: QuantLinear::zeros(MOE_HIDDEN_SIZE, MOE_HIDDEN_SIZE),
            },
            KdaCpuWeights {
                q_conv_weight: vec![0.0_f32; MOE_HIDDEN_SIZE * KDA_CONV_KERNEL_SIZE],
                k_conv_weight: vec![0.0_f32; MOE_HIDDEN_SIZE * KDA_CONV_KERNEL_SIZE],
                v_conv_weight: vec![0.0_f32; MOE_HIDDEN_SIZE * KDA_CONV_KERNEL_SIZE],
                a_log: vec![0.0_f32; 4],
                dt_bias: vec![0.0_f32; MOE_HIDDEN_SIZE],
                o_norm: RmsNorm::unity(64),
            },
        ));
    }
    Model::new(
        Arc::clone(ctx),
        config.clone(),
        m.plans,
        m.word_embeddings,
        m.layers,
        m.norm,
        m.lm_head,
    )
}

struct ReplayLoraRefs<'a> {
    gpu_static_a: &'a [f32],
    gpu_static_b: &'a [f32],
    cpu_lora_a: &'a [f32],
    cpu_lora_b: &'a [f32],
}

fn verify_decode_replay_slot_pool_lora(
    lora_model: &Model,
    config: &ModelConfig,
    pool: &Arc<dyn SlotPool>,
    refs: &ReplayLoraRefs<'_>,
) -> Result<()> {
    let replay_res_off = populate_permuted_high_slots(lora_model, pool)?;
    let mut state_no_replay = SessionState::from_config(config)
        .with_slot_pool(Arc::clone(pool))
        .with_residency(replay_res_off);
    state_no_replay.is_fully_resident = true;
    set_decode_replay_enabled(false);
    let mut direct_0 = vec![0.0_f32; MOE_VOCAB_SIZE];
    let mut direct_1 = vec![0.0_f32; MOE_VOCAB_SIZE];
    decode_step(
        lora_model,
        TEST_TOKEN_A,
        &mut state_no_replay,
        &mut direct_0,
    )?;
    decode_step(
        lora_model,
        TEST_TOKEN_B,
        &mut state_no_replay,
        &mut direct_1,
    )?;

    let replay_res_on = populate_permuted_high_slots(lora_model, pool)?;
    let mut state_replay = SessionState::from_config(config)
        .with_slot_pool(Arc::clone(pool))
        .with_residency(replay_res_on);
    state_replay.is_fully_resident = true;
    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    let mut replay_0 = vec![0.0_f32; MOE_VOCAB_SIZE];
    let mut replay_1 = vec![0.0_f32; MOE_VOCAB_SIZE];
    decode_step(lora_model, TEST_TOKEN_A, &mut state_replay, &mut replay_0)?;
    assert!(
        dispatches_recorded_last_step() > 0,
        "First decode_step with SlotPool + LoRA must capture SecondaryCommandList dispatches"
    );
    decode_step(lora_model, TEST_TOKEN_B, &mut state_replay, &mut replay_1)?;
    assert_eq!(
        dispatches_recorded_last_step(),
        0,
        "Second decode_step with SlotPool + LoRA must replay SecondaryCommandList with 0 recorded dispatches"
    );
    assert!(
        max_abs_diff(&replay_0, &direct_0) <= REPLAY_EXACT_TOL
            && max_abs_diff(&replay_1, &direct_1) <= REPLAY_EXACT_TOL,
        "DecodeReplayCache logits diverged from direct GPU execution"
    );
    assert!(
        max_abs_diff(&replay_0, refs.gpu_static_a) <= STATIC_VS_SLOTPOOL_EXACT_TOL
            && max_abs_diff(&replay_1, refs.gpu_static_b) <= STATIC_VS_SLOTPOOL_EXACT_TOL,
        "DecodeReplayCache SlotPool + LoRA logits diverged from Static GPU LoRA"
    );
    assert!(
        rel_l2(&replay_0, refs.cpu_lora_a) < GPU_CPU_LOGIT_REL_L2_TOL
            && rel_l2(&replay_1, refs.cpu_lora_b) < GPU_CPU_LOGIT_REL_L2_TOL,
        "DecodeReplayCache SlotPool + LoRA logits diverged from CPU MoeBlock::forward"
    );
    Ok(())
}

#[test]
fn test_slot_pool_permuted_high_slot_moe_routed_lora_miss_hit_and_replay_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let vk_ctx = Arc::new(Context::new().map_err(compute_err)?);
    let ctx: Arc<dyn ComputeDevice> = vk_ctx;

    let config = ModelConfig::from_json_str(MOE_TEST_CONFIG_JSON).map_err(compute_err)?;

    let base_model = build_base_kda_moe_model(&ctx, &config);
    let expert_store = build_expert_store_safetensors(&base_model)?;

    let mut lora_model = build_base_kda_moe_model(&ctx, &config);
    attach_distinct_routed_expert_loras(&mut lora_model)?;
    lora_model.expert_store = Some(Arc::clone(&expert_store));

    // CPU ground truth: base (without LoRA) vs active routed-expert LoRA (1 step and 2 steps).
    let mut base_st = base_model.create_state();
    let mut cpu_base_logits_a = vec![0.0_f32; MOE_VOCAB_SIZE];
    base_model.forward(&[TEST_TOKEN_A], &mut base_st, &mut cpu_base_logits_a)?;

    let mut lora_st = lora_model.create_state();
    let mut cpu_lora_logits_a = vec![0.0_f32; MOE_VOCAB_SIZE];
    let mut cpu_lora_logits_b = vec![0.0_f32; MOE_VOCAB_SIZE];
    lora_model.forward(&[TEST_TOKEN_A], &mut lora_st, &mut cpu_lora_logits_a)?;
    lora_model.forward(&[TEST_TOKEN_B], &mut lora_st, &mut cpu_lora_logits_b)?;
    assert!(
        max_abs_diff(&cpu_lora_logits_a, &cpu_base_logits_a) > MIN_LORA_LOGIT_SHIFT,
        "Routed-expert LoRA fixture must produce a strong measurable logit shift"
    );

    let stream_opts = StreamOptions {
        slots: HIGH_SLOT_POOL_SLOTS,
        ..Default::default()
    };
    let slot_bytes = lora_model.expert_bundle_bytes();
    let low_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options_with_slot_size(ctx.as_ref(), &stream_opts, slot_bytes)
            .map_err(compute_err)?,
    );
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::from_options_with_slot_size(ctx.as_ref(), &stream_opts, slot_bytes)
            .map_err(compute_err)?,
    );

    // Identity-slot GPU ground truth (`SlotId == ExpertId == 0..16`).
    set_decode_replay_enabled(false);
    let low_residency = populate_identity_low_slots(&lora_model, &low_pool)?;
    let mut static_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&low_pool))
        .with_residency(low_residency);
    static_state.is_fully_resident = true;
    static_state.ensure_gpu_state(&lora_model)?;
    let mut gpu_static_lora_a = vec![0.0_f32; MOE_VOCAB_SIZE];
    let mut gpu_static_lora_b = vec![0.0_f32; MOE_VOCAB_SIZE];
    decode_step_native(
        &lora_model,
        TEST_TOKEN_A,
        &mut static_state,
        &mut gpu_static_lora_a,
    )?;
    decode_step_native(
        &lora_model,
        TEST_TOKEN_A,
        &mut static_state,
        &mut gpu_static_lora_a,
    )?;
    let routed_layer = 1usize;
    let routed_topk: Vec<usize> = static_state
        .gpu_state
        .as_ref()
        .ok_or_else(|| Error::Compute("expected initialized gpu_state".to_owned()))?
        .router
        .indices
        .read()
        .map_err(compute_err)?
        .into_iter()
        .take(MOE_TOP_K)
        .map(|idx| idx as usize)
        .collect();
    let routed_exp = *routed_topk
        .first()
        .ok_or_else(|| Error::Compute("expected non-empty routed_topk".to_owned()))?;
    let unrouted_exp = (0..config.num_experts)
        .find(|e| !routed_topk.contains(e))
        .ok_or_else(|| Error::Compute("expected at least one unrouted expert".to_owned()))?;
    decode_step_native(
        &lora_model,
        TEST_TOKEN_B,
        &mut static_state,
        &mut gpu_static_lora_b,
    )?;

    // 1(a). `miss_mask == 0` Hit Path (`AwaitRouting` LUT hit & `is_fully_resident` inline hit)
    // with all experts placed at reversed `SlotId >= num_experts` (`16..32`).
    for inline_guaranteed in [false, true] {
        let mut hit_residency = populate_permuted_high_slots(&lora_model, &pool)?;
        if !inline_guaranteed {
            // Evict one unrouted expert so `residency.is_fully_resident()` is false and
            // `DecodeStateMachine` genuinely traverses `AwaitRouting` -> `handle_gpu_lut_all_hits`.
            assert!(
                hit_residency
                    .evict_expert(LayerIdx::new(routed_layer), ExpertId::new(unrouted_exp))
            );
        }
        let hit_coord = PrefetchCoordinator::with_optional_io(
            hit_residency,
            None,
            Arc::clone(&pool),
            &stream_opts,
        );
        let mut hit_state = SessionState::from_config(&config)
            .with_slot_pool(Arc::clone(&pool))
            .with_coordinator(hit_coord);
        hit_state.is_fully_resident = inline_guaranteed;
        hit_state.ensure_gpu_state(&lora_model)?;
        let mut gpu_hit_logits = vec![0.0_f32; MOE_VOCAB_SIZE];
        decode_step_native(
            &lora_model,
            TEST_TOKEN_A,
            &mut hit_state,
            &mut gpu_hit_logits,
        )?;
        let static_diff = max_abs_diff(&gpu_hit_logits, &gpu_static_lora_a);
        assert!(
            static_diff <= STATIC_VS_SLOTPOOL_EXACT_TOL,
            "SlotPool miss_mask==0 hit (inline={inline_guaranteed}) with SlotId>=num_experts diverged from low_pool GPU LoRA: max_abs_diff={static_diff:.6e}"
        );
        let err_l2 = rel_l2(&gpu_hit_logits, &cpu_lora_logits_a);
        let base_err_l2 = rel_l2(&gpu_hit_logits, &cpu_base_logits_a);
        assert!(
            err_l2 < GPU_CPU_LOGIT_REL_L2_TOL && err_l2 * 10.0 < base_err_l2,
            "SlotPool miss_mask==0 hit (inline={inline_guaranteed}) diverged from CPU LoRA: rel_l2={err_l2:.6e}, vs_base={base_err_l2:.6e}"
        );
    }

    // 1(b). `miss_mask != 0` Miss Repair Path via `PrefetchCoordinator` + `IoPool` (evicting `routed_exp`
    // and zeroing its VRAM slot so repair DMA + canonical `ExpertId` LoRA both execute).
    let mut probe_residency = populate_permuted_high_slots(&lora_model, &pool)?;
    let evicted_slot =
        match probe_residency.peek(LayerIdx::new(routed_layer), ExpertId::new(routed_exp)) {
            Residency::Resident(slot) => slot,
            other => {
                return Err(Error::Compute(format!(
                    "expected routed expert to be resident before eviction, got {other:?}"
                )));
            }
        };
    assert!(
        probe_residency.evict_expert(LayerIdx::new(routed_layer), ExpertId::new(routed_exp)),
        "evict_expert must return true for resident routed expert"
    );
    zero_slot(&lora_model, &pool, evicted_slot)?;
    let io_pool = Arc::new(IoPool::new(Arc::clone(&expert_store), Arc::clone(&pool), 2));
    let coord = PrefetchCoordinator::new(
        probe_residency,
        Arc::clone(&io_pool),
        Arc::clone(&pool),
        &stream_opts,
    );
    let mut miss_state = SessionState::from_config(&config)
        .with_slot_pool(Arc::clone(&pool))
        .with_coordinator(coord);
    miss_state.ensure_gpu_state(&lora_model)?;
    let mut gpu_miss_logits = vec![0.0_f32; MOE_VOCAB_SIZE];
    decode_step_native(
        &lora_model,
        TEST_TOKEN_A,
        &mut miss_state,
        &mut gpu_miss_logits,
    )?;
    let repairs = miss_state
        .coordinator()
        .map_or(0, |c| c.residency().metrics().sync_repairs);
    assert!(
        repairs >= 1,
        "Expected >= 1 sync repair on cold miss, got {repairs}"
    );
    let miss_static_diff = max_abs_diff(&gpu_miss_logits, &gpu_static_lora_a);
    assert!(
        miss_static_diff <= STATIC_VS_SLOTPOOL_EXACT_TOL,
        "SlotPool miss_mask!=0 repair with active routed LoRA diverged from Static GPU LoRA: max_abs_diff={miss_static_diff:.6e}"
    );
    let miss_l2 = rel_l2(&gpu_miss_logits, &cpu_lora_logits_a);
    assert!(
        miss_l2 < GPU_CPU_LOGIT_REL_L2_TOL,
        "SlotPool miss_mask!=0 repair with active routed LoRA diverged from CPU LoRA: rel_l2={miss_l2:.6e}"
    );

    // Also verify the non-ordered split finish entry point (`record_layer_missing_routed_moe_finish_with_expert_indices`)
    // directly with `SlotId >= num_experts` (`slots = [7, 6]`, `experts = [0, 1]`).
    verify_non_ordered_split_moe_lora_with_high_slots(&lora_model, &pool)?;

    // 1(c). `DecodeReplayCache` Secondary Command Buffer Replay Hit with `SlotPool` + Routed LoRA!
    verify_decode_replay_slot_pool_lora(
        &lora_model,
        &config,
        &pool,
        &ReplayLoraRefs {
            gpu_static_a: &gpu_static_lora_a,
            gpu_static_b: &gpu_static_lora_b,
            cpu_lora_a: &cpu_lora_logits_a,
            cpu_lora_b: &cpu_lora_logits_b,
        },
    )
}

fn verify_non_ordered_split_moe_lora_with_high_slots(
    lora_model: &Model,
    pool: &Arc<dyn SlotPool>,
) -> Result<()> {
    let ctx = &lora_model.context;
    let reg = lora_model.ensure_kernels()?;
    let gw = GraphWeights::upload_with_residency(lora_model, ExpertResidency::Streaming)?;
    let mut ds = lora_model.create_state();
    ds.allocate_device(ctx.as_ref(), 32)?;

    let residency = populate_permuted_high_slots(lora_model, pool)?;
    let lut_buf = ctx
        .storage_from(residency.device_lut().as_slice())
        .map_err(compute_err)?;
    let arena_slice = pool
        .window_slice(SlotId::new(0), pool.total_slots())
        .map_err(compute_err)?;
    let bundle = lora_model
        .spec()
        .expert_bundle_layout()?
        .ok_or_else(|| Error::Config("layer 1 must expose MoE expert bundle layout".to_owned()))?;
    let sp_bind = flm_model::model::SlotPoolBinding {
        arena: &arena_slice,
        indirection: &lut_buf,
        slot_stride_words: u32::try_from(pool.stride_bytes().div_euclid(4)).map_err(compute_err)?,
        total_slots: u32::try_from(pool.total_slots()).map_err(compute_err)?,
        bundle,
        window_base_slot: 0,
        window_slot_count: u32::try_from(pool.total_slots()).map_err(compute_err)?,
        chunks: &[],
    };

    let mut emb = vec![0.0_f32; MOE_HIDDEN_SIZE];
    lora_model
        .word_embeddings
        .dequant_row(TEST_TOKEN_A as usize, &mut emb);
    let h_unsplit = ctx.storage_from(&emb).map_err(compute_err)?;
    let h_split = ctx.storage_from(&emb).map_err(compute_err)?;
    let arena_unsplit = ctx.storage::<u32>(64 * 1024).map_err(compute_err)?;
    let arena_split = ctx.storage::<u32>(64 * 1024).map_err(compute_err)?;
    let out_unsplit = ctx.storage::<f32>(MOE_VOCAB_SIZE).map_err(compute_err)?;
    let out_split = ctx.storage::<f32>(MOE_VOCAB_SIZE).map_err(compute_err)?;

    let idx_buf = ctx.storage::<u32>(MOE_TOP_K).map_err(compute_err)?;
    let w_buf = ctx.storage::<f32>(MOE_TOP_K).map_err(compute_err)?;

    let params_unsplit = ForwardParams {
        kernels: reg.as_ref(),
        weights: &gw,
        state: &ds,
        h_buf: &h_unsplit,
        arena: &arena_unsplit,
        region_pool: None,
        out_logits: &out_unsplit,
        hidden_clip: lora_model.hidden_clip,
        clip_counter_buf: None,
        out_token_id: None,
        slot_pool: Some(sp_bind),
        profiler: None,
        taps: None,
    };
    let mut cmd_u = CommandStream::recording(Arc::clone(ctx)).map_err(compute_err)?;
    lora_model.record_layer_dense(&mut cmd_u, &params_unsplit, LayerIdx::new(0))?;
    lora_model.record_layer_router(
        &mut cmd_u,
        &params_unsplit,
        LayerIdx::new(1),
        &idx_buf,
        &w_buf,
    )?;
    cmd_u.submit_and_wait().map_err(compute_err)?;

    let routed_experts = idx_buf.read().map_err(compute_err)?;
    let routed_weights = w_buf.read().map_err(compute_err)?;
    let mapped_slots: Vec<u32> = routed_experts
        .iter()
        .map(|&e| {
            let s = match residency.peek(LayerIdx::new(1), ExpertId::new(e as usize)) {
                Residency::Resident(slot) => slot.get(),
                _ => 0,
            };
            u32::try_from(s).map_err(compute_err)
        })
        .collect::<Result<Vec<u32>>>()?;
    let slots_buf = ctx.storage_from(&mapped_slots).map_err(compute_err)?;

    let mut cmd_u2 = CommandStream::recording(Arc::clone(ctx)).map_err(compute_err)?;
    lora_model.record_layer_moe_finish_with_expert_indices(
        &mut cmd_u2,
        &params_unsplit,
        LayerIdx::new(1),
        (&slots_buf, &idx_buf),
        &w_buf,
    )?;
    lora_model.record_head(&mut cmd_u2, &params_unsplit)?;
    cmd_u2.submit_and_wait().map_err(compute_err)?;
    let logits_unsplit = out_unsplit.read().map_err(compute_err)?;

    // Now execute the non-ordered split path (`resident = 1`, `missing = 1`) with high slots!
    let mut ds_split = lora_model.create_state();
    ds_split.allocate_device(ctx.as_ref(), 32)?;
    let params_split = ForwardParams {
        state: &ds_split,
        h_buf: &h_split,
        arena: &arena_split,
        out_logits: &out_split,
        ..params_unsplit
    };
    let res_slot_buf = ctx.storage_from(&mapped_slots[..1]).map_err(compute_err)?;
    let res_w_buf = ctx
        .storage_from(&routed_weights[..1])
        .map_err(compute_err)?;
    let miss_slot_buf = ctx.storage_from(&mapped_slots[1..]).map_err(compute_err)?;
    let miss_w_buf = ctx
        .storage_from(&routed_weights[1..])
        .map_err(compute_err)?;

    let mut cmd_s = CommandStream::recording(Arc::clone(ctx)).map_err(compute_err)?;
    lora_model.record_layer_dense(&mut cmd_s, &params_split, LayerIdx::new(0))?;
    lora_model.record_layer_router(
        &mut cmd_s,
        &params_split,
        LayerIdx::new(1),
        &idx_buf,
        &w_buf,
    )?;
    lora_model.record_layer_resident_routed_and_shared_expert(
        &mut cmd_s,
        &params_split,
        LayerIdx::new(1),
        &res_slot_buf,
        &res_w_buf,
        1,
    )?;
    lora_model.record_layer_missing_routed_moe_finish_with_expert_indices(
        &mut cmd_s,
        &params_split,
        &MissingRoutedMoeArgs {
            layer_idx: LayerIdx::new(1),
            indices: &miss_slot_buf,
            router_weights: &miss_w_buf,
            resident_count: 1,
            missing_count: 1,
        },
        (&idx_buf, &w_buf),
    )?;
    lora_model.record_head(&mut cmd_s, &params_split)?;
    cmd_s.submit_and_wait().map_err(compute_err)?;
    let logits_split = out_split.read().map_err(compute_err)?;

    assert!(
        max_abs_diff(&logits_split, &logits_unsplit) <= 1e-4,
        "Non-ordered split MoE finish with high SlotId + active routed LoRA diverged from unsplit: max_abs_diff={}",
        max_abs_diff(&logits_split, &logits_unsplit)
    );
    Ok(())
}
