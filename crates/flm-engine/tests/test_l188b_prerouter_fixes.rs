// verification-level: V5
//! End-to-end V5 integration tests for `Track L188.B` & `Track L188.C`:
//! 1. `wgpu` and `Vulkan` preserve every per-layer prerouter head via `Engine::with_oracle_tier`
//!    (`Tier3InlineVulkan`) and never wipe GPU-computed `next_predicted_experts`.
//! 2. `prev_token_topk_idx` starts at `EXPERT_HISTORY_EMPTY` (`u32::MAX`) on token 0 and after
//!    `reset_for_reuse`, and receives live `[num_layers, top_k]` executed expert IDs every token on
//!    both `record_moe_finish_inline` and `record_moe_finish_step` (`Vulkan` & `wgpu`).
//! 3. `ResidualGateCascade` never executes or overwrites `predicted_experts` when layer 0 is MoE
//!    (the `edge0-35b` frozen-probe overwrite bug) or when a layer is owned by a real prerouter head.
//! 4. Headless early MoE layers never queue `prev_topk` junk on prerouter checkpoints, and a free
//!    slot in one consumer layer never suppresses full-partition lookahead on full sibling layers.
//! 5. `SharedPrerouterWeights` stores packed IEEE-754 `f16x2` (`2 B/param`, zero Q4 loss, zero
//!    dual `f32` copy) evaluated by the cooperative multi-workgroup WGSL kernel.
//! 6. Honest prerouter telemetry reports both consumer-only cold-miss repair rate
//!    (`consumer_prefetch_hit_rate`) and true set-overlap accuracy (`prerouter_overlap_accuracy`).
//! 7. `StreamMode::Replace` executes prerouter-covered consumer layers inline with **zero**
//!    per-layer GPU submissions (`submissions <= headless_moe_layers + 1`), while `StreamMode::Verify`
//!    with `L183.C` shared-expert overlap matches `ResidentMoe` greedy decoding bit-for-bit.
#![cfg(test)]

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, ExpertCount, GenerationConfig, LayerIdx, MlpSpec, Shape};
use flm_engine::{
    DecodeStateMachine, DecodeStep, Engine, OracleTier, SamplingOptions, SessionState,
    decode_step_native, device::DevicePreference,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{MlpModule, Model},
    modules::{BatchedPrerouter, FeatureTopKMode, PrerouterHead, linear::Linear},
};
use flm_ops::kernels::EXPERT_HISTORY_EMPTY;
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor};
use flm_stream::{ExpertStore, StreamMode, StreamOptions};
use flm_testkit::{TinyModelSpec, gpu::serial_guard};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const SEED_L188B: u64 = 0x188B_C0DE_5EED;
const NUM_LAYERS: usize = 6;
const FIRST_OWNER_LAYER: usize = 2;
const NUM_EXPERTS: usize = 8;
const TOP_K: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const VOCAB_SIZE: usize = 256;
const NIBBLES_PER_U32: usize = 8;
const PREROUTER_HIDDEN_DIM: usize = 32;
const STREAMED_SLOTS: usize = 20;
const TRANSITION_WEIGHT: f32 = 10.0;
const PREV_HISTORY_WEIGHT: f32 = 6.0;
const ZERO_WEIGHT: f32 = 0.0;
const BYTES_PER_F16: u64 = 2;
const DECODE_TOKENS: [u32; 6] = [13, 29, 47, 71, 97, 113];

fn build_config_all_moe() -> ModelConfig {
    let tiny = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts: NUM_EXPERTS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let mut spec = ModelConfig::from_json_str(&tiny.config_json_string())
        .expect("tiny config parses")
        .to_spec();
    for mlp_cfg in &mut spec.mlp_cfgs {
        if let MlpSpec::Moe(moe_spec) = mlp_cfg {
            moe_spec.top_k = ExpertCount::new(TOP_K);
        }
    }
    let mut cfg = ModelConfig::from_spec(&spec);
    cfg.num_experts = NUM_EXPERTS;
    cfg.num_experts_per_tok = TOP_K;
    cfg.n_group = 1;
    cfg.topk_group = 1;
    cfg.first_k_dense_replace = 0;
    cfg
}

fn build_transition_head(
    owner_layer: usize,
    cur_pairs: &[(usize, usize)],
    prev_pairs: &[(usize, usize)],
) -> PrerouterHead {
    let feat_dim = HIDDEN_SIZE + 2 * NUM_EXPERTS;
    let mut w_init = vec![ZERO_WEIGHT; NUM_EXPERTS * feat_dim];
    for &(cur_exp, dst_exp) in cur_pairs {
        if cur_exp < NUM_EXPERTS && dst_exp < NUM_EXPERTS {
            w_init[dst_exp * feat_dim + HIDDEN_SIZE + cur_exp] += TRANSITION_WEIGHT;
        }
    }
    for &(prev_exp, dst_exp) in prev_pairs {
        if prev_exp < NUM_EXPERTS && dst_exp < NUM_EXPERTS {
            w_init[dst_exp * feat_dim + HIDDEN_SIZE + NUM_EXPERTS + prev_exp] +=
                PREV_HISTORY_WEIGHT;
        }
    }
    PrerouterHead::new(
        owner_layer,
        Linear::new(feat_dim, NUM_EXPERTS, w_init, None),
        Linear::new(
            feat_dim,
            PREROUTER_HIDDEN_DIM,
            vec![0.02_f32; PREROUTER_HIDDEN_DIM * feat_dim],
            None,
        ),
        Linear::new(
            PREROUTER_HIDDEN_DIM,
            NUM_EXPERTS,
            vec![0.02_f32; NUM_EXPERTS * PREROUTER_HIDDEN_DIM],
            None,
        ),
        FeatureTopKMode::Executed,
    )
}

fn write_store(dir: &std::path::Path, model: &Model, cfg: &ModelConfig) -> Arc<ExpertStore> {
    let path = dir.join("l188b_experts.safetensors");
    let w_cols = cfg.hidden_size.div_euclid(NIBBLES_PER_U32);
    let g_cols = cfg.hidden_size.div_euclid(GROUP_SIZE);
    let down_words = cfg.moe_intermediate_size.div_euclid(NIBBLES_PER_U32);
    let down_groups = cfg.moe_intermediate_size.div_euclid(GROUP_SIZE);

    let mut declared = Vec::new();
    for (l_idx, layer) in model.layers.iter().enumerate() {
        if !matches!(layer.mlp, MlpModule::Moe(_)) {
            continue;
        }
        for (proj, rows, wc, gc) in [
            ("gate_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("up_proj", cfg.moe_intermediate_size, w_cols, g_cols),
            ("down_proj", cfg.hidden_size, down_words, down_groups),
        ] {
            let stem = format!("model.layers.{l_idx}.mlp.experts.{proj}");
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.weight"),
                    DType::U32,
                    Shape::from([cfg.num_experts, rows, wc]),
                )
                .expect("decl w"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.scales"),
                    DType::BF16,
                    Shape::from([cfg.num_experts, rows, gc]),
                )
                .expect("decl s"),
            );
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.biases"),
                    DType::BF16,
                    Shape::from([cfg.num_experts, rows, gc]),
                )
                .expect("decl b"),
            );
        }
    }
    let mut writer =
        AtomicFileSafeTensorsWriter::create(&path, declared, BTreeMap::new()).expect("writer");
    for (l_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(moe) = &layer.mlp else {
            continue;
        };
        for (p_idx, p_name) in ["gate_proj", "up_proj", "down_proj"]
            .into_iter()
            .enumerate()
        {
            let (mut w, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
            for exp in &moe.experts {
                let p = match p_idx {
                    0 => &exp.gate_proj,
                    1 => &exp.up_proj,
                    _ => &exp.down_proj,
                };
                w.extend_from_slice(bytemuck::cast_slice(p.w_q.as_slice()));
                s.extend_from_slice(bytemuck::cast_slice(p.scales.as_slice()));
                b.extend_from_slice(bytemuck::cast_slice(p.biases.as_slice()));
            }
            let stem = format!("model.layers.{l_idx}.mlp.experts.{p_name}");
            writer
                .write_tensor(&format!("{stem}.weight"), &w)
                .expect("w");
            writer
                .write_tensor(&format!("{stem}.scales"), &s)
                .expect("s");
            writer
                .write_tensor(&format!("{stem}.biases"), &b)
                .expect("b");
        }
    }
    writer.finish().expect("finish");
    Arc::new(ExpertStore::open(&path).expect("open store"))
}

fn build_prerouter_moe_model(
    device: &Arc<dyn ComputeDevice>,
    dir: &std::path::Path,
) -> (ModelConfig, Arc<Model>) {
    let cfg = build_config_all_moe();
    let mut base = build_seeded_random_model(Arc::clone(device), &cfg, SEED_L188B);
    for layer in &mut base.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = NUM_EXPERTS;
            moe.top_k = TOP_K;
        }
    }

    // Observe exact routing transitions on CPU so prerouter heads achieve high overlap accuracy.
    let mut ref_state = SessionState::from_config(&cfg);
    ref_state.force_cpu = true;
    let mut ref_logits = vec![0.0_f32; cfg.vocab_size];
    let mut history: Vec<Vec<Vec<usize>>> = Vec::new();
    for &tok in &DECODE_TOKENS {
        decode_step_native(&base, tok, &mut ref_state, &mut ref_logits).expect("cpu step");
        history.push(
            ref_state
                .model_state
                .prev_topk
                .iter()
                .map(|o| o.as_deref().map_or_else(Vec::new, <[usize]>::to_vec))
                .collect(),
        );
    }

    // Attach heads on `FIRST_OWNER_LAYER .. NUM_LAYERS - 1` (`owners = [2, 3, 4]` -> consumers `[3, 4, 5]`),
    // leaving layers `[0, 1, 2]` headless (layer 0 is MoE just like `edge0-35b`!).
    for owner in FIRST_OWNER_LAYER..(NUM_LAYERS - 1) {
        let consumer = owner + 1;
        let mut cur_pairs = Vec::new();
        let mut prev_pairs = Vec::new();
        for step in 0..history.len().saturating_sub(1) {
            for &ce in &history[step + 1][consumer] {
                for &oe in &history[step][owner] {
                    cur_pairs.push((oe, ce));
                }
                if step > 0 {
                    for &pe in &history[step - 1][owner] {
                        prev_pairs.push((pe, ce));
                    }
                }
            }
        }
        base.layers[owner].prerouter = Some(build_transition_head(owner, &cur_pairs, &prev_pairs));
    }
    let head_refs = base
        .layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.prerouter.as_ref().map(|h| (i, h)));
    base.batched_prerouter = Some(BatchedPrerouter::from_head_refs(head_refs));
    base.expert_store = Some(write_store(dir, &base, &cfg));
    (cfg, Arc::new(base))
}

fn verify_l188b_and_l188c_on_backend(device: &Arc<dyn ComputeDevice>, label: &str) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let (cfg, model) = build_prerouter_moe_model(device, tmp.path());
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // Reference `ResidentMoe` engine for bit-exact greedy parity.
    let mut res_opts = StreamOptions {
        mode: StreamMode::Resident,
        ..StreamOptions::default()
    };
    res_opts.set_explicit_slots(NUM_LAYERS * NUM_EXPERTS);
    let res_engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        res_opts,
    )
    .expect("resident engine");
    let mut res_session = res_engine.create_session().expect("res session");
    res_session.set_sampling_options(SamplingOptions::greedy());
    let mut res_logits = vec![0.0_f32; cfg.vocab_size];
    let mut res_argmax = Vec::new();
    for &t in &DECODE_TOKENS {
        decode_step_native(&model, t, &mut res_session, &mut res_logits).expect("res step");
        res_argmax.push(res_session.last_sampled_token);
    }

    // 1. `StreamMode::Verify` with `with_oracle_tier(Tier3InlineVulkan, None)` on BOTH Vulkan & wgpu.
    let mut verify_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 4,
        io_threads: 2,
        ..StreamOptions::default()
    };
    verify_opts.set_explicit_slots(STREAMED_SLOTS);
    let verify_engine = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        verify_opts,
    )
    .expect("verify engine")
    .with_oracle_tier(OracleTier::Tier3InlineVulkan, None)
    .expect("attach Tier3InlineVulkan per-layer oracle");

    let mut v_session = verify_engine.create_session().expect("verify session");
    v_session.set_sampling_options(SamplingOptions::greedy());

    // Bug 5: Verify packed IEEE-754 `f16x2` (`2 B/param`, zero Q4, zero dual f32 copy).
    // Bug 2: Verify `prev_token_topk_idx` starts initialized to `EXPERT_HISTORY_EMPTY`.
    // Bug 3: Verify cascade excludes prerouter-owned consumer layers `[3, 4, 5]`.
    {
        let gpu = v_session.gpu_state.as_ref().expect("gpu_state");
        let stage = gpu.prerouter.as_ref().expect("prerouter stage");
        assert!(stage.heads().is_f16() && !stage.heads().is_q4());
        let expected_heads = NUM_LAYERS - 1 - FIRST_OWNER_LAYER;
        let feat_dim = (HIDDEN_SIZE + 2 * NUM_EXPERTS) as u64;
        let expected_bytes = (expected_heads as u64)
            * ((NUM_EXPERTS as u64) * feat_dim
                + (PREROUTER_HIDDEN_DIM as u64) * feat_dim
                + (NUM_EXPERTS as u64) * (PREROUTER_HIDDEN_DIM as u64))
            * BYTES_PER_F16;
        assert_eq!(
            stage.total_weight_bytes(),
            expected_bytes,
            "{label}: packed f16 prerouter weights must occupy strictly 2 B/param",
        );
        let init_prev = gpu.prev_token_topk_idx.read().expect("read init prev_topk");
        assert!(
            init_prev.iter().all(|&v| v == EXPERT_HISTORY_EMPTY),
            "{label}: token 0 prev_token_topk_idx must start at EXPERT_HISTORY_EMPTY",
        );
        if let Some(cascade) = gpu.residual_gate_cascade.as_ref() {
            for cl in &cascade.cascade.layers {
                assert!(
                    cl.layer_idx <= FIRST_OWNER_LAYER,
                    "{label}: cascade must never include prerouter-owned consumer layer {}",
                    cl.layer_idx,
                );
            }
        }
    }

    // Bug 4: Free 1 slot in consumer layer 3 while leaving consumer layers 4 & 5 100% full;
    // verify per-layer fullness still issues speculative lookahead for layers 4 & 5.
    let mut v_logits = vec![0.0_f32; cfg.vocab_size];
    let mut v_argmax = Vec::new();
    for (step_i, &t) in DECODE_TOKENS.iter().enumerate() {
        decode_step_native(&model, t, &mut v_session, &mut v_logits).expect("verify decode step");
        v_argmax.push(v_session.last_sampled_token);

        // Bug 1 + Bug 3 + Bug 4: ALL consumer layers `[3, 4, 5]` have GPU predictions staged,
        // and headless layers `[0, 1, 2]` NEVER carry frozen cascade or `prev_topk` junk!
        for headless in 0..=FIRST_OWNER_LAYER {
            assert!(
                v_session
                    .predicted_experts_for_layer(headless)
                    .is_none_or(<[usize]>::is_empty),
                "{label} step {step_i}: headless layer {headless} must not stage junk predictions",
            );
        }
        for consumer in (FIRST_OWNER_LAYER + 1)..NUM_LAYERS {
            let preds = v_session
                .predicted_experts_for_layer(consumer)
                .expect("consumer layer must retain GPU-computed prediction");
            assert_eq!(
                preds.len(),
                TOP_K,
                "{label} step {step_i}: consumer layer {consumer} must have {TOP_K} GPU predictions",
            );
        }

        // Bug 2: After step 0, `prev_token_topk_idx` MUST contain valid `[0..NUM_EXPERTS)` IDs on
        // every MoE layer (never stuck at `EXPERT_HISTORY_EMPTY = u32::MAX`!).
        let prev_after = v_session
            .gpu_state
            .as_ref()
            .expect("gpu")
            .prev_token_topk_idx
            .read()
            .expect("read prev_token_topk_idx");
        for (l_idx, layer) in model.layers.iter().enumerate() {
            let row = &prev_after[l_idx * TOP_K..(l_idx + 1) * TOP_K];
            if matches!(layer.mlp, MlpModule::Moe(_)) {
                assert!(
                    row.iter().all(|&id| (id as usize) < NUM_EXPERTS),
                    "{label} step {step_i} MoE layer {l_idx}: prev_token_topk_idx must hold real routed IDs, got {row:?}",
                );
            } else {
                assert!(
                    row.iter().all(|&id| id == EXPERT_HISTORY_EMPTY),
                    "{label} step {step_i} dense layer {l_idx}: prev_token_topk_idx must stay EXPERT_HISTORY_EMPTY, got {row:?}",
                );
            }
        }

        if step_i == 1
            && let Some(coord) = v_session.coordinator_mut()
        {
            // Evict 1 resident expert in consumer layer 3 so it has 1 free slot while L4 & L5 stay full.
            let l3 = LayerIdx::new(FIRST_OWNER_LAYER + 1);
            for exp_id in 0..NUM_EXPERTS {
                if coord
                    .residency_mut()
                    .evict_expert(l3, flm_common::ExpertId::new(exp_id))
                {
                    break;
                }
            }
            coord.sync_to_shared_residency();
        }
    }

    // L183.C: Verify + shared-expert overlap MUST be 100% greedy token bit-identical to ResidentMoe!
    assert_eq!(
        v_argmax, res_argmax,
        "{label}: StreamMode::Verify + shared-expert overlap must match ResidentMoe greedy tokens",
    );

    // Bug 6 + L188.A: Verify honest `prerouter_overlap_accuracy > 0.5` & exact `hits + misses`.
    let moe_layers = model
        .layers
        .iter()
        .filter(|l| matches!(l.mlp, MlpModule::Moe(_)))
        .count();
    let vm = v_session
        .coordinator()
        .expect("coord")
        .residency()
        .metrics();
    assert_eq!(
        vm.cache_hits + vm.cache_misses,
        (DECODE_TOKENS.len() * moe_layers * TOP_K) as u64,
        "{label}: exact residency lookups required",
    );
    assert!(
        vm.prerouter_overlap_accuracy() > 0.5,
        "{label}: expected high true prerouter set-overlap accuracy, got {:.3} ({}/{})",
        vm.prerouter_overlap_accuracy(),
        vm.prerouter_overlap_hits,
        vm.prerouter_overlap_total,
    );

    // Bug 2 reset check: `reset_history` restores `EXPERT_HISTORY_EMPTY`.
    {
        let gpu = v_session.gpu_state.as_ref().expect("gpu");
        gpu.reset_for_session_reuse()
            .expect("reset_for_session_reuse");
        let prev_reset = gpu.prev_token_topk_idx.read().expect("read reset prev");
        assert!(
            prev_reset.iter().all(|&id| id == EXPERT_HISTORY_EMPTY),
            "{label}: reset_for_reuse must restore EXPERT_HISTORY_EMPTY in prev_token_topk_idx",
        );
    }

    verify_replace_zero_consumer_sync(&model, &cfg, tok, moe_layers, label);
}

fn verify_replace_zero_consumer_sync(
    model: &Arc<Model>,
    cfg: &ModelConfig,
    tok: Arc<dyn Tokenizer>,
    moe_layers: usize,
    label: &str,
) {
    // L188.C: True `StreamMode::Replace` executes prerouter-covered consumer layers inline with
    // zero `AwaitRouting` waits and fuses all consumer layers + lm_head into 1 GPU submission.
    let mut replace_opts = StreamOptions {
        mode: StreamMode::Replace,
        prefetch_depth: 4,
        io_threads: 2,
        ..StreamOptions::default()
    };
    replace_opts.set_explicit_slots(STREAMED_SLOTS);
    let replace_engine = Engine::with_stream_options(
        Arc::clone(model),
        tok,
        GenerationConfig::default(),
        replace_opts,
    )
    .expect("replace engine")
    .with_oracle_tier(OracleTier::Tier3InlineVulkan, None)
    .expect("replace oracle");
    let mut r_session = replace_engine.create_session().expect("replace session");
    r_session.set_sampling_options(SamplingOptions::greedy());
    let mut r_logits = vec![0.0_f32; cfg.vocab_size];
    let headless_moe_layers = u32::try_from(
        model
            .layers
            .iter()
            .take(FIRST_OWNER_LAYER + 1)
            .filter(|l| matches!(l.mlp, MlpModule::Moe(_)))
            .count(),
    )
    .expect("headless_moe_layers fits u32");

    for (step_i, &t) in DECODE_TOKENS.iter().enumerate() {
        let mut sm =
            DecodeStateMachine::new(model, t, &mut r_session, &mut r_logits).expect("new sm");
        let mut routing_waits = 0u32;
        let mut submits_at_consumer_entry = None;
        loop {
            match sm.step() {
                DecodeStep::Record(l) => {
                    if l.get() == FIRST_OWNER_LAYER + 1 && submits_at_consumer_entry.is_none() {
                        submits_at_consumer_entry = Some(sm.submissions);
                    }
                    sm.advance_record().expect("advance_record");
                }
                DecodeStep::AwaitRouting(l) => {
                    if step_i >= 1 {
                        assert!(
                            l.get() <= FIRST_OWNER_LAYER,
                            "{label} Replace step {step_i}: consumer layer {} must never hit AwaitRouting!",
                            l.get(),
                        );
                    }
                    routing_waits += 1;
                    sm.wait_routing_sync(l).expect("wait_routing_sync");
                }
                DecodeStep::AwaitToken => {
                    sm.wait_token_sync().expect("wait_token_sync");
                    break;
                }
                DecodeStep::Done(_) => break,
            }
        }
        let submissions = sm.submissions;
        drop(sm);
        if step_i >= 1 {
            assert_eq!(
                routing_waits, headless_moe_layers,
                "{label} Replace step {step_i}: expected strictly {headless_moe_layers} headless routing waits (0 on consumer layers)",
            );
            let consumer_submits =
                submissions.saturating_sub(submits_at_consumer_entry.expect("entered consumers"));
            assert_eq!(
                consumer_submits, 1,
                "{label} Replace step {step_i}: all consumer layers + lm_head must fuse into strictly 1 GPU submission, got {consumer_submits}",
            );
        }
        assert!(
            r_logits.iter().all(|v| v.is_finite()),
            "{label} Replace step {step_i}: logits must be finite",
        );
    }

    let rm = r_session
        .coordinator()
        .expect("replace coord")
        .residency()
        .metrics();
    assert_eq!(
        rm.cache_hits + rm.cache_misses,
        (DECODE_TOKENS.len() * moe_layers * TOP_K) as u64,
        "{label}: Replace residency lookup count must equal decode_tokens * moe_layers * top_k",
    );
    assert!(
        rm.prerouter_overlap_accuracy() > 0.5,
        "{label}: Replace must harvest true teacher set-overlap accuracy, got {:.3}",
        rm.prerouter_overlap_accuracy(),
    );
}

#[test]
fn test_l188b_and_l188c_prerouter_fixes_and_true_replace_vulkan_and_wgpu() {
    let _guard = serial_guard();
    let mut ran = 0usize;
    match Context::new() {
        Ok(vk) => {
            let dev: Arc<dyn ComputeDevice> = Arc::new(vk);
            verify_l188b_and_l188c_on_backend(&dev, "vulkan");
            ran += 1;
        }
        Err(err) => tracing::warn!(error = %err, "Vulkan unavailable in test_l188b"),
    }
    match flm_engine::device::select_compute_device(DevicePreference::Wgpu) {
        Ok(wgpu_dev) => {
            verify_l188b_and_l188c_on_backend(&wgpu_dev, "wgpu");
            ran += 1;
        }
        Err(err) => tracing::warn!(error = %err, "wgpu unavailable in test_l188b"),
    }
    assert!(ran > 0, "expected at least one GPU backend");
}

#[test]
fn test_l188c_hybrid_kda_verify_window_snapshot_rollback_parity() {
    let _guard = serial_guard();
    let wgpu_dev = match flm_engine::device::select_compute_device(DevicePreference::Wgpu) {
        Ok(dev) => dev,
        Err(err) => {
            tracing::warn!(error = %err, "wgpu unavailable in KDA window rollback test");
            return;
        }
    };
    // Build a 6-layer hybrid KDA + MLA MoE model (`L0` dense, `L1..=5` MoE with interleaved KDA & MLA).
    let tiny = TinyModelSpec {
        num_layers: 6,
        num_experts: 8,
        hidden_size: 128,
        intermediate_size: 256,
        group_size: 64,
        vocab_size: 128,
    };
    let mut cfg_val: serde_json::Value =
        serde_json::from_str(&tiny.config_json_string()).expect("parse spec json");
    cfg_val["num_experts_per_tok"] = serde_json::json!(2);
    cfg_val["first_k_dense_replace"] = serde_json::json!(1);
    let cfg = ModelConfig::from_json_str(&cfg_val.to_string()).expect("kda hybrid cfg");
    let mut model = build_seeded_random_model(Arc::clone(&wgpu_dev), &cfg, 0x188C_4DA0);
    for layer in &mut model.layers {
        if let MlpModule::Moe(ref mut moe) = layer.mlp {
            moe.is_softmax_routing = true;
            moe.num_experts = 8;
            moe.top_k = 2;
        }
    }
    let has_kda = model
        .plans
        .iter()
        .any(|p| p.attention == flm_common::AttentionKind::Kda);
    assert!(has_kda, "fixture must contain real Kda recurrent layers");

    let (wins, win_count) =
        flm_engine::state_machine::record::plan_verify_layer_windows(&model.plans, 20, 2);
    assert!(
        win_count >= 2,
        "L188.C: hybrid Kda model must produce >= 2 verify windows, got {win_count}"
    );
    assert!(wins[0].moe_count >= 2);

    let tmp = tempfile::tempdir().expect("tempdir");
    model.expert_store = Some(write_store(tmp.path(), &model, &cfg));
    let model = Arc::new(model);
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());

    // Reference `ResidentMoe` on the exact same WgpuDevice.
    let mut r_opts = StreamOptions {
        mode: StreamMode::Resident,
        ..StreamOptions::default()
    };
    r_opts.set_explicit_slots(40);
    let r_eng = Engine::with_stream_options(
        Arc::clone(&model),
        Arc::clone(&tok),
        GenerationConfig::default(),
        r_opts,
    )
    .expect("res kda engine");
    let mut r_sess = r_eng.create_session().expect("res sess");
    r_sess.set_sampling_options(SamplingOptions::greedy());

    // Windowed `StreamMode::Verify` with 20/40 slots (50% residency -> forces real mid-window
    // cold-miss KDA snapshot rollbacks while activating multi-layer windows!).
    let mut w_opts = StreamOptions {
        mode: StreamMode::Verify,
        prefetch_depth: 0,
        io_threads: 1,
        ..StreamOptions::default()
    };
    w_opts.set_explicit_slots(20);
    let w_eng =
        Engine::with_stream_options(Arc::clone(&model), tok, GenerationConfig::default(), w_opts)
            .expect("win kda engine");
    let mut w_sess = w_eng.create_session().expect("win sess");
    w_sess.set_sampling_options(SamplingOptions::greedy());

    let (mut r_logits, mut w_logits) =
        (vec![0.0_f32; cfg.vocab_size], vec![0.0_f32; cfg.vocab_size]);
    for (step_i, &t) in [5u32, 19, 37, 61, 83].iter().enumerate() {
        decode_step_native(&model, t, &mut r_sess, &mut r_logits).expect("res kda step");
        decode_step_native(&model, t, &mut w_sess, &mut w_logits).expect("win kda step");
        assert_eq!(
            w_sess.last_sampled_token, r_sess.last_sampled_token,
            "hybrid KDA verify-window step {step_i}: sampled token diverged after speculative rollback",
        );
        let max_diff = r_logits
            .iter()
            .zip(&w_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "hybrid KDA verify-window step {step_i}: logit drift {max_diff} indicates KDA recurrent corruption!",
        );
    }
    let wm = w_sess.coordinator().expect("coord").residency().metrics();
    assert!(
        wm.cache_misses > 0,
        "20/40 slot KDA window test must trigger real speculative window cold-miss rollbacks"
    );
    assert_eq!(
        wm.cache_hits + wm.cache_misses,
        5 * 5 * 2,
        "exact lookup accounting required across KDA window replays"
    );
}
