// verification-level: V5
//! Gate R parity tests verifying that `flm-engine` speculative batch verification
//! (`forward_batch_all_logits_gpu_into`), batched GPU lockstep (`can_use_batched_gpu_lockstep`),
//! and coalesced wave MLP / LM-head helpers (`evaluate_coalesced_layer_mlp_on_model`,
//! `project_coalesced_wave_lm_head`) honor `Model::requires_per_token_gpu_prefill()` features:
//! low-rank `GatedNorm`, `post_feedforward_layernorm`, clamped `SwiGLU`, and
//! `final_logit_softcapping` (`Track L201`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::Result;
use flm_engine::{
    SessionState,
    decode::{
        HeterogeneousBranchSlot,
        lockstep_gpu::can_use_batched_gpu_lockstep,
        lockstep_wave::{evaluate_coalesced_layer_mlp_on_model, project_coalesced_wave_lm_head},
    },
    device::{DevicePreference, select_compute_device},
    prefill_intermediate_chunk,
    speculative::gpu_verify::forward_batch_all_logits_gpu_into,
};
use flm_model::{
    MlpModule, Model, ModelConfig,
    loader::make_dummy_model,
    modules::norm::{LowRankNormGate, RmsNorm},
};
use flm_testkit::{TinyModelSpec, gpu, tolerance};
use gpu_compute::ComputeDevice;

const GATE_RANK: usize = 4;
const GATING_WEIGHT: f32 = 2.0;
const FINAL_SOFTCAP: f32 = 3.5;
const SWIGLU_LIMIT: f32 = 0.25;
const PARITY_TOL: f32 = 1.0e-3;
const PROMPT_PREFIX: [u32; 2] = [2, 4];
const DRAFT_TOKENS: [u32; 3] = [6, 11, 19];

fn seeded_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _step in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        let sample = u16::from_le_bytes([bytes[6], bytes[7]]);
        let u = f32::from(sample) * (1.0_f32 / 65_536.0_f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn attach_gigachat4_features(model: &mut Model) -> Result<()> {
    let d = model.config.hidden_size;
    let gate_up = seeded_vec(GATE_RANK * d, 0x101, 0.7);
    let gate_down = seeded_vec(d * GATE_RANK, 0x202, 0.7);
    let gate = LowRankNormGate::new(d, GATE_RANK, GATING_WEIGHT, gate_up, gate_down)?;
    model.norm = model.norm.clone().with_lowrank_gate(gate)?;
    model.final_logit_softcapping = Some(FINAL_SOFTCAP);

    for (idx, layer) in model.layers.iter_mut().enumerate() {
        let post_ffn_w: Vec<f32> = seeded_vec(d, 0x300 + idx as u64, 0.25)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let post_ffn_gate = LowRankNormGate::new(
            d,
            GATE_RANK,
            GATING_WEIGHT,
            seeded_vec(GATE_RANK * d, 0x400 + idx as u64, 0.6),
            seeded_vec(d * GATE_RANK, 0x500 + idx as u64, 0.6),
        )?;
        layer.post_feedforward_layernorm =
            Some(RmsNorm::new(d, 1e-6, post_ffn_w).with_lowrank_gate(post_ffn_gate)?);
        match &mut layer.mlp {
            MlpModule::Dense(dense) => dense.swiglu_limit = SWIGLU_LIMIT,
            MlpModule::Moe(moe) => moe.swiglu_limit = SWIGLU_LIMIT,
        }
    }
    Ok(())
}

fn try_gpu_device() -> Result<Option<Arc<dyn ComputeDevice>>> {
    let dev = match select_compute_device(DevicePreference::Vulkan) {
        Ok(dev) => dev,
        Err(vk_err) => match select_compute_device(DevicePreference::Wgpu) {
            Ok(dev) => dev,
            Err(wgpu_err) => {
                if gpu::require_gpu_env() {
                    return Err(flm_common::Error::Compute(format!(
                        "{} set but neither Vulkan ({vk_err}) nor Wgpu ({wgpu_err}) succeeded",
                        gpu::ENV_REQUIRE_GPU
                    )));
                }
                gpu::warn_no_gpu();
                return Ok(None);
            }
        },
    };
    if dev.as_any().is::<flm_ops::CpuDevice>() {
        if gpu::require_gpu_env() {
            return Err(flm_common::Error::Compute(
                "expected non-CPU GPU device".to_owned(),
            ));
        }
        return Ok(None);
    }
    Ok(Some(dev))
}

#[test]
fn speculative_gpu_verify_matches_cpu_for_gated_norm_clamped_swiglu_and_softcap() -> Result<()> {
    let Some(gpu_dev) = try_gpu_device()? else {
        return Ok(());
    };
    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let mut gpu_model = make_dummy_model(gpu_dev, &cfg);
    let mut cpu_model = make_dummy_model(cpu_dev, &cfg);
    attach_gigachat4_features(&mut gpu_model)?;
    attach_gigachat4_features(&mut cpu_model)?;
    assert!(gpu_model.requires_per_token_gpu_prefill());

    let mut gpu_sess = SessionState::for_model(&gpu_model);
    let mut cpu_sess = SessionState::for_model(&cpu_model);
    prefill_intermediate_chunk(&gpu_model, &PROMPT_PREFIX, &mut gpu_sess, None)?;
    prefill_intermediate_chunk(&cpu_model, &PROMPT_PREFIX, &mut cpu_sess, None)?;

    let v = cfg.vocab_size;
    let mut gpu_batch_logits = vec![0.0_f32; DRAFT_TOKENS.len() * v];
    let snaps = forward_batch_all_logits_gpu_into(
        &gpu_model,
        &DRAFT_TOKENS,
        gpu_sess.step,
        &mut gpu_sess,
        &mut gpu_batch_logits,
    )?;
    drop(snaps);

    let mut cpu_batch_logits = vec![0.0_f32; DRAFT_TOKENS.len() * v];
    cpu_model.forward_batch_all_logits(
        &DRAFT_TOKENS,
        &mut cpu_sess.model_state,
        &mut cpu_batch_logits,
    )?;

    for row in 0..DRAFT_TOKENS.len() {
        let g = &gpu_batch_logits[row * v..(row + 1) * v];
        let c = &cpu_batch_logits[row * v..(row + 1) * v];
        assert!(
            g.iter()
                .all(|x| x.is_finite() && x.abs() <= FINAL_SOFTCAP + 1e-4),
            "row {row} GPU speculative logits violated final_logit_softcapping={FINAL_SOFTCAP}"
        );
        let diff = tolerance::max_abs_diff(g, c);
        assert!(
            diff < PARITY_TOL,
            "row {row} GPU speculative verify diverged from CPU reference: max_diff={diff:e}"
        );
    }
    Ok(())
}

#[test]
fn lockstep_gpu_rejects_and_coalesced_wave_matches_gated_norm_and_softcap() -> Result<()> {
    let Some(gpu_dev) = try_gpu_device()? else {
        return Ok(());
    };
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let mut model = make_dummy_model(gpu_dev, &cfg);
    attach_gigachat4_features(&mut model)?;

    let mut s0 = SessionState::for_model(&model);
    let mut s1 = SessionState::for_model(&model);
    let mut out0 = vec![0.0_f32; cfg.vocab_size];
    let mut out1 = vec![0.0_f32; cfg.vocab_size];
    let slots = [
        HeterogeneousBranchSlot {
            branch_idx: 0,
            token: 1,
            pos_offset: 0,
            seq_len: 1,
            state: &mut s0,
            out_logits: &mut out0,
        },
        HeterogeneousBranchSlot {
            branch_idx: 1,
            token: 2,
            pos_offset: 0,
            seq_len: 1,
            state: &mut s1,
            out_logits: &mut out1,
        },
    ];
    assert!(
        !can_use_batched_gpu_lockstep(&model, &slots, false),
        "can_use_batched_gpu_lockstep must decline models requiring per-token GPU prefill"
    );

    let d = cfg.hidden_size;
    let v = cfg.vocab_size;
    let h_rows = vec![seeded_vec(d, 0x701, 1.4), seeded_vec(d, 0x702, 1.4)];
    let wave_logits = project_coalesced_wave_lm_head(&model, &h_rows)?;
    for (row_idx, (h, got)) in h_rows.iter().zip(&wave_logits).enumerate() {
        let mut normed = vec![0.0_f32; d];
        let mut expected = vec![0.0_f32; v];
        model.norm.forward(h, &mut normed);
        model.lm_head.forward(&normed, &mut expected);
        for val in &mut expected {
            *val = (*val / FINAL_SOFTCAP).tanh() * FINAL_SOFTCAP;
        }
        let diff = tolerance::max_abs_diff(got, &expected);
        assert!(
            diff < PARITY_TOL,
            "coalesced wave LM head row {row_idx} diverged from CPU gated norm + softcap: max_diff={diff:e}"
        );
    }

    let mut wave_h = h_rows.clone();
    let _backend = evaluate_coalesced_layer_mlp_on_model(&model, 0, &mut wave_h, None)?;
    let layer0 = &model.layers[0];
    let MlpModule::Dense(dense) = &layer0.mlp else {
        return Err(flm_common::Error::Config(
            "expected dense layer 0".to_owned(),
        ));
    };
    let post_ffn = layer0.post_feedforward_layernorm.as_ref().ok_or_else(|| {
        flm_common::Error::Config("expected post_feedforward_layernorm".to_owned())
    })?;
    for (row_idx, (orig, got)) in h_rows.iter().zip(&wave_h).enumerate() {
        let mut m_in = vec![0.0_f32; d];
        let mut raw_delta = vec![0.0_f32; d];
        let mut normed_delta = vec![0.0_f32; d];
        layer0.post_attention_layernorm.forward(orig, &mut m_in);
        dense.forward(&m_in, &mut raw_delta);
        post_ffn.forward(&raw_delta, &mut normed_delta);
        let expected: Vec<f32> = orig.iter().zip(&normed_delta).map(|(a, b)| a + b).collect();
        let diff = tolerance::max_abs_diff(got, &expected);
        assert!(
            diff < PARITY_TOL,
            "coalesced wave MLP row {row_idx} dropped post_feedforward_layernorm: max_diff={diff:e}"
        );
    }
    Ok(())
}

#[test]
fn cpu_device_executes_gigachat4_clamp_gate_up_and_clamped_swiglu_kernels() -> Result<()> {
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let gate_in = vec![-120.0_f32, -2.0, 0.5, 18.0];
    let up_in = vec![-25.0_f32, -1.5, 3.0, 25.0];
    let limit = 10.0_f32;
    let g_buf = gpu_compute::TypedBuffer::<f32>::storage_from(cpu_dev.as_ref(), &gate_in)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let u_buf = gpu_compute::TypedBuffer::<f32>::storage_from(cpu_dev.as_ref(), &up_in)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let out_gate_buf = gpu_compute::TypedBuffer::<f32>::storage(cpu_dev.as_ref(), gate_in.len())
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let out_up_buf = gpu_compute::TypedBuffer::<f32>::storage(cpu_dev.as_ref(), up_in.len())
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let sw_buf = gpu_compute::TypedBuffer::<f32>::storage(cpu_dev.as_ref(), gate_in.len())
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let k_pair = flm_ops::kernels::compile_clamp_gate_up_kernel(cpu_dev.as_ref())?;
    let k_sw = flm_ops::kernels::compile_clamped_swiglu_kernel(cpu_dev.as_ref())?;
    let mut cmd = gpu_compute::CommandStream::recording(Arc::clone(&cpu_dev))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    flm_ops::kernels::record_clamp_gate_up(
        &mut cmd,
        k_pair.as_ref(),
        &flm_ops::kernels::ClampGateUpBindings {
            in_gate: &g_buf,
            in_up: &u_buf,
            out_gate: &out_gate_buf,
            out_up: &out_up_buf,
        },
        gate_in.len(),
        limit,
    )?;
    flm_ops::kernels::record_clamped_swiglu(
        &mut cmd,
        k_sw.as_ref(),
        &flm_ops::kernels::ClampedSwigluBindings {
            in_gate: &g_buf,
            in_up: &u_buf,
            out_y: &sw_buf,
        },
        gate_in.len(),
        limit,
    )?;
    cmd.submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let mut got_g = vec![0.0_f32; gate_in.len()];
    let mut got_u = vec![0.0_f32; up_in.len()];
    let mut got_sw = vec![0.0_f32; gate_in.len()];
    out_gate_buf
        .read_into(&mut got_g)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    out_up_buf
        .read_into(&mut got_u)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    sw_buf
        .read_into(&mut got_sw)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    assert_eq!(got_g, vec![-80.0_f32, -2.0, 0.5, 10.0]);
    assert_eq!(got_u, vec![-10.0_f32, -1.5, 3.0, 10.0]);
    let mut ref_sw = vec![0.0_f32; gate_in.len()];
    flm_ops::kernels::clamped_swiglu_cpu(&gate_in, &up_in, limit, &mut ref_sw)?;
    assert!(tolerance::max_abs_diff(&got_sw, &ref_sw) < 1e-6);
    Ok(())
}

#[test]
fn cpu_lockstep_with_embedding_multiplier_matches_single_branch_decode() -> Result<()> {
    use flm_engine::decode::{PositionVectorMode, decode_step, decode_step_heterogeneous_lockstep};

    const EMBED_MULT: f32 = 3.0;
    const BRANCH_TOKENS: [u32; 2] = [3, 7];

    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let base_model = make_dummy_model(cpu_dev, &cfg);
    let mut scaled_spec = base_model.spec().clone();
    scaled_spec.quirks.scaling_mut().embedding_multiplier = Some(EMBED_MULT);
    let model = base_model.with_spec(scaled_spec);
    let vocab = cfg.vocab_size;

    let mut lock_s0 = SessionState::for_model(&model);
    let mut lock_s1 = SessionState::for_model(&model);
    let mut lock_out0 = vec![0.0_f32; vocab];
    let mut lock_out1 = vec![0.0_f32; vocab];
    let mut slots = [
        HeterogeneousBranchSlot {
            branch_idx: 0,
            token: BRANCH_TOKENS[0],
            pos_offset: 0,
            seq_len: 1,
            state: &mut lock_s0,
            out_logits: &mut lock_out0,
        },
        HeterogeneousBranchSlot {
            branch_idx: 1,
            token: BRANCH_TOKENS[1],
            pos_offset: 0,
            seq_len: 1,
            state: &mut lock_s1,
            out_logits: &mut lock_out1,
        },
    ];
    let _metrics = decode_step_heterogeneous_lockstep(
        &model,
        &mut slots,
        PositionVectorMode::HeterogeneousVector,
    )?;

    let mut ref_s0 = SessionState::for_model(&model);
    let mut ref_s1 = SessionState::for_model(&model);
    let mut ref_out0 = vec![0.0_f32; vocab];
    let mut ref_out1 = vec![0.0_f32; vocab];
    decode_step(&model, BRANCH_TOKENS[0], &mut ref_s0, &mut ref_out0)?;
    decode_step(&model, BRANCH_TOKENS[1], &mut ref_s1, &mut ref_out1)?;

    let diff0 = tolerance::max_abs_diff(&lock_out0, &ref_out0);
    let diff1 = tolerance::max_abs_diff(&lock_out1, &ref_out1);
    assert!(
        diff0 < PARITY_TOL,
        "branch 0 lockstep diverged under embedding_multiplier={EMBED_MULT} (double scaling?): max_diff={diff0:e}"
    );
    assert!(
        diff1 < PARITY_TOL,
        "branch 1 lockstep diverged under embedding_multiplier={EMBED_MULT} (double scaling?): max_diff={diff1:e}"
    );
    Ok(())
}

#[test]
fn layer_range_and_coalesced_wave_honor_post_self_attn_norm_and_multipliers() -> Result<()> {
    use flm_engine::device::{
        DevicePlacementPlan, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor,
    };

    const EMBED_MULT: f32 = 2.5;
    const RESIDUAL_MULT: f32 = 0.4;
    const SEQ_TOKENS: [u32; 3] = [2, 5, 9];

    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let base_model = make_dummy_model(cpu_dev, &cfg);
    let mut scaled_spec = base_model.spec().clone();
    {
        let scaling = scaled_spec.quirks.scaling_mut();
        scaling.embedding_multiplier = Some(EMBED_MULT);
        scaling.residual_multiplier = Some(RESIDUAL_MULT);
    }
    let mut model = base_model.with_spec(scaled_spec);
    let d = cfg.hidden_size;
    for (idx, layer) in model.layers.iter_mut().enumerate() {
        let post_attn_w: Vec<f32> = seeded_vec(d, 0x900 + idx as u64, 0.3)
            .into_iter()
            .map(|v| 1.2 + v)
            .collect();
        let post_ffn_w: Vec<f32> = seeded_vec(d, 0xA00 + idx as u64, 0.3)
            .into_iter()
            .map(|v| 0.85 + v)
            .collect();
        layer.post_self_attn_layernorm = Some(RmsNorm::new(d, 1e-6, post_attn_w));
        layer.post_feedforward_layernorm = Some(RmsNorm::new(d, 1e-6, post_ffn_w));
    }

    let model = Arc::new(model);
    let num_layers = model.layers.len();
    let mut ref_state = flm_model::ModelState::for_model(&model);
    let mut ref_logits = vec![0.0_f32; cfg.vocab_size];
    model.forward(&SEQ_TOKENS, &mut ref_state, &mut ref_logits)?;

    let exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        LayerRange {
            start: 0,
            end: num_layers,
            device: 0,
        },
        flm_common::ExecutionPlan::derive(
            model.spec(),
            &flm_common::HostCapabilities::new(4 << 30, 1 << 30, 2 << 30, true),
            &flm_common::SessionShape::default(),
        )?
        .policy,
    )?);
    let mut pipe = LayerRangePipeline::new(
        Arc::clone(&model),
        DevicePlacementPlan::single_device(num_layers, 0),
        vec![exec],
    )?;
    let mut range_logits = vec![0.0_f32; cfg.vocab_size];
    let _stages = pipe.forward(&SEQ_TOKENS, &mut range_logits)?;
    let range_diff = tolerance::max_abs_diff(&range_logits, &ref_logits);
    assert!(
        range_diff < PARITY_TOL,
        "LayerRangePipeline diverged from Model::forward with post_self_attn_layernorm + embedding/residual multipliers: max_diff={range_diff:e}"
    );

    let h_rows = vec![seeded_vec(d, 0xB01, 1.1), seeded_vec(d, 0xB02, 1.1)];
    let mut wave_h = h_rows.clone();
    let _backend = evaluate_coalesced_layer_mlp_on_model(&model, 0, &mut wave_h, None)?;
    let layer0 = &model.layers[0];
    let MlpModule::Dense(dense) = &layer0.mlp else {
        return Err(flm_common::Error::Config(
            "expected dense layer 0".to_owned(),
        ));
    };
    let post_ffn = layer0.post_feedforward_layernorm.as_ref().ok_or_else(|| {
        flm_common::Error::Config("expected post_feedforward_layernorm".to_owned())
    })?;
    for (row_idx, (orig, got)) in h_rows.iter().zip(&wave_h).enumerate() {
        let mut m_in = vec![0.0_f32; d];
        let mut raw_delta = vec![0.0_f32; d];
        let mut normed_delta = vec![0.0_f32; d];
        layer0.post_attention_layernorm.forward(orig, &mut m_in);
        dense.forward(&m_in, &mut raw_delta);
        post_ffn.forward(&raw_delta, &mut normed_delta);
        let expected: Vec<f32> = orig
            .iter()
            .zip(&normed_delta)
            .map(|(a, b)| a + b * RESIDUAL_MULT)
            .collect();
        let wave_diff = tolerance::max_abs_diff(got, &expected);
        assert!(
            wave_diff < PARITY_TOL,
            "coalesced wave MLP row {row_idx} diverged under residual_multiplier={RESIDUAL_MULT}: max_diff={wave_diff:e}"
        );
    }
    Ok(())
}

#[test]
fn affine8_multimodal_embedding_gather_falls_back_cleanly_to_cpu_scatter() -> Result<()> {
    use flm_common::Shape;
    use flm_engine::prefill::multimodal::{
        assemble_prompt_plan_embeddings, assemble_prompt_plan_embeddings_gpu,
    };
    use flm_model::modules::linear::{QuantLinear, RepackedTiles};
    use flm_ops::tensor::GpuTensor;
    use flm_tokenizer::plan::{
        MediaGrid, MediaKind, MediaSlot, MediaSlotId, MediaSource, PlanSegment, PositionPlan,
        PromptPlan,
    };

    let dev = match try_gpu_device()? {
        Some(gpu_dev) => gpu_dev,
        None => select_compute_device(DevicePreference::Cpu)?,
    };
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let mut model = make_dummy_model(Arc::clone(&dev), &cfg);
    let vocab = cfg.vocab_size;
    let hidden = cfg.hidden_size;
    let dense_emb = seeded_vec(vocab * hidden, 0x00C0_DEA8, 0.9);
    let affine8 = flm_quant::quantize_affine8_default(
        &dense_emb,
        vocab,
        hidden,
        flm_quant::Estimator::RoundToNearest,
    )?;
    model.word_embeddings = QuantLinear::from_repacked_tiles(RepackedTiles::Affine8(affine8));
    assert!(model.word_embeddings.is_non_affine4());

    let grid = MediaGrid::new(1, 1, 2);
    let slot = MediaSlot::new(
        [0x55_u8; 32],
        MediaKind::Image,
        grid,
        MediaSource::Bytes(Vec::new()),
    );
    let segments = vec![
        PlanSegment::Text { ids: 0..2 },
        PlanSegment::Media {
            slot: MediaSlotId::new(0),
            kind: MediaKind::Image,
            grid,
        },
        PlanSegment::Text { ids: 2..3 },
    ];
    let positions = PositionPlan::Linear;
    let plan = PromptPlan::new(vec![1, 5, 11], segments, vec![slot], positions);
    let media_host = seeded_vec(grid.token_count() * hidden, 0x00BE_EF01, 0.5);
    let media_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([grid.token_count(), hidden]),
        &media_host,
    )?;

    let mut ref_h = vec![0.0_f32; plan.len() * hidden];
    assemble_prompt_plan_embeddings(&model, &plan, &[media_host.as_slice()], &mut ref_h)?;

    let mut sess = SessionState::for_model(&model);
    let out_h_gpu = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([plan.len(), hidden]))?;
    assemble_prompt_plan_embeddings_gpu(&model, &plan, &[&media_gpu], &out_h_gpu, &mut sess)?;
    let got_h = out_h_gpu.read_f32()?;

    let diff = tolerance::max_abs_diff(&got_h, &ref_h);
    assert!(
        diff < PARITY_TOL,
        "Affine8 multimodal embedding gather diverged from CPU reference: max_diff={diff:e}"
    );
    Ok(())
}

#[test]
fn max_single_kv_buffer_bytes_per_token_exact_mla_and_gqa_math() -> Result<()> {
    use flm_common::{
        AttentionKind, CfgIdx, HeadCount, KvPrecision, LayerIdx, LayerPlan, MlpKind,
        gqa_q4_combined_kv_bytes_per_token, gqa_q8_0_combined_kv_bytes_per_token,
        max_single_kv_buffer_bytes_per_token,
        spec::{AttentionSpec, GqaRopeMode, GqaSpec, MlaSpec},
    };

    let cpu_dev = select_compute_device(DevicePreference::Cpu)?;
    let cfg = ModelConfig::from_json_str(&TinyModelSpec::default().config_json_string())?;
    let dummy = make_dummy_model(cpu_dev, &cfg);
    let mut mla_spec = dummy.spec().clone();
    mla_spec.attn_cfgs = vec![
        AttentionSpec::Mla(MlaSpec {
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            num_heads: HeadCount::new(32),
        }),
        AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(32),
            kv_heads: HeadCount::new(4),
            head_dim: 128,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        }),
    ];
    mla_spec.layers = vec![
        LayerPlan::new(
            LayerIdx::new(0),
            AttentionKind::Mla,
            CfgIdx::new(0),
            MlpKind::Dense,
            CfgIdx::new(0),
        ),
        LayerPlan::new(
            LayerIdx::new(1),
            AttentionKind::Gqa,
            CfgIdx::new(1),
            MlpKind::Dense,
            CfgIdx::new(0),
        ),
    ];

    // GigaChat4 MLA (layer 0): kv_lora_rank=512, qk_rope_head_dim=64, DSA index_head_dim=128.
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::WhtKv4, Some(128), Some(0..1)),
        512
    );
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::WhtKv4, None, Some(0..1)),
        416
    );
    for prec in [KvPrecision::Bf16, KvPrecision::F32, KvPrecision::Fp8E4m3] {
        assert_eq!(
            max_single_kv_buffer_bytes_per_token(&mla_spec, prec, Some(128), Some(0..1)),
            2_304
        );
        assert_eq!(
            max_single_kv_buffer_bytes_per_token(&mla_spec, prec, None, Some(0..1)),
            2_304
        );
    }

    // GQA (layer 1): kv_heads=4, head_dim=128 -> kv_dim=512.
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::F32, None, Some(1..2)),
        4_096
    );
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::Bf16, None, Some(1..2)),
        2_048
    );
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::Fp8E4m3, None, Some(1..2)),
        1_024
    );
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::WhtKv4, None, Some(1..2)),
        576
    );
    // Unscoped full-model max picks max(MLA, GQA).
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::Bf16, None, None),
        2_304
    );
    assert_eq!(
        max_single_kv_buffer_bytes_per_token(&mla_spec, KvPrecision::F32, None, None),
        4_096
    );
    assert_eq!(gqa_q8_0_combined_kv_bytes_per_token(512), 1_152);
    assert_eq!(gqa_q4_combined_kv_bytes_per_token(512), 576);
    assert_eq!(gqa_q8_0_combined_kv_bytes_per_token(96), 216);
    assert_eq!(gqa_q4_combined_kv_bytes_per_token(96), 144);
    Ok(())
}
