// verification-level: V5
//! Gate R verification for:
//! 1. Eliminating spurious per-token GPU fence + KDA state download storms during ordinary
//!    shard prefill (`batch_tokens = 4` and `batch_tokens = 16`, `capture_speculative_snapshots = false`),
//!    while preserving exact KDA rollback snapshots when `capture_speculative_snapshots = true`.
//! 2. Preventing short-prompt wavefront micro-batch over-fragmentation in
//!    `auto_tune_prefill_microbatch` and `LayerRangePipeline::forward_prefill_pipelined`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::{Error, GenerationConfig, Result};
use flm_engine::{
    Engine,
    device::{
        DevicePlacementPlan, DevicePreference, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, RemoteLayerRangeResponse, SplitMode,
        layer_range::RangeModelState,
        layer_range_gpu::GpuLayerRangeResources,
        layer_range_prefill::{MIN_AUTO_MICROBATCH_TOKENS, auto_tune_prefill_microbatch},
        select_compute_device,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{ModelConfig, model::AttentionModule};

const EXPECTED_MIN_AUTO_MICROBATCH: usize = 16;
const DEFAULT_MAX_MICROBATCH: usize = 256;
const CAP_64_MICROBATCH: usize = 64;
const CAP_128_MICROBATCH: usize = 128;
const TEST_NUM_LAYERS: usize = 4;
const TEST_HIDDEN_SIZE: usize = 64;
const TEST_VOCAB_SIZE: usize = 64;
const TEST_NUM_HEADS: usize = 4;
const TEST_HEAD_DIM: usize = 16;
const TEST_INTERMEDIATE: usize = 128;
const TEST_MOE_INTERMEDIATE: usize = 64;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_TOP_K: usize = 2;
const TEST_MAX_POS: usize = 256;
const TEST_SEED: u64 = 0x2026_1204;
const BATCH_4: usize = 4;
const BATCH_16: usize = 16;
const COSINE_SIMILARITY_FLOOR: f64 = 0.9999;
const MAX_ABS_DIFF_TOL: f32 = 1.0e-3;
const ACTIVATION_SCALE: f32 = 0.031_25;
const ACTIVATION_PHASE_MOD: usize = 29;
const ACTIVATION_PHASE_CENTER: f32 = 14.0;
const TOKEN_STEP_MUL: usize = 7;
const TOKEN_STEP_ADD: usize = 3;

fn hybrid_kda_config() -> Result<ModelConfig> {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = TEST_NUM_LAYERS;
    cfg.layer_group_size = 2;
    cfg.first_k_dense_replace = 1;
    cfg.hidden_size = TEST_HIDDEN_SIZE;
    cfg.num_attention_heads = TEST_NUM_HEADS;
    cfg.num_key_value_heads = TEST_NUM_HEADS;
    cfg.head_dim = TEST_HEAD_DIM;
    cfg.intermediate_size = TEST_INTERMEDIATE;
    cfg.moe_intermediate_size = TEST_MOE_INTERMEDIATE;
    cfg.moe_shared_expert_intermediate_size = TEST_MOE_INTERMEDIATE;
    cfg.num_experts = TEST_NUM_EXPERTS;
    cfg.num_experts_per_tok = TEST_TOP_K;
    cfg.vocab_size = TEST_VOCAB_SIZE;
    cfg.max_position_embeddings = TEST_MAX_POS;
    Ok(cfg)
}

fn f32_kv_policy(model: &Arc<flm_engine::Model>) -> Result<flm_common::policy::ExecutionPolicy> {
    let dummy_tok: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let engine = Engine::new(Arc::clone(model), dummy_tok, GenerationConfig::default())?;
    let mut policy = engine.policy;
    policy.quant.kv = flm_common::KvPrecision::F32;
    Ok(policy)
}

fn synthetic_hidden(
    batch_tokens: usize,
    hidden_size: usize,
    seed_offset: usize,
) -> Result<Vec<f32>> {
    let total = batch_tokens.saturating_mul(hidden_size);
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let rem = u16::try_from(
            (idx.saturating_mul(5).saturating_add(seed_offset)) % ACTIVATION_PHASE_MOD,
        )
        .map_err(|err| Error::InvalidShape(err.to_string()))?;
        out.push((f32::from(rem) - ACTIVATION_PHASE_CENTER) * ACTIVATION_SCALE);
    }
    Ok(out)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite activation: x={x}, y={y}"
        );
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom > 0.0 { dot / denom } else { 1.0 }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[derive(Debug)]
struct BatchRecordingExecutor {
    inner: Arc<LocalLayerRangeExecutor>,
    recorded_batches: Mutex<Vec<(usize, usize)>>,
}

impl BatchRecordingExecutor {
    fn new(inner: Arc<LocalLayerRangeExecutor>) -> Self {
        Self {
            inner,
            recorded_batches: Mutex::new(Vec::new()),
        }
    }

    fn take_batches(&self) -> Result<Vec<(usize, usize)>> {
        let mut guard = self
            .recorded_batches
            .lock()
            .map_err(|err| Error::Compute(format!("recorded_batches poisoned: {err}")))?;
        Ok(std::mem::take(&mut *guard))
    }
}

impl LayerRangeExecutor for BatchRecordingExecutor {
    fn served_range(&self) -> LayerRange {
        self.inner.served_range()
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> Result<RemoteLayerRangeResponse> {
        {
            let mut guard = self
                .recorded_batches
                .lock()
                .map_err(|err| Error::Compute(format!("recorded_batches poisoned: {err}")))?;
            guard.push((req.seq_pos, req.batch_tokens));
        }
        self.inner.forward_layer_range(req)
    }

    fn reset_session(&self, session_id: Option<&str>) -> Result<()> {
        self.inner.reset_session(session_id)
    }

    fn rollback_session(&self, session_id: Option<&str>, seq_pos: usize) -> Result<()> {
        self.inner.rollback_session(session_id, seq_pos)
    }
}

fn synthetic_tokens(len: usize) -> Result<Vec<u32>> {
    let mut toks = Vec::with_capacity(len);
    for idx in 0..len {
        let id = u32::try_from(
            (idx.saturating_mul(TOKEN_STEP_MUL)
                .saturating_add(TOKEN_STEP_ADD))
                % TEST_VOCAB_SIZE,
        )
        .map_err(|err| Error::InvalidShape(err.to_string()))?;
        toks.push(id);
    }
    Ok(toks)
}

#[test]
fn test_auto_tune_prefill_microbatch_prevents_short_prompt_fragmentation() {
    assert_eq!(MIN_AUTO_MICROBATCH_TOKENS, EXPECTED_MIN_AUTO_MICROBATCH);

    // 2 stages: min_auto_prompt = 2 * 2 * 16 = 64 -> 16..63 stay single-sweep; >= 64 pipelines.
    for prompt_len in [16_usize, 25, 28, 32, 48, 63] {
        let eff_256 = auto_tune_prefill_microbatch(prompt_len, 2, DEFAULT_MAX_MICROBATCH);
        assert!(
            eff_256 >= prompt_len,
            "2 stages, len={prompt_len}, max=256: expected single-sweep >= {prompt_len}, got {eff_256}"
        );
        let eff_64 = auto_tune_prefill_microbatch(prompt_len, 2, CAP_64_MICROBATCH);
        assert!(
            eff_64 >= prompt_len,
            "2 stages, len={prompt_len}, max=64: expected single-sweep >= {prompt_len}, got {eff_64}"
        );
    }
    assert_eq!(
        auto_tune_prefill_microbatch(64, 2, DEFAULT_MAX_MICROBATCH),
        EXPECTED_MIN_AUTO_MICROBATCH
    );
    assert_eq!(
        auto_tune_prefill_microbatch(128, 2, DEFAULT_MAX_MICROBATCH),
        32
    );

    // 4 stages: min_auto_prompt = 4 * 2 * 16 = 128 -> 16..127 stay single-sweep; >= 128 pipelines.
    for prompt_len in [16_usize, 28, 64, 96, 127] {
        let eff_256 = auto_tune_prefill_microbatch(prompt_len, 4, DEFAULT_MAX_MICROBATCH);
        assert!(
            eff_256 >= prompt_len,
            "4 stages, len={prompt_len}, max=256: expected single-sweep >= {prompt_len}, got {eff_256}"
        );
        let eff_128 = auto_tune_prefill_microbatch(prompt_len, 4, CAP_128_MICROBATCH);
        assert!(
            eff_128 >= prompt_len,
            "4 stages, len={prompt_len}, max=128: expected single-sweep >= {prompt_len}, got {eff_128}"
        );
    }
    assert_eq!(
        auto_tune_prefill_microbatch(128, 4, DEFAULT_MAX_MICROBATCH),
        EXPECTED_MIN_AUTO_MICROBATCH
    );

    // 6 stages: min_auto_prompt = 6 * 2 * 16 = 192 -> 16..191 stay single-sweep; >= 192 pipelines.
    for prompt_len in [16_usize, 25, 28, 48, 64, 128, 191] {
        let eff = auto_tune_prefill_microbatch(prompt_len, 6, DEFAULT_MAX_MICROBATCH);
        assert!(
            eff >= prompt_len,
            "6 stages, len={prompt_len}, max=256: expected single-sweep >= {prompt_len}, got {eff}"
        );
    }
    for prompt_len in [192_usize, 256, 384, 512] {
        let eff = auto_tune_prefill_microbatch(prompt_len, 6, DEFAULT_MAX_MICROBATCH);
        assert!(
            eff >= EXPECTED_MIN_AUTO_MICROBATCH && eff < prompt_len,
            "6 stages, len={prompt_len}: expected pipelined wave in 16..{prompt_len}, got {eff}"
        );
    }
    assert_eq!(
        auto_tune_prefill_microbatch(192, 6, DEFAULT_MAX_MICROBATCH),
        EXPECTED_MIN_AUTO_MICROBATCH
    );
    assert_eq!(
        auto_tune_prefill_microbatch(384, 6, DEFAULT_MAX_MICROBATCH),
        32
    );

    // Explicit small caller-passed microbatch sizes (unit tests) pass straight through unchanged.
    for explicit_small in [2_usize, 3, 4, 8, 16] {
        assert_eq!(
            auto_tune_prefill_microbatch(28, 6, explicit_small),
            explicit_small
        );
        assert_eq!(
            auto_tune_prefill_microbatch(12, 4, explicit_small),
            explicit_small
        );
    }

    // Single stage never splits below max_microbatch_tokens.
    assert_eq!(
        auto_tune_prefill_microbatch(512, 1, DEFAULT_MAX_MICROBATCH),
        DEFAULT_MAX_MICROBATCH
    );
}

#[test]
fn test_wavefront_prefill_pipeline_single_sweep_vs_explicit_small_and_long_prompt() -> Result<()> {
    let cpu_dev = flm_engine::device::create_cpu_device();
    let cfg = hybrid_kda_config()?;
    let model = Arc::new(build_seeded_random_model(cpu_dev, &cfg, TEST_SEED));
    let policy = f32_kv_policy(&model)?;

    let ranges: Vec<LayerRange> = (0..TEST_NUM_LAYERS)
        .map(|idx| LayerRange {
            start: idx,
            end: idx + 1,
            device: idx,
        })
        .collect();
    let mut rec_execs = Vec::with_capacity(TEST_NUM_LAYERS);
    let mut dyn_execs: Vec<Arc<dyn LayerRangeExecutor>> = Vec::with_capacity(TEST_NUM_LAYERS);
    for &r in &ranges {
        let local = Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&model),
            r,
            policy.clone(),
        )?);
        let rec = Arc::new(BatchRecordingExecutor::new(local));
        dyn_execs.push(Arc::<BatchRecordingExecutor>::clone(&rec));
        rec_execs.push(rec);
    }
    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges,
        embed_device: 0,
        head_device: 0,
    };
    let mut pipe = LayerRangePipeline::new(Arc::clone(&model), plan, dyn_execs)?;

    // 1. Short 28-token prompt across 4 stages with default cap (128) -> SINGLE sweep (1 batch of 28).
    let short_prompt = synthetic_tokens(28)?;
    let mut short_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    pipe.forward_prefill_pipelined(&short_prompt, CAP_128_MICROBATCH, &mut short_logits)?;
    for (stage_idx, rec) in rec_execs.iter().enumerate() {
        let batches = rec.take_batches()?;
        assert_eq!(
            batches,
            vec![(0, 28)],
            "stage {stage_idx} fragmented 28-token short prompt into {batches:?}"
        );
    }

    // 2. Explicit small microbatch_tokens = 4 on 16-token prompt -> preserves multi-wave pipelining!
    pipe.begin_sequence();
    let explicit_prompt = synthetic_tokens(16)?;
    let mut explicit_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    pipe.forward_prefill_pipelined(&explicit_prompt, 4, &mut explicit_logits)?;
    for (stage_idx, rec) in rec_execs.iter().enumerate() {
        let batches = rec.take_batches()?;
        assert_eq!(
            batches,
            vec![(0, 4), (4, 4), (8, 4), (12, 4)],
            "stage {stage_idx} failed explicit microbatch=4 pipelining: {batches:?}"
        );
    }

    // 3. Long 128-token prompt across 4 stages with default cap (256) -> 8 waves of 16 tokens.
    pipe.begin_sequence();
    let long_prompt = synthetic_tokens(128)?;
    let mut long_logits = vec![0.0_f32; TEST_VOCAB_SIZE];
    pipe.forward_prefill_pipelined(&long_prompt, DEFAULT_MAX_MICROBATCH, &mut long_logits)?;
    for (stage_idx, rec) in rec_execs.iter().enumerate() {
        let batches = rec.take_batches()?;
        assert_eq!(
            batches.len(),
            8,
            "stage {stage_idx} expected 8 waves of 16 for 128 tokens across 4 stages, got {batches:?}"
        );
        for &(pos, bt) in &batches {
            assert_eq!(
                bt, EXPECTED_MIN_AUTO_MICROBATCH,
                "unexpected wave size at pos={pos}"
            );
        }
    }

    Ok(())
}

#[test]
fn test_gpu_kda_ordinary_prefill_zero_snapshots_and_per_token_parity() -> Result<()> {
    let gpu_dev = select_compute_device(DevicePreference::Vulkan)
        .or_else(|_vk_err| select_compute_device(DevicePreference::Wgpu))?;
    assert!(
        !gpu_dev.as_any().is::<flm_ops::CpuDevice>(),
        "Vulkan/WebGPU device must be available on test host"
    );

    let cfg = hybrid_kda_config()?;
    let model = Arc::new(build_seeded_random_model(gpu_dev, &cfg, TEST_SEED ^ 0x55AA));
    assert!(
        model
            .layers
            .iter()
            .any(|layer| matches!(layer.attention, AttentionModule::Kda(_))),
        "test model must contain at least one KDA layer"
    );
    let full = LayerRange {
        start: 0,
        end: TEST_NUM_LAYERS,
        device: 0,
    };
    let policy = f32_kv_policy(&model)?;
    let gpu_res = GpuLayerRangeResources::try_new(&model, full)?
        .ok_or_else(|| Error::Compute("expected GPU GpuLayerRangeResources".to_owned()))?;

    let mut expected_single_submits = 0_u64;
    for (case_idx, batch_len) in [BATCH_4, BATCH_16].into_iter().enumerate() {
        let input = synthetic_hidden(batch_len, TEST_HIDDEN_SIZE, case_idx.saturating_mul(17))?;

        let mut rs_batch = RangeModelState::for_range(&model, &policy, full);
        let req_batch = RemoteLayerRangeRequest {
            start_layer: 0,
            end_layer: TEST_NUM_LAYERS,
            seq_pos: 0,
            batch_tokens: batch_len,
            hidden_size: TEST_HIDDEN_SIZE,
            hidden_state: input.clone(),
            session_id: Some(format!("ordinary-prefill-{batch_len}")),
            tokens: None,
            capture_speculative_snapshots: false,
        };
        let resp_batch = gpu_res.forward_range_gpu(&model, &req_batch, 0, &mut rs_batch)?;
        expected_single_submits = expected_single_submits.saturating_add(1);
        assert_eq!(
            gpu_res.gpu_single_submit_batches_total(),
            expected_single_submits,
            "ordinary prefill batch_tokens={batch_len} must execute via single-submit GPU batch"
        );

        // Ordinary prefill must record ZERO KDA snapshots (no per-token or end-of-batch download storm).
        assert!(
            rs_batch.kda_snapshots.is_empty(),
            "ordinary prefill batch_tokens={batch_len} recorded unexpected KDA snapshots: {:?}",
            rs_batch.kda_snapshots.keys().collect::<Vec<_>>()
        );

        // Sequential per-token reference forward (batch_tokens = 1 repeated batch_len times).
        let mut rs_seq = RangeModelState::for_range(&model, &policy, full);
        let mut seq_out = Vec::with_capacity(input.len());
        for step in 0..batch_len {
            let start = step.saturating_mul(TEST_HIDDEN_SIZE);
            let end = start.saturating_add(TEST_HIDDEN_SIZE);
            let row = input
                .get(start..end)
                .ok_or_else(|| Error::InvalidShape(format!("missing row {step}")))?;
            let req_tok = RemoteLayerRangeRequest {
                start_layer: 0,
                end_layer: TEST_NUM_LAYERS,
                seq_pos: step,
                batch_tokens: 1,
                hidden_size: TEST_HIDDEN_SIZE,
                hidden_state: row.to_vec(),
                session_id: Some(format!("seq-ref-{batch_len}")),
                tokens: None,
                capture_speculative_snapshots: false,
            };
            let resp_tok = gpu_res.forward_range_gpu(&model, &req_tok, 0, &mut rs_seq)?;
            seq_out.extend_from_slice(&resp_tok.hidden_state);
        }

        let cos = cosine_similarity(&resp_batch.hidden_state, &seq_out);
        let diff = max_abs_diff(&resp_batch.hidden_state, &seq_out);
        assert!(
            cos >= COSINE_SIMILARITY_FLOOR && diff <= MAX_ABS_DIFF_TOL,
            "ordinary prefill batch_tokens={batch_len} diverged from per-token forward: cos={cos:.6}, max_abs_diff={diff:.6e}"
        );
    }

    // Speculative mode (`capture_speculative_snapshots = true`) after an ordinary 16-token prefill
    // must capture exact pre-batch + per-step rollback snapshots and restore cleanly on rollback.
    let prefix_input = synthetic_hidden(BATCH_16, TEST_HIDDEN_SIZE, 91)?;
    let spec_input = synthetic_hidden(BATCH_4, TEST_HIDDEN_SIZE, 137)?;
    let probe_input = synthetic_hidden(1, TEST_HIDDEN_SIZE, 211)?;
    let mut rs_spec = RangeModelState::for_range(&model, &policy, full);
    let prefix_req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: TEST_NUM_LAYERS,
        seq_pos: 0,
        batch_tokens: BATCH_16,
        hidden_size: TEST_HIDDEN_SIZE,
        hidden_state: prefix_input.clone(),
        session_id: Some("spec-rollback".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let _prefix_resp = gpu_res.forward_range_gpu(&model, &prefix_req, 0, &mut rs_spec)?;
    expected_single_submits = expected_single_submits.saturating_add(1);
    assert_eq!(
        gpu_res.gpu_single_submit_batches_total(),
        expected_single_submits
    );
    assert!(rs_spec.kda_snapshots.is_empty());

    let spec_req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: TEST_NUM_LAYERS,
        seq_pos: BATCH_16,
        batch_tokens: BATCH_4,
        hidden_size: TEST_HIDDEN_SIZE,
        hidden_state: spec_input.clone(),
        session_id: Some("spec-rollback".to_owned()),
        tokens: None,
        capture_speculative_snapshots: true,
    };
    let _spec_resp = gpu_res.forward_range_gpu(&model, &spec_req, 0, &mut rs_spec)?;
    assert_eq!(
        gpu_res.gpu_single_submit_batches_total(),
        expected_single_submits,
        "speculative verify batch must use per-step snapshot path"
    );
    assert_eq!(
        rs_spec.kda_snapshots.keys().copied().collect::<Vec<_>>(),
        vec![16, 17, 18, 19, 20]
    );

    // Roll back to seq_pos = 18 (2 accepted tokens from the 4-token speculative batch) and verify
    // subsequent token matches a clean reference that never speculated tokens 2..4.
    let rollback_pos = BATCH_16 + 2;
    rs_spec.truncate_to(rollback_pos)?;
    assert_eq!(
        rs_spec.kda_snapshots.keys().copied().collect::<Vec<_>>(),
        vec![16, 17, 18]
    );
    let probe_req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: TEST_NUM_LAYERS,
        seq_pos: rollback_pos,
        batch_tokens: 1,
        hidden_size: TEST_HIDDEN_SIZE,
        hidden_state: probe_input,
        session_id: Some("spec-rollback".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let after_rollback = gpu_res.forward_range_gpu(&model, &probe_req, 0, &mut rs_spec)?;

    let mut rs_clean = RangeModelState::for_range(&model, &policy, full);
    let mut clean_prefix = prefix_input;
    let accepted_elems = 2 * TEST_HIDDEN_SIZE;
    let accepted_slice = spec_input
        .get(..accepted_elems)
        .ok_or_else(|| Error::InvalidShape("missing accepted slice".to_owned()))?;
    clean_prefix.extend_from_slice(accepted_slice);
    let clean_req = RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: TEST_NUM_LAYERS,
        seq_pos: 0,
        batch_tokens: rollback_pos,
        hidden_size: TEST_HIDDEN_SIZE,
        hidden_state: clean_prefix,
        session_id: Some("clean-ref".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    };
    let _clean_pre = gpu_res.forward_range_gpu(&model, &clean_req, 0, &mut rs_clean)?;
    let clean_probe = gpu_res.forward_range_gpu(&model, &probe_req, 0, &mut rs_clean)?;

    let cos = cosine_similarity(&after_rollback.hidden_state, &clean_probe.hidden_state);
    let diff = max_abs_diff(&after_rollback.hidden_state, &clean_probe.hidden_state);
    assert!(
        cos >= COSINE_SIMILARITY_FLOOR && diff <= MAX_ABS_DIFF_TOL,
        "post-rollback KDA state diverged from clean reference: cos={cos:.6}, max_abs_diff={diff:.6e}"
    );
    Ok(())
}

#[test]
fn test_remote_layer_range_request_serde_backward_compatibility() -> Result<()> {
    let legacy_json = r#"{"start_layer":0,"end_layer":2,"seq_pos":4,"batch_tokens":2,"hidden_size":2,"hidden_state":[1.0,2.0,3.0,4.0]}"#;
    let decoded: RemoteLayerRangeRequest = serde_json::from_str(legacy_json)?;
    assert!(!decoded.capture_speculative_snapshots);
    assert_eq!(decoded.session_id, None);
    assert_eq!(decoded.tokens, None);

    let mut with_snaps = decoded;
    with_snaps.capture_speculative_snapshots = true;
    let encoded = serde_json::to_string(&with_snaps)?;
    let roundtrip: RemoteLayerRangeRequest = serde_json::from_str(&encoded)?;
    assert!(roundtrip.capture_speculative_snapshots);
    Ok(())
}
