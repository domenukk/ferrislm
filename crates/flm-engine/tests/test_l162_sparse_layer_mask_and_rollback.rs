// verification-level: V5
//! Integration tests for `L162.C.1` (sparse `ActiveLayerMask` weight loading for layer-range
//! workers and head nodes) and `L162.C.2` (per-session lock isolation and non-destructive
//! prefix rollback `truncate_to` in `LocalLayerRangeExecutor` & `LayerRangePipeline`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use flm_common::{DType, Error, QuantScheme, Result, policy::ExecutionPolicy};
use flm_engine::{
    Model, ModelConfig,
    device::{
        DevicePlacementPlan, LayerRange, LayerRangeExecutor, LayerRangePipeline,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, RemoteLayerRangeResponse, SplitMode,
        Stage,
        layer_range::{LayerScratch, forward_layer_tokens},
    },
};
use flm_model::{
    loader::{
        ActiveLayerMask, LoadOptions, load_model_from_sources_with_arch, load_model_with_layer_mask,
    },
    model::ModelState,
};
use flm_ops::CpuDevice;
use flm_safetensors::SafeTensors;
use flm_testkit::tiny::{LlamaVariant, SyntheticTensor, TinyLlamaSpec};

const NUM_LAYERS: usize = 4;
const SPLIT_LAYER: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const VOCAB_SIZE: usize = 128;
const QUANT_GROUP_SIZE: usize = 64;
const FIXTURE_SEED: u64 = 0x162C_0001;
const LOGIT_TOLERANCE: f32 = 1e-4;
const MAX_MASKED_WEIGHT_PERCENT: usize = 55;
const PERCENT_SCALE: usize = 100;
const PROMPT_A: [u32; 5] = [2, 5, 9, 14, 21];
const PROMPT_B: [u32; 5] = [2, 5, 9, 33, 47];
const PROMPT_PREFIX_ONLY: [u32; 3] = [2, 5, 9];
const PROMPT_SESS_A: [u32; 4] = [4, 8, 15, 16];
const PROMPT_SESS_A_BRANCH: [u32; 4] = [4, 8, 23, 42];
const PROMPT_SESS_B: [u32; 4] = [7, 11, 19, 31];
const PROMPT_SESS_B_BRANCH: [u32; 4] = [7, 11, 29, 37];

const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;

/// Builds a deterministic non-zero safetensors byte buffer from `tensors` so every layer's
/// projections and KV cache entries have distinct, token-sensitive weights.
fn build_seeded_safetensors_bytes(tensors: &[SyntheticTensor], seed: u64) -> Result<Vec<u8>> {
    let mut header: std::collections::BTreeMap<String, serde_json::Value> =
        std::collections::BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        serde_json::json!({"format": "pt", "model_type": "flm-tiny-seeded"}),
    );

    let mut current_offset = 0usize;
    let mut total_payload_bytes = 0usize;
    for tensor in tensors {
        let numel: usize = tensor.shape.iter().product();
        let byte_size = numel.saturating_mul(tensor.dtype.size_bytes());
        let start = current_offset;
        let end = current_offset.saturating_add(byte_size);
        header.insert(
            tensor.name.clone(),
            serde_json::json!({
                "dtype": tensor.dtype.as_safetensors_str(),
                "shape": tensor.shape,
                "data_offsets": [start, end]
            }),
        );
        current_offset = end;
        total_payload_bytes = total_payload_bytes.saturating_add(byte_size);
    }

    let header_json = serde_json::to_string(&header)?;
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload_bytes);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);

    let payload_start = out.len();
    out.resize(payload_start + total_payload_bytes, 0u8);

    let mut rng = seed;
    let mut next_u32 = || -> u32 {
        rng = rng.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        (rng >> 32) as u32
    };

    let mut offset = 0usize;
    for tensor in tensors {
        let numel: usize = tensor.shape.iter().product();
        let byte_size = numel.saturating_mul(tensor.dtype.size_bytes());
        let slice_start = payload_start + offset;
        let slice_end = slice_start + byte_size;
        if let Some(slice) = out.get_mut(slice_start..slice_end) {
            if tensor.name.ends_with("norm.weight") {
                for chunk in slice.as_chunks_mut::<2>().0 {
                    let raw = u16::try_from(next_u32() & 0xFF).unwrap_or(0);
                    let jitter = (f32::from(raw) - 128.0) * 0.001;
                    let val = half::bf16::from_f32(1.0 + jitter).to_le_bytes();
                    chunk.copy_from_slice(&val);
                }
            } else if tensor.name.ends_with(".scales") {
                for chunk in slice.as_chunks_mut::<2>().0 {
                    let raw = u16::try_from(next_u32() & 0x3F).unwrap_or(0);
                    let scale = 0.01 + f32::from(raw) * 0.0005;
                    chunk.copy_from_slice(&half::bf16::from_f32(scale).to_le_bytes());
                }
            } else if tensor.name.ends_with(".biases") {
                for chunk in slice.as_chunks_mut::<2>().0 {
                    let raw = u16::try_from(next_u32() & 0x3F).unwrap_or(0);
                    let bias = -0.08 + f32::from(raw) * 0.0005;
                    chunk.copy_from_slice(&half::bf16::from_f32(bias).to_le_bytes());
                }
            } else if tensor.dtype == DType::U32 {
                for chunk in slice.as_chunks_mut::<4>().0 {
                    chunk.copy_from_slice(&next_u32().to_le_bytes());
                }
            } else if tensor.dtype == DType::BF16 {
                for chunk in slice.as_chunks_mut::<2>().0 {
                    let raw = u16::try_from(next_u32() & 0xFFFF).unwrap_or(0);
                    let v = (f32::from(raw) / 65535.0 - 0.5) * 0.25;
                    chunk.copy_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                }
            }
        }
        offset = offset.saturating_add(byte_size);
    }

    Ok(out)
}

fn build_llama_fixture() -> Result<(Vec<u8>, Arc<SafeTensors>)> {
    let spec = TinyLlamaSpec {
        variant: LlamaVariant::Llama,
        num_layers: NUM_LAYERS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        vocab_size: VOCAB_SIZE,
        quant: QuantScheme::Plain { dtype: DType::BF16 },
    };
    let config_bytes = spec.config_json_string().into_bytes();
    let st_bytes = build_seeded_safetensors_bytes(&spec.build_tensors(), FIXTURE_SEED)?;
    let st = Arc::new(SafeTensors::from_bytes(st_bytes)?);
    Ok((config_bytes, st))
}

fn load_masked_llama(
    config_bytes: &[u8],
    st: &Arc<SafeTensors>,
    mask: ActiveLayerMask,
) -> Result<Model> {
    let device = Arc::new(CpuDevice::new());
    let options = LoadOptions {
        prerouter_weights: None,
        lora_weights: None,
        layer_mask: mask,
    };
    load_model_from_sources_with_arch(config_bytes, st, device, Some("llama"), &options)
}

fn assert_logits_close(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
    let mut max_diff = 0.0_f32;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        assert!(
            a.is_finite() && e.is_finite(),
            "{context}: non-finite logit"
        );
        max_diff = max_diff.max((a - e).abs());
    }
    assert!(
        max_diff < LOGIT_TOLERANCE,
        "{context}: max logit diff {max_diff} >= {LOGIT_TOLERANCE}"
    );
}

#[derive(Debug)]
struct RecordingExecutor {
    inner: Arc<LocalLayerRangeExecutor>,
    recorded_requests: Mutex<Vec<(usize, usize, Option<String>)>>,
}

impl RecordingExecutor {
    fn new(inner: Arc<LocalLayerRangeExecutor>) -> Self {
        Self {
            inner,
            recorded_requests: Mutex::new(Vec::new()),
        }
    }

    fn take_recorded(&self) -> Result<Vec<(usize, usize, Option<String>)>> {
        let mut guard = self
            .recorded_requests
            .lock()
            .map_err(|e| Error::Compute(format!("recorded_requests lock poisoned: {e}")))?;
        Ok(std::mem::take(&mut *guard))
    }
}

impl LayerRangeExecutor for RecordingExecutor {
    fn served_range(&self) -> LayerRange {
        self.inner.served_range()
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> Result<RemoteLayerRangeResponse> {
        {
            let mut guard = self
                .recorded_requests
                .lock()
                .map_err(|e| Error::Compute(format!("recorded_requests lock poisoned: {e}")))?;
            guard.push((req.seq_pos, req.batch_tokens, req.session_id.clone()));
        }
        self.inner.forward_layer_range(req)
    }
}

fn policy_for(model: &Model) -> Result<ExecutionPolicy> {
    Ok(flm_engine::stream_init::derive_policy_for_model(
        model,
        flm_common::policy::MemoryPressure::Normal,
        &flm_common::policy::MemoryConfig::default(),
    )?)
}

fn two_stage_plan(range0: LayerRange, range1: LayerRange) -> DevicePlacementPlan {
    DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range0, range1],
        embed_device: range0.device,
        head_device: range0.device,
    }
}

#[test]
fn test_sparse_layer_mask_skips_inactive_layer_weights_and_rejects_inactive_execution() -> Result<()>
{
    let (config_bytes, st) = build_llama_fixture()?;
    let full_model = load_masked_llama(&config_bytes, &st, ActiveLayerMask::All)?;
    let masked_model =
        load_masked_llama(&config_bytes, &st, ActiveLayerMask::for_worker_range(1, 3))?;

    assert_eq!(masked_model.layers.len(), NUM_LAYERS);
    assert!(!masked_model.layers[0].is_active());
    assert!(masked_model.layers[1].is_active());
    assert!(masked_model.layers[2].is_active());
    assert!(!masked_model.layers[3].is_active());

    assert_eq!(masked_model.layers[0].resident_weight_bytes(), 0);
    assert_eq!(masked_model.layers[3].resident_weight_bytes(), 0);
    assert!(masked_model.layers[1].resident_weight_bytes() > 0);
    assert!(masked_model.layers[2].resident_weight_bytes() > 0);

    let full_bytes = full_model.active_layer_weight_bytes();
    let masked_bytes = masked_model.active_layer_weight_bytes();
    assert!(full_bytes > 0);
    assert!(masked_bytes > 0);
    assert!(
        masked_bytes * PERCENT_SCALE <= full_bytes * MAX_MASKED_WEIGHT_PERCENT,
        "masked [1, 3) active_layer_weight_bytes ({masked_bytes}) must be <= {MAX_MASKED_WEIGHT_PERCENT}% of full ({full_bytes})"
    );

    // Also verify load_model_with_layer_mask directly on Bailing config + checkpoint
    let bailing_spec = flm_testkit::tiny::TinyBailingSpec {
        num_layers: NUM_LAYERS,
        num_experts: 4,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        vocab_size: VOCAB_SIZE,
        quant: QuantScheme::Affine4Bit {
            group_size: QUANT_GROUP_SIZE,
        },
    };
    let bailing_cfg: ModelConfig = serde_json::from_str(&bailing_spec.config_json_string())?;
    let bailing_st = Arc::new(SafeTensors::from_bytes(
        bailing_spec.generate_safetensors_bytes(),
    )?);
    let bailing_masked = load_model_with_layer_mask(
        Arc::new(CpuDevice::new()),
        &bailing_cfg,
        &bailing_st,
        ActiveLayerMask::for_worker_range(1, 3),
    )?;
    assert!(!bailing_masked.layers[0].is_active());
    assert!(bailing_masked.layers[1].is_active());
    assert!(bailing_masked.layers[2].is_active());
    assert!(!bailing_masked.layers[3].is_active());

    let policy = policy_for(&masked_model)?;
    let masked_arc = Arc::new(masked_model);

    // Constructing a LocalLayerRangeExecutor covering inactive layer 0 must fail clearly with Error::Config
    let bad_executor_err = LocalLayerRangeExecutor::new(
        Arc::clone(&masked_arc),
        LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        policy.clone(),
    )
    .expect_err("LocalLayerRangeExecutor over inactive layer 0 must be rejected");
    assert!(
        matches!(bad_executor_err, Error::Config(_)),
        "expected Error::Config on inactive layer executor, got: {bad_executor_err:?}"
    );
    assert!(
        bad_executor_err.to_string().contains("layer 0 is inactive"),
        "expected inactive layer diagnostic, got: {bad_executor_err}"
    );

    let good_executor = LocalLayerRangeExecutor::new(
        Arc::clone(&masked_arc),
        LayerRange {
            start: 1,
            end: 3,
            device: 0,
        },
        policy,
    )?;
    assert_eq!(good_executor.active_layer_weight_bytes(), masked_bytes);

    // Executing inactive layer 0 directly via forward_layer_tokens must also fail clearly with Error::Config
    let mut model_state = ModelState::for_model(&masked_arc);
    let mut hidden = vec![0.0_f32; HIDDEN_SIZE];
    let mut scratch = LayerScratch::default();
    let step_err = forward_layer_tokens(
        &masked_arc,
        0,
        &mut model_state,
        &mut hidden,
        1,
        &mut scratch,
    )
    .expect_err("forward_layer_tokens on inactive layer 0 must fail");
    assert!(
        matches!(step_err, Error::Config(_)),
        "expected Error::Config on inactive layer forward, got: {step_err:?}"
    );
    assert!(
        step_err.to_string().contains("layer 0 is inactive"),
        "expected inactive layer diagnostic, got: {step_err}"
    );

    Ok(())
}

#[test]
fn test_head_mask_with_remote_ranges_loads_only_local_layers_and_pipeline_matches_full()
-> Result<()> {
    let (config_bytes, st) = build_llama_fixture()?;

    let full_model = Arc::new(load_masked_llama(&config_bytes, &st, ActiveLayerMask::All)?);
    let head_mask =
        ActiveLayerMask::for_head_with_remote_ranges(NUM_LAYERS, &[(SPLIT_LAYER, NUM_LAYERS)]);
    let worker_mask = ActiveLayerMask::for_worker_range(SPLIT_LAYER, NUM_LAYERS);

    let head_model = Arc::new(load_masked_llama(&config_bytes, &st, head_mask)?);
    let worker_model = Arc::new(load_masked_llama(&config_bytes, &st, worker_mask)?);

    assert!(head_model.layers[0].is_active());
    assert!(head_model.layers[1].is_active());
    assert!(!head_model.layers[2].is_active());
    assert!(!head_model.layers[3].is_active());

    assert!(!worker_model.layers[0].is_active());
    assert!(!worker_model.layers[1].is_active());
    assert!(worker_model.layers[2].is_active());
    assert!(worker_model.layers[3].is_active());

    let policy = policy_for(&full_model)?;
    let range0 = LayerRange {
        start: 0,
        end: SPLIT_LAYER,
        device: 0,
    };
    let range1 = LayerRange {
        start: SPLIT_LAYER,
        end: NUM_LAYERS,
        device: 1,
    };

    let head_exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&head_model),
        range0,
        policy.clone(),
    )?);
    let worker_exec: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&worker_model),
        range1,
        policy.clone(),
    )?);

    let plan = two_stage_plan(range0, range1);

    let mut sparse_pipeline = LayerRangePipeline::new(
        Arc::clone(&head_model),
        plan.clone(),
        vec![head_exec, worker_exec],
    )?;

    let full_exec_0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_model),
        range0,
        policy.clone(),
    )?);
    let full_exec_1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&full_model),
        range1,
        policy,
    )?);
    let mut full_pipeline = LayerRangePipeline::new(
        Arc::clone(&full_model),
        plan,
        vec![full_exec_0, full_exec_1],
    )?;

    let mut sparse_logits = vec![0.0_f32; VOCAB_SIZE];
    let mut full_logits = vec![0.0_f32; VOCAB_SIZE];

    let sparse_stages = sparse_pipeline.forward(&PROMPT_A, &mut sparse_logits)?;
    let full_stages = full_pipeline.forward(&PROMPT_A, &mut full_logits)?;
    assert_eq!(sparse_stages, full_stages);
    assert_logits_close(&sparse_logits, &full_logits, "sparse head+worker vs full");

    Ok(())
}

#[test]
fn test_layer_range_pipeline_prefix_rollback_truncate_to_matches_fresh_prefill() -> Result<()> {
    let (config_bytes, st) = build_llama_fixture()?;
    let model = Arc::new(load_masked_llama(&config_bytes, &st, ActiveLayerMask::All)?);
    let policy = policy_for(&model)?;

    let range0 = LayerRange {
        start: 0,
        end: SPLIT_LAYER,
        device: 0,
    };
    let range1 = LayerRange {
        start: SPLIT_LAYER,
        end: NUM_LAYERS,
        device: 1,
    };
    let plan = two_stage_plan(range0, range1);

    let rec0 = Arc::new(RecordingExecutor::new(Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&model), range0, policy.clone())?,
    )));
    let rec1 = Arc::new(RecordingExecutor::new(Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&model), range1, policy.clone())?,
    )));
    let dyn_rec0: Arc<dyn LayerRangeExecutor> = Arc::<RecordingExecutor>::clone(&rec0);
    let dyn_rec1: Arc<dyn LayerRangeExecutor> = Arc::<RecordingExecutor>::clone(&rec1);

    let mut pipeline =
        LayerRangePipeline::new(Arc::clone(&model), plan.clone(), vec![dyn_rec0, dyn_rec1])?
            .with_session_id("rollback-session");

    let mut logits_a = vec![0.0_f32; VOCAB_SIZE];
    let stages_a = pipeline.forward(&PROMPT_A, &mut logits_a)?;
    assert_ne!(stages_a.len(), 0);
    assert_eq!(pipeline.seq_pos(), PROMPT_A.len());
    assert_eq!(pipeline.token_history(), &PROMPT_A);
    let initial_recorded = rec0.take_recorded()?;
    assert_eq!(
        initial_recorded,
        vec![(0, PROMPT_A.len(), Some("rollback-session".to_owned()))]
    );
    let _discard1 = rec1.take_recorded()?;

    // Roll back and reuse 3-token common prefix [2, 5, 9] for PROMPT_B = [2, 5, 9, 33, 47]
    let mut logits_reused = vec![0.0_f32; VOCAB_SIZE];
    let (reused_len, stages_b) = pipeline.forward_reusing_prefix(&PROMPT_B, &mut logits_reused)?;
    assert_eq!(reused_len, 3);
    assert_ne!(stages_b.len(), 0);
    assert_eq!(pipeline.seq_pos(), PROMPT_B.len());
    assert_eq!(pipeline.token_history(), &PROMPT_B);

    let recorded_b0 = rec0.take_recorded()?;
    let recorded_b1 = rec1.take_recorded()?;
    assert_eq!(
        recorded_b0,
        vec![(3, 2, Some("rollback-session".to_owned()))]
    );
    assert_eq!(
        recorded_b1,
        vec![(3, 2, Some("rollback-session".to_owned()))]
    );

    // Fresh reference pipeline running PROMPT_B from seq_pos = 0
    let ref_exec0: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        range0,
        policy.clone(),
    )?);
    let ref_exec1: Arc<dyn LayerRangeExecutor> = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        range1,
        policy,
    )?);
    let mut fresh_pipeline =
        LayerRangePipeline::new(Arc::clone(&model), plan, vec![ref_exec0, ref_exec1])?;
    let mut logits_fresh = vec![0.0_f32; VOCAB_SIZE];
    let fresh_stages = fresh_pipeline.forward(&PROMPT_B, &mut logits_fresh)?;
    assert_ne!(fresh_stages.len(), 0);

    assert_logits_close(
        &logits_reused,
        &logits_fresh,
        "prefix rollback vs fresh prefill",
    );

    // Verify that running only the suffix [33, 47] from seq_pos = 0 without the prefix produces different logits
    fresh_pipeline.begin_sequence();
    let mut logits_suffix_only = vec![0.0_f32; VOCAB_SIZE];
    let suffix_stages = fresh_pipeline.forward(&PROMPT_B[3..], &mut logits_suffix_only)?;
    assert_ne!(suffix_stages.len(), 0);
    let suffix_diff = logits_reused
        .iter()
        .zip(logits_suffix_only.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        suffix_diff > LOGIT_TOLERANCE,
        "prefix KV cache must influence suffix attention (max diff was {suffix_diff})"
    );

    // Boundary case: full_prompt_tokens is a prefix of current token_history ([2, 5, 9]):
    // must roll back to len - 1 = 2 and forward at least the final token [9].
    let mut logits_prefix = vec![0.0_f32; VOCAB_SIZE];
    let (reused_prefix_only, stages_prefix) =
        pipeline.forward_reusing_prefix(&PROMPT_PREFIX_ONLY, &mut logits_prefix)?;
    assert_eq!(reused_prefix_only, 2);
    assert!(matches!(
        stages_prefix.first(),
        Some(Stage::Embed { device: 0 })
    ));
    let recorded_prefix = rec0.take_recorded()?;
    assert_eq!(
        recorded_prefix,
        vec![(2, 1, Some("rollback-session".to_owned()))]
    );

    fresh_pipeline.begin_sequence();
    let mut logits_prefix_fresh = vec![0.0_f32; VOCAB_SIZE];
    let fresh_prefix_stages =
        fresh_pipeline.forward(&PROMPT_PREFIX_ONLY, &mut logits_prefix_fresh)?;
    assert_ne!(fresh_prefix_stages.len(), 0);
    assert_logits_close(
        &logits_prefix,
        &logits_prefix_fresh,
        "exact prefix rollback to len-1 vs fresh",
    );

    // Explicit 8 -> 5 rollback + 2 new tokens (`L162.C.2` Acceptance (3))
    let prompt_8: [u32; 8] = [2, 5, 9, 14, 21, 30, 41, 52];
    let suffix_2: [u32; 2] = [63, 74];
    let prompt_5_plus_2: [u32; 7] = [2, 5, 9, 14, 21, 63, 74];
    pipeline.begin_sequence();
    let mut logits_8 = vec![0.0_f32; VOCAB_SIZE];
    let stages_8 = pipeline.forward_for_session("rollback-session", &prompt_8, &mut logits_8)?;
    assert_ne!(stages_8.len(), 0);
    assert_eq!(pipeline.seq_pos(), 8);
    pipeline.rollback_to(5)?;
    assert_eq!(pipeline.seq_pos(), 5);
    let mut logits_5_plus_2 = vec![0.0_f32; VOCAB_SIZE];
    let stages_5_plus_2 = pipeline.forward(&suffix_2, &mut logits_5_plus_2)?;
    assert_ne!(stages_5_plus_2.len(), 0);
    assert_eq!(pipeline.seq_pos(), 7);

    fresh_pipeline.begin_sequence();
    let mut logits_5_plus_2_fresh = vec![0.0_f32; VOCAB_SIZE];
    let fresh_7_stages = fresh_pipeline.forward(&prompt_5_plus_2, &mut logits_5_plus_2_fresh)?;
    assert_ne!(fresh_7_stages.len(), 0);
    assert_logits_close(
        &logits_5_plus_2,
        &logits_5_plus_2_fresh,
        "rollback seq_pos 8->5 + 2 new tokens vs fresh 5+2 forward",
    );

    // Negative case: rolling back past current seq_pos must fail
    let rollback_err = pipeline
        .rollback_to(99)
        .expect_err("rollback_to > seq_pos must fail");
    assert!(matches!(rollback_err, Error::InvalidArgument(_)));

    Ok(())
}

#[test]
fn test_local_layer_range_executor_concurrent_sessions_isolated_and_non_blocking() -> Result<()> {
    let (config_bytes, st) = build_llama_fixture()?;
    let model = Arc::new(load_masked_llama(&config_bytes, &st, ActiveLayerMask::All)?);
    let policy = policy_for(&model)?;

    let range0 = LayerRange {
        start: 0,
        end: SPLIT_LAYER,
        device: 0,
    };
    let range1 = LayerRange {
        start: SPLIT_LAYER,
        end: NUM_LAYERS,
        device: 1,
    };
    let plan = two_stage_plan(range0, range1);

    // Shared executors serving both sessions concurrently
    let shared_exec0 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        range0,
        policy.clone(),
    )?);
    let shared_exec1 = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        range1,
        policy.clone(),
    )?);

    let barrier = Arc::new(std::sync::Barrier::new(2));

    let run_session = |session_id: &str,
                       prompt_initial: &[u32],
                       prompt_branch: &[u32],
                       exec0: Arc<LocalLayerRangeExecutor>,
                       exec1: Arc<LocalLayerRangeExecutor>,
                       sync_barrier: Option<Arc<std::sync::Barrier>>|
     -> Result<(Vec<f32>, Vec<f32>)> {
        let dyn_e0: Arc<dyn LayerRangeExecutor> = exec0;
        let dyn_e1: Arc<dyn LayerRangeExecutor> = exec1;
        let mut pipe =
            LayerRangePipeline::new(Arc::clone(&model), plan.clone(), vec![dyn_e0, dyn_e1])?
                .with_session_id(session_id);

        let mut logits_initial = vec![0.0_f32; VOCAB_SIZE];
        let stages_init = pipe.forward(prompt_initial, &mut logits_initial)?;
        assert_ne!(stages_init.len(), 0);

        if let Some(ref b) = sync_barrier {
            b.wait();
        }

        let mut logits_branch = vec![0.0_f32; VOCAB_SIZE];
        let (reused, stages_branch) =
            pipe.forward_reusing_prefix(prompt_branch, &mut logits_branch)?;
        assert_eq!(reused, 2);
        assert_ne!(stages_branch.len(), 0);

        Ok((logits_initial, logits_branch))
    };

    // Single-threaded reference outputs for session A and session B
    let (alpha_ref_init, alpha_ref_branch) = run_session(
        "ref-a",
        &PROMPT_SESS_A,
        &PROMPT_SESS_A_BRANCH,
        Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&model),
            range0,
            policy.clone(),
        )?),
        Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&model),
            range1,
            policy.clone(),
        )?),
        None,
    )?;
    let (beta_ref_init, beta_ref_branch) = run_session(
        "ref-b",
        &PROMPT_SESS_B,
        &PROMPT_SESS_B_BRANCH,
        Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&model),
            range0,
            policy.clone(),
        )?),
        Arc::new(LocalLayerRangeExecutor::new(
            Arc::clone(&model),
            range1,
            policy,
        )?),
        None,
    )?;

    // Run session A and session B concurrently against the SAME shared LocalLayerRangeExecutors
    let (alpha_res, beta_res) = std::thread::scope(|s| {
        let alpha_exec0 = Arc::clone(&shared_exec0);
        let alpha_exec1 = Arc::clone(&shared_exec1);
        let alpha_barrier = Arc::clone(&barrier);
        let alpha_handle = s.spawn(move || {
            run_session(
                "sess-a",
                &PROMPT_SESS_A,
                &PROMPT_SESS_A_BRANCH,
                alpha_exec0,
                alpha_exec1,
                Some(alpha_barrier),
            )
        });

        let beta_exec0 = Arc::clone(&shared_exec0);
        let beta_exec1 = Arc::clone(&shared_exec1);
        let beta_barrier = Arc::clone(&barrier);
        let beta_handle = s.spawn(move || {
            run_session(
                "sess-b",
                &PROMPT_SESS_B,
                &PROMPT_SESS_B_BRANCH,
                beta_exec0,
                beta_exec1,
                Some(beta_barrier),
            )
        });

        let alpha_out = alpha_handle.join().map_err(|panic_payload| {
            Error::Compute(format!("thread A panicked: {panic_payload:?}"))
        })??;
        let beta_out = beta_handle.join().map_err(|panic_payload| {
            Error::Compute(format!("thread B panicked: {panic_payload:?}"))
        })??;
        Ok::<_, Error>((alpha_out, beta_out))
    })?;

    assert_logits_close(&alpha_res.0, &alpha_ref_init, "concurrent sess-a initial");
    assert_logits_close(
        &alpha_res.1,
        &alpha_ref_branch,
        "concurrent sess-a branch rollback",
    );
    assert_logits_close(&beta_res.0, &beta_ref_init, "concurrent sess-b initial");
    assert_logits_close(
        &beta_res.1,
        &beta_ref_branch,
        "concurrent sess-b branch rollback",
    );

    assert_eq!(
        shared_exec0.seq_pos_for_session("sess-a")?,
        PROMPT_SESS_A_BRANCH.len()
    );
    assert_eq!(
        shared_exec0.seq_pos_for_session("sess-b")?,
        PROMPT_SESS_B_BRANCH.len()
    );

    Ok(())
}
