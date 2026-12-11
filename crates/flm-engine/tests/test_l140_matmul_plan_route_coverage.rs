// verification-level: V5
//! End-to-end acceptance and Gate R tests for `L140.A.1`:
//! routing every quantized projection (`Attention`, `Mlp`, `Expert`, `LmHead`) through
//! session-cached [`MatmulPlan`]s, sizing `out_logits_buf` for the full vocabulary without
//! `QuantLinear::forward_gpu` fallback, and asserting zero post-load weight upload bytes.
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::{Error, GenerationConfig, Result};
use flm_engine::{
    Engine, SessionState, decode_step,
    prefill::gpu_batched::{
        GpuMatmulTraceEvent, MatmulMBucket, MatmulProjectionKind, clear_gpu_matmul_trace,
        gpu_matmul_trace, gpu_weight_upload_bytes,
    },
};
use flm_model::{
    MlpModule, ModelConfig, QuantBuffer, QuantLinear, RmsNorm, constants::NIBBLES_PER_U32,
    model::Model, modules::bindings::with_bypass_record_qmv_plan,
};
use flm_testkit::{
    TinyModelSpec,
    rng::{bf16_exact_signed, next_u32},
};
use flm_tokenizer::{DecodeOptions, EncodeOptions, EncodeScratch, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};

const RNG_SEED: u64 = 0x140A_0001_BEEF_CAFE;
const PREFILL_TOKENS: usize = 64;
const DECODE_TOKENS: usize = 8;
const SCALE_AMPLITUDE: f32 = 0.03;
const BIAS_AMPLITUDE: f32 = 0.01;
const NORM_AMPLITUDE: f32 = 0.25;
const NORM_CENTRE: f32 = 1.0;
const ROUTER_AMPLITUDE: f32 = 0.5;
const ROUTER_BIAS_AMPLITUDE: f32 = 0.1;

#[derive(Debug)]
struct FixedPromptTokenizer {
    vocab_size: usize,
    eos_id: u32,
}

impl FixedPromptTokenizer {
    const fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            // Keep EOS outside 0..vocab_size so 8-token decode never terminates early.
            eos_id: u32::MAX,
        }
    }
}

impl Tokenizer for FixedPromptTokenizer {
    fn encode_into(
        &self,
        _text: &str,
        _options: EncodeOptions,
        _scratch: &mut EncodeScratch,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let vocab = self.vocab_size.max(1);
        for i in 0..PREFILL_TOKENS {
            let tok = u32::try_from((i * 5 + 3) % vocab).unwrap_or(1);
            out.push(tok);
        }
        Ok(())
    }

    fn decode_into(&self, ids: &[u32], _options: DecodeOptions, out: &mut Vec<u8>) -> Result<()> {
        for &id in ids {
            let byte = u8::try_from(id % 26).expect("id % 26 fits in u8") + b'a';
            out.push(byte);
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(self.eos_id)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

fn randomize_linear(rng: &mut RomuDuoJrRand, linear: &mut QuantLinear) {
    let elems = linear.out_features.saturating_mul(linear.in_features);
    if elems == 0 || linear.group_size == 0 {
        return;
    }
    let words = elems.div_euclid(NIBBLES_PER_U32);
    let groups = elems.div_euclid(linear.group_size);
    let w_q: Vec<u32> = std::iter::repeat_with(|| next_u32(rng))
        .take(words)
        .collect();
    let scales: Vec<_> = std::iter::repeat_with(|| {
        bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
            rng,
            SCALE_AMPLITUDE,
        )))
    })
    .take(groups)
    .collect();
    let biases: Vec<_> = std::iter::repeat_with(|| {
        bytemuck::cast(flm_quant::convert::f32_to_bf16_bits(bf16_exact_signed(
            rng,
            BIAS_AMPLITUDE,
        )))
    })
    .take(groups)
    .collect();
    linear.w_q = QuantBuffer::Owned(w_q.into());
    linear.scales = QuantBuffer::Owned(scales.into());
    linear.biases = QuantBuffer::Owned(biases.into());
}

fn randomize_norm(rng: &mut RomuDuoJrRand, norm: &mut RmsNorm) {
    for w in &mut norm.weight {
        *w = NORM_CENTRE + bf16_exact_signed(rng, NORM_AMPLITUDE);
    }
}

fn randomize_vec(rng: &mut RomuDuoJrRand, values: &mut [f32], amplitude: f32) {
    for v in values {
        *v = bf16_exact_signed(rng, amplitude);
    }
}

fn build_seeded_model_on_device(device: Arc<dyn ComputeDevice>) -> Result<Model> {
    let spec = TinyModelSpec::default();
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.max_position_embeddings = config.max_position_embeddings.max(256);
    let mut model = Model::zeros(device, &config);
    let mut rng = RomuDuoJrRand::with_seed(RNG_SEED);
    randomize_linear(&mut rng, &mut model.word_embeddings);
    randomize_linear(&mut rng, &mut model.lm_head);
    randomize_norm(&mut rng, &mut model.norm);
    for layer in &mut model.layers {
        randomize_norm(&mut rng, &mut layer.input_layernorm);
        randomize_norm(&mut rng, &mut layer.post_attention_layernorm);
        match &mut layer.mlp {
            MlpModule::Dense(dense) => {
                randomize_linear(&mut rng, &mut dense.gate_proj);
                randomize_linear(&mut rng, &mut dense.up_proj);
                randomize_linear(&mut rng, &mut dense.down_proj);
            }
            MlpModule::Moe(moe) => {
                randomize_vec(&mut rng, &mut moe.gate_weight, ROUTER_AMPLITUDE);
                randomize_vec(&mut rng, &mut moe.expert_bias, ROUTER_BIAS_AMPLITUDE);
                randomize_linear(&mut rng, &mut moe.shared_up_proj);
                randomize_linear(&mut rng, &mut moe.shared_gate_proj);
                randomize_linear(&mut rng, &mut moe.shared_down_proj);
                for expert in &mut moe.experts {
                    randomize_linear(&mut rng, &mut expert.up_proj);
                    randomize_linear(&mut rng, &mut expert.gate_proj);
                    randomize_linear(&mut rng, &mut expert.down_proj);
                }
            }
        }
    }
    Ok(model)
}

fn count_plan_selected_for_kind(
    trace: &[GpuMatmulTraceEvent],
    target_kind: MatmulProjectionKind,
) -> usize {
    trace
        .iter()
        .filter(|ev| {
            matches!(
                ev,
                GpuMatmulTraceEvent::MatmulPlanSelected { kind, .. } if *kind == target_kind
            )
        })
        .count()
}

fn assert_all_projection_kinds_recorded(trace: &[GpuMatmulTraceEvent]) -> Result<()> {
    for kind in MatmulProjectionKind::ALL {
        let count = count_plan_selected_for_kind(trace, kind);
        if count == 0 {
            return Err(Error::InvalidShape(format!(
                "Expected MatmulPlanSelected events for projection kind {} ({kind:?}), found 0",
                kind.as_str()
            )));
        }
    }
    Ok(())
}

static L140_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial_l140_lock() -> std::sync::MutexGuard<'static, ()> {
    L140_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn test_l140_matmul_plan_route_coverage_64_prefill_8_decode_lavapipe() -> Result<()> {
    let _serial = serial_l140_lock();
    let ctx = Context::new().map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let model = Arc::new(build_seeded_model_on_device(Arc::clone(&device))?);
    let vocab_size = model.config.vocab_size;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(FixedPromptTokenizer::new(vocab_size));
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())?;

    // Preload GPU resources and initialize session capacity so weights are uploaded once during load.
    engine.preload_gpu()?;
    let mut session = engine.create_session()?;
    let _gpu = session.ensure_gpu_capacity(&model, PREFILL_TOKENS)?;

    // Verify (2): plans are resolved once per (layer, projection, M bucket) in `ensure_gpu_capacity`
    // and cached on the session.
    let cached_plans = session
        .cached_matmul_plans()
        .ok_or_else(|| Error::InvalidShape("expected cached MatmulPlan table on session".into()))?;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        for bucket in MatmulMBucket::ALL {
            assert!(
                cached_plans
                    .get(Some(layer_idx), MatmulProjectionKind::Attention, bucket)
                    .is_some(),
                "missing cached Attention MatmulPlan for layer {layer_idx}, bucket {bucket:?}"
            );
            assert!(
                cached_plans
                    .get(Some(layer_idx), MatmulProjectionKind::Mlp, bucket)
                    .is_some(),
                "missing cached Mlp MatmulPlan for layer {layer_idx}, bucket {bucket:?}"
            );
            if matches!(layer.mlp, MlpModule::Moe(_)) {
                assert!(
                    cached_plans
                        .get(Some(layer_idx), MatmulProjectionKind::Expert, bucket)
                        .is_some(),
                    "missing cached Expert MatmulPlan for MoE layer {layer_idx}, bucket {bucket:?}"
                );
            }
        }
    }
    for bucket in MatmulMBucket::ALL {
        assert!(
            cached_plans
                .get(None, MatmulProjectionKind::LmHead, bucket)
                .is_some(),
            "missing cached LmHead MatmulPlan for bucket {bucket:?}"
        );
    }

    // Clear trace after load so we measure only post-load prefill + decode activity.
    clear_gpu_matmul_trace();

    // Run 64-token prefill + 8-token decode through the engine entry point used by `flm run` (`Engine::generate_stream`).
    let mut streamed_tokens = Vec::with_capacity(DECODE_TOKENS);
    let _text = engine.generate_stream(
        "prompt-64-tokens",
        None,
        Some(DECODE_TOKENS),
        Some(42),
        true,
        |_piece, tok_id| {
            streamed_tokens.push(tok_id);
            Ok(true)
        },
    )?;
    assert_eq!(
        streamed_tokens.len(),
        DECODE_TOKENS,
        "expected {DECODE_TOKENS} decoded tokens from Engine::generate_stream"
    );

    let trace = gpu_matmul_trace();
    assert_all_projection_kinds_recorded(&trace)?;
    assert_eq!(
        gpu_weight_upload_bytes(),
        0,
        "expected 0 host-to-device weight upload bytes after load during 64-token prefill + 8-token decode"
    );
    assert!(
        !trace
            .iter()
            .any(|ev| matches!(ev, GpuMatmulTraceEvent::WeightBytesUploaded { .. })),
        "unexpected WeightBytesUploaded event in post-load trace: {trace:?}"
    );

    Ok(())
}

#[test]
fn test_l140_gate_r_bypass_record_qmv_plan_fails_attention_assertion() -> Result<()> {
    let _serial = serial_l140_lock();
    let ctx = Context::new().map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let model = Arc::new(build_seeded_model_on_device(Arc::clone(&device))?);
    let vocab_size = model.config.vocab_size;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(FixedPromptTokenizer::new(vocab_size));
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())?;
    engine.preload_gpu()?;

    let mut session = engine.create_session()?;
    let _gpu = session.ensure_gpu_capacity(&model, PREFILL_TOKENS)?;
    let prompt: Vec<u32> = (0..PREFILL_TOKENS)
        .map(|i| u32::try_from((i * 5 + 3) % vocab_size).unwrap_or(1))
        .collect();
    let mut logits = vec![0.0_f32; vocab_size];

    clear_gpu_matmul_trace();

    // Gate R: bypass the plan in `record_qmv` -> the per-kind assertion for Attention fails.
    with_bypass_record_qmv_plan(true, || -> Result<()> {
        engine.prefill(&prompt, &mut session, None, &mut logits)?;
        for step in 0..DECODE_TOKENS {
            let tok = u32::try_from((step + 1) % vocab_size).unwrap_or(1);
            decode_step(&model, tok, &mut session, &mut logits)?;
        }
        Ok(())
    })?;

    let trace = gpu_matmul_trace();
    assert_eq!(
        count_plan_selected_for_kind(&trace, MatmulProjectionKind::Attention),
        0,
        "Gate R: bypassing MatmulPlan in record_qmv must suppress Attention MatmulPlanSelected events"
    );
    assert!(
        assert_all_projection_kinds_recorded(&trace).is_err(),
        "Gate R: per-kind MatmulPlanSelected assertion must fail when record_qmv bypasses MatmulPlan"
    );

    Ok(())
}

#[test]
fn test_l140_ensure_gpu_capacity_rejects_vocab_out_logits_mismatch() -> Result<()> {
    let ctx = Context::new().map_err(|e| Error::Compute(format!("Vulkan Context::new: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let mut model = build_seeded_model_on_device(Arc::clone(&device))?;

    // Initialize valid GPU state first, then corrupt config.vocab_size so out_logits_buf mismatches.
    let mut session = SessionState::for_model(&model);
    let _gpu = session.ensure_gpu_capacity(&model, 8)?;
    model.config.vocab_size += 64;

    let err = session
        .ensure_gpu_capacity(&model, 8)
        .expect_err("ensure_gpu_capacity must reject vocab_size / out_logits_buf mismatch");
    assert!(
        matches!(err, Error::InvalidShape(_)),
        "expected Error::InvalidShape on out_logits_buf mismatch, got: {err:?}"
    );

    Ok(())
}
