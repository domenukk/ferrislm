// verification-level: V5
//! Bit-exact async/sync parity, non-blocking submission verification, and `YieldBudget` tests (`L67.2.2`–`L67.2.6`).
#![cfg(test)]

use core::time::Duration;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};

static WGPU_SERIAL_LOCK: Mutex<()> = Mutex::new(());

use flm_common::GenerationConfig;
use flm_engine::{
    DEFAULT_YIELD_BUDGET_MS, ERR_YIELD_BUDGET_ABORTED, Engine, SamplingOptions, YieldBudget,
    decode_step, prefill,
};
use flm_model::{ModelConfig, model::Model};
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer, DeviceCaps,
    DeviceError, Dispatch, KernelSpec, MemoryUsage, ReadbackTicket, Stage, Submission,
    device::ReadBytesFuture, wgpu::WgpuDevice,
};

#[derive(Debug)]
struct TrackingSubmission {
    inner: Box<dyn Submission>,
    wait_calls: Arc<AtomicUsize>,
}

impl Submission for TrackingSubmission {
    fn is_complete(&self) -> Result<bool, DeviceError> {
        self.inner.is_complete()
    }

    fn wait(&mut self) -> Result<(), DeviceError> {
        self.wait_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.wait()
    }

    fn timestamp_results_ms(&self) -> Result<Vec<(String, f64)>, DeviceError> {
        self.inner.timestamp_results_ms()
    }
}

#[derive(Debug)]
struct TrackingRecorder {
    inner: Box<dyn CommandRecorder>,
    wait_calls: Arc<AtomicUsize>,
}

impl CommandRecorder for TrackingRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        self.inner.dispatch(kernel, grid, bindings, params)
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        self.inner.barrier(src, dst)
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        self.inner.copy(src, dst)
    }

    fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        self.inner.timestamp(label)
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        let sub = self.inner.submit()?;
        Ok(Box::new(TrackingSubmission {
            inner: sub,
            wait_calls: self.wait_calls,
        }))
    }
}

#[derive(Debug)]
struct SubmissionWaitTrackingDevice {
    inner: Arc<dyn ComputeDevice>,
    wait_calls: Arc<AtomicUsize>,
}

impl SubmissionWaitTrackingDevice {
    fn new(inner: Arc<dyn ComputeDevice>) -> (Arc<Self>, Arc<AtomicUsize>) {
        let wait_calls = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(Self {
                inner,
                wait_calls: Arc::clone(&wait_calls),
            }),
            wait_calls,
        )
    }
}

impl ComputeDevice for SubmissionWaitTrackingDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }

    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }

    fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(TrackingRecorder {
            inner: self.inner.recorder()?,
            wait_calls: Arc::clone(&self.wait_calls),
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }

    fn read_bytes_async<'a>(&'a self, src: BufferRef<'a>) -> ReadBytesFuture<'a> {
        self.inner.read_bytes_async(src)
    }
}

const DEFAULT_PARITY_MODEL_SEED: u64 = 0xA51C_5EED_F00D_0087;
const ALT_PARITY_MODEL_SEED: u64 = 0xA51C_5EED_F00D_9999;

fn build_seeded_random_model_on_device(
    device: &Arc<dyn ComputeDevice>,
    spec: &TinyModelSpec,
    seed: u64,
) -> (ModelConfig, Arc<Model>) {
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let model = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(device),
        &config,
        seed,
    );
    (config, Arc::new(model))
}

fn build_seeded_model_on_device(
    device: &Arc<dyn ComputeDevice>,
    spec: &TinyModelSpec,
) -> (ModelConfig, Arc<Model>) {
    build_seeded_random_model_on_device(device, spec, DEFAULT_PARITY_MODEL_SEED)
}

fn append_ql_bytes(out: &mut Vec<u8>, q: &flm_model::modules::linear::QuantLinear) {
    for &w in q.w_q.as_slice() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &s in q.scales.as_slice() {
        out.extend_from_slice(&s.to_bits().to_le_bytes());
    }
    for &b in q.biases.as_slice() {
        out.extend_from_slice(&b.to_bits().to_le_bytes());
    }
}

fn collect_model_weight_bytes(model: &Model) -> Vec<u8> {
    let mut out = Vec::new();
    append_ql_bytes(&mut out, &model.word_embeddings);
    append_ql_bytes(&mut out, &model.lm_head);
    for &w in &model.norm.weight {
        out.extend_from_slice(&w.to_bits().to_le_bytes());
    }
    for layer in &model.layers {
        for &w in &layer.input_layernorm.weight {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        for &w in &layer.post_attention_layernorm.weight {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
        if let flm_model::model::MlpModule::Moe(moe) = &layer.mlp {
            for &gw in &moe.gate_weight {
                out.extend_from_slice(&gw.to_bits().to_le_bytes());
            }
            for &eb in &moe.expert_bias {
                out.extend_from_slice(&eb.to_bits().to_le_bytes());
            }
            append_ql_bytes(&mut out, &moe.shared_up_proj);
            append_ql_bytes(&mut out, &moe.shared_gate_proj);
            append_ql_bytes(&mut out, &moe.shared_down_proj);
            for expert in &moe.experts {
                append_ql_bytes(&mut out, &expert.up_proj);
                append_ql_bytes(&mut out, &expert.gate_proj);
                append_ql_bytes(&mut out, &expert.down_proj);
            }
        }
    }
    out
}

fn assert_sync_async_parity_for_spec(device: &Arc<dyn ComputeDevice>, spec: &TinyModelSpec) {
    let (config, model) = build_seeded_model_on_device(device, spec);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig {
            max_new_tokens: Some(4),
            temperature: 0.0,
            ..Default::default()
        },
    )
    .expect("engine construction must succeed")
    .with_prefill_chunk_size(flm_engine::PrefillChunkSize::new(1).expect("non-zero chunk size"));

    let prompt = [1u32, 2u32, 3u32];
    let options = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        top_p: Some(1.0),
        repetition_penalty: None,
        seed: Some(42),
        greedy: true,
        ..Default::default()
    };

    // 1. Assert bit-exact prefill logits and decode_step logits parity
    let mut sync_session = engine.create_session().expect("create_session sync");
    let mut async_session = engine.create_session().expect("create_session async");
    let mut sync_logits = vec![0.0f32; config.vocab_size];
    let mut async_logits = vec![0.0f32; config.vocab_size];

    prefill(
        &engine.model,
        &prompt,
        &mut sync_session,
        Some(engine.prefill_chunk_size),
        &mut sync_logits,
    )
    .expect("sync prefill");
    futures::executor::block_on(engine.prefill_async(
        &prompt,
        &mut async_session,
        &mut async_logits,
    ))
    .expect("async prefill");

    let sync_prefill_bits: Vec<u32> = sync_logits.iter().map(|v| v.to_bits()).collect();
    let async_prefill_bits: Vec<u32> = async_logits.iter().map(|v| v.to_bits()).collect();
    assert_eq!(
        sync_prefill_bits, async_prefill_bits,
        "Prefill logits must be 100% bit-identical between sync and async paths"
    );

    for step_tok in [4u32, 5u32] {
        decode_step(&engine.model, step_tok, &mut sync_session, &mut sync_logits)
            .expect("sync decode_step");
        futures::executor::block_on(engine.decode_step_async(
            step_tok,
            &mut async_session,
            &mut async_logits,
        ))
        .expect("async decode_step");

        let sync_decode_bits: Vec<u32> = sync_logits.iter().map(|v| v.to_bits()).collect();
        let async_decode_bits: Vec<u32> = async_logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            sync_decode_bits, async_decode_bits,
            "Decode step logits for token {step_tok} must be 100% bit-identical between sync and async paths"
        );
    }

    // 2. Assert full multi-token generation parity (`Engine::generator` / `generate` vs `Engine::generate_async`)
    let sync_tokens: Vec<u32> = engine
        .generator(&prompt, None, Some(4), options.seed, true)
        .expect("sync generator")
        .map(|r| r.expect("sync token"))
        .collect();

    let mut streamed_async = Vec::new();
    let async_tokens =
        futures::executor::block_on(engine.generate_async(&prompt, 4, &options, |tok| {
            streamed_async.push(tok);
            true
        }))
        .expect("generate_async");

    assert!(
        !sync_tokens.is_empty(),
        "Generated tokens must not be empty"
    );
    assert_eq!(
        sync_tokens, async_tokens,
        "Generated token ID sequences must be 100% identical between sync and async paths"
    );
    assert_eq!(sync_tokens, streamed_async);
}

#[test]
fn test_seeded_model_determinism_and_moe_routing_perturbation() {
    let _lock = WGPU_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let wgpu_dev: Arc<dyn ComputeDevice> = match WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            tracing::warn!("skipping test_seeded_model_determinism: WgpuDevice unavailable: {err}");
            return;
        }
    };

    let moe_spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        ..TinyModelSpec::default()
    };
    let (config, model_a) =
        build_seeded_random_model_on_device(&wgpu_dev, &moe_spec, DEFAULT_PARITY_MODEL_SEED);
    let (_config_b, model_b) =
        build_seeded_random_model_on_device(&wgpu_dev, &moe_spec, DEFAULT_PARITY_MODEL_SEED);
    let (_config_c, model_c) =
        build_seeded_random_model_on_device(&wgpu_dev, &moe_spec, ALT_PARITY_MODEL_SEED);

    let bytes_a = collect_model_weight_bytes(&model_a);
    let bytes_b = collect_model_weight_bytes(&model_b);
    let bytes_c = collect_model_weight_bytes(&model_c);
    assert_eq!(
        bytes_a, bytes_b,
        "Same seed must produce 100% byte-identical model weights"
    );
    assert_ne!(
        bytes_a, bytes_c,
        "Distinct seeds must produce distinct model weights"
    );

    // Assert every routed expert has non-zero, distinct weights
    for layer in &model_a.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &layer.mlp {
            assert_eq!(moe.experts.len(), 4);
            for i in 0..moe.experts.len() {
                assert!(
                    moe.experts[i]
                        .up_proj
                        .w_q
                        .as_slice()
                        .iter()
                        .any(|&w| w != 0),
                    "Expert {i} weights must be non-zero"
                );
                if i + 1 < moe.experts.len() {
                    assert_ne!(
                        moe.experts[i].up_proj.w_q.as_slice(),
                        moe.experts[i + 1].up_proj.w_q.as_slice(),
                        "Adjacent experts must not have identical weights"
                    );
                }
            }
        }
    }

    // Build a perturbed model where MoE routing (`gate_weight` and `expert_bias`) is inverted/permuted,
    // and assert that async logits on the perturbed model DO NOT match sync logits on the unperturbed model.
    let mut perturbed_raw = flm_engine::state_machine::drivers::build_seeded_random_model(
        Arc::clone(&wgpu_dev),
        &config,
        DEFAULT_PARITY_MODEL_SEED,
    );
    for layer in &mut perturbed_raw.layers {
        if let flm_model::model::MlpModule::Moe(moe) = &mut layer.mlp {
            moe.gate_weight.reverse();
            for (idx, b) in moe.expert_bias.iter_mut().enumerate() {
                let idx_f32 = f32::from(u16::try_from(idx).unwrap_or(0));
                *b = if idx == 0 { -10.0 } else { 10.0 * idx_f32 };
            }
        }
    }
    let perturbed_model = Arc::new(perturbed_raw);

    let tok_a: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let tok_b: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine_unperturbed = Engine::new(Arc::clone(&model_a), tok_a, GenerationConfig::default())
        .expect("engine construction must succeed");
    let engine_perturbed = Engine::new(perturbed_model, tok_b, GenerationConfig::default())
        .expect("engine construction must succeed");

    let prompt = [1u32, 2u32, 3u32];
    let mut sync_session = engine_unperturbed.create_session().expect("sync session");
    let mut async_perturbed_session = engine_perturbed
        .create_session()
        .expect("perturbed session");
    let mut sync_logits = vec![0.0f32; config.vocab_size];
    let mut perturbed_logits = vec![0.0f32; config.vocab_size];

    prefill(
        &engine_unperturbed.model,
        &prompt,
        &mut sync_session,
        Some(engine_unperturbed.prefill_chunk_size),
        &mut sync_logits,
    )
    .expect("sync prefill");
    futures::executor::block_on(engine_perturbed.prefill_async(
        &prompt,
        &mut async_perturbed_session,
        &mut perturbed_logits,
    ))
    .expect("perturbed async prefill");

    let sync_bits: Vec<u32> = sync_logits.iter().map(|v| v.to_bits()).collect();
    let perturbed_bits: Vec<u32> = perturbed_logits.iter().map(|v| v.to_bits()).collect();
    assert_ne!(
        sync_bits, perturbed_bits,
        "Breaking MoE routing must cause sync/async parity logits to diverge"
    );
}

#[test]
fn test_async_parity() {
    let _lock = WGPU_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let wgpu_dev: Arc<dyn ComputeDevice> = match WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            tracing::warn!("skipping test_async_parity: WgpuDevice unavailable: {err}");
            return;
        }
    };

    // 1. Dense model parity on WgpuDevice
    let dense_spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 0,
        ..TinyModelSpec::default()
    };
    assert_sync_async_parity_for_spec(&wgpu_dev, &dense_spec);

    // 2. MoE model parity on WgpuDevice
    let moe_spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        ..TinyModelSpec::default()
    };
    assert_sync_async_parity_for_spec(&wgpu_dev, &moe_spec);
}

#[test]
fn test_async_path_contains_no_blocking_wait() {
    // 1. Source inspection of `src/state_machine/sync.rs`: async wait methods must contain zero `cmd.wait` or `Submission::wait` calls.
    let sync_rs_path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/state_machine/sync.rs");
    let source = std::fs::read_to_string(sync_rs_path).expect("read src/state_machine/sync.rs");
    let mut in_async_fn = false;
    for (lineno, line) in source.lines().enumerate() {
        if line.contains("pub async fn ") || line.contains("async fn ") {
            in_async_fn = true;
        } else if (line.contains("pub fn ") || line.contains("fn ")) && !line.contains("async") {
            in_async_fn = false;
        }
        if in_async_fn {
            assert!(
                !line.contains("cmd.wait()")
                    && !line.contains("submit_and_wait()")
                    && !line.contains("Submission::wait"),
                "Blocking wait found inside async function in sync.rs at line {}: {}",
                lineno + 1,
                line.trim()
            );
        }
    }

    // 2. Runtime verification: wrap WgpuDevice in SubmissionWaitTrackingDevice and verify `Submission::wait` is entered 0 times during `generate_async`.
    let _lock = WGPU_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let base_wgpu: Arc<dyn ComputeDevice> = match WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            tracing::warn!("skipping runtime check: WgpuDevice unavailable: {err}");
            return;
        }
    };
    let (tracking_dev, wait_calls) = SubmissionWaitTrackingDevice::new(base_wgpu);
    let tracking_dyn: Arc<dyn ComputeDevice> = tracking_dev;

    let moe_spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        ..TinyModelSpec::default()
    };
    let (config, model) = build_seeded_model_on_device(&tracking_dyn, &moe_spec);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&model),
        tokenizer,
        GenerationConfig {
            max_new_tokens: Some(3),
            temperature: 0.0,
            ..Default::default()
        },
    )
    .expect("engine construction must succeed");

    // Confirm synchronous decode_step DOES enter `Submission::wait` (so the trap goes red on blocking waits).
    wait_calls.store(0, Ordering::SeqCst);
    let mut sync_session = engine.create_session().expect("sync session");
    let mut sync_logits = vec![0.0f32; config.vocab_size];
    decode_step(&engine.model, 1, &mut sync_session, &mut sync_logits).expect("sync decode_step");
    assert!(
        wait_calls.load(Ordering::SeqCst) > 0,
        "Tracking device must observe Submission::wait on synchronous path"
    );

    // Now reset counter and run `Engine::generate_async` on the MoE model: `Submission::wait` must NEVER be entered!
    wait_calls.store(0, Ordering::SeqCst);
    let options = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        top_p: Some(1.0),
        repetition_penalty: None,
        seed: Some(7),
        greedy: true,
        ..Default::default()
    };
    let generated =
        futures::executor::block_on(engine.generate_async(&[1u32, 2u32], 3, &options, |_tok| true))
            .expect("generate_async must succeed without blocking wait");
    assert_eq!(generated.len(), 3);
    assert_eq!(
        wait_calls.load(Ordering::SeqCst),
        0,
        "Submission::wait must NEVER be entered during Engine::generate_async"
    );
}

#[test]
fn test_yield_budget_8ms_and_observable_abort_bound() {
    let _lock = WGPU_SERIAL_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let default_budget = YieldBudget::default();
    assert_eq!(
        default_budget.budget(),
        Duration::from_millis(DEFAULT_YIELD_BUDGET_MS)
    );
    assert_eq!(DEFAULT_YIELD_BUDGET_MS, 8);

    let wgpu_dev: Arc<dyn ComputeDevice> = match WgpuDevice::new() {
        Ok(dev) => Arc::new(dev),
        Err(err) => {
            tracing::warn!("skipping test_yield_budget: WgpuDevice unavailable: {err}");
            return;
        }
    };

    let dense_spec = TinyModelSpec {
        num_experts: 0,
        ..TinyModelSpec::default()
    };
    let (_config, model) = build_seeded_model_on_device(&wgpu_dev, &dense_spec);
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(model, tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");

    let abort_flag = Arc::new(AtomicBool::new(false));
    let mut budget = YieldBudget::new(Duration::ZERO).with_abort_flag(Arc::clone(&abort_flag));
    let options = SamplingOptions {
        temperature: 0.0,
        top_k: Some(1),
        top_p: Some(1.0),
        repetition_penalty: None,
        seed: Some(99),
        greedy: true,
        ..Default::default()
    };

    let mut emitted_count = 0usize;
    let flag_for_cb = Arc::clone(&abort_flag);
    let res = futures::executor::block_on(engine.generate_async_with_budget(
        &[1u32, 2u32],
        8,
        &options,
        &mut budget,
        |_tok| {
            emitted_count += 1;
            // Signal abort after the very first token is emitted
            flag_for_cb.store(true, Ordering::SeqCst);
            true
        },
    ));

    let err = res.expect_err("generate_async_with_budget must abort when abort_flag is set");
    assert!(
        err.to_string().contains(ERR_YIELD_BUDGET_ABORTED),
        "Unexpected abort error: {err}"
    );
    assert_eq!(
        emitted_count, 1,
        "Abort must take effect within one budget step after signal (emitted_count == 1)"
    );
    assert!(
        budget.yield_count() > 0,
        "YieldBudget with zero duration must yield at step boundaries"
    );
}
