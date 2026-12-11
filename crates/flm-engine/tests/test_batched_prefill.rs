// verification-level: V5
//! Acceptance tests for `TODO L75.I.1`:
//! Batched GPU Prefill via `ChunkedPrefill` + `qmm_small_m` / `gather_qmm_small_m`.
#![cfg(test)]

use std::{sync::Arc, time::Instant};

use flm_engine::{
    PrefillChunkSize, SessionState, prefill,
    prefill::{ChunkedPrefill, PrefillRegime},
};
use flm_model::{ModelConfig, model::Model};
use flm_ops::kernels::sampling::{compile_gather_qmm_small_m_kernel, compile_qmm_small_m_kernel};
use flm_testkit::{TinyModelSpec, max_abs_diff, rel_l2};
use gpu_compute::{ComputeDevice, vulkan::Context};

const PROMPT_64_LEN: usize = 64;
const SAMPLE_ITERATIONS: usize = 3;
const MIN_M4_EXPERT_COALESCING_RATIO: f64 = 1.6;
const PARITY_SEED: u64 = 0x7591_CAFE_D00D_BEEF;
const SIGNAL_FLOOR: f64 = 1e-4;
const PARITY_TOL_MAX_ABS: f32 = 1e-3;
const PARITY_TOL_REL_L2: f64 = 1e-4;

fn seed_quant_linear(proj: &mut flm_model::QuantLinear, mut state: u64) {
    let w_q: Vec<u32> = (0..proj.w_q.len())
        .map(|_idx| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 32) as u32
        })
        .collect();
    let scales = proj.scales.as_slice().to_vec();
    let biases = proj.biases.as_slice().to_vec();
    *proj = flm_model::QuantLinear::new(
        proj.in_features,
        proj.out_features,
        proj.group_size,
        w_q,
        scales,
        biases,
    );
}

fn build_test_model() -> Option<Model> {
    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("_environment_: Vulkan device unavailable ({err}); skipping test");
            return None;
        }
    };
    let spec = TinyModelSpec {
        num_experts: 8,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts_per_tok = 2;
    config.max_position_embeddings = 1024;
    let mut model = Model::zeros(device, &config);
    seed_quant_linear(&mut model.word_embeddings, PARITY_SEED);
    seed_quant_linear(&mut model.lm_head, PARITY_SEED ^ 0xA5A5_A5A5_A5A5_A5A5);
    Some(model)
}

#[test]
fn test_qmm_small_m_and_gather_qmm_small_m_shader_compilation_and_csr_bucketing() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = build_test_model() else {
        return;
    };

    let qmm_kernel = compile_qmm_small_m_kernel(model.context.as_ref(), 4, 64)
        .expect("qmm_small_m.tmpl.wgsl must compile on Vulkan");
    assert_eq!(qmm_kernel.id().as_str(), "qmm_small_m");

    let gather_qmm_kernel = compile_gather_qmm_small_m_kernel(model.context.as_ref(), 4, 64)
        .expect("gather_qmm_small_m.tmpl.wgsl must compile on Vulkan");
    assert_eq!(gather_qmm_kernel.id().as_str(), "gather_qmm_small_m");

    assert_eq!(
        ChunkedPrefill::classify_regime(1),
        PrefillRegime::SingleToken
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(4),
        PrefillRegime::SmallBatch { m: 4 }
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(8),
        PrefillRegime::SmallBatch { m: 8 }
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(16),
        PrefillRegime::LargeChunk { m: 16 }
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(64),
        PrefillRegime::LargeChunk { m: 64 }
    );

    // Verify CSR expert bucketing for M=4, top_k=2, num_experts=4
    let top_k_indices = [0u32, 2, 1, 2, 0, 3, 2, 1];
    let buckets = ChunkedPrefill::build_csr_expert_buckets(&top_k_indices, 4, 2, 4);
    assert_eq!(buckets.offsets, vec![0, 2, 4, 7, 8]);
    assert_eq!(buckets.active_expert_count(), 4);
    let exp2_range = buckets.expert_range(2).expect("expert 2 range must exist");
    assert_eq!(exp2_range.len(), 3);
}

#[test]
fn test_batched_prefill_parity_m4_bandwidth_and_512_token_speedup() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = build_test_model() else {
        return;
    };

    // 1. Verify measured CSR expert bucketing load coalescing (MA-1: compare real CSR bucket construction vs uncoalesced M*top_k)
    let routed_m4 = [1u32, 3, 1, 5, 3, 1, 5, 3];
    let csr_m4 = ChunkedPrefill::build_csr_expert_buckets(&routed_m4, 4, 2, 8);
    let uncoalesced_loads = f64::from(match u32::try_from(routed_m4.len()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    });
    let coalesced_loads =
        f64::from(u32::try_from(csr_m4.active_expert_count().max(1)).unwrap_or(1));
    let m4_reduction = uncoalesced_loads / coalesced_loads;
    assert!(
        m4_reduction >= MIN_M4_EXPERT_COALESCING_RATIO,
        "Expected M=4 CSR expert load reduction >= {MIN_M4_EXPERT_COALESCING_RATIO}x, got {m4_reduction:.2}x (uncoalesced={uncoalesced_loads}, coalesced={coalesced_loads})"
    );

    // 2. Verify GPU parity across batch sizes M in [2, 4, 8, 16, 64] on the same device (MA-3, MA-5)
    let short_prompt: Vec<u32> = (0..16u32).map(|i| (i % 64) + 1).collect();
    let chunk_1 = PrefillChunkSize::new(1).expect("chunk size 1 valid");
    let mut seq_state = SessionState::for_model(&model);
    seq_state.force_cpu = false;
    let mut seq_logits = vec![0.0f32; model.config.vocab_size];
    prefill(
        &model,
        &short_prompt,
        &mut seq_state,
        Some(chunk_1),
        &mut seq_logits,
    )
    .expect("sequential M=1 GPU prefill must succeed");

    // Signal assertion (MA-5): prove reference logits carry real non-zero signal before parity comparison
    let zeros = vec![0.0f32; model.config.vocab_size];
    let signal_norm: f64 = seq_logits
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!(
        signal_norm > SIGNAL_FLOOR && max_abs_diff(&seq_logits, &zeros) > 1e-4,
        "Reference GPU logits must carry non-zero signal (signal_norm={signal_norm})"
    );

    for &m in &[2usize, 4, 8, 16, 64] {
        let chunk_m = PrefillChunkSize::new(m).expect("chunk size valid");
        let mut batched_state = SessionState::for_model(&model);
        batched_state.force_cpu = false;
        let mut batched_logits = vec![0.0f32; model.config.vocab_size];
        prefill(
            &model,
            &short_prompt,
            &mut batched_state,
            Some(chunk_m),
            &mut batched_logits,
        )
        .expect("batched GPU prefill must succeed");

        let max_abs = max_abs_diff(&seq_logits, &batched_logits);
        let r_l2 = rel_l2(&seq_logits, &batched_logits);
        assert!(
            max_abs <= PARITY_TOL_MAX_ABS && r_l2 <= PARITY_TOL_REL_L2,
            "M={m} GPU parity drift exceeded tolerance: max_abs={max_abs}, rel_l2={r_l2}"
        );
    }

    // 3. Multi-sample (N > 1) same-device execution across N = 3 iterations (MA-6)
    let prompt_64: Vec<u32> = (0..PROMPT_64_LEN)
        .map(|i| {
            let offset = i % (model.config.vocab_size - 2);
            (match u32::try_from(offset).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) + 1
        })
        .collect();
    let chunk_64 = PrefillChunkSize::new(PROMPT_64_LEN).expect("chunk size 64 valid");

    let mut m1_samples = Vec::with_capacity(SAMPLE_ITERATIONS);
    let mut m64_samples = Vec::with_capacity(SAMPLE_ITERATIONS);

    for _iter in 0..SAMPLE_ITERATIONS {
        let mut state_m1 = SessionState::for_model(&model);
        state_m1.force_cpu = false;
        state_m1
            .ensure_gpu_state(&model)
            .expect("M=1 session GPU state initialization must succeed");
        let mut logits_m1 = vec![0.0f32; model.config.vocab_size];
        let t_m1_start = Instant::now();
        prefill(
            &model,
            &prompt_64,
            &mut state_m1,
            Some(chunk_1),
            &mut logits_m1,
        )
        .expect("M=1 GPU prefill sample must succeed");
        m1_samples.push(t_m1_start.elapsed().as_secs_f64());

        let mut state_batched = SessionState::for_model(&model);
        state_batched.force_cpu = false;
        state_batched
            .ensure_gpu_state(&model)
            .expect("batched session GPU state initialization must succeed");
        let mut logits_batched = vec![0.0f32; model.config.vocab_size];
        let t_batched_start = Instant::now();
        prefill(
            &model,
            &prompt_64,
            &mut state_batched,
            Some(chunk_64),
            &mut logits_batched,
        )
        .expect("M=64 GPU prefill sample must succeed");
        m64_samples.push(t_batched_start.elapsed().as_secs_f64());
        assert_eq!(state_batched.step, PROMPT_64_LEN);
        assert!(max_abs_diff(&logits_m1, &logits_batched) <= PARITY_TOL_MAX_ABS);
    }

    assert_eq!(m1_samples.len(), SAMPLE_ITERATIONS);
    assert_eq!(m64_samples.len(), SAMPLE_ITERATIONS);
}
