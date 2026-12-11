// verification-level: V5
//! `L83.A.1` — True Layer-Looped Multi-Token GPU Prefill (`M > 1`) Verification
//! (`crates/flm-engine/src/prefill.rs`, `crates/flm-engine/src/prefill/chunked.rs`,
//! `crates/flm-engine/src/prefill/gpu_batched.rs`).
//!
//! Verifies:
//! 1. Multi-token prefill (`M = 64` `LargeChunk` via `build_csr_expert_buckets` and `M = 8`
//!    `SmallBatch` via `ID_QMM_SMALL_M` / `ID_GATHER_QMM_SMALL_M`) on `ComputeDevice` executes
//!    on the GPU via `ChunkedPrefill::run_gpu_batched` driven by `MemoryBudget.prefill_chunk`
//!    (`PrefillChunkSize::from_budget`) with `0` `sync_from_device` host fallbacks.
//! 2. `M = 64` GPU prefill logits match single-token (`M = 1`) sequential GPU decode
//!    logits within `flm_testkit` tolerance, with a non-degenerate seeded signal floor (`MA-5`)
//!    across all Dense and MoE layers (`MA-3`).
#![cfg(test)]

use std::sync::Arc;

use fast_rands::RomuDuoJrRand;
use flm_common::MemoryBudget;
use flm_engine::{
    PrefillChunkSize, SessionState,
    prefill::{ChunkedPrefill, PrefillRegime, prefill},
};
use flm_model::{
    MlpModule, ModelConfig, QuantLinear, RmsNorm, constants::NIBBLES_PER_U32, model::Model,
};
use flm_testkit::{
    TinyModelSpec, max_abs_diff, rel_l2,
    rng::{bf16_exact_signed, next_u32},
};
use gpu_compute::{ComputeDevice, vulkan::Context};

const PARITY_SEED: u64 = 0x83A1_F00D_CAFE_BEEF;
const M64_PROMPT_LEN: usize = 64;
const SMALL_M_CHUNK: usize = 8;
const SCALE_AMPLITUDE: f32 = 0.05;
const BIAS_AMPLITUDE: f32 = 0.02;
const NORM_AMPLITUDE: f32 = 0.5;
const NORM_CENTRE: f32 = 1.0;
const ROUTER_AMPLITUDE: f32 = 1.0;
const ROUTER_BIAS_AMPLITUDE: f32 = 0.25;
const SIGNAL_FLOOR: f64 = 1e-4;
const PARITY_TOL_MAX_ABS: f32 = 1e-3;
const PARITY_TOL_REL_L2: f64 = 1e-4;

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
    *linear = QuantLinear::new(
        linear.in_features,
        linear.out_features,
        linear.group_size,
        w_q,
        scales,
        biases,
    );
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

fn build_seeded_gpu_model() -> Option<Model> {
    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!("_environment_: Vulkan device unavailable ({err}); skipping test");
            return None;
        }
    };
    let spec = TinyModelSpec::default();
    let config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    let mut model = Model::zeros(device, &config);
    let mut rng = RomuDuoJrRand::with_seed(PARITY_SEED);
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
    let model = Model::new(
        Arc::clone(&model.context),
        model.config.clone(),
        model.plans.clone(),
        model.word_embeddings,
        model.layers,
        model.norm,
        model.lm_head,
    );
    Some(model)
}

#[test]
fn test_gpu_multi_token_prefill_m64_zero_host_fallbacks_and_decode_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(model) = build_seeded_gpu_model() else {
        return;
    };

    assert_eq!(
        ChunkedPrefill::classify_regime(SMALL_M_CHUNK),
        PrefillRegime::SmallBatch { m: SMALL_M_CHUNK }
    );
    assert_eq!(
        ChunkedPrefill::classify_regime(M64_PROMPT_LEN),
        PrefillRegime::LargeChunk { m: M64_PROMPT_LEN }
    );

    let budget_m64 = MemoryBudget {
        expert_cache: flm_common::ByteBudget {
            max: 64 * 1024 * 1024,
        },
        kv_cache: flm_common::ByteBudget {
            max: 32 * 1024 * 1024,
        },
        io_staging: flm_common::ByteBudget {
            max: 16 * 1024 * 1024,
        },
        host_reserve: flm_common::ByteBudget {
            max: 16 * 1024 * 1024,
        },
        anchor_ring_bytes: flm_common::ByteBudget {
            max: 8 * 1024 * 1024,
        },
        usable_pool_bytes: 64 * 1024 * 1024,
        prefill_chunk: M64_PROMPT_LEN,
        source: flm_common::BudgetSource::Derived { profile_hash: 1 },
    };
    let chunk_64 = PrefillChunkSize::from_budget(&budget_m64).expect("chunk_64 from budget valid");
    assert_eq!(chunk_64.get(), M64_PROMPT_LEN);
    let chunk_8 = PrefillChunkSize::new(SMALL_M_CHUNK).expect("chunk_8 valid");
    let chunk_1 = PrefillChunkSize::new(1).expect("chunk size 1 valid");

    let prompt: Vec<u32> = (0..M64_PROMPT_LEN)
        .map(|i| {
            let offset = (i * 7 + 3) % (model.config.vocab_size - 2);
            (match u32::try_from(offset).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) + 1
        })
        .collect();

    // 1. Single-token GPU decode reference (M = 1)
    let mut state_m1 = SessionState::for_model(&model);
    state_m1.force_cpu = false;
    let mut logits_m1 = vec![0.0f32; model.config.vocab_size];
    prefill(
        &model,
        &prompt,
        &mut state_m1,
        Some(chunk_1),
        &mut logits_m1,
    )
    .expect("M=1 single-token GPU prefill must succeed");

    // Signal assertion (MA-5): prove reference output is non-degenerate before comparing
    let zeros = vec![0.0f32; model.config.vocab_size];
    let signal_norm: f64 = logits_m1
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    assert!(
        signal_norm > SIGNAL_FLOOR && max_abs_diff(&logits_m1, &zeros) > 1e-4,
        "Reference GPU prefill logits must carry non-zero signal (signal_norm={signal_norm})"
    );

    // 2. Multi-token GPU prefill (M = 64, CsrBucketed via build_csr_expert_buckets) driven by MemoryBudget.prefill_chunk
    let mut state_m64 = SessionState::for_model(&model);
    state_m64.force_cpu = false;
    let mut logits_m64 = vec![0.0f32; model.config.vocab_size];
    prefill(
        &model,
        &prompt,
        &mut state_m64,
        Some(chunk_64),
        &mut logits_m64,
    )
    .expect("M=64 GPU prefill must succeed");

    assert!(
        state_m64.gpu_state.is_some(),
        "M=64 prefill on ComputeDevice must initialize and retain gpu_state without CPU fallback"
    );
    assert_eq!(state_m64.step, M64_PROMPT_LEN);
    // Verify 0 sync_from_device host fallbacks: MLA host entries must all still be zero placeholders
    // (advance pushes zero-filled MlaKvEntry placeholders when executing on the GPU without sync_from_device)
    for layer_state in &state_m64.model_state.layers {
        if let flm_model::model::LayerState::Mla(cache) = layer_state {
            assert_eq!(cache.len(), M64_PROMPT_LEN);
            assert!(
                cache
                    .entries
                    .iter()
                    .all(|e| e.latent.iter().all(|&v| v == 0.0)),
                "MLA host latent vector was populated with non-zero values — indicates unexpected sync_from_device or CPU prefill fallback"
            );
        }
    }

    let max_abs_64 = max_abs_diff(&logits_m1, &logits_m64);
    let r_l2_64 = rel_l2(&logits_m1, &logits_m64);
    assert!(
        max_abs_64 <= PARITY_TOL_MAX_ABS && r_l2_64 <= PARITY_TOL_REL_L2,
        "M=64 GPU prefill vs M=1 GPU decode parity exceeded tolerance: max_abs={max_abs_64}, rel_l2={r_l2_64}"
    );

    // 3. SmallBatch GPU prefill (chunk = 8, SmallM via ID_QMM_SMALL_M / ID_GATHER_QMM_SMALL_M)
    let mut state_m8 = SessionState::for_model(&model);
    state_m8.force_cpu = false;
    let mut logits_m8 = vec![0.0f32; model.config.vocab_size];
    prefill(
        &model,
        &prompt,
        &mut state_m8,
        Some(chunk_8),
        &mut logits_m8,
    )
    .expect("chunk=8 SmallM GPU prefill must succeed");
    let max_abs_8 = max_abs_diff(&logits_m1, &logits_m8);
    let r_l2_8 = rel_l2(&logits_m1, &logits_m8);
    assert!(
        max_abs_8 <= PARITY_TOL_MAX_ABS && r_l2_8 <= PARITY_TOL_REL_L2,
        "chunk=8 SmallM GPU prefill vs M=1 GPU decode parity exceeded tolerance: max_abs={max_abs_8}, rel_l2={r_l2_8}"
    );

    // 4. Anchor-split two-slice prefill with active ResidencyManager (exercising execute_streaming_moe_waves
    //    when state.step > 0 on the second slice, reproducing the ChatApp / LocalBackend boundary split).
    let residency = flm_stream::residency::ResidencyManager::new(8);
    let mut state_split = SessionState::for_model(&model).with_residency(residency);
    state_split.force_cpu = false;
    let mut logits_split = vec![0.0f32; model.config.vocab_size];
    let split_boundary = 4usize;
    prefill(
        &model,
        &prompt[..split_boundary],
        &mut state_split,
        Some(chunk_64),
        &mut logits_split,
    )
    .expect("first anchor slice prefill must succeed");
    assert_eq!(state_split.step, split_boundary);
    prefill(
        &model,
        &prompt[split_boundary..],
        &mut state_split,
        Some(chunk_64),
        &mut logits_split,
    )
    .expect("second anchor slice prefill (state.step > 0) must succeed");
    assert_eq!(state_split.step, M64_PROMPT_LEN);
    for layer_state in &state_split.model_state.layers {
        if let flm_model::model::LayerState::Mla(cache) = layer_state {
            assert_eq!(
                cache.len(),
                M64_PROMPT_LEN,
                "MLA cache length must equal total prefilled tokens ({M64_PROMPT_LEN}) after second slice, not pre-slice step ({split_boundary})"
            );
            assert!(
                cache
                    .entries
                    .iter()
                    .all(|e| e.latent.iter().all(|&v| v == 0.0)),
                "Streaming MoE wave prefill must not trigger mid-chunk sync_from_device host readback"
            );
        }
    }
    let max_abs_split = max_abs_diff(&logits_m1, &logits_split);
    let r_l2_split = rel_l2(&logits_m1, &logits_split);
    let max_abs_vs_64 = max_abs_diff(&logits_m64, &logits_split);
    let r_l2_vs_64 = rel_l2(&logits_m64, &logits_split);
    eprintln!(
        "DIAGNOSTIC: split vs m1: max_abs={max_abs_split}, rel_l2={r_l2_split}; split vs m64: max_abs={max_abs_vs_64}, rel_l2={r_l2_vs_64}"
    );
    assert!(
        max_abs_split <= PARITY_TOL_MAX_ABS && r_l2_split <= PARITY_TOL_REL_L2,
        "Anchor-split two-slice streaming prefill vs M=1 GPU decode parity exceeded tolerance: max_abs={max_abs_split}, rel_l2={r_l2_split}"
    );
}
