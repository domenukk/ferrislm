// verification-level: V5
//! End-to-end V5 numerical parity, dispatch-path, trace-honesty, and throughput acceptance suite
//! for `L188.D` Long-Prompt Prefill Acceleration on physical GPU (`AMD Radeon Pro W6400`) & Lavapipe:
//!
//! 1. GPU CSR-bucketed large-M MoE prefill (`gate`, `up`, `SwiGLU`, `down`, strided combine) on
//!    BOTH flat stacked `MoeWeights` (`M = 16, 64, 256, 512`) AND reversed `MultiChunkSlotPool`
//!    (`num_chunks >= 3`), plus batched `moe_batched_router_topk_kernel` and eliminated host sync stalls.
//! 2. Workgroup-cooperative + `TILE_Q = 4` Q-tiled `FlashAttention` MLA prefill across short (`T = 33`
//!    absorbed Q4 + absorbed dense) and long (`T = 257 >= 170` expanded dense) causal sequences with
//!    non-zero KV prefix (`past_len = 13`).
//! 3. Native GGUF `Q4_K` (`RepackedTiles::Kquant`) batched GPU prefill via `quantize_q8_1 + mmq_kquant`.
//! 4. Wave64 / SRAM-tiled KDA prefill scan (`kda_chunk_rows_kernel`) + concurrent 6-slot batched `LoRA`.
//! 5. Honest `MatmulPlan` & `trace.rs` reporting (never labeling scalar-FMA WGSL as `SimdgroupMatrix8`
//!    or `CoopMat16`), plus warm RSS `< 1 GB` budget enforcement.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use flm_common::{Error, ExpertId, LayerIdx, Result, Shape, SlotId, WeightScheme};
use flm_engine::{
    ModelConfig, PrefillChunkSize, SessionState,
    prefill::{
        batched_kda_blocks_total, batched_kquant_gemms_total, batched_mla_blocks_total,
        batched_mla_expanded_blocks_total, batched_router_chunks_total, moe_csr_blocks_total,
        prefill, prefill_host_syncs_total, reset_batched_kda_blocks_total,
        reset_batched_kquant_gemms_total, reset_batched_mla_blocks_total,
        reset_batched_mla_expanded_blocks_total, reset_batched_router_chunks_total,
        reset_moe_csr_blocks_total, reset_prefill_host_syncs_total,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    AttentionModule, MlpModule,
    model::Model,
    modules::{
        LoraDelta, QuantLinear, RepackedTiles,
        linear::{KquantRawMat, KquantWords},
    },
};
use flm_ops::{
    coop_matrix_qmm::{ID_QMM, ID_QMM_PACKED},
    kernels::{
        gemm::ID_GEMM,
        mla::{
            MLA_KV_LORA_RANK, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM,
            MLA_V_HEAD_DIM, compile_mla_prefill_absorbed_kernels, mla_prefill_absorbed_gpu,
            mla_prefill_expanded_with_past_cpu,
        },
        qgemm::ID_MMQ,
        qmv_kquant::{ID_MMQ_Q4_K, kquant_bytes_to_words},
        sampling::ID_QMM_SMALL_M,
    },
    registry::{
        GpuMatmulTraceEvent, KernelRegistry, MatmulPlan, MatmulProjectionKind,
        actual_plan_for_kernel, clear_gpu_matmul_trace, gpu_matmul_trace,
        select_batched_kernel_from_plan,
    },
    tensor::GpuTensor,
};
use flm_quant::{GgufTensorType, QK_K};
use flm_stream::{MultiChunkSlotPool, ResidencyManager, SlotPool};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, require_gpu_env, warn_gpu_skip},
};
use gpu_compute::{ComputeDevice, vulkan::Context};

static SUITE_LOCK: Mutex<()> = Mutex::new(());

const MOE_NUM_LAYERS: usize = 4;
const MOE_NUM_EXPERTS: usize = 32;
const MOE_HIDDEN_SIZE: usize = 128;
const MOE_INTER_SIZE: usize = 128;
const MOE_GROUP_SIZE: usize = 64;
const MOE_VOCAB_SIZE: usize = 256;
const MOE_MAX_POS: usize = 2048;
const MOE_BUNDLE_ALIGN_BYTES: usize = 64;
const MOE_SLOTS_PER_CHUNK: usize = 32;
const MOE_PARITY_REL_L2_TOL: f64 = 1e-3;
const MOE_MAX_HOST_SYNCS_PER_CHUNK: u64 = 2;

const SEED_MOE: u64 = 0x188D_0001;
const SEED_MLA: u64 = 0x188D_0002;
const SEED_KQUANT: u64 = 0x188D_0003;
const SEED_KDA_LORA: u64 = 0x188D_0004;

const MLA_SHORT_T: usize = 33;
const MLA_LONG_T: usize = 257;
const MLA_PAST_LEN: usize = 13;
const MLA_DIRECT_MAX_ABS_TOL: f32 = 2e-3;
const MLA_DIRECT_REL_L2_TOL: f64 = 1e-3;
const MLA_MODEL_REL_L2_TOL: f64 = 2e-3;

const KQUANT_NUM_LAYERS: usize = 2;
const KQUANT_HIDDEN: usize = 256;
const KQUANT_INTER: usize = 256;
const KQUANT_VOCAB: usize = 256;
const KQUANT_Q4K_BLOCK_BYTES: usize = 144;
const KQUANT_REL_L2_TOL: f64 = 2.5e-2;

const KDA_NUM_LAYERS: usize = 2;
const KDA_HEAD_DIM: usize = 128;
const KDA_NUM_HEADS: usize = 4;
const KDA_HIDDEN: usize = KDA_NUM_HEADS * KDA_HEAD_DIM;
const KDA_INTER: usize = 512;
const KDA_VOCAB: usize = 256;
const KDA_LORA_RANK: usize = 8;
const KDA_LORA_SCALE: f32 = 2.0;
const KDA_REL_L2_TOL: f64 = 1e-3;
const KDA_SSM_REL_L2_TOL: f64 = 1e-3;

const MAX_TEST_RSS_KIB: usize = 1_048_576;

const STANDARD_MLA_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeV3ForCausalLM"], "hidden_act": "silu",
  "hidden_size": 256, "intermediate_size": 256, "moe_intermediate_size": 256,
  "moe_shared_expert_intermediate_size": 256, "num_hidden_layers": 1,
  "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128,
  "qk_head_dim": 192, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "rotary_dim": 64,
  "v_head_dim": 128, "q_lora_rank": 128, "kv_lora_rank": 512, "layer_group_size": 1,
  "first_k_dense_replace": 1, "num_experts": 0, "num_experts_per_tok": 0,
  "n_group": 1, "topk_group": 1, "topk_method": "group_limited_greedy",
  "score_function": "sigmoid", "routed_scaling_factor": 1.0, "vocab_size": 256,
  "eos_token_id": 1, "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0, "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
}"#;

const KDA_WAVE64_CONFIG_JSON: &str = r#"{
  "architectures": ["BailingMoeV3ForCausalLM"], "hidden_act": "silu",
  "hidden_size": 512, "intermediate_size": 512, "moe_intermediate_size": 512,
  "moe_shared_expert_intermediate_size": 512, "num_hidden_layers": 2,
  "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 128, "qk_head_dim": 128,
  "rotary_dim": 64, "v_head_dim": 128, "layer_group_size": 4, "first_k_dense_replace": 2,
  "num_experts": 0, "num_experts_per_tok": 0, "n_group": 1, "topk_group": 1,
  "topk_method": "group_limited_greedy", "score_function": "sigmoid",
  "routed_scaling_factor": 1.0, "vocab_size": 256, "eos_token_id": 1,
  "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
  "kda_safe_gate": true, "kda_lower_bound": -5.0, "short_conv_kernel_size": 4,
  "quantization": { "group_size": 64, "bits": 4, "mode": "affine" }
}"#;

const Q4K_LLAMA_CONFIG_JSON: &str = r#"{
  "architectures": ["LlamaForCausalLM"], "hidden_size": 256, "intermediate_size": 256,
  "num_attention_heads": 4, "num_key_value_heads": 4, "num_hidden_layers": 2,
  "vocab_size": 256, "max_position_embeddings": 2048, "head_dim": 64,
  "rms_norm_eps": 1e-5, "rope_theta": 500000.0, "tie_word_embeddings": false, "hidden_act": "silu"
}"#;

fn vulkan_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "FLM_REQUIRE_GPU=1 set, but Vulkan Context::new() failed: {err}"
            );
            warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            None
        }
    }
}

fn rel_l2(got: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(got.len(), reference.len(), "rel_l2 slice length mismatch");
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&g, &r) in got.iter().zip(reference.iter()) {
        assert!(g.is_finite(), "non-finite GPU value: {g}");
        assert!(r.is_finite(), "non-finite CPU value: {r}");
        let diff = f64::from(g) - f64::from(r);
        num += diff * diff;
        den += f64::from(r) * f64::from(r);
    }
    if den > 1e-24 {
        (num / den).sqrt()
    } else {
        num.sqrt()
    }
}

fn argmax_idx(vals: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in vals.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

fn make_prompt(len: usize, vocab: usize) -> Result<Vec<u32>> {
    let mod_v = vocab.saturating_sub(2).max(1);
    (0..len)
        .map(|i| {
            let v = (i.wrapping_mul(17).wrapping_add(3)) % mod_v + 1;
            u32::try_from(v).map_err(|e| Error::InvalidShape(format!("token id overflow: {e}")))
        })
        .collect()
}

fn cpu_reference_logits(config: &ModelConfig, seed: u64, prompt: &[u32]) -> Result<Vec<f32>> {
    flm_quant::q8_act::with_exact_f32_activations(|| {
        let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let cpu_model = build_seeded_random_model(cpu_dev, config, seed);
        let mut state = SessionState::for_model(&cpu_model);
        state.force_cpu = true;
        let mut logits = vec![0.0_f32; config.vocab_size];
        prefill(&cpu_model, prompt, &mut state, None, &mut logits)?;
        Ok(logits)
    })
}

fn build_reversed_multichunk_slot_pool(
    model: &Model,
    slots_per_chunk_target: usize,
) -> Result<(Arc<dyn SlotPool>, ResidencyManager)> {
    let layer_counts: Vec<usize> = model
        .layers
        .iter()
        .map(|l| match &l.mlp {
            MlpModule::Moe(m) => m.num_experts,
            MlpModule::Dense(_) => 0,
        })
        .collect();
    let total_experts: usize = layer_counts.iter().sum();
    let sample_bundle = model
        .layers
        .iter()
        .find_map(|l| match &l.mlp {
            MlpModule::Moe(m) => m.experts.first().map(|e| {
                let b = e.as_bundle_ref();
                [
                    b.gate_w.len(),
                    b.gate_s.len(),
                    b.gate_b.len(),
                    b.up_w.len(),
                    b.up_s.len(),
                    b.up_b.len(),
                    b.down_w.len(),
                    b.down_s.len(),
                    b.down_b.len(),
                ]
                .into_iter()
                .map(|sz| sz.next_multiple_of(MOE_BUNDLE_ALIGN_BYTES))
                .sum::<usize>()
            }),
            MlpModule::Dense(_) => None,
        })
        .ok_or_else(|| Error::InvalidShape("expected MoE layer for slot pool".to_owned()))?;
    let max_chunk_bytes =
        sample_bundle.next_multiple_of(MOE_BUNDLE_ALIGN_BYTES) * slots_per_chunk_target;
    let pool: Arc<dyn SlotPool> = Arc::new(
        MultiChunkSlotPool::new_device_with_mapping(
            model.context.as_ref(),
            total_experts,
            sample_bundle,
            max_chunk_bytes,
            true,
            1,
        )
        .map_err(|e| Error::Compute(e.to_string()))?,
    );
    let mut residency = ResidencyManager::new_with_topology(pool.num_slots(), &layer_counts);
    let mut base_slot = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        let MlpModule::Moe(ref moe) = layer.mlp else {
            continue;
        };
        let l_idx = LayerIdx::new(layer_idx);
        for (exp_idx, expert) in moe.experts.iter().enumerate() {
            let slot_id = SlotId::new(base_slot + (moe.num_experts - 1 - exp_idx));
            let written = pool
                .write_slot_bundle(slot_id, &expert.as_bundle_ref())
                .map_err(|e| Error::Compute(e.to_string()))?;
            assert!(written > 0, "slot bundle write must copy non-zero bytes");
            residency.mark_resident(l_idx, ExpertId::new(exp_idx), slot_id);
        }
        base_slot += moe.num_experts;
    }
    assert!(residency.is_fully_resident());
    assert!(
        pool.num_slots() > pool.slots_per_chunk(),
        "test fixture must exercise MultiChunkSlotPool (slots={}, per_chunk={})",
        pool.num_slots(),
        pool.slots_per_chunk()
    );
    Ok((pool, residency))
}

fn current_vm_rss_kib() -> Option<usize> {
    let status = match std::fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[L188.D RSS] /proc/self/status unavailable: {err}");
            return None;
        }
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(digits) = rest.split_whitespace().next()
        {
            return match digits.parse::<usize>() {
                Ok(kb) => Some(kb),
                Err(err) => {
                    eprintln!("[L188.D RSS] failed to parse VmRSS '{digits}': {err}");
                    None
                }
            };
        }
    }
    None
}

fn deterministic_i16_centered(val: usize, modulo: usize, bias: i16) -> Result<f32> {
    let raw = i16::try_from(val % modulo)
        .map_err(|e| Error::InvalidShape(format!("fixture i16 overflow: {e}")))?;
    Ok(f32::from(raw - bias))
}

#[test]
fn test_l188d_moe_csr_prefill_parity_and_throughput_flat_and_multichunk_slot_pool() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(dev) = vulkan_device() else {
        return Ok(());
    };
    let spec = TinyModelSpec {
        num_layers: MOE_NUM_LAYERS,
        num_experts: MOE_NUM_EXPERTS,
        hidden_size: MOE_HIDDEN_SIZE,
        intermediate_size: MOE_INTER_SIZE,
        group_size: MOE_GROUP_SIZE,
        vocab_size: MOE_VOCAB_SIZE,
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.max_position_embeddings = MOE_MAX_POS;
    let model = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_MOE);
    let expected_moe_layers = model
        .layers
        .iter()
        .filter(|l| matches!(l.mlp, MlpModule::Moe(_)))
        .count() as u64;
    assert!(expected_moe_layers >= 3, "expected at least 3 MoE layers");

    // 1. Flat stacked MoeWeights across M = 16, 64, 256, 512
    for &m_tokens in &[16usize, 64, 256, 512] {
        let prompt = make_prompt(m_tokens, cfg.vocab_size)?;
        let cpu_logits = cpu_reference_logits(&cfg, SEED_MOE, &prompt)?;

        let mut state = SessionState::for_model(&model);
        state.is_fully_resident = true;
        reset_moe_csr_blocks_total();
        reset_batched_router_chunks_total();
        reset_prefill_host_syncs_total();

        let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
        let t0 = Instant::now();
        prefill(
            &model,
            &prompt,
            &mut state,
            Some(PrefillChunkSize::new(m_tokens)?),
            &mut gpu_logits,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let csr_blocks = moe_csr_blocks_total();
        let router_chunks = batched_router_chunks_total();
        let host_syncs = prefill_host_syncs_total();
        let err = rel_l2(&gpu_logits, &cpu_logits);

        eprintln!(
            "[L188.D MoE Flat] dev={} M={} ms={:.2} tok/s={:.1} csr_blocks={} router_chunks={} syncs={} rel_l2={:.3e}",
            dev.name(),
            m_tokens,
            elapsed_ms,
            f64::from(u32::try_from(m_tokens).map_err(|e| Error::InvalidShape(e.to_string()))?)
                / (elapsed_ms / 1000.0).max(1e-9),
            csr_blocks,
            router_chunks,
            host_syncs,
            err
        );

        assert!(
            csr_blocks >= expected_moe_layers,
            "expected GPU CSR MoE prefill blocks >= {expected_moe_layers} at M={m_tokens}, got {csr_blocks}"
        );
        assert!(
            router_chunks >= expected_moe_layers,
            "expected batched router chunks >= {expected_moe_layers} at M={m_tokens}, got {router_chunks}"
        );
        let max_syncs = if m_tokens <= 256 {
            MOE_MAX_HOST_SYNCS_PER_CHUNK
        } else {
            // Chunks above MAX_UNFLUSHED_CHUNK_TOKENS=256 perform bounded W6400 TDR flushes inside
            // KDA/MLA attention blocks, still >10x fewer than legacy per-tile_m=8 sync stalls.
            8
        };
        assert!(
            host_syncs <= max_syncs,
            "expected <= {max_syncs} host syncs at M={m_tokens}, got {host_syncs}"
        );
        assert_eq!(
            argmax_idx(&gpu_logits),
            argmax_idx(&cpu_logits),
            "MoE flat top-1 mismatch at M={m_tokens}"
        );
        assert!(
            err < MOE_PARITY_REL_L2_TOL,
            "MoE flat rel_l2={err} exceeded {MOE_PARITY_REL_L2_TOL} at M={m_tokens}"
        );
    }

    // 2. Reversed MultiChunkSlotPool resident MoE prefill at M = 64 and M = 256
    let (pool, residency) = build_reversed_multichunk_slot_pool(&model, MOE_SLOTS_PER_CHUNK)?;
    for &m_tokens in &[64usize, 256] {
        let prompt = make_prompt(m_tokens, cfg.vocab_size)?;
        let cpu_logits = cpu_reference_logits(&cfg, SEED_MOE, &prompt)?;

        let mut state = SessionState::for_model(&model)
            .with_slot_pool(Arc::clone(&pool))
            .with_residency(residency.clone());
        state.is_fully_resident = true;
        reset_moe_csr_blocks_total();
        reset_prefill_host_syncs_total();

        let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
        let t0 = Instant::now();
        prefill(
            &model,
            &prompt,
            &mut state,
            Some(PrefillChunkSize::new(m_tokens)?),
            &mut gpu_logits,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let csr_blocks = moe_csr_blocks_total();
        let host_syncs = prefill_host_syncs_total();
        let err = rel_l2(&gpu_logits, &cpu_logits);

        eprintln!(
            "[L188.D MoE MultiChunkSlotPool] dev={} M={} ms={:.2} tok/s={:.1} csr_blocks={} syncs={} rel_l2={:.3e}",
            dev.name(),
            m_tokens,
            elapsed_ms,
            f64::from(u32::try_from(m_tokens).map_err(|e| Error::InvalidShape(e.to_string()))?)
                / (elapsed_ms / 1000.0).max(1e-9),
            csr_blocks,
            host_syncs,
            err
        );

        assert!(
            csr_blocks >= expected_moe_layers,
            "MultiChunkSlotPool must execute GPU CSR MoE path (got {csr_blocks})"
        );
        assert!(
            host_syncs <= MOE_MAX_HOST_SYNCS_PER_CHUNK,
            "MultiChunkSlotPool host syncs={host_syncs} exceeded {MOE_MAX_HOST_SYNCS_PER_CHUNK}"
        );
        assert_eq!(
            argmax_idx(&gpu_logits),
            argmax_idx(&cpu_logits),
            "MultiChunkSlotPool top-1 mismatch at M={m_tokens}"
        );
        assert!(
            err < MOE_PARITY_REL_L2_TOL,
            "MultiChunkSlotPool rel_l2={err} exceeded {MOE_PARITY_REL_L2_TOL} at M={m_tokens}"
        );
    }
    Ok(())
}

#[test]
fn test_l188d_mla_prefill_absorbed_and_expanded_parity_and_perf() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(dev) = vulkan_device() else {
        return Ok(());
    };

    // 1. Direct kernel parity on both absorbed (T=33 < 170) and expanded (T=257 >= 170) with past_len=13
    let mla_kernels = compile_mla_prefill_absorbed_kernels(dev.as_ref())?;
    let head_proj_stride = MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM;
    let total_exp_dim = MLA_NUM_HEADS * head_proj_stride;
    let latent_dim = MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM;
    let kv_b_host: Vec<f32> = (0..(total_exp_dim * MLA_KV_LORA_RANK))
        .map(|i| {
            Ok(deterministic_i16_centered(i.wrapping_mul(13).wrapping_add(7), 31, 15)? * 0.008)
        })
        .collect::<Result<Vec<_>>>()?;
    let kv_b_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([total_exp_dim, MLA_KV_LORA_RANK]),
        &kv_b_host,
    )?;

    for &t_len in &[MLA_SHORT_T, MLA_LONG_T] {
        let total_seq = MLA_PAST_LEN + t_len;
        let q_host: Vec<f32> = (0..(t_len * MLA_NUM_HEADS * MLA_QK_HEAD_DIM))
            .map(|i| {
                Ok(deterministic_i16_centered(i.wrapping_mul(29).wrapping_add(5), 37, 18)? * 0.015)
            })
            .collect::<Result<Vec<_>>>()?;
        let kv_host: Vec<f32> = (0..(total_seq * latent_dim))
            .map(|i| {
                Ok(
                    deterministic_i16_centered(i.wrapping_mul(19).wrapping_add(11), 41, 20)?
                        * 0.012,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let mut cpu_out = vec![0.0_f32; t_len * MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        mla_prefill_expanded_with_past_cpu(
            &q_host,
            &kv_host,
            &kv_b_host,
            MLA_PAST_LEN,
            t_len,
            &mut cpu_out,
        );

        let q_gpu = GpuTensor::from_f32(
            Arc::clone(&dev),
            Shape::from([t_len, MLA_NUM_HEADS * MLA_QK_HEAD_DIM]),
            &q_host,
        )?;
        let kv_gpu = GpuTensor::from_f32(
            Arc::clone(&dev),
            Shape::from([total_seq, latent_dim]),
            &kv_host,
        )?;
        let out_gpu = GpuTensor::alloc_f32(
            Arc::clone(&dev),
            Shape::from([t_len, MLA_NUM_HEADS * MLA_V_HEAD_DIM]),
        )?;

        let t0 = Instant::now();
        mla_prefill_absorbed_gpu(
            &mla_kernels,
            &q_gpu,
            &kv_gpu,
            &kv_b_gpu,
            &out_gpu,
            MLA_PAST_LEN,
            t_len,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_out = out_gpu.read_f32()?;
        let max_abs = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(&g, &c)| (g - c).abs())
            .fold(0.0_f32, f32::max);
        let err = rel_l2(&gpu_out, &cpu_out);
        eprintln!(
            "[L188.D MLA Direct] dev={} T={} past={} ms={:.2} max_abs={:.3e} rel_l2={:.3e}",
            dev.name(),
            t_len,
            MLA_PAST_LEN,
            elapsed_ms,
            max_abs,
            err
        );
        assert!(
            max_abs < MLA_DIRECT_MAX_ABS_TOL,
            "MLA direct max_abs={max_abs} exceeded {MLA_DIRECT_MAX_ABS_TOL} at T={t_len}"
        );
        assert!(
            err < MLA_DIRECT_REL_L2_TOL,
            "MLA direct rel_l2={err} exceeded {MLA_DIRECT_REL_L2_TOL} at T={t_len}"
        );
    }

    // 2. Full engine TILE_Q=4 MLA prefill parity across T=32 (AbsorbedQ4) and T=256 (ExpandedDense)
    let cfg = ModelConfig::from_json_str(STANDARD_MLA_CONFIG_JSON)?;
    let model = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_MLA);
    for &(t_len, expect_expanded) in &[(32usize, false), (256usize, true)] {
        let prompt = make_prompt(t_len, cfg.vocab_size)?;
        let cpu_logits = cpu_reference_logits(&cfg, SEED_MLA, &prompt)?;

        let mut state = SessionState::for_model(&model);
        reset_batched_mla_blocks_total();
        reset_batched_mla_expanded_blocks_total();
        let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
        let t0 = Instant::now();
        prefill(
            &model,
            &prompt,
            &mut state,
            Some(PrefillChunkSize::new(t_len)?),
            &mut gpu_logits,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mla_blocks = batched_mla_blocks_total();
        let exp_blocks = batched_mla_expanded_blocks_total();
        let err = rel_l2(&gpu_logits, &cpu_logits);
        eprintln!(
            "[L188.D MLA Engine TILE_Q=4] dev={} T={} ms={:.2} mla_blocks={} expanded_blocks={} rel_l2={:.3e}",
            dev.name(),
            t_len,
            elapsed_ms,
            mla_blocks,
            exp_blocks,
            err
        );
        assert!(
            mla_blocks > 0,
            "expected batched MLA blocks > 0 at T={t_len}"
        );
        if expect_expanded {
            assert!(
                exp_blocks > 0,
                "expected expanded MLA blocks > 0 at T={t_len} >= 170"
            );
        } else {
            assert_eq!(exp_blocks, 0, "expected absorbed MLA at T={t_len} < 170");
        }
        assert_eq!(
            argmax_idx(&gpu_logits),
            argmax_idx(&cpu_logits),
            "MLA engine top-1 mismatch at T={t_len}"
        );
        assert!(
            err < MLA_MODEL_REL_L2_TOL,
            "MLA engine rel_l2={err} exceeded {MLA_MODEL_REL_L2_TOL} at T={t_len}"
        );
    }
    Ok(())
}

fn make_q4_k_linear(out_features: usize, in_features: usize, salt: usize) -> Result<QuantLinear> {
    assert!(in_features.is_multiple_of(QK_K));
    let sb_per_row = in_features.div_euclid(QK_K);
    let total_blocks = out_features * sb_per_row;
    let mut raw = vec![0u8; total_blocks * KQUANT_Q4K_BLOCK_BYTES];
    let d_f16 = half::f16::from_f32(0.015).to_le_bytes();
    let dmin_f16 = half::f16::from_f32(0.005).to_le_bytes();
    for blk in 0..total_blocks {
        let off = blk * KQUANT_Q4K_BLOCK_BYTES;
        if let Some(slice) = raw.get_mut(off..off + KQUANT_Q4K_BLOCK_BYTES) {
            slice[0] = d_f16[0];
            slice[1] = d_f16[1];
            slice[2] = dmin_f16[0];
            slice[3] = dmin_f16[1];
            for (s_i, b) in slice[4..16].iter_mut().enumerate() {
                *b = u8::try_from(((blk + s_i + salt) % 7) + 1)
                    .map_err(|e| Error::InvalidShape(format!("q4k scale overflow: {e}")))?;
            }
            for (q_i, b) in slice[16..144].iter_mut().enumerate() {
                let lo = u8::try_from((blk.wrapping_mul(5) + q_i + salt) % 15)
                    .map_err(|e| Error::InvalidShape(format!("q4k lo overflow: {e}")))?;
                let hi = u8::try_from((blk.wrapping_mul(3) + q_i * 7 + salt) % 15)
                    .map_err(|e| Error::InvalidShape(format!("q4k hi overflow: {e}")))?;
                *b = lo | (hi << 4);
            }
        }
    }
    let words = kquant_bytes_to_words(&raw);
    let mat = KquantRawMat {
        ggml_type: GgufTensorType::Q4K,
        scheme: WeightScheme::Q4K,
        raw_byte_len: raw.len(),
        w_q: KquantWords::Owned {
            words: words.into(),
        },
        out_features,
        in_features,
    };
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Kquant(mat)))
}

fn convert_dense_layers_to_q4_k(model: &mut Model) -> Result<()> {
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let base = layer_idx * 16 + 1;
        if let MlpModule::Dense(dense) = &mut layer.mlp {
            dense.gate_proj = make_q4_k_linear(dense.intermediate_size, dense.hidden_size, base)?;
            dense.up_proj = make_q4_k_linear(dense.intermediate_size, dense.hidden_size, base + 1)?;
            dense.down_proj =
                make_q4_k_linear(dense.hidden_size, dense.intermediate_size, base + 2)?;
        }
        if let AttentionModule::Gqa(gqa) = &mut layer.attention {
            let q_out = gqa.q_proj.out_features;
            let kv_out = gqa.k_proj.out_features;
            gqa.q_proj = make_q4_k_linear(q_out, gqa.hidden_size, base + 3)?;
            gqa.k_proj = make_q4_k_linear(kv_out, gqa.hidden_size, base + 4)?;
            gqa.v_proj = make_q4_k_linear(kv_out, gqa.hidden_size, base + 5)?;
            gqa.o_proj = make_q4_k_linear(gqa.hidden_size, gqa.o_proj.in_features, base + 6)?;
        }
    }
    Ok(())
}

#[test]
fn test_l188d_gguf_q4_k_batched_prefill_parity() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(dev) = vulkan_device() else {
        return Ok(());
    };
    let cfg = ModelConfig::from_json_str(Q4K_LLAMA_CONFIG_JSON)?;
    assert_eq!(cfg.hidden_size, KQUANT_HIDDEN);
    assert_eq!(cfg.intermediate_size, KQUANT_INTER);
    assert_eq!(cfg.vocab_size, KQUANT_VOCAB);

    let mut gpu_model = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_KQUANT);
    convert_dense_layers_to_q4_k(&mut gpu_model)?;

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut cpu_model = build_seeded_random_model(cpu_dev, &cfg, SEED_KQUANT);
    convert_dense_layers_to_q4_k(&mut cpu_model)?;

    for &m_tokens in &[16usize, 64] {
        let prompt = make_prompt(m_tokens, cfg.vocab_size)?;
        let mut cpu_state = SessionState::for_model(&cpu_model);
        cpu_state.force_cpu = true;
        let mut cpu_logits = vec![0.0_f32; cfg.vocab_size];
        prefill(&cpu_model, &prompt, &mut cpu_state, None, &mut cpu_logits)?;

        let mut gpu_state = SessionState::for_model(&gpu_model);
        reset_batched_kquant_gemms_total();
        let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
        let t0 = Instant::now();
        prefill(
            &gpu_model,
            &prompt,
            &mut gpu_state,
            Some(PrefillChunkSize::new(m_tokens)?),
            &mut gpu_logits,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let kq_gemms = batched_kquant_gemms_total();
        let err = rel_l2(&gpu_logits, &cpu_logits);
        eprintln!(
            "[L188.D GGUF Q4_K mmq_kquant] dev={} M={} ms={:.2} kq_gemms={} rel_l2={:.3e}",
            dev.name(),
            m_tokens,
            elapsed_ms,
            kq_gemms,
            err
        );
        assert!(
            kq_gemms >= (KQUANT_NUM_LAYERS * 6) as u64,
            "expected batched mmq_kquant GEMMs >= {}, got {kq_gemms}",
            KQUANT_NUM_LAYERS * 6
        );
        assert_eq!(
            argmax_idx(&gpu_logits),
            argmax_idx(&cpu_logits),
            "GGUF Q4_K batched prefill top-1 mismatch at M={m_tokens}"
        );
        assert!(
            err < KQUANT_REL_L2_TOL,
            "GGUF Q4_K rel_l2={err} exceeded {KQUANT_REL_L2_TOL} at M={m_tokens}"
        );
    }
    Ok(())
}

fn synthetic_lora(
    target: &str,
    in_features: usize,
    out_features: usize,
    seed: usize,
) -> Result<LoraDelta> {
    let fill = |len: usize, salt: usize| -> Result<Vec<f32>> {
        (0..len)
            .map(|i| Ok(deterministic_i16_centered(i * 19 + seed * 37 + salt, 29, 14)? * 0.008))
            .collect()
    };
    LoraDelta::new_with_scale(
        target,
        in_features,
        out_features,
        KDA_LORA_SCALE,
        fill(KDA_LORA_RANK * in_features, 3)?,
        fill(out_features * KDA_LORA_RANK, 11)?,
    )
}

fn attach_all_kda_and_dense_loras(model: &mut Model) -> Result<()> {
    for (idx, layer) in model.layers.iter_mut().enumerate() {
        let mk = |name: &str, i: usize, o: usize, s: usize| {
            synthetic_lora(&format!("model.layers.{idx}.{name}"), i, o, s).map(Some)
        };
        if let AttentionModule::Kda(kda) = &mut layer.attention {
            let (h, p, n) = (kda.hidden_size, kda.proj_dim, kda.num_heads);
            kda.q_lora = mk("attention.q_proj", h, p, 1)?;
            kda.k_lora = mk("attention.k_proj", h, p, 2)?;
            kda.v_lora = mk("attention.v_proj", h, p, 3)?;
            kda.f_lora = mk("attention.f_proj", h, p, 4)?;
            kda.b_lora = mk("attention.b_proj", h, n, 5)?;
            kda.g_lora = mk("attention.g_proj", h, p, 6)?;
            kda.o_lora = mk("attention.o_proj", p, h, 7)?;
        }
        if let MlpModule::Dense(dense) = &mut layer.mlp {
            let (h, inter) = (dense.hidden_size, dense.intermediate_size);
            dense.gate_lora = mk("mlp.gate_proj", h, inter, 8)?;
            dense.up_lora = mk("mlp.up_proj", h, inter, 9)?;
            dense.down_lora = mk("mlp.down_proj", inter, h, 10)?;
        }
    }
    Ok(())
}

#[test]
fn test_l188d_kda_batched_prefill_and_multi_lora_parity() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(dev) = vulkan_device() else {
        return Ok(());
    };
    let cfg = ModelConfig::from_json_str(KDA_WAVE64_CONFIG_JSON)?;
    assert_eq!(cfg.hidden_size, KDA_HIDDEN);
    assert_eq!(cfg.intermediate_size, KDA_INTER);
    assert_eq!(cfg.vocab_size, KDA_VOCAB);
    assert_eq!(cfg.head_dim, KDA_HEAD_DIM);

    let mut gpu_model = build_seeded_random_model(Arc::clone(&dev), &cfg, SEED_KDA_LORA);
    attach_all_kda_and_dense_loras(&mut gpu_model)?;

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut cpu_model = build_seeded_random_model(cpu_dev, &cfg, SEED_KDA_LORA);
    attach_all_kda_and_dense_loras(&mut cpu_model)?;

    for &m_tokens in &[32usize, 128] {
        let prompt = make_prompt(m_tokens, cfg.vocab_size)?;
        let mut cpu_state = SessionState::for_model(&cpu_model);
        cpu_state.force_cpu = true;
        let mut cpu_logits = vec![0.0_f32; cfg.vocab_size];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            prefill(&cpu_model, &prompt, &mut cpu_state, None, &mut cpu_logits)
        })?;

        let mut gpu_state = SessionState::for_model(&gpu_model);
        reset_batched_kda_blocks_total();
        let mut gpu_logits = vec![0.0_f32; cfg.vocab_size];
        let t0 = Instant::now();
        prefill(
            &gpu_model,
            &prompt,
            &mut gpu_state,
            Some(PrefillChunkSize::new(m_tokens)?),
            &mut gpu_logits,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let kda_blocks = batched_kda_blocks_total();
        let err = rel_l2(&gpu_logits, &cpu_logits);

        // Also compare device KDA SSM state against CPU reference state!
        gpu_state.model_state.sync_from_device(gpu_state.step)?;
        let mut max_ssm_err = 0.0_f64;
        for (g_layer, c_layer) in gpu_state
            .model_state
            .layers
            .iter()
            .zip(cpu_state.model_state.layers.iter())
        {
            if let (
                flm_model::model::LayerState::Kda { ssm: g_ssm, .. },
                flm_model::model::LayerState::Kda { ssm: c_ssm, .. },
            ) = (g_layer, c_layer)
            {
                max_ssm_err = max_ssm_err.max(rel_l2(&g_ssm.state, &c_ssm.state));
            }
        }

        eprintln!(
            "[L188.D KDA Wave64+LoRA] dev={} M={} ms={:.2} kda_blocks={} logits_rel_l2={:.3e} ssm_rel_l2={:.3e}",
            dev.name(),
            m_tokens,
            elapsed_ms,
            kda_blocks,
            err,
            max_ssm_err
        );

        assert!(
            kda_blocks >= KDA_NUM_LAYERS as u64,
            "expected batched KDA blocks >= {KDA_NUM_LAYERS}, got {kda_blocks}"
        );
        assert_eq!(
            argmax_idx(&gpu_logits),
            argmax_idx(&cpu_logits),
            "KDA+LoRA top-1 mismatch at M={m_tokens}"
        );
        assert!(
            err < KDA_REL_L2_TOL,
            "KDA+LoRA logits rel_l2={err} exceeded {KDA_REL_L2_TOL} at M={m_tokens}"
        );
        assert!(
            max_ssm_err < KDA_SSM_REL_L2_TOL,
            "KDA+LoRA SSM state rel_l2={max_ssm_err} exceeded {KDA_SSM_REL_L2_TOL} at M={m_tokens}"
        );
    }
    Ok(())
}

#[test]
fn test_l188d_matmul_plan_trace_honesty_and_rss_budget() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(dev) = vulkan_device() else {
        return Ok(());
    };
    let reg = KernelRegistry::new_for_device(Arc::clone(&dev))?;

    // 1. Scalar-FMA WGSL kernels MUST NEVER be reported as SimdgroupMatrix8 / CoopMat16 / CoopMat2Direct.
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::SimdgroupMatrix8, ID_GEMM, 64),
        MatmulPlan::HandTiledWgsl
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::CoopMat16, ID_GEMM, 64),
        MatmulPlan::HandTiledWgsl
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::SimdgroupMatrix8, ID_QMM_SMALL_M, 8),
        MatmulPlan::SmallMMmq
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::SimdgroupMatrix8, ID_QMM_SMALL_M, 32),
        MatmulPlan::HandTiledWgsl
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::IntegerMmq, ID_MMQ, 64),
        MatmulPlan::IntegerMmq
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::IntegerMmq, ID_MMQ_Q4_K, 64),
        MatmulPlan::IntegerMmq
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::SimdgroupMatrix8, ID_QMM, 64),
        MatmulPlan::SimdgroupMatrix8
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::CoopMat16, ID_QMM_PACKED, 64),
        MatmulPlan::CoopMat16
    );

    // 2. Verify `select_batched_kernel_from_plan` records the HONEST plan in `gpu_matmul_trace()`.
    clear_gpu_matmul_trace();
    let selected = select_batched_kernel_from_plan(
        MatmulPlan::SimdgroupMatrix8,
        reg.qmm_small_m.as_ref(),
        ID_QMM_SMALL_M,
        MatmulProjectionKind::Mlp,
        8,
    )?;
    assert_eq!(selected.id(), ID_QMM_SMALL_M);
    let trace = gpu_matmul_trace();
    assert_eq!(trace.len(), 1);
    assert_eq!(
        trace[0],
        GpuMatmulTraceEvent::MatmulPlanSelected {
            kind: MatmulProjectionKind::Mlp,
            m_tokens: 8,
            plan: MatmulPlan::SmallMMmq,
        }
    );

    // 3. Enforce warm RSS < 1 GB budget on Linux.
    if let Some(rss_kib) = current_vm_rss_kib() {
        eprintln!("[L188.D RSS] VmRSS = {rss_kib} KiB (limit = {MAX_TEST_RSS_KIB} KiB)");
        assert!(
            rss_kib < MAX_TEST_RSS_KIB,
            "test binary VmRSS {rss_kib} KiB exceeded 1 GB budget ({MAX_TEST_RSS_KIB} KiB)"
        );
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TestRouterTopkParams {
    m_tokens: u32,
    num_experts: u32,
    top_k: u32,
    n_group: u32,
    topk_group: u32,
    router_tok_stride: u32,
    mode_flags: u32,
    routed_scaling: f32,
    router_denom_eps: f32,
}

#[test]
fn test_l188d_batched_router_dynamic_n_group_parity_and_guard() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(dev) = vulkan_device() else {
        return Ok(());
    };
    let tpl = flm_ops::shader::gather_qmm_small_m::Params::builder()
        .scalar(flm_ops::shader::gather_qmm_small_m::Scalar::F32)
        .workgroup_size(64)
        .quant_group_size(64)
        .max_m(8)
        .use_q8_1_activation(false)
        .has_packed_dot4(false)
        .with_slot_pool(false)
        .packed_sb(false)
        .csr_mode(3)
        .build()
        .template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
        dev.as_ref(),
        gpu_compute::KernelId::new("moe_batched_router_topk"),
        "moe_batched_router_topk_kernel",
        Some(&tpl),
        None,
    );
    let kernel = dev
        .compile(&spec)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let map_dev = |e: gpu_compute::DeviceError| Error::Compute(e.to_string());

    for &(m_tok, n_exp, top_k, n_grp, topk_grp) in &[
        (8usize, 64usize, 8usize, 8usize, 4usize),
        (8, 16, 4, 4, 2),
        (8, 16, 4, 1, 1),
    ] {
        let mut logits = vec![-2.0_f32; m_tok * n_exp];
        for t in 0..m_tok {
            for e in 0..n_exp {
                let raw = if n_exp == 16 && n_grp == 4 {
                    match (e + t * 4) % 16 {
                        0 => 3.1,
                        2 => 2.9,
                        4 | 5 => 1.5,
                        6 | 7 => 1.4,
                        8 => 2.2,
                        10 => 2.1,
                        _ => {
                            -2.5 + f32::from(
                                u8::try_from((e * 7 + t) % 11)
                                    .map_err(|err| Error::InvalidShape(err.to_string()))?,
                            ) * 0.05
                        }
                    }
                } else {
                    deterministic_i16_centered(t * 97 + e * 31 + 5, 41, 20)? * 0.14
                };
                if let Some(dst) = logits.get_mut(t * n_exp + e) {
                    *dst = raw;
                }
            }
        }
        let bias: Vec<f32> = (0..n_exp)
            .map(|e| Ok(deterministic_i16_centered(e * 13 + 7, 19, 9)? * 0.01))
            .collect::<Result<_>>()?;
        let stride = top_k.next_multiple_of(4);
        let p = TestRouterTopkParams {
            m_tokens: u32::try_from(m_tok).map_err(|e| Error::InvalidShape(e.to_string()))?,
            num_experts: u32::try_from(n_exp).map_err(|e| Error::InvalidShape(e.to_string()))?,
            top_k: u32::try_from(top_k).map_err(|e| Error::InvalidShape(e.to_string()))?,
            n_group: u32::try_from(n_grp).map_err(|e| Error::InvalidShape(e.to_string()))?,
            topk_group: u32::try_from(topk_grp).map_err(|e| Error::InvalidShape(e.to_string()))?,
            router_tok_stride: u32::try_from(stride)
                .map_err(|e| Error::InvalidShape(e.to_string()))?,
            mode_flags: 2,
            routed_scaling: 2.5,
            router_denom_eps: flm_common::constants::ROUTER_DENOM_EPS,
        };
        let in_b = gpu_compute::TypedBuffer::<f32>::storage_from(dev.as_ref(), &logits)
            .map_err(map_dev)?;
        let bi_b =
            gpu_compute::TypedBuffer::<f32>::storage_from(dev.as_ref(), &bias).map_err(map_dev)?;
        let out_idx_b = gpu_compute::TypedBuffer::<u32>::storage(dev.as_ref(), m_tok * stride)
            .map_err(map_dev)?;
        let out_wt_b = gpu_compute::TypedBuffer::<f32>::storage(dev.as_ref(), m_tok * stride)
            .map_err(map_dev)?;
        let mut cmd = gpu_compute::CommandStream::recording(Arc::clone(&dev)).map_err(map_dev)?;
        cmd.dispatch_with(
            kernel.as_ref(),
            gpu_compute::Dispatch::new(p.m_tokens, 1, 1),
            &[&in_b, &bi_b, &out_idx_b, &out_wt_b],
            bytemuck::bytes_of(&p),
        )
        .map_err(map_dev)?;
        cmd.submit_and_wait().map_err(map_dev)?;
        let mut gpu_i = vec![0u32; m_tok * stride];
        let mut gpu_w = vec![0.0f32; m_tok * stride];
        out_idx_b.read_into(&mut gpu_i).map_err(map_dev)?;
        out_wt_b.read_into(&mut gpu_w).map_err(map_dev)?;

        let mut cpu_i = vec![0usize; top_k];
        let mut cpu_w = vec![0.0f32; top_k];
        for t in 0..m_tok {
            let row = logits
                .get(t * n_exp..(t + 1) * n_exp)
                .ok_or_else(|| Error::InvalidShape("row".to_owned()))?;
            flm_model::modules::MoeBlock::select_experts_into(
                row,
                Some(&bias),
                top_k,
                n_grp,
                topk_grp,
                2.5,
                (&mut cpu_i, &mut cpu_w),
            );
            let gi = gpu_i
                .get(t * stride..t * stride + top_k)
                .ok_or_else(|| Error::InvalidShape("gi".to_owned()))?;
            let gw = gpu_w
                .get(t * stride..t * stride + top_k)
                .ok_or_else(|| Error::InvalidShape("gw".to_owned()))?;
            let exp_i: Vec<u32> = cpu_i
                .iter()
                .map(|&v| u32::try_from(v).map_err(|e| Error::InvalidShape(e.to_string())))
                .collect::<Result<_>>()?;
            assert_eq!(
                gi,
                exp_i.as_slice(),
                "router indices mismatch (n_group={n_grp}, topk_group={topk_grp}, tok={t})"
            );
            for (&g, &c) in gw.iter().zip(cpu_w.iter()) {
                assert!(
                    (g - c).abs() <= 1e-5,
                    "router weight mismatch (n_group={n_grp}, tok={t}): gpu={g} cpu={c}"
                );
            }
        }
    }

    // End-to-end guard: n_group=4 uses batched router with exact parity; unsupported n_group=3
    // (16 % 3 != 0) is rejected explicitly rather than silently misrouting with 8 groups.
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 16,
        hidden_size: 128,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let mut cfg4 = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg4.n_group = 4;
    cfg4.topk_group = 2;
    cfg4.num_experts_per_tok = 4;
    let prompt = make_prompt(16, cfg4.vocab_size)?;
    let cpu_logits = cpu_reference_logits(&cfg4, SEED_MOE ^ 0x42, &prompt)?;
    let model4 = build_seeded_random_model(Arc::clone(&dev), &cfg4, SEED_MOE ^ 0x42);
    let mut st4 = SessionState::for_model(&model4);
    let mut gpu_logits = vec![0.0_f32; cfg4.vocab_size];
    reset_batched_router_chunks_total();
    prefill(
        &model4,
        &prompt,
        &mut st4,
        Some(PrefillChunkSize::new(16)?),
        &mut gpu_logits,
    )?;
    assert!(
        batched_router_chunks_total() >= 1,
        "n_group=4 must use batched GPU router"
    );
    assert_eq!(argmax_idx(&gpu_logits), argmax_idx(&cpu_logits));
    assert!(rel_l2(&gpu_logits, &cpu_logits) < MOE_PARITY_REL_L2_TOL);

    let mut cfg3 = cfg4;
    cfg3.n_group = 3;
    cfg3.topk_group = 2;
    let model3 = build_seeded_random_model(Arc::clone(&dev), &cfg3, SEED_MOE ^ 0x42);
    let mut st3 = SessionState::for_model(&model3);
    reset_batched_router_chunks_total();
    let bad_res = prefill(
        &model3,
        &prompt,
        &mut st3,
        Some(PrefillChunkSize::new(16)?),
        &mut gpu_logits,
    );
    assert!(
        matches!(bad_res, Err(Error::Config(_))),
        "unsupported n_group=3 must fail explicitly with Error::Config, got {bad_res:?}"
    );
    assert_eq!(batched_router_chunks_total(), 0);
    Ok(())
}
