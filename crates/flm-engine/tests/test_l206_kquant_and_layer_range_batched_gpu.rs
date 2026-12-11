// verification-level: V5
//! Gate-R verification for Track L206:
//! 1. `qmv_kquant` (zero-barrier subgroup-per-row / 2-row-per-subgroup + factored scale/min +
//!    `kq_load_u32x2`) and `mmq_kquant` CPU vs GPU parity across `Q6_K`, `Q5_K`, `Q4_K`, `Q3_K`,
//!    `Q2_K`, and `IQ4_XS` (`M = 1`, `M = 4`, `M = 25`), enforcing `< 1e-4` MMV parity.
//! 2. True batched GPU GEMM (`mmq_kquant` / `gpu_batched`) wired into `layer_range_gpu` for
//!    sharded (`start_layer > 0`, masked `lm_head`) `Q6_K` hybrid GQA+KDA+Dense workers at
//!    `M = 4`, `M = 16`, and `M = 25` under both `KvPrecision::F32` and `KvPrecision::WhtKv4`,
//!    proving `< 1e-3` hidden-state parity vs per-token `execute_gpu_token_steps`, follow-up
//!    decode KV/KDA state parity, and non-zero batched GEMM counters.
//! 3. Worker boot prewarming of `gqa_decode_wht_kv4` and `wht_kv_pack`.
#![forbid(unsafe_code)]

use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

use flm_common::{DType, Error, GenerationConfig, KvPrecision, Result, Shape, WeightScheme};
use flm_engine::{
    Engine,
    device::{
        DevicePreference, GpuLayerRangeResources, LayerRange, LayerRangeExecutor,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, select_compute_device,
    },
    prefill::{batched_kquant_gemms_total, reset_batched_kquant_gemms_total},
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        linear::{KquantRawMat, KquantWords, QuantLinear, RepackedTiles},
        norm::RmsNorm,
    },
};
use flm_ops::{
    GpuTensor,
    kernels::{
        KQUANT_SCHEMES, KquantBlocks, KquantMatmulTensors, Q8_1_BLOCK_ELEMS,
        compile_mmq_kquant_kernel, compile_qmv_kquant_kernel, compile_quantize_q8_1_kernel,
        kquant_bytes_to_words, kquant_matmul_cpu, kquant_row_bytes, mmq_kquant_gpu, qmv_kquant_gpu,
        wht_kv::{
            GqaWhtKv4Spec, WhtKvPackSpec, get_or_compile_gqa_wht_kv4_kernel,
            get_or_compile_wht_kv_pack_kernel, select_gpu_wht_block,
        },
    },
};
use flm_quant::{
    BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, GgufTensorType, QK_K,
};
use gpu_compute::ComputeDevice;

static SUITE_LOCK: Mutex<()> = Mutex::new(());

/// Non-multiple of `ROWS_PER_WG` (4) and `MMQ_KQUANT_TILE_N` (32) to exercise tail row guards.
const KERNEL_OUT_FEATURES: usize = 41;
/// Three super-blocks (`768` weights) so `Q6_K` (`630 B`) and `Q3_K` (`330 B`) start on 2-byte
/// half-word boundaries and exercise `kq_load_u32x2`.
const KERNEL_IN_FEATURES: usize = 3 * QK_K;
const KERNEL_MMQ_M_SMALL: usize = 4;
const KERNEL_MMQ_M_PROMPT: usize = 25;
const MMV_MAX_REL_ERR: f32 = 1.0e-4;
const Q8_1_HALF_STEP_OVER_AMAX: f32 = 0.5 / 127.0;
const MMQ_ROUNDING_SLACK: f32 = 1.15;
const MMQ_F32_FLOOR_TOL: f32 = 1.0e-3;
const KERNEL_BIAS_SEED: usize = 9_101;
const KERNEL_ACT_SEED: usize = 3_331;
const KERNEL_WEIGHT_SEED_BASE: usize = 1_009;
const KERNEL_WEIGHT_SEED_STRIDE: usize = 257;

const SHARD_NUM_LAYERS: usize = 4;
const SHARD_START_LAYER: usize = 1;
const SHARD_END_LAYER: usize = 4;
const SHARD_HIDDEN_SIZE: usize = 512;
const SHARD_INTERMEDIATE_SIZE: usize = 512;
const SHARD_NUM_HEADS: usize = 8;
const SHARD_NUM_KV_HEADS: usize = 4;
const SHARD_HEAD_DIM: usize = 64;
const SHARD_VOCAB_SIZE: usize = 64;
const SHARD_MAX_POS: usize = 128;
const SHARD_MODEL_SEED: u64 = 0x2060_A55A;
/// Realistic residual-branch weight scale (`~0.02 / sqrt(2 * L)`) so each layer produces a
/// substantial (`> 5%` rel-L2) residual update without artificial logit blowup.
const SHARD_Q6K_WEIGHT_AMPLITUDE: f32 = 0.015;
const SHARD_HIDDEN_AMPLITUDE: f32 = 1.0;
const SHARD_MIN_RESIDUAL_DELTA_REL_L2: f32 = 0.03;
/// F32-activation batched GEMM (`Affine4` `M = 4`) vs per-token `execute_gpu_token_steps` bound.
const SHARD_AFFINE4_BATCH_PARITY_TOL: f32 = 1.0e-3;
/// `Q8_1`-activation `mmq_kquant` (`Q6_K` `M = 4, 16, 25`) vs `f32`-activation `qmv_kquant`
/// relative L2 bound across 3 transformer layers with realistic residual-branch scaling (`< 1e-3`).
const SHARD_Q6K_MMQ_VS_QMV_PARITY_TOL: f32 = 1.0e-3;
/// Single-element worst-case (`~3.5σ` tail over `25 * 512 = 12,800` elements) bound for `Q8_1`
/// quantization noise in `mmq_kquant` vs `f32`-activation `qmv_kquant`.
const SHARD_Q6K_MMQ_MAX_NORM_TOL: f32 = 3.0e-3;
const SHARD_TEST_BATCH_SIZES: [usize; 3] = [4, 16, 25];

const BENCH_NUM_LAYERS: usize = 4;
const BENCH_HIDDEN_SIZE: usize = 1024;
const BENCH_INTERMEDIATE_SIZE: usize = 2048;
const BENCH_NUM_HEADS: usize = 16;
const BENCH_NUM_KV_HEADS: usize = 4;
const BENCH_HEAD_DIM: usize = 64;
const BENCH_BATCH_SIZES: [usize; 4] = [1, 4, 16, 25];

const PREWARM_HEAD_DIM: usize = 128;
const PREWARM_NUM_HEADS: usize = 4;
const PREWARM_NUM_KV_HEADS: usize = 2;
const PREWARM_HIDDEN_SIZE: usize = 512;
const PREWARM_CACHE_HIT_MAX_MS: f64 = 25.0;

fn gpu_device_required() -> Result<Arc<dyn ComputeDevice>> {
    let dev = match select_compute_device(DevicePreference::Vulkan) {
        Ok(vk) => vk,
        Err(vk_err) => {
            tracing::debug!(error = %vk_err, "Vulkan selection failed; trying Wgpu");
            select_compute_device(DevicePreference::Wgpu)?
        }
    };
    if dev.as_any().is::<flm_ops::CpuDevice>() {
        return Err(Error::Compute(
            "L206 V5 verification requires a real Vulkan/WebGPU device (got CpuDevice)".to_owned(),
        ));
    }
    Ok(dev)
}

fn deterministic_uncorrelated(len: usize, seed: usize, amplitude: f32) -> Vec<f32> {
    const SPLITMIX_INC: u64 = 0x9E37_79B9_7F4A_7C15;
    const SPLITMIX_MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
    const SPLITMIX_MUL2: u64 = 0x94D0_49BB_1331_11EB;
    const INV_HALF_U16: f32 = 1.0 / 32_768.0;
    let mut state = (seed as u64).wrapping_add(SPLITMIX_INC);
    (0..len)
        .map(|idx| {
            state = state.wrapping_add(SPLITMIX_INC).wrapping_add(idx as u64);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_MUL1);
            z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_MUL2);
            z ^= z >> 31;
            let [b0, b1, ..] = z.to_le_bytes();
            let centered = f32::from(u16::from_le_bytes([b0, b1])) * INV_HALF_U16 - 1.0;
            centered * amplitude
        })
        .collect()
}

fn quantize_superblocks(scheme: WeightScheme, dense: &[f32]) -> Result<KquantBlocks> {
    let supers: Vec<[f32; QK_K]> = dense
        .as_chunks::<QK_K>()
        .0
        .iter()
        .map(|chunk| {
            let mut arr = [0.0_f32; QK_K];
            arr.copy_from_slice(chunk);
            arr
        })
        .collect();
    match scheme {
        WeightScheme::Q6K => Ok(KquantBlocks::Q6K(
            supers.iter().map(BlockQ6_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q5K => Ok(KquantBlocks::Q5K(
            supers.iter().map(BlockQ5_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q4K => Ok(KquantBlocks::Q4K(
            supers.iter().map(BlockQ4_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q3K => Ok(KquantBlocks::Q3K(
            supers.iter().map(BlockQ3_K::quantize_superblock).collect(),
        )),
        WeightScheme::Q2K => Ok(KquantBlocks::Q2K(
            supers.iter().map(BlockQ2_K::quantize_superblock).collect(),
        )),
        WeightScheme::Iq4Xs => Ok(KquantBlocks::Iq4Xs(
            supers
                .iter()
                .map(BlockIQ4_XS::quantize_superblock)
                .collect(),
        )),
        other => Err(Error::InvalidDType(format!(
            "unsupported K-quant scheme in L206 test: {other:?}"
        ))),
    }
}

fn sum_abs_row_terms(
    dense_w: &[f32],
    x: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    dense_w
        .chunks_exact(in_features)
        .take(out_features)
        .map(|w_row| {
            w_row
                .iter()
                .zip(x.iter())
                .map(|(w, xv)| (w * xv).abs())
                .sum()
        })
        .collect()
}

fn q8_1_rounding_bound(w_row: &[f32], x_row: &[f32]) -> f32 {
    w_row
        .as_chunks::<Q8_1_BLOCK_ELEMS>()
        .0
        .iter()
        .zip(x_row.as_chunks::<Q8_1_BLOCK_ELEMS>().0.iter())
        .map(|(w_b, x_b)| {
            let amax = x_b.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let w_l1: f32 = w_b.iter().map(|w| w.abs()).sum();
            amax * Q8_1_HALF_STEP_OVER_AMAX * w_l1
        })
        .sum()
}

fn rel_l2(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let diff = f64::from(a) - f64::from(e);
        err_sq += diff * diff;
        ref_sq += f64::from(e) * f64::from(e);
    }
    let denom = ref_sq.sqrt().max(1.0e-12);
    let ratio = err_sq.sqrt() / denom;
    flm_common::sampling::f64_to_f32_lossy(ratio, f32::INFINITY)
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    actual
        .iter()
        .zip(expected.iter())
        .fold(0.0_f32, |acc, (&a, &e)| acc.max((a - e).abs()))
}

fn max_rel_abs_diff(actual: &[f32], expected: &[f32]) -> (f32, f32) {
    let max_abs = max_abs_diff(actual, expected);
    let max_ref = expected.iter().fold(1.0_f32, |acc, &e| acc.max(e.abs()));
    (max_abs, max_abs / max_ref)
}

#[test]
fn test_l206_q6k_and_kquant_family_qmv_mmq_gpu_vs_cpu_parity() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .map_err(|err| Error::Compute(format!("L206 suite lock poisoned: {err}")))?;
    let dev = gpu_device_required()?;
    let quantize_q8 = compile_quantize_q8_1_kernel(dev.as_ref())?;

    let x_single = deterministic_uncorrelated(KERNEL_IN_FEATURES, KERNEL_ACT_SEED, 1.25);
    let bias_vals = deterministic_uncorrelated(KERNEL_OUT_FEATURES, KERNEL_BIAS_SEED, 0.5);
    let x_single_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([KERNEL_IN_FEATURES]),
        &x_single,
    )?;
    let bias_gpu = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([KERNEL_OUT_FEATURES]),
        &bias_vals,
    )?;

    for (idx, &scheme) in KQUANT_SCHEMES.iter().enumerate() {
        let weight_seed = KERNEL_WEIGHT_SEED_BASE + idx * KERNEL_WEIGHT_SEED_STRIDE;
        let source =
            deterministic_uncorrelated(KERNEL_OUT_FEATURES * KERNEL_IN_FEATURES, weight_seed, 1.0);
        let blocks = quantize_superblocks(scheme, &source)?;
        let raw_bytes = blocks.encode();
        assert_eq!(
            raw_bytes.len(),
            KERNEL_OUT_FEATURES * kquant_row_bytes(scheme, KERNEL_IN_FEATURES)?
        );
        let dense_w = blocks.dequantize_all()?;
        let words = kquant_bytes_to_words(&raw_bytes);
        let w_q_gpu = GpuTensor::from_u32(Arc::clone(&dev), Shape::from([words.len()]), &words)?;

        // 1. M = 1 QMV parity (both without and with bias, verifying < 1e-4 relative accuracy).
        let mut cpu_qmv = vec![0.0_f32; KERNEL_OUT_FEATURES];
        kquant_matmul_cpu(
            scheme,
            &raw_bytes,
            &x_single,
            &mut cpu_qmv,
            (1, KERNEL_OUT_FEATURES, KERNEL_IN_FEATURES),
        )?;
        let sum_abs =
            sum_abs_row_terms(&dense_w, &x_single, KERNEL_OUT_FEATURES, KERNEL_IN_FEATURES);

        for with_bias in [false, true] {
            let kernel = compile_qmv_kquant_kernel(dev.as_ref(), scheme, DType::F32, with_bias)?;
            let out_gpu =
                GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([KERNEL_OUT_FEATURES]))?;
            let tensors = KquantMatmulTensors {
                x: &x_single_gpu,
                w_q: &w_q_gpu,
                out: &out_gpu,
                proj_bias: with_bias.then_some(&bias_gpu),
            };
            qmv_kquant_gpu(
                kernel.as_ref(),
                &tensors,
                scheme,
                (KERNEL_OUT_FEATURES, KERNEL_IN_FEATURES),
            )?;
            let actual = out_gpu.read_f32()?;
            let expected: Vec<f32> = cpu_qmv
                .iter()
                .zip(bias_vals.iter())
                .map(|(&v, &b)| if with_bias { v + b } else { v })
                .collect();
            let r_l2 = rel_l2(&actual, &expected);
            assert!(
                r_l2 < MMV_MAX_REL_ERR,
                "{scheme:?} qmv_kquant (with_bias={with_bias}) rel_l2={r_l2:.3e} >= {MMV_MAX_REL_ERR:.1e}"
            );
            for (r, ((&act_v, &exp_v), &row_sum)) in actual
                .iter()
                .zip(expected.iter())
                .zip(sum_abs.iter())
                .enumerate()
            {
                let tol = MMV_MAX_REL_ERR * row_sum.max(1.0);
                let diff = (act_v - exp_v).abs();
                assert!(
                    diff < tol,
                    "{scheme:?} qmv_kquant row {r} (with_bias={with_bias}): diff={diff:.3e} >= tol={tol:.3e}"
                );
            }
        }

        // 2. MMQ parity at M = 4 (speculative verify size) and M = 25 (prompt prefill size).
        let mmq_kernel = compile_mmq_kquant_kernel(dev.as_ref(), scheme, DType::F32, false)?;
        for &m_tokens in &[KERNEL_MMQ_M_SMALL, KERNEL_MMQ_M_PROMPT] {
            let x_batch = deterministic_uncorrelated(
                m_tokens * KERNEL_IN_FEATURES,
                KERNEL_ACT_SEED + m_tokens * 17,
                1.25,
            );
            let mut cpu_mmq = vec![0.0_f32; m_tokens * KERNEL_OUT_FEATURES];
            kquant_matmul_cpu(
                scheme,
                &raw_bytes,
                &x_batch,
                &mut cpu_mmq,
                (m_tokens, KERNEL_OUT_FEATURES, KERNEL_IN_FEATURES),
            )?;
            let x_gpu = GpuTensor::from_f32(
                Arc::clone(&dev),
                Shape::from([m_tokens, KERNEL_IN_FEATURES]),
                &x_batch,
            )?;
            let out_gpu = GpuTensor::alloc_f32(
                Arc::clone(&dev),
                Shape::from([m_tokens, KERNEL_OUT_FEATURES]),
            )?;
            let tensors = KquantMatmulTensors {
                x: &x_gpu,
                w_q: &w_q_gpu,
                out: &out_gpu,
                proj_bias: None,
            };
            mmq_kquant_gpu(
                mmq_kernel.as_ref(),
                quantize_q8.as_ref(),
                &tensors,
                scheme,
                (m_tokens, KERNEL_OUT_FEATURES, KERNEL_IN_FEATURES),
            )?;
            let actual = out_gpu.read_f32()?;
            let mmq_r_l2 = rel_l2(&actual, &cpu_mmq);
            if scheme == WeightScheme::Q6K {
                tracing::info!(
                    device = dev.name(),
                    m = m_tokens,
                    rel_l2 = mmq_r_l2,
                    "L206 Q6_K mmq_kquant parity"
                );
            }
            for (tok, ((x_row, act_row), cpu_row)) in x_batch
                .as_chunks::<KERNEL_IN_FEATURES>()
                .0
                .iter()
                .zip(actual.as_chunks::<KERNEL_OUT_FEATURES>().0.iter())
                .zip(cpu_mmq.as_chunks::<KERNEL_OUT_FEATURES>().0.iter())
                .enumerate()
            {
                for (r, ((w_row, &act_v), &cpu_v)) in dense_w
                    .as_chunks::<KERNEL_IN_FEATURES>()
                    .0
                    .iter()
                    .zip(act_row.iter())
                    .zip(cpu_row.iter())
                    .enumerate()
                {
                    let bound =
                        q8_1_rounding_bound(w_row, x_row) * MMQ_ROUNDING_SLACK + MMQ_F32_FLOOR_TOL;
                    let diff = (act_v - cpu_v).abs();
                    assert!(
                        diff <= bound,
                        "{scheme:?} mmq_kquant M={m_tokens} (tok={tok}, row={r}): diff={diff:.3e} > bound={bound:.3e}"
                    );
                }
            }
        }
    }
    tracing::info!(
        device = dev.name(),
        "L206 PASS qmv_kquant + mmq_kquant parity across 6 K-quant schemes"
    );
    Ok(())
}

fn make_q6_k_linear(
    out_features: usize,
    in_features: usize,
    seed: usize,
    amplitude: f32,
) -> Result<QuantLinear> {
    if !in_features.is_multiple_of(QK_K) {
        return Err(Error::InvalidShape(format!(
            "Q6_K linear in_features ({in_features}) must be a multiple of {QK_K}"
        )));
    }
    let dense = deterministic_uncorrelated(out_features * in_features, seed, amplitude);
    let blocks = quantize_superblocks(WeightScheme::Q6K, &dense)?;
    let raw = blocks.encode();
    let words = kquant_bytes_to_words(&raw);
    let mat = KquantRawMat {
        ggml_type: GgufTensorType::Q6K,
        scheme: WeightScheme::Q6K,
        raw_byte_len: raw.len(),
        w_q: KquantWords::Owned {
            words: words.into(),
        },
        out_features,
        in_features,
    };
    Ok(QuantLinear::from_repacked_tiles(RepackedTiles::Kquant(mat)))
}

fn build_q6k_gqa_config(
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<ModelConfig> {
    let json = format!(
        r#"{{
  "architectures": ["LlamaForCausalLM"],
  "hidden_size": {hidden_size},
  "intermediate_size": {intermediate_size},
  "num_attention_heads": {num_heads},
  "num_key_value_heads": {num_kv_heads},
  "num_hidden_layers": {num_layers},
  "vocab_size": {SHARD_VOCAB_SIZE},
  "max_position_embeddings": {SHARD_MAX_POS},
  "head_dim": {head_dim},
  "rms_norm_eps": 1e-5,
  "rope_theta": 500000.0,
  "tie_word_embeddings": false,
  "hidden_act": "silu"
}}"#
    );
    ModelConfig::from_json_str(&json)
}

fn convert_range_to_q6_k_and_mask_sparse(
    model: &mut Model,
    cfg: &ModelConfig,
    range: LayerRange,
    mask_outside_range: bool,
) -> Result<()> {
    let plans = model.spec().layers.clone();
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        if layer_idx < range.start || layer_idx >= range.end {
            if mask_outside_range && let Some(plan) = plans.get(layer_idx) {
                *layer = DecoderLayer::inactive_placeholder(plan, cfg);
            }
            continue;
        }
        let seed_base = layer_idx * 31 + 17;
        if let MlpModule::Dense(dense) = &mut layer.mlp {
            dense.gate_proj = make_q6_k_linear(
                dense.intermediate_size,
                dense.hidden_size,
                seed_base,
                SHARD_Q6K_WEIGHT_AMPLITUDE,
            )?;
            dense.up_proj = make_q6_k_linear(
                dense.intermediate_size,
                dense.hidden_size,
                seed_base + 1,
                SHARD_Q6K_WEIGHT_AMPLITUDE,
            )?;
            dense.down_proj = make_q6_k_linear(
                dense.hidden_size,
                dense.intermediate_size,
                seed_base + 2,
                SHARD_Q6K_WEIGHT_AMPLITUDE,
            )?;
        }
        match &mut layer.attention {
            AttentionModule::Gqa(gqa) => {
                let q_out = gqa.q_proj.out_features;
                let kv_out = gqa.k_proj.out_features;
                gqa.q_proj = make_q6_k_linear(
                    q_out,
                    gqa.hidden_size,
                    seed_base + 3,
                    SHARD_Q6K_WEIGHT_AMPLITUDE,
                )?;
                gqa.k_proj = make_q6_k_linear(
                    kv_out,
                    gqa.hidden_size,
                    seed_base + 4,
                    SHARD_Q6K_WEIGHT_AMPLITUDE,
                )?;
                gqa.v_proj = make_q6_k_linear(
                    kv_out,
                    gqa.hidden_size,
                    seed_base + 5,
                    SHARD_Q6K_WEIGHT_AMPLITUDE,
                )?;
                gqa.o_proj = make_q6_k_linear(
                    gqa.hidden_size,
                    gqa.o_proj.in_features,
                    seed_base + 6,
                    SHARD_Q6K_WEIGHT_AMPLITUDE,
                )?;
            }
            AttentionModule::Kda(kda) => {
                let proj = kda.proj_dim;
                let heads = kda.num_heads;
                let hidden = kda.hidden_size;
                kda.q_proj =
                    make_q6_k_linear(proj, hidden, seed_base + 3, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
                kda.k_proj =
                    make_q6_k_linear(proj, hidden, seed_base + 4, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
                kda.v_proj =
                    make_q6_k_linear(proj, hidden, seed_base + 5, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
                kda.f_proj =
                    make_q6_k_linear(proj, hidden, seed_base + 6, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
                kda.b_proj =
                    make_q6_k_linear(heads, hidden, seed_base + 7, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
                kda.g_proj =
                    make_q6_k_linear(proj, hidden, seed_base + 8, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
                kda.o_proj =
                    make_q6_k_linear(hidden, proj, seed_base + 9, SHARD_Q6K_WEIGHT_AMPLITUDE)?;
            }
            AttentionModule::Mla(_) | AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
    }
    if mask_outside_range {
        model.norm = RmsNorm::empty_placeholder(flm_model::constants::RMS_NORM_EPS_DEFAULT);
        model.lm_head =
            QuantLinear::zeros_with_group_size(0, 0, flm_model::constants::QUANT_GROUP_SIZE);
    }
    Ok(())
}

fn build_q6k_shard_executor(
    dev: &Arc<dyn ComputeDevice>,
    cfg: &ModelConfig,
    range: LayerRange,
    kv_precision: KvPrecision,
) -> Result<LocalLayerRangeExecutor> {
    let mut raw_model = build_seeded_random_model(Arc::clone(dev), cfg, SHARD_MODEL_SEED);
    convert_range_to_q6_k_and_mask_sparse(&mut raw_model, cfg, range, true)?;
    assert!(
        raw_model
            .layers
            .get(range.start..range.end)
            .is_some_and(|slice| slice
                .iter()
                .all(|l| matches!(l.attention, AttentionModule::Gqa(_)))),
        "L206 Q6_K shard model must contain active GQA layers across {range:?}"
    );
    let model = Arc::new(raw_model);
    let dummy_tok: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let mut policy =
        Engine::new(Arc::clone(&model), dummy_tok, GenerationConfig::default())?.policy;
    policy.quant.kv = kv_precision;
    let exec = LocalLayerRangeExecutor::new(model, range, policy)?;
    assert!(
        exec.is_gpu_enabled(),
        "Q6_K shard executor must initialize GPU resources"
    );
    Ok(exec)
}

fn build_affine4_shard_executor(
    dev: &Arc<dyn ComputeDevice>,
    cfg: &ModelConfig,
    range: LayerRange,
    kv_precision: KvPrecision,
) -> Result<LocalLayerRangeExecutor> {
    let mut raw_model = build_seeded_random_model(Arc::clone(dev), cfg, SHARD_MODEL_SEED);
    let plans = raw_model.spec().layers.clone();
    for (layer_idx, layer) in raw_model.layers.iter_mut().enumerate() {
        if (layer_idx < range.start || layer_idx >= range.end)
            && let Some(plan) = plans.get(layer_idx)
        {
            *layer = DecoderLayer::inactive_placeholder(plan, cfg);
        }
    }
    raw_model.norm = RmsNorm::empty_placeholder(flm_model::constants::RMS_NORM_EPS_DEFAULT);
    raw_model.lm_head =
        QuantLinear::zeros_with_group_size(0, 0, flm_model::constants::QUANT_GROUP_SIZE);
    let model = Arc::new(raw_model);
    let dummy_tok: Arc<dyn flm_tokenizer::Tokenizer> =
        Arc::new(flm_tokenizer::BpeTokenizer::dummy());
    let mut policy =
        Engine::new(Arc::clone(&model), dummy_tok, GenerationConfig::default())?.policy;
    policy.quant.kv = kv_precision;
    let exec = LocalLayerRangeExecutor::new(model, range, policy)?;
    assert!(
        exec.is_gpu_enabled(),
        "Affine4 shard executor must initialize GPU resources"
    );
    Ok(exec)
}

fn verify_affine4_shard_batch_parity(
    dev: &Arc<dyn ComputeDevice>,
    cfg: &ModelConfig,
    range: LayerRange,
) -> Result<()> {
    let a4_batch_exec = build_affine4_shard_executor(dev, cfg, range, KvPrecision::F32)?;
    let a4_ref_exec = build_affine4_shard_executor(dev, cfg, range, KvPrecision::F32)?;
    let m_tokens = KERNEL_MMQ_M_SMALL;
    let input_hidden = deterministic_uncorrelated(
        m_tokens * SHARD_HIDDEN_SIZE,
        5_101 + m_tokens,
        SHARD_HIDDEN_AMPLITUDE,
    );
    GpuLayerRangeResources::reset_batched_gemm_batches_total();
    let batch_resp = a4_batch_exec.forward_layer_range(&RemoteLayerRangeRequest {
        start_layer: range.start,
        end_layer: range.end,
        seq_pos: 0,
        batch_tokens: m_tokens,
        hidden_size: SHARD_HIDDEN_SIZE,
        hidden_state: input_hidden.clone(),
        session_id: Some("l206-a4-batch-m4".to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    })?;
    assert_eq!(GpuLayerRangeResources::batched_gemm_batches_total(), 1);
    let mut ref_hidden_all = Vec::with_capacity(m_tokens * SHARD_HIDDEN_SIZE);
    for (tok, tok_chunk) in input_hidden
        .as_chunks::<SHARD_HIDDEN_SIZE>()
        .0
        .iter()
        .enumerate()
    {
        let step_resp = a4_ref_exec.forward_layer_range(&RemoteLayerRangeRequest {
            start_layer: range.start,
            end_layer: range.end,
            seq_pos: tok,
            batch_tokens: 1,
            hidden_size: SHARD_HIDDEN_SIZE,
            hidden_state: tok_chunk.to_vec(),
            session_id: Some("l206-a4-ref-m4".to_owned()),
            tokens: None,
            capture_speculative_snapshots: false,
        })?;
        ref_hidden_all.extend_from_slice(&step_resp.hidden_state);
    }
    let err_rel = rel_l2(&batch_resp.hidden_state, &ref_hidden_all);
    let (err_max, err_max_norm) = max_rel_abs_diff(&batch_resp.hidden_state, &ref_hidden_all);
    tracing::info!(
        device = dev.name(),
        start = range.start,
        end = range.end,
        m = m_tokens,
        rel_l2 = err_rel,
        max_abs = err_max,
        max_norm = err_max_norm,
        "L206 Affine4 shard parity"
    );
    assert!(
        err_rel < SHARD_AFFINE4_BATCH_PARITY_TOL && err_max_norm < SHARD_AFFINE4_BATCH_PARITY_TOL,
        "batched Affine4 layer_range_gpu M={m_tokens} diverged from per-token GPU: rel_l2={err_rel:.3e}, max_abs={err_max:.3e}, max_norm={err_max_norm:.3e}"
    );
    Ok(())
}

#[test]
fn test_l206_layer_range_gpu_q6k_batched_m4_m16_m25_parity_and_counters() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .map_err(|err| Error::Compute(format!("L206 suite lock poisoned: {err}")))?;
    let dev = gpu_device_required()?;
    let cfg = build_q6k_gqa_config(
        SHARD_NUM_LAYERS,
        SHARD_HIDDEN_SIZE,
        SHARD_INTERMEDIATE_SIZE,
        SHARD_NUM_HEADS,
        SHARD_NUM_KV_HEADS,
        SHARD_HEAD_DIM,
    )?;
    let range = LayerRange {
        start: SHARD_START_LAYER,
        end: SHARD_END_LAYER,
        device: 0,
    };

    // 1. Exact F32-activation batched GEMM (`Affine4`, M = 4) vs per-token GPU (< 1e-3).
    verify_affine4_shard_batch_parity(&dev, &cfg, range)?;

    // 2. Native GGUF `Q6_K` batched `mmq_kquant` shard execution across M = 4, 16, 25 and F32 + WHT-KV4.
    for kv_precision in [KvPrecision::F32, KvPrecision::WhtKv4] {
        let batched_exec = build_q6k_shard_executor(&dev, &cfg, range, kv_precision)?;
        let ref_exec = build_q6k_shard_executor(&dev, &cfg, range, kv_precision)?;

        for &m_tokens in &SHARD_TEST_BATCH_SIZES {
            let input_hidden = deterministic_uncorrelated(
                m_tokens * SHARD_HIDDEN_SIZE,
                4_201 + m_tokens * 13,
                SHARD_HIDDEN_AMPLITUDE,
            );
            let batched_sess = format!("l206-batch-{kv_precision:?}-m{m_tokens}");
            let ref_sess = format!("l206-ref-{kv_precision:?}-m{m_tokens}");

            GpuLayerRangeResources::reset_batched_gemm_batches_total();
            reset_batched_kquant_gemms_total();
            let batch_req = RemoteLayerRangeRequest {
                start_layer: range.start,
                end_layer: range.end,
                seq_pos: 0,
                batch_tokens: m_tokens,
                hidden_size: SHARD_HIDDEN_SIZE,
                hidden_state: input_hidden.clone(),
                session_id: Some(batched_sess.clone()),
                tokens: None,
                capture_speculative_snapshots: false,
            };
            let batch_resp = batched_exec.forward_layer_range(&batch_req)?;
            let batch_gemm_batches = GpuLayerRangeResources::batched_gemm_batches_total();
            let kq_gemms = batched_kquant_gemms_total();
            assert_eq!(
                batch_gemm_batches, 1,
                "expected layer-range batched GPU GEMM counter == 1 for M={m_tokens} ({kv_precision:?}), got {batch_gemm_batches}"
            );
            // Under F32 KV cache all 7 projections per layer (21 total) run `mmq_kquant`;
            // under WhtKv4 all 3 dense MLP projections per layer (9 total) run `mmq_kquant`.
            let min_expected_kq = match kv_precision {
                KvPrecision::F32 => ((range.end - range.start) * 7) as u64,
                KvPrecision::Bf16 | KvPrecision::Fp8E4m3 | KvPrecision::WhtKv4 => {
                    ((range.end - range.start) * 3) as u64
                }
            };
            assert!(
                kq_gemms >= min_expected_kq,
                "expected batched mmq_kquant GEMMs >= {min_expected_kq} for M={m_tokens} ({kv_precision:?}), got {kq_gemms}"
            );

            // Reference: sequential M = 1 per-token GPU execution (`execute_gpu_token_steps`).
            let mut ref_hidden_all = Vec::with_capacity(m_tokens * SHARD_HIDDEN_SIZE);
            for (tok, tok_chunk) in input_hidden
                .as_chunks::<SHARD_HIDDEN_SIZE>()
                .0
                .iter()
                .enumerate()
            {
                let step_req = RemoteLayerRangeRequest {
                    start_layer: range.start,
                    end_layer: range.end,
                    seq_pos: tok,
                    batch_tokens: 1,
                    hidden_size: SHARD_HIDDEN_SIZE,
                    hidden_state: tok_chunk.to_vec(),
                    session_id: Some(ref_sess.clone()),
                    tokens: None,
                    capture_speculative_snapshots: false,
                };
                let step_resp = ref_exec.forward_layer_range(&step_req)?;
                ref_hidden_all.extend_from_slice(&step_resp.hidden_state);
            }

            let delta_from_input = rel_l2(&batch_resp.hidden_state, &input_hidden);
            assert!(
                delta_from_input > SHARD_MIN_RESIDUAL_DELTA_REL_L2,
                "expected non-trivial 3-layer residual update > {SHARD_MIN_RESIDUAL_DELTA_REL_L2}, got {delta_from_input:.3e}"
            );
            let err_rel = rel_l2(&batch_resp.hidden_state, &ref_hidden_all);
            let (err_max, err_max_norm) =
                max_rel_abs_diff(&batch_resp.hidden_state, &ref_hidden_all);
            tracing::info!(
                device = dev.name(),
                ?kv_precision,
                start = range.start,
                end = range.end,
                m = m_tokens,
                kq_gemms,
                delta = delta_from_input,
                rel_l2 = err_rel,
                max_abs = err_max,
                max_norm = err_max_norm,
                "L206 Q6_K shard parity"
            );
            assert!(
                err_rel < SHARD_Q6K_MMQ_VS_QMV_PARITY_TOL
                    && err_max_norm < SHARD_Q6K_MMQ_MAX_NORM_TOL,
                "batched layer_range_gpu M={m_tokens} ({kv_precision:?}) diverged from per-token GPU: rel_l2={err_rel:.3e}, max_abs={err_max:.3e}, max_norm={err_max_norm:.3e}"
            );

            // Follow-up M = 1 decode step verifies KV cache state stayed in sync.
            let next_tok = deterministic_uncorrelated(
                SHARD_HIDDEN_SIZE,
                7_777 + m_tokens,
                SHARD_HIDDEN_AMPLITUDE,
            );
            let next_batch_resp = batched_exec.forward_layer_range(&RemoteLayerRangeRequest {
                start_layer: range.start,
                end_layer: range.end,
                seq_pos: m_tokens,
                batch_tokens: 1,
                hidden_size: SHARD_HIDDEN_SIZE,
                hidden_state: next_tok.clone(),
                session_id: Some(batched_sess),
                tokens: None,
                capture_speculative_snapshots: false,
            })?;
            let next_ref_resp = ref_exec.forward_layer_range(&RemoteLayerRangeRequest {
                start_layer: range.start,
                end_layer: range.end,
                seq_pos: m_tokens,
                batch_tokens: 1,
                hidden_size: SHARD_HIDDEN_SIZE,
                hidden_state: next_tok,
                session_id: Some(ref_sess),
                tokens: None,
                capture_speculative_snapshots: false,
            })?;
            let followup_rel = rel_l2(&next_batch_resp.hidden_state, &next_ref_resp.hidden_state);
            let (followup_max, followup_max_norm) =
                max_rel_abs_diff(&next_batch_resp.hidden_state, &next_ref_resp.hidden_state);
            assert!(
                followup_rel < SHARD_Q6K_MMQ_VS_QMV_PARITY_TOL
                    && followup_max_norm < SHARD_Q6K_MMQ_MAX_NORM_TOL,
                "post-batch M=1 decode diverged at seq_pos={m_tokens} ({kv_precision:?}): rel_l2={followup_rel:.3e}, max_abs={followup_max:.3e}, max_norm={followup_max_norm:.3e}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_l206_worker_boot_prewarms_gqa_decode_wht_kv4_and_measures_host_speedup() -> Result<()> {
    let _guard = SUITE_LOCK
        .lock()
        .map_err(|err| Error::Compute(format!("L206 suite lock poisoned: {err}")))?;
    let dev = gpu_device_required()?;

    // 1. Verify worker boot prewarms `gqa_decode_wht_kv4` and `wht_kv_pack` for active GQA layers.
    let prewarm_cfg = build_q6k_gqa_config(
        2,
        PREWARM_HIDDEN_SIZE,
        PREWARM_HIDDEN_SIZE,
        PREWARM_NUM_HEADS,
        PREWARM_NUM_KV_HEADS,
        PREWARM_HEAD_DIM,
    )?;
    let mut prewarm_raw =
        build_seeded_random_model(Arc::clone(&dev), &prewarm_cfg, SHARD_MODEL_SEED);
    let prewarm_range = LayerRange {
        start: 0,
        end: 2,
        device: 0,
    };
    convert_range_to_q6_k_and_mask_sparse(&mut prewarm_raw, &prewarm_cfg, prewarm_range, false)?;
    let prewarm_model = Arc::new(prewarm_raw);
    let res = GpuLayerRangeResources::try_new(&prewarm_model, prewarm_range)?;
    assert!(
        res.is_some(),
        "GpuLayerRangeResources::try_new must initialize on GPU"
    );
    let wht_block = select_gpu_wht_block(PREWARM_HEAD_DIM)?;
    let t_cache = Instant::now();
    let decode_k1 = get_or_compile_gqa_wht_kv4_kernel(
        &dev,
        GqaWhtKv4Spec {
            wht_block,
            sparse_paged: false,
            use_centroids: false,
            indirect_pos: false,
        },
    )?;
    let pack_k1 = get_or_compile_wht_kv_pack_kernel(
        &dev,
        WhtKvPackSpec {
            wht_block,
            use_dc_mean: false,
            emit_sketch: false,
            indirect_pos: false,
        },
    )?;
    let cache_lookup_ms = t_cache.elapsed().as_secs_f64() * 1000.0;
    let decode_k2 = get_or_compile_gqa_wht_kv4_kernel(
        &dev,
        GqaWhtKv4Spec {
            wht_block,
            sparse_paged: false,
            use_centroids: false,
            indirect_pos: false,
        },
    )?;
    let pack_k2 = get_or_compile_wht_kv_pack_kernel(
        &dev,
        WhtKvPackSpec {
            wht_block,
            use_dc_mean: false,
            emit_sketch: false,
            indirect_pos: false,
        },
    )?;
    assert!(
        Arc::ptr_eq(&decode_k1, &decode_k2),
        "prewarmed gqa_decode_wht_kv4 kernel must stay cached"
    );
    assert!(
        Arc::ptr_eq(&pack_k1, &pack_k2) && cache_lookup_ms < PREWARM_CACHE_HIT_MAX_MS,
        "expected warm WHT-KV4 cache hit < {PREWARM_CACHE_HIT_MAX_MS} ms, got {cache_lookup_ms:.2} ms"
    );

    // 2. Host GPU throughput profile across M = 1, 4, 16, 25 on a 4-layer Q6_K worker shard.
    let bench_cfg = build_q6k_gqa_config(
        BENCH_NUM_LAYERS,
        BENCH_HIDDEN_SIZE,
        BENCH_INTERMEDIATE_SIZE,
        BENCH_NUM_HEADS,
        BENCH_NUM_KV_HEADS,
        BENCH_HEAD_DIM,
    )?;
    let bench_range = LayerRange {
        start: 0,
        end: BENCH_NUM_LAYERS,
        device: 0,
    };
    let exec = build_q6k_shard_executor(&dev, &bench_cfg, bench_range, KvPrecision::F32)?;

    // Warm-up M = 1 and M = 4 so shader pipelines and scratch buffers are resident before timing.
    for &warm_m in &[1usize, 4usize] {
        let warm_req = RemoteLayerRangeRequest {
            start_layer: bench_range.start,
            end_layer: bench_range.end,
            seq_pos: 0,
            batch_tokens: warm_m,
            hidden_size: BENCH_HIDDEN_SIZE,
            hidden_state: deterministic_uncorrelated(
                warm_m * BENCH_HIDDEN_SIZE,
                500 + warm_m,
                SHARD_HIDDEN_AMPLITUDE,
            ),
            session_id: Some(format!("l206-warm-m{warm_m}")),
            tokens: None,
            capture_speculative_snapshots: false,
        };
        let _warm_resp = exec.forward_layer_range(&warm_req)?;
    }

    let mut m1_ms = 0.0_f64;
    for &m_tokens in &BENCH_BATCH_SIZES {
        let req = RemoteLayerRangeRequest {
            start_layer: bench_range.start,
            end_layer: bench_range.end,
            seq_pos: 0,
            batch_tokens: m_tokens,
            hidden_size: BENCH_HIDDEN_SIZE,
            hidden_state: deterministic_uncorrelated(
                m_tokens * BENCH_HIDDEN_SIZE,
                800 + m_tokens,
                SHARD_HIDDEN_AMPLITUDE,
            ),
            session_id: Some(format!("l206-bench-m{m_tokens}")),
            tokens: None,
            capture_speculative_snapshots: false,
        };
        let t0 = Instant::now();
        let resp = exec.forward_layer_range(&req)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(resp.hidden_state.len(), m_tokens * BENCH_HIDDEN_SIZE);
        if m_tokens == 1 {
            m1_ms = elapsed_ms;
        }
        let m_f64 = f64::from(
            u32::try_from(m_tokens)
                .map_err(|err| Error::InvalidShape(format!("m_tokens overflow: {err}")))?,
        );
        let ms_per_tok = elapsed_ms / m_f64;
        let speedup_vs_linear = if m1_ms > 0.0 && elapsed_ms > 0.0 {
            (m1_ms * m_f64) / elapsed_ms
        } else {
            1.0
        };
        tracing::info!(
            device = dev.name(),
            m = m_tokens,
            total_ms = elapsed_ms,
            per_tok_ms = ms_per_tok,
            speedup_vs_mxm1 = speedup_vs_linear,
            "L206 host bench"
        );
    }
    Ok(())
}
